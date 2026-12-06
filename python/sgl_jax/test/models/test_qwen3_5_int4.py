"""Qwen3.5-family MoE with compressed-tensors pack-quantized INT4 experts, on CPU.

Such checkpoints (W4A16 RTN/GPTQ exports of Qwen3.5 / Qwen4 MoE models) store
every routed expert unfused as ``mlp.experts.{e}.{gate,up,down}_proj`` with
``weight_packed`` (int32, eight 4-bit values per word, +8 offset),
``weight_scale`` (``[out, in/group]``) and ``weight_shape``. They load into
EPMoE's GMM path; FusedEPMoE cannot hold packed weights.

The packer below is written from the compressed-tensors format, not from the
loader's unpacker, so the round trip checks the loader against the format.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from types import SimpleNamespace

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.sharding import AxisType, Mesh
from jax.sharding import PartitionSpec as P
from safetensors.numpy import save_file

from sgl_jax.srt.configs.model_config import ModelConfig, MoEBackend
from sgl_jax.srt.layers.fused_moe import FusedEPMoE
from sgl_jax.srt.layers.moe import EPMoE
from sgl_jax.srt.model_loader.loader import _prepare_static_quantization
from sgl_jax.srt.model_loader.weights import WeightLoader
from sgl_jax.srt.models.qwen3_5 import (
    Qwen3_5MoeForConditionalGeneration,
    _create_qwen3_5_weight_mappings,
)
from sgl_jax.test.models.test_qwen3_5 import _make_config, _mapping_head
from sgl_jax.test.test_utils import CustomTestCase

GROUP = 128
NUM_LAYERS = 2
TOP_K = 2

# The quantization_config of a W4A16 export of a Qwen3.5-family MoE
# (Qwen/Qwen4-35B-A3B), verbatim.
CT_W4A16 = {
    "quant_method": "compressed-tensors",
    "format": "pack-quantized",
    "quantization_status": "compressed",
    "config_groups": {
        "group_0": {
            "targets": [r"re:^(?!.*mtp).*mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$"],
            "weights": {
                "num_bits": 4,
                "type": "int",
                "symmetric": True,
                "strategy": "group",
                "group_size": GROUP,
                "dynamic": False,
                "actorder": None,
                "observer": "mse",
            },
            "input_activations": None,
            "output_activations": None,
            "format": "pack-quantized",
        }
    },
    "ignore": [],
    "kv_cache_scheme": None,
    "sparsity_config": {},
}


def _mesh():
    return Mesh(
        np.array(jax.devices())[:1].reshape(1, 1),
        axis_names=("data", "tensor"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )


def _config(num_layers=NUM_LAYERS):
    cfg = _make_config(num_layers=num_layers, is_moe=True)
    cfg.architectures = [Qwen3_5MoeForConditionalGeneration.__name__]
    assert cfg.text_config.num_experts_per_tok == TOP_K
    return cfg


def _quant_config():
    resolver = ModelConfig.__new__(ModelConfig)
    resolver.quantization_config = None
    resolver._get_hf_quant_config = lambda: CT_W4A16
    return resolver._resolve_quantization_config()


def _int4_config():
    cfg = _config()
    cfg.quantization_config = _quant_config()
    return cfg


def pack_int32(q: np.ndarray) -> np.ndarray:
    """compressed-tensors ``pack_to_int32``: signed 4-bit -> +8, eight per
    int32 along the input dim, lowest nibble first."""
    unsigned = (q + 8).astype(np.uint32).reshape(q.shape[0], -1, 8)
    shifts = np.arange(8, dtype=np.uint32) * 4
    return (unsigned << shifts).sum(-1, dtype=np.uint32).view(np.int32)


def _write_experts(directory, tc, rng):
    """A checkpoint holding only the routed experts; returns the dequantized
    float32 weights in HF ``[out, in]`` layout, keyed by (layer, expert, proj)."""
    hidden, inter = tc.hidden_size, tc.moe_intermediate_size
    tensors, dense = {}, {}
    for layer in range(tc.num_hidden_layers):
        for e in range(tc.num_experts):
            for proj, (out_dim, in_dim) in (
                ("gate_proj", (inter, hidden)),
                ("up_proj", (inter, hidden)),
                ("down_proj", (hidden, inter)),
            ):
                q = rng.integers(-8, 8, size=(out_dim, in_dim))
                scale = jnp.asarray(
                    rng.uniform(0.005, 0.025, size=(out_dim, in_dim // GROUP)), jnp.bfloat16
                )
                key = f"model.language_model.layers.{layer}.mlp.experts.{e}.{proj}"
                tensors[f"{key}.weight_packed"] = pack_int32(q)
                tensors[f"{key}.weight_scale"] = np.asarray(scale)
                tensors[f"{key}.weight_shape"] = np.array([out_dim, in_dim], np.int64)
                s = np.asarray(scale.astype(jnp.float32))
                dense[(layer, e, proj)] = q * np.repeat(s, GROUP, axis=1)
    save_file(tensors, os.path.join(directory, "model.safetensors"))
    return tensors, dense


def _prepared_model(cfg, mesh):
    with jax.set_mesh(mesh):
        model = nnx.eval_shape(lambda: Qwen3_5MoeForConditionalGeneration(cfg, mesh))
    stub = SimpleNamespace(quantization_config=cfg.quantization_config, hf_config=cfg)
    return _prepare_static_quantization(stub, model), stub


def _expert_mappings(cfg):
    mappings, _, _ = _create_qwen3_5_weight_mappings(cfg, _mapping_head(cfg))
    return {k: m for k, m in mappings.items() if ".mlp.experts." in k}


class TestInt4Config(CustomTestCase):
    def test_the_export_config_parses_to_static_int4(self):
        qc = _quant_config()
        self.assertTrue(qc.is_static_int4_moe())
        self.assertEqual(qc.moe_weight_dtype, jnp.int4)
        self.assertEqual(qc.weight_block_size, (GROUP, GROUP))
        self.assertFalse(qc.has_linear_quantization())

    def test_static_int4_resolves_the_forced_fused_archs_to_epmoe(self):
        """Their MoE block builds EPMoE for INT4 experts, so the effective
        backend must say epmoe for the batch-size and alignment guards."""
        cfg = _config()
        cfg.quantization_config = dict(CT_W4A16)
        model_config = ModelConfig("unused", hf_config=cfg, moe_backend="fused")
        self.assertEqual(model_config.moe_backend, MoEBackend.EPMOE)
        self.assertTrue(model_config.quantization_config.is_static_int4_moe())

    def test_the_moe_block_builds_epmoe_only_for_int4(self):
        mesh = _mesh()
        with jax.set_mesh(mesh):
            int4 = nnx.eval_shape(lambda: Qwen3_5MoeForConditionalGeneration(_int4_config(), mesh))
            bf16 = nnx.eval_shape(lambda: Qwen3_5MoeForConditionalGeneration(_config(), mesh))
        for layer in int4.language_model.model.layers:
            self.assertIsInstance(layer.mlp.experts, EPMoE)
        for layer in bf16.language_model.model.layers:
            self.assertIsInstance(layer.mlp.experts, FusedEPMoE)


class TestInt4Mappings(CustomTestCase):
    def test_per_expert_entries_replace_the_fused_ones(self):
        cfg = _int4_config()
        tc = cfg.text_config
        mappings, visual_skip, mtp_skip = _create_qwen3_5_weight_mappings(cfg, _mapping_head(cfg))
        self.assertFalse(any(k.endswith(("gate_up_proj", "experts.down_proj")) for k in mappings))
        experts = _expert_mappings(cfg)
        # wi_0, wi_1, wo and their scales, per layer.
        self.assertEqual(len(experts), 6 * NUM_LAYERS)
        wi_0 = experts["language_model.model.layers.0.mlp.experts.wi_0"]
        self.assertEqual(len(wi_0.sources), tc.num_experts)
        self.assertEqual(
            wi_0.sources[3], "model.language_model.layers.0.mlp.experts.3.gate_proj.weight_packed"
        )
        scale = experts["language_model.model.layers.0.mlp.experts.wo_scale"]
        self.assertEqual(
            scale.sources[3], "model.language_model.layers.0.mlp.experts.3.down_proj.weight_scale"
        )

    def test_every_checkpoint_key_is_consumed_or_skipped(self):
        cfg = _int4_config()
        mappings, visual_skip, mtp_skip = _create_qwen3_5_weight_mappings(cfg, _mapping_head(cfg))
        with tempfile.TemporaryDirectory() as d:
            tensors, _ = _write_experts(d, cfg.text_config, np.random.default_rng(0))
        weight_info = {
            source: []
            for key, spec in mappings.items()
            for source in (spec.sources or (key,))
            if ".mlp.experts." not in source
        }
        weight_info.update(dict.fromkeys(tensors, []))
        with self.assertLogs("sgl_jax.srt.models.qwen3_5", level="INFO") as logs:
            Qwen3_5MoeForConditionalGeneration._log_load_summary(
                mappings, weight_info, visual_skip, mtp_skip
            )
        summary = next(line for line in logs.output if "WeightLoader summary" in line)
        self.assertIn("missing=0, unexpected=0", summary)
        self.assertIn(f"skipped={3 * NUM_LAYERS * cfg.text_config.num_experts}", summary)

    def test_targets_name_the_prepared_parameters(self):
        cfg = _int4_config()
        model, _ = _prepared_model(cfg, _mesh())
        for spec in _expert_mappings(cfg).values():
            path = spec.target_path.split(".")
            node = model
            for part in path:
                node = node[int(part)] if part.isdigit() else getattr(node, part)
            dtype = jnp.int4 if not spec.target_path.endswith("_scale") else jnp.bfloat16
            self.assertEqual(node.get_value().dtype, dtype, spec.target_path)


class TestInt4Loading(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = _int4_config()
        cls.tc = cls.cfg.text_config
        cls.mesh = _mesh()
        cls.model, stub = _prepared_model(cls.cfg, cls.mesh)
        with tempfile.TemporaryDirectory() as d:
            _, cls.dense = _write_experts(d, cls.tc, np.random.default_rng(1))
            stub.model_path = d
            WeightLoader(cls.model, stub, cls.mesh).load(_expert_mappings(cls.cfg))

    def _experts(self, layer):
        return self.model.language_model.model.layers[layer].mlp.experts

    def test_the_round_trip_is_exact(self):
        for layer in range(NUM_LAYERS):
            exp = self._experts(layer)
            for name, proj in (("wi_0", "gate_proj"), ("wi_1", "up_proj"), ("wo", "down_proj")):
                weight = getattr(exp, name)[...]
                scale = getattr(exp, f"{name}_scale")[...]
                self.assertEqual(weight.dtype, jnp.int4)
                w = np.asarray(weight).astype(np.float32)  # on the host: no mesh involved
                s = np.asarray(scale).astype(np.float32)[:, :, 0, :]
                deq = w * np.repeat(s, GROUP, axis=1)  # [E, in, out]
                for e in range(self.tc.num_experts):
                    np.testing.assert_array_equal(deq[e], self.dense[(layer, e, proj)].T)

    def test_weights_land_on_the_expert_sharding(self):
        exp = self._experts(0)
        self.assertEqual(exp.wi_0[...].sharding.spec, P("expert", None, "tensor"))
        self.assertEqual(exp.wo[...].sharding.spec, P("expert", "tensor", None))
        self.assertEqual(exp.wi_0[...].sharding.mesh.axis_names, ("expert", "tensor"))

    def test_the_forward_matches_the_dequantized_reference(self):
        rng = np.random.default_rng(2)
        tokens, hidden, experts = 16, self.tc.hidden_size, self.tc.num_experts
        x = jnp.asarray(rng.standard_normal((tokens, hidden)) * 0.5, jnp.bfloat16)
        ids = np.stack([rng.choice(experts, TOP_K, replace=False) for _ in range(tokens)])
        weights = rng.random((tokens, TOP_K)).astype(np.float32)
        weights /= weights.sum(-1, keepdims=True)
        with jax.set_mesh(self.mesh):
            out = self._experts(1)(x, jnp.asarray(weights), jnp.asarray(ids, jnp.int32))
        out = np.asarray(out.astype(jnp.float32))

        xf = np.asarray(x.astype(jnp.float32))
        ref = np.zeros_like(out)
        for t in range(tokens):
            for j in range(TOP_K):
                e = int(ids[t, j])
                gate = xf[t] @ self.dense[(1, e, "gate_proj")].T
                up = xf[t] @ self.dense[(1, e, "up_proj")].T
                act = gate / (1 + np.exp(-gate)) * up
                ref[t] += weights[t, j] * (act @ self.dense[(1, e, "down_proj")].T)
        rel = np.linalg.norm(out - ref) / np.linalg.norm(ref)
        self.assertLess(rel, 2e-2)


class TestInt4Dummy(CustomTestCase):
    def test_dummy_weights_build_int4_experts(self):
        """The bring-up path with INT4 experts and no checkpoint."""
        from sgl_jax.srt.configs.load_config import LoadConfig, LoadFormat
        from sgl_jax.srt.model_loader.loader import JAXDummyModelLoader

        cfg = _config(num_layers=4)
        cfg.quantization_config = dict(CT_W4A16)
        model_config = ModelConfig("unused", hf_config=cfg)
        loader = JAXDummyModelLoader(LoadConfig(load_format=LoadFormat.DUMMY), _mesh())
        model = loader.load_model(model_config=model_config)
        layers = model.language_model.model.layers
        self.assertEqual(len(layers), 4)
        tc = cfg.text_config
        for layer in layers:
            exp = layer.mlp.experts
            self.assertIsInstance(exp, EPMoE)
            self.assertEqual(exp.wi_0[...].dtype, jnp.int4)
            self.assertEqual(
                exp.wo_scale[...].shape,
                (tc.num_experts, tc.moe_intermediate_size // GROUP, 1, tc.hidden_size),
            )


if __name__ == "__main__":
    unittest.main()
