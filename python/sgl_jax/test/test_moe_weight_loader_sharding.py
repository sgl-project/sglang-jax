from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from safetensors.numpy import save_file

from sgl_jax.srt.layers.moe import EPMoE
from sgl_jax.srt.model_loader.weights import JaxShardReader, LocalSource, WeightSpec


def test_deferred_moe_transpose_preserves_target_sharding(tmp_path):
    mesh = Mesh(
        np.asarray(jax.devices()[:1], dtype=object).reshape(1, 1),
        axis_names=("expert", "tensor"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    target_sharding = NamedSharding(mesh, P("expert", None, "tensor"))
    hf_weight = np.arange(6, dtype=np.float32).reshape(2, 3)
    key = "model.layers.0.mlp.experts.0.gate_proj.weight"

    save_file({key: hf_weight}, str(tmp_path / "model.safetensors"))
    with LocalSource(SimpleNamespace(model_path=str(tmp_path))) as source:
        result = JaxShardReader(mesh).read(
            source, key, WeightSpec("w", sources=(key,), transpose=True), target_sharding
        )

    assert result.shape == (1, 3, 2)
    np.testing.assert_array_equal(np.asarray(result)[0], hf_weight.T)
    assert result.sharding == target_sharding


def test_fp8_epmoe_scales_match_shard_map_contract():
    mesh = Mesh(
        np.asarray(jax.devices()[:1], dtype=object).reshape(1, 1),
        axis_names=("data", "tensor"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    captured_inputs = {}

    def fake_shard_map(_fn, *, mesh, in_specs, out_specs, check_vma):
        del mesh, in_specs, out_specs, check_vma

        def invoke(*args):
            captured_inputs["wi_0_scale"] = args[6]
            captured_inputs["wi_1_scale"] = args[7]
            return args[0]

        return invoke

    with jax.set_mesh(mesh):
        layer = EPMoE(
            hidden_size=4,
            num_experts=1,
            num_experts_per_tok=1,
            ep_size=1,
            mesh=mesh,
            intermediate_dim=4,
        )
        scale_sharding = NamedSharding(
            layer.moe_mesh,
            P("expert", None, None, None),
        )
        scale = jax.device_put(
            jnp.ones((1, 1, 1, 4), dtype=jnp.float32),
            scale_sharding,
        )
        del layer.wi_0_scale
        layer.wi_0_scale = nnx.Param(scale)
        del layer.wi_1_scale
        layer.wi_1_scale = nnx.Param(scale)

        with mock.patch("sgl_jax.srt.layers.moe.shard_map", side_effect=fake_shard_map):
            layer(
                jnp.ones((1, 4), dtype=jnp.bfloat16),
                jnp.ones((1, 1), dtype=jnp.float32),
                jnp.zeros((1, 1), dtype=jnp.int32),
            )

    expected = P("expert", None, None, "tensor")
    assert captured_inputs["wi_0_scale"].sharding.spec == expected
    assert captured_inputs["wi_1_scale"].sharding.spec == expected


def _pack_int32(q):
    """compressed-tensors pack_to_int32: signed 4-bit + 8, eight per int32
    along the input dim, lowest nibble first."""
    unsigned = (q + 8).astype(np.uint32).reshape(q.shape[0], -1, 8)
    shifts = np.arange(8, dtype=np.uint32) * 4
    return (unsigned << shifts).sum(-1, dtype=np.uint32).view(np.int32)


def test_static_int4_experts_land_on_the_expert_sharding(tmp_path):
    """Unpacked INT4 expert stacks must reach EPMoE on its expert mesh: its
    shard_map takes P("expert", ...) inputs. They used to be resharded to the
    planned parameter's sharding, which carries none, and landed as
    P(None, None, None) on the loader's (data, tensor) mesh."""
    from sgl_jax.srt.configs.quantization_config import QuantizationConfig
    from sgl_jax.srt.layers.moe import create_moe_weights_mapping
    from sgl_jax.srt.model_loader.loader import _prepare_static_quantization
    from sgl_jax.srt.model_loader.weights import WeightLoader

    num_experts, hidden, inter, group = 2, 256, 256, 128
    mesh = Mesh(
        np.asarray(jax.devices()[:1], dtype=object).reshape(1, 1),
        axis_names=("data", "tensor"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    quant = QuantizationConfig(
        is_static_checkpoint=True,
        linear_rules=[],
        moe_weight_dtype=jnp.int4,
        weight_block_size=(group, group),
    )

    class _Layer(nnx.Module):
        def __init__(self):
            self.mlp = EPMoE(
                hidden_size=hidden,
                num_experts=num_experts,
                num_experts_per_tok=1,
                ep_size=1,
                mesh=mesh,
                intermediate_dim=inter,
                quantization_config=quant,
            )

    class _Model(nnx.Module):
        def __init__(self):
            self.layer = _Layer()

    rng = np.random.default_rng(0)
    tensors = {}
    for e in range(num_experts):
        for proj, (out_dim, in_dim) in (
            ("gate_proj", (inter, hidden)),
            ("up_proj", (inter, hidden)),
            ("down_proj", (hidden, inter)),
        ):
            key = f"model.layers.0.mlp.experts.{e}.{proj}"
            tensors[f"{key}.weight_packed"] = _pack_int32(rng.integers(-8, 8, (out_dim, in_dim)))
            tensors[f"{key}.weight_scale"] = np.full((out_dim, in_dim // group), 0.01, np.float32)
    save_file(tensors, str(tmp_path / "model.safetensors"))

    mappings = create_moe_weights_mapping(
        prefix="model.layers.0",
        target_prefix="layer",
        num_experts=num_experts,
        moe_path="mlp",
        weight_suffix="weight_packed",
    )
    for wm in list(mappings.values()):
        mappings[f"{wm.target_path}_scale"] = WeightSpec(
            target_path=f"{wm.target_path}_scale",
            sources=tuple(k.replace(".weight_packed", ".weight_scale") for k in wm.sources),
            sharding=(
                ("expert", None, "tensor") if "wo" in wm.target_path else ("expert", "tensor", None)
            ),
            transpose=False,
        )

    stub = SimpleNamespace(
        quantization_config=quant, hf_config=SimpleNamespace(), model_path=str(tmp_path)
    )
    with jax.set_mesh(mesh):
        model = _prepare_static_quantization(stub, nnx.eval_shape(_Model))
        WeightLoader(model, stub, mesh).load(mappings)

    for name, spec in (("wi_0", P("expert", None, "tensor")), ("wo", P("expert", "tensor", None))):
        value = getattr(model.layer.mlp, name)[...]
        assert value.dtype == jnp.int4
        assert value.sharding.mesh.axis_names == ("expert", "tensor")
        assert value.sharding.spec == spec
