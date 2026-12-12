"""Qwen3 fused RMSNorm + QKV and merged MLP gate/up on a CPU (data, tensor) mesh.

``QWen3Attention.forward_fused_rmsnorm_qkv`` replaces the q/k/v ``LinearBase``
calls with one ``MergedColumnParallelLinear.shard_local_merged_column_dot`` for
every token count and layer. It used to pick separate dots (``T > 64`` or
``layer_id < 6``) or the same shard-local merged dot (otherwise), so the cases
still straddle those thresholds. Each must produce the same q/k/v as
``QWen3Attention.__call__`` on the normed input, including the attention bias,
and its compiled tp=8 program must not move q/k/v weights between devices.

``Qwen3MLP`` now computes gate/up with the same merged dot instead of separate
dots. Its output must match separate ``gate_proj``/``up_proj`` projections at
tp in {1, 4, 8} and dp2/tp4, from decode (``T == 1``) to prefill (``T > 64``),
in f32 and bf16. Neither the compiled MLP nor a compiled decoder layer may move
data between devices beyond the all-reduces that separate projections need.

The attention kernel is replaced with a stub that records the q/k/v it is fed.
"""

import os
import re

# MUST precede any jax import.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from sgl_jax.srt.layers.layernorm import RMSNorm
from sgl_jax.srt.models import qwen3
from sgl_jax.srt.models.qwen3 import QWen3Attention, QWen3DecoderLayer, Qwen3MLP

HIDDEN, NUM_HEADS, NUM_KV_HEADS, HEAD_DIM = 256, 8, 4, 32
INTERMEDIATE = 512
ROPE_THETA = 1e6
EPS = 1e-6

COLLECTIVES = ("all-to-all", "all-gather", "collective-permute", "all-reduce", "reduce-scatter")


def _mesh(tp, dp=1):
    devs = jax.devices()
    n = dp * tp
    assert len(devs) >= n, f"need {n} CPU devices, got {len(devs)} (XLA_FLAGS not picked up?)"
    return jax.make_mesh(
        (dp, tp),
        ("data", "tensor"),
        devices=devs[:n],
        axis_types=(jax.sharding.AxisType.Explicit,) * 2,
    )


def _collective_counts(hlo):
    """Number of each cross-device collective (sync or async start) in compiled HLO."""
    return {op: len(re.findall(rf"\s{op}(-start)?\(", hlo)) for op in COLLECTIVES}


def _kv_live_backend(q, k, v, layer, forward_batch, token_to_kv_pool, **kwargs):
    # Keep k and v live; they are head-sharded like the result.
    return q.reshape(q.shape[0], -1), jnp.concatenate([k, v], axis=-1)


def _layer_config(num_heads=NUM_HEADS, num_kv_heads=NUM_KV_HEADS, intermediate_size=128):
    return SimpleNamespace(
        hidden_size=HIDDEN,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=HEAD_DIM,
        rms_norm_eps=EPS,
        attention_bias=False,
        intermediate_size=intermediate_size,
        max_position_embeddings=4096,
        rope_parameters={"rope_type": "default", "rope_theta": ROPE_THETA},
    )


class _CaptureAttn:
    """Stands in for RadixAttention: records q/k/v, returns q flattened."""

    def __init__(self):
        self.qkv = None

    def __call__(self, q, k, v, forward_batch, token_to_kv_pool):
        self.qkv = tuple(np.asarray(x) for x in (q, k, v))
        return q.reshape(q.shape[0], -1), None


def _randomize_biases(mesh, attn, seed):
    rng = np.random.default_rng(seed)
    for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj):
        bias = proj.bias.get_value()
        proj.bias.set_value(
            jax.device_put(
                rng.uniform(-2.0, 2.0, bias.shape).astype(bias.dtype),
                NamedSharding(mesh, bias.sharding.spec),
            )
        )


def _attention(
    mesh,
    layer_id,
    bias,
    num_heads=NUM_HEADS,
    num_kv_heads=NUM_KV_HEADS,
    dtype=jnp.float32,
    capture=True,
):
    attn = QWen3Attention(
        HIDDEN,
        num_heads,
        num_kv_heads,
        4096,
        mesh,
        rope_theta=ROPE_THETA,
        head_dim=HEAD_DIM,
        rms_norm_eps=EPS,
        layer_id=layer_id,
        attention_bias=bias,
        dtype=dtype,
    )
    if bias:
        _randomize_biases(mesh, attn, seed=layer_id)
    if capture:
        attn.attn = _CaptureAttn()
    return attn


def _hidden(num_tokens, seed=0):
    return jax.random.normal(
        jax.random.PRNGKey(seed),
        (num_tokens, HIDDEN),
        jnp.float32,
        out_sharding=P("data", None),
    )


# (layer_id, num_tokens) pairs on each side of the former branch thresholds
# (layer_id < 6, T > 64) of forward_fused_rmsnorm_qkv, plus decode (T == 1).
BRANCH_CASES = [
    pytest.param(0, 8, id="layer0-T8"),
    pytest.param(6, 65, id="layer6-T65"),
    pytest.param(6, 1, id="layer6-T1"),
    pytest.param(6, 2, id="layer6-T2"),
    pytest.param(6, 8, id="layer6-T8"),
    pytest.param(20, 64, id="layer20-T64"),
]


@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize("bias", [True, False], ids=["bias", "nobias"])
@pytest.mark.parametrize("layer_id,num_tokens", BRANCH_CASES)
def test_fused_qkv_matches_projection_path(tp, bias, layer_id, num_tokens):
    mesh = _mesh(tp)
    with jax.set_mesh(mesh):
        attn = _attention(mesh, layer_id, bias)
        ln = RMSNorm(HIDDEN, epsilon=EPS, param_dtype=jnp.float32, scope_name="ln")
        x = _hidden(num_tokens, seed=num_tokens)
        positions = jnp.arange(num_tokens, dtype=jnp.int32) + 7

        out_fused, _ = attn.forward_fused_rmsnorm_qkv(x, ln, positions, None, None)
        q_f, k_f, v_f = attn.attn.qkv
        out_ref, _ = attn(positions, ln(x), None, None)
        q_r, k_r, v_r = attn.attn.qkv

    tol = dict(rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(q_f, q_r, **tol, err_msg="q")
    np.testing.assert_allclose(k_f, k_r, **tol, err_msg="k")
    np.testing.assert_allclose(v_f, v_r, **tol, err_msg="v")
    np.testing.assert_allclose(np.asarray(out_fused), np.asarray(out_ref), **tol)


@pytest.mark.parametrize("bias", [True, False], ids=["bias", "nobias"])
@pytest.mark.parametrize("layer_id,num_tokens", BRANCH_CASES)
def test_fused_qkv_moves_no_weights_between_devices(bias, layer_id, num_tokens):
    """At tp=8 the compiled step may only all-reduce the o_proj output.

    A concat of the column-sharded q/k/v weights along their sharded axis makes
    the SPMD partitioner all-to-all the weights and collective-permute the
    split outputs on every call.
    """
    mesh = _mesh(8)
    forward_batch = SimpleNamespace(attn_backend=_kv_live_backend)
    with jax.set_mesh(mesh):
        attn = _attention(
            mesh,
            layer_id,
            bias,
            num_heads=16,
            num_kv_heads=8,
            dtype=jnp.bfloat16,
            capture=False,
        )
        ln = RMSNorm(HIDDEN, epsilon=EPS, param_dtype=jnp.bfloat16, scope_name="ln")
        x = _hidden(num_tokens).astype(jnp.bfloat16)
        positions = jnp.arange(num_tokens, dtype=jnp.int32)

        # The modules are jit arguments, so the weights stay runtime inputs.
        @nnx.jit
        def step(attn, ln, x, positions):
            return attn.forward_fused_rmsnorm_qkv(x, ln, positions, forward_batch, None)

        hlo = step.lower(attn, ln, x, positions).compile().as_text()

    found = [
        op
        for op in ("all-to-all", "all-gather", "collective-permute", "reduce-scatter")
        if op in hlo
    ]
    assert not found, f"compiled step moves data between devices: {found}"


@pytest.mark.parametrize("layer_id,num_tokens", BRANCH_CASES)
def test_hoisted_cos_sin_matches_rotary_emb(layer_id, num_tokens):
    """QWen3Model precomputes cos/sin once; the layer must apply it like rotary_emb."""
    mesh = _mesh(2)
    with jax.set_mesh(mesh):
        attn = _attention(mesh, layer_id, bias=True)
        ln = RMSNorm(HIDDEN, epsilon=EPS, param_dtype=jnp.float32, scope_name="ln")
        x = _hidden(num_tokens, seed=num_tokens + 1)
        positions = jnp.arange(num_tokens, dtype=jnp.int32) * 3 + 11
        cos_sin = attn.rotary_emb.get_cos_sin(positions)

        attn.forward_fused_rmsnorm_qkv(x, ln, positions, None, None, cos_sin=cos_sin)
        q_h, k_h, v_h = attn.attn.qkv
        attn.forward_fused_rmsnorm_qkv(x, ln, positions, None, None)
        q_r, k_r, v_r = attn.attn.qkv

    tol = dict(rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(q_h, q_r, **tol)
    np.testing.assert_allclose(k_h, k_r, **tol)
    np.testing.assert_allclose(v_h, v_r, **tol)


def test_decoder_layer_traces_normed_input(monkeypatch):
    """The precision tracer's INPUT_LAYERNORM record must hold the normed states."""
    mesh = _mesh(2)
    config = _layer_config()
    records = {}

    def _record(tensor, name, stage, layer_id=None):
        records[name] = np.asarray(tensor)
        return None

    monkeypatch.setattr(qwen3.precision_tracer, "jit_pure_callback_record", _record)
    with jax.set_mesh(mesh):
        layer = QWen3DecoderLayer(config, mesh, layer_id=0, dtype=jnp.float32)
        scale = layer.input_layernorm.scale.get_value()
        layer.input_layernorm.scale.set_value(
            jax.device_put(
                np.linspace(0.5, 1.5, HIDDEN, dtype=np.float32),
                NamedSharding(mesh, scale.sharding.spec),
            )
        )
        layer.self_attn.attn = _CaptureAttn()
        x = _hidden(8, seed=3)
        positions = jnp.arange(8, dtype=jnp.int32)
        layer(positions, x, None, None)
        expected = np.asarray(layer.input_layernorm(x))

    np.testing.assert_allclose(records["input_layernorm_output"], expected, rtol=1e-6, atol=1e-6)


def _mlp(mesh, dtype, seed):
    """Qwen3MLP with distinct random gate/up/down weights.

    LinearBase draws every weight from PRNGKey(0), so gate_proj and up_proj
    would start out identical and a gate/up mix-up would not change the output.
    Scaling by 1/sqrt(fan_in) keeps every activation O(1).
    """
    mlp = Qwen3MLP(HIDDEN, INTERMEDIATE, mesh, dtype=dtype)
    rng = np.random.default_rng(seed)
    for proj in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
        w = proj.weight.get_value()
        proj.weight.set_value(
            jax.device_put(
                (rng.standard_normal(w.shape) / np.sqrt(w.shape[0])).astype(w.dtype),
                NamedSharding(mesh, w.sharding.spec),
            )
        )
    return mlp


def _mlp_separate_projections(mlp, x):
    """Qwen3MLP as on main: separate gate_proj and up_proj LinearBase calls."""
    gate, _ = mlp.gate_proj(x)
    up, _ = mlp.up_proj(x)
    out, _ = mlp.down_proj(up * jax.nn.silu(gate))
    return out


def _mlp_cases(layouts):
    return [
        pytest.param(dp, tp, num_tokens, id=f"dp{dp}-tp{tp}-T{num_tokens}")
        for dp, tp in layouts
        for num_tokens in MLP_TOKENS
        if num_tokens % dp == 0
    ]


# Decode, small and mid batches, and prefill-sized T > 64. dp2 needs even T.
MLP_TOKENS = (1, 2, 8, 64, 65, 128)
# tp=1 takes the plain-concat fallback of shard_local_merged_column_dot; every
# tp > 1 layout here takes the shard-local path at every token count.
SHARDED_LAYOUTS = [(1, 8), (2, 4)]
MLP_LAYOUTS = [(1, 1), (1, 4), *SHARDED_LAYOUTS]

# f32: the two paths differ only in the order of f32 partial sums (per-shard
# dots, the down_proj all-reduce), about 1e-6 here; 1e-4 matches the q/k/v test.
# bf16 has 8 significant bits (eps 2**-7). The merged dot accumulates in f32 and
# rounds once, while the reference LinearBase dots ask for bf16 output, so a
# gate/up value, a down_proj partial sum or an output can round one ulp apart.
# The outputs here stay below 4, where a bf16 ulp is at most 2**-6; allow two
# (1 ulp is observed). A gate/up swap moves the outputs by about 0.4 on average.
MLP_TOL = {
    jnp.float32: dict(rtol=1e-4, atol=1e-4),
    jnp.bfloat16: dict(rtol=2**-5, atol=2**-5),
}


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16], ids=["f32", "bf16"])
@pytest.mark.parametrize("dp,tp,num_tokens", _mlp_cases(MLP_LAYOUTS))
def test_mlp_merged_gate_up_matches_separate_projections(dp, tp, num_tokens, dtype):
    mesh = _mesh(tp, dp=dp)
    with jax.set_mesh(mesh):
        mlp = _mlp(mesh, dtype, seed=num_tokens)
        x = _hidden(num_tokens, seed=num_tokens).astype(dtype)

        # jit as in serving; one compile per case is also faster than eager.
        out = nnx.jit(lambda mlp, x: mlp(x))(mlp, x)
        ref = nnx.jit(_mlp_separate_projections)(mlp, x)

    assert out.shape == ref.shape == (num_tokens, HIDDEN)
    assert out.dtype == ref.dtype == dtype
    np.testing.assert_allclose(
        np.asarray(out.astype(jnp.float32)),
        np.asarray(ref.astype(jnp.float32)),
        **MLP_TOL[dtype],
    )


@pytest.mark.parametrize("dp,tp,num_tokens", _mlp_cases(SHARDED_LAYOUTS))
def test_mlp_merged_gate_up_moves_no_weights_between_devices(dp, tp, num_tokens):
    """The compiled MLP has no collective beyond those of separate projections.

    Both only all-reduce the down_proj output. A global concat of the
    column-sharded gate/up weights makes the SPMD partitioner all-to-all the
    weights and collective-permute the split outputs on every call.
    """
    mesh = _mesh(tp, dp=dp)
    with jax.set_mesh(mesh):
        mlp = Qwen3MLP(HIDDEN, INTERMEDIATE, mesh, dtype=jnp.bfloat16)
        x = _hidden(num_tokens).astype(jnp.bfloat16)

        # The module is a jit argument, so the weights stay runtime inputs.
        merged = nnx.jit(lambda mlp, x: mlp(x)).lower(mlp, x).compile().as_text()
        separate = nnx.jit(_mlp_separate_projections).lower(mlp, x).compile().as_text()

    got, ref = _collective_counts(merged), _collective_counts(separate)
    extra = {op: got[op] - ref[op] for op in COLLECTIVES if got[op] > ref[op]}
    assert not extra, f"merged gate/up adds collectives {extra} (merged {got}, separate {ref})"


@pytest.mark.parametrize("dp,tp,num_tokens", _mlp_cases(SHARDED_LAYOUTS))
def test_decoder_layer_moves_no_weights_between_devices(dp, tp, num_tokens):
    """A compiled decoder layer may only all-reduce the o_proj and down_proj outputs."""
    mesh = _mesh(tp, dp=dp)
    forward_batch = SimpleNamespace(attn_backend=_kv_live_backend)
    config = _layer_config(num_heads=16, num_kv_heads=8, intermediate_size=INTERMEDIATE)
    with jax.set_mesh(mesh):
        layer = QWen3DecoderLayer(config, mesh, layer_id=6, dtype=jnp.bfloat16)
        x = _hidden(num_tokens).astype(jnp.bfloat16)
        positions = jnp.arange(num_tokens, dtype=jnp.int32)

        @nnx.jit
        def step(layer, x, positions):
            cos_sin = layer.self_attn.rotary_emb.get_cos_sin(positions)
            return layer(positions, x, forward_batch, None, cos_sin=cos_sin)

        hlo = step.lower(layer, x, positions).compile().as_text()

    counts = _collective_counts(hlo)
    found = {op: n for op, n in counts.items() if n and op != "all-reduce"}
    assert not found, f"compiled decoder layer moves data between devices: {counts}"


def test_token_parallel_prefill_gating(monkeypatch):
    """Verify token-parallel prefill gating across modes, lengths, divisibility, and env var."""
    from sgl_jax.srt.environ import envs
    from sgl_jax.srt.model_executor.forward_batch_info import ForwardMode
    from sgl_jax.srt.models.qwen3 import (
        TOKEN_PARALLEL_MIN_TOKENS,
        Qwen3ForCausalLM,
        QWen3Model,
    )

    mesh = _mesh(2)
    config = SimpleNamespace(
        vocab_size=128,
        hidden_size=HIDDEN,
        num_hidden_layers=1,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        rms_norm_eps=EPS,
        attention_bias=False,
        intermediate_size=128,
        max_position_embeddings=4096,
        rope_parameters={"rope_type": "default", "rope_theta": ROPE_THETA},
        tie_word_embeddings=False,
    )
    with jax.set_mesh(mesh):
        model = QWen3Model(config, mesh=mesh, dtype=jnp.float32)
        assert model.supports_token_parallel()
        model.init_token_parallel_weights()
        assert model.token_parallel_ready
        # Untied embeddings are already replicated across tensor, so no duplicate copy is allocated.
        assert model.tp_embedding is None

        def _batch(mode, n_tok):
            return SimpleNamespace(
                forward_mode=mode,
                input_ids=jnp.zeros((n_tok,), dtype=jnp.int32),
                positions=jnp.arange(n_tok, dtype=jnp.int32),
                spec_info=None,
                input_embedding=None,
                deepstack_visual_embedding=None,
            )

        num_tokens = TOKEN_PARALLEL_MIN_TOKENS
        fb_extend = _batch(ForwardMode.EXTEND, num_tokens)
        assert model._use_token_parallel(fb_extend, fb_extend.positions)

        fb_mixed = _batch(ForwardMode.MIXED, num_tokens)
        assert model._use_token_parallel(fb_mixed, fb_mixed.positions)

        fb_short = _batch(ForwardMode.EXTEND, num_tokens - 2)
        assert not model._use_token_parallel(fb_short, fb_short.positions)

        fb_indivisible = _batch(ForwardMode.EXTEND, num_tokens + 1)
        assert not model._use_token_parallel(fb_indivisible, fb_indivisible.positions)

        fb_decode = _batch(ForwardMode.DECODE, num_tokens)
        assert not model._use_token_parallel(fb_decode, fb_decode.positions)
        assert envs.SGLANG_JAX_TOKEN_PARALLEL_PREFILL.get() is True

        # Tied embeddings are sharded over tensor, so tp_embedding is materialized.
        tied_config = SimpleNamespace(**vars(config))
        tied_config.tie_word_embeddings = True
        tied_model = QWen3Model(tied_config, mesh=mesh, dtype=jnp.float32)
        tied_model.init_token_parallel_weights()
        assert tied_model.tp_embedding is not None

        # SGLANG_JAX_TOKEN_PARALLEL_PREFILL=0 disables initialization.
        monkeypatch.setenv("SGLANG_JAX_TOKEN_PARALLEL_PREFILL", "0")
        lm = Qwen3ForCausalLM(config, mesh=mesh, dtype=jnp.float32)
        assert lm.init_token_parallel_weights() is False
        assert lm.model.token_parallel_ready is False


def test_replicated_and_qkv_all_to_all():
    """Verify _replicated and _qkv_tokens_to_heads / _heads_to_tokens."""
    from sgl_jax.srt.models.qwen3 import (
        _heads_to_tokens,
        _qkv_tokens_to_heads,
        _replicated,
        _token_sharding,
    )

    mesh = _mesh(2)
    with jax.set_mesh(mesh):
        w = jax.device_put(
            jnp.arange(32, dtype=jnp.float32).reshape(4, 8),
            NamedSharding(mesh, P(None, "tensor")),
        )
        rep = _replicated(w, mesh=mesh)
        np.testing.assert_array_equal(
            np.asarray(rep), np.arange(32, dtype=np.float32).reshape(4, 8)
        )

        tok3 = _token_sharding(mesh, 3)
        q = jax.device_put(
            jnp.arange(8 * 4 * 2, dtype=jnp.float32).reshape(8, 4, 2),
            tok3,
        )
        k = jax.device_put(
            jnp.arange(8 * 2 * 2, dtype=jnp.float32).reshape(8, 2, 2),
            tok3,
        )
        v = k + 1.0
        qh, kh, vh = _qkv_tokens_to_heads(q, k, v, mesh)
        np.testing.assert_array_equal(np.asarray(qh), np.asarray(q))
        np.testing.assert_array_equal(np.asarray(kh), np.asarray(k))
        np.testing.assert_array_equal(np.asarray(vh), np.asarray(v))

        flat_q = qh.reshape(8, 4 * 2)
        tok_q = _heads_to_tokens(flat_q, mesh)
        np.testing.assert_array_equal(np.asarray(tok_q), np.asarray(q.reshape(8, 8)))


def test_select_token_rows():
    """Verify _select_token_rows sampled-row gather across tensor-parallel shards."""
    from sgl_jax.srt.models.qwen3 import _select_token_rows, _token_sharding

    mesh = _mesh(4)
    with jax.set_mesh(mesh):
        x_np = np.arange(16 * 8, dtype=np.float32).reshape(16, 8)
        x = jax.device_put(jnp.asarray(x_np), _token_sharding(mesh, 2))
        indices = jax.device_put(
            jnp.array([0, 3, 7, 11, 15], dtype=jnp.int32),
            NamedSharding(mesh, P("data")),
        )
        selected = _select_token_rows(x, indices, mesh)
        np.testing.assert_array_equal(np.asarray(selected), x_np[[0, 3, 7, 11, 15]])


def _randomize_lm_weights(mesh, lm, rng):
    """Give every dense projection, embedding, and head a distinct scaled weight."""
    params = [lm.model.embed_tokens.embedding]
    if hasattr(lm, "lm_head"):
        params.append(lm.lm_head.embedding)
    for layer in lm.model.layers:
        attn, mlp = layer.self_attn, layer.mlp
        for proj in (
            attn.q_proj,
            attn.k_proj,
            attn.v_proj,
            attn.o_proj,
            mlp.gate_proj,
            mlp.up_proj,
            mlp.down_proj,
        ):
            params.append(proj.weight)
    for param in params:
        w = param.get_value()
        param.set_value(
            jax.device_put(
                (rng.standard_normal(w.shape) / np.sqrt(w.shape[0])).astype(w.dtype),
                NamedSharding(mesh, w.sharding.spec),
            )
        )


@pytest.mark.parametrize("tie_word_embeddings", [False, True], ids=["untied", "tied"])
def test_token_parallel_end_to_end_parity_select_rows_and_hlo(monkeypatch, tie_word_embeddings):
    """End-to-end parity of token-parallel prefill (including select_rows, KV outputs, and HLO)."""
    import sgl_jax.srt.models.qwen3 as qwen3_mod
    from sgl_jax.srt.layers.logits_processor import LogitsMetadata
    from sgl_jax.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
        ForwardMode,
    )

    monkeypatch.setattr(qwen3_mod, "TOKEN_PARALLEL_MIN_TOKENS", 8)
    mesh = _mesh(4)
    num_tokens = 8
    config = SimpleNamespace(
        vocab_size=64,
        hidden_size=HIDDEN,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=HEAD_DIM,
        rms_norm_eps=EPS,
        attention_bias=False,
        intermediate_size=INTERMEDIATE,
        max_position_embeddings=4096,
        rope_parameters={"rope_type": "default", "rope_theta": ROPE_THETA},
        tie_word_embeddings=tie_word_embeddings,
        enable_dp_lm_head=False,
    )
    rng = np.random.default_rng(77 + int(tie_word_embeddings))
    input_ids_np = rng.integers(0, config.vocab_size, size=(num_tokens,), dtype=np.int32)
    positions_np = np.arange(num_tokens, dtype=np.int32)
    logits_idx_np = np.array([1, 4, 7], dtype=np.int32)

    with jax.set_mesh(mesh):
        lm = qwen3_mod.Qwen3ForCausalLM(config, mesh=mesh, dtype=jnp.float32)
        _randomize_lm_weights(mesh, lm, rng)
        input_ids = jax.device_put(jnp.asarray(input_ids_np), NamedSharding(mesh, P("data")))
        positions = jax.device_put(jnp.asarray(positions_np), NamedSharding(mesh, P("data")))
        logits_indices = jax.device_put(jnp.asarray(logits_idx_np), NamedSharding(mesh, P("data")))

        def _make_fb(ids, pos):
            return SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                input_ids=ids,
                positions=pos,
                spec_info=None,
                input_embedding=None,
                deepstack_visual_embedding=None,
                attn_backend=_kv_live_backend,
            )

        def _make_meta(idx):
            return LogitsMetadata(
                forward_mode=ForwardMode.EXTEND,
                capture_hidden_mode=CaptureHiddenMode.NULL,
                extend_return_logprob=False,
                logits_indices=idx,
            )

        memory_pools = SimpleNamespace(token_to_kv_pool=None)

        @nnx.jit
        def run_model_full(m, ids, pos):
            hidden, _, kv_fused, _ = m.model(_make_fb(ids, pos), None, token_sharded_output=False)
            return hidden, kv_fused

        @nnx.jit
        def run_model_sharded(m, ids, pos):
            hidden, _, kv_fused, _ = m.model(_make_fb(ids, pos), None, token_sharded_output=True)
            return hidden, kv_fused

        @nnx.jit
        def run_lm(m, ids, pos, idx):
            out, kv_dict, _, _ = m(_make_fb(ids, pos), memory_pools, _make_meta(idx))
            return out.next_token_logits, kv_dict["token_to_kv_pool"]

        # Reference tensor-parallel forward (token_parallel_ready=False).
        ref_hidden, ref_kv = run_model_full(lm, input_ids, positions)
        ref_logits, ref_lm_kv = run_lm(lm, input_ids, positions, logits_indices)

        # Enable token-parallel prefill and compare full output + KV + select_rows logits + HLO.
        assert lm.init_token_parallel_weights() is True
        assert lm.model.token_parallel_ready is True
        assert (
            lm._token_parallel_selects_rows(
                _make_fb(input_ids, positions), _make_meta(logits_indices)
            )
            is True
        )

        tp_hidden, tp_kv = run_model_full(lm, input_ids, positions)
        tp_logits, tp_lm_kv = run_lm(lm, input_ids, positions, logits_indices)

        hlo = run_model_sharded.lower(lm, input_ids, positions).compile().as_text()

    np.testing.assert_allclose(np.asarray(tp_hidden), np.asarray(ref_hidden), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(tp_logits), np.asarray(ref_logits), rtol=1e-4, atol=1e-4)
    assert len(tp_kv) == len(ref_kv) == config.num_hidden_layers
    for layer_idx, (got_kv, exp_kv, got_lm_kv, exp_lm_kv) in enumerate(
        zip(tp_kv, ref_kv, tp_lm_kv, ref_lm_kv)
    ):
        np.testing.assert_allclose(
            np.asarray(got_kv), np.asarray(exp_kv), rtol=1e-4, atol=1e-4, err_msg=f"kv L{layer_idx}"
        )
        np.testing.assert_allclose(
            np.asarray(got_lm_kv),
            np.asarray(exp_lm_kv),
            rtol=1e-4,
            atol=1e-4,
            err_msg=f"lm kv L{layer_idx}",
        )
    counts = _collective_counts(hlo)
    assert counts["all-to-all"] >= 2 * config.num_hidden_layers, counts
    assert counts["all-reduce"] == 0, counts


def test_embed_is_replicated_compound_spec_and_set_embed_and_head():
    """Verify compound-axis detection in _embed_is_replicated and set_embed_and_head updates."""
    from sgl_jax.srt.models.qwen3 import Qwen3ForCausalLM

    mesh = _mesh(2, dp=2)
    config = SimpleNamespace(
        vocab_size=64,
        hidden_size=HIDDEN,
        num_hidden_layers=1,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        rms_norm_eps=EPS,
        attention_bias=False,
        intermediate_size=128,
        max_position_embeddings=4096,
        rope_parameters={"rope_type": "default", "rope_theta": ROPE_THETA},
        tie_word_embeddings=False,
        enable_dp_lm_head=False,
    )
    with jax.set_mesh(mesh):
        lm = Qwen3ForCausalLM(config, mesh=mesh, dtype=jnp.float32)
        compound = jax.device_put(
            jnp.ones((64, HIDDEN), dtype=jnp.float32),
            NamedSharding(mesh, P(("data", "tensor"), None)),
        )
        lm.model.embed_tokens.embedding.value = compound
        assert lm.model._embed_is_replicated() is False

        data_only = jax.device_put(
            jnp.ones((64, HIDDEN), dtype=jnp.float32),
            NamedSharding(mesh, P("data", None)),
        )
        lm.model.embed_tokens.embedding.value = data_only
        assert lm.model._embed_is_replicated() is True

    tp_mesh = _mesh(2)
    with jax.set_mesh(tp_mesh):
        untied_lm = Qwen3ForCausalLM(config, mesh=tp_mesh, dtype=jnp.float32)
        assert untied_lm.init_token_parallel_weights() is True
        assert untied_lm.model.tp_embedding is None

        # Assigning a tensor-sharded embed to an untied model materializes tp_embedding.
        sharded_embed = jax.device_put(
            jnp.arange(64 * HIDDEN, dtype=jnp.float32).reshape(64, HIDDEN),
            NamedSharding(tp_mesh, P("tensor", None)),
        )
        new_head = jax.device_put(
            jnp.full((64, HIDDEN), 2.0, dtype=jnp.float32),
            NamedSharding(tp_mesh, P("tensor", None)),
        )
        untied_lm.set_embed_and_head(embed_weight=sharded_embed, head_weight=new_head)
        assert untied_lm.model.tp_embedding is not None
        np.testing.assert_array_equal(
            np.asarray(untied_lm.model.tp_embedding.value), np.asarray(sharded_embed)
        )
        np.testing.assert_array_equal(
            np.asarray(untied_lm.lm_head.embedding.value), np.asarray(new_head)
        )

        # Assigning a replicated embed clears tp_embedding to avoid keeping a duplicate copy.
        rep_embed = jax.device_put(
            jnp.full((64, HIDDEN), 3.0, dtype=jnp.float32),
            NamedSharding(tp_mesh, P(None, None)),
        )
        untied_lm.set_embed_and_head(embed_weight=rep_embed)
        assert untied_lm.model.tp_embedding is None

        # Tied model updates tp_embedding and ignores head_weight without AttributeError.
        tied_config = SimpleNamespace(**vars(config))
        tied_config.tie_word_embeddings = True
        tied_lm = Qwen3ForCausalLM(tied_config, mesh=tp_mesh, dtype=jnp.float32)
        assert tied_lm.init_token_parallel_weights() is True
        assert tied_lm.model.tp_embedding is not None
        tied_lm.set_embed_and_head(embed_weight=sharded_embed, head_weight=new_head)
        np.testing.assert_array_equal(
            np.asarray(tied_lm.model.tp_embedding.value), np.asarray(sharded_embed)
        )


@pytest.mark.parametrize(
    "server_args_kwargs",
    [
        {"enable_lora": True},
        {"enable_static_lora": True},
        {"speculative_algorithm": "EAGLE3"},
        {"aot_model_dir": "/tmp/aot"},
        {"disaggregation_mode": "decode"},
    ],
    ids=["lora", "static_lora", "spec_decode", "aot", "pd_decode"],
)
def test_init_token_parallel_weights_server_args_gating(monkeypatch, server_args_kwargs):
    """Verify server_args flags and memory guard disable token-parallel weights."""
    from sgl_jax.srt.eplb import expert_location
    from sgl_jax.srt.models.qwen3 import Qwen3ForCausalLM

    mesh = _mesh(2)
    config = SimpleNamespace(
        vocab_size=64,
        hidden_size=HIDDEN,
        num_hidden_layers=1,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        rms_norm_eps=EPS,
        attention_bias=False,
        intermediate_size=128,
        max_position_embeddings=4096,
        rope_parameters={"rope_type": "default", "rope_theta": ROPE_THETA},
        tie_word_embeddings=False,
        enable_dp_lm_head=False,
    )
    monkeypatch.setattr(
        expert_location,
        "get_global_server_args",
        lambda: SimpleNamespace(**server_args_kwargs),
    )
    with jax.set_mesh(mesh):
        lm = Qwen3ForCausalLM(config, mesh=mesh, dtype=jnp.float32)
        assert lm.init_token_parallel_weights() is False
        assert lm.model.token_parallel_ready is False


def test_init_token_parallel_weights_memory_guard(monkeypatch):
    """Verify init_token_parallel_weights declines allocation when need > 0.3 * free."""
    from sgl_jax.srt.eplb import expert_location
    from sgl_jax.srt.models.qwen3 import Qwen3ForCausalLM
    from sgl_jax.srt.utils import jax_utils

    mesh = _mesh(2)
    config = SimpleNamespace(
        vocab_size=64,
        hidden_size=HIDDEN,
        num_hidden_layers=1,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        rms_norm_eps=EPS,
        attention_bias=False,
        intermediate_size=128,
        max_position_embeddings=4096,
        rope_parameters={"rope_type": "default", "rope_theta": ROPE_THETA},
        tie_word_embeddings=False,
        enable_dp_lm_head=False,
    )
    monkeypatch.setattr(
        expert_location,
        "get_global_server_args",
        lambda: SimpleNamespace(device="cpu", device_indexes=None),
    )
    # 1 KB free is far below the replicated dense weight footprint.
    monkeypatch.setattr(jax_utils, "get_available_device_memory", lambda *a, **kw: 1024)
    with jax.set_mesh(mesh):
        lm = Qwen3ForCausalLM(config, mesh=mesh, dtype=jnp.float32)
        assert lm.init_token_parallel_weights() is False
        assert lm.model.token_parallel_ready is False


def test_token_parallel_selects_rows_negative_cases(monkeypatch):
    """Verify _token_parallel_selects_rows rejects logprobs, hidden capture, aux, and spec modes."""
    import sgl_jax.srt.models.qwen3 as qwen3_mod
    from sgl_jax.srt.layers.logits_processor import LogitsMetadata
    from sgl_jax.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
        ForwardMode,
    )

    monkeypatch.setattr(qwen3_mod, "TOKEN_PARALLEL_MIN_TOKENS", 8)
    mesh = _mesh(2)
    config = SimpleNamespace(
        vocab_size=64,
        hidden_size=HIDDEN,
        num_hidden_layers=1,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        rms_norm_eps=EPS,
        attention_bias=False,
        intermediate_size=128,
        max_position_embeddings=4096,
        rope_parameters={"rope_type": "default", "rope_theta": ROPE_THETA},
        tie_word_embeddings=False,
        enable_dp_lm_head=False,
    )
    with jax.set_mesh(mesh):
        lm = qwen3_mod.Qwen3ForCausalLM(config, mesh=mesh, dtype=jnp.float32)
        assert lm.init_token_parallel_weights() is True

        fb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            input_ids=jnp.zeros((8,), dtype=jnp.int32),
            positions=jnp.arange(8, dtype=jnp.int32),
            spec_info=None,
            input_embedding=None,
            deepstack_visual_embedding=None,
        )
        idx = jnp.array([0, 7], dtype=jnp.int32)
        ok_meta = LogitsMetadata(
            forward_mode=ForwardMode.EXTEND,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            extend_return_logprob=False,
            logits_indices=idx,
        )
        assert lm._token_parallel_selects_rows(fb, ok_meta) is True

        assert not lm._token_parallel_selects_rows(
            fb,
            LogitsMetadata(
                forward_mode=ForwardMode.EXTEND,
                capture_hidden_mode=CaptureHiddenMode.NULL,
                extend_return_logprob=True,
                logits_indices=idx,
            ),
        )
        assert not lm._token_parallel_selects_rows(
            fb,
            LogitsMetadata(
                forward_mode=ForwardMode.EXTEND,
                capture_hidden_mode=CaptureHiddenMode.FULL,
                extend_return_logprob=False,
                logits_indices=idx,
            ),
        )
        assert not lm._token_parallel_selects_rows(
            fb,
            LogitsMetadata(
                forward_mode=ForwardMode.DRAFT_EXTEND,
                capture_hidden_mode=CaptureHiddenMode.NULL,
                extend_return_logprob=False,
                logits_indices=idx,
            ),
        )
        assert not lm._token_parallel_selects_rows(
            fb,
            LogitsMetadata(
                forward_mode=ForwardMode.TARGET_VERIFY,
                capture_hidden_mode=CaptureHiddenMode.NULL,
                extend_return_logprob=False,
                logits_indices=idx,
            ),
        )
        lm.capture_aux_hidden_states = True
        assert not lm._token_parallel_selects_rows(fb, ok_meta)


@pytest.mark.parametrize(
    ("abstract_mode", "quantization_config", "expected_calls"),
    [
        (False, None, 1),
        (False, object(), 0),
        (True, None, 0),
    ],
)
def test_load_weights_skips_token_parallel_when_quantization_configured(
    abstract_mode, quantization_config, expected_calls
):
    """Verify load_weights prevents token-parallel prefill when quantized or abstract."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    from sgl_jax.srt.models.qwen3 import Qwen3ForCausalLM

    dummy_model = SimpleNamespace(
        mesh=None,
        dtype=jnp.bfloat16,
        _create_qwen3_weight_mappings=MagicMock(return_value={}),
        init_token_parallel_weights=MagicMock(return_value=True),
    )
    model_config = SimpleNamespace(
        _abstract_mode=abstract_mode,
        quantization_config=quantization_config,
    )

    with patch("sgl_jax.srt.models.qwen3.WeightLoader") as mock_loader_cls:
        Qwen3ForCausalLM.load_weights(dummy_model, model_config)

    mock_loader_cls.assert_called_once_with(
        model=dummy_model,
        model_config=model_config,
        mesh=None,
        dtype=jnp.bfloat16,
    )
    mock_loader_cls.return_value.load.assert_called_once_with({})
    assert dummy_model.init_token_parallel_weights.call_count == expected_calls
