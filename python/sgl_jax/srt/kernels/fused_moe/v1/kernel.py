# Adapted from https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/fused_moe/v1/kernel.py
# Copyright 2025 The tpu-inference Authors. All rights reserved.
"""TPU-Friendly Fused Mixture of Experts (MoE) kernel."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sgl_jax.srt.utils.jax_utils import get_compilation_target, get_device_hbm_limit

P = jax.sharding.PartitionSpec

cdiv = pl.cdiv

# Fraction of device HBM reserved for A2A ring buffer scratch.  Scales with
# hardware (v6e-32GB → ~960MB, v7x-96GB → ~2.9GB) instead of a fixed cap.
_A2A_HBM_FRACTION = 0.03


def _device_hbm_bytes() -> int:
    target = get_compilation_target()
    if target is not None and target.platform == "tpu":
        return get_device_hbm_limit()
    return _runtime_hbm_bytes()


@functools.lru_cache(maxsize=1)
def _runtime_hbm_bytes() -> int:
    """Total HBM bytes on the local device (cached, queried once)."""
    try:
        return jax.local_devices()[0].memory_stats()["bytes_limit"]
    except Exception:
        # Pathways IFRT-proxy devices reject memory_stats(); fall back to the
        # v7x per-device limit so a2a_scratch_budget stays sane.
        return 96 * 1024**3


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class FusedMoEBlockConfig:
    bt: int
    btc: int
    bf: int
    bfc: int
    bd1: int
    bd1c: int
    bd2: int
    bd2c: int
    bse: int
    bts: int | None = None

    def effective_for(
        self,
        *,
        num_tokens: int,
        ep_size: int,
        dtype: jnp.dtype,
        quant_block_k: int | None = None,
        intermediate_size: int | None = None,
    ) -> FusedMoEBlockConfig:
        """Return the *effective* config after applying kernel override rules.

        If *intermediate_size* is given and ``self.bf`` does not divide it,
        ``bf`` (and correspondingly ``bfc``) are jointly reduced to the largest
        multiple of 128 that satisfies both divisibility constraints.

        Important: validate after overrides, because these overrides affect the
        actual compiled kernel shapes/scratch.
        """
        if ep_size <= 0:
            raise ValueError(f"Expected {ep_size=} to be > 0.")
        if num_tokens % ep_size != 0:
            raise ValueError(f"Expected {num_tokens=} to be aligned to {ep_size=}.")

        t_packing = get_dtype_packing(dtype)
        local_num_tokens = num_tokens // ep_size

        # `bt` is the outer token tile size used for routing/comm and output tiling.
        # It must not exceed the local token count and must evenly divide it.
        # `bts` is the token tile size used inside expert_ffn for HBM<->VMEM staging and
        # inner GEMM batching, along the *per-expert* token dimension (dyn_sz after routing/A2A).
        #
        # Note: for ep_size>1 and top_k>1, a local expert can receive more than `bt` tokens
        # in a single `bt` tile (up to `bt * ep_size` across all devices). Keeping `bts <= bt`
        # forces small GEMM M-tiles in decode (where local_num_tokens can be tiny), which can
        # significantly hurt performance. We therefore allow `bts` to exceed `bt`, up to the
        # per-expert upper bound of `bt * ep_size`.
        bt = min(self.bt, local_num_tokens)
        bt = math.gcd(bt, local_num_tokens)
        max_bts = bt * ep_size
        bts = bt if self.bts is None else min(self.bts, max_bts)
        btc = min(self.btc, bts)
        if bts % btc != 0:
            raise ValueError(f"Expected {bts=} to be divisible by {btc=}.")

        bd1c = self.bd1c
        bfc = self.bfc
        if quant_block_k is not None:
            # bd1c/bfc must be multiples of the quantization group size, but no
            # longer forced to exactly one group.  Allowing larger compute tiles
            # drastically reduces HLO size (and thus XLA compile time) because
            # the Python for-loops over bd1c/bfc are statically unrolled.
            min_bd1c = quant_block_k * t_packing
            bd1c = max(bd1c, min_bd1c)
            bd1c -= bd1c % min_bd1c  # align down to multiple
            min_bfc = quant_block_k
            bfc = max(bfc, min_bfc)
            bfc -= bfc % min_bfc

        bf = self.bf
        if intermediate_size is not None and intermediate_size % bf != 0:
            # Joint search: each bf candidate must also admit a feasible bfc,
            # since quant_block_k can make some (bf, bfc) pairs impossible.
            reduced = False
            for bf_candidate in range(bf - 128, 0, -128):
                if intermediate_size % bf_candidate != 0:
                    continue
                bfc_candidate = min(bfc, bf_candidate)
                while bfc_candidate > 128 and (
                    bf_candidate % bfc_candidate != 0
                    or (quant_block_k is not None and bfc_candidate % quant_block_k != 0)
                ):
                    bfc_candidate -= 128
                if bf_candidate % bfc_candidate == 0 and (
                    quant_block_k is None or bfc_candidate % quant_block_k == 0
                ):
                    bf = bf_candidate
                    bfc = bfc_candidate
                    reduced = True
                    break
            if not reduced:
                quant_info = f" with {quant_block_k=}" if quant_block_k is not None else ""
                raise ValueError(
                    f"Cannot find a valid bf (multiple of 128) that divides "
                    f"{intermediate_size=} with a feasible bfc{quant_info}."
                )

        bse = bf if self.bse is None else self.bse

        return FusedMoEBlockConfig(
            bt=bt,
            bts=bts,
            bf=bf,
            bd1=self.bd1,
            bd2=self.bd2,
            btc=btc,
            bfc=bfc,
            bd1c=bd1c,
            bd2c=self.bd2c,
            bse=bse,
        )

    def tree_flatten(self):
        # Store values as aux data so configs behave like static leaves for JAX.
        bts = 0 if self.bts is None else int(self.bts)
        return (), (
            self.bt,
            self.bf,
            self.bd1,
            self.bd2,
            self.btc,
            self.bfc,
            self.bd1c,
            self.bd2c,
            self.bse,
            bts,
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        del children
        if len(aux_data) == 9:
            bt, bf, bd1, bd2, btc, bfc, bd1c, bd2c, bse = aux_data
            bts = None
        else:
            bt, bf, bd1, bd2, btc, bfc, bd1c, bd2c, bse, bts = aux_data
            bts = None if bts == 0 else int(bts)
        return cls(
            bt=bt, bf=bf, bd1=bd1, bd2=bd2, btc=btc, bfc=bfc, bd1c=bd1c, bd2c=bd2c, bse=bse, bts=bts
        )

    def as_kwargs(self) -> dict[str, int]:
        out = {
            "bt": self.bt,
            "bts": self.bt if self.bts is None else int(self.bts),
            "bf": self.bf,
            "bd1": self.bd1,
            "bd2": self.bd2,
            "btc": self.btc,
            "bfc": self.bfc,
            "bd1c": self.bd1c,
            "bd2c": self.bd2c,
            "bse": self.bse,
        }
        return out


def align_to(x, a):
    return cdiv(x, a) * a


def _pad128(x):
    """Round up to nearest multiple of 128 (TPU DMA alignment)."""
    return ((x + 127) // 128) * 128


def get_dtype_packing(dtype):
    bits = jnp.dtype(dtype).itemsize * 8
    return 32 // bits


def broadcast_minor(src, shape):
    if src.shape == shape:
        return src
    assert src.shape[:-1] == shape[:-1]
    assert src.shape[-1] % 128 == 0
    target_minor = align_to(shape[-1], src.shape[-1])
    # no-op concatenation.
    return jnp.concatenate([src for _ in range(target_minor // src.shape[-1])], axis=-1)[
        ..., : shape[-1]
    ]


def swigluoai(
    gate: jax.Array, up: jax.Array, *, alpha: float = 1.702, limit: float = 7.0
) -> jax.Array:
    """Activation used in some models such as GPT-OSS."""
    gate = jnp.clip(gate, max=limit)
    up = jnp.clip(up, min=-limit, max=limit)
    glu = gate * jax.nn.sigmoid(alpha * gate)
    return (up + 1.0) * glu


def activation_fn(acc1, acc3, act_fn):
    if act_fn == "silu":
        return jax.nn.silu(acc1) * acc3
    elif act_fn == "gelu":
        return jax.nn.gelu(acc1) * acc3
    elif act_fn == "swigluoai":
        return swigluoai(acc1, acc3)
    else:
        raise RuntimeError(f"Unsupported activation function: {act_fn}")


def validate_fused_moe_block_config(
    *,
    num_tokens: int,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
    dtype: jnp.dtype,
    ep_size: int,
    quant_block_k: int | None,
    block_config: FusedMoEBlockConfig,
) -> None:
    """Validate a (post-override) block config against kernel constraints."""
    if hidden_size % 128 != 0 or intermediate_size % 128 != 0:
        raise ValueError(f"Expected {hidden_size=} and {intermediate_size=} to be aligned to 128.")
    if num_tokens % ep_size != 0:
        raise ValueError(f"Expected {num_tokens=} to be aligned to {ep_size=}.")
    if num_experts % ep_size != 0:
        raise ValueError(f"Expected {num_experts=} to be aligned to {ep_size=}.")
    if not (0 < top_k <= num_experts):
        raise ValueError(f"Expected {top_k=} to be in range (0, {num_experts=}].")

    t_packing = get_dtype_packing(dtype)
    tile_align = t_packing * 128
    local_num_tokens = num_tokens // ep_size

    bt = block_config.bt
    bts = bt if block_config.bts is None else block_config.bts
    bf = block_config.bf
    bd1 = block_config.bd1
    bd2 = block_config.bd2
    btc = block_config.btc
    bfc = block_config.bfc
    bd1c = block_config.bd1c
    bd2c = block_config.bd2c
    bse = block_config.bse

    if local_num_tokens % t_packing != 0:
        raise ValueError(f"Expected {local_num_tokens=} to be aligned to {t_packing=}.")
    if bt % t_packing != 0:
        raise ValueError(f"Expected {bt=} to be aligned to {t_packing=}.")
    # bt=2,4 are allowed for small-batch decode (e.g. local_num_tokens=2 when
    # ep_size=32); for prefill bt must be a multiple of 8 to keep the tuned
    # config search space manageable.
    if not (bt in (2, 4) or bt % 8 == 0):
        raise ValueError("Expected bt to be 2, 4, or a multiple of 8.")
    if local_num_tokens % bt != 0:
        raise ValueError(f"Expected {local_num_tokens=} to be divisible by {bt=}.")
    # A local expert can receive up to `bt * ep_size` tokens (one per token across all devices).
    # `bts` tiles this per-expert token dimension and may exceed `bt`.
    if bts > bt * ep_size:
        raise ValueError(f"Expected {bts=} to be <= {bt * ep_size=} (per-expert upper bound).")
    if not (0 < btc <= bts):
        raise ValueError(f"Expected {btc=} to satisfy 0 < btc <= bts (got {bts=}).")
    if bts % btc != 0:
        raise ValueError(f"Expected {bts=} to be divisible by {btc=}.")

    if bf % 128 != 0:
        raise ValueError(f"Expected {bf=} to be aligned to 128.")
    if intermediate_size % bf != 0:
        raise ValueError(f"Expected {intermediate_size=} to be aligned to {bf=}.")
    if bfc % 128 != 0:
        raise ValueError(f"Expected {bfc=} to be aligned to 128.")
    if bf % bfc != 0:
        raise ValueError(f"Expected {bf=} to be aligned to {bfc=}.")
    if bse % 128 != 0:
        raise ValueError(f"Expected {bse=} to be aligned to 128.")

    if bd1 % tile_align != 0 or bd2 % tile_align != 0:
        raise ValueError(f"Expected {bd1=} and {bd2=} to be aligned to {tile_align=}.")
    if bd1c % tile_align != 0:
        raise ValueError(f"Expected {bd1c=} to be aligned to {tile_align=}.")
    if bd2c % tile_align != 0:
        raise ValueError(f"Expected {bd2c=} to be aligned to {tile_align=}.")
    if bd1 % bd1c != 0:
        raise ValueError(f"Expected {bd1=} to be aligned to {bd1c=}.")
    if bd2 % bd2c != 0:
        raise ValueError(f"Expected {bd2=} to be aligned to {bd2c=}.")
    if hidden_size % bd1 != 0 or hidden_size % bd2 != 0:
        raise ValueError(f"Expected {hidden_size=} to be aligned to {bd1=} and {bd2=}.")

    if quant_block_k is not None:
        if quant_block_k <= 0:
            raise ValueError(f"Expected {quant_block_k=} to be non-negative.")
        if quant_block_k % 128 != 0:
            raise ValueError(f"Expected {quant_block_k=} to be aligned to 128.")
        if hidden_size % quant_block_k != 0:
            raise ValueError(f"Expected {hidden_size=} to be aligned to {quant_block_k=}.")
        if intermediate_size % quant_block_k != 0:
            raise ValueError(f"Expected {intermediate_size=} to be aligned to {quant_block_k=}.")
        if bd1c % (quant_block_k * t_packing) != 0:
            raise ValueError(
                f"Expected {bd1c=} to be a multiple of {quant_block_k * t_packing=} when quantized."
            )
        if bfc % quant_block_k != 0:
            raise ValueError(
                f"Expected {bfc=} to be a multiple of {quant_block_k=} when quantized."
            )


def ref_moe(
    tokens: jax.Array,  # (num_tokens, hidden_size)
    w1: jax.Array,  # (num_experts, hidden_size, intermediate_size)
    w2: jax.Array,  # (num_experts, intermediate_size, hidden_size)
    w3: jax.Array,  # (num_experts, hidden_size, intermediate_size)
    gating_output: jax.Array,  # (num_tokens, num_experts)
    top_k: int,
    *,
    use_grouped_topk: bool = False,
    num_groups: int = 1,
    top_k_groups: int = 1,
    bias: jax.Array | None = None,
    renormalize_topk_logits: bool = False,
    routed_scaling_factor: float | None = None,
    act_fn: str = "silu",
    quant_block_k: int | None = None,
    w1_scale: (
        jax.Array | None
    ) = None,  # F32(num_experts, hidden_size // quant_block_k, scale_dim2, scale_dim3)
    w2_scale: (
        jax.Array | None
    ) = None,  # F32(num_experts, intermediate_size // quant_block_k, scale_dim2, scale_dim3)
    w3_scale: (
        jax.Array | None
    ) = None,  # F32(num_experts, hidden_size // quant_block_k, scale_dim2, scale_dim3)
    b1: jax.Array | None = None,  # F32(num_experts, 1, intermediate_size)
    b2: jax.Array | None = None,  # F32(num_experts, 1, hidden_size)
    b3: jax.Array | None = None,  # F32(num_experts, 1, intermediate_size)
    w1_shared: jax.Array | None = None,  # (hidden_size, se_intermediate_size) [Gate]
    w2_shared: jax.Array | None = None,  # (se_intermediate_size, hidden_size) [Down]
    w3_shared: jax.Array | None = None,  # (hidden_size, se_intermediate_size) [Up]
    # NOTE: Shared-expert weights use per-column scaling (axis=0 quantization in
    # `quantize_tensor`), so these scales are (1, 1, out_features).
    w1_shared_scale: jax.Array | None = None,  # (1, 1, se_inter)
    w2_shared_scale: jax.Array | None = None,  # (1, 1, hidden_size)
    w3_shared_scale: jax.Array | None = None,  # (1, 1, se_inter)
):
    n_tokens = tokens.shape[0]  # num_tokens
    num_experts = gating_output.shape[-1]

    # Compute gating scores for all experts
    gating_logits_f32 = gating_output.astype(jnp.float32)

    routing_scores = (
        gating_logits_f32 + jnp.expand_dims(bias.astype(jnp.float32), 0)
        if bias is not None
        else gating_logits_f32
    )

    if use_grouped_topk:
        assert num_experts % num_groups == 0
        experts_per_group = num_experts // num_groups
        reshaped_routing_scores = routing_scores.reshape(n_tokens, num_groups, experts_per_group)

        if bias is not None:
            top2_vals, _ = lax.top_k(reshaped_routing_scores, 2)
            group_scores = jnp.sum(top2_vals, axis=-1)
        else:
            group_scores = jnp.max(reshaped_routing_scores, axis=-1)

        group_mask_accum = jnp.zeros((n_tokens, num_groups), dtype=jnp.bool_)
        temp_group_scores = group_scores
        group_iota = jax.lax.broadcasted_iota(jnp.int32, (n_tokens, num_groups), 1)

        for _ in range(top_k_groups):
            curr_max_group_idx = jnp.argmax(temp_group_scores, axis=1, keepdims=True)
            curr_mask = group_iota == curr_max_group_idx
            group_mask_accum = jnp.logical_or(group_mask_accum, curr_mask)
            temp_group_scores = jnp.where(curr_mask, -jnp.float32(jnp.inf), temp_group_scores)

        expert_mask = jnp.repeat(
            jnp.expand_dims(group_mask_accum, axis=2), experts_per_group, axis=2
        ).reshape(n_tokens, num_experts)

        routing_scores = jnp.where(expert_mask, routing_scores, -jnp.float32(jnp.inf))

    # Select top-k experts per token
    _, top_k_indices = lax.top_k(routing_scores, top_k)
    top_k_logits = jnp.take_along_axis(gating_logits_f32, top_k_indices, axis=-1)

    if renormalize_topk_logits:
        top_k_logits = top_k_logits / jnp.sum(top_k_logits, axis=-1, keepdims=True)

    if routed_scaling_factor is not None:
        top_k_logits *= routed_scaling_factor

    t_outputs = []
    hidden_size, intermediate_size = w1.shape[-2:]

    # Process each token individually
    for i in range(n_tokens):
        curr_token = jnp.expand_dims(tokens[i], axis=0)  # [1, hidden_size]
        assigned_expert_ids = top_k_indices[i]  # [top_k] - indices of selected experts for token i
        tok_expert_act = []

        # Process each selected expert for the current token
        for expert_id in assigned_expert_ids:
            # Get expert weights
            expert_w1 = w1[expert_id].astype(jnp.float32)
            expert_w3 = w3[expert_id].astype(jnp.float32)
            if w1_scale is not None:
                expert_w1 *= jnp.repeat(w1_scale[expert_id, :, 0], quant_block_k, axis=0)[
                    :hidden_size
                ]
            if w3_scale is not None:
                expert_w3 *= jnp.repeat(w3_scale[expert_id, :, 0], quant_block_k, axis=0)[
                    :hidden_size
                ]
            expert_weight_2 = w2[expert_id].astype(jnp.float32)  # [intermediate_size, hidden_size]
            if w2_scale is not None:
                expert_weight_2 *= jnp.repeat(w2_scale[expert_id, :, 0], quant_block_k, axis=0)[
                    :intermediate_size
                ]

            # First linear layer (gate/up projections).
            gmm1_w1_proj = curr_token @ expert_w1  # [1, intermediate_size]
            gmm1_w3_proj = curr_token @ expert_w3  # [1, intermediate_size]
            if b1 is not None:
                gmm1_w1_proj += b1[expert_id : expert_id + 1, 0]
            if b3 is not None:
                gmm1_w3_proj += b3[expert_id : expert_id + 1, 0]

            # Apply gated activation: activation(gate) * up
            act = activation_fn(gmm1_w1_proj, gmm1_w3_proj, act_fn)

            # Second linear layer (down projection)
            gmm_2_out = act @ expert_weight_2  # [1, hidden_size]
            if b2 is not None:
                gmm_2_out += b2[expert_id : expert_id + 1, 0]
            tok_expert_act.append(gmm_2_out)

        # Combine outputs from all selected experts
        experts_act = jnp.concatenate(tok_expert_act, axis=0)  # [top_k, hidden_size]

        # Weighted sum using top-k gating weights
        top_k_weights = top_k_logits[i]  # [top_k]
        top_k_weights = jnp.expand_dims(top_k_weights, axis=1)  # [top_k, 1]
        weighted_output = jnp.sum(
            experts_act * top_k_weights, axis=0, keepdims=True
        )  # [1, hidden_size]

        t_outputs.append(weighted_output.astype(tokens.dtype))

    moe_output = jnp.concatenate(t_outputs, axis=0)  # [actual_num_tokens, hidden_size]

    if w1_shared is not None:
        se_w1_gate = w1_shared.astype(jnp.float32)
        se_w1_up = w3_shared.astype(jnp.float32)

        if w1_shared_scale is not None:
            assert w1_shared_scale.shape == (1, 1, w1_shared.shape[1]), w1_shared_scale.shape
            se_w1_gate *= w1_shared_scale[0, 0, :][None, :]

        if w3_shared_scale is not None:
            assert w3_shared_scale.shape == (1, 1, w3_shared.shape[1]), w3_shared_scale.shape
            se_w1_up *= w3_shared_scale[0, 0, :][None, :]

        gate_out = tokens.astype(jnp.float32) @ se_w1_gate
        up_out = tokens.astype(jnp.float32) @ se_w1_up

        act = activation_fn(gate_out, up_out, act_fn)

        se_w2 = w2_shared.astype(jnp.float32)
        if w2_shared_scale is not None:
            assert w2_shared_scale.shape == (1, 1, w2_shared.shape[1]), w2_shared_scale.shape
            se_w2 *= w2_shared_scale[0, 0, :][None, :]

        se_output = act @ se_w2

        return moe_output + se_output.astype(moe_output.dtype)

    return moe_output


def get_ep_size(mesh: jax.sharding.Mesh, dp_axis_name, tp_axis_name):
    assert len(mesh.shape) == 2, "Only 2D mesh supported: ('data', 'tensor')."
    dp_size = mesh.shape[dp_axis_name]
    tp_size = mesh.shape[tp_axis_name]
    return dp_size * tp_size


def _fused_ep_moe_kernel(
    # Input
    tokens_hbm,  # (local_num_tokens, t_packing, hidden_size // t_packing)
    w1_hbm,  # (local_num_experts, hidden_size, intermediate_size)
    w2_hbm,  # (local_num_experts, intermediate_size, hidden_size)
    w3_hbm,  # (local_num_experts, hidden_size, intermediate_size)
    # TODO(jevinjiang): We choose F32 scale for easier slicing. The extra
    # latency should be hidden in the pipeline overlapping. But is there a better
    # way to do this?
    w1_scale_hbm,  # None | F32(local_num_experts, cdiv(hidden_size, quant_block_k), 1, intermediate_size)
    w2_scale_hbm,  # None | F32(local_num_experts, cdiv(intermediate_size, quant_block_k), 1, hidden_size)
    w3_scale_hbm,  # None | F32(local_num_experts, cdiv(hidden_size, quant_block_k), 1, intermediate_size)
    b1_hbm,  # None | F32(local_num_experts, 1, intermediate_size)
    b2_hbm,  # None | F32(local_num_experts, 1, hidden_size)
    b3_hbm,  # None | F32(local_num_experts, 1, intermediate_size)
    topk_weights_hbm,  # (local_num_tokens, top_k)
    topk_ids_hbm,  # (local_num_tokens, top_k)
    a2a_s_x2_hbm,  # (2, align_to(bt * num_devices, bts), t_packing, hidden_size // t_packing)
    a2a_s_acc_x2_hbm,  # (2, align_to(bt * num_devices, bts), t_packing, hidden_size // t_packing)
    a2a_g_hbm,  # (num_experts, bt, t_packing, hidden_size // t_packing)
    w1_shared_hbm,  # None | (hidden_size, se_intermediate_size)
    w3_shared_hbm,  # None | (hidden_size, se_intermediate_size)
    w2_shared_hbm,  # None | (se_intermediate_size, hidden_size)
    w1_shared_scale_hbm,  # None | (1, 1, se_inter)
    w3_shared_scale_hbm,  # None | (1, 1, se_inter)
    w2_shared_scale_hbm,  # None | (1, 1, hidden_size)
    metadata_starts_hbm,  # None | (num_bt, 1, padded_num_experts) int32
    metadata_sizes_hbm,  # None | (num_bt, 1, padded_num_experts) int32
    metadata_d2e_counts_hbm,  # None | (num_bt, num_devices, 1, padded_num_experts) int32
    # Output
    output_hbm,  # (local_num_tokens, hidden_size)
    # Scratch
    t2e_routing_x2_smem,  # (2, bt, padded_top_k)
    d2e_count_x2_smem,  # (2, num_devices, 1, padded_num_experts)
    expert_offsets_x2_smem,  # (2, 2, padded_num_experts): <bt_sem_id> x (a2a_s/a2a_g)
    expert_starts_x2_smem,  # (2, 1, padded_num_experts)
    expert_sizes_x2_smem,  # (2, 1, padded_num_experts)
    a2a_s_sends_x2_smem,  # <e_sem_id> (expert_buffer_count,)
    ### Accumulation for gathered tokens:
    a2a_g_acc_vmem,  # (1, top_k, acc_bt, t_packing, hidden_size // t_packing)
    ### Expert weight double buffering:
    b_topk_weights_x2_vmem,  # <bt_sem_id> (2, bt, padded_top_k)
    b_topk_ids_x2_vmem,  # <bt_sem_id> (2, bt, padded_top_k)
    b_output_x2_vmem,  # (2, bt, hidden_size)
    b_w1_x2_vmem,  # <bw_sem_id> (2, t_packing, bd1 // t_packing, bf)
    b_w3_x2_vmem,  # <bw_sem_id> (2, t_packing, bd1 // t_packing, bf)
    b_w2_x2_vmem,  # <bw_sem_id> (2, t_packing, bf, bd2 // t_packing)
    b_w1_scale_x2_vmem,  # None | <bw_sem_id> (2, t_packing, bd1 // t_packing // quant_block_k, 1, bf)
    b_w3_scale_x2_vmem,  # None | <bw_sem_id> (2, t_packing, bd1 // t_packing // quant_block_k, 1, bf)
    b_w2_scale_x2_vmem,  # None | <bw_sem_id> (2, t_packing, bf // quant_block_k, 1, bd2 // t_packing)
    b_b1_x2_vmem,  # None | <bw_sem_id> (2, 1, bf)
    b_b3_x2_vmem,  # None | <bw_sem_id> (2, 1, bf)
    b_b2_x2_vmem,  # None | <bw_sem_id> (2, t_packing, 1, bd2 // t_packing)
    b_acc_vmem,  # F32(2, align_to(bt * num_devices, bts), bf) or 4D when disabled
    b_stage_x2_vmem,  # <token_buf_id> (2, bts, t_packing, bd1 // t_packing)
    a2a_s_acc_stage_x3_vmem,  # <acc_buf_id> (3, bts, t_packing, bd2 // t_packing)
    b_x_2d_vmem,  # None | (t_packing, align_to(bt * num_devices, bts), bd1 // t_packing)
    b_res_2d_vmem,  # None | (t_packing, align_to(bt * num_devices, bts), bd2 // t_packing)
    b_se_tokens_vmem,  # None | (2, 2, bt, t_packing, bd1 // t_packing) [Input Buffer: bt ping-pong x bd1-slice ping-pong]
    b_se_w1_x2_vmem,  # <sew_sem_id> (2, t_packing, bd1 // t_packing, bf)
    b_se_w3_x2_vmem,  # <sew_sem_id> (2, t_packing, bd1 // t_packing, bf)
    b_se_w2_x2_vmem,  # <sew_sem_id> (2, t_packing, bf, bd2 // t_packing)
    b_se_w1_scale_all,  # None | <sew_sem_id> (1, 1, se_inter_size)
    b_se_w3_scale_all,  # None | <sew_sem_id> (1, 1, se_inter_size)
    b_se_w2_scale_all,  # None | <sew_sem_id> (1, 1, hidden_size)
    b_se_acc_vmem,  # None | F32(2, bt, hidden_size)
    ### Semaphores:
    token_stage_x2_sems,  # DMA(2,): <token_buf_id>
    acc_stage_x3_sems,  # DMA(3,): <acc_buf_id>
    local_sems,  # DMA(2, N): weight ping-pong semaphores (plus gating/output and shared-expert staging)
    send_x2_sems,  # <e_sem_id> (expert_buffer_count,)
    recv_x2_sems,  # <e_sem_id> (expert_buffer_count,)
    gather_send_x2_sems,  # <e_sem_id> (expert_buffer_count,)
    gather_local_x2_sems,  # None | <e_sem_id> (expert_buffer_count,): ring-buffer local gathers
    a2a_gather_sem,
    a2a_acc_sems,  # DMA(2,): <acc buf_id>
    barrier_sem,
    *,
    top_k: int,
    dp_axis_name: str,
    tp_axis_name: str,
    act_fn: str,
    # Profiling / ablation flags (reserved; no-op in this branch).
    disable_a2a: bool = False,
    disable_dynamic_ffn1: bool = False,
    disable_dynamic_ffn2: bool = False,
    disable_weight_load: bool = False,
    disable_a2a_s_tile_read: bool = False,
    disable_a2a_s_acc_tile_write: bool = False,
    disable_shared_expert: bool = False,
    disable_all_reduce_metadata: bool = False,
    disable_sync_barrier: bool = False,
    use_jax_allreduce_metadata: bool = True,
    vmem_2d_tile_relayout: bool = True,
    vmem_packed_sublane_transpose: bool = True,
    quant_block_k: int | None = None,
    # Kernel tuning params.
    bt: int,  # Outer token tile size (output tiling).
    bf: int,  # Block size of intermediate_size.
    bd1: int,  # Block size of hidden_size in w1.
    bd2: int,  # Block size of hidden_size in w2.
    bts: int,  # Token staging tile size inside expert_ffn.
    btc: int,  # Compute size of block tokens for active expert.
    bfc: int,  # Compute size of block intermediate_size.
    bd1c: int,  # Compute size of block hidden_size.
    bd2c: int,  # Compute size of block hidden_size.
    bse: int,  # Block size for SE intermediate_size.
):
    dp_rank = lax.axis_index(dp_axis_name)
    tp_rank = lax.axis_index(tp_axis_name)
    tp_size = lax.axis_size(tp_axis_name)
    dp_size = lax.axis_size(dp_axis_name)
    my_id = dp_rank * tp_size + tp_rank
    num_devices = tp_size * dp_size
    local_num_tokens = tokens_hbm.shape[0]
    local_num_experts, intermediate_size, hidden_size = w2_hbm.shape
    expert_buffer_count = a2a_s_x2_hbm.shape[0]
    assert expert_buffer_count >= 1
    assert a2a_s_acc_x2_hbm.shape[0] == expert_buffer_count
    assert expert_buffer_count <= local_num_experts
    # Ring-buffer A2A: fewer a2a slots than local experts, so a slot is refilled by
    # expert `local_e_id + expert_buffer_count` within the same bt tile.
    use_a2a_ring_buffer = expert_buffer_count < local_num_experts
    assert not use_a2a_ring_buffer or expert_buffer_count >= 2, expert_buffer_count
    assert (gather_local_x2_sems is not None) == use_a2a_ring_buffer
    assert b_output_x2_vmem.shape[1] == bt, (b_output_x2_vmem.shape[1], bt)
    assert local_num_tokens % bt == 0, (local_num_tokens, bt)
    num_bt = local_num_tokens // bt
    a2a_max_tokens = a2a_s_acc_x2_hbm.shape[1]
    num_experts = a2a_g_hbm.shape[0]
    padded_num_experts = d2e_count_x2_smem.shape[-1]
    padded_top_k = t2e_routing_x2_smem.shape[-1]
    assert padded_num_experts == align_to(num_experts, 128)
    assert padded_top_k == align_to(top_k, 128)

    t_dtype = tokens_hbm.dtype
    t_packing = get_dtype_packing(t_dtype)
    assert a2a_g_hbm.dtype == t_dtype
    assert w1_hbm.dtype == w2_hbm.dtype
    assert w3_hbm.dtype == w2_hbm.dtype

    assert bd1 % bd1c == 0
    assert bd2 % bd2c == 0
    assert bf % bfc == 0
    assert hidden_size % t_packing == 0
    assert bd1 % t_packing == 0
    assert bd2 % t_packing == 0
    assert bd1c % t_packing == 0
    assert bd2c % t_packing == 0

    assert bts % btc == 0
    assert bts <= bt * num_devices

    h_per_t_packing = hidden_size // t_packing
    assert tokens_hbm.shape[-1] == h_per_t_packing
    bd1_per_t_packing = bd1 // t_packing
    bd2_per_t_packing = bd2 // t_packing
    bd1c_per_t_packing = bd1c // t_packing
    bd2c_per_t_packing = bd2c // t_packing

    if quant_block_k is not None:
        assert quant_block_k % 128 == 0
        assert bd1c_per_t_packing % quant_block_k == 0
        assert bfc % quant_block_k == 0
        assert bd1 % quant_block_k == 0
        assert bf % quant_block_k == 0
        assert bd1_per_t_packing % quant_block_k == 0
        assert h_per_t_packing % quant_block_k == 0

    num_bf = cdiv(intermediate_size, bf)
    num_bd1 = cdiv(hidden_size, bd1)
    num_bd2 = cdiv(hidden_size, bd2)

    se_inter_size = 0
    se_total_blocks = 0
    if w1_shared_hbm is not None:
        se_inter_size = w2_shared_hbm.shape[0]
        se_total_blocks = cdiv(se_inter_size, bse)

    def get_mesh_device_id(ep_rank):
        dp_rank = ep_rank // tp_size
        tp_rank = ep_rank % tp_size
        return (dp_rank, tp_rank)

    local_e_is_pow2 = local_num_experts > 0 and (local_num_experts & (local_num_experts - 1)) == 0
    local_e_shift = int(math.log2(local_num_experts)) if local_e_is_pow2 else 0
    local_e_mask = jnp.int32(local_num_experts - 1)

    def _mosaic_unpack_sublane_tile(x_3d):
        return jnp.transpose(x_3d, (1, 0, 2))

    def _mosaic_pack_sublane_tile(x_p0, x_p1):
        return jnp.transpose(jnp.stack([x_p0, x_p1], axis=0), (1, 0, 2))

    def sync_barrier():
        if disable_sync_barrier:
            return
        # Full mesh barrier (matches epic/integrate-fused-moe). The previous
        # "signal right + wait 1" is only a neighbor fence (not a global barrier)
        # and can lead to rare deadlocks when subsequent comm assumes all peers
        # reached the same phase.
        for i in range(num_devices):
            pl.semaphore_signal(
                barrier_sem,
                device_id=get_mesh_device_id(i),
                device_id_type=pl.DeviceIdType.MESH,
            )
        pl.semaphore_wait(barrier_sem, num_devices)

    def start_fetch_topk(*, bt_id, priority=0):
        bt_sem_id = bt_id & jnp.int32(1)
        bt_start = bt_id * bt
        local_num_tokens = topk_weights_hbm.shape[0]
        topk_bits = jnp.dtype(topk_weights_hbm.dtype).itemsize * 8
        tile0 = math.gcd(256 // topk_bits, local_num_tokens)
        bt_size = bt
        bt_start = pl.multiple_of(bt_start, tile0)
        pltpu.make_async_copy(
            src_ref=topk_weights_hbm.at[pl.ds(bt_start, bt_size)],
            dst_ref=b_topk_weights_x2_vmem.at[bt_sem_id, pl.ds(0, bt_size)],
            sem=local_sems.at[bt_sem_id, 13],
        ).start(priority=priority)

        pltpu.make_async_copy(
            src_ref=topk_ids_hbm.at[pl.ds(bt_start, bt_size)],
            dst_ref=b_topk_ids_x2_vmem.at[bt_sem_id, pl.ds(0, bt_size)],
            sem=local_sems.at[bt_sem_id, 13],
        ).start(priority=priority)

    def wait_fetch_topk(*, bt_id):
        bt_sem_id = bt_id & jnp.int32(1)
        pltpu.make_async_copy(
            src_ref=b_topk_weights_x2_vmem.at[bt_sem_id],
            dst_ref=b_topk_weights_x2_vmem.at[bt_sem_id],
            sem=local_sems.at[bt_sem_id, 13],
        ).wait()

        pltpu.make_async_copy(
            src_ref=b_topk_ids_x2_vmem.at[bt_sem_id],
            dst_ref=b_topk_ids_x2_vmem.at[bt_sem_id],
            sem=local_sems.at[bt_sem_id, 13],
        ).wait()

    def all_reduce_metadata(*, bt_id, bt_sem_id, t2e_routing, starts, sizes):
        send_sem = send_x2_sems.at[0]
        recv_sem = recv_x2_sems.at[0]

        if use_jax_allreduce_metadata and metadata_starts_hbm is not None:
            metadata_starts_sem = local_sems.at[bt_sem_id, 14]
            metadata_sizes_sem = local_sems.at[bt_sem_id, 15]
            metadata_counts_sem = local_sems.at[bt_sem_id, 16]
            metadata_offsets_sem = local_sems.at[bt_sem_id, 17]
            metadata_routing_sem = local_sems.at[bt_sem_id, 18]

            def _copy_precomputed(
                d2e_count_vmem,
                offsets_vmem,
                starts_vmem,
                sizes_vmem,
            ):
                offsets_vmem[...] = jnp.zeros_like(offsets_vmem)

                starts_load = pltpu.async_copy(
                    src_ref=metadata_starts_hbm.at[bt_id],
                    dst_ref=starts_vmem,
                    sem=metadata_starts_sem,
                )
                sizes_load = pltpu.async_copy(
                    src_ref=metadata_sizes_hbm.at[bt_id],
                    dst_ref=sizes_vmem,
                    sem=metadata_sizes_sem,
                )
                d2e_count_load = pltpu.async_copy(
                    src_ref=metadata_d2e_counts_hbm.at[bt_id],
                    dst_ref=d2e_count_vmem,
                    sem=metadata_counts_sem,
                )

                offsets_copy = pltpu.async_copy(
                    src_ref=offsets_vmem,
                    dst_ref=expert_offsets_x2_smem.at[bt_sem_id],
                    sem=metadata_offsets_sem,
                )
                t2e_routing_copy = pltpu.async_copy(
                    src_ref=b_topk_ids_x2_vmem.at[bt_sem_id],
                    dst_ref=t2e_routing_x2_smem.at[bt_sem_id],
                    sem=metadata_routing_sem,
                )

                starts_load.wait()
                sizes_load.wait()
                d2e_count_load.wait()

                starts_copy = pltpu.async_copy(
                    src_ref=starts_vmem,
                    dst_ref=expert_starts_x2_smem.at[bt_sem_id],
                    sem=metadata_starts_sem,
                )
                sizes_copy = pltpu.async_copy(
                    src_ref=sizes_vmem,
                    dst_ref=expert_sizes_x2_smem.at[bt_sem_id],
                    sem=metadata_sizes_sem,
                )
                d2e_count_copy = pltpu.async_copy(
                    src_ref=d2e_count_vmem,
                    dst_ref=d2e_count_x2_smem.at[bt_sem_id],
                    sem=metadata_counts_sem,
                )

                t2e_routing_copy.wait()
                d2e_count_copy.wait()
                offsets_copy.wait()
                starts_copy.wait()
                sizes_copy.wait()

            pl.run_scoped(
                _copy_precomputed,
                pltpu.VMEM(d2e_count_x2_smem.shape[1:], d2e_count_x2_smem.dtype),
                pltpu.VMEM(expert_offsets_x2_smem.shape[1:], expert_offsets_x2_smem.dtype),
                pltpu.VMEM(expert_starts_x2_smem.shape[1:], expert_starts_x2_smem.dtype),
                pltpu.VMEM(expert_sizes_x2_smem.shape[1:], expert_sizes_x2_smem.dtype),
            )
            return

        # Local-only metadata path for profiling. Not correct for multi-device routing;
        # only use when A2A is disabled (or on ep_size=1).
        if disable_all_reduce_metadata:

            def _local_metadata(
                t2e_routing_vmem,
                d2e_count_vmem,
                offsets_vmem,
                starts_vmem,
                sizes_vmem,
            ):
                offsets_vmem[...] = jnp.zeros_like(offsets_vmem)
                t2e_routing_vmem[...] = t2e_routing
                starts_vmem[...] = starts
                sizes_vmem[...] = sizes
                d2e_count_vmem[...] = jnp.zeros_like(d2e_count_vmem)
                d2e_count_vmem[my_id] = sizes

                offsets_copy = pltpu.async_copy(
                    src_ref=offsets_vmem,
                    dst_ref=expert_offsets_x2_smem.at[bt_sem_id],
                    sem=send_sem,
                )
                t2e_routing_copy = pltpu.async_copy(
                    src_ref=t2e_routing_vmem,
                    dst_ref=t2e_routing_x2_smem.at[bt_sem_id],
                    sem=send_sem,
                )
                starts_copy = pltpu.async_copy(
                    src_ref=starts_vmem,
                    dst_ref=expert_starts_x2_smem.at[bt_sem_id],
                    sem=send_sem,
                )
                sizes_copy = pltpu.async_copy(
                    src_ref=sizes_vmem,
                    dst_ref=expert_sizes_x2_smem.at[bt_sem_id],
                    sem=send_sem,
                )
                d2e_count_copy = pltpu.async_copy(
                    src_ref=d2e_count_vmem,
                    dst_ref=d2e_count_x2_smem.at[bt_sem_id],
                    sem=send_sem,
                )

                t2e_routing_copy.wait()
                d2e_count_copy.wait()
                offsets_copy.wait()
                starts_copy.wait()
                sizes_copy.wait()

            pl.run_scoped(
                _local_metadata,
                pltpu.VMEM(t2e_routing_x2_smem.shape[1:], t2e_routing_x2_smem.dtype),
                pltpu.VMEM(d2e_count_x2_smem.shape[1:], d2e_count_x2_smem.dtype),
                pltpu.VMEM(expert_offsets_x2_smem.shape[1:], expert_offsets_x2_smem.dtype),
                pltpu.VMEM(expert_starts_x2_smem.shape[1:], expert_starts_x2_smem.dtype),
                pltpu.VMEM(expert_sizes_x2_smem.shape[1:], expert_sizes_x2_smem.dtype),
            )
            return

        # Allgather to collect per-device sizes, then local prefix-sum to compute
        # `starts` and global `sizes`.
        def _all_reduce_metadata(
            t2e_routing_vmem,
            d2e_count_vmem,
            offsets_vmem,
            starts_vmem,
            sizes_vmem,
        ):
            offsets_vmem[...] = jnp.zeros_like(offsets_vmem)
            # TODO(jevinjiang): check how slow is VMEM -> SMEM.
            offsets_copy = pltpu.async_copy(
                src_ref=offsets_vmem,
                dst_ref=expert_offsets_x2_smem.at[bt_sem_id],
                sem=send_sem,
            )
            t2e_routing_vmem[...] = t2e_routing
            t2e_routing_copy = pltpu.async_copy(
                src_ref=t2e_routing_vmem,
                dst_ref=t2e_routing_x2_smem.at[bt_sem_id],
                sem=send_sem,
            )

            d2e_count_vmem[...] = jnp.zeros_like(d2e_count_vmem)
            d2e_count_vmem[my_id] = sizes

            sync_barrier()
            # Fast path for power-of-two device counts: recursive doubling
            # allgather in O(log2(num_devices)) rounds.
            if num_devices > 0 and (num_devices & (num_devices - 1)) == 0:
                rounds = int(math.log2(num_devices))
                for round_id in range(rounds):
                    sync_barrier()

                    chunk = 1 << round_id
                    chunk_i32 = jnp.int32(chunk)
                    peer_id = my_id ^ chunk_i32

                    send_start = (my_id >> round_id) << round_id
                    recv_start = (peer_id >> round_id) << round_id

                    pltpu.make_async_remote_copy(
                        src_ref=d2e_count_vmem.at[
                            pl.ds(send_start, chunk), pl.ds(0, 1), pl.ds(0, padded_num_experts)
                        ],
                        dst_ref=d2e_count_vmem.at[
                            pl.ds(send_start, chunk), pl.ds(0, 1), pl.ds(0, padded_num_experts)
                        ],
                        send_sem=send_sem,
                        recv_sem=recv_sem,
                        device_id=get_mesh_device_id(peer_id),
                        device_id_type=pl.DeviceIdType.MESH,
                    ).start()

                    recv_ref = d2e_count_vmem.at[
                        pl.ds(recv_start, chunk), pl.ds(0, 1), pl.ds(0, padded_num_experts)
                    ]
                    pltpu.make_async_copy(src_ref=recv_ref, dst_ref=recv_ref, sem=recv_sem).wait()

                    send_ref = d2e_count_vmem.at[
                        pl.ds(send_start, chunk), pl.ds(0, 1), pl.ds(0, padded_num_experts)
                    ]
                    pltpu.make_async_copy(src_ref=send_ref, dst_ref=send_ref, sem=send_sem).wait()
            else:
                for step in range(1, num_devices):
                    peer_id = (my_id + step) % num_devices
                    pltpu.make_async_remote_copy(
                        src_ref=d2e_count_vmem.at[my_id, pl.ds(0, 1), pl.ds(0, padded_num_experts)],
                        dst_ref=d2e_count_vmem.at[my_id, pl.ds(0, 1), pl.ds(0, padded_num_experts)],
                        send_sem=send_sem,
                        recv_sem=recv_sem,
                        device_id=get_mesh_device_id(peer_id),
                        device_id_type=pl.DeviceIdType.MESH,
                    ).start()

                    src_peer = (my_id + num_devices - step) % num_devices
                    recv_ref = d2e_count_vmem.at[
                        src_peer, pl.ds(0, 1), pl.ds(0, padded_num_experts)
                    ]
                    pltpu.make_async_copy(src_ref=recv_ref, dst_ref=recv_ref, sem=recv_sem).wait()

                    send_ref = d2e_count_vmem.at[my_id, pl.ds(0, 1), pl.ds(0, padded_num_experts)]
                    pltpu.make_async_copy(src_ref=send_ref, dst_ref=send_ref, sem=send_sem).wait()

            # Ensure all peers completed their sends before using gathered sizes.
            sync_barrier()

            reduced_sizes = jnp.zeros_like(sizes)
            reduced_starts = jnp.zeros_like(starts)
            for dev_id in range(num_devices):
                dev_sizes = d2e_count_vmem[dev_id]
                reduced_sizes += dev_sizes
                reduced_starts += lax.select(dev_id < my_id, dev_sizes, jnp.zeros_like(dev_sizes))

            starts_vmem[...] = reduced_starts
            sizes_vmem[...] = reduced_sizes

            starts_copy = pltpu.async_copy(
                src_ref=starts_vmem,
                dst_ref=expert_starts_x2_smem.at[bt_sem_id],
                sem=send_sem,
            )
            sizes_copy = pltpu.async_copy(
                src_ref=sizes_vmem,
                dst_ref=expert_sizes_x2_smem.at[bt_sem_id],
                sem=send_sem,
            )
            d2e_count_copy = pltpu.async_copy(
                src_ref=d2e_count_vmem,
                dst_ref=d2e_count_x2_smem.at[bt_sem_id],
                sem=send_sem,
            )

            t2e_routing_copy.wait()
            d2e_count_copy.wait()
            offsets_copy.wait()
            starts_copy.wait()
            sizes_copy.wait()

        pl.run_scoped(
            _all_reduce_metadata,
            pltpu.VMEM(t2e_routing_x2_smem.shape[1:], t2e_routing_x2_smem.dtype),
            pltpu.VMEM(d2e_count_x2_smem.shape[1:], d2e_count_x2_smem.dtype),
            pltpu.VMEM(expert_offsets_x2_smem.shape[1:], expert_offsets_x2_smem.dtype),
            pltpu.VMEM(expert_starts_x2_smem.shape[1:], expert_starts_x2_smem.dtype),
            pltpu.VMEM(expert_sizes_x2_smem.shape[1:], expert_sizes_x2_smem.dtype),
        )

    def start_a2a_scatter(*, bt_sem_id, e_sem_id, local_e_id, bt_start):
        if disable_a2a:
            return

        # Counting the number of remote sends from the current device.
        # Use `lax.fori_loop` to avoid unrolling `bt` (huge MLIR / slow compile).
        def _scatter_one(
            t_id, send_sz, e_sem_id=e_sem_id, local_e_id=local_e_id, bt_start=bt_start
        ):
            src_t_id = bt_start + t_id
            for k_id in range(top_k):
                e_id = t2e_routing_x2_smem[bt_sem_id, t_id, k_id]
                is_valid = e_id >= 0
                e_id_safe = lax.select(is_valid, e_id, jnp.int32(0))
                if local_e_is_pow2:
                    e_local_idx = e_id_safe & local_e_mask
                    recv_id = e_id_safe >> local_e_shift
                else:
                    e_local_idx = e_id_safe % local_num_experts
                    recv_id = e_id_safe // local_num_experts
                is_active_expert = is_valid & (e_local_idx == local_e_id)
                offset = expert_offsets_x2_smem[bt_sem_id, 0, e_id_safe]
                sz = lax.select(is_active_expert, jnp.int32(1), jnp.int32(0))
                is_local = recv_id == my_id
                local_sz = lax.select(is_local, sz, jnp.int32(0))
                remote_sz = lax.select(is_local, jnp.int32(0), sz)
                send_sz += remote_sz
                expert_offsets_x2_smem[bt_sem_id, 0, e_id_safe] = offset + local_sz + remote_sz
                start = expert_starts_x2_smem[bt_sem_id, 0, e_id_safe] + offset

                @pl.when(local_sz != 0)
                def _local_copy(
                    src_t_id=src_t_id, start=start, local_sz=local_sz, e_sem_id=e_sem_id
                ):
                    pltpu.make_async_copy(
                        src_ref=tokens_hbm.at[pl.ds(src_t_id, local_sz)],
                        dst_ref=a2a_s_x2_hbm.at[e_sem_id, pl.ds(start, local_sz)],
                        sem=recv_x2_sems.at[e_sem_id],
                    ).start()

                @pl.when(remote_sz != 0)
                def _remote_copy(
                    src_t_id=src_t_id,
                    start=start,
                    remote_sz=remote_sz,
                    e_sem_id=e_sem_id,
                    recv_id=recv_id,
                ):
                    pltpu.make_async_remote_copy(
                        src_ref=tokens_hbm.at[pl.ds(src_t_id, remote_sz)],
                        dst_ref=a2a_s_x2_hbm.at[e_sem_id, pl.ds(start, remote_sz)],
                        send_sem=send_x2_sems.at[e_sem_id],
                        recv_sem=recv_x2_sems.at[e_sem_id],
                        device_id=get_mesh_device_id(recv_id),
                        device_id_type=pl.DeviceIdType.MESH,
                    ).start()

            return send_sz

        send_sz = lax.fori_loop(
            0,
            bt,
            _scatter_one,
            jnp.int32(0),
            unroll=False,
        )
        a2a_s_sends_x2_smem[e_sem_id] = send_sz

    def start_a2a_scatter_batch(*, bt_sem_id, bt_start):
        if disable_a2a:
            return jnp.int32(bt * top_k)
        for slot in range(expert_buffer_count):
            a2a_s_sends_x2_smem[slot] = jnp.int32(0)

        def _scatter_one_batch(t_id, total_routed, bt_start=bt_start):
            src_t_id = bt_start + t_id
            for k_id in range(top_k):
                e_id = t2e_routing_x2_smem[bt_sem_id, t_id, k_id]
                is_valid = e_id >= 0
                e_id_safe = lax.select(is_valid, e_id, jnp.int32(0))
                if local_e_is_pow2:
                    e_sem_id_k = e_id_safe & local_e_mask
                    recv_id = e_id_safe >> local_e_shift
                else:
                    e_sem_id_k = e_id_safe % jnp.int32(local_num_experts)
                    recv_id = e_id_safe // local_num_experts
                offset = expert_offsets_x2_smem[bt_sem_id, 0, e_id_safe]
                sz = lax.select(is_valid, jnp.int32(1), jnp.int32(0))
                total_routed += sz
                is_local = recv_id == my_id
                local_sz = lax.select(is_local, sz, jnp.int32(0))
                remote_sz = lax.select(is_local, jnp.int32(0), sz)
                expert_offsets_x2_smem[bt_sem_id, 0, e_id_safe] = offset + sz
                start = expert_starts_x2_smem[bt_sem_id, 0, e_id_safe] + offset
                cur_sends = a2a_s_sends_x2_smem[e_sem_id_k]
                a2a_s_sends_x2_smem[e_sem_id_k] = cur_sends + remote_sz

                @pl.when(local_sz != 0)
                def _local_copy(
                    src_t_id=src_t_id, start=start, local_sz=local_sz, e_sem_id_k=e_sem_id_k
                ):
                    pltpu.make_async_copy(
                        src_ref=tokens_hbm.at[pl.ds(src_t_id, local_sz)],
                        dst_ref=a2a_s_x2_hbm.at[e_sem_id_k, pl.ds(start, local_sz)],
                        sem=recv_x2_sems.at[e_sem_id_k],
                    ).start()

                @pl.when(remote_sz != 0)
                def _remote_copy(
                    src_t_id=src_t_id,
                    start=start,
                    remote_sz=remote_sz,
                    e_sem_id_k=e_sem_id_k,
                    recv_id=recv_id,
                ):
                    pltpu.make_async_remote_copy(
                        src_ref=tokens_hbm.at[pl.ds(src_t_id, remote_sz)],
                        dst_ref=a2a_s_x2_hbm.at[e_sem_id_k, pl.ds(start, remote_sz)],
                        send_sem=send_x2_sems.at[e_sem_id_k],
                        recv_sem=recv_x2_sems.at[e_sem_id_k],
                        device_id=get_mesh_device_id(recv_id),
                        device_id_type=pl.DeviceIdType.MESH,
                    ).start()

            return total_routed

        return lax.fori_loop(0, bt, _scatter_one_batch, jnp.int32(0), unroll=False)

    def wait_a2a_scatter_recv(*, bt_sem_id, e_sem_id, local_e_id):
        if disable_a2a:
            return
        e_id = my_id * local_num_experts + local_e_id
        sz = expert_sizes_x2_smem[bt_sem_id, 0, e_id]

        @pl.when(sz != 0)
        def _():
            # Dummy wait using the dynamic receive size.
            ref = a2a_s_x2_hbm.at[e_sem_id, pl.ds(0, sz)]
            pltpu.make_async_copy(
                src_ref=ref,
                dst_ref=ref,
                sem=recv_x2_sems.at[e_sem_id],
            ).wait()

    def wait_a2a_scatter_send(*, bt_sem_id, e_sem_id, local_e_id):
        if disable_a2a:
            return
        scatter_send_sz = a2a_s_sends_x2_smem[e_sem_id]
        should_wait = scatter_send_sz != 0

        @pl.when(should_wait)
        def _():
            # Dummy wait using the dynamic send size.
            ref = a2a_s_x2_hbm.at[e_sem_id, pl.ds(0, scatter_send_sz)]
            pltpu.make_async_copy(
                src_ref=ref,
                dst_ref=ref,
                sem=send_x2_sems.at[e_sem_id],
            ).wait()

    def start_a2a_gather(*, bt_sem_id, e_sem_id, local_e_id):
        if disable_a2a:
            return
        my_e_id = my_id * local_num_experts + local_e_id
        start = 0
        src_ref = a2a_s_acc_x2_hbm
        for recv_id in range(num_devices):
            sz = d2e_count_x2_smem[bt_sem_id, recv_id, 0, my_e_id]
            is_local = recv_id == my_id
            local_sz = lax.select(is_local, sz, 0)
            remote_sz = lax.select(is_local, 0, sz)

            @pl.when(local_sz != 0)
            def _local_copy(
                start=start,
                local_sz=local_sz,
                my_e_id=my_e_id,
                e_sem_id=e_sem_id,
            ):
                pltpu.make_async_copy(
                    src_ref=src_ref.at[e_sem_id, pl.ds(start, local_sz)],
                    dst_ref=a2a_g_hbm.at[my_e_id, pl.ds(0, local_sz)],
                    # With a ring buffer the source slot is refilled by a later expert,
                    # so this copy gets a per-slot semaphore that is waited before then
                    # (see `wait_a2a_gather_local`).
                    sem=(
                        gather_local_x2_sems.at[e_sem_id] if use_a2a_ring_buffer else a2a_gather_sem
                    ),
                ).start()

            @pl.when(remote_sz != 0)
            def _remote_copy(
                start=start,
                remote_sz=remote_sz,
                my_e_id=my_e_id,
                e_sem_id=e_sem_id,
                recv_id=recv_id,
            ):
                pltpu.make_async_remote_copy(
                    src_ref=src_ref.at[e_sem_id, pl.ds(start, remote_sz)],
                    dst_ref=a2a_g_hbm.at[my_e_id, pl.ds(0, remote_sz)],
                    send_sem=gather_send_x2_sems.at[e_sem_id],
                    recv_sem=a2a_gather_sem,
                    device_id=get_mesh_device_id(recv_id),
                    device_id_type=pl.DeviceIdType.MESH,
                ).start()

            start += sz

    def wait_a2a_gather_send(*, bt_sem_id, e_sem_id, local_e_id):
        if disable_a2a:
            return
        is_valid = jnp.logical_and(local_e_id >= 0, local_e_id < local_num_experts)
        my_e_id = my_id * local_num_experts + lax.select(is_valid, local_e_id, 0)
        sz = expert_sizes_x2_smem[bt_sem_id, 0, my_e_id]
        local_sz = d2e_count_x2_smem[bt_sem_id, my_id, 0, my_e_id]
        remote_sz = lax.select(is_valid, sz - local_sz, 0)

        @pl.when(remote_sz != 0)
        def _():
            # Use the gather source buffer as the wait anchor; its 2nd dim is sized
            # for the full a2a staging region (can exceed `bt`).
            ref = a2a_s_acc_x2_hbm.at[e_sem_id, pl.ds(0, remote_sz)]
            pltpu.make_async_copy(
                src_ref=ref,
                dst_ref=ref,
                sem=gather_send_x2_sems.at[e_sem_id],
            ).wait()

    def wait_a2a_gather_local(*, bt_sem_id, e_sem_id, local_e_id):
        # Ring-buffer path only: wait for the local gather copy out of
        # `a2a_s_acc_x2_hbm[e_sem_id]` before the slot is rewritten by the next expert
        # that uses it, and before `acc_and_store_output` reads `a2a_g_hbm`.
        if disable_a2a:
            return
        is_valid = jnp.logical_and(local_e_id >= 0, local_e_id < local_num_experts)
        my_e_id = my_id * local_num_experts + lax.select(is_valid, local_e_id, 0)
        local_sz = d2e_count_x2_smem[bt_sem_id, my_id, 0, my_e_id]
        local_sz = lax.select(is_valid, local_sz, 0)

        @pl.when(local_sz != 0)
        def _():
            ref = a2a_g_hbm.at[my_e_id, pl.ds(0, local_sz)]
            pltpu.make_async_copy(
                src_ref=ref,
                dst_ref=ref,
                sem=gather_local_x2_sems.at[e_sem_id],
            ).wait()

    def wait_a2a_gather_recv_all(*, bt_sem_id, total_routed=None):
        if disable_a2a:
            return

        # `a2a_gather_sem` is signaled once per (expert -> this device) copy in the
        # gather phase. When invalid/padding tokens are present, this count can
        # vary by device, so we must only wait for copies that actually exist.
        #
        # We conservatively wait once for every expert that has nonzero tokens
        # routed from `my_id` (local copies for local experts and remote receives
        # for remote experts both signal the same `a2a_gather_sem` on this device).
        # With a ring buffer the local copies signal `gather_local_x2_sems` instead
        # and are waited by `wait_a2a_gather_local`, so local experts are skipped.
        def _wait_per_expert():
            def _wait_one_expert(e_id, _):
                sz = d2e_count_x2_smem[bt_sem_id, my_id, 0, e_id]
                if use_a2a_ring_buffer:
                    is_local_e = jnp.logical_and(
                        e_id >= my_id * local_num_experts,
                        e_id < (my_id + 1) * local_num_experts,
                    )
                    sz = lax.select(is_local_e, jnp.int32(0), sz)

                @pl.when(sz != 0)
                def _():
                    ref = a2a_g_hbm.at[e_id, pl.ds(0, sz)]
                    pltpu.make_async_copy(
                        src_ref=ref,
                        dst_ref=ref,
                        sem=a2a_gather_sem,
                    ).wait()

                return None

            lax.fori_loop(0, num_experts, _wait_one_expert, None, unroll=False)

        if vmem_packed_sublane_transpose and total_routed is not None and num_experts >= top_k:
            all_valid = total_routed == jnp.int32(bt * top_k)

            @pl.when(all_valid)
            def _():
                ref = a2a_g_hbm.at[pl.ds(0, top_k), pl.ds(0, bt)]
                pltpu.make_async_copy(
                    src_ref=ref,
                    dst_ref=ref,
                    sem=a2a_gather_sem,
                ).wait()

            @pl.when(jnp.logical_not(all_valid))
            def _():
                _wait_per_expert()

        else:
            _wait_per_expert()

    def start_fetch_and_wait_se_scales():
        if w1_shared_hbm is None:
            return
        if w1_shared_scale_hbm is not None:
            w1_shared_scale_copy = pltpu.make_async_copy(
                src_ref=w1_shared_scale_hbm, dst_ref=b_se_w1_scale_all, sem=local_sems.at[0, 10]
            )
            w1_shared_scale_copy.start()
            w1_shared_scale_copy.wait()
        if w3_shared_scale_hbm is not None:
            w3_shared_scale_copy = pltpu.make_async_copy(
                src_ref=w3_shared_scale_hbm, dst_ref=b_se_w3_scale_all, sem=local_sems.at[0, 11]
            )
            w3_shared_scale_copy.start()
            w3_shared_scale_copy.wait()
        if w2_shared_scale_hbm is not None:
            w2_shared_scale_copy = pltpu.make_async_copy(
                src_ref=w2_shared_scale_hbm, dst_ref=b_se_w2_scale_all, sem=local_sems.at[0, 12]
            )
            w2_shared_scale_copy.start()
            w2_shared_scale_copy.wait()

    def start_fetch_bw1(local_e_id, bw1_sem_id, bf_id, bd1_id):
        if disable_weight_load:
            return
        for p in range(t_packing):
            offset = p * h_per_t_packing + bd1_id * bd1_per_t_packing
            pltpu.make_async_copy(
                src_ref=w1_hbm.at[
                    local_e_id,
                    pl.ds(offset, bd1_per_t_packing),
                    pl.ds(bf_id * bf, bf),
                ],
                dst_ref=b_w1_x2_vmem.at[bw1_sem_id, p],
                sem=local_sems.at[bw1_sem_id, 1],
            ).start()
            if w1_scale_hbm is not None:
                assert quant_block_k is not None
                scale_dim2 = pl.ds(0, 1)
                scale_dim3 = pl.ds(bf_id * bf, bf)
                pltpu.make_async_copy(
                    src_ref=w1_scale_hbm.at[
                        local_e_id,
                        pl.ds(
                            offset // quant_block_k,
                            bd1_per_t_packing // quant_block_k,
                        ),
                        scale_dim2,
                        scale_dim3,
                    ],
                    dst_ref=b_w1_scale_x2_vmem.at[bw1_sem_id, p],
                    sem=local_sems.at[bw1_sem_id, 1],
                ).start()
        if b1_hbm is not None:

            @pl.when(bd1_id == 0)
            def _():
                pltpu.make_async_copy(
                    src_ref=b1_hbm.at[local_e_id, pl.ds(0, 1), pl.ds(bf_id * bf, bf)],
                    dst_ref=b_b1_x2_vmem.at[bf_id % 2],
                    sem=local_sems.at[bw1_sem_id, 1],
                ).start()

    def start_fetch_bw2(local_e_id, bw2_sem_id, bf_id, bd2_id):
        if disable_weight_load:
            return
        for p in range(t_packing):
            offset = p * h_per_t_packing + bd2_id * bd2_per_t_packing
            pltpu.make_async_copy(
                src_ref=w2_hbm.at[
                    local_e_id,
                    pl.ds(bf_id * bf, bf),
                    pl.ds(offset, bd2_per_t_packing),
                ],
                dst_ref=b_w2_x2_vmem.at[bw2_sem_id, p],
                sem=local_sems.at[bw2_sem_id, 2],
            ).start()
            if w2_scale_hbm is not None:
                assert quant_block_k is not None
                w2_scale_dim2 = pl.ds(0, 1)
                w2_scale_dim3 = pl.ds(offset, bd2_per_t_packing)
                pltpu.make_async_copy(
                    src_ref=w2_scale_hbm.at[
                        local_e_id,
                        pl.ds(bf_id * bf // quant_block_k, bf // quant_block_k),
                        w2_scale_dim2,
                        w2_scale_dim3,
                    ],
                    dst_ref=b_w2_scale_x2_vmem.at[bw2_sem_id, p],
                    sem=local_sems.at[bw2_sem_id, 2],
                ).start()
            if b2_hbm is not None and bf_id == 0:
                pltpu.make_async_copy(
                    src_ref=b2_hbm.at[local_e_id, pl.ds(0, 1), pl.ds(offset, bd2_per_t_packing)],
                    dst_ref=b_b2_x2_vmem.at[bd2_id % 2, p],
                    sem=local_sems.at[bw2_sem_id, 2],
                ).start()

    def start_fetch_bw3(local_e_id, bw3_sem_id, bf_id, bd3_id):
        if disable_weight_load:
            return
        for p in range(t_packing):
            offset = p * h_per_t_packing + bd3_id * bd1_per_t_packing
            pltpu.make_async_copy(
                src_ref=w3_hbm.at[
                    local_e_id,
                    pl.ds(offset, bd1_per_t_packing),
                    pl.ds(bf_id * bf, bf),
                ],
                dst_ref=b_w3_x2_vmem.at[bw3_sem_id, p],
                sem=local_sems.at[bw3_sem_id, 3],
            ).start()
            if w3_scale_hbm is not None:
                assert quant_block_k is not None
                w3_scale_dim2 = pl.ds(0, 1)
                w3_scale_dim3 = pl.ds(bf_id * bf, bf)
                pltpu.make_async_copy(
                    src_ref=w3_scale_hbm.at[
                        local_e_id,
                        pl.ds(
                            offset // quant_block_k,
                            bd1_per_t_packing // quant_block_k,
                        ),
                        w3_scale_dim2,
                        w3_scale_dim3,
                    ],
                    dst_ref=b_w3_scale_x2_vmem.at[bw3_sem_id, p],
                    sem=local_sems.at[bw3_sem_id, 3],
                ).start()
        if b3_hbm is not None:

            @pl.when(bd3_id == 0)
            def _():
                pltpu.make_async_copy(
                    src_ref=b3_hbm.at[local_e_id, pl.ds(0, 1), pl.ds(bf_id * bf, bf)],
                    dst_ref=b_b3_x2_vmem.at[bf_id % 2],
                    sem=local_sems.at[bw3_sem_id, 3],
                ).start()

    def wait_fetch_bw1(local_e_id, bw1_sem_id, bf_id, bd1_id):
        del local_e_id
        if disable_weight_load:
            return
        pltpu.make_async_copy(
            src_ref=b_w1_x2_vmem.at[bw1_sem_id],
            dst_ref=b_w1_x2_vmem.at[bw1_sem_id],
            sem=local_sems.at[bw1_sem_id, 1],
        ).wait()
        if w1_scale_hbm is not None:
            pltpu.make_async_copy(
                src_ref=b_w1_scale_x2_vmem.at[bw1_sem_id],
                dst_ref=b_w1_scale_x2_vmem.at[bw1_sem_id],
                sem=local_sems.at[bw1_sem_id, 1],
            ).wait()
        if b1_hbm is not None:

            @pl.when(bd1_id == 0)
            def _():
                pltpu.make_async_copy(
                    src_ref=b_b1_x2_vmem.at[bf_id % 2],
                    dst_ref=b_b1_x2_vmem.at[bf_id % 2],
                    sem=local_sems.at[bw1_sem_id, 1],
                ).wait()

    def wait_fetch_bw2(local_e_id, bw2_sem_id, bf_id, bd2_id):
        del local_e_id
        if disable_weight_load:
            return
        pltpu.make_async_copy(
            src_ref=b_w2_x2_vmem.at[bw2_sem_id],
            dst_ref=b_w2_x2_vmem.at[bw2_sem_id],
            sem=local_sems.at[bw2_sem_id, 2],
        ).wait()
        if w2_scale_hbm is not None:
            pltpu.make_async_copy(
                src_ref=b_w2_scale_x2_vmem.at[bw2_sem_id],
                dst_ref=b_w2_scale_x2_vmem.at[bw2_sem_id],
                sem=local_sems.at[bw2_sem_id, 2],
            ).wait()
        if b2_hbm is not None and bf_id == 0:
            pltpu.make_async_copy(
                src_ref=b_b2_x2_vmem.at[bd2_id % 2],
                dst_ref=b_b2_x2_vmem.at[bd2_id % 2],
                sem=local_sems.at[bw2_sem_id, 2],
            ).wait()

    def wait_fetch_bw3(local_e_id, bw3_sem_id, bf_id, bd3_id):
        del local_e_id
        if disable_weight_load:
            return
        pltpu.make_async_copy(
            src_ref=b_w3_x2_vmem.at[bw3_sem_id],
            dst_ref=b_w3_x2_vmem.at[bw3_sem_id],
            sem=local_sems.at[bw3_sem_id, 3],
        ).wait()
        if w3_scale_hbm is not None:
            pltpu.make_async_copy(
                src_ref=b_w3_scale_x2_vmem.at[bw3_sem_id],
                dst_ref=b_w3_scale_x2_vmem.at[bw3_sem_id],
                sem=local_sems.at[bw3_sem_id, 3],
            ).wait()
        if b3_hbm is not None:

            @pl.when(bd3_id == 0)
            def _():
                pltpu.make_async_copy(
                    src_ref=b_b3_x2_vmem.at[bf_id % 2],
                    dst_ref=b_b3_x2_vmem.at[bf_id % 2],
                    sem=local_sems.at[bw3_sem_id, 3],
                ).wait()

    def start_fetch_se_tokens_slice(*, bt_start, bt_sem_id, bd1_idx, buf_id):
        if w1_shared_hbm is None or disable_shared_expert:
            return
        bd1_start = bd1_idx * bd1_per_t_packing
        src_ref = tokens_hbm.at[
            pl.ds(bt_start, bt),
            pl.ds(0, t_packing),
            pl.ds(bd1_start, bd1_per_t_packing),
        ]

        # Use static semaphore indices; dynamic selection on the 2nd axis of
        # `local_sems` can cause Mosaic scheduling issues / deadlocks.
        @pl.when(buf_id == 0)
        def _():
            pltpu.make_async_copy(
                src_ref=src_ref,
                dst_ref=b_se_tokens_vmem.at[
                    bt_sem_id,
                    0,
                    pl.ds(0, bt),
                    pl.ds(0, t_packing),
                    pl.ds(0, bd1_per_t_packing),
                ],
                sem=local_sems.at[bt_sem_id, 8],
            ).start()

        @pl.when(buf_id != 0)
        def _():
            pltpu.make_async_copy(
                src_ref=src_ref,
                dst_ref=b_se_tokens_vmem.at[
                    bt_sem_id,
                    1,
                    pl.ds(0, bt),
                    pl.ds(0, t_packing),
                    pl.ds(0, bd1_per_t_packing),
                ],
                sem=local_sems.at[bt_sem_id, 9],
            ).start()

    def wait_fetch_se_tokens_slice(*, bt_sem_id, buf_id):
        if w1_shared_hbm is None:
            return

        @pl.when(buf_id == 0)
        def _():
            ref = b_se_tokens_vmem.at[bt_sem_id, 0]
            pltpu.make_async_copy(
                src_ref=ref,
                dst_ref=ref,
                sem=local_sems.at[bt_sem_id, 8],
            ).wait()

        @pl.when(buf_id != 0)
        def _():
            ref = b_se_tokens_vmem.at[bt_sem_id, 1]
            pltpu.make_async_copy(
                src_ref=ref,
                dst_ref=ref,
                sem=local_sems.at[bt_sem_id, 9],
            ).wait()

    def start_fetch_se_tokens(bt_id):
        if w1_shared_hbm is None or disable_shared_expert:
            return
        bt_sem_id = bt_id & 1
        bt_start = bt_id * bt
        start_fetch_se_tokens_slice(
            bt_start=bt_start,
            bt_sem_id=bt_sem_id,
            bd1_idx=jnp.int32(0),
            buf_id=jnp.int32(0),
        )

    def wait_fetch_se_tokens(bt_id):
        if w1_shared_hbm is None or disable_shared_expert:
            return
        bt_sem_id = bt_id & 1
        wait_fetch_se_tokens_slice(bt_sem_id=bt_sem_id, buf_id=jnp.int32(0))

    def start_fetch_se_w1(grp_sem_id, block_id, bd1_idx):
        if w1_shared_hbm is None or disable_shared_expert:
            return

        sem = local_sems.at[grp_sem_id, 5]
        for p in range(t_packing):
            offset = p * h_per_t_packing + bd1_idx * bd1_per_t_packing
            pltpu.make_async_copy(
                src_ref=w1_shared_hbm.at[
                    pl.ds(offset, bd1_per_t_packing), pl.ds(block_id * bse, bse)
                ],
                dst_ref=b_se_w1_x2_vmem.at[grp_sem_id, p],
                sem=sem,
            ).start()

    def wait_fetch_se_w1(grp_sem_id):
        if w1_shared_hbm is None or disable_shared_expert:
            return

        sem = local_sems.at[grp_sem_id, 5]

        pltpu.make_async_copy(
            src_ref=b_se_w1_x2_vmem.at[grp_sem_id],
            dst_ref=b_se_w1_x2_vmem.at[grp_sem_id],
            sem=sem,
        ).wait()

    def start_fetch_se_w3(grp_sem_id, block_id, bd1_idx):
        if w3_shared_hbm is None or disable_shared_expert:
            return

        sem = local_sems.at[grp_sem_id, 7]
        for p in range(t_packing):
            offset = p * h_per_t_packing + bd1_idx * bd1_per_t_packing
            pltpu.make_async_copy(
                src_ref=w3_shared_hbm.at[
                    pl.ds(offset, bd1_per_t_packing), pl.ds(block_id * bse, bse)
                ],
                dst_ref=b_se_w3_x2_vmem.at[grp_sem_id, p],
                sem=sem,
            ).start()

    def wait_fetch_se_w3(grp_sem_id):
        if w3_shared_hbm is None or disable_shared_expert:
            return

        sem = local_sems.at[grp_sem_id, 7]

        # Wait Weight
        pltpu.make_async_copy(
            src_ref=b_se_w3_x2_vmem.at[grp_sem_id],
            dst_ref=b_se_w3_x2_vmem.at[grp_sem_id],
            sem=sem,
        ).wait()

    def start_fetch_se_w2(grp_sem_id, block_id, bd2_idx):
        if w2_shared_hbm is None or disable_shared_expert:
            return

        sem = local_sems.at[grp_sem_id, 6]
        for p in range(t_packing):
            offset = p * h_per_t_packing + bd2_idx * bd2_per_t_packing
            pltpu.make_async_copy(
                src_ref=w2_shared_hbm.at[
                    pl.ds(block_id * bse, bse), pl.ds(offset, bd2_per_t_packing)
                ],
                dst_ref=b_se_w2_x2_vmem.at[grp_sem_id, p],
                sem=sem,
            ).start()

    def wait_fetch_se_w2(grp_sem_id):
        if w2_shared_hbm is None or disable_shared_expert:
            return

        sem = local_sems.at[grp_sem_id, 6]

        # Wait Weight
        pltpu.make_async_copy(
            src_ref=b_se_w2_x2_vmem.at[grp_sem_id],
            dst_ref=b_se_w2_x2_vmem.at[grp_sem_id],
            sem=sem,
        ).wait()

    def dynamic_ffn1(
        t_vmem,
        w1_vmem,
        w1_scale_vmem,
        b1_vmem,
        w3_vmem,
        w3_scale_vmem,
        b3_vmem,
        acc1_vmem,
        acc3_vmem,
        dyn_sz,
        should_init,
        bf_id,
        t_2d_vmem=None,
        fuse_act: bool = False,
    ):
        token_tile = t_vmem.shape[0]
        assert t_vmem.shape == (token_tile, t_packing, bd1 // t_packing)
        assert w1_vmem.shape == (t_packing, bd1_per_t_packing, bf)
        assert w3_vmem.shape == (t_packing, bd1_per_t_packing, bf)
        assert acc1_vmem.shape == acc3_vmem.shape == (token_tile, bf)
        assert bd1 % (t_packing * 128) == 0, (bd1, t_packing)
        assert bd1c % (t_packing * 128) == 0, (bd1c, t_packing)
        assert bd1_per_t_packing % bd1c_per_t_packing == 0
        if w1_scale_vmem is not None:
            assert w1_scale_vmem.shape == (
                t_packing,
                bd1_per_t_packing // quant_block_k,
                1,
                bf,
            )
            assert bd1c_per_t_packing % quant_block_k == 0
        if w3_scale_vmem is not None:
            assert w3_scale_vmem.shape == (
                t_packing,
                bd1_per_t_packing // quant_block_k,
                1,
                bf,
            )
            assert bd1c_per_t_packing % quant_block_k == 0

        # Number of scale groups per bd1c compute tile (1 when not quantized).
        n_sg = bd1c_per_t_packing // quant_block_k if quant_block_k is not None else 1
        sg_k = quant_block_k if quant_block_k is not None else bd1c_per_t_packing
        sg_unroll = n_sg
        num_bd1c = cdiv(bd1, bd1c)

        dyn_sz_i32 = dyn_sz.astype(jnp.int32)
        num_loops = lax.select(dyn_sz_i32 > 0, (dyn_sz_i32 + (btc - 1)) // btc, 0)

        def compute_tile(btc_id, is_init_mode):
            for bd1c_id in range(num_bd1c):
                k_slice_bd1c = pl.ds(
                    bd1c_id * bd1c_per_t_packing,
                    bd1c_per_t_packing,
                )
                t_unpacked_bd1c = None
                if (
                    vmem_packed_sublane_transpose
                    and t_packing == 2
                    and not (w1_scale_vmem is not None and n_sg > 1)
                    and not (t_2d_vmem is not None and bf_id > 0)
                ):
                    t_unpacked_bd1c = _mosaic_unpack_sublane_tile(
                        t_vmem[pl.ds(btc_id * btc, btc), :, k_slice_bd1c]
                    )
                    if t_2d_vmem is not None and bf_id == 0:
                        for p_init in range(t_packing):
                            t_2d_vmem[
                                p_init,
                                pl.ds(btc_id * btc, btc),
                                k_slice_bd1c,
                            ] = t_unpacked_bd1c[p_init]
                elif (
                    t_2d_vmem is not None and bf_id == 0 and w1_scale_vmem is not None and n_sg > 1
                ):
                    # Populate the bf-resident 2D cache once on bf_id == 0 so both
                    # bf_id == 0 and bf_id > 0 read directly from t_2d_vmem.
                    if vmem_packed_sublane_transpose and t_packing == 2:
                        t_unpacked_sg = _mosaic_unpack_sublane_tile(
                            t_vmem[pl.ds(btc_id * btc, btc), :, k_slice_bd1c]
                        )
                        for p_init in range(t_packing):
                            t_2d_vmem[
                                p_init,
                                pl.ds(btc_id * btc, btc),
                                k_slice_bd1c,
                            ] = t_unpacked_sg[p_init]
                    else:
                        for p_init in range(t_packing):
                            t_2d_vmem[
                                p_init,
                                pl.ds(btc_id * btc, btc),
                                k_slice_bd1c,
                            ] = t_vmem[pl.ds(btc_id * btc, btc), p_init, k_slice_bd1c]

                for p_id in range(t_packing):
                    is_last_step = (
                        is_init_mode
                        and fuse_act
                        and (bd1c_id == num_bd1c - 1)
                        and (p_id == t_packing - 1)
                    )
                    if w1_scale_vmem is not None and n_sg > 1:
                        # Quantized path with multiple scale groups per tile.
                        # Use lax.fori_loop instead of Python for-loop to avoid
                        # static unrolling which explodes HLO size and VMEM usage.
                        for bfc_id in range(cdiv(bf, bfc)):
                            base_sg = bd1c_id * n_sg

                            def _ffn1_sg_body(
                                sg_id,
                                carry,
                                bfc_id=bfc_id,
                                base_sg=base_sg,
                                p_id=p_id,
                                bd1c_id=bd1c_id,
                            ):
                                acc1, acc3 = carry
                                sg_offset = sg_id * sg_k
                                k_slice = pl.ds(
                                    bd1c_id * bd1c_per_t_packing + sg_offset,
                                    sg_k,
                                )
                                if t_2d_vmem is not None:
                                    t_g = t_2d_vmem[
                                        p_id,
                                        pl.ds(btc_id * btc, btc),
                                        k_slice,
                                    ]
                                elif vmem_packed_sublane_transpose and t_packing == 2:
                                    t_g = _mosaic_unpack_sublane_tile(
                                        t_vmem[
                                            pl.ds(btc_id * btc, btc),
                                            :,
                                            k_slice,
                                        ]
                                    )[p_id]
                                else:
                                    t_g = t_vmem[
                                        pl.ds(btc_id * btc, btc),
                                        p_id,
                                        k_slice,
                                    ]
                                w_g_slices = (
                                    p_id,
                                    k_slice,
                                    pl.ds(bfc_id * bfc, bfc),
                                )
                                d1 = jnp.dot(
                                    t_g,
                                    w1_vmem[*w_g_slices],
                                    preferred_element_type=jnp.float32,
                                )
                                global_sg = base_sg + sg_id
                                # Use pl.ds for traced global_sg index.
                                s1 = w1_scale_vmem[
                                    p_id,
                                    pl.ds(global_sg, 1),
                                    pl.ds(0, 1),
                                    pl.ds(bfc_id * bfc, bfc),
                                ]
                                s1 = s1.reshape(1, bfc)
                                d1 = d1 * jnp.broadcast_to(s1, d1.shape)
                                acc1 = acc1 + d1

                                d3 = jnp.dot(
                                    t_g,
                                    w3_vmem[*w_g_slices],
                                    preferred_element_type=jnp.float32,
                                )
                                if w3_scale_vmem is not None:
                                    s3 = w3_scale_vmem[
                                        p_id,
                                        pl.ds(global_sg, 1),
                                        pl.ds(0, 1),
                                        pl.ds(bfc_id * bfc, bfc),
                                    ]
                                    s3 = s3.reshape(1, bfc)
                                    d3 = d3 * jnp.broadcast_to(s3, d3.shape)
                                acc3 = acc3 + d3
                                return (acc1, acc3)

                            acc1, acc3 = lax.fori_loop(
                                0,
                                n_sg,
                                _ffn1_sg_body,
                                (
                                    jnp.zeros((btc, bfc), dtype=jnp.float32),
                                    jnp.zeros((btc, bfc), dtype=jnp.float32),
                                ),
                                unroll=sg_unroll,
                            )

                            acc_slices = (pl.ds(btc_id * btc, btc), pl.ds(bfc_id * bfc, bfc))

                            if is_init_mode and p_id == 0 and bd1c_id == 0:
                                if b1_vmem is not None:
                                    b1_scale_slices = (
                                        pl.ds(0, 1),
                                        pl.ds(bfc_id * bfc, bfc),
                                    )
                                    b1 = jnp.broadcast_to(b1_vmem[*b1_scale_slices], acc1.shape)
                                    acc1 += b1
                                if b3_vmem is not None:
                                    b3_scale_slices = (
                                        pl.ds(0, 1),
                                        pl.ds(bfc_id * bfc, bfc),
                                    )
                                    b3 = jnp.broadcast_to(b3_vmem[*b3_scale_slices], acc1.shape)
                                    acc3 += b3

                                if is_last_step:
                                    acc1_vmem[*acc_slices] = activation_fn(acc1, acc3, act_fn)
                                else:
                                    acc1_vmem[*acc_slices] = acc1
                                    acc3_vmem[*acc_slices] = acc3
                            elif is_last_step:
                                acc1_vmem[*acc_slices] = activation_fn(
                                    acc1_vmem[*acc_slices] + acc1,
                                    acc3_vmem[*acc_slices] + acc3,
                                    act_fn,
                                )
                            else:
                                acc1_vmem[*acc_slices] += acc1
                                acc3_vmem[*acc_slices] += acc3
                    else:
                        k_slice = k_slice_bd1c
                        if t_2d_vmem is not None and bf_id > 0:
                            t = t_2d_vmem[
                                p_id,
                                pl.ds(btc_id * btc, btc),
                                k_slice,
                            ]
                        elif t_unpacked_bd1c is not None:
                            t = t_unpacked_bd1c[p_id]
                        else:
                            t = t_vmem[
                                pl.ds(btc_id * btc, btc),
                                p_id,
                                k_slice,
                            ]
                            if t_2d_vmem is not None and bf_id == 0:
                                t_2d_vmem[
                                    p_id,
                                    pl.ds(btc_id * btc, btc),
                                    k_slice,
                                ] = t
                        for bfc_id in range(cdiv(bf, bfc)):
                            w_slices = (
                                p_id,
                                k_slice,
                                pl.ds(bfc_id * bfc, bfc),
                            )
                            acc1 = jnp.dot(
                                t,
                                w1_vmem[*w_slices],
                                preferred_element_type=jnp.float32,
                            )

                            if w1_scale_vmem is not None:
                                w1_scale_slices = (
                                    p_id,
                                    bd1c_id,
                                    pl.ds(0, 1),
                                    pl.ds(bfc_id * bfc, bfc),
                                )
                                w1_scale = jnp.broadcast_to(
                                    w1_scale_vmem[*w1_scale_slices], acc1.shape
                                )
                                acc1 *= w1_scale

                            acc3 = jnp.dot(
                                t,
                                w3_vmem[*w_slices],
                                preferred_element_type=jnp.float32,
                            )

                            if w3_scale_vmem is not None:
                                w3_scale_slices = (
                                    p_id,
                                    bd1c_id,
                                    pl.ds(0, 1),
                                    pl.ds(bfc_id * bfc, bfc),
                                )
                                w3_scale = jnp.broadcast_to(
                                    w3_scale_vmem[*w3_scale_slices], acc3.shape
                                )
                                acc3 *= w3_scale

                            acc_slices = (pl.ds(btc_id * btc, btc), pl.ds(bfc_id * bfc, bfc))

                            if is_init_mode and p_id == 0 and bd1c_id == 0:
                                if b1_vmem is not None:
                                    b1_scale_slices = (
                                        pl.ds(0, 1),
                                        pl.ds(bfc_id * bfc, bfc),
                                    )
                                    b1 = jnp.broadcast_to(b1_vmem[*b1_scale_slices], acc1.shape)
                                    acc1 += b1
                                if b3_vmem is not None:
                                    b3_scale_slices = (
                                        pl.ds(0, 1),
                                        pl.ds(bfc_id * bfc, bfc),
                                    )
                                    b3 = jnp.broadcast_to(b3_vmem[*b3_scale_slices], acc1.shape)
                                    acc3 += b3

                                if is_last_step:
                                    acc1_vmem[*acc_slices] = activation_fn(acc1, acc3, act_fn)
                                else:
                                    acc1_vmem[*acc_slices] = acc1
                                    acc3_vmem[*acc_slices] = acc3
                            elif is_last_step:
                                acc1_vmem[*acc_slices] = activation_fn(
                                    acc1_vmem[*acc_slices] + acc1,
                                    acc3_vmem[*acc_slices] + acc3,
                                    act_fn,
                                )
                            else:
                                acc1_vmem[*acc_slices] += acc1
                                acc3_vmem[*acc_slices] += acc3

        if token_tile == btc:
            compute_tile(0, is_init_mode=should_init)
        elif should_init:

            def body_init(i, _):
                compute_tile(i, is_init_mode=True)

            lax.fori_loop(0, num_loops, body_init, None)
        else:

            def body_acc(i, _):
                compute_tile(i, is_init_mode=False)

            lax.fori_loop(0, num_loops, body_acc, None)

    def dynamic_ffn2(
        acc1_vmem,
        acc3_vmem,
        w2_vmem,
        w2_scale_vmem,
        b2_vmem,
        res_vmem,
        dyn_sz,
        should_init,
        bd2_id,
        res_2d_vmem=None,
        fuse_act: bool = False,
        bf_id: int = 0,
    ):
        token_tile = res_vmem.shape[0]
        assert res_vmem.shape == (token_tile, t_packing, bd2_per_t_packing)
        assert w2_vmem.shape == (t_packing, bf, bd2_per_t_packing)
        assert acc1_vmem.shape == acc3_vmem.shape == (token_tile, bf)
        assert bd2 % (t_packing * 128) == 0, (bd2, t_packing)
        assert bd2c % (t_packing * 128) == 0, (bd2c, t_packing)
        assert t_dtype in (jnp.float32, jnp.bfloat16)

        if w2_scale_vmem is not None:
            assert w2_scale_vmem.shape == (
                t_packing,
                bf // quant_block_k,
                1,
                bd2_per_t_packing,
            )
            assert bfc % quant_block_k == 0

        # Number of scale groups per bfc compute tile.
        n_sg2 = bfc // quant_block_k if quant_block_k is not None else 1
        sg_k2 = quant_block_k if quant_block_k is not None else bfc
        sg2_unroll = n_sg2

        dyn_sz_i32 = dyn_sz.astype(jnp.int32)
        num_loops = lax.select(dyn_sz_i32 > 0, (dyn_sz_i32 + (btc - 1)) // btc, 0)
        assert bd2c % (t_packing * 128) == 0, (bd2c, t_packing)

        def body(btc_id, __):
            for bd2c_id in range(cdiv(bd2, bd2c)):
                packed_res_slices = []
                prev_unpacked = None
                if (
                    vmem_packed_sublane_transpose
                    and t_packing == 2
                    and res_2d_vmem is None
                    and not should_init
                ):
                    prev_unpacked = _mosaic_unpack_sublane_tile(
                        res_vmem[
                            pl.ds(btc_id * btc, btc),
                            :,
                            pl.ds(bd2c_id * bd2c_per_t_packing, bd2c_per_t_packing),
                        ]
                    )

                for p_id in range(t_packing):
                    res = jnp.zeros((btc, bd2c_per_t_packing), dtype=jnp.float32)

                    if b2_vmem is not None and should_init:
                        b2_scale_slices = (
                            p_id,
                            pl.ds(0, 1),
                            pl.ds(bd2c_id * bd2c_per_t_packing, bd2c_per_t_packing),
                        )
                        b2 = jnp.broadcast_to(b2_vmem[*b2_scale_slices], res.shape)
                        res += b2

                    if w2_scale_vmem is not None and n_sg2 > 1:
                        for bfc_id in range(cdiv(bf, bfc)):
                            base_sg = bfc_id * n_sg2

                            def _ffn2_sg_body(
                                sg_id,
                                sg_acc,
                                bfc_id=bfc_id,
                                base_sg=base_sg,
                                p_id=p_id,
                                bd2c_id=bd2c_id,
                            ):
                                sg_offset = sg_id * sg_k2
                                if fuse_act:
                                    act_g = acc1_vmem[
                                        pl.ds(btc_id * btc, btc),
                                        pl.ds(bfc_id * bfc + sg_offset, sg_k2),
                                    ]
                                else:
                                    acc1_g = acc1_vmem[
                                        pl.ds(btc_id * btc, btc),
                                        pl.ds(bfc_id * bfc + sg_offset, sg_k2),
                                    ]
                                    acc3_g = acc3_vmem[
                                        pl.ds(btc_id * btc, btc),
                                        pl.ds(bfc_id * bfc + sg_offset, sg_k2),
                                    ]
                                    act_g = activation_fn(acc1_g, acc3_g, act_fn)
                                w2_g = w2_vmem[
                                    p_id,
                                    pl.ds(bfc_id * bfc + sg_offset, sg_k2),
                                    pl.ds(
                                        bd2c_id * bd2c_per_t_packing,
                                        bd2c_per_t_packing,
                                    ),
                                ]
                                d = jnp.dot(
                                    act_g,
                                    w2_g,
                                    preferred_element_type=jnp.float32,
                                )
                                global_sg = base_sg + sg_id
                                s = w2_scale_vmem[
                                    p_id,
                                    pl.ds(global_sg, 1),
                                    pl.ds(0, 1),
                                    pl.ds(
                                        bd2c_id * bd2c_per_t_packing,
                                        bd2c_per_t_packing,
                                    ),
                                ]
                                s = s.reshape(1, bd2c_per_t_packing)
                                d = d * jnp.broadcast_to(s, d.shape)
                                return sg_acc + d

                            sg_acc = lax.fori_loop(
                                0,
                                n_sg2,
                                _ffn2_sg_body,
                                jnp.zeros((btc, bd2c_per_t_packing), dtype=jnp.float32),
                                unroll=sg2_unroll,
                            )
                            res += sg_acc
                    else:
                        for bfc_id in range(cdiv(bf, bfc)):
                            acc_slices = (pl.ds(btc_id * btc, btc), pl.ds(bfc_id * bfc, bfc))
                            if fuse_act:
                                act = acc1_vmem[*acc_slices]
                            elif bd2c_id == 0 and p_id == 0:
                                acc1 = acc1_vmem[*acc_slices]
                                acc3 = acc3_vmem[*acc_slices]
                                act = activation_fn(acc1, acc3, act_fn)
                                if num_bd2 == 1:
                                    acc1_vmem[*acc_slices] = act
                            elif num_bd2 == 1:
                                act = acc1_vmem[*acc_slices]
                            else:
                                acc1 = acc1_vmem[*acc_slices]
                                acc3 = acc3_vmem[*acc_slices]
                                act = activation_fn(acc1, acc3, act_fn)
                            w2 = w2_vmem[
                                p_id,
                                pl.ds(bfc_id * bfc, bfc),
                                pl.ds(bd2c_id * bd2c_per_t_packing, bd2c_per_t_packing),
                            ]
                            acc = jnp.dot(act, w2, preferred_element_type=jnp.float32)
                            if w2_scale_vmem is not None:
                                w2_scale_slices = (
                                    p_id,
                                    bfc_id,
                                    pl.ds(0, 1),
                                    pl.ds(bd2c_id * bd2c_per_t_packing, bd2c_per_t_packing),
                                )
                                w2_scale = jnp.broadcast_to(
                                    w2_scale_vmem[*w2_scale_slices], acc.shape
                                )
                                acc *= w2_scale
                            if bfc_id == 0 and (b2_vmem is None or not should_init):
                                res = acc
                            else:
                                res += acc

                    if res_2d_vmem is not None:
                        res_2d_slice = res_2d_vmem.at[
                            p_id,
                            pl.ds(btc_id * btc, btc),
                            pl.ds(bd2c_id * bd2c_per_t_packing, bd2c_per_t_packing),
                        ]
                        if bf_id == 0:
                            res_2d_slice[...] = res.astype(t_dtype)
                        elif bf_id < num_bf - 1:
                            res_2d_slice[...] = (
                                res_2d_slice[...].astype(jnp.float32) + res
                            ).astype(t_dtype)
                        elif vmem_packed_sublane_transpose and t_packing == 2:
                            packed_res_slices.append(
                                (res_2d_slice[...].astype(jnp.float32) + res).astype(t_dtype)
                            )
                        else:
                            res_slice = res_vmem.at[
                                pl.ds(btc_id * btc, btc),
                                p_id,
                                pl.ds(bd2c_id * bd2c_per_t_packing, bd2c_per_t_packing),
                            ]
                            res_slice[...] = (res_2d_slice[...].astype(jnp.float32) + res).astype(
                                t_dtype
                            )
                    elif vmem_packed_sublane_transpose and t_packing == 2:
                        if should_init:
                            packed_res_slices.append(res.astype(t_dtype))
                        else:
                            packed_res_slices.append(
                                (prev_unpacked[p_id].astype(jnp.float32) + res).astype(t_dtype)
                            )
                    else:
                        res_slice = res_vmem.at[
                            pl.ds(btc_id * btc, btc),
                            p_id,
                            pl.ds(bd2c_id * bd2c_per_t_packing, bd2c_per_t_packing),
                        ]
                        if should_init:
                            res_slice[...] = res.astype(t_dtype)
                        else:
                            res_slice[...] = (res_slice[...].astype(jnp.float32) + res).astype(
                                t_dtype
                            )

                if packed_res_slices:
                    res_vmem.at[
                        pl.ds(btc_id * btc, btc),
                        :,
                        pl.ds(bd2c_id * bd2c_per_t_packing, bd2c_per_t_packing),
                    ][...] = _mosaic_pack_sublane_tile(packed_res_slices[0], packed_res_slices[1])

        if token_tile == btc:
            body(0, None)
        else:
            lax.fori_loop(0, num_loops, body, None)

    def expert_ffn(bt_sem_id, e_sem_id, local_e_id):
        b_acc_vmem_2d = (
            b_acc_vmem if b_acc_vmem.ndim == 3 else b_acc_vmem.reshape(2, a2a_max_tokens, bf)
        )
        b_acc1_vmem = b_acc_vmem_2d.at[0]
        b_acc3_vmem = b_acc_vmem_2d.at[1]
        fuse_act_in_ffn1 = vmem_2d_tile_relayout and (num_bd1 == 1)

        e_id = my_id * local_num_experts + local_e_id
        dyn_sz = expert_sizes_x2_smem[bt_sem_id, 0, e_id]
        dyn_sz_i32 = dyn_sz.astype(jnp.int32)
        has_tokens = dyn_sz_i32 != 0

        # bd1_per_t_packing = bd1 // t_packing
        bd2_per_t_packing = bd2 // t_packing
        # Stage tokens in bt-sized tiles from HBM -> VMEM (to reduce staging frequency),
        # while keeping `btc` as the inner compute block size.
        token_tile = bts
        num_token_tiles = (dyn_sz_i32 + (token_tile - 1)) // token_tile

        def start_stage_a2a_s_tile_from_hbm(tile_start, bd1_id, buf_id):
            if disable_a2a_s_tile_read:
                return
            pltpu.make_async_copy(
                src_ref=a2a_s_x2_hbm.at[
                    e_sem_id,
                    pl.ds(tile_start, token_tile),
                    pl.ds(0, t_packing),
                    pl.ds(bd1_id * bd1_per_t_packing, bd1_per_t_packing),
                ],
                dst_ref=b_stage_x2_vmem.at[
                    buf_id,
                    pl.ds(0, token_tile),
                    pl.ds(0, t_packing),
                    pl.ds(0, bd1_per_t_packing),
                ],
                sem=token_stage_x2_sems.at[buf_id],
            ).start()

        def wait_stage_a2a_s_tile(buf_id):
            if disable_a2a_s_tile_read:
                return
            pltpu.make_async_copy(
                src_ref=b_stage_x2_vmem.at[buf_id, pl.ds(0, token_tile)],
                dst_ref=b_stage_x2_vmem.at[buf_id, pl.ds(0, token_tile)],
                sem=token_stage_x2_sems.at[buf_id],
            ).wait()

        def start_load_stage_a2a_s_acc_tile_from_hbm(tile_start, bd2_start, buf_id):
            if disable_a2a_s_acc_tile_write:
                return
            pltpu.make_async_copy(
                src_ref=a2a_s_acc_x2_hbm.at[
                    e_sem_id,
                    pl.ds(tile_start, token_tile),
                    pl.ds(0, t_packing),
                    pl.ds(bd2_start, bd2_per_t_packing),
                ],
                dst_ref=a2a_s_acc_stage_x3_vmem.at[
                    buf_id,
                    pl.ds(0, token_tile),
                    pl.ds(0, t_packing),
                    pl.ds(0, bd2_per_t_packing),
                ],
                sem=acc_stage_x3_sems.at[buf_id],
            ).start()

        def wait_stage_a2a_s_acc_tile(buf_id):
            if disable_a2a_s_acc_tile_write:
                return
            pltpu.make_async_copy(
                src_ref=a2a_s_acc_stage_x3_vmem.at[
                    buf_id,
                    pl.ds(0, token_tile),
                ],
                dst_ref=a2a_s_acc_stage_x3_vmem.at[
                    buf_id,
                    pl.ds(0, token_tile),
                ],
                sem=acc_stage_x3_sems.at[buf_id],
            ).wait()

        def start_store_stage_a2a_s_acc_tile_to_hbm(tile_start, bd2_start, buf_id):
            if disable_a2a_s_acc_tile_write:
                return
            pltpu.make_async_copy(
                src_ref=a2a_s_acc_stage_x3_vmem.at[
                    buf_id,
                    pl.ds(0, token_tile),
                    pl.ds(0, t_packing),
                    pl.ds(0, bd2_per_t_packing),
                ],
                dst_ref=a2a_s_acc_x2_hbm.at[
                    e_sem_id,
                    pl.ds(tile_start, token_tile),
                    pl.ds(0, t_packing),
                    pl.ds(bd2_start, bd2_per_t_packing),
                ],
                sem=acc_stage_x3_sems.at[buf_id],
            ).start()

        def with_static_bw(bw_sem_id, body):
            if isinstance(bw_sem_id, int):
                return body(bw_sem_id)
            return lax.cond(
                bw_sem_id == 0,
                lambda _: body(0),
                lambda _: body(1),
                operand=None,
            )

        def run_gate_up_slices(*, bf_id: int, bw_sem_id):
            skip_x_hbm_stage = (b_x_2d_vmem is not None) and (bf_id > 0)

            def run_gate_up_bd1(*, bd1_id, bw_sem_id, token_buf_offset, should_init_ffn1: bool):
                is_static_bw = isinstance(bw_sem_id, int)

                def body(bw_sem_id: int):
                    next_bw_sem_id = 1 - bw_sem_id
                    next_bd1_id = bd1_id + jnp.int32(1)

                    # Prefetch tile0 only for bd1=0. For later bd1 slices, tile0 is
                    # prefetched by the previous bd1 into the idle token buffer.
                    if num_bd1 == 1:
                        if not skip_x_hbm_stage:
                            start_stage_a2a_s_tile_from_hbm(
                                jnp.int32(0), 0, jnp.int32(token_buf_offset)
                            )
                    else:

                        @pl.when(bd1_id == 0)
                        def _prefetch_tokens_for_bd0_bts0():
                            start_stage_a2a_s_tile_from_hbm(
                                jnp.int32(0), bd1_id, jnp.int32(token_buf_offset)
                            )

                        @pl.when(next_bd1_id < num_bd1)
                        def _():
                            start_fetch_bw1(local_e_id, next_bw_sem_id, bf_id, next_bd1_id)
                            start_fetch_bw3(local_e_id, next_bw_sem_id, bf_id, next_bd1_id)

                    w1_scale_vmem = (
                        None if b_w1_scale_x2_vmem is None else b_w1_scale_x2_vmem.at[bw_sem_id]
                    )
                    w3_scale_vmem = (
                        None if b_w3_scale_x2_vmem is None else b_w3_scale_x2_vmem.at[bw_sem_id]
                    )
                    b1_vmem = None if b_b1_x2_vmem is None else b_b1_x2_vmem.at[bf_id % 2]
                    b3_vmem = None if b_b3_x2_vmem is None else b_b3_x2_vmem.at[bf_id % 2]

                    wait_fetch_bw1(local_e_id, bw_sem_id, bf_id, bd1_id)
                    wait_fetch_bw3(local_e_id, bw_sem_id, bf_id, bd1_id)

                    w1_vmem = b_w1_x2_vmem.at[bw_sem_id]
                    w3_vmem = b_w3_x2_vmem.at[bw_sem_id]

                    # Prefetch W2 (down-projection) once FFN1 finishes for this (bf_id) so FFN2's
                    # first slice is less likely to stall, without competing with the last FFN1
                    # W1/W3 prefetches.
                    if num_bd1 == 1:
                        start_fetch_bw2(local_e_id, next_bw_sem_id, bf_id, jnp.int32(0))
                    else:

                        @pl.when(next_bd1_id == num_bd1)
                        def _():
                            start_fetch_bw2(local_e_id, next_bw_sem_id, bf_id, jnp.int32(0))

                    def run_ffn1_tile(
                        token_tile_id,
                        token_buf_id,
                        num_token_tiles=num_token_tiles,
                        token_tile=token_tile,
                        dyn_sz_i32=dyn_sz_i32,
                        bd1_id=bd1_id,
                        w1_vmem=w1_vmem,
                        w1_scale_vmem=w1_scale_vmem,
                        b1_vmem=b1_vmem,
                        w3_vmem=w3_vmem,
                        w3_scale_vmem=w3_scale_vmem,
                        b3_vmem=b3_vmem,
                        should_init_ffn1=should_init_ffn1,
                    ):
                        tile_start = token_tile_id * token_tile

                        next_tile_id = token_tile_id + 1
                        next_buf_id = token_buf_id ^ jnp.int32(1)
                        next_start = next_tile_id * token_tile

                        if not skip_x_hbm_stage:

                            @pl.when(next_tile_id < num_token_tiles)
                            def _prefetch_tokens_for_next_bts(
                                next_start=next_start, next_buf_id=next_buf_id, bd1_id=bd1_id
                            ):
                                start_stage_a2a_s_tile_from_hbm(next_start, bd1_id, next_buf_id)

                            wait_stage_a2a_s_tile(token_buf_id)

                        tile_sz = jnp.maximum(jnp.minimum(dyn_sz_i32 - tile_start, token_tile), 0)
                        if disable_dynamic_ffn1:
                            return next_buf_id

                        dynamic_ffn1(
                            t_vmem=b_stage_x2_vmem.at[token_buf_id],
                            w1_vmem=w1_vmem,
                            w1_scale_vmem=w1_scale_vmem,
                            b1_vmem=b1_vmem,
                            w3_vmem=w3_vmem,
                            w3_scale_vmem=w3_scale_vmem,
                            b3_vmem=b3_vmem,
                            acc1_vmem=b_acc1_vmem.at[pl.ds(tile_start, token_tile)],
                            acc3_vmem=b_acc3_vmem.at[pl.ds(tile_start, token_tile)],
                            dyn_sz=tile_sz,
                            should_init=should_init_ffn1,
                            bf_id=bf_id,
                            t_2d_vmem=(
                                None
                                if b_x_2d_vmem is None
                                else b_x_2d_vmem.at[:, pl.ds(tile_start, token_tile), :]
                            ),
                            fuse_act=fuse_act_in_ffn1,
                        )

                        return next_buf_id

                    token_buf_after = lax.fori_loop(
                        0,
                        num_token_tiles,
                        run_ffn1_tile,
                        jnp.int32(token_buf_offset),
                        unroll=False,
                    )

                    if num_bd1 > 1:
                        # Cross-bd1 token prefetch: stage next bd1's tile0 into the idle
                        # token buffer returned by the inner tile loop.
                        @pl.when(bd1_id + 1 < num_bd1)
                        def _prefetch_bts0_tokens_for_next_bd():
                            start_stage_a2a_s_tile_from_hbm(
                                jnp.int32(0), bd1_id + jnp.int32(1), token_buf_after
                            )

                    out_bw_sem_id = (
                        next_bw_sem_id
                        if num_bd1 == 1 and is_static_bw
                        else jnp.int32(next_bw_sem_id)
                    )
                    return (out_bw_sem_id, token_buf_after)

                return with_static_bw(bw_sem_id, body)

            if num_bd1 <= 0:
                return bw_sem_id
            if num_bd1 == 1:
                active_bw_sem_id, _ = run_gate_up_bd1(
                    bd1_id=jnp.int32(0),
                    bw_sem_id=bw_sem_id,
                    token_buf_offset=jnp.int32(0),
                    should_init_ffn1=True,
                )
                return active_bw_sem_id

            # Peel bd1_id=0 so `should_init_ffn1` stays static.
            active_bw_sem_id, token_buf_offset = run_gate_up_bd1(
                bd1_id=jnp.int32(0),
                bw_sem_id=jnp.int32(bw_sem_id),
                token_buf_offset=jnp.int32(0),
                should_init_ffn1=True,
            )

            def run_one_bd1_no_init(bd1_id, carry):
                bw_sem_id, token_buf_offset = carry
                return run_gate_up_bd1(
                    bd1_id=bd1_id,
                    bw_sem_id=bw_sem_id,
                    token_buf_offset=token_buf_offset,
                    should_init_ffn1=False,
                )

            bd1_unroll = 1
            final_bw_sem_id, _ = lax.fori_loop(
                1,
                num_bd1,
                run_one_bd1_no_init,
                (active_bw_sem_id, token_buf_offset),
                unroll=bd1_unroll,
            )
            return final_bw_sem_id

        def run_down_slices(*, bf_id: int, bw_sem_id):
            should_init_ffn2 = bf_id == 0

            def run_down_bd2(bd2_id, bw_sem_id):
                is_static_bw = isinstance(bw_sem_id, int)

                def body(bw_sem_id: int):
                    next_bw_sem_id = 1 - bw_sem_id
                    next_bd2_id = bd2_id + jnp.int32(1)

                    if num_bd2 > 1:

                        @pl.when(next_bd2_id < num_bd2)
                        def _():
                            start_fetch_bw2(local_e_id, next_bw_sem_id, bf_id, next_bd2_id)

                    if bf_id + 1 < num_bf:
                        if num_bd2 == 1:
                            start_fetch_bw1(local_e_id, next_bw_sem_id, bf_id + 1, jnp.int32(0))
                            start_fetch_bw3(local_e_id, next_bw_sem_id, bf_id + 1, jnp.int32(0))
                        else:

                            @pl.when(next_bd2_id == num_bd2)
                            def _():
                                start_fetch_bw1(local_e_id, next_bw_sem_id, bf_id + 1, jnp.int32(0))
                                start_fetch_bw3(local_e_id, next_bw_sem_id, bf_id + 1, jnp.int32(0))

                    if bf_id == num_bf - 1:
                        has_next_expert = local_e_id + 1 < local_num_experts
                        cond_prefetch = (
                            has_next_expert
                            if num_bd2 == 1
                            else jnp.logical_and(next_bd2_id == num_bd2, has_next_expert)
                        )

                        @pl.when(cond_prefetch)
                        def _prefetch_next_expert():
                            next_e_id = local_e_id + 1
                            target_sem_id = jnp.int32(0)
                            next_global_e_id = my_id * local_num_experts + next_e_id
                            next_sz = expert_sizes_x2_smem[bt_sem_id, 0, next_global_e_id]

                            @pl.when(next_sz != 0)
                            def _():
                                start_fetch_bw1(
                                    next_e_id, target_sem_id, jnp.int32(0), jnp.int32(0)
                                )
                                start_fetch_bw3(
                                    next_e_id, target_sem_id, jnp.int32(0), jnp.int32(0)
                                )

                    if should_init_ffn2 and expert_buffer_count < local_num_experts:

                        @pl.when(bd2_id == 0)
                        def _():
                            # The slot's previous expert must be fully gathered out of
                            # a2a_s_acc_x2_hbm before FFN2 overwrites it.
                            wait_a2a_gather_send(
                                bt_sem_id=bt_sem_id,
                                e_sem_id=e_sem_id,
                                local_e_id=local_e_id - expert_buffer_count,
                            )
                            wait_a2a_gather_local(
                                bt_sem_id=bt_sem_id,
                                e_sem_id=e_sem_id,
                                local_e_id=local_e_id - expert_buffer_count,
                            )

                    wait_fetch_bw2(local_e_id, bw_sem_id, bf_id, bd2_id)

                    w2_scale_vmem = (
                        None if b_w2_scale_x2_vmem is None else b_w2_scale_x2_vmem.at[bw_sem_id]
                    )
                    b2_vmem = None if b_b2_x2_vmem is None else b_b2_x2_vmem.at[bd2_id & 1]
                    bd2_start = bd2_id * bd2_per_t_packing
                    w2_vmem = b_w2_x2_vmem.at[bw_sem_id]

                    # Triple-buffer a2a_s_acc staging to overlap:
                    # - load(next tile) / compute(curr tile) / store(prev tile)
                    init_buf_compute = jnp.int32(0)
                    init_buf_store = jnp.int32(1)
                    init_buf_load = jnp.int32(2)
                    skip_res_hbm_load = (b_res_2d_vmem is not None) or should_init_ffn2
                    skip_res_hbm_store = (b_res_2d_vmem is not None) and (bf_id < num_bf - 1)

                    if not skip_res_hbm_load:
                        start_load_stage_a2a_s_acc_tile_from_hbm(
                            jnp.int32(0), bd2_start, init_buf_compute
                        )

                    def run_ffn2_tile(
                        token_tile_id,
                        state,
                        *,
                        bd2_start=bd2_start,
                        token_tile=token_tile,
                        dyn_sz_i32=dyn_sz_i32,
                        num_token_tiles=num_token_tiles,
                        w2_vmem=w2_vmem,
                        w2_scale_vmem=w2_scale_vmem,
                        b2_vmem=b2_vmem,
                        should_init_ffn2=should_init_ffn2,
                    ):
                        buf_compute, buf_store, buf_load = state
                        tile_start = token_tile_id * token_tile
                        tile_sz = jnp.maximum(jnp.minimum(dyn_sz_i32 - tile_start, token_tile), 0)

                        if not skip_res_hbm_load:
                            do_prefetch = token_tile_id + 1 < num_token_tiles
                            next_tile_start = (token_tile_id + 1) * token_tile

                            @pl.when(jnp.logical_and(do_prefetch, token_tile_id >= 2))
                            def _(buf_load=buf_load):
                                wait_stage_a2a_s_acc_tile(buf_load)

                            @pl.when(do_prefetch)
                            def _(
                                next_tile_start=next_tile_start,
                                bd2_start=bd2_start,
                                buf_load=buf_load,
                            ):
                                start_load_stage_a2a_s_acc_tile_from_hbm(
                                    next_tile_start, bd2_start, buf_load
                                )

                            wait_stage_a2a_s_acc_tile(buf_compute)
                        elif not skip_res_hbm_store:

                            @pl.when(token_tile_id >= 3)
                            def _(buf_compute=buf_compute):
                                wait_stage_a2a_s_acc_tile(buf_compute)

                        if disable_dynamic_ffn2:
                            if not skip_res_hbm_store:
                                start_store_stage_a2a_s_acc_tile_to_hbm(
                                    tile_start, bd2_start, buf_compute
                                )
                            return (buf_load, buf_compute, buf_store)

                        dynamic_ffn2(
                            acc1_vmem=b_acc1_vmem.at[pl.ds(tile_start, token_tile)],
                            acc3_vmem=b_acc3_vmem.at[pl.ds(tile_start, token_tile)],
                            w2_vmem=w2_vmem,
                            w2_scale_vmem=w2_scale_vmem,
                            b2_vmem=b2_vmem,
                            res_vmem=a2a_s_acc_stage_x3_vmem.at[buf_compute],
                            dyn_sz=tile_sz,
                            should_init=should_init_ffn2,
                            bd2_id=bd2_id,
                            res_2d_vmem=(
                                None
                                if b_res_2d_vmem is None
                                else b_res_2d_vmem.at[:, pl.ds(tile_start, token_tile), :]
                            ),
                            fuse_act=fuse_act_in_ffn1,
                            bf_id=bf_id,
                        )
                        if not skip_res_hbm_store:
                            start_store_stage_a2a_s_acc_tile_to_hbm(
                                tile_start, bd2_start, buf_compute
                            )
                        return (buf_load, buf_compute, buf_store)

                    state = (init_buf_compute, init_buf_store, init_buf_load)
                    lax.fori_loop(0, num_token_tiles, run_ffn2_tile, state, unroll=False)

                    if not skip_res_hbm_store:
                        wait_stage_a2a_s_acc_tile(jnp.int32(0))

                        @pl.when(num_token_tiles >= 2)
                        def _():
                            wait_stage_a2a_s_acc_tile(jnp.int32(2))

                        @pl.when(num_token_tiles >= 3)
                        def _():
                            wait_stage_a2a_s_acc_tile(jnp.int32(1))

                    return (
                        next_bw_sem_id
                        if num_bd2 == 1 and is_static_bw
                        else jnp.int32(next_bw_sem_id)
                    )

                return with_static_bw(bw_sem_id, body)

            if num_bd2 == 1:
                return run_down_bd2(jnp.int32(0), bw_sem_id)
            bd2_unroll = 1
            return lax.fori_loop(0, num_bd2, run_down_bd2, jnp.int32(bw_sem_id), unroll=bd2_unroll)

        def _prefetch_next_expert_if_needed():
            next_local_e_id = local_e_id + jnp.int32(1)

            @pl.when(next_local_e_id < local_num_experts)
            def _():
                next_global_e_id = my_id * local_num_experts + next_local_e_id
                next_sz = expert_sizes_x2_smem[bt_sem_id, 0, next_global_e_id]

                @pl.when(next_sz != 0)
                def _():
                    start_fetch_bw1(next_local_e_id, jnp.int32(0), jnp.int32(0), jnp.int32(0))
                    start_fetch_bw3(next_local_e_id, jnp.int32(0), jnp.int32(0), jnp.int32(0))

        def _run_inactive(_):
            # Preserve the gather-send drain and next-expert prefetch side effects so
            # we can skip the bd1/bd2 loops when this expert receives no tokens.
            if expert_buffer_count < local_num_experts:
                wait_a2a_gather_send(
                    bt_sem_id=bt_sem_id,
                    e_sem_id=e_sem_id,
                    local_e_id=local_e_id - expert_buffer_count,
                )
                wait_a2a_gather_local(
                    bt_sem_id=bt_sem_id,
                    e_sem_id=e_sem_id,
                    local_e_id=local_e_id - expert_buffer_count,
                )
            _prefetch_next_expert_if_needed()
            return jnp.int32(0)

        def _run_active(_):
            bw_sem_id = 0
            for bf_id in range(num_bf):
                bw_sem_id = run_gate_up_slices(bf_id=bf_id, bw_sem_id=bw_sem_id)
                bw_sem_id = run_down_slices(bf_id=bf_id, bw_sem_id=bw_sem_id)
            return jnp.int32(bw_sem_id)

        lax.cond(has_tokens, _run_active, _run_inactive, operand=None)

    def acc_and_store_output(*, bt_sem_id, out_buf_id, total_routed=None):
        acc_bt = a2a_g_acc_vmem.shape[2]
        assert bt % acc_bt == 0, (bt, acc_bt)
        num_acc_tiles = bt // acc_bt

        def start_load_acc_bt(*, tile_start, buf_id):
            if vmem_packed_sublane_transpose:
                if total_routed is not None:
                    has_invalid = total_routed < jnp.int32(bt * top_k)
                else:

                    def _count_tile_valid(t_i, acc):
                        token_e0 = t2e_routing_x2_smem[bt_sem_id, tile_start + t_i, 0]
                        return acc + (token_e0 >= 0).astype(jnp.int32)

                    tile_valid = lax.fori_loop(
                        0, acc_bt, _count_tile_valid, jnp.int32(0), unroll=False
                    )
                    has_invalid = tile_valid < jnp.int32(acc_bt)

                @pl.when(has_invalid)
                def _zero_partial_acc_buf():
                    a2a_g_acc_vmem.at[buf_id][...] = jnp.zeros_like(a2a_g_acc_vmem.at[buf_id])

            def _load_one(t_i, num_valid):
                t_id = tile_start + t_i
                # Use the routing sentinel (-1) to identify padding tokens.
                token_e0 = t2e_routing_x2_smem[bt_sem_id, t_id, 0]
                is_valid_token = token_e0 >= 0

                @pl.when(is_valid_token)
                def _():
                    for k_id in range(top_k):
                        e_id = t2e_routing_x2_smem[bt_sem_id, t_id, k_id]
                        offset = expert_offsets_x2_smem[bt_sem_id, 1, e_id]
                        expert_offsets_x2_smem[bt_sem_id, 1, e_id] = offset + 1
                        pltpu.make_async_copy(
                            src_ref=a2a_g_hbm.at[e_id, pl.ds(offset, 1)],
                            dst_ref=a2a_g_acc_vmem.at[buf_id, k_id, pl.ds(t_i, 1)],
                            sem=a2a_acc_sems.at[buf_id],
                        ).start()

                if not vmem_packed_sublane_transpose:

                    @pl.when(jnp.logical_not(is_valid_token))
                    def _():
                        zeros = jnp.zeros(
                            (1, t_packing, h_per_t_packing), dtype=a2a_g_acc_vmem.dtype
                        )
                        for k_id in range(top_k):
                            a2a_g_acc_vmem.at[buf_id, k_id, pl.ds(t_i, 1)][...] = zeros

                return num_valid + is_valid_token.astype(jnp.int32)

            return lax.fori_loop(0, acc_bt, _load_one, jnp.int32(0), unroll=False)

        def wait_load_acc_bt(*, buf_id, num_valid):
            @pl.when(num_valid != 0)
            def _():
                # Drain all `num_valid * top_k` HBM->VMEM DMAs in a single wait. Each
                # ping-pong buffer has its own semaphore: the next tile's loads are
                # already in flight here and must not satisfy this wait.
                ref = a2a_g_acc_vmem.at[buf_id, pl.ds(0, top_k), pl.ds(0, num_valid)]
                pltpu.make_async_copy(
                    src_ref=ref,
                    dst_ref=ref,
                    sem=a2a_acc_sems.at[buf_id],
                ).wait()

        def acc_gather_to_output(*, tile_start, out_offset, buf_id):
            logits_tile = b_topk_weights_x2_vmem[
                bt_sem_id, pl.ds(tile_start, acc_bt), pl.ds(0, top_k)
            ]
            out_offset = pl.multiple_of(out_offset, acc_bt)

            if vmem_packed_sublane_transpose and t_packing == 2:
                output_p0 = jnp.zeros((acc_bt, h_per_t_packing), dtype=jnp.float32)
                output_p1 = jnp.zeros((acc_bt, h_per_t_packing), dtype=jnp.float32)
                for k_id in range(top_k):
                    acc_unpacked = _mosaic_unpack_sublane_tile(
                        a2a_g_acc_vmem[buf_id, k_id, :acc_bt]
                    )
                    logits = logits_tile[:, k_id].reshape(acc_bt, 1)
                    output_p0 += acc_unpacked[0].astype(jnp.float32) * logits
                    output_p1 += acc_unpacked[1].astype(jnp.float32) * logits

                if w1_shared_hbm is not None and not disable_shared_expert:
                    se_p0 = b_se_acc_vmem[
                        out_buf_id, pl.ds(out_offset, acc_bt), pl.ds(0, h_per_t_packing)
                    ]
                    se_p1 = b_se_acc_vmem[
                        out_buf_id,
                        pl.ds(out_offset, acc_bt),
                        pl.ds(h_per_t_packing, h_per_t_packing),
                    ]
                    output_p0 = output_p0 + se_p0
                    output_p1 = output_p1 + se_p1

                b_output_x2_vmem.at[
                    out_buf_id, pl.ds(out_offset, acc_bt), pl.ds(0, h_per_t_packing)
                ][...] = output_p0.astype(output_hbm.dtype)
                b_output_x2_vmem.at[
                    out_buf_id,
                    pl.ds(out_offset, acc_bt),
                    pl.ds(h_per_t_packing, h_per_t_packing),
                ][...] = output_p1.astype(output_hbm.dtype)
                return

            output_tile = jnp.zeros((acc_bt, t_packing, h_per_t_packing), dtype=jnp.float32)
            for k_id in range(top_k):
                acc_tile = a2a_g_acc_vmem[buf_id, k_id, :acc_bt].astype(jnp.float32)
                logits = logits_tile[:, k_id].reshape(acc_bt, 1, 1)
                output_tile += acc_tile * logits

            # Add SE result (F32) directly - no dtype conversion needed
            if w1_shared_hbm is not None and not disable_shared_expert:
                se_tile = b_se_acc_vmem[
                    out_buf_id, pl.ds(out_offset, acc_bt), pl.ds(0, hidden_size)
                ]
                output_tile = output_tile.reshape(acc_bt, hidden_size) + se_tile

            target_slice = b_output_x2_vmem.at[
                out_buf_id, pl.ds(out_offset, acc_bt), pl.ds(0, hidden_size)
            ]
            target_slice[...] = output_tile.reshape(acc_bt, hidden_size).astype(output_hbm.dtype)

        init_num_valid = start_load_acc_bt(tile_start=0, buf_id=0)

        def run_acc_pipeline(i, curr_num_valid):
            curr_buf_id = i % 2
            next_buf_id = (i + 1) % 2

            curr_tile_start = i * acc_bt
            next_tile_start = (i + 1) * acc_bt
            out_offset = i * acc_bt

            next_num_valid = lax.cond(
                i + 1 < num_acc_tiles,
                lambda _: start_load_acc_bt(tile_start=next_tile_start, buf_id=next_buf_id),
                lambda _: jnp.int32(0),
                operand=None,
            )

            wait_load_acc_bt(buf_id=curr_buf_id, num_valid=curr_num_valid)

            acc_gather_to_output(
                tile_start=curr_tile_start, out_offset=out_offset, buf_id=curr_buf_id
            )
            return next_num_valid

        lax.fori_loop(0, num_acc_tiles, run_acc_pipeline, init_num_valid, unroll=False)
        return None

    def start_send_bo(*, bt_id, priority=0):
        bt_sem_id = bt_id & jnp.int32(1)
        bt_start = bt_id * bt
        b_output_sem = local_sems.at[bt_sem_id, 4]
        pltpu.make_async_copy(
            src_ref=b_output_x2_vmem.at[bt_sem_id],
            dst_ref=output_hbm.at[pl.ds(bt_start, bt)],
            sem=b_output_sem,
        ).start(priority=priority)

    def wait_store_output(*, bt_id):
        is_valid = jnp.logical_and(bt_id >= 0, bt_id < num_bt)
        bt_sem_id = bt_id & 1

        # Avoid zero-size DMA waits: if this `bt_id` was never sent, the semaphore
        # will never be signaled and an unconditional `.wait()` can hang.
        @pl.when(is_valid)
        def _():
            bt_start = bt_id * bt
            ref = output_hbm.at[pl.ds(bt_start, bt)]
            pltpu.make_async_copy(
                src_ref=ref,
                dst_ref=ref,
                sem=local_sems.at[bt_sem_id, 4],
            ).wait()

    ### ------- Kernel start ------- ###
    if num_bt >= 1:
        start_fetch_topk(bt_id=jnp.int32(0))
        start_fetch_se_tokens(bt_id=jnp.int32(0))
    sync_barrier()
    start_fetch_and_wait_se_scales()

    def run_shared_expert_slice(block_id, bt_id, bt_sem_id, out_buf_id):
        """Executes the computation for a single shared expert block with hardware prefetching."""
        if w1_shared_hbm is None or disable_shared_expert:
            return

        @pl.when(block_id < se_total_blocks)
        def _():
            bt_start = bt_id * bt

            # Since b_se_tokens_vmem is a reuse buffer, we must restart the
            # stream fetch for each expert block to maintain proper synchronization.
            @pl.when(block_id != 0)
            def _():
                start_fetch_se_tokens_slice(
                    bt_start=bt_start,
                    bt_sem_id=bt_sem_id,
                    bd1_idx=jnp.int32(0),
                    buf_id=jnp.int32(0),
                )

            # Prefetch W1/W3 for the very first block of the BT tile
            if num_bd1 > 0:

                @pl.when(block_id == 0)
                def _():
                    start_fetch_se_w1(0, block_id, 0)
                    start_fetch_se_w3(0, block_id, 0)

            # 1. FFN1 Accumulation (bt, bse)
            gate_acc = jnp.zeros((bt, bse), dtype=jnp.float32)
            up_acc = jnp.zeros((bt, bse), dtype=jnp.float32)

            def body_w1w3(bd1_idx, carry):
                act_gate_acc, act_up_acc = carry
                curr_sem = bd1_idx % 2
                next_sem = (bd1_idx + 1) % 2
                next_bd1_idx = bd1_idx + 1
                token_buf_id = bd1_idx & jnp.int32(1)
                next_token_buf_id = token_buf_id ^ jnp.int32(1)

                # Double-buffering prefetch for the next hidden slice
                @pl.when(next_bd1_idx < num_bd1)
                def _():
                    start_fetch_se_w1(next_sem, block_id, next_bd1_idx)
                    start_fetch_se_w3(next_sem, block_id, next_bd1_idx)
                    start_fetch_se_tokens_slice(
                        bt_start=bt_start,
                        bt_sem_id=bt_sem_id,
                        bd1_idx=next_bd1_idx,
                        buf_id=next_token_buf_id,
                    )

                wait_fetch_se_w1(curr_sem)
                wait_fetch_se_w3(curr_sem)
                wait_fetch_se_tokens_slice(bt_sem_id=bt_sem_id, buf_id=token_buf_id)

                se_tokens_unpacked = (
                    _mosaic_unpack_sublane_tile(
                        b_se_tokens_vmem[
                            bt_sem_id, token_buf_id, pl.ds(0, bt), :, pl.ds(0, bd1_per_t_packing)
                        ]
                    )
                    if (vmem_packed_sublane_transpose and t_packing == 2)
                    else None
                )
                for p_id in range(t_packing):
                    t_f32 = (
                        se_tokens_unpacked[p_id]
                        if se_tokens_unpacked is not None
                        else b_se_tokens_vmem[
                            bt_sem_id, token_buf_id, pl.ds(0, bt), p_id, pl.ds(0, bd1_per_t_packing)
                        ]
                    )
                    w1_gate = b_se_w1_x2_vmem[curr_sem, p_id].astype(t_f32.dtype)
                    w3_up = b_se_w3_x2_vmem[curr_sem, p_id].astype(t_f32.dtype)
                    act_gate_acc += jnp.dot(t_f32, w1_gate, preferred_element_type=jnp.float32)
                    act_up_acc += jnp.dot(t_f32, w3_up, preferred_element_type=jnp.float32)

                return (act_gate_acc, act_up_acc)

            gate_res, up_res = lax.fori_loop(0, num_bd1, body_w1w3, (gate_acc, up_acc))

            if b_se_w1_scale_all is not None:
                s_gate = b_se_w1_scale_all[0, 0, pl.ds(block_id * bse, bse)]
                s_gate = jnp.broadcast_to(s_gate, gate_res.shape)
                gate_res = gate_res * s_gate

            if b_se_w3_scale_all is not None:
                s_up = b_se_w3_scale_all[0, 0, pl.ds(block_id * bse, bse)]
                s_up = jnp.broadcast_to(s_up, up_res.shape)
                up_res = up_res * s_up

            act = activation_fn(gate_res, up_res, act_fn)

            # 2. FFN2 (Down projection)
            if num_bd2 > 0:
                start_fetch_se_w2(0, block_id, 0)

            def body_w2(bd2_idx, _):
                curr_sem = bd2_idx % 2
                next_sem = (bd2_idx + 1) % 2
                next_bd2_idx = bd2_idx + 1

                # Prefetch the next slice of W2
                @pl.when(next_bd2_idx < num_bd2)
                def _():
                    start_fetch_se_w2(next_sem, block_id, next_bd2_idx)

                # --- CROSS-BLOCK PREFETCH: Fetch W1/W3 for NEXT block_id ---
                @pl.when(bd2_idx == 0)
                def _():
                    next_block_id = block_id + 1

                    @pl.when(next_block_id < se_total_blocks)
                    def _():
                        if num_bd1 > 0:
                            start_fetch_se_w1(0, next_block_id, 0)
                            start_fetch_se_w3(0, next_block_id, 0)

                wait_fetch_se_w2(curr_sem)

                for p_id in range(t_packing):
                    w2_val = b_se_w2_x2_vmem[curr_sem, p_id].astype(act.dtype)

                    acc_chunk = jnp.dot(act, w2_val, preferred_element_type=jnp.float32)

                    hidden_offset = p_id * h_per_t_packing + bd2_idx * bd2_per_t_packing

                    if b_se_w2_scale_all is not None:
                        s_down = b_se_w2_scale_all[0, 0, pl.ds(hidden_offset, bd2_per_t_packing)]
                        s_down = jnp.broadcast_to(s_down, acc_chunk.shape)
                        acc_chunk *= s_down

                    # Write to F32 accumulator buffer - no dtype conversion needed
                    out_slice = b_se_acc_vmem.at[
                        out_buf_id, pl.ds(0, bt), pl.ds(hidden_offset, bd2_per_t_packing)
                    ]

                    @pl.when(block_id == 0)
                    def _(out_slice=out_slice, acc_chunk=acc_chunk):
                        out_slice[...] = acc_chunk

                    @pl.when(block_id > 0)
                    def _(out_slice=out_slice, acc_chunk=acc_chunk):
                        out_slice[...] = out_slice[...] + acc_chunk

            lax.fori_loop(0, num_bd2, body_w2, None)

    def run_bt(bt_id, e_sem_id):
        bt_start = bt_id * bt
        bt_sem_id = bt_id & jnp.int32(1)
        next_bt_id = bt_id + jnp.int32(1)
        out_buf_id = bt_id & jnp.int32(1)

        @pl.when(next_bt_id < num_bt)
        def _():
            start_fetch_topk(bt_id=next_bt_id)
            start_fetch_se_tokens(next_bt_id)

        wait_fetch_topk(bt_id=bt_id)

        if use_jax_allreduce_metadata and metadata_starts_hbm is not None:
            t2e_routing = None
            expert_sizes = None
            expert_starts = None
        else:
            t2e_routing = b_topk_ids_x2_vmem[bt_sem_id]
            expert_iota = jax.lax.broadcasted_iota(jnp.int32, (1, 1, padded_num_experts), 2)
            routing_expanded = jnp.expand_dims(t2e_routing[:, :top_k], axis=2)
            mask = (routing_expanded == expert_iota).astype(jnp.int32)
            expert_sizes = jnp.sum(mask, axis=(0, 1), keepdims=True).reshape(1, padded_num_experts)
            expert_starts = jnp.zeros_like(expert_sizes)

        all_reduce_metadata(
            bt_id=bt_id,
            bt_sem_id=bt_sem_id,
            t2e_routing=t2e_routing,
            starts=expert_starts,
            sizes=expert_sizes,
        )

        wait_store_output(bt_id=bt_id - 2)

        se_per_expert = (
            max(2, cdiv(se_total_blocks, local_num_experts)) if se_total_blocks > 0 else 2
        )
        se_before = se_per_expert // 2
        se_after = se_per_expert - se_before

        if expert_buffer_count >= local_num_experts:
            # === BATCH SCATTER PATH ===
            # Issue all scatter DMAs in one token-loop pass (bt iterations
            # instead of bt * local_num_experts), then issue initial weight
            # prefetch so it overlaps with in-flight ICI scatter before waiting.
            total_routed = start_a2a_scatter_batch(bt_sem_id=bt_sem_id, bt_start=bt_start)

            if local_num_experts > 0:
                first_e_id = my_id * local_num_experts
                first_sz = expert_sizes_x2_smem[bt_sem_id, 0, first_e_id]

                @pl.when(first_sz != 0)
                def _first_load():
                    start_fetch_bw1(0, bw1_sem_id=0, bf_id=0, bd1_id=0)
                    start_fetch_bw3(0, bw3_sem_id=0, bf_id=0, bd3_id=0)

            init_carry = jnp.int32(0)

            def compute_expert_batch(local_e_id, curr_se_block):
                e_sem_id_local = local_e_id

                if se_total_blocks > 0:
                    for _ in range(se_before):
                        run_shared_expert_slice(curr_se_block, bt_id, bt_sem_id, out_buf_id)
                        curr_se_block += 1

                wait_a2a_scatter_recv(
                    bt_sem_id=bt_sem_id,
                    e_sem_id=e_sem_id_local,
                    local_e_id=local_e_id,
                )
                expert_ffn(bt_sem_id, e_sem_id_local, local_e_id)

                start_a2a_gather(
                    bt_sem_id=bt_sem_id,
                    e_sem_id=e_sem_id_local,
                    local_e_id=local_e_id,
                )

                if se_total_blocks > 0:
                    for _ in range(se_after):
                        run_shared_expert_slice(curr_se_block, bt_id, bt_sem_id, out_buf_id)
                        curr_se_block += 1

                return curr_se_block

            final_se_block = lax.fori_loop(
                0, local_num_experts, compute_expert_batch, init_carry, unroll=False
            )

            if se_total_blocks > 0:

                def cleanup_body_batch(block_idx, _):
                    run_shared_expert_slice(block_idx, bt_id, bt_sem_id, out_buf_id)
                    return None

                lax.fori_loop(final_se_block, se_total_blocks, cleanup_body_batch, None)

            wait_a2a_gather_recv_all(bt_sem_id=bt_sem_id, total_routed=total_routed)
            sync_barrier()

            acc_and_store_output(
                bt_sem_id=bt_sem_id,
                out_buf_id=out_buf_id,
                total_routed=total_routed,
            )

            start_send_bo(bt_id=bt_id)

            if not disable_a2a:

                def _drain_scatter_and_gather_send(slot, _):
                    scatter_send_sz = a2a_s_sends_x2_smem[slot]

                    @pl.when(scatter_send_sz != 0)
                    def _():
                        ref = a2a_s_x2_hbm.at[slot, pl.ds(0, scatter_send_sz)]
                        pltpu.make_async_copy(
                            src_ref=ref,
                            dst_ref=ref,
                            sem=send_x2_sems.at[slot],
                        ).wait()

                    wait_a2a_gather_send(
                        bt_sem_id=bt_sem_id,
                        e_sem_id=slot,
                        local_e_id=slot,
                    )
                    return None

                lax.fori_loop(
                    0,
                    jnp.int32(local_num_experts),
                    _drain_scatter_and_gather_send,
                    None,
                    unroll=False,
                )

            @pl.when(bt_id + 1 < num_bt)
            def _():
                sync_barrier()

            final_e_sem_id = e_sem_id

        else:
            # === EXISTING PIPELINED PATH ===
            start_a2a_scatter(
                bt_sem_id=bt_sem_id, e_sem_id=e_sem_id, local_e_id=0, bt_start=bt_start
            )

            if local_num_experts > 0:
                first_e_id = my_id * local_num_experts
                first_sz = expert_sizes_x2_smem[bt_sem_id, 0, first_e_id]

                @pl.when(first_sz != 0)
                def _first_load():
                    start_fetch_bw1(0, bw1_sem_id=0, bf_id=0, bd1_id=0)
                    start_fetch_bw3(0, bw3_sem_id=0, bf_id=0, bd3_id=0)

            init_carry = (e_sem_id, jnp.int32(0))

            def run_per_expert_pipelined(local_e_id, carry):
                curr_e_sem_id, curr_se_block = carry

                @pl.when(curr_se_block == 0)
                def _():
                    run_shared_expert_slice(0, bt_id, bt_sem_id, out_buf_id)

                curr_se_block = lax.select(curr_se_block == 0, jnp.int32(1), curr_se_block)

                next_e_sem_id = (curr_e_sem_id + jnp.int32(1)) % jnp.int32(expert_buffer_count)
                next_local_e_id = local_e_id + 1

                @pl.when(next_local_e_id < local_num_experts)
                def _():
                    # The scatter below refills the slot of expert
                    # `next_local_e_id - expert_buffer_count` on every device. A barrier
                    # at the top of iteration b means every device has finished experts
                    # <= b - 1 (staging reads and recv waits on their slots), which
                    # covers the scatters of iterations b .. b + expert_buffer_count - 2.
                    # So one barrier every `expert_buffer_count - 1` experts, starting at
                    # the first reuse, fences every reused slot.
                    @pl.when(
                        (next_local_e_id >= expert_buffer_count)
                        & ((next_local_e_id - expert_buffer_count) % (expert_buffer_count - 1) == 0)
                    )
                    def _wait_before_buffer_reuse():
                        sync_barrier()

                    start_a2a_scatter(
                        bt_sem_id=bt_sem_id,
                        e_sem_id=next_e_sem_id,
                        local_e_id=next_local_e_id,
                        bt_start=bt_start,
                    )

                for _ in range(se_before):
                    run_shared_expert_slice(curr_se_block, bt_id, bt_sem_id, out_buf_id)
                    curr_se_block += 1

                wait_a2a_scatter_recv(
                    bt_sem_id=bt_sem_id, e_sem_id=curr_e_sem_id, local_e_id=local_e_id
                )
                expert_ffn(bt_sem_id, curr_e_sem_id, local_e_id)

                start_a2a_gather(bt_sem_id=bt_sem_id, e_sem_id=curr_e_sem_id, local_e_id=local_e_id)

                for _ in range(se_after):
                    run_shared_expert_slice(curr_se_block, bt_id, bt_sem_id, out_buf_id)
                    curr_se_block += 1

                wait_a2a_scatter_send(
                    bt_sem_id=bt_sem_id,
                    e_sem_id=curr_e_sem_id,
                    local_e_id=local_e_id,
                )
                return (next_e_sem_id, curr_se_block)

            final_carry = lax.fori_loop(
                0, local_num_experts, run_per_expert_pipelined, init_carry, unroll=False
            )
            final_e_sem_id, final_se_block = final_carry

            def cleanup_body(block_idx, _):
                run_shared_expert_slice(block_idx, bt_id, bt_sem_id, out_buf_id)
                return None

            lax.fori_loop(final_se_block, se_total_blocks, cleanup_body, None)

            wait_a2a_gather_recv_all(bt_sem_id=bt_sem_id)
            # The last `expert_buffer_count` experts' slots are not reused in this bt
            # tile; drain their local gather copies before reading a2a_g_hbm.
            tail_start = max(local_num_experts - expert_buffer_count, 0)
            for tail_local_e_id in range(tail_start, local_num_experts):
                wait_a2a_gather_local(
                    bt_sem_id=bt_sem_id,
                    e_sem_id=(e_sem_id + tail_local_e_id) % expert_buffer_count,
                    local_e_id=tail_local_e_id,
                )
            sync_barrier()

            acc_and_store_output(bt_sem_id=bt_sem_id, out_buf_id=out_buf_id)

            start_send_bo(bt_id=bt_id)

            for tail_local_e_id in range(tail_start, local_num_experts):
                tail_sem_id = (e_sem_id + tail_local_e_id) % expert_buffer_count
                wait_a2a_gather_send(
                    bt_sem_id=bt_sem_id,
                    e_sem_id=tail_sem_id,
                    local_e_id=tail_local_e_id,
                )

            @pl.when(bt_id + 1 < num_bt)
            def _():
                sync_barrier()

            final_e_sem_id = final_e_sem_id

        return final_e_sem_id

    if num_bt == 1:
        run_bt(jnp.int32(0), jnp.int32(0))
        wait_store_output(bt_id=jnp.int32(0))
    else:
        lax.fori_loop(0, num_bt, run_bt, jnp.int32(0), unroll=False)
        # Drain outstanding output stores (matches epic wait_send_bo for last two bts).
        wait_store_output(bt_id=jnp.int32(num_bt - 2))
        wait_store_output(bt_id=jnp.int32(num_bt - 1))

    ### ------- Kernel end ------- ###


def _validate_fused_ep_moe_args(
    *,
    mesh: jax.sharding.Mesh,
    tokens: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w3: jax.Array,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    top_k: int,
    quant_block_k: int | None,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w3_scale: jax.Array | None,
    w1_shared: jax.Array | None,
    w2_shared: jax.Array | None,
    w3_shared: jax.Array | None,
    w1_shared_scale: jax.Array | None,
    w2_shared_scale: jax.Array | None,
    w3_shared_scale: jax.Array | None,
    b1: jax.Array | None,
    b2: jax.Array | None,
    b3: jax.Array | None,
    block_config: FusedMoEBlockConfig,
    dp_axis_name: str,
    tp_axis_name: str,
) -> None:
    if len(mesh.shape) != 2:
        raise NotImplementedError("Only 2D mesh is supported.")

    ep_size = get_ep_size(mesh, dp_axis_name, tp_axis_name)
    num_tokens, hidden_size = tokens.shape
    num_experts, intermediate_size, _ = w2.shape

    if w1.shape != (num_experts, hidden_size, intermediate_size):
        raise ValueError(
            f"Expected {w1.shape=} to be {(num_experts, hidden_size, intermediate_size)}."
        )

    if w2.shape != (num_experts, intermediate_size, hidden_size):
        raise ValueError(
            f"Expected {w2.shape=} to be" f" {(num_experts, intermediate_size, hidden_size)}."
        )

    if w3.shape != (num_experts, hidden_size, intermediate_size):
        raise ValueError(
            f"Expected {w3.shape=} to be {(num_experts, hidden_size, intermediate_size)}."
        )

    if topk_weights.shape != (num_tokens, top_k):
        raise ValueError(f"Expected {topk_weights.shape=} to be {(num_tokens, top_k)}.")

    if topk_ids.shape != (num_tokens, top_k):
        raise ValueError(f"Expected {topk_ids.shape=} to be {(num_tokens, top_k)}.")

    validate_fused_moe_block_config(
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        dtype=tokens.dtype,
        ep_size=ep_size,
        quant_block_k=quant_block_k,
        block_config=block_config,
    )

    # Mosaic DMA tiling constraint for `start_fetch_topk`: the slice shape along the
    # token dimension must be aligned to the underlying HBM tiling of topk weights/ids.
    local_num_tokens = num_tokens // ep_size
    topk_bits = jnp.dtype(topk_weights.dtype).itemsize * 8
    topk_tile0 = math.gcd(256 // topk_bits, local_num_tokens)
    if block_config.bt % topk_tile0 != 0:
        raise ValueError(
            "Unsupported block_config.bt for topk tiling: "
            f"bt={block_config.bt} must be divisible by topk_tile0={topk_tile0} "
            f"(local_num_tokens={local_num_tokens})."
        )

    # Note: block_config.bt is the outer expert-side token tile (routing/comm + output tiling);
    # block_config.bts is the inner token staging tile used inside expert_ffn.

    # Note: we should dump scale as the kernel expected shape in the
    # checkpoint offline or reshape right after weight loading.
    if w1_scale is not None:
        if quant_block_k is None:
            raise ValueError("Expected quant_block_k to be set when w1_scale is provided.")
        expected_w1_scale_shape = (
            num_experts,
            hidden_size // quant_block_k,
            1,
            intermediate_size,
        )
        if w1_scale.shape != expected_w1_scale_shape:
            raise ValueError(f"Expected {w1_scale.shape=} to be {expected_w1_scale_shape}.")
        if w1_scale.dtype != jnp.float32:
            w1_scale = w1_scale.astype(jnp.float32)

    if w2_scale is not None:
        if quant_block_k is None:
            raise ValueError("Expected quant_block_k to be set when w2_scale is provided.")
        expected_w2_scale_shape = (
            num_experts,
            intermediate_size // quant_block_k,
            1,
            hidden_size,
        )
        if w2_scale.shape != expected_w2_scale_shape:
            raise ValueError(f"Expected {w2_scale.shape=} to be {expected_w2_scale_shape}.")
        if w2_scale.dtype != jnp.float32:
            w2_scale = w2_scale.astype(jnp.float32)

    if w3_scale is not None:
        if quant_block_k is None:
            raise ValueError("Expected quant_block_k to be set when w3_scale is provided.")
        expected_w3_scale_shape = (
            num_experts,
            hidden_size // quant_block_k,
            1,
            intermediate_size,
        )
        if w3_scale.shape != expected_w3_scale_shape:
            raise ValueError(f"Expected {w3_scale.shape=} to be {expected_w3_scale_shape}.")
        if w3_scale.dtype != jnp.float32:
            w3_scale = w3_scale.astype(jnp.float32)

    if b1 is not None:
        expected_b1_shape = (num_experts, 1, intermediate_size)
        if b1.shape != expected_b1_shape:
            raise ValueError(f"Expected {b1.shape=} to be {expected_b1_shape}.")
        if b1.dtype != jnp.float32:
            b1 = b1.astype(jnp.float32)

    if b2 is not None:
        expected_b2_shape = (num_experts, 1, hidden_size)
        if b2.shape != expected_b2_shape:
            raise ValueError(f"Expected {b2.shape=} to be {expected_b2_shape}.")

    if b3 is not None:
        expected_b3_shape = (num_experts, 1, intermediate_size)
        if b3.shape != expected_b3_shape:
            raise ValueError(f"Expected {b3.shape=} to be {expected_b3_shape}.")
        if b3.dtype != jnp.float32:
            b3 = b3.astype(jnp.float32)

    if w1_shared is not None:
        if w3_shared is None or w2_shared is None:
            raise ValueError("w1_shared, w3_shared, and w2_shared must be provided together.")

        se_intermediate_size = w2_shared.shape[0]

        if se_intermediate_size % block_config.bse != 0:
            raise ValueError(
                f"Shared Expert intermediate size ({se_intermediate_size}) must be divisible by bse ({block_config.bse})."
            )

        if w1_shared.shape != (hidden_size, se_intermediate_size):
            raise ValueError(
                f"Expected w1_shared shape ({hidden_size}, {se_intermediate_size}), got {w1_shared.shape}"
            )
        if w3_shared.shape != (hidden_size, se_intermediate_size):
            raise ValueError(
                f"Expected w3_shared shape ({hidden_size}, {se_intermediate_size}), got {w3_shared.shape}"
            )
        if w2_shared.shape != (se_intermediate_size, hidden_size):
            raise ValueError(
                f"Expected w2_shared shape ({se_intermediate_size}, {hidden_size}), got {w2_shared.shape}"
            )

        if quant_block_k is not None:
            if w1_shared_scale is not None:
                expected_w1_shared_scale = (
                    1,
                    1,
                    se_intermediate_size,
                )
                if w1_shared_scale.shape != expected_w1_shared_scale:
                    raise ValueError(
                        f"Expected {w1_shared_scale.shape=} to be {expected_w1_shared_scale}"
                    )
                if w1_shared_scale.dtype != jnp.float32:
                    raise ValueError("w1_shared_scale must be float32")

            if w3_shared_scale is not None:
                expected_w3_shared_scale = (
                    1,
                    1,
                    se_intermediate_size,
                )
                if w3_shared_scale.shape != expected_w3_shared_scale:
                    raise ValueError(
                        f"Expected {w3_shared_scale.shape=} to be {expected_w3_shared_scale}"
                    )
                if w3_shared_scale.dtype != jnp.float32:
                    raise ValueError("w3_shared_scale must be float32")

            if w2_shared_scale is not None:
                expected_w2_shared_scale = (1, 1, hidden_size)
                if w2_shared_scale.shape != expected_w2_shared_scale:
                    raise ValueError(
                        f"Expected {w2_shared_scale.shape=} to be {expected_w2_shared_scale}"
                    )
                if w2_shared_scale.dtype != jnp.float32:
                    raise ValueError("w2_shared_scale must be float32")


def compute_local_expert_sizes(topk_ids: jax.Array, num_experts: int) -> jax.Array:
    """Count routed tokens per expert for one local token tile.

    Must be called inside shard_map, where topk_ids is the device-local slice.
    Invalid/padded expert ids are accumulated into a sentinel bucket and dropped.
    """
    flat_ids = topk_ids.flatten()
    valid = (flat_ids >= 0) & (flat_ids < num_experts)
    safe_ids = jnp.where(valid, flat_ids, num_experts)
    counts = jnp.bincount(safe_ids, length=num_experts + 1)[:num_experts]
    return counts[None, :].astype(jnp.int32)


def jax_allreduce_metadata_by_bt(
    topk_ids: jax.Array,  # (num_tokens, top_k) int32
    num_experts: int,
    bt: int,
    num_devices: int,
    dp_axis_name: str,
    tp_axis_name: str,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute the per-bt metadata normally produced inside the Pallas kernel.

    Returns:
        starts: (num_bt, 1, num_experts) int32
        sizes: (num_bt, 1, num_experts) int32
        d2e_counts: (num_bt, num_devices, 1, num_experts) int32
    """
    num_tokens = topk_ids.shape[0]
    if num_tokens % bt != 0:
        raise ValueError(f"Expected local topk_ids tokens ({num_tokens}) to be divisible by {bt=}.")

    topk_ids_by_bt = topk_ids.reshape(num_tokens // bt, bt, topk_ids.shape[-1])
    local_sizes = jax.vmap(compute_local_expert_sizes, in_axes=(0, None))(
        topk_ids_by_bt,
        num_experts,
    )

    all_sizes = lax.all_gather(
        local_sizes,
        axis_name=(dp_axis_name, tp_axis_name),
        axis=1,
        tiled=True,
    )
    all_sizes = all_sizes.astype(jnp.int32)
    if all_sizes.shape[1] != num_devices:
        raise ValueError(
            f"Expected gathered metadata axis to be {num_devices}, got {all_sizes.shape}."
        )

    sizes = jnp.sum(all_sizes, axis=1, keepdims=True).astype(jnp.int32)

    dp_rank = lax.axis_index(dp_axis_name)
    tp_rank = lax.axis_index(tp_axis_name)
    tp_size = lax.axis_size(tp_axis_name)
    my_id = dp_rank * tp_size + tp_rank
    # Only this device's prefix is consumed by the Pallas kernel. Computing
    # starts for every device adds decode-side work without changing outputs.
    device_ids = lax.broadcasted_iota(jnp.int32, (num_devices,), 0)
    prefix_mask = device_ids < my_id
    starts = jnp.sum(
        jnp.where(prefix_mask[None, :, None], all_sizes, jnp.zeros_like(all_sizes)),
        axis=1,
        keepdims=True,
    ).astype(jnp.int32)

    d2e_counts = all_sizes[:, :, None, :]
    return starts, sizes, d2e_counts


@functools.partial(
    jax.jit,
    static_argnames=[
        "mesh",
        "top_k",
        "use_grouped_topk",
        "num_groups",
        "top_k_groups",
        "renormalize_topk_logits",
        "routed_scaling_factor",
        "act_fn",
        "disable_a2a",
        "disable_dynamic_ffn1",
        "disable_dynamic_ffn2",
        "disable_weight_load",
        "disable_a2a_s_tile_read",
        "disable_a2a_s_acc_tile_write",
        "disable_shared_expert",
        "disable_all_reduce_metadata",
        "disable_sync_barrier",
        "use_jax_allreduce_metadata",
        "vmem_2d_tile_relayout",
        "vmem_packed_sublane_transpose",
        "quant_block_k",
        "block_config",
        "dp_axis_name",
        "tp_axis_name",
    ],
)
def fused_ep_moe(
    mesh: jax.sharding.Mesh,
    tokens: jax.Array,  # (num_tokens, hidden_size)
    w1: jax.Array,  # (num_experts, hidden_size, intermediate_size)
    w2: jax.Array,  # (num_experts, intermediate_size, hidden_size)
    w3: jax.Array,  # (num_experts, hidden_size, intermediate_size)
    topk_weights: jax.Array,  # (num_tokens, top_k)
    topk_ids: jax.Array,  # (num_tokens, top_k)
    top_k: int,
    *,
    use_grouped_topk: bool = False,
    num_groups: int = 1,
    top_k_groups: int = 1,
    renormalize_topk_logits: bool = False,
    routed_scaling_factor: float | None = None,
    act_fn: str = "silu",
    # Profiling / ablation flags (reserved; no-op in this branch).
    disable_a2a: bool = False,
    disable_dynamic_ffn1: bool = False,
    disable_dynamic_ffn2: bool = False,
    disable_weight_load: bool = False,
    disable_a2a_s_tile_read: bool = False,
    disable_a2a_s_acc_tile_write: bool = False,
    disable_shared_expert: bool = False,
    disable_all_reduce_metadata: bool = False,
    disable_sync_barrier: bool = False,
    use_jax_allreduce_metadata: bool = True,
    vmem_2d_tile_relayout: bool = True,
    vmem_packed_sublane_transpose: bool = True,
    # Quantization block size along the K (reduction) dimension.  Models with
    # 2D block-wise quantization (block_k, block_n) have their scales expanded
    # to 1D format at weight-loading time by _expand_moe_block_scale(), so the
    # kernel only ever sees per-column (1D) scales shaped (E, K//block_k, 1, N).
    quant_block_k: int | None = None,
    w1_scale: jax.Array | None = None,
    w2_scale: jax.Array | None = None,
    w3_scale: jax.Array | None = None,
    w1_shared: jax.Array | None = None,
    w2_shared: jax.Array | None = None,
    w3_shared: jax.Array | None = None,
    w1_shared_scale: jax.Array | None = None,
    w2_shared_scale: jax.Array | None = None,
    w3_shared_scale: jax.Array | None = None,
    b1: jax.Array | None = None,  # F32(num_experts, 1, intermediate_size)
    b2: jax.Array | None = None,  # F32(num_experts, 1, hidden_size)
    b3: jax.Array | None = None,  # F32(num_experts, 1, intermediate_size)
    block_config: FusedMoEBlockConfig | None = None,
    dp_axis_name: str = "data",
    tp_axis_name: str = "tensor",
):

    ep_size = get_ep_size(mesh, dp_axis_name, tp_axis_name)
    if ep_size > 1 and not disable_a2a:
        if disable_all_reduce_metadata:
            raise ValueError(
                "disable_all_reduce_metadata is only supported with disable_a2a=True or ep_size=1."
            )
        if disable_sync_barrier:
            raise ValueError(
                "disable_sync_barrier is only supported with disable_a2a=True or ep_size=1."
            )

    num_experts, intermediate_size, _ = w2.shape
    if block_config is None:
        from .tuned_block_configs import get_tuned_fused_moe_block_config

        num_tokens, hidden_size = tokens.shape
        block_config = get_tuned_fused_moe_block_config(
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=tokens.dtype,
            weight_dtype=w1.dtype,
            ep_size=ep_size,
            use_shared_expert=(w1_shared is not None),
            use_grouped_topk=use_grouped_topk,
        )
    block_config = block_config.effective_for(
        num_tokens=tokens.shape[0],
        ep_size=ep_size,
        dtype=tokens.dtype,
        quant_block_k=quant_block_k,
        intermediate_size=intermediate_size,
    )
    _validate_fused_ep_moe_args(
        mesh=mesh,
        tokens=tokens,
        w1=w1,
        w2=w2,
        w3=w3,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        top_k=top_k,
        quant_block_k=quant_block_k,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w3_scale=w3_scale,
        w1_shared=w1_shared,
        w2_shared=w2_shared,
        w3_shared=w3_shared,
        w1_shared_scale=w1_shared_scale,
        w2_shared_scale=w2_shared_scale,
        w3_shared_scale=w3_shared_scale,
        b1=b1,
        b2=b2,
        b3=b3,
        block_config=block_config,
        dp_axis_name=dp_axis_name,
        tp_axis_name=tp_axis_name,
    )

    num_devices = ep_size

    num_tokens, hidden_size = tokens.shape
    local_num_experts = num_experts // ep_size
    se_inter_size = w2_shared.shape[0] if w2_shared is not None else 0

    local_num_tokens = num_tokens // ep_size
    bt = block_config.bt
    if bt <= 0:
        raise ValueError(f"Expected {bt=} to be > 0.")
    needs_jax_allreduce = use_jax_allreduce_metadata and ep_size > 1 and not disable_a2a
    padded_num_experts = align_to(num_experts, 128)
    padded_top_k = align_to(top_k, 128)
    t_dtype = tokens.dtype
    t_packing = get_dtype_packing(t_dtype)
    hidden_per_pack = hidden_size // t_packing
    # With run_bt tiling in the pallas kernel, a2a scratch only needs to cover one
    # bt tile. Each destination buffer holds tokens for one global expert; even
    # with top-k routing, one expert receives at most bt * num_devices tokens.
    a2a_max_tokens = align_to(bt * num_devices, block_config.bts)
    a2a_max_tokens_with_top_k = a2a_max_tokens

    # A2A ring buffer depth: use all local experts when feasible (eliminates
    # buffer-reuse barriers), but fall back when prefill tiles make the scratch
    # too large for HBM.  Each slot costs two scatter buffers of shape
    # [a2a_max_tokens, hidden_size] in t_dtype.
    a2a_scratch_budget = int(_device_hbm_bytes() * _A2A_HBM_FRACTION)
    bytes_per_slot = 2 * a2a_max_tokens * hidden_size * jnp.dtype(t_dtype).itemsize
    expert_buffer_count = min(local_num_experts, max(2, a2a_scratch_budget // bytes_per_slot))
    bd1_per_pack = block_config.bd1 // t_packing
    bd2_per_pack = block_config.bd2 // t_packing
    num_bf = intermediate_size // block_config.bf
    num_bd1 = hidden_size // block_config.bd1
    num_bd2 = hidden_size // block_config.bd2
    vmem_2d_cache_bytes = (
        2
        * t_packing
        * a2a_max_tokens
        * max(bd1_per_pack, bd2_per_pack)
        * jnp.dtype(t_dtype).itemsize
    )
    assert block_config.bts is not None
    # 3D b_acc_vmem `(2, a2a_max_tokens, bf)` and the 2D token/result caches
    # `(t_packing, a2a_max_tokens, bd_per_pack)` place `a2a_max_tokens` on the
    # TPU VMEM sublane dimension (`T(8, 128)`). Mosaic requires dynamic slices
    # and vector stores along that dimension (`tile_start = i * bts`,
    # `btc_id * btc`) to be 8-row aligned, so fall back to the 4D untiled
    # accumulator layout when `bts` or `btc` is not a multiple of 8 (e.g.
    # small-batch decode with `bt = bts = 2` or `4`).
    use_vmem_2d_relayout = (
        vmem_2d_tile_relayout and block_config.bts % 8 == 0 and block_config.btc % 8 == 0
    )
    use_x_2d_cache = (
        use_vmem_2d_relayout
        and num_bd1 == 1
        and num_bf > 1
        and not disable_dynamic_ffn1
        and vmem_2d_cache_bytes <= 8 * 1024 * 1024
    )
    use_res_2d_cache = (
        use_vmem_2d_relayout
        and num_bd2 == 1
        and num_bf > 1
        and not disable_dynamic_ffn2
        and vmem_2d_cache_bytes <= 8 * 1024 * 1024
    )

    # Note: we should dump scale as the kernel expected shape in the
    # checkpoint offline or reshape right after weight loading.
    if w1_scale is not None and w1_scale.dtype != jnp.float32:
        w1_scale = w1_scale.astype(jnp.float32)
    if w2_scale is not None and w2_scale.dtype != jnp.float32:
        w2_scale = w2_scale.astype(jnp.float32)
    if w3_scale is not None and w3_scale.dtype != jnp.float32:
        w3_scale = w3_scale.astype(jnp.float32)
    if b1 is not None and b1.dtype != jnp.float32:
        b1 = b1.astype(jnp.float32)
    if b2 is not None and b2.dtype != jnp.float32:
        b2 = b2.astype(jnp.float32)
    if b3 is not None and b3.dtype != jnp.float32:
        b3 = b3.astype(jnp.float32)

    if w1_shared_scale is not None and w1_shared_scale.dtype != jnp.float32:
        w1_shared_scale = w1_shared_scale.astype(jnp.float32)
    if w2_shared_scale is not None and w2_shared_scale.dtype != jnp.float32:
        w2_shared_scale = w2_shared_scale.astype(jnp.float32)
    if w3_shared_scale is not None and w3_shared_scale.dtype != jnp.float32:
        w3_shared_scale = w3_shared_scale.astype(jnp.float32)

    hbm_block_spec = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    renorm_str = "-renorm_k" if renormalize_topk_logits else ""
    scope_name = (
        f"fused-moe-k_{top_k}{renorm_str}"
        f"-bt_{block_config.bt}_{block_config.bts}_{block_config.btc}-bf_{block_config.bf}_{block_config.bfc}"
        f"-bd1_{block_config.bd1}_{block_config.bd1c}-bd2_{block_config.bd2}_{block_config.bd2c}"
    )
    if use_grouped_topk:
        scope_name += f"-grp_{num_groups}_{top_k_groups}"

    if w1_shared is not None:
        scope_name += f"-shared_expert_bse_{block_config.bse}"

    w1_scale_scratch = None
    if w1_scale is not None:
        assert quant_block_k is not None
        w1_scale_shape = (2, t_packing, bd1_per_pack // quant_block_k, 1, block_config.bf)
        w1_scale_scratch = pltpu.VMEM(w1_scale_shape, jnp.float32)
    w3_scale_scratch = None
    if w3_scale is not None:
        assert quant_block_k is not None
        w3_scale_shape = (2, t_packing, bd1_per_pack // quant_block_k, 1, block_config.bf)
        w3_scale_scratch = pltpu.VMEM(w3_scale_shape, jnp.float32)

    w2_scale_scratch = None
    if w2_scale is not None:
        assert quant_block_k is not None
        w2_scale_shape = (2, t_packing, block_config.bf // quant_block_k, 1, bd2_per_pack)
        w2_scale_scratch = pltpu.VMEM(w2_scale_shape, jnp.float32)

    b1_scratch = None if b1 is None else pltpu.VMEM((2, 1, block_config.bf), jnp.float32)
    b3_scratch = None if b3 is None else pltpu.VMEM((2, 1, block_config.bf), jnp.float32)
    b2_scratch = None if b2 is None else pltpu.VMEM((2, t_packing, 1, bd2_per_pack), jnp.float32)
    scratch_shapes = (
        # Routing / metadata.
        pltpu.SMEM((2, bt, padded_top_k), jnp.int32),  # t2e_routing_x2_smem
        pltpu.SMEM((2, num_devices, 1, padded_num_experts), jnp.int32),  # d2e_count_x2_smem
        pltpu.SMEM((2, 2, padded_num_experts), jnp.int32),  # expert_offsets_x2_smem
        pltpu.SMEM((2, 1, padded_num_experts), jnp.int32),  # expert_starts_x2_smem
        pltpu.SMEM((2, 1, padded_num_experts), jnp.int32),  # expert_sizes_x2_smem
        pltpu.SMEM((expert_buffer_count,), jnp.int32),  # a2a_s_sends_x2_smem
        pltpu.VMEM(
            (2, top_k, math.gcd(bt, 16), t_packing, hidden_per_pack),
            t_dtype,
        ),  # a2a_g_acc_vmem
        # Expert compute scratch.
        pltpu.VMEM((2, bt, padded_top_k), jnp.float32),  # b_topk_weights_x2_vmem
        pltpu.VMEM((2, bt, padded_top_k), jnp.int32),  # b_topk_ids_x2_vmem
        pltpu.VMEM((2, bt, hidden_size), t_dtype),  # b_output_x2_vmem
        pltpu.VMEM((2, t_packing, bd1_per_pack, block_config.bf), w1.dtype),  # b_w1_x2_vmem
        pltpu.VMEM((2, t_packing, bd1_per_pack, block_config.bf), w3.dtype),  # b_w3_x2_vmem
        pltpu.VMEM((2, t_packing, block_config.bf, bd2_per_pack), w2.dtype),  # b_w2_x2_vmem
        w1_scale_scratch,  # b_w1_scale_x2_vmem
        w3_scale_scratch,  # b_w3_scale_x2_vmem
        w2_scale_scratch,  # b_w2_scale_x2_vmem
        b1_scratch,  # b_b1_x2_vmem
        b3_scratch,  # b_b3_x2_vmem
        b2_scratch,  # b_b2_x2_vmem
        (
            pltpu.VMEM((2, a2a_max_tokens, block_config.bf), jnp.float32)
            if use_vmem_2d_relayout
            else pltpu.VMEM((2, a2a_max_tokens, 1, block_config.bf), jnp.float32)
        ),  # b_acc_vmem
        pltpu.VMEM((2, block_config.bts, t_packing, bd1_per_pack), t_dtype),  # b_stage_x2_vmem
        pltpu.VMEM(
            (3, block_config.bts, t_packing, bd2_per_pack),
            t_dtype,
        ),  # a2a_s_acc_stage_x3_vmem
        (
            pltpu.VMEM((t_packing, a2a_max_tokens, bd1_per_pack), t_dtype)
            if use_x_2d_cache
            else None
        ),  # b_x_2d_vmem
        (
            pltpu.VMEM((t_packing, a2a_max_tokens, bd2_per_pack), t_dtype)
            if use_res_2d_cache
            else None
        ),  # b_res_2d_vmem
        (
            None if w1_shared is None else pltpu.VMEM((2, 2, bt, t_packing, bd1_per_pack), t_dtype)
        ),  # b_se_tokens_vmem
        (
            None
            if w1_shared is None
            else pltpu.VMEM(
                (2, t_packing, block_config.bd1 // t_packing, block_config.bse), w1.dtype
            )
        ),  # b_se_w1_x2_vmem
        (
            None
            if w3_shared is None
            else pltpu.VMEM(
                (2, t_packing, block_config.bd1 // t_packing, block_config.bse), w3.dtype
            )
        ),  # b_se_w3_x2_vmem
        (
            None
            if w2_shared is None
            else pltpu.VMEM(
                (2, t_packing, block_config.bse, block_config.bd2 // t_packing), w2.dtype
            )
        ),  # b_se_w2_x2_vmem
        (
            None if w1_shared_scale is None else pltpu.VMEM((1, 1, se_inter_size), jnp.float32)
        ),  # b_se_w1_scale_all
        (
            None if w3_shared_scale is None else pltpu.VMEM((1, 1, se_inter_size), jnp.float32)
        ),  # b_se_w3_scale_all
        (
            None if w2_shared_scale is None else pltpu.VMEM((1, 1, hidden_size), jnp.float32)
        ),  # b_se_w2_scale_all
        (
            None if w1_shared is None else pltpu.VMEM((2, bt, hidden_size), jnp.float32)
        ),  # b_se_acc_vmem
        # Semaphores.
        pltpu.SemaphoreType.DMA((2,)),  # token_stage_x2_sems
        pltpu.SemaphoreType.DMA((3,)),  # acc_stage_x3_sems
        pltpu.SemaphoreType.DMA((2, 19)),  # local_sems
        pltpu.SemaphoreType.DMA((expert_buffer_count,)),  # send_x2_sems
        pltpu.SemaphoreType.DMA((expert_buffer_count,)),  # recv_x2_sems
        pltpu.SemaphoreType.DMA((expert_buffer_count,)),  # gather_send_x2_sems
        (
            pltpu.SemaphoreType.DMA((expert_buffer_count,))
            if expert_buffer_count < local_num_experts
            else None
        ),  # gather_local_x2_sems
        pltpu.SemaphoreType.DMA,  # a2a_gather_sem
        pltpu.SemaphoreType.DMA((2,)),  # a2a_acc_sems
        pltpu.SemaphoreType.BARRIER,  # barrier_sem
    )

    fused_moe = jax.named_scope(scope_name)(
        pl.pallas_call(
            functools.partial(
                _fused_ep_moe_kernel,
                top_k=top_k,
                dp_axis_name=dp_axis_name,
                tp_axis_name=tp_axis_name,
                act_fn=act_fn,
                disable_a2a=disable_a2a,
                disable_dynamic_ffn1=disable_dynamic_ffn1,
                disable_dynamic_ffn2=disable_dynamic_ffn2,
                disable_weight_load=disable_weight_load,
                disable_a2a_s_tile_read=disable_a2a_s_tile_read,
                disable_a2a_s_acc_tile_write=disable_a2a_s_acc_tile_write,
                disable_shared_expert=disable_shared_expert,
                disable_all_reduce_metadata=disable_all_reduce_metadata,
                disable_sync_barrier=disable_sync_barrier,
                use_jax_allreduce_metadata=use_jax_allreduce_metadata,
                vmem_2d_tile_relayout=use_vmem_2d_relayout,
                vmem_packed_sublane_transpose=vmem_packed_sublane_transpose,
                quant_block_k=quant_block_k,
                bt=bt,
                bf=block_config.bf,
                bd1=block_config.bd1,
                bd2=block_config.bd2,
                bts=block_config.bts,
                btc=block_config.btc,
                bfc=block_config.bfc,
                bd1c=block_config.bd1c,
                bd2c=block_config.bd2c,
                bse=block_config.bse,
            ),
            out_shape=jax.ShapeDtypeStruct((local_num_tokens, hidden_size), t_dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                in_specs=[
                    hbm_block_spec,  # tokens_hbm
                    hbm_block_spec,  # w1_hbm
                    hbm_block_spec,  # w2_hbm
                    hbm_block_spec,  # w3_hbm
                    None if w1_scale is None else hbm_block_spec,  # w1_scale_hbm
                    None if w2_scale is None else hbm_block_spec,  # w2_scale_hbm
                    None if w3_scale is None else hbm_block_spec,  # w3_scale_hbm
                    None if b1 is None else hbm_block_spec,  # b1_hbm
                    None if b2 is None else hbm_block_spec,  # b2_hbm
                    None if b3 is None else hbm_block_spec,  # b3_hbm
                    hbm_block_spec,  # topk_weights_hbm
                    hbm_block_spec,  # topk_ids_hbm
                    hbm_block_spec,  # a2a_s_x2_hbm
                    hbm_block_spec,  # a2a_s_acc_x2_hbm
                    hbm_block_spec,  # a2a_g_hbm
                    None if w1_shared is None else hbm_block_spec,  # w1_shared_hbm
                    None if w3_shared is None else hbm_block_spec,  # w3_shared_hbm
                    None if w2_shared is None else hbm_block_spec,  # w2_shared_hbm
                    None if w1_shared_scale is None else hbm_block_spec,  # w1_shared_scale_hbm
                    None if w3_shared_scale is None else hbm_block_spec,  # w3_shared_scale_hbm
                    None if w2_shared_scale is None else hbm_block_spec,  # w2_shared_scale_hbm
                    None if not needs_jax_allreduce else hbm_block_spec,  # metadata_starts_hbm
                    None if not needs_jax_allreduce else hbm_block_spec,  # metadata_sizes_hbm
                    None if not needs_jax_allreduce else hbm_block_spec,  # metadata_d2e_counts_hbm
                ],
                out_specs=pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                scratch_shapes=scratch_shapes,
            ),
            compiler_params=pltpu.CompilerParams(
                collective_id=0,
                allow_collective_id_without_custom_barrier=True,
                has_side_effects=True,
                vmem_limit_bytes=96 * 1024 * 1024,
            ),
            name=scope_name,
        )
    )

    @jax.jit
    @jax.shard_map(
        mesh=mesh,
        in_specs=(
            P(
                (dp_axis_name, tp_axis_name),
            ),  # tokens_hbm
            P(
                (dp_axis_name, tp_axis_name),
            ),  # w1_hbm
            P(
                (dp_axis_name, tp_axis_name),
            ),  # w2_hbm
            P(
                (dp_axis_name, tp_axis_name),
            ),  # w3_hbm
            (
                None
                if w1_scale is None
                else P(
                    (dp_axis_name, tp_axis_name),
                )
            ),  # w1_scale_hbm
            (
                None
                if w2_scale is None
                else P(
                    (dp_axis_name, tp_axis_name),
                )
            ),  # w2_scale_hbm
            (
                None
                if w3_scale is None
                else P(
                    (dp_axis_name, tp_axis_name),
                )
            ),  # w3_scale_hbm
            (
                None
                if b1 is None
                else P(
                    (dp_axis_name, tp_axis_name),
                )
            ),  # b1_hbm
            (
                None
                if b2 is None
                else P(
                    (dp_axis_name, tp_axis_name),
                )
            ),  # b2_hbm
            (
                None
                if b3 is None
                else P(
                    (dp_axis_name, tp_axis_name),
                )
            ),  # b3_hbm
            P(
                (dp_axis_name, tp_axis_name),
            ),  # topk_weights_hbm
            P(
                (dp_axis_name, tp_axis_name),
            ),  # topk_ids_hbm
            P(),  # a2a_s_x2_hbm
            P(),  # a2a_s_acc_x2_hbm
            P(),  # a2a_g_hbm
            None if w1_shared is None else P(),  # w1_shared
            None if w3_shared is None else P(),  # w3_shared
            None if w2_shared is None else P(),  # w2_shared
            None if w1_shared_scale is None else P(),  # w1_shared_scale
            None if w3_shared_scale is None else P(),  # w3_shared_scale
            None if w2_shared_scale is None else P(),  # w2_shared_scale
        ),
        out_specs=P((dp_axis_name, tp_axis_name)),
        check_vma=False,
    )
    def kernel(
        tokens,
        w1,
        w2,
        w3,
        w1_scale,
        w2_scale,
        w3_scale,
        b1,
        b2,
        b3,
        topk_weights,
        topk_ids,
        a2a_s_x2_hbm_scratch,
        a2a_s_acc_x2_hbm_scratch,
        a2a_g_hbm_scratch,
        w1_shared=None,
        w3_shared=None,
        w2_shared=None,
        w1_shared_scale=None,
        w3_shared_scale=None,
        w2_shared_scale=None,
    ):
        tokens = tokens.reshape(-1, t_packing, hidden_size // t_packing)
        if needs_jax_allreduce:
            metadata_starts, metadata_sizes, metadata_d2e_counts = jax_allreduce_metadata_by_bt(
                topk_ids[:, :top_k],
                padded_num_experts,
                bt,
                num_devices,
                dp_axis_name,
                tp_axis_name,
            )
            metadata_starts_arg = pltpu.with_memory_space_constraint(metadata_starts, pltpu.HBM)
            metadata_sizes_arg = pltpu.with_memory_space_constraint(metadata_sizes, pltpu.HBM)
            metadata_d2e_counts_arg = pltpu.with_memory_space_constraint(
                metadata_d2e_counts,
                pltpu.HBM,
            )
        else:
            metadata_starts_arg = None
            metadata_sizes_arg = None
            metadata_d2e_counts_arg = None

        if padded_top_k > top_k:
            topk_ids = jnp.pad(
                topk_ids, ((0, 0), (0, padded_top_k - top_k)), mode="constant", constant_values=-1
            )
            topk_weights = jnp.pad(
                topk_weights,
                ((0, 0), (0, padded_top_k - top_k)),
                mode="constant",
                constant_values=0,
            )

        local_output = fused_moe(
            pltpu.with_memory_space_constraint(tokens, pltpu.HBM),  # tokens_hbm
            pltpu.with_memory_space_constraint(w1, pltpu.HBM),  # w1_hbm
            pltpu.with_memory_space_constraint(w2, pltpu.HBM),  # w2_hbm
            pltpu.with_memory_space_constraint(w3, pltpu.HBM),  # w3_hbm
            (
                None
                if w1_scale is None
                else pltpu.with_memory_space_constraint(w1_scale, pltpu.HBM)
            ),  # w1_scale_hbm
            (
                None
                if w2_scale is None
                else pltpu.with_memory_space_constraint(w2_scale, pltpu.HBM)
            ),  # w2_scale_hbm
            (
                None
                if w3_scale is None
                else pltpu.with_memory_space_constraint(w3_scale, pltpu.HBM)
            ),  # w3_scale_hbm
            (None if b1 is None else pltpu.with_memory_space_constraint(b1, pltpu.HBM)),  # b1_hbm
            (None if b2 is None else pltpu.with_memory_space_constraint(b2, pltpu.HBM)),  # b2_hbm
            (None if b3 is None else pltpu.with_memory_space_constraint(b3, pltpu.HBM)),  # b3_hbm
            pltpu.with_memory_space_constraint(topk_weights, pltpu.HBM),  # topk_weights_hbm
            pltpu.with_memory_space_constraint(topk_ids, pltpu.HBM),  # topk_ids_hbm
            pltpu.with_memory_space_constraint(a2a_s_x2_hbm_scratch, pltpu.HBM),  # a2a_s_x2_hbm
            pltpu.with_memory_space_constraint(
                a2a_s_acc_x2_hbm_scratch, pltpu.HBM
            ),  # a2a_s_acc_x2_hbm
            pltpu.with_memory_space_constraint(a2a_g_hbm_scratch, pltpu.HBM),  # a2a_g_hbm
            (
                None
                if w1_shared is None
                else pltpu.with_memory_space_constraint(w1_shared, pltpu.HBM)
            ),
            (
                None
                if w3_shared is None
                else pltpu.with_memory_space_constraint(w3_shared, pltpu.HBM)
            ),
            (
                None
                if w2_shared is None
                else pltpu.with_memory_space_constraint(w2_shared, pltpu.HBM)
            ),
            (
                None
                if w1_shared_scale is None
                else pltpu.with_memory_space_constraint(w1_shared_scale, pltpu.HBM)
            ),
            (
                None
                if w3_shared_scale is None
                else pltpu.with_memory_space_constraint(w3_shared_scale, pltpu.HBM)
            ),
            (
                None
                if w2_shared_scale is None
                else pltpu.with_memory_space_constraint(w2_shared_scale, pltpu.HBM)
            ),
            metadata_starts_arg,
            metadata_sizes_arg,
            metadata_d2e_counts_arg,
        )
        return local_output

    a2a_s_x2_hbm_scratch = pl.empty(
        (expert_buffer_count, a2a_max_tokens_with_top_k, t_packing, hidden_size // t_packing),
        t_dtype,
    )
    a2a_s_acc_x2_hbm_scratch = pl.empty(
        (expert_buffer_count, a2a_max_tokens, t_packing, hidden_size // t_packing),
        t_dtype,
    )
    a2a_g_hbm_scratch = pl.empty((num_experts, bt, t_packing, hidden_size // t_packing), t_dtype)

    return kernel(
        tokens,
        w1,
        w2,
        w3,
        w1_scale,
        w2_scale,
        w3_scale,
        b1,
        b2,
        b3,
        topk_weights,
        topk_ids,
        a2a_s_x2_hbm_scratch,
        a2a_s_acc_x2_hbm_scratch,
        a2a_g_hbm_scratch,
        w1_shared,
        w3_shared,
        w2_shared,
        w1_shared_scale,
        w3_shared_scale,
        w2_shared_scale,
    )
