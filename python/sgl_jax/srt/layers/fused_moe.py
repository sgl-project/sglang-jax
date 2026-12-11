"""Fused Expert-Parallel MoE layer using Pallas kernel."""

import os

import jax
from flax import nnx
from jax import numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from sgl_jax.srt.eplb.expert_location import get_global_expert_location_metadata
from sgl_jax.srt.kernels.fused_moe.v1.kernel import FusedMoEBlockConfig, fused_ep_moe
from sgl_jax.srt.utils.quantization.quantization_utils import (
    is_int4_dtype,
    quantize_tensor,
)


def _expand_moe_block_scale(scale_3d: jax.Array, n_out: int, block_n: int) -> jax.Array:
    """Expand compact 2D MoE block scales to the kernel's fast 1D-ready layout."""
    scale_per_channel = jnp.repeat(scale_3d, block_n, axis=2)[..., :n_out]
    return scale_per_channel[:, :, None, :]


class FusedEPMoE(nnx.Module):
    """
    Expert Parallel MoE layer using fused TPU kernel.

    This layer wraps the optimized fused_ep_moe kernel which combines Top-K selection,
    expert computation, and aggregation into a single efficient operation.

    Key differences from EPMoE:
    - Weight format: w1/w3 are (num_experts, hidden_size, intermediate_size) for gate/up proj
      and w2 is (num_experts, intermediate_size, hidden_size) for down proj
    - Input: Takes router_logits directly instead of pre-computed topk_weights/topk_ids
    - Implementation: Uses Pallas kernel with manual memory management for TPU optimization

    Args:
        hidden_size: Hidden size of the model
        num_experts: Total number of experts
        num_experts_per_tok: Number of experts to select per token (top_k)
        ep_size: Expert parallel size (number of devices to shard experts across)
        mesh: JAX mesh for distributed execution
        intermediate_dim: Intermediate dimension for expert FFN
        weight_dtype: Data type for weights
        dtype: Data type for computation
        activation: Activation function ("silu", "gelu", "swigluoai")
        layer_id: Layer index (for debugging)
        renormalize_topk_logits: Whether to renormalize top-k weights
        bt, bf, bd1, bd2, btc, bfc, bd1c, bd2c: Tile size parameters (auto-selected if None)
    """

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        num_experts_per_tok: int,
        ep_size: int,
        mesh: Mesh,
        intermediate_dim: int = 2048,
        weight_dtype: jnp.dtype = jnp.bfloat16,
        dtype: jnp.dtype = jnp.bfloat16,
        activation: str = "silu",
        layer_id: int = 0,
        use_grouped_topk: bool = False,
        num_groups: int = 1,
        top_k_groups: int = 1,
        renormalize_topk_logits: bool = False,
        routed_scaling_factor: float | None = None,
        num_shared_experts: int = 0,
        moe_shared_expert_intermediate_size: int | None = None,
        quantization_config=None,
        enable_act_quant: bool = True,
        # Profiling / ablation flags (primarily for microbenching).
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
    ):
        self.hidden_size = hidden_size
        self.num_experts_per_tok = num_experts_per_tok
        self.intermediate_dim = intermediate_dim
        self.weight_dtype = weight_dtype
        self.dtype = dtype
        self.layer_id = layer_id
        self.ep_size = ep_size
        self.activation = activation
        self.use_grouped_topk = use_grouped_topk
        self.num_groups = num_groups
        self.top_k_groups = top_k_groups
        self.renormalize_topk_logits = renormalize_topk_logits
        self.routed_scaling_factor = routed_scaling_factor
        self.num_shared_experts = num_shared_experts
        self.moe_shared_expert_intermediate_size = (
            moe_shared_expert_intermediate_size or intermediate_dim
        )
        self.mesh = mesh
        self.disable_a2a = disable_a2a
        self.disable_dynamic_ffn1 = disable_dynamic_ffn1
        self.disable_dynamic_ffn2 = disable_dynamic_ffn2
        self.disable_weight_load = disable_weight_load
        self.disable_a2a_s_tile_read = disable_a2a_s_tile_read
        self.disable_a2a_s_acc_tile_write = disable_a2a_s_acc_tile_write
        self.disable_shared_expert = disable_shared_expert
        self.disable_all_reduce_metadata = disable_all_reduce_metadata
        self.disable_sync_barrier = disable_sync_barrier
        self.use_jax_allreduce_metadata = use_jax_allreduce_metadata

        metadata = get_global_expert_location_metadata()
        if metadata is not None and layer_id is not None:
            self.num_experts = metadata.num_physical_experts
        else:
            self.num_experts = num_experts

        if self.num_experts % self.ep_size != 0:
            raise ValueError(
                f"num_experts({self.num_experts}) must be divisible by ep_size ({self.ep_size})"
            )

        self.quantized_dtype = (
            quantization_config.get_moe_weight_dtype() if quantization_config else None
        )
        self.activation_quantized_dtype = (
            quantization_config.get_moe_activation_dtype() if quantization_config else None
        )
        # Optional explicit disable for in-kernel activation quantization. The
        # positive signal comes from quantization_config.moe_activation_dtype.
        self.enable_act_quant_cfg = enable_act_quant

        # Initialize weights.
        self.w1 = nnx.Param(
            jax.random.normal(
                jax.random.key(0),
                (self.num_experts, hidden_size, intermediate_dim),
                dtype=weight_dtype,
                out_sharding=P(("data", "tensor"), None, None),
            )
        )
        self.w3 = nnx.Param(
            jax.random.normal(
                jax.random.key(1),
                (self.num_experts, hidden_size, intermediate_dim),
                dtype=weight_dtype,
                out_sharding=P(("data", "tensor"), None, None),
            )
        )

        self.w2 = nnx.Param(
            jax.random.normal(
                jax.random.key(0),
                (self.num_experts, intermediate_dim, hidden_size),
                dtype=weight_dtype,
                out_sharding=P(("data", "tensor"), None, None),
            )
        )

        self.w1_scale = None
        self.w3_scale = None
        self.w2_scale = None

        if self.num_shared_experts > 0:
            se_inter_dim = self.moe_shared_expert_intermediate_size * self.num_shared_experts

            self.w1_shared = nnx.Param(
                jax.random.normal(
                    jax.random.key(0),
                    (hidden_size, se_inter_dim),
                    dtype=weight_dtype,
                    out_sharding=P(None, None),
                )
            )

            self.w2_shared = nnx.Param(
                jax.random.normal(
                    jax.random.key(0),
                    (se_inter_dim, hidden_size),
                    dtype=weight_dtype,
                    out_sharding=P(None, None),
                )
            )

            self.w3_shared = nnx.Param(
                jax.random.normal(
                    jax.random.key(0),
                    (hidden_size, se_inter_dim),
                    dtype=weight_dtype,
                    out_sharding=P(None, None),
                )
            )
        else:
            self.w1_shared = None
            self.w3_shared = None
            self.w2_shared = None

        self.w1_shared_scale = None
        self.w3_shared_scale = None
        self.w2_shared_scale = None

        # Read block-wise quantization settings from config.
        weight_block_size = (
            getattr(quantization_config, "weight_block_size", None) if quantization_config else None
        )
        if weight_block_size is not None and len(weight_block_size) == 2:
            self.quant_block_k = int(weight_block_size[1])  # block_k
            self.quant_block_n = int(weight_block_size[0])  # block_n
        else:
            self.quant_block_k = None
            self.quant_block_n = None

    def quantize_weights(self, is_static: bool = False, *, abstract: bool = False):
        """Quantize MoE weights in-place. Call once after model loading."""
        if self.quantized_dtype is None:
            return
        if is_static and is_int4_dtype(self.quantized_dtype):
            raise ValueError("Static INT4 checkpoints require moe_backend='epmoe'.")

        # Determine quant_block_k. The v1 kernel requires a block size when
        # scales are provided, so per-channel fp8 must tile to block-256; the v2
        # kernel accepts per-channel (None).
        wsz = (
            self.quant_block_k
            if self.quant_block_k is not None
            else (None if isinstance(self, FusedEPMoEV2) else 256)
        )
        if hasattr(self, "quant_block_k"):
            del self.quant_block_k
        self.quant_block_k = wsz

        mesh_context = (
            jax.sharding.use_abstract_mesh(self.mesh.abstract_mesh)
            if abstract
            else jax.set_mesh(self.mesh)
        )
        with mesh_context:
            if is_static:
                names = ["w1", "w3", "w2"]
                if self.num_shared_experts > 0:
                    names += ["w1_shared", "w3_shared", "w2_shared"]
                for name in names:
                    param = getattr(self, name)
                    if isinstance(param.value, jax.ShapeDtypeStruct):
                        param.value = jax.ShapeDtypeStruct(
                            param.value.shape, self.quantized_dtype, sharding=param.value.sharding
                        )
                ep_scale_sharding = P(("data", "tensor"), None, None, None)

                if wsz is None:
                    # Per-channel: scale shape (E, 1, 1, N)
                    w1_scale_shape = (
                        self.num_experts,
                        1,
                        1,
                        self.intermediate_dim,
                    )
                    w3_scale_shape = w1_scale_shape
                    w2_scale_shape = (
                        self.num_experts,
                        1,
                        1,
                        self.hidden_size,
                    )
                else:
                    # Block-wise: scale shape (E, K//block_k, 1, N)
                    w1_scale_shape = (
                        self.num_experts,
                        self.hidden_size // wsz,
                        1,
                        self.intermediate_dim,
                    )
                    w3_scale_shape = w1_scale_shape
                    w2_scale_shape = (
                        self.num_experts,
                        self.intermediate_dim // wsz,
                        1,
                        self.hidden_size,
                    )

                if hasattr(self, "w1_scale"):
                    del self.w1_scale
                self.w1_scale = nnx.Param(
                    jnp.zeros(w1_scale_shape, dtype=jnp.float32),
                    out_sharding=ep_scale_sharding,
                )

                if hasattr(self, "w3_scale"):
                    del self.w3_scale
                self.w3_scale = nnx.Param(
                    jnp.zeros(w3_scale_shape, dtype=jnp.float32),
                    out_sharding=ep_scale_sharding,
                )

                if hasattr(self, "w2_scale"):
                    del self.w2_scale
                self.w2_scale = nnx.Param(
                    jnp.zeros(w2_scale_shape, dtype=jnp.float32),
                    out_sharding=ep_scale_sharding,
                )

                if self.num_shared_experts > 0:
                    # fused kernel expects per-channel shared scale (1, 1, se_inter)
                    # — see _validate_fused_ep_moe_args / kernel.py:455-470
                    shared_scale_sharding = P(None, None, None)
                    se_inter = self.moe_shared_expert_intermediate_size * self.num_shared_experts

                    if hasattr(self, "w1_shared_scale"):
                        del self.w1_shared_scale
                    self.w1_shared_scale = nnx.Param(
                        jnp.zeros((1, 1, se_inter), dtype=jnp.float32),
                        out_sharding=shared_scale_sharding,
                    )

                    if hasattr(self, "w3_shared_scale"):
                        del self.w3_shared_scale
                    self.w3_shared_scale = nnx.Param(
                        jnp.zeros((1, 1, se_inter), dtype=jnp.float32),
                        out_sharding=shared_scale_sharding,
                    )

                    if hasattr(self, "w2_shared_scale"):
                        del self.w2_shared_scale
                    self.w2_shared_scale = nnx.Param(
                        jnp.zeros((1, 1, self.hidden_size), dtype=jnp.float32),
                        out_sharding=shared_scale_sharding,
                    )

                return

            # Replace original weights with quantized versions
            if self.quant_block_n is not None:
                # 2D block-wise quantization: scale shape (E, K//block_k, N//block_n)
                w1_value, w1_scale = quantize_tensor(
                    self.quantized_dtype,
                    self.w1.value,
                    axis=(1, 2),
                    block_size=[self.quant_block_k, self.quant_block_n],
                )
                w3_value, w3_scale = quantize_tensor(
                    self.quantized_dtype,
                    self.w3.value,
                    axis=(1, 2),
                    block_size=[self.quant_block_k, self.quant_block_n],
                )
                w2_value, w2_scale = quantize_tensor(
                    self.quantized_dtype,
                    self.w2.value,
                    axis=(1, 2),
                    block_size=[self.quant_block_k, self.quant_block_n],
                )
            else:
                # 1D sub-channel quantization: scale shape (E, K//wsz, N)
                w1_value, w1_scale = quantize_tensor(
                    self.quantized_dtype,
                    self.w1.value,
                    axis=1,
                    block_size=self.quant_block_k,
                )
                w3_value, w3_scale = quantize_tensor(
                    self.quantized_dtype,
                    self.w3.value,
                    axis=1,
                    block_size=self.quant_block_k,
                )
                w2_value, w2_scale = quantize_tensor(
                    self.quantized_dtype,
                    self.w2.value,
                    axis=1,
                    block_size=self.quant_block_k,
                )

            # NOTE: Fused MoE shards the expert dimension across EP=(data*tensor).
            ep_sharding = P(("data", "tensor"), None, None)
            ep_scale_sharding = P(("data", "tensor"), None, None, None)

            self.w1 = nnx.Param(w1_value, out_sharding=ep_sharding)
            self.w3 = nnx.Param(w3_value, out_sharding=ep_sharding)
            self.w2 = nnx.Param(w2_value, out_sharding=ep_sharding)

            # Update scales (reshape to 4D for GMM kernel)
            if self.quant_block_n is not None:
                # 2D block-wise: expand block scales once so forward can run
                # through the fast 1D kernel path without changing semantics.
                w1_scale_4d = _expand_moe_block_scale(
                    w1_scale, self.intermediate_dim, self.quant_block_n
                )
                w3_scale_4d = _expand_moe_block_scale(
                    w3_scale, self.intermediate_dim, self.quant_block_n
                )
                w2_scale_4d = _expand_moe_block_scale(
                    w2_scale, self.hidden_size, self.quant_block_n
                )
            else:
                if self.quant_block_k is None:
                    # Per-channel reduction over K returns [E, N].
                    w1_scale_4d = w1_scale[:, None, None, :]
                    w3_scale_4d = w3_scale[:, None, None, :]
                    w2_scale_4d = w2_scale[:, None, None, :]
                else:
                    # Sub-channel [E, K//wsz, N] -> [E, K//wsz, 1, N].
                    w1_scale_4d = w1_scale[:, :, None, :]
                    w3_scale_4d = w3_scale[:, :, None, :]
                    w2_scale_4d = w2_scale[:, :, None, :]

            if hasattr(self, "w1_scale"):
                del self.w1_scale
            self.w1_scale = nnx.Param(
                w1_scale_4d,
                out_sharding=ep_scale_sharding,
            )
            if hasattr(self, "w3_scale"):
                del self.w3_scale
            self.w3_scale = nnx.Param(
                w3_scale_4d,
                out_sharding=ep_scale_sharding,
            )
            if hasattr(self, "w2_scale"):
                del self.w2_scale
            self.w2_scale = nnx.Param(
                w2_scale_4d,
                out_sharding=ep_scale_sharding,
            )

            if self.w1_shared is not None:
                w1_shared_value, w1_shared_scale = quantize_tensor(
                    self.quantized_dtype,
                    self.w1_shared.value,
                    axis=0,
                )
                w3_shared_value, w3_shared_scale = quantize_tensor(
                    self.quantized_dtype,
                    self.w3_shared.value,
                    axis=0,
                )
                w2_shared_value, w2_shared_scale = quantize_tensor(
                    self.quantized_dtype,
                    self.w2_shared.value,
                    axis=0,
                )

                self.w1_shared = nnx.Param(w1_shared_value, out_sharding=P(None, None))
                self.w3_shared = nnx.Param(w3_shared_value, out_sharding=P(None, None))
                self.w2_shared = nnx.Param(w2_shared_value, out_sharding=P(None, None))

                if hasattr(self, "w1_shared_scale"):
                    del self.w1_shared_scale
                self.w1_shared_scale = nnx.Param(
                    w1_shared_scale.reshape(
                        1,
                        1,
                        w1_shared_scale.shape[0],
                    ),
                    out_sharding=P(None, None, None),
                )

                if hasattr(self, "w3_shared_scale"):
                    del self.w3_shared_scale
                self.w3_shared_scale = nnx.Param(
                    w3_shared_scale.reshape(
                        1,
                        1,
                        w3_shared_scale.shape[0],
                    ),
                    out_sharding=P(None, None, None),
                )

                if hasattr(self, "w2_shared_scale"):
                    del self.w2_shared_scale
                self.w2_shared_scale = nnx.Param(
                    w2_shared_scale.reshape(
                        1,
                        1,
                        w2_shared_scale.shape[0],
                    ),
                    out_sharding=P(None, None, None),
                )

    def __call__(
        self,
        hidden_states: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        *,
        block_config: FusedMoEBlockConfig | None = None,
        out_sharding: jax.sharding.Sharding | None = None,
    ) -> jax.Array:
        """Forward pass through the fused MoE layer."""
        assert hidden_states.ndim == 2

        w1_shared_val = self.w1_shared.value if self.w1_shared is not None else None
        w3_shared_val = self.w3_shared.value if self.w3_shared is not None else None
        w2_shared_val = self.w2_shared.value if self.w2_shared is not None else None
        w1_scale = self.w1_scale.value if self.w1_scale is not None else None
        w3_scale = self.w3_scale.value if self.w3_scale is not None else None
        w2_scale = self.w2_scale.value if self.w2_scale is not None else None
        w1_shared_scale = self.w1_shared_scale.value if self.w1_shared_scale is not None else None
        w3_shared_scale = self.w3_shared_scale.value if self.w3_shared_scale is not None else None
        w2_shared_scale = self.w2_shared_scale.value if self.w2_shared_scale is not None else None

        quant_block_k = self.quant_block_k if self.quant_block_k is not None else None

        kernel_sharding = jax.sharding.NamedSharding(self.mesh, P(("data", "tensor"), None))
        hidden_states = jax.sharding.reshard(hidden_states, kernel_sharding)
        topk_weights = jax.sharding.reshard(topk_weights, kernel_sharding)
        topk_ids = jax.sharding.reshard(topk_ids, kernel_sharding)

        output = fused_ep_moe(
            mesh=self.mesh,
            tokens=hidden_states,
            w1=self.w1.value,
            w2=self.w2.value,
            w3=self.w3.value,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            top_k=self.num_experts_per_tok,
            use_grouped_topk=self.use_grouped_topk,
            num_groups=self.num_groups,
            top_k_groups=self.top_k_groups,
            renormalize_topk_logits=self.renormalize_topk_logits,
            routed_scaling_factor=self.routed_scaling_factor,
            act_fn=self.activation,
            block_config=block_config,
            disable_a2a=self.disable_a2a,
            disable_dynamic_ffn1=self.disable_dynamic_ffn1,
            disable_dynamic_ffn2=self.disable_dynamic_ffn2,
            disable_weight_load=self.disable_weight_load,
            disable_a2a_s_tile_read=self.disable_a2a_s_tile_read,
            disable_a2a_s_acc_tile_write=self.disable_a2a_s_acc_tile_write,
            disable_shared_expert=self.disable_shared_expert,
            disable_all_reduce_metadata=self.disable_all_reduce_metadata,
            disable_sync_barrier=self.disable_sync_barrier,
            use_jax_allreduce_metadata=self.use_jax_allreduce_metadata,
            # Optional parameters (not used in basic case)
            quant_block_k=quant_block_k,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w3_scale=w3_scale,
            w1_shared=w1_shared_val,
            w2_shared=w2_shared_val,
            w3_shared=w3_shared_val,
            w1_shared_scale=w1_shared_scale,
            w2_shared_scale=w2_shared_scale,
            w3_shared_scale=w3_shared_scale,
            b1=None,
            b2=None,
            b3=None,
            dp_axis_name="data",
            tp_axis_name="tensor",
        )

        if out_sharding is None:
            out_sharding = jax.sharding.NamedSharding(self.mesh, P(*([None] * output.ndim)))
        output = jax.sharding.reshard(output, out_sharding)
        return output


_COUNTING_SORT_BLOCK = 512


def _quantize_fp8_per_token(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    x_f32 = x.astype(jnp.float32)
    amax = jnp.max(jnp.abs(x_f32), axis=-1, keepdims=True)
    scale = jnp.maximum(amax / jnp.float32(448.0), jnp.float32(1e-12))
    return (x_f32 / scale).astype(jnp.float8_e4m3fn), scale


def _counting_sort_positions(
    sort_keys: jax.Array, num_buckets: int
) -> tuple[jax.Array | None, jax.Array | None]:
    """MXU-accelerated stable counting sort: row -> sorted position + bucket counts."""
    m = sort_keys.shape[0]
    block = min(_COUNTING_SORT_BLOCK, m)
    if m <= 0 or num_buckets > block:
        return None, None
    pad = (-m) % block
    if pad:
        sort_keys = jnp.pad(sort_keys, (0, pad), constant_values=num_buckets - 1)
    onehot = jax.nn.one_hot(
        sort_keys.reshape(-1, block), num_buckets, dtype=jnp.bfloat16
    )
    lower = jnp.concatenate(
        [
            jnp.ones((1, block), jnp.bfloat16),
            jnp.tril(jnp.ones((block, block), jnp.bfloat16), -1),
        ],
        axis=0,
    )
    both = jnp.einsum("ij,bje->bie", lower, onehot, preferred_element_type=jnp.float32)
    hist = both[:, 0, :]
    rank = both[:, 1:, :]
    upper_buckets = jnp.triu(jnp.ones((num_buckets, num_buckets), jnp.bfloat16), 1)
    if hist.shape[0] == 1:
        counts = hist[0]
        base = jnp.einsum(
            "e,ef->f",
            counts,
            upper_buckets,
            precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )[None, :]
    else:
        counts = hist.sum(axis=0)
        bucket_offset = jnp.einsum(
            "e,ef->f",
            counts,
            upper_buckets,
            precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )
        if hist.shape[0] <= _COUNTING_SORT_BLOCK:
            lower_blocks = jnp.tril(
                jnp.ones((hist.shape[0], hist.shape[0]), jnp.bfloat16), -1
            )
            block_offset = jnp.einsum(
                "ab,be->ae",
                lower_blocks,
                hist,
                precision=jax.lax.Precision.HIGHEST,
                preferred_element_type=jnp.float32,
            )
        else:
            block_offset = jnp.cumsum(hist, axis=0) - hist
        base = block_offset + bucket_offset
    pos = ((base[:, None, :] + rank) * onehot).sum(axis=2)
    return pos.reshape(-1)[:m].astype(jnp.int32), counts.astype(jnp.int32)


class FusedEPMoEV2(FusedEPMoE):
    """V2 fused EP-MoE layer using the Strix-style double-buffer kernel.

    Inherits weight init and quantization from FusedEPMoE. Overrides __call__
    to dispatch to fused_ep_moe_v2 with v2-specific flags, with an optional
    bulk-ICI + SparseCore ragged_gather_v2 / ragged_gather_reduce + gmm_v2
    prefill fast path (SGL_MOE_PREFILL_BULK_MIN_TOKENS).
    """

    def _pad_ep_tokens(
        self,
        hidden_states: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        *,
        target_sharding: jax.sharding.Sharding | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, int]:
        orig_num_tokens = hidden_states.shape[0]
        mesh_ep_size = self.mesh.shape["data"] * self.mesh.shape["tensor"]
        if mesh_ep_size > 1 and orig_num_tokens % mesh_ep_size != 0:
            pad_t = (
                (orig_num_tokens + mesh_ep_size - 1) // mesh_ep_size
            ) * mesh_ep_size - orig_num_tokens

            def _pad(hs_in, tw_in, ti_in):
                hs_p = jnp.pad(hs_in, ((0, pad_t), (0, 0)))
                tw_p = jnp.pad(tw_in, ((0, pad_t), (0, 0)), constant_values=0.0)
                ti_p = jnp.pad(ti_in, ((0, pad_t), (0, 0)), constant_values=-1)
                if target_sharding is not None:
                    return (
                        jax.sharding.reshard(hs_p, target_sharding),
                        jax.sharding.reshard(tw_p, target_sharding),
                        jax.sharding.reshard(ti_p, target_sharding),
                    )
                return hs_p, tw_p, ti_p

            if target_sharding is not None and getattr(self.mesh, "_any_axis_explicit", False):
                hidden_states, topk_weights, topk_ids = jax.sharding.auto_axes(
                    _pad,
                    out_sharding=(target_sharding, target_sharding, target_sharding),
                )(hidden_states, topk_weights, topk_ids)
            else:
                hidden_states, topk_weights, topk_ids = _pad(
                    hidden_states, topk_weights, topk_ids
                )
        elif target_sharding is not None:
            hidden_states = jax.sharding.reshard(hidden_states, target_sharding)
            topk_weights = jax.sharding.reshard(topk_weights, target_sharding)
            topk_ids = jax.sharding.reshard(topk_ids, target_sharding)
        return hidden_states, topk_weights, topk_ids, orig_num_tokens

    def _forward_prefill_bulk_ep_gmm(
        self,
        hidden_states: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        *,
        w1_scale: jax.Array | None,
        w2_scale: jax.Array | None,
        w3_scale: jax.Array | None,
        w1_shared: jax.Array | None,
        w2_shared: jax.Array | None,
        w3_shared: jax.Array | None,
        w1_shared_scale: jax.Array | None,
        w2_shared_scale: jax.Array | None,
        w3_shared_scale: jax.Array | None,
        enable_act_quant: bool,
        swiglu_limit: float | None,
        shared_swiglu_limit: float | None,
    ) -> jax.Array:
        """Bulk-ICI prefill EP-MoE fast path matching vllm-torchtpu's default path:
        local W8A8 shared expert + ICI all_gather + SparseCore ragged_gather_v2 +
        megablox gmm_v2 + SparseCore ragged_gather_reduce + ICI psum_scatter."""
        from sgl_jax.srt.kernels.fused_moe.v2.kernel import activation_fn
        from sgl_jax.srt.kernels.gmm.megablox_gmm_backend import gmm
        from sgl_jax.srt.kernels.sparse_core.moe_permute import should_use_sparse_core

        ep_axis = ("data", "tensor")
        dp_size = int(self.mesh.shape["data"])
        tp_size = int(self.mesh.shape["tensor"])
        mesh_ep_size = dp_size * tp_size
        top_k = self.num_experts_per_tok
        num_experts = self.num_experts
        act_fn_name = self.activation
        act_q_dtype = self.activation_quantized_dtype if enable_act_quant else None

        ep_tok_spec = P(ep_axis, None)
        ep_w_spec = P(ep_axis, None, None)
        ep_s_spec = P(ep_axis, None, None, None)
        rep_2d_spec = P(None, None)
        rep_2d_sharding = jax.sharding.NamedSharding(self.mesh, rep_2d_spec)

        if w1_shared_scale is not None:
            w1_shared_scale = jax.sharding.reshard(w1_shared_scale, rep_2d_sharding)
        if w2_shared_scale is not None:
            w2_shared_scale = jax.sharding.reshard(w2_shared_scale, rep_2d_sharding)
        if w3_shared_scale is not None:
            w3_shared_scale = jax.sharding.reshard(w3_shared_scale, rep_2d_sharding)

        def _shard_fn(
            hs_local,
            tw_local,
            ti_local,
            w1_loc,
            w2_loc,
            w3_loc,
            w1_s_loc,
            w2_s_loc,
            w3_s_loc,
            w1_se,
            w2_se,
            w3_se,
            w1_se_s,
            w2_se_s,
            w3_se_s,
        ):
            # 1. Local shared-expert MLP on [T_local, H] (zero collectives).
            hs_fp8_cached: tuple[jax.Array, jax.Array] | None = None
            shared_local = None
            if w1_se is not None:
                se_w_quant = w1_se_s is not None
                if enable_act_quant and se_w_quant:
                    hs_fp8_cached = _quantize_fp8_per_token(hs_local)
                    hs_fp8, hs_sc = hs_fp8_cached
                    gate_se = jnp.dot(
                        hs_fp8, w1_se, preferred_element_type=jnp.float32
                    ) * (hs_sc * w1_se_s)
                    up_se = jnp.dot(
                        hs_fp8, w3_se, preferred_element_type=jnp.float32
                    ) * (hs_sc * w3_se_s)
                    act_se = activation_fn(
                        gate_se, up_se, act_fn_name, shared_swiglu_limit
                    )
                    act_fp8, act_sc = _quantize_fp8_per_token(act_se)
                    shared_local = (
                        jnp.dot(act_fp8, w2_se, preferred_element_type=jnp.float32)
                        * (act_sc * w2_se_s)
                    ).astype(hs_local.dtype)
                else:
                    w1_eff = (
                        (w1_se.astype(jnp.float32) * w1_se_s).astype(hs_local.dtype)
                        if se_w_quant
                        else w1_se
                    )
                    w3_eff = (
                        (w3_se.astype(jnp.float32) * w3_se_s).astype(hs_local.dtype)
                        if se_w_quant
                        else w3_se
                    )
                    w2_eff = (
                        (w2_se.astype(jnp.float32) * w2_se_s).astype(hs_local.dtype)
                        if se_w_quant
                        else w2_se
                    )
                    gate_se = jnp.dot(hs_local, w1_eff, preferred_element_type=jnp.float32)
                    up_se = jnp.dot(hs_local, w3_eff, preferred_element_type=jnp.float32)
                    act_se = activation_fn(
                        gate_se, up_se, act_fn_name, shared_swiglu_limit
                    )
                    shared_local = jnp.dot(
                        act_se.astype(hs_local.dtype),
                        w2_eff,
                        preferred_element_type=jnp.float32,
                    ).astype(hs_local.dtype)

            # 2. Bulk XLA ICI ring all-gather across the EP mesh.
            # Pre-quantize tokens to FP8 before all-gather when W8A8 is active to
            # halve cross-host ICI volume (201 MiB vs 402 MiB at T=32768, H=6144).
            if mesh_ep_size > 1:
                my_ep = jax.lax.axis_index("data") * tp_size + jax.lax.axis_index("tensor")
                if enable_act_quant and hs_local.dtype == jnp.bfloat16:
                    hs_q_loc, hs_sc_loc = (
                        hs_fp8_cached
                        if hs_fp8_cached is not None
                        else _quantize_fp8_per_token(hs_local)
                    )
                    hs_q_all = jax.lax.all_gather(hs_q_loc, axis_name=ep_axis, axis=0, tiled=True)
                    hs_sc_all = jax.lax.all_gather(hs_sc_loc, axis_name=ep_axis, axis=0, tiled=True)
                    hs_all = (hs_q_all.astype(jnp.float32) * hs_sc_all).astype(hs_local.dtype)
                else:
                    hs_all = jax.lax.all_gather(hs_local, axis_name=ep_axis, axis=0, tiled=True)
                tw_all = jax.lax.all_gather(tw_local, axis_name=ep_axis, axis=0, tiled=True)
                ti_all = jax.lax.all_gather(ti_local, axis_name=ep_axis, axis=0, tiled=True)
            else:
                my_ep = jnp.int32(0)
                hs_all = hs_local
                tw_all = tw_local
                ti_all = ti_local

            # 3. Local-bucket routing compaction (17 buckets: 0..local_num_experts-1 + sentinel).
            # Remaps global expert IDs to local IDs, filters non-local and zero-weight padded
            # slots into bucket `local_num_experts`, uses MXU _counting_sort_positions for
            # zero-scatter argsort_revert_indices + group_sizes_local, and packs (sort_key,
            # token_id) into one 32-bit unstable sort so only the valid local prefix [0, valid_count)
            # is gathered and processed by fused gate+up+SiLU gmm_v2 (FusedWeightsRef).
            local_num_experts = w1_loc.shape[0]
            local_id = ti_all - my_ep * local_num_experts
            valid_slot = (ti_all >= 0) & (ti_all < num_experts)
            valid_local = (
                valid_slot
                & (local_id >= 0)
                & (local_id < local_num_experts)
                & (tw_all != 0)
            )
            safe_weights = jnp.where(valid_local, tw_all, 0.0)
            safe_weights_flat = jnp.reshape(safe_weights, (-1,))
            valid_local_flat = jnp.reshape(valid_local, (-1,))
            sort_keys = jnp.where(
                valid_local_flat, jnp.reshape(local_id, (-1,)), local_num_experts
            ).astype(jnp.int32)

            num_tokens_all = hs_all.shape[0]
            total_routed = sort_keys.shape[0]
            token_indices_flat = jnp.repeat(
                jnp.arange(num_tokens_all, dtype=jnp.int32), top_k
            )

            inv_pos, bucket_counts = _counting_sort_positions(
                sort_keys, local_num_experts + 1
            )
            token_bits = max(1, (num_tokens_all - 1).bit_length())
            packable = (local_num_experts + 1).bit_length() + token_bits < 31

            if inv_pos is not None and bucket_counts is not None:
                group_sizes_local = bucket_counts[:local_num_experts]
                if packable:
                    packed = jax.lax.sort(
                        jnp.left_shift(sort_keys, token_bits) | token_indices_flat,
                        is_stable=False,
                    )
                    token_indices_sorted = jnp.bitwise_and(
                        packed, (1 << token_bits) - 1
                    )
                else:
                    sorted_pos = jnp.argsort(sort_keys, stable=True)
                    token_indices_sorted = token_indices_flat[sorted_pos]
            else:
                sorted_pos = jnp.argsort(sort_keys, stable=True)
                inv_pos = jnp.argsort(sorted_pos).astype(jnp.int32)
                token_indices_sorted = token_indices_flat[sorted_pos]
                group_sizes_local = jnp.bincount(
                    sort_keys, length=local_num_experts + 1
                )[:local_num_experts].astype(jnp.int32)

            use_sc = (
                mesh_ep_size > 1
                and os.environ.get("SGL_MOE_PREFILL_SC_GATHER", "1") == "1"
                and hs_local.dtype == jnp.bfloat16
                and safe_weights.dtype in (jnp.float32, jnp.bfloat16)
                and (total_routed % 16 == 0)
                and should_use_sparse_core(total_routed, hs_all.shape[-1], hs_all.dtype)
            )

            zero_offset = jnp.array([0], dtype=jnp.int32)
            valid_count = group_sizes_local.sum(dtype=jnp.int32)
            if use_sc:
                from sgl_jax.srt.kernels.sparse_core.ragged_gather_reduce_v2 import (
                    ragged_gather_reduce,
                )
                from sgl_jax.srt.kernels.sparse_core.ragged_gather_v2 import (
                    ragged_gather_v2,
                )

                lhs = ragged_gather_v2(
                    hs_all,
                    token_indices_sorted,
                    zero_offset,
                    valid_count[None],
                )
            else:
                lhs = hs_all[token_indices_sorted]

            gmm_kwargs = dict(
                group_sizes=group_sizes_local,
                preferred_element_type=hs_local.dtype,
                group_offset=zero_offset,
                maybe_quantize_lhs=enable_act_quant,
                acc_dtype=jnp.float32,
                activation_quantized_dtype=act_q_dtype,
            )
            inter = gmm(
                lhs=lhs,
                rhs=w1_loc,
                rhs_scale=w1_s_loc,
                rhs_up=w3_loc,
                rhs_up_scale=w3_s_loc,
                fuse_act=act_fn_name,
                swiglu_limit=swiglu_limit,
                zero_initialize=False,
                **gmm_kwargs,
            )
            down_out = gmm(
                lhs=inter,
                rhs=w2_loc,
                rhs_scale=w2_s_loc,
                zero_initialize=not use_sc,
                **gmm_kwargs,
            )

            if use_sc:
                routed_all = ragged_gather_reduce(
                    down_out,
                    inv_pos,
                    safe_weights_flat,
                    valid_local_flat,
                    top_k,
                ).astype(hs_local.dtype)
            else:
                unsorted = jnp.where(
                    valid_local_flat[:, None],
                    jnp.take(down_out, indices=inv_pos, axis=0),
                    0,
                )
                routed_all = jnp.einsum(
                    "tkh,tk->th",
                    unsorted.reshape(num_tokens_all, top_k, -1).astype(jnp.float32),
                    safe_weights.astype(jnp.float32),
                ).astype(hs_local.dtype)

            if mesh_ep_size > 1:
                routed_local = jax.lax.psum_scatter(
                    routed_all, axis_name=ep_axis, scatter_dimension=0, tiled=True
                )
            else:
                routed_local = routed_all

            return routed_local + shared_local if shared_local is not None else routed_local

        in_specs = (
            ep_tok_spec,
            ep_tok_spec,
            ep_tok_spec,
            ep_w_spec,
            ep_w_spec,
            ep_w_spec,
            ep_s_spec if w1_scale is not None else None,
            ep_s_spec if w2_scale is not None else None,
            ep_s_spec if w3_scale is not None else None,
            rep_2d_spec if w1_shared is not None else None,
            rep_2d_spec if w2_shared is not None else None,
            rep_2d_spec if w3_shared is not None else None,
            rep_2d_spec if w1_shared_scale is not None else None,
            rep_2d_spec if w2_shared_scale is not None else None,
            rep_2d_spec if w3_shared_scale is not None else None,
        )
        return jax.shard_map(
            _shard_fn,
            mesh=self.mesh,
            in_specs=in_specs,
            out_specs=ep_tok_spec,
            check_vma=False,
        )(
            hidden_states,
            topk_weights,
            topk_ids,
            self.w1.value,
            self.w2.value,
            self.w3.value,
            w1_scale,
            w2_scale,
            w3_scale,
            w1_shared,
            w2_shared,
            w3_shared,
            w1_shared_scale,
            w2_shared_scale,
            w3_shared_scale,
        )

    def __call__(
        self,
        hidden_states: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        *,
        block_config=None,
        out_sharding: jax.sharding.Sharding | None = None,
        swiglu_limit: float | None = None,
        shared_swiglu_limit: float | None = None,
    ) -> jax.Array:
        from sgl_jax.srt.kernels.fused_moe.v2.kernel import fused_ep_moe_v2
        from sgl_jax.srt.kernels.fused_moe.v2.tuned_block_configs import (
            get_tuned_fused_moe_v2_block_config,
        )
        from sgl_jax.srt.kernels.gmm.megablox_gmm_kernel.gmm_v2 import (
            is_supported_by_gmm_v2,
        )

        assert hidden_states.ndim == 2
        kernel_sharding = jax.sharding.NamedSharding(self.mesh, P(("data", "tensor"), None))
        hidden_states, topk_weights, topk_ids, orig_num_tokens = self._pad_ep_tokens(
            hidden_states, topk_weights, topk_ids, target_sharding=kernel_sharding
        )

        w1_scale = self.w1_scale.value if self.w1_scale is not None else None
        w3_scale = self.w3_scale.value if self.w3_scale is not None else None
        w2_scale = self.w2_scale.value if self.w2_scale is not None else None

        w1_shared_val = self.w1_shared.value if self.w1_shared is not None else None
        w3_shared_val = self.w3_shared.value if self.w3_shared is not None else None
        w2_shared_val = self.w2_shared.value if self.w2_shared is not None else None

        # SE per-channel scales are stored 3D (1, 1, out); the v2 kernel reads them
        # 2D (1, out). Squeeze here (not in quantize_weights, which the v1 path and
        # the weight mapping consume in 3D form). None for bf16 SE weights (Mode 3).
        w1_shared_scale = (
            self.w1_shared_scale.value[:, 0, :] if self.w1_shared_scale is not None else None
        )
        w3_shared_scale = (
            self.w3_shared_scale.value[:, 0, :] if self.w3_shared_scale is not None else None
        )
        w2_shared_scale = (
            self.w2_shared_scale.value[:, 0, :] if self.w2_shared_scale is not None else None
        )
        # In-kernel act-quant (fp8 token, Mode 1) needs both a quant-config
        # activation dtype and fp8 weights. Weight-only fp8 checkpoints stay in
        # Mode 2 (bf16 token x fp8 weight).
        enable_act_quant = (
            self.activation_quantized_dtype is not None and self.enable_act_quant_cfg is not False
        ) and (w1_scale is not None)
        quant_block_k = self.quant_block_k if hasattr(self, "quant_block_k") else None
        quant_mode = (
            "none"
            if w1_scale is None
            else ("per_channel" if quant_block_k is None else "blockwise")
        )

        prefill_bulk_min_tokens = int(os.environ.get("SGL_MOE_PREFILL_BULK_MIN_TOKENS", "0"))
        use_bulk_prefill_gmm = (
            prefill_bulk_min_tokens > 0
            and hidden_states.shape[0] >= prefill_bulk_min_tokens
            and block_config is None
            and not is_int4_dtype(self.w1.value.dtype)
            and is_supported_by_gmm_v2(w1_scale, maybe_quantize_lhs=enable_act_quant)
        )

        if use_bulk_prefill_gmm:
            output = self._forward_prefill_bulk_ep_gmm(
                hidden_states,
                topk_weights,
                topk_ids,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                w3_scale=w3_scale,
                w1_shared=w1_shared_val,
                w2_shared=w2_shared_val,
                w3_shared=w3_shared_val,
                w1_shared_scale=w1_shared_scale,
                w2_shared_scale=w2_shared_scale,
                w3_shared_scale=w3_shared_scale,
                enable_act_quant=enable_act_quant,
                swiglu_limit=swiglu_limit,
                shared_swiglu_limit=shared_swiglu_limit,
            )
        else:
            if block_config is None:
                block_config = get_tuned_fused_moe_v2_block_config(
                    num_tokens=hidden_states.shape[0],
                    num_experts=self.num_experts,
                    top_k=self.num_experts_per_tok,
                    hidden_size=self.hidden_size,
                    intermediate_size=self.intermediate_dim,
                    dtype=hidden_states.dtype,
                    weight_dtype=self.w1.value.dtype,
                    ep_size=self.ep_size,
                    use_shared_expert=self.w1_shared is not None,
                    use_grouped_topk=self.use_grouped_topk,
                    enable_act_quant=enable_act_quant,
                    quant_mode=quant_mode,
                )

            direct_scaled_dot = w1_scale is not None
            output = fused_ep_moe_v2(
                self.mesh,
                hidden_states,
                self.w1.value,
                self.w2.value,
                self.w3.value,
                topk_weights,
                topk_ids,
                self.num_experts_per_tok,
                act_fn=self.activation,
                swiglu_limit=swiglu_limit,
                shared_swiglu_limit=shared_swiglu_limit,
                block_config=block_config,
                quant_block_k=quant_block_k,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                w3_scale=w3_scale,
                w1_shared=w1_shared_val,
                w2_shared=w2_shared_val,
                w3_shared=w3_shared_val,
                w1_shared_scale=w1_shared_scale,
                w2_shared_scale=w2_shared_scale,
                w3_shared_scale=w3_shared_scale,
                enable_act_quant=enable_act_quant,
                direct_scaled_dot=direct_scaled_dot,
                dp_axis_name="data",
                tp_axis_name="tensor",
            )

        # Reshard the MoE output to the caller-requested layout. Under sequence
        # parallelism out_sharding carries the SP-aware reduce_sharding
        # (('data','tensor') on the scatter dim); without it we fall back to the
        # plain DP layout P('data', None). b79f9951 dropped this arg and hardcoded
        # the DP layout, which silently broke SP for MoE layers — restored here.
        target_sharding = (
            out_sharding
            if out_sharding is not None
            else jax.sharding.NamedSharding(self.mesh, P("data", None))
        )
        if orig_num_tokens != output.shape[0]:
            if getattr(self.mesh, "_any_axis_explicit", False):
                output = jax.sharding.auto_axes(
                    lambda out: jax.sharding.reshard(out[:orig_num_tokens], target_sharding),
                    out_sharding=target_sharding,
                )(output)
            else:
                output = jax.sharding.reshard(output[:orig_num_tokens], target_sharding)
        else:
            output = jax.sharding.reshard(output, target_sharding)
        return output
