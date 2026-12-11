from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import jax
import numpy as np
from flax import nnx
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from jax.tree_util import register_pytree_node_class

from sgl_jax.srt.layers.attention.base_attn_backend import (
    AttentionBackend,
    AttentionBackendMetadata,
)
from sgl_jax.srt.model_executor.forward_batch_info import ForwardMode
from sgl_jax.srt.utils.jax_utils import device_array

if TYPE_CHECKING:
    from sgl_jax.srt.managers.schedule_batch import ModelWorkerBatch
    from sgl_jax.srt.model_executor.forward_batch_info import ForwardBatch
    from sgl_jax.srt.model_executor.model_runner import ModelRunner


# --- Linear (state-based) attention base classes ----------------------------


@register_pytree_node_class
@dataclass
class LinearRecurrentAttnBackendMetadata:
    cu_q_lens: jax.Array = None
    recurrent_indices: jax.Array = None
    has_initial_state: jax.Array = None
    # Recurrent track metadata (extra-buffer snapshot at track boundaries).
    # Optional: None when the batch crosses no track boundary.
    recurrent_track_indices: jax.Array = None
    recurrent_track_mask: jax.Array = None

    def tree_flatten(self):
        children = (
            self.cu_q_lens,
            self.recurrent_indices,
            self.has_initial_state,
            self.recurrent_track_indices,
            self.recurrent_track_mask,
        )
        aux_data = {}
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(
            cu_q_lens=children[0],
            recurrent_indices=children[1],
            has_initial_state=children[2],
            recurrent_track_indices=children[3],
            recurrent_track_mask=children[4],
        )


@dataclass
class LinearRecurrentAttnBackend(AttentionBackend):
    """Base class for linear recurrent attention backends (e.g. KDA, GDN).

    Provides metadata computation and pytree infrastructure.
    Subclasses implement ``__call__`` with model-specific forward logic.
    """

    def __init__(
        self,
        mesh: jax.sharding.Mesh | None = None,
    ):
        self.mesh = mesh
        self.forward_metadata = nnx.data(LinearRecurrentAttnBackendMetadata())

    def get_forward_metadata(
        self,
        batch: ModelWorkerBatch,
    ) -> LinearRecurrentAttnBackendMetadata:
        """Return the metadata for a forward pass.

        cu_q_lens is a 1D array of length dp_size * (per_dp_bs_size+1),
        logically representing [dp_size, per_dp_bs_size+1] in row-major order.
        Each DP shard gets its slice via P("data") sharding in shard_map.
        """
        metadata = LinearRecurrentAttnBackendMetadata()

        # Unified 2D reshape logic for all dp_size (including dp_size=1)
        if batch.forward_mode == ForwardMode.EXTEND:
            ext_2d = batch.extend_seq_lens.reshape(batch.dp_size, batch.per_dp_bs_size)
            cu_q_2d = np.zeros((batch.dp_size, batch.per_dp_bs_size + 1), dtype=np.int32)
            cu_q_2d[:, 1:] = np.cumsum(ext_2d, axis=1)
            cu_q_lens = cu_q_2d.ravel()
        elif batch.forward_mode == ForwardMode.DECODE:
            single_cu = np.arange(batch.per_dp_bs_size + 1, dtype=np.int32)
            cu_q_lens = np.tile(single_cu, batch.dp_size)
        else:
            raise ValueError(f"Invalid forward mode: {batch.forward_mode}")

        sharding_spec = P("data")
        (
            metadata.cu_q_lens,
            metadata.recurrent_indices,
            metadata.has_initial_state,
        ) = device_array(
            (cu_q_lens, batch.recurrent_indices, batch.has_initial_state),
            sharding=NamedSharding(self.mesh, sharding_spec),
        )

        # Track metadata may be None (no boundary): guard each device_array.
        if batch.recurrent_track_indices is not None:
            (metadata.recurrent_track_indices,) = device_array(
                (batch.recurrent_track_indices,),
                sharding=NamedSharding(self.mesh, sharding_spec),
            )
        if batch.recurrent_track_mask is not None:
            (metadata.recurrent_track_mask,) = device_array(
                (batch.recurrent_track_mask,),
                sharding=NamedSharding(self.mesh, sharding_spec),
            )

        return metadata

    def tree_flatten(self):
        children = (self.forward_metadata,)
        aux_data = {}
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        obj = cls()
        obj.forward_metadata = children[0]
        return obj

    @staticmethod
    def get_layer_cache(recurrent_state_pool, layer_id: int):
        """Returns (recurrent_cache, conv_cache) for the given layer."""
        return recurrent_state_pool.get_linear_recurrent_layer_cache(layer_id)

    @staticmethod
    def get_max_running_reqests(max_context_len: int, page_size: int) -> int:
        # hack setting to 1024, because linear attention backend has no limitation
        return 1024


# --- HybridLinearAttnBackend -----------------------------------------------


@register_pytree_node_class
@dataclass
class HybridLinearAttnBackendMetadata:
    """Aggregate metadata returned by HybridLinearAttnBackend.get_forward_metadata.

    The setter on HybridLinearAttnBackend.forward_metadata unpacks these two
    fields and assigns them to the corresponding sub-backend's forward_metadata.
    """

    full_attn_metadata: AttentionBackendMetadata = field(default=None)
    linear_attn_metadata: LinearRecurrentAttnBackendMetadata = field(default=None)

    def tree_flatten(self):
        return ((self.full_attn_metadata, self.linear_attn_metadata), {})

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(full_attn_metadata=children[0], linear_attn_metadata=children[1])


@dataclass
class HybridLinearAttnBackend(AttentionBackend):
    """Routes by layer.layer_id to a full or linear sub-backend.

    Owns no memory pool / device buffers — sub-backends do.
    Inherits AttentionBackend (nnx.Module) → auto-registered as a pytree;
    `_forward_metadata` is wrapped in `nnx.data(...)` so its leaves participate
    in flatten/unflatten without us writing custom tree methods.
    """

    def __init__(
        self,
        full_attn_backend: AttentionBackend,
        linear_attn_backend: LinearRecurrentAttnBackend,
        full_attn_layers,
    ):
        self.full_attn_backend = full_attn_backend
        self.linear_attn_backend = linear_attn_backend
        # Stored as a frozenset so membership checks are O(1) and the value is
        # hashable.
        self.full_attn_layers = frozenset(full_attn_layers)
        self._forward_metadata = nnx.data(HybridLinearAttnBackendMetadata())

    def get_forward_metadata(self, batch):
        return HybridLinearAttnBackendMetadata(
            full_attn_metadata=self.full_attn_backend.get_forward_metadata(batch),
            linear_attn_metadata=self.linear_attn_backend.get_forward_metadata(batch),
        )

    @property
    def token_to_kv_pool_class(self):
        from sgl_jax.srt.mem_cache.memory_pool import MHATokenToKVPool

        return getattr(self.full_attn_backend, "token_to_kv_pool_class", MHATokenToKVPool)

    @property
    def token_to_kv_pool_kwargs(self) -> dict:
        return getattr(self.full_attn_backend, "token_to_kv_pool_kwargs", None) or {}

    def extra_kv_bytes_per_token(self, dtype_size: int) -> int:
        extra = getattr(self.full_attn_backend, "extra_kv_bytes_per_token", None)
        return extra(dtype_size) if extra is not None else 0

    @property
    def compiler_options(self):
        return getattr(self.linear_attn_backend, "compiler_options", None)

    @property
    def sampler_compiler_options(self):
        return getattr(self.full_attn_backend, "sampler_compiler_options", None)

    def prepare_model_state(self, leaves):
        prepare = getattr(self.full_attn_backend, "prepare_model_state", None)
        return prepare(leaves) if prepare is not None else leaves

    @property
    def forward_metadata(self):
        return self._forward_metadata

    @forward_metadata.setter
    def forward_metadata(self, value: HybridLinearAttnBackendMetadata):
        self._forward_metadata = value
        self.full_attn_backend.forward_metadata = value.full_attn_metadata
        self.linear_attn_backend.forward_metadata = value.linear_attn_metadata

    def __call__(
        self,
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        layer,  # RadixAttention or RadixLinearAttention
        forward_batch: ForwardBatch,
        pool,  # token_to_kv_pool (full attn) or recurrent_state_pool (linear attn)
        mixed_qkv: jax.Array | None = None,  # For linear attention
        a: jax.Array | None = None,  # For linear attention
        b: jax.Array | None = None,  # For linear attention
        **kwargs,
    ):
        """Dispatch by layer.layer_id.

        full-attn sub-backend gets pool as `token_to_kv_pool=`; linear-attn
        sub-backend gets the same value as `recurrent_state_pool=` plus the
        linear-only mixed_qkv / a / b kwargs.
        """
        if layer.layer_id in self.full_attn_layers:
            return self.full_attn_backend(
                q,
                k,
                v,
                layer=layer,
                forward_batch=forward_batch,
                token_to_kv_pool=pool,
                **kwargs,
            )
        return self.linear_attn_backend(
            q,
            k,
            v,
            layer=layer,
            forward_batch=forward_batch,
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            recurrent_state_pool=pool,
            **kwargs,
        )

    def get_max_running_reqests(self, max_context_len, page_size):
        return self.full_attn_backend.get_max_running_reqests(max_context_len, page_size)


def attn_backend_wrapper(
    runner: ModelRunner,
    full_attn_backend: AttentionBackend,
):
    """Wrap full_attn_backend in HybridLinearAttnBackend for hybrid models.

    For hybrid recurrent models (e.g. Kimi-Linear: KDA + MLA, or Bailing
    hybrid: Lightning linear + full attention), build the matching linear
    sub-backend and route by layer_id. For pure full-attn models, return
    the full_attn_backend unchanged.
    """
    cfg = runner.linear_recurrent_config
    if cfg is None:
        return full_attn_backend

    if runner.kimi_linear_config is not None or getattr(cfg, "use_kda", False):
        from sgl_jax.srt.layers.attention.linear.kda_backend import KDAAttnBackend

        linear_attn_backend = KDAAttnBackend(mesh=runner.mesh)
    elif runner.qwen3_5_hybrid_config is not None or runner.qwen4_exp_config is not None:
        from sgl_jax.srt.layers.attention.linear.gdn_backend import GDNAttnBackend

        if getattr(runner.server_args, "device", None) == "tt":
            from sgl_jax.srt.hardware_backend.tt.attention.gdn_backend import (
                TTGDNAttnBackend,
            )

            GDNAttnBackend = TTGDNAttnBackend

        # Qwen3.5 and Qwen4Exp share the GDN stack; the backend reads only
        # linear_* fields, which both text configs expose.
        root_cfg = runner.qwen3_5_hybrid_config or runner.qwen4_exp_config
        text_cfg = root_cfg.text_config
        linear_attn_backend = GDNAttnBackend(
            num_k_heads=text_cfg.linear_num_key_heads,
            num_v_heads=text_cfg.linear_num_value_heads,
            head_k_dim=text_cfg.linear_key_head_dim,
            head_v_dim=text_cfg.linear_value_head_dim,
            conv_kernel_size=text_cfg.linear_conv_kernel_dim,
            mesh=runner.mesh,
            dtype=runner.model_config.dtype,
            prefill_impl=runner.server_args.gdn_prefill_impl,
            fused_decode_min_batch_size=getattr(
                runner.server_args, "gdn_fused_decode_min_batch_size", None
            ),
        )
    elif runner.lightning_config is not None:
        from sgl_jax.srt.layers.attention.linear.lightning_backend import (
            LightningAttnBackend,
        )

        cfg_lightning = runner.lightning_config
        linear_attn_backend = LightningAttnBackend(
            mesh=runner.mesh,
            linear_recurrent_layer_ids=cfg_lightning.linear_layer_ids,
            num_hidden_layers=cfg_lightning.num_hidden_layers,
            num_heads=cfg_lightning.num_attention_heads,
        )
    else:
        raise NotImplementedError(f"No linear backend wired for hybrid config {type(cfg).__name__}")

    return HybridLinearAttnBackend(
        full_attn_backend=full_attn_backend,
        linear_attn_backend=linear_attn_backend,
        full_attn_layers=cfg.full_attention_layer_ids,
    )
