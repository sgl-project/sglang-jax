"""DSA sparse attention backend (DeepSeek Sparse Attention + IndexShare).

Wraps the absorbed-MLA path with a lightning-indexer top-k selection so core
attention runs over at most ``index_topk`` KV positions per query. IndexShare
(GLM-5.2) is realised by threading the last full-layer's ``topk_indices``
through the model's per-layer loop and reusing it on ``shared`` layers.

Phase A path uses jnp reference kernels (:mod:`sgl_jax.srt.kernels.dsa.ref`);
DECODE runs the Pallas ``sparse_mla_page_level``; EXTEND falls back to
plain dense (the indexer still writes idx cache for later decode steps).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jax.tree_util import register_pytree_node_class

from sgl_jax.srt.kernels.dsa.ref import (
    streamindex_page_topk_ref,
    streamindex_page_topk_ref_grouped,
    streamindex_topk_ref,
)
from sgl_jax.srt.kernels.dsa.sparse_mla import compute_topk_pages, sparse_mla_page_level
from sgl_jax.srt.kernels.dsa.sparse_mla_prefill import prefill_write_and_attend_ragged
from sgl_jax.srt.kernels.dsa.sparse_mla_prefill_qblock import (
    paged_write_back,
    prefill_write_and_attend_ragged_qblock,
    prefill_write_and_attend_ragged_qblock_tsa,
    prepare_paged_write_runs,
)
from sgl_jax.srt.kernels.dsa.sparse_mla_sc_gather import (
    prepare_sc_gather_metadata,
    sparse_mla_sc_token_gather_attention,
)
from sgl_jax.srt.kernels.dsa.streamindex_topk import (
    streamindex_page_topk,
    streamindex_topk,
)
from sgl_jax.srt.kernels.mla.v2.kernel import mla_ragged_paged_attention
from sgl_jax.srt.layers.attention.mla_backend import MLAAttentionBackend
from sgl_jax.srt.utils.jax_utils import is_tpu_runtime
from sgl_jax.srt.utils.profiling_utils import named_scope

if TYPE_CHECKING:
    from sgl_jax.srt.layers.radix_attention import RadixAttention
    from sgl_jax.srt.mem_cache.memory_pool import KVCache
    from sgl_jax.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)

_SPARSE_PALLAS_MAX_T = 1
# Page-budget for the page-scoring indexer path: the indexer max-pools token
# scores per page and selects this many pages directly (0 = off, use the
# token-topk + page-union path with k_pages_max=512). Bounds sparse-MLA cost
# to O(budget) flat vs the union path which saturates 512 pages at long ctx.
_PAGE_TOPK_BUDGET = int(os.environ.get("DSA_PAGE_TOPK", "0"))
# Opt-in: score+topk via the Pallas streamindex kernel instead of the jnp
# reference. The kernel reads O(actual kv_len) pages (vs the ref's O(max_ctx)
# padded gather) and shares the ref's exact scoring semantics
# (sum_h relu(q·k)·w_h, approx_max_k). Token-topk path only; DSA_PAGE_TOPK
# takes precedence when both are set.
_INDEXER_KERNEL = os.environ.get("DSA_INDEXER_KERNEL", "0") == "1"
# Opt-in: prefill/extend page-level indexer top-k via the page-pooled Pallas
# streamindex kernel instead of the jnp reference. The kernel scores O(actual
# kv_len) pages (ref is O(max_ctx) padded gather) and never materializes
# [T, max_kv] token scores in HBM — the dominant HLO-temporaries term at long
# context. Same selection semantics as the ref (parity-gated). Default OFF.
_INDEXER_KERNEL_PREFILL = os.environ.get("DSA_INDEXER_KERNEL_PREFILL", "0") == "1"
# bkv block of 64 pages (4K tokens @ page 64) benched fastest across
# B=8..64, ctx 8K..128K on v7x/v6e.
_INDEXER_KERNEL_KV_PAGES_PER_BLOCK = 64

# Opt-in: run EXTEND/prefill through the fused sparse-MLA prefill kernel
# (``sparse_mla_prefill.sparse_mla_attention``) at page granularity instead of the
# dense fallback. Default OFF ⇒ prefill behaviour is unchanged. Page-level
# selection (read_block == page_size) consumes the indexer's page-topk directly.
# Scope: packed-ragged extend — supports the full serving surface via the same
# ragged metadata the dense path uses: multi-request batching (max_running>1),
# radix/prefix caching (a cache hit is an extend with a non-zero prefix), and
# chunked prefill (each chunk is an extend over the growing prefix). All three
# reduce to the same per-query-token kernel contract and are validated by the
# A1/A2 parity gates in test/srt/kernels/dsa/test_sparse_mla_prefill_parity.py.
_PREFILL_SPARSE = int(os.environ.get("DSA_PREFILL_SPARSE", "0"))
# Within DSA_PREFILL_SPARSE=1, the sparse extend runs through the query-BLOCK
# kernel (``sparse_mla_prefill_qblock``) by DEFAULT — QB queries share one
# program and each block DMAs its selected-page *union* once, instead of one
# program (and K page DMAs) per query. Semantics are parity-gated against the
# per-query kernel (same masked-softmax math); it wins whenever neighbouring
# queries' selections overlap (sinks + local windows). The default sparse=0
# path is completely unaffected. ``DSA_PREFILL_QBLOCK=0`` is an escape hatch
# back to the per-query kernel (e.g. for pathological no-locality selections).
_PREFILL_QBLOCK = os.environ.get("DSA_PREFILL_QBLOCK", "1") == "1"
# Default 256 from the QB sweep on GLM-5.2 (v7x tp16 and v6e-64): saturated
# attend work scales as (T/QB) * ctx_pages, and 64->256 was uniformly positive
# (110k TTFT -10%, 16k -11%) with paired-accuracy gates clean at every step.
# 512 projects <2% further and grows the per-block union tail, so 256 is the
# sweet spot. Override per deployment via DSA_PREFILL_QBLOCK_QB.
_PREFILL_QBLOCK_QB = int(os.environ.get("DSA_PREFILL_QBLOCK_QB", "256"))
# Opt-in (W7): run speculative TARGET_VERIFY / DRAFT_EXTEND batches through the
# DECODE machinery instead of the sparse-prefill kernels. Every spec token
# becomes its own one-query "sequence" (kv_len = its own position + 1), the new
# KV rows are written up front with paged_write_back, then the decode indexer
# (one_token_per_seq) and sparse_mla_page_level run exactly as for decode. The
# extend-shaped prefill path costs ~10 ms/step at T=4 (bq_512 indexer blocks +
# qblock machinery); this trades it for n decode queries. Default OFF.
_SPEC_AS_DECODE = os.environ.get("DSA_SPEC_AS_DECODE", "0") == "1"
# Query block for the page-topk indexer kernel on spec batches (T = a few tokens
# per request; the prefill default of 512 pads 4 queries to a 512 block).
_SPEC_INDEXER_QB = int(os.environ.get("DSA_SPEC_INDEXER_QB", "16"))
# A/B knob (opt-in): decode-form verify tokens of one request share the last token's page list
# (see sparse_mla_page_level page_share_group). Default 1 = per-token pages.
_SPEC_VERIFY_PAGE_SHARE = int(os.environ.get("DSA_SPEC_VERIFY_PAGE_SHARE", "1") or "1")
# Opt-in: decode-form verify runs each request's draft tokens as ONE ragged
# sequence (G query rows over the shared page list) instead of G one-query
# pseudo-sequences -- the request's KV is read once (see sparse_mla_page_level
# group_queries). Implies the page-share page set. Default OFF.
_SPEC_VERIFY_QGROUP = os.environ.get("DSA_SPEC_VERIFY_QGROUP", "0") == "1"
# Grouped verify only pays off when many requests share a step: at bs1 the one
# grouped sequence on the mixed kernel matches the four one-query pseudo
# sequences on the batched decode kernel (12.4 vs 12.9 ms attention) while the
# step lost ~0.8 ms elsewhere, so keep the per-token path below this batch.
_SPEC_VERIFY_QGROUP_MIN_BS = int(os.environ.get("DSA_SPEC_VERIFY_QGROUP_MIN_BS", "8"))


def _use_verify_qgroup(is_verify: bool, draft_group: int | None, num_tokens: int) -> bool:
    """Grouped (G queries per request) verify attention: opt-in, decode-form
    verify batches only, and at least ``_SPEC_VERIFY_QGROUP_MIN_BS`` requests."""
    if not (is_verify and _SPEC_VERIFY_QGROUP and draft_group):
        return False
    return num_tokens // int(draft_group) >= _SPEC_VERIFY_QGROUP_MIN_BS


# Opt-in: on decode-form verify batches (S requests x G draft tokens) run the
# indexer page-topk as ONE batched XLA op over all requests
# (``streamindex_page_topk_ref_grouped``) instead of the per-sequence kernel
# grid, whose per-seq launch/DMA fixed cost dominates at cc64 (14.5 ms/step,
# 64 grid steps x ~21 full layers). Gated by a min batch (below it the kernel
# wins) and a max kv span (the batched gather materialises
# [S, pages_per_seq*page_size, D] keys; the kernel only DMAs up to kv_len).
# Default OFF.
_IDX_VERIFY_BATCHED = os.environ.get("DSA_IDX_VERIFY_BATCHED", "0") == "1"
_IDX_VERIFY_BATCHED_MIN_BS = int(os.environ.get("DSA_IDX_VERIFY_BATCHED_MIN_BS", "8"))
_IDX_VERIFY_BATCHED_MAX_KV = int(os.environ.get("DSA_IDX_VERIFY_BATCHED_MAX_KV", "8192"))

# TSA (token-sharded attention) prefill, opt-in via DSA_TSA_PREFILL=1: inside
# the sparse-prefill shard_map, an all_to_all reshards queries from head-TP
# ([T, H/tp] per device) to token-sharded ([T/tp, H] per device), each device
# attends only its contiguous token slice's page union, and a second
# all_to_all reshards the output back. Head-TP makes QB queries span 4-head
# fragments of 64 unrelated positions, so a 256-row MXU group unions ~177
# pages; 16 ADJACENT tokens x all 64 heads union ~66 pages at the same M.
# QB=16 from the P0 shape sweep on real 110k indices: QB=4 x1.90 / QB=8
# x2.32 / QB=16 x2.72 vs head-TP at the same depth (smaller groups have
# denser unions but pay per-block launch/DMA overhead). The two all_to_alls
# move ~71MB/device/layer/chunk — well under the attend time they unlock.
_TSA_PREFILL = os.environ.get("DSA_TSA_PREFILL", "0") == "1"
_TSA_PREFILL_QB = int(os.environ.get("DSA_TSA_PREFILL_QB", "16"))

# Direct 4D paged_write_back for indexer key cache (eliminates 4D<->3D full-pool
# relayout copies across all 21 full DSA layers). Default ON.
_PALLAS_IDX_WRITE = os.environ.get("DSA_PALLAS_IDX_WRITE", "1") == "1"

# Cache SC gather slot metadata across shared IndexShare layers (57/78),
# paged_write_back run tables and fixed_stride_pages across full DSA layers.
_SHARE_SPARSE_META = os.environ.get("DSA_SHARE_SPARSE_META", "1") == "1"

# Token-level SparseCore KV gather + double-buffered TensorCore MLA attention.
# DSA_SC_TOKEN_GATHER=1 enables both prefill and decode unless overridden
# individually via DSA_PREFILL_SC_TOKEN_GATHER / DSA_DECODE_SC_TOKEN_GATHER.
_SC_TOKEN_GATHER_DEFAULT = os.environ.get("DSA_SC_TOKEN_GATHER", "0") == "1"
_PREFILL_SC_TOKEN_GATHER = (
    os.environ.get("DSA_PREFILL_SC_TOKEN_GATHER", "1" if _SC_TOKEN_GATHER_DEFAULT else "0") == "1"
)
_DECODE_SC_TOKEN_GATHER = (
    os.environ.get("DSA_DECODE_SC_TOKEN_GATHER", "1" if _SC_TOKEN_GATHER_DEFAULT else "0") == "1"
)
_INDEXER_PREFILL_TOKEN_QB = int(os.environ.get("DSA_INDEXER_PREFILL_TOKEN_QB", "128"))
_INDEXER_PREFILL_TOKEN_BKVP = int(os.environ.get("DSA_INDEXER_PREFILL_TOKEN_BKVP", "16"))


@register_pytree_node_class
@dataclass
class DSAFusedCache:
    """Return payload from :class:`DSASparseAttentionBackend`.

    ``kv`` is the updated latent-KV page buffer (same as the plain MLA backend
    returns). ``idx`` is the updated indexer-key page buffer for full layers,
    ``None`` on shared layers. ``topk`` is the freshly computed top-k indices
    on full layers, ``None`` on shared layers — the model loop threads this
    into the next layer's ``dsa_topk_in`` to implement IndexShare.
    """

    kv: jax.Array
    idx: jax.Array | None
    topk: jax.Array | None
    topk_pages: jax.Array | None = None

    def tree_flatten(self):
        return ((self.kv, self.idx, self.topk, self.topk_pages), None)

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


@dataclass
class DSASparseAttentionBackend(MLAAttentionBackend):
    """Absorbed-MLA + DSA lightning-indexer top-k + IndexShare."""

    def __init__(
        self,
        *,
        index_topk: int,
        index_head_dim: int,
        index_n_heads: int,
        skip_offset: int,
        full_slot: dict[int, int],
        **mla_kwargs,
    ):
        super().__init__(**mla_kwargs)
        self.index_topk = index_topk
        self.index_head_dim = index_head_dim
        self.index_n_heads = index_n_heads
        self.skip_offset = skip_offset
        self.full_slot = full_slot

    def tree_flatten(self):
        children, aux = super().tree_flatten()
        aux = {
            **aux,
            "index_topk": self.index_topk,
            "index_head_dim": self.index_head_dim,
            "index_n_heads": self.index_n_heads,
            "skip_offset": self.skip_offset,
            "full_slot": self.full_slot,
        }
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        obj = cls(
            index_topk=aux_data["index_topk"],
            index_head_dim=aux_data["index_head_dim"],
            index_n_heads=aux_data["index_n_heads"],
            skip_offset=aux_data["skip_offset"],
            full_slot=aux_data["full_slot"],
            num_attn_heads=aux_data["num_attn_heads"],
            kv_lora_rank=aux_data["kv_lora_rank"],
            qk_nope_head_dim=aux_data["qk_nope_head_dim"],
            qk_rope_head_dim=aux_data["qk_rope_head_dim"],
            v_head_dim=aux_data["v_head_dim"],
            page_size=aux_data["page_size"],
            mesh=aux_data.get("mesh"),
            attention_data_partition_axis=aux_data.get("attention_data_partition_axis", "data"),
            vmem_limit_bytes=aux_data["vmem_limit_bytes"],
            num_kv_pages_per_block=aux_data["num_kv_pages_per_block"],
            num_queries_per_block=aux_data["num_queries_per_block"],
            decode_batch_size=aux_data["decode_batch_size"],
        )
        obj.forward_metadata = children[0]
        return obj

    @named_scope
    def __call__(
        self,
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        token_to_kv_pool: KVCache,
        **kwargs,
    ):
        del v
        q_rope = kwargs["q_rope"]
        k_rope = kwargs["k_rope"]
        indexer_type: str = kwargs.get("indexer_type", "full")
        q_idx: jax.Array | None = kwargs.get("q_idx")
        k_idx: jax.Array | None = kwargs.get("k_idx")
        idx_weights: jax.Array | None = kwargs.get("idx_weights")
        dsa_topk_in: jax.Array | None = kwargs.get("dsa_topk_in")
        dsa_topk_pages_in: jax.Array | None = kwargs.get("dsa_topk_pages_in")
        # GLM-5.2 MTP IndexShare (index_share_for_mtp_iteration): a FULL layer
        # asked to reuse a threaded selection skips its own top-k (still writes
        # its indexer-key cache) and attends over the caller's indices instead.
        dsa_topk_reuse: bool = bool(kwargs.get("dsa_topk_reuse", False))

        layer_id = layer.layer_id
        is_full = indexer_type == "full"
        slot = self.full_slot.get(layer_id) if is_full else None

        new_kv_c = k if k.ndim == 2 else jnp.squeeze(k, axis=1)
        new_k_pe = k_rope if k_rope.ndim == 2 else jnp.squeeze(k_rope, axis=1)

        kv_cache = token_to_kv_pool.get_fused_kv_buffer(layer_id)
        idx_cache = token_to_kv_pool.get_indexer_key_buffer(slot) if is_full else None

        sm_scale = (
            (1.0 / jnp.sqrt(self.qk_nope_head_dim + self.qk_rope_head_dim))
            if (layer is None or layer.scaling is None)
            else layer.scaling
        )
        dpa = self.attention_data_partition_axis
        new_kv_c, new_k_pe = self._prepare_kv_inputs(
            new_kv_c, new_k_pe, kv_cache, token_to_kv_pool, dpa
        )
        md = self.forward_metadata

        # ── dense short-circuit ────────────────────────────────────────────
        # Only a "full" layer with no indexer projections wired (q_idx is None)
        # falls back to plain absorbed-MLA. Every full layer that HAS an indexer
        # runs its own top-k + sparse attention, matching config.indexer_types
        # (for GLM-5.2 layers 0..skip_offset-1 are declared "full" ⇒ sparse, not
        # dense). We intentionally do NOT gate on `layer_id < self.skip_offset`
        # here: index_skip_topk_offset selects which leading layers own their
        # indexer vs share one (IndexShare), not which layers skip sparsity.
        # Routing those full layers dense (a) diverged from the reference and
        # (b) cascaded in sparse prefill — their shared followers then had no
        # pages to reuse and fell to dense too (a 6-layer dense O(T²) block).
        # The kv cache write still happens inside the dense kernel via
        # input_output_aliases in the remaining (no-indexer) dense case.
        is_decode = forward_batch.forward_mode.is_decode()
        if is_full and q_idx is None:
            o, kv_cache = self._run_dense(
                q, q_rope, new_kv_c, new_k_pe, kv_cache, sm_scale, layer, dpa, md
            )
            idx_cache, topk, topk_pages = self._maybe_index(
                is_full,
                q_idx,
                k_idx,
                idx_weights,
                idx_cache,
                dpa,
                md,
                compute_topk=is_decode,
                compute_pages=is_decode,
                forward_batch=forward_batch,
            )
            return o, DSAFusedCache(kv=kv_cache, idx=idx_cache, topk=topk, topk_pages=topk_pages)

        # ── W7: spec verify / draft-extend in decode form ─────────────────
        mode = forward_batch.forward_mode
        if (
            not is_decode
            and _SPEC_AS_DECODE
            and (mode.is_target_verify() or mode.is_draft_extend())
        ):
            return self._run_spec_as_decode(
                q,
                q_rope,
                new_kv_c,
                new_k_pe,
                kv_cache,
                idx_cache,
                q_idx,
                k_idx,
                idx_weights,
                is_full,
                dsa_topk_in,
                dsa_topk_pages_in,
                dsa_topk_reuse,
                sm_scale,
                dpa,
                md,
                forward_batch,
            )

        # ── prefill/mixed ─────────────────────────────────────────────────
        # Default: dense fallback (page_level is decode-only; the indexer still
        # writes the idx cache so later decode steps get valid topk).
        # Opt-in (DSA_PREFILL_SPARSE): run the fused sparse-MLA *prefill* kernel
        # over the indexer's page-topk — this is the EXTEND-sparsity gap PR.
        # MIXED (chunked-prefill continuous batching: extend chunks + decodes in one
        # batch) is is_decode()==False, so it flows here too; the packed-ragged path
        # treats each decode request as a 1-query extend (extend_seq_lens==1), which
        # the per-query-token kernel handles uniformly.
        if not is_decode:
            if _PREFILL_SPARSE:
                # Token-level SparseCore gather + double-buffered TensorCore MLA
                # (skip only when an MTP step explicitly hands page-only reuse).
                use_prefill_sc_gather = _PREFILL_SC_TOKEN_GATHER and not (
                    is_full
                    and dsa_topk_reuse
                    and dsa_topk_in is None
                    and dsa_topk_pages_in is not None
                )
                if use_prefill_sc_gather:
                    reuse_tokens = is_full and dsa_topk_reuse and dsa_topk_in is not None
                    if reuse_tokens and bool(
                        getattr(forward_batch, "spec_kvshare_readonly", False)
                    ):
                        topk_tokens = None
                    else:
                        idx_cache, topk_tokens = self._maybe_index_prefill_tokens(
                            is_full,
                            q_idx,
                            k_idx,
                            idx_weights,
                            idx_cache,
                            dpa,
                            md,
                            compute_topk=not reuse_tokens,
                            forward_batch=forward_batch,
                        )
                    topk_tokens_use = (
                        topk_tokens if (is_full and not reuse_tokens) else dsa_topk_in
                    )
                    if topk_tokens_use is not None:
                        use_tsa = _TSA_PREFILL and _tsa_eligible(
                            q.shape[0], self._axis_size(dpa), self._axis_size("tensor")
                        )
                        o, kv_cache = self._run_sparse_sc_token_gather(
                            q,
                            q_rope,
                            new_kv_c,
                            new_k_pe,
                            kv_cache,
                            topk_tokens_use,
                            sm_scale,
                            dpa,
                            md,
                            forward_batch,
                            use_tsa=use_tsa,
                        )
                        return o, DSAFusedCache(
                            kv=kv_cache,
                            idx=idx_cache,
                            topk=topk_tokens if (is_full and not reuse_tokens) else None,
                            topk_pages=None,
                        )
                    o, kv_cache = self._run_dense(
                        q, q_rope, new_kv_c, new_k_pe, kv_cache, sm_scale, layer, dpa, md
                    )
                    return o, DSAFusedCache(
                        kv=kv_cache, idx=idx_cache, topk=None, topk_pages=None
                    )

                reuse_pages = is_full and dsa_topk_reuse and dsa_topk_pages_in is not None
                if reuse_pages and bool(getattr(forward_batch, "spec_kvshare_readonly", False)):
                    topk_pages = None  # KVShare: no indexer-key write for draft steps >= 1
                else:
                    idx_cache, topk_pages = self._maybe_index_prefill_pages(
                        is_full,
                        q_idx,
                        k_idx,
                        idx_weights,
                        idx_cache,
                        dpa,
                        md,
                        compute_pages=not reuse_pages,
                        forward_batch=forward_batch,
                    )
                # Page selection for the sparse-prefill attend. A FULL (indexer)
                # layer just produced [T, k_pages] page-topk; a SHARED layer gets
                # None from `_maybe_index_prefill_pages` and reuses the preceding
                # full layer's pages threaded via `dsa_topk_pages_in` (IndexShare).
                # During prefill that thread is ALSO [T, k_pages] over the SAME T
                # query rows (the full layer above ran the same single-shot prefill)
                # — NOT the decode one-query-per-seq shape. None (a shared layer
                # before any full layer) ⇒ fall through to the dense attend below.
                topk_pages_use = topk_pages if (is_full and not reuse_pages) else dsa_topk_pages_in
                if topk_pages_use is not None:
                    # TSA needs the (padded) chunk length divisible by tp so the
                    # all_to_all tiles evenly; shapes are static at trace time,
                    # odd buckets just keep the head-TP layout.
                    tp_size = self.mesh.shape["tensor"]
                    use_tsa = _TSA_PREFILL and _tsa_eligible(
                        q.shape[0], self.mesh.shape[dpa], tp_size
                    )
                    run_prefill = (
                        self._run_sparse_prefill_tsa if use_tsa else self._run_sparse_prefill
                    )
                    o, kv_cache = run_prefill(
                        q,
                        q_rope,
                        new_kv_c,
                        new_k_pe,
                        kv_cache,
                        topk_pages_use,
                        sm_scale,
                        dpa,
                        md,
                        forward_batch,
                    )
                    return o, DSAFusedCache(
                        kv=kv_cache,
                        idx=idx_cache,
                        topk=None,
                        topk_pages=topk_pages if is_full else None,
                    )
                # no selection available (shared layer before any full) → dense
                # fallback; idx cache already written above.
                o, kv_cache = self._run_dense(
                    q, q_rope, new_kv_c, new_k_pe, kv_cache, sm_scale, layer, dpa, md
                )
                return o, DSAFusedCache(kv=kv_cache, idx=idx_cache, topk=None, topk_pages=None)

            o, kv_cache = self._run_dense(
                q, q_rope, new_kv_c, new_k_pe, kv_cache, sm_scale, layer, dpa, md
            )
            idx_cache, _, _ = self._maybe_index(
                is_full,
                q_idx,
                k_idx,
                idx_weights,
                idx_cache,
                dpa,
                md,
                compute_topk=False,
                compute_pages=False,
                forward_batch=forward_batch,
            )
            return o, DSAFusedCache(kv=kv_cache, idx=idx_cache, topk=None, topk_pages=None)

        # ── indexer top-k (full) or reuse (shared / MTP IndexShare) ────────
        use_decode_sc_gather = _DECODE_SC_TOKEN_GATHER and _PAGE_TOPK_BUDGET == 0
        reuse_topk = is_full and dsa_topk_reuse and dsa_topk_in is not None
        idx_cache, topk, topk_pages = self._maybe_index(
            is_full,
            q_idx,
            k_idx,
            idx_weights,
            idx_cache,
            dpa,
            md,
            compute_topk=not reuse_topk,
            compute_pages=(not reuse_topk) and (not use_decode_sc_gather),
            forward_batch=forward_batch,
        )
        if not is_full or reuse_topk:
            assert (
                dsa_topk_in is not None
            ), f"shared layer {layer_id} requires dsa_topk_in from preceding full layer"
            topk_use = dsa_topk_in
            topk_pages_use = dsa_topk_pages_in
        else:
            topk_use = topk
            topk_pages_use = topk_pages

        # ── sparse MLA over top-k ─────────────────────────────────────────
        if use_decode_sc_gather:
            o, kv_cache = self._run_sparse_sc_token_gather(
                q,
                q_rope,
                new_kv_c,
                new_k_pe,
                kv_cache,
                topk_use,
                sm_scale,
                dpa,
                md,
                forward_batch,
            )
            return o, DSAFusedCache(
                kv=kv_cache,
                idx=idx_cache,
                topk=topk if (is_full and not reuse_topk) else None,
                topk_pages=None,
            )

        o, kv_cache = self._run_sparse(
            q, q_rope, new_kv_c, new_k_pe, kv_cache, topk_use, topk_pages_use, sm_scale, dpa, md
        )
        return o, DSAFusedCache(
            kv=kv_cache,
            idx=idx_cache,
            topk=topk if (is_full and not reuse_topk) else None,
            topk_pages=topk_pages if (is_full and not reuse_topk) else None,
        )

    # ────────────────────────────────────────────────────────────────────────
    # internals
    # ────────────────────────────────────────────────────────────────────────

    def _axis_size(self, axis: str) -> int:
        if self.mesh is not None and axis in self.mesh.axis_names:
            return int(self.mesh.shape[axis])
        return 1

    @staticmethod
    def _prepare_kv_inputs(new_kv_c, new_k_pe, kv_cache, token_to_kv_pool, dpa: str):
        new_k_pe = jax.sharding.reshard(new_k_pe, P(dpa, None))
        kv_elem_dtype = (
            getattr(token_to_kv_pool, "dtype", kv_cache.dtype)
            if kv_cache.dtype == jnp.uint32
            else kv_cache.dtype
        )
        if new_kv_c.dtype != kv_elem_dtype:
            new_kv_c = new_kv_c.astype(kv_elem_dtype)
        if new_k_pe.dtype != kv_elem_dtype:
            new_k_pe = new_k_pe.astype(kv_elem_dtype)
        return new_kv_c, new_k_pe

    def _spec_token_slots_sharded(self, md, num_tokens: int, dpa):
        """Compute ``_spec_token_slots`` once per forward pass instead of 78 times."""
        page_size = self.page_size
        t_local = num_tokens // self._axis_size(dpa)
        in_specs = (P(dpa), P(dpa), P(dpa), P(dpa))
        out_specs = P(dpa)

        def _run(sl_, cuq_, cukv_, pi_):
            return _spec_token_slots(sl_, cuq_, cukv_, pi_, t_local, page_size)

        return jax.shard_map(_run, in_specs=in_specs, out_specs=out_specs, check_vma=False)(
            md.seq_lens, md.cu_q_lens, md.cu_kv_lens, md.page_indices
        )

    def _fixed_stride_pages_sharded(self, md, dpa):
        """Compute ``_fixed_stride_pages`` once per forward pass instead of 21 times."""
        page_size = self.page_size
        in_specs = (P(dpa), P(dpa), P(dpa))
        out_specs = P(dpa)

        def _run(sl_, cukv_, pi_):
            pages_per_seq = pi_.shape[0] // sl_.shape[0]
            return _fixed_stride_pages(pi_, cukv_, page_size, pages_per_seq)

        return jax.shard_map(_run, in_specs=in_specs, out_specs=out_specs, check_vma=False)(
            md.seq_lens, md.cu_kv_lens, md.page_indices
        )

    def _resolve_write_loc(
        self, forward_batch, md, num_tokens: int, dpa: str
    ) -> tuple[jax.Array | None, bool]:
        """Return ``(loc [num_tokens], readonly)`` cached per forward step."""
        if forward_batch is None:
            return None, False
        readonly = bool(getattr(forward_batch, "spec_kvshare_readonly", False))
        if readonly:
            return None, True
        mode = getattr(forward_batch, "forward_mode", None)
        raw_loc = getattr(forward_batch, "out_cache_loc", None)
        if (
            mode is not None
            and not mode.is_decode()
            and not mode.is_target_verify()
            and not mode.is_draft_extend()
            and raw_loc is not None
            and raw_loc.shape[0] == num_tokens
        ):
            return raw_loc.astype(jnp.int32), False
        loc_key = (
            id(md.seq_lens),
            id(md.page_indices),
            id(md.cu_q_lens),
            id(md.cu_kv_lens),
            int(num_tokens),
        )
        cached = getattr(forward_batch, "_sc_write_loc_cache", None)
        if cached is not None and cached[0] == loc_key:
            return cached[1], False
        loc = self._spec_token_slots_sharded(md, num_tokens, dpa)
        try:
            forward_batch._sc_write_loc_cache = (loc_key, loc)
        except Exception:
            pass
        return loc, False

    def _resolve_fixed_stride_pages(self, forward_batch, md, dpa: str) -> jax.Array | None:
        """Cache ``_fixed_stride_pages`` once per forward step across all 21 full layers."""
        if forward_batch is None or not _SHARE_SPARSE_META:
            return None
        fpi_key = (id(md.seq_lens), id(md.page_indices), id(md.cu_kv_lens), dpa)
        cached = getattr(forward_batch, "_fixed_pi_cache", None)
        if cached is not None and cached[0] == fpi_key:
            return cached[1]
        fixed_pi = self._fixed_stride_pages_sharded(md, dpa)
        try:
            forward_batch._fixed_pi_cache = (fpi_key, fixed_pi)
        except Exception:
            pass
        return fixed_pi

    def _resolve_idx_write_runs(self, forward_batch, loc, idx_cache, dpa: str):
        """Precompute ``prepare_paged_write_runs`` once per step across all 21 full layers."""
        if (
            forward_batch is None
            or loc is None
            or idx_cache is None
            or not _PALLAS_IDX_WRITE
            or not _SHARE_SPARSE_META
        ):
            return None
        t_local = loc.shape[0] // self._axis_size(dpa)
        if t_local <= 256:
            return None
        page_size = idx_cache.shape[1] * idx_cache.shape[2]
        pk = idx_cache.shape[2]
        runs_key = (id(loc), int(t_local), int(pk), int(page_size))
        cached = getattr(forward_batch, "_idx_write_runs_cache", None)
        if cached is not None and cached[0] == runs_key:
            return cached[1]

        def _build_runs(loc_):
            return prepare_paged_write_runs(
                loc_,
                num_rows=t_local,
                kv_packing=pk,
                page_size=page_size,
            )

        runs = jax.shard_map(
            _build_runs,
            in_specs=(P(dpa),),
            out_specs=(P(dpa, None), P(dpa), P(dpa)),
            check_vma=False,
        )(loc)
        try:
            forward_batch._idx_write_runs_cache = (runs_key, runs)
        except Exception:
            pass
        return runs

    def _write_idx_4d(
        self, cache_, k_, seq_lens_, pi_, cuq_, cukv_, dpa, loc_=None, write_runs_=None
    ):
        """Write ``k_`` directly into 4D ``cache_`` without 4D<->3D full-pool relayout."""
        page_size = cache_.shape[1] * cache_.shape[2]
        idx_dim = cache_.shape[3]
        pages_per_seq = pi_.shape[0] // seq_lens_.shape[0]
        if not _PALLAS_IDX_WRITE:
            cache3d = cache_.reshape(cache_.shape[0], page_size, idx_dim)
            cache3d = _scatter_paged(cache3d, k_, seq_lens_, pi_, cuq_, cukv_, pages_per_seq)
            return cache3d.reshape(cache_.shape), seq_lens_

        num_rows = k_.shape[0]
        use_interpret = not is_tpu_runtime(self.mesh)
        slots = (
            loc_
            if loc_ is not None
            else _spec_token_slots(seq_lens_, cuq_, cukv_, pi_, num_rows, page_size)
        )
        k_write = k_.astype(cache_.dtype)
        if k_write.shape[-1] < idx_dim:
            k_write = jnp.pad(k_write, ((0, 0), (0, idx_dim - k_write.shape[-1])))
        cache_ = paged_write_back(
            cache_,
            k_write,
            slots.astype(jnp.int32),
            page_size=page_size,
            interpret=use_interpret,
            small_rows_scatter=(num_rows <= 256),
            precomputed_write_runs=write_runs_,
        )
        return cache_, seq_lens_

    def _maybe_index(
        self,
        is_full,
        q_idx,
        k_idx,
        idx_weights,
        idx_cache,
        dpa,
        md,
        *,
        compute_topk=True,
        compute_pages=False,
        forward_batch=None,
    ):
        """On full layers: write k_idx into paged indexer cache, compute top-k
        (and, when ``compute_pages``, the unique-page list for IndexShare).

        ``compute_topk=False`` (prefill/mixed) skips ``streamindex_topk_ref``
        entirely — the topk is only consumed by ``_run_sparse`` on DECODE, so
        during chunked prefill we only need the k_idx cache write."""
        if not is_full or q_idx is None:
            return idx_cache, None, None

        loc, readonly = self._resolve_write_loc(forward_batch, md, k_idx.shape[0], dpa)
        fixed_pi = (
            self._resolve_fixed_stride_pages(forward_batch, md, dpa)
            if (compute_topk and (_INDEXER_KERNEL or _INDEXER_KERNEL_PREFILL))
            else None
        )

        in_specs = (
            P(dpa, None, None),  # q_idx    [T, H_idx, D_idx] — replicated: softmax needs all heads
            P(dpa, None),  # k_idx    [T, D_idx]
            P(dpa, None),  # weights  [T, H_idx]
            P(dpa, None, None, None),  # idx_cache paged
            P(dpa),  # seq_lens
            P(dpa),  # page_indices
            P(dpa),  # cu_q_lens
            P(dpa),  # cu_kv_lens
            P(dpa),  # distribution
        )
        args = [
            q_idx,
            k_idx,
            idx_weights,
            idx_cache,
            md.seq_lens,
            md.page_indices,
            md.cu_q_lens,
            md.cu_kv_lens,
            md.distribution,
        ]
        has_loc = (not readonly) and (loc is not None)
        has_fpi = fixed_pi is not None
        if has_loc:
            in_specs = in_specs + (P(dpa),)
            args.append(loc)
        if has_fpi:
            in_specs = in_specs + (P(dpa),)
            args.append(fixed_pi)
        out_specs = (P(dpa, None, None, None), P(dpa, None), P(dpa, None))

        def _run(q_, k_, w_, cache_, seq_lens_, pi_, cuq_, cukv_, dist_, *extra):
            page_size = cache_.shape[1] * cache_.shape[2]
            idx_dim = cache_.shape[3]
            pages_per_seq = pi_.shape[0] // seq_lens_.shape[0]
            extra_idx = 0
            loc_ = None
            if has_loc:
                loc_ = extra[extra_idx]
                extra_idx += 1
            fpi_ = extra[extra_idx] if has_fpi else None
            if not readonly:
                cache_, seq_lens_ = self._write_idx_4d(
                    cache_, k_, seq_lens_, pi_, cuq_, cukv_, dpa, loc_=loc_
                )
            if compute_topk and _PAGE_TOPK_BUDGET > 0:
                # Page-scoring path: budget pages picked directly by max-pooled
                # page score; token-level topk is not materialized (sparse MLA
                # attends whole pages via topk_pages, so it never reads it).
                topk = jnp.full((q_.shape[0], 1), -1, jnp.int32)
                k_eff = min(_PAGE_TOPK_BUDGET, pages_per_seq)
                if (_INDEXER_KERNEL_PREFILL or _INDEXER_KERNEL) and is_tpu_runtime(self.mesh):
                    fpi_use = (
                        fpi_
                        if fpi_ is not None
                        else _fixed_stride_pages(pi_, cukv_, page_size, pages_per_seq)
                    )
                    topk_pages = streamindex_page_topk(
                        q_,
                        w_,
                        cache_,
                        seq_lens_,
                        fpi_use,
                        cuq_,
                        dist_[2],
                        k_pages=k_eff,
                        num_queries_per_block=1,
                    )
                else:
                    cache3d = cache_.reshape(cache_.shape[0], page_size, idx_dim)
                    topk_pages = streamindex_page_topk_ref(
                        q_,
                        w_,
                        cache3d,
                        seq_lens_,
                        pi_,
                        cuq_,
                        cukv_,
                        dist_,
                        k_pages=k_eff,
                        pages_per_seq=pages_per_seq,
                        # compute_topk is decode-only: T == num_seqs, token i
                        # belongs to seq i — enables the O(S * max_kv) fast path.
                        one_token_per_seq=True,
                    )
                return cache_, topk, topk_pages
            if compute_topk and _INDEXER_KERNEL and is_tpu_runtime(self.mesh):
                fpi_use = (
                    fpi_
                    if fpi_ is not None
                    else _fixed_stride_pages(pi_, cukv_, page_size, pages_per_seq)
                )
                topk = streamindex_topk(
                    q_,
                    w_,
                    cache_,
                    seq_lens_,
                    fpi_use,
                    cuq_,
                    dist_,
                    k=self.index_topk,
                    # GLM indexer keys are uncompressed (one key per token).
                    compression_ratio=1,
                    num_kv_pages_per_block=_INDEXER_KERNEL_KV_PAGES_PER_BLOCK,
                    num_queries_per_block=1,
                    decode_only=True,
                )
            elif compute_topk:
                cache3d = cache_.reshape(cache_.shape[0], page_size, idx_dim)
                topk = streamindex_topk_ref(
                    q_,
                    w_,
                    cache3d,
                    seq_lens_,
                    pi_,
                    cuq_,
                    cukv_,
                    dist_,
                    k=self.index_topk,
                    pages_per_seq=pages_per_seq,
                    # compute_topk is decode-only: token i belongs to seq i.
                    one_token_per_seq=True,
                )
            else:
                topk = jnp.full((q_.shape[0], 1), -1, jnp.int32)
            if compute_pages:
                topk_pages = compute_topk_pages(
                    topk,
                    page_size=self.page_size,
                    pages_per_seq=pages_per_seq,
                    # sparse_mla_page_level keeps 511 hit pages + the new-token page
                    k_pages_max=511,
                )
            else:
                topk_pages = jnp.full((topk.shape[0], 1), -1, jnp.int32)
            return cache_, topk, topk_pages

        idx_cache, topk, topk_pages = jax.shard_map(
            _run, in_specs=in_specs, out_specs=out_specs, check_vma=False
        )(*args)
        return idx_cache, topk, (topk_pages if compute_pages else None)

    def _run_sparse(
        self,
        ql,
        qpe,
        kvc,
        kpe,
        cache,
        topk,
        topk_pages,
        sm_scale,
        dpa,
        md,
        page_share_group: int = 1,
        group_queries: bool = False,
    ):
        has_pages = topk_pages is not None
        if not has_pages:
            topk_pages = jnp.full((topk.shape[0], 1), -1, jnp.int32)
        in_specs = (
            P(dpa, "tensor", None),
            P(dpa, "tensor", None),
            P(dpa, None),
            P(dpa, None),
            P(dpa, None, None, None),
            P(dpa, None),  # topk [T, k]
            P(dpa, None),  # topk_pages [T, k_pages_max]
            P(dpa),
            P(dpa),
            P(dpa),
            P(dpa),
            P(dpa),
        )
        out_specs = (P(dpa, "tensor", None), P(dpa, None, None, None))

        def _run(ql_, qpe_, kvc_, kpe_, cache_, topk_, tpages_, seq_lens_, pi_, cuq_, cukv_, dist_):
            page_size = cache_.shape[1] * cache_.shape[2]
            pages_per_seq = pi_.shape[0] // seq_lens_.shape[0]
            k_pages_max = (
                min(_PAGE_TOPK_BUDGET, pages_per_seq) + 1 if _PAGE_TOPK_BUDGET > 0 else 512
            )
            if has_pages:
                # Page lists from the prefill-form indexer (spec decode-form path)
                # are index_topk/page_size wide; the page-level wrapper expects
                # k_pages_max - 1 columns.
                tpages_ = _pad_topk_pages(tpages_, k_pages_max - 1)
            return sparse_mla_page_level(
                ql_,
                qpe_,
                kvc_,
                kpe_,
                cache_,
                seq_lens_,
                topk_,
                pi_,
                cuq_,
                cukv_,
                dist_,
                tpages_ if has_pages else None,
                sm_scale=float(sm_scale),
                page_size=page_size,
                pages_per_seq=pages_per_seq,
                kv_lora_rank=self.kv_lora_rank,
                k_pages_max=k_pages_max,
                vmem_limit_bytes=self.vmem_limit_bytes,
                page_share_group=page_share_group,
                group_queries=group_queries,
            )

        return jax.shard_map(_run, in_specs=in_specs, out_specs=out_specs, check_vma=False)(
            ql,
            qpe,
            kvc,
            kpe,
            cache,
            topk,
            topk_pages,
            md.seq_lens,
            md.page_indices,
            md.cu_q_lens,
            md.cu_kv_lens,
            md.distribution,
        )

    def _maybe_index_prefill_pages(
        self,
        is_full,
        q_idx,
        k_idx,
        idx_weights,
        idx_cache,
        dpa,
        md,
        *,
        compute_pages=True,
        num_queries_per_block=None,
        q_group=None,
        forward_batch=None,
    ):
        """Prefill page-topk: write ``k_idx`` directly in 4D and, on full
        layers, compute per-query **causal** page-level top-k via the general
        (non-decode, ``one_token_per_seq=False``) indexer path."""
        if not is_full or q_idx is None:
            return idx_cache, None
        k_pages = (self.index_topk + self.page_size - 1) // self.page_size
        loc, readonly = self._resolve_write_loc(forward_batch, md, k_idx.shape[0], dpa)
        fixed_pi = (
            self._resolve_fixed_stride_pages(forward_batch, md, dpa)
            if (compute_pages and _INDEXER_KERNEL_PREFILL and is_tpu_runtime(self.mesh))
            else None
        )
        in_specs = (
            P(dpa, None, None),  # q_idx    [T, H_idx, D_idx] replicated
            P(dpa, None),  # k_idx    [T, D_idx]
            P(dpa, None),  # weights  [T, H_idx]
            P(dpa, None, None, None),  # idx_cache paged
            P(dpa),  # seq_lens
            P(dpa),  # page_indices
            P(dpa),  # cu_q_lens
            P(dpa),  # cu_kv_lens
            P(dpa),  # distribution
        )
        args = [
            q_idx,
            k_idx,
            idx_weights,
            idx_cache,
            md.seq_lens,
            md.page_indices,
            md.cu_q_lens,
            md.cu_kv_lens,
            md.distribution,
        ]
        has_loc = (not readonly) and (loc is not None)
        has_fpi = fixed_pi is not None
        if has_loc:
            in_specs = in_specs + (P(dpa),)
            args.append(loc)
        if has_fpi:
            in_specs = in_specs + (P(dpa),)
            args.append(fixed_pi)
        out_specs = (P(dpa, None, None, None), P(dpa, None))

        def _run(q_, k_, w_, cache_, seq_lens_, pi_, cuq_, cukv_, dist_, *extra):
            page_size = cache_.shape[1] * cache_.shape[2]
            idx_dim = cache_.shape[3]
            pages_per_seq = pi_.shape[0] // seq_lens_.shape[0]
            extra_idx = 0
            loc_ = None
            if has_loc:
                loc_ = extra[extra_idx]
                extra_idx += 1
            fpi_ = extra[extra_idx] if has_fpi else None
            if not readonly:
                cache_, seq_lens_ = self._write_idx_4d(
                    cache_, k_, seq_lens_, pi_, cuq_, cukv_, dpa, loc_=loc_
                )
            if not compute_pages:
                return cache_, jnp.full((q_.shape[0], k_pages), -1, jnp.int32)
            cache3d = cache_.reshape(cache_.shape[0], page_size, idx_dim)
            topk_pages = _prefill_page_topk(
                q_,
                w_,
                cache3d,
                seq_lens_,
                pi_,
                cuq_,
                cukv_,
                dist_,
                k_pages=k_pages,
                pages_per_seq=pages_per_seq,
                num_queries_per_block=num_queries_per_block,
                q_group=q_group,
                kernel_cache_shape=cache_.shape,
                precomputed_fixed_pi=fpi_,
            )
            return cache_, topk_pages

        idx_cache, topk_pages = jax.shard_map(
            _run, in_specs=in_specs, out_specs=out_specs, check_vma=False
        )(*args)
        if not compute_pages:
            return idx_cache, None
        return idx_cache, topk_pages

    def _maybe_index_prefill_tokens(
        self,
        is_full,
        q_idx,
        k_idx,
        idx_weights,
        idx_cache,
        dpa,
        md,
        *,
        compute_topk=True,
        forward_batch=None,
    ):
        """Prefill token-topk: write ``k_idx`` in 4D and compute causal ``[T, index_topk]``."""
        if not is_full or q_idx is None:
            return idx_cache, None

        loc, readonly = self._resolve_write_loc(forward_batch, md, k_idx.shape[0], dpa)
        idx_runs = (
            None
            if readonly
            else self._resolve_idx_write_runs(forward_batch, loc, idx_cache, dpa)
        )
        use_kernel = (_INDEXER_KERNEL or _INDEXER_KERNEL_PREFILL) and is_tpu_runtime(self.mesh)
        fixed_pi = (
            self._resolve_fixed_stride_pages(forward_batch, md, dpa)
            if (compute_topk and use_kernel)
            else None
        )

        in_specs = (
            P(dpa, None, None),  # q_idx   [T, H_idx, D_idx]
            P(dpa, None),  # k_idx   [T, D_idx]
            P(dpa, None),  # weights [T, H_idx]
            P(dpa, None, None, None),  # idx_cache 4D
            P(dpa),  # seq_lens
            P(dpa),  # page_indices
            P(dpa),  # cu_q_lens
            P(dpa),  # cu_kv_lens
            P(dpa),  # distribution
        )
        args = [
            q_idx,
            k_idx,
            idx_weights,
            idx_cache,
            md.seq_lens,
            md.page_indices,
            md.cu_q_lens,
            md.cu_kv_lens,
            md.distribution,
        ]
        has_loc = (not readonly) and (loc is not None)
        has_fpi = fixed_pi is not None
        has_runs = idx_runs is not None
        if has_loc:
            in_specs = in_specs + (P(dpa),)
            args.append(loc)
        if has_fpi:
            in_specs = in_specs + (P(dpa),)
            args.append(fixed_pi)
        if has_runs:
            in_specs = in_specs + (P(dpa, None), P(dpa), P(dpa))
            args.extend(idx_runs)
        out_specs = (P(dpa, None, None, None), P(dpa, None))

        def _run(q_, k_, w_, cache_, seq_lens_, pi_, cuq_, cukv_, dist_, *extra):
            page_size = cache_.shape[1] * cache_.shape[2]
            idx_dim = cache_.shape[3]
            pages_per_seq = pi_.shape[0] // seq_lens_.shape[0]
            extra_idx = 0
            loc_ = None
            if has_loc:
                loc_ = extra[extra_idx]
                extra_idx += 1
            fpi_ = None
            if has_fpi:
                fpi_ = extra[extra_idx]
                extra_idx += 1
            runs_ = None
            if has_runs:
                runs_ = (extra[extra_idx], extra[extra_idx + 1], extra[extra_idx + 2])
                extra_idx += 3
            if not readonly:
                cache_, seq_lens_ = self._write_idx_4d(
                    cache_,
                    k_,
                    seq_lens_,
                    pi_,
                    cuq_,
                    cukv_,
                    dpa,
                    loc_=loc_,
                    write_runs_=runs_,
                )
            if not compute_topk:
                return cache_, jnp.full((q_.shape[0], 1), -1, jnp.int32)
            if use_kernel:
                fpi_use = (
                    fpi_
                    if fpi_ is not None
                    else _fixed_stride_pages(pi_, cukv_, page_size, pages_per_seq)
                )
                bq = min(_INDEXER_PREFILL_TOKEN_QB, max(1, q_.shape[0]))
                topk = streamindex_topk(
                    q_,
                    w_,
                    cache_,
                    seq_lens_,
                    fpi_use,
                    cuq_,
                    dist_,
                    k=self.index_topk,
                    compression_ratio=1,
                    num_kv_pages_per_block=_INDEXER_PREFILL_TOKEN_BKVP,
                    num_queries_per_block=bq,
                    prefill_only=True,
                )
            else:
                cache3d = cache_.reshape(cache_.shape[0], page_size, idx_dim)
                topk = streamindex_topk_ref(
                    q_,
                    w_,
                    cache3d,
                    seq_lens_,
                    pi_,
                    cuq_,
                    cukv_,
                    dist_,
                    k=self.index_topk,
                    pages_per_seq=pages_per_seq,
                    one_token_per_seq=False,
                )
            return cache_, topk

        idx_cache, topk = jax.shard_map(
            _run, in_specs=in_specs, out_specs=out_specs, check_vma=False
        )(*args)
        if not compute_topk:
            return idx_cache, None
        return idx_cache, topk

    def _resolve_sc_gather_meta(
        self, forward_batch, topk_tokens, md, cache, ql, dpa: str, *, use_tsa: bool
    ):
        """Cache ``prepare_sc_gather_metadata`` per step across shared IndexShare layers."""
        if forward_batch is None or not _SHARE_SPARSE_META:
            return None
        meta_key = (
            id(topk_tokens),
            id(md.seq_lens),
            id(md.page_indices),
            id(md.cu_q_lens),
            id(md.cu_kv_lens),
            int(cache.shape[0]),
            int(ql.shape[0]),
            bool(use_tsa),
        )
        cached_meta = getattr(forward_batch, "_sc_gather_meta_cache", None)
        if cached_meta is not None and cached_meta[0] == meta_key:
            return cached_meta[1]

        dp_sz = self._axis_size(dpa)
        num_cache_pages_local = cache.shape[0] // dp_sz
        page_size = self.page_size
        if use_tsa:
            t_local = (ql.shape[0] // dp_sz) // self._axis_size("tensor")

            def _prep_meta(topk_, sl_, pi_, cuq_, cukv_):
                off = jax.lax.axis_index("tensor") * t_local
                topk_loc = jax.lax.dynamic_slice_in_dim(topk_, off, t_local, axis=0)
                vkvl, phys_idx, tok_end = prepare_sc_gather_metadata(
                    topk_loc,
                    sl_,
                    pi_,
                    cuq_,
                    cukv_,
                    page_size=page_size,
                    total_num_pages=num_cache_pages_local,
                    q_token_offset=off,
                )
                return vkvl[None, :], phys_idx[None, :, :], tok_end.reshape(1, 1)

            meta_specs = (P(dpa, "tensor"), P(dpa, "tensor", None), P(dpa, "tensor"))
        else:

            def _prep_meta(topk_, sl_, pi_, cuq_, cukv_):
                vkvl, phys_idx, tok_end = prepare_sc_gather_metadata(
                    topk_,
                    sl_,
                    pi_,
                    cuq_,
                    cukv_,
                    page_size=page_size,
                    total_num_pages=num_cache_pages_local,
                )
                return vkvl, phys_idx, tok_end.reshape(1)

            meta_specs = (P(dpa), P(dpa, None), P(dpa))

        precomputed_meta = jax.shard_map(
            _prep_meta,
            in_specs=(P(dpa, None), P(dpa), P(dpa), P(dpa), P(dpa)),
            out_specs=meta_specs,
            check_vma=False,
        )(topk_tokens, md.seq_lens, md.page_indices, md.cu_q_lens, md.cu_kv_lens)
        try:
            forward_batch._sc_gather_meta_cache = (meta_key, precomputed_meta)
        except Exception:
            pass
        return precomputed_meta

    def _run_sparse_sc_token_gather(
        self,
        ql,
        qpe,
        kvc,
        kpe,
        cache,
        topk_tokens,
        sm_scale,
        dpa,
        md,
        forward_batch=None,
        *,
        use_tsa: bool = False,
    ):
        """Token-level SparseCore KV gather + double-buffered TensorCore MLA (prefill & decode)."""
        page_size = self.page_size
        kv_lora_rank = self.kv_lora_rank
        sm = float(sm_scale)
        tp_size = self._axis_size("tensor") if use_tsa else 1
        loc, readonly = self._resolve_write_loc(forward_batch, md, kvc.shape[0], dpa)
        precomputed_meta = self._resolve_sc_gather_meta(
            forward_batch, topk_tokens, md, cache, ql, dpa, use_tsa=use_tsa
        )

        cache_spec = P(dpa, *([None] * (cache.ndim - 1)))
        has_loc = (not readonly) and (loc is not None)
        has_meta = precomputed_meta is not None
        in_specs = (
            P(dpa, "tensor", None),  # ql
            P(dpa, "tensor", None),  # qpe
            P(dpa, None),  # kvc
            P(dpa, None),  # kpe
            cache_spec,  # cache
            P(dpa),  # seq_lens
            P(dpa),  # cu_q_lens
            P(dpa),  # cu_kv_lens
            P(dpa),  # page_indices
        )
        args = [ql, qpe, kvc, kpe, cache, md.seq_lens, md.cu_q_lens, md.cu_kv_lens, md.page_indices]
        if has_meta:
            meta_specs = (
                (P(dpa, "tensor"), P(dpa, "tensor", None), P(dpa, "tensor"))
                if use_tsa
                else (P(dpa), P(dpa, None), P(dpa))
            )
            in_specs = in_specs + meta_specs
            args.extend(precomputed_meta)
        else:
            in_specs = in_specs + (P(dpa, None),)
            args.append(topk_tokens)
        if has_loc:
            in_specs = in_specs + (P(dpa),)
            args.append(loc)
        out_specs = (P(dpa, "tensor", None), cache_spec)

        def _run(ql_, qpe_, kvc_, kpe_, cache_, sl_, cuq_, cukv_, pi_, *extra):
            if has_meta:
                vkvl_, phys_idx_, tend_ = extra[0], extra[1], extra[2]
                loc_arg = extra[3] if has_loc else None
                vkvl, phys_idx, tok_end = (
                    (vkvl_[0], phys_idx_[0], tend_[0, 0])
                    if use_tsa
                    else (vkvl_, phys_idx_, tend_[0])
                )
            else:
                topk_ = extra[0]
                loc_arg = extra[1] if has_loc else None
                if use_tsa:
                    t_local = ql_.shape[0] // tp_size
                    off = jax.lax.axis_index("tensor") * t_local
                    topk_loc = jax.lax.dynamic_slice_in_dim(topk_, off, t_local, axis=0)
                    vkvl, phys_idx, tok_end = prepare_sc_gather_metadata(
                        topk_loc,
                        sl_,
                        pi_,
                        cuq_,
                        cukv_,
                        page_size=page_size,
                        total_num_pages=cache_.shape[0],
                        q_token_offset=off,
                    )
                else:
                    vkvl, phys_idx, tok_end = prepare_sc_gather_metadata(
                        topk_,
                        sl_,
                        pi_,
                        cuq_,
                        cukv_,
                        page_size=page_size,
                        total_num_pages=cache_.shape[0],
                    )

            if readonly:
                loc_ = None
            elif loc_arg is not None:
                loc_ = loc_arg
            else:
                loc_ = _spec_token_slots(sl_, cuq_, cukv_, pi_, kvc_.shape[0], page_size)

            if use_tsa:
                ql_in = jax.lax.all_to_all(ql_, "tensor", split_axis=0, concat_axis=1, tiled=True)
                qpe_in = jax.lax.all_to_all(
                    qpe_, "tensor", split_axis=0, concat_axis=1, tiled=True
                )
            else:
                ql_in, qpe_in = ql_, qpe_

            o, cache_new = sparse_mla_sc_token_gather_attention(
                ql_in,
                qpe_in,
                None if readonly else kvc_,
                None if readonly else kpe_,
                cache_,
                loc_,
                vkvl,
                phys_idx,
                tok_end,
                page_size=page_size,
                kv_lora_rank=kv_lora_rank,
                sm_scale=sm,
                vmem_limit_bytes=self.vmem_limit_bytes,
            )
            o = o.astype(ql_.dtype)
            if use_tsa:
                o = jax.lax.all_to_all(o, "tensor", split_axis=1, concat_axis=0, tiled=True)
            return o, cache_new

        return jax.shard_map(_run, in_specs=in_specs, out_specs=out_specs, check_vma=False)(*args)

    def _spec_metadata_as_decode(self, md, num_tokens: int, dpa):
        """Pseudo-decode metadata for a spec batch (rank-local build, P(dpa) out)."""
        page_size = self.page_size
        t_local = num_tokens // self.mesh.shape[dpa]
        in_specs = (P(dpa), P(dpa), P(dpa), P(dpa))
        out_specs = (P(dpa), P(dpa), P(dpa), P(dpa), P(dpa))

        def _run(sl_, cuq_, cukv_, pi_):
            return _spec_pseudo_decode_metadata(sl_, cuq_, cukv_, pi_, t_local, page_size)

        kv_len, cu_q, cu_kv, pi, dist = jax.shard_map(
            _run, in_specs=in_specs, out_specs=out_specs, check_vma=False
        )(md.seq_lens, md.cu_q_lens, md.cu_kv_lens, md.page_indices)
        return type(md)(
            cu_q_lens=cu_q, cu_kv_lens=cu_kv, page_indices=pi, seq_lens=kv_len, distribution=dist
        )

    def _gather_spec_kv(self, cache, dpa, md, num_tokens, rope):
        """Current latent rows at each spec token's slot: (kv_c [T, lkv], k_pe [T, rope])."""
        page_size = self.page_size
        kv_lora_rank = self.kv_lora_rank
        t_local = num_tokens // self.mesh.shape[dpa]
        in_specs = (P(dpa, None, None, None), P(dpa), P(dpa), P(dpa), P(dpa))
        out_specs = (P(dpa, None), P(dpa, None))

        def _run(cache_, sl_, cuq_, cukv_, pi_):
            loc = _spec_token_slots(sl_, cuq_, cukv_, pi_, t_local, page_size)
            row = _gather_cache_rows(cache_, loc, page_size)
            return row[:, :kv_lora_rank], row[:, kv_lora_rank : kv_lora_rank + rope]

        return jax.shard_map(_run, in_specs=in_specs, out_specs=out_specs, check_vma=False)(
            cache, md.seq_lens, md.cu_q_lens, md.cu_kv_lens, md.page_indices
        )

    def _prewrite_spec_kv(self, kvc, kpe, cache, dpa, md):
        """Write every spec token's latent KV row to its slot before attention.

        The decode kernel writes only the token it attends for; token t must
        already see tokens < t of the same request, so land all rows first (the
        kernel then rewrites its own row with identical bytes).
        """
        page_size = self.page_size
        kv_lora_rank = self.kv_lora_rank
        in_specs = (
            P(dpa, None),
            P(dpa, None),
            P(dpa, None, None, None),
            P(dpa),
            P(dpa),
            P(dpa),
            P(dpa),
        )
        out_specs = P(dpa, None, None, None)

        def _run(kvc_, kpe_, cache_, sl_, cuq_, cukv_, pi_):
            t = kvc_.shape[0]
            rope = kpe_.shape[-1]
            loc = _spec_token_slots(sl_, cuq_, cukv_, pi_, t, page_size)
            row = jnp.zeros((t, cache_.shape[3]), cache_.dtype)
            row = row.at[:, :kv_lora_rank].set(kvc_.astype(cache_.dtype))
            row = row.at[:, kv_lora_rank : kv_lora_rank + rope].set(
                kpe_.reshape(t, rope).astype(cache_.dtype)
            )
            return paged_write_back(cache_, row, loc, page_size=page_size, small_rows_scatter=True)

        return jax.shard_map(_run, in_specs=in_specs, out_specs=out_specs, check_vma=False)(
            kvc, kpe, cache, md.seq_lens, md.cu_q_lens, md.cu_kv_lens, md.page_indices
        )

    def _run_spec_as_decode(
        self,
        q,
        q_rope,
        new_kv_c,
        new_k_pe,
        kv_cache,
        idx_cache,
        q_idx,
        k_idx,
        idx_weights,
        is_full,
        dsa_topk_in,
        dsa_topk_pages_in,
        dsa_topk_reuse,
        sm_scale,
        dpa,
        md,
        forward_batch=None,
    ):
        """W7: TARGET_VERIFY / DRAFT_EXTEND through the decode path (see _SPEC_AS_DECODE)."""
        num_tokens = q.shape[0]
        pmd = self._spec_metadata_as_decode(md, num_tokens, dpa)
        readonly = bool(getattr(forward_batch, "spec_kvshare_readonly", False))
        if readonly:
            # KVShare: no new KV for draft steps >= 1. The page-level kernel always
            # rewrites its own row, so hand it the row currently in the cache
            # (step 0's) -- an idempotent write. No pre-write, no indexer-key write.
            new_kv_c, new_k_pe = self._gather_spec_kv(
                kv_cache, dpa, md, num_tokens, new_k_pe.shape[-1]
            )
        else:
            kv_cache = self._prewrite_spec_kv(new_kv_c, new_k_pe, kv_cache, dpa, md)
        # IndexShare on the draft side threads page-topk only; either form counts as reuse.
        reuse = (
            is_full
            and dsa_topk_reuse
            and (dsa_topk_in is not None or dsa_topk_pages_in is not None)
        )
        # Indexer: one vectorised page-topk over the request's T query rows on the
        # ORIGINAL metadata (the prefill-form path; k_pages = index_topk/page_size),
        # not T one-query decode passes -- the ref decode loop cost ~9 ms/step at
        # T=4 (dpa40nap). Only the query block shrinks (512 -> _SPEC_INDEXER_QB).
        draft_group = _spec_draft_group(forward_batch, num_tokens)
        if readonly and reuse:
            topk_pages = None
        else:
            idx_cache, topk_pages = self._maybe_index_prefill_pages(
                is_full,
                q_idx,
                k_idx,
                idx_weights,
                idx_cache,
                dpa,
                md,
                compute_pages=not reuse,
                num_queries_per_block=_SPEC_INDEXER_QB,
                q_group=draft_group,
            )
        topk = None
        if not is_full or reuse:
            assert (
                dsa_topk_in is not None or dsa_topk_pages_in is not None
            ), "shared layer requires dsa_topk_in / dsa_topk_pages_in from a preceding full layer"
            topk_use = dsa_topk_in
            topk_pages_use = dsa_topk_pages_in
        else:
            topk_use = None
            topk_pages_use = topk_pages
        if topk_use is None:
            topk_use = _placeholder_topk_like(topk_pages_use)
        is_verify = forward_batch.forward_mode.is_target_verify()
        page_share_group = _SPEC_VERIFY_PAGE_SHARE if is_verify else 1
        group_queries = False
        if _use_verify_qgroup(is_verify, draft_group, num_tokens):
            page_share_group = draft_group
            group_queries = True
        o, kv_cache = self._run_sparse(
            q,
            q_rope,
            new_kv_c,
            new_k_pe,
            kv_cache,
            topk_use,
            topk_pages_use,
            sm_scale,
            dpa,
            pmd,
            page_share_group=page_share_group,
            group_queries=group_queries,
        )
        return o, DSAFusedCache(
            kv=kv_cache,
            idx=idx_cache,
            topk=topk if (is_full and not reuse) else None,
            topk_pages=topk_pages if (is_full and not reuse) else None,
        )

    def _run_sparse_prefill(
        self, ql, qpe, kvc, kpe, cache, topk_pages, sm_scale, dpa, md, forward_batch
    ):
        """Fused sparse-MLA prefill: self-write the current chunk's latent into the
        paged fused cache, then attend only the page-topk pages.

        Packed-ragged: threads the same ragged metadata the dense/indexer paths use
        (``seq_lens``/``cu_q_lens``/``cu_kv_lens``/``page_indices``) so a batch of
        multiple requests (``max_running>1``) prefills in one call. With a single
        request this reduces to the previous single-shot behaviour. Returns
        ``(o_latent, updated_cache)``.
        """
        positions = forward_batch.positions.astype(jnp.int32)
        page_size = self.page_size
        kv_lora_rank = self.kv_lora_rank
        sm = float(sm_scale)
        # Speculative verify / draft-extend batches carry no per-token
        # out_cache_loc: the scheduler hands the 2 x draft_token_num
        # allocation-extension list (-1 padded, schedule_batch spec decode), and
        # the dense MLA / FA kernels never read it -- they place query token i
        # of sequence s at kv index seq_lens[s] - q_len[s] + i. Derive the
        # self-write slots the same way from the ragged metadata (rank-local,
        # inside the shard_map) so both paths write the same cells.
        mode = forward_batch.forward_mode
        derive_loc = mode.is_target_verify() or mode.is_draft_extend()
        # KVShare (GLM-5.2 MTP): draft steps >= 1 must not add their own KV to the
        # cache -- they attend the step-0 selection over step-0's KV. A loc of -1
        # makes paged_write_back drop every row (the attend is unchanged).
        readonly = bool(getattr(forward_batch, "spec_kvshare_readonly", False))
        if readonly or derive_loc:
            loc = None  # built rank-locally inside the shard_map (see _run)
        else:
            loc = forward_batch.out_cache_loc.astype(jnp.int32)
            if loc.shape[0] != ql.shape[0]:
                raise ValueError(
                    "sparse prefill self-write: out_cache_loc has "
                    f"{loc.shape[0]} entries for {ql.shape[0]} tokens ({mode.name})"
                )

        in_specs = (
            P(dpa, "tensor", None),  # ql   [T, H, kv_lora_rank]
            P(dpa, "tensor", None),  # qpe  [T, H, rope]
            P(dpa, None),  # kvc  [T, kv_lora_rank]
            P(dpa, None),  # kpe  [T, rope]
            P(dpa, None, None, None),  # cache
            P(dpa, None),  # topk_pages [T, K]
            P(dpa),  # positions [T]
            P(dpa),  # seq_lens [S]
            P(dpa),  # cu_q_lens [S+1]
            P(dpa),  # cu_kv_lens [S+1]
            P(dpa),  # page_indices [total_pages]
        )
        args = [
            ql,
            qpe,
            kvc,
            kpe,
            cache,
            topk_pages,
            positions,
            md.seq_lens,
            md.cu_q_lens,
            md.cu_kv_lens,
            md.page_indices,
        ]
        if loc is not None:
            in_specs = in_specs + (P(dpa),)  # loc [T]
            args.append(loc)
        out_specs = (P(dpa, "tensor", None), P(dpa, None, None, None))

        def _run(ql_, qpe_, kvc_, kpe_, cache_, tp_, pos_, sl_, cuq_, cukv_, pi_, *rest):
            if rest:
                loc_ = rest[0]
            elif readonly:
                # KVShare read-only draft step: all rows dropped by paged_write_back.
                loc_ = jnp.full((ql_.shape[0],), -1, jnp.int32)
            else:
                loc_ = _spec_token_slots(sl_, cuq_, cukv_, pi_, ql_.shape[0], page_size)
            if _PREFILL_QBLOCK:
                o, cache_new = prefill_write_and_attend_ragged_qblock(
                    ql_,
                    qpe_,
                    kvc_,
                    kpe_,
                    cache_,
                    tp_,
                    pos_,
                    loc_,
                    sl_,
                    cuq_,
                    cukv_,
                    pi_,
                    kv_lora_rank=kv_lora_rank,
                    page_size=page_size,
                    sm_scale=sm,
                    query_block=_PREFILL_QBLOCK_QB,
                )
            else:
                o, cache_new = prefill_write_and_attend_ragged(
                    ql_,
                    qpe_,
                    kvc_,
                    kpe_,
                    cache_,
                    tp_,
                    pos_,
                    loc_,
                    sl_,
                    cuq_,
                    cukv_,
                    pi_,
                    kv_lora_rank=kv_lora_rank,
                    page_size=page_size,
                    sm_scale=sm,
                )
            return o.astype(ql_.dtype), cache_new

        return jax.shard_map(_run, in_specs=in_specs, out_specs=out_specs, check_vma=False)(*args)

    def _run_sparse_prefill_tsa(
        self, ql, qpe, kvc, kpe, cache, topk_pages, sm_scale, dpa, md, forward_batch
    ):
        """Token-sharded-attention sparse prefill (same call contract as
        :meth:`_run_sparse_prefill`).

        Inside the shard_map an ``all_to_all`` reshards the queries from
        head-TP ([T, H/tp] per device) to token-sharded ([T/tp, H] per device),
        each device attends only its contiguous token slice — whose page union
        is ~2.7x denser than a head-TP query block's — and a second
        ``all_to_all`` reshards the output back to head-TP for the unchanged
        w_uv/o_proj epilogue. The write side keeps the replicated full-chunk
        behaviour, so every device's cache copy stays complete. Projections,
        weights and the decode path are untouched."""
        positions = forward_batch.positions.astype(jnp.int32)
        page_size = self.page_size
        kv_lora_rank = self.kv_lora_rank
        sm = float(sm_scale)
        tp_size = self.mesh.shape["tensor"]
        # Same write contract as _run_sparse_prefill: speculative verify /
        # draft-extend batches derive their self-write slots from the ragged
        # metadata (out_cache_loc is the 2 x draft_token_num allocation list,
        # not per token), and KVShare read-only draft steps write nothing.
        mode = forward_batch.forward_mode
        derive_loc = mode.is_target_verify() or mode.is_draft_extend()
        readonly = bool(getattr(forward_batch, "spec_kvshare_readonly", False))
        if readonly or derive_loc:
            loc = None  # built rank-locally inside the shard_map (see _run)
        else:
            loc = forward_batch.out_cache_loc.astype(jnp.int32)
            if loc.shape[0] != ql.shape[0]:
                raise ValueError(
                    "TSA sparse prefill self-write: out_cache_loc has "
                    f"{loc.shape[0]} entries for {ql.shape[0]} tokens ({mode.name})"
                )

        in_specs = (
            P(dpa, "tensor", None),  # ql   [T, H, kv_lora_rank]
            P(dpa, "tensor", None),  # qpe  [T, H, rope]
            P(dpa, None),  # kvc  [T, kv_lora_rank]
            P(dpa, None),  # kpe  [T, rope]
            P(dpa, None, None, None),  # cache
            P(dpa, None),  # topk_pages [T, K]
            P(dpa),  # positions [T]
            P(dpa),  # seq_lens [S]
            P(dpa),  # cu_q_lens [S+1]
            P(dpa),  # cu_kv_lens [S+1]
            P(dpa),  # page_indices [total_pages]
        )
        args = [
            ql,
            qpe,
            kvc,
            kpe,
            cache,
            topk_pages,
            positions,
            md.seq_lens,
            md.cu_q_lens,
            md.cu_kv_lens,
            md.page_indices,
        ]
        if loc is not None:
            in_specs = in_specs + (P(dpa),)  # loc [T]
            args.append(loc)
        out_specs = (P(dpa, "tensor", None), P(dpa, None, None, None))

        def _run(ql_, qpe_, kvc_, kpe_, cache_, tp_, pos_, sl_, cuq_, cukv_, pi_, *rest):
            if rest:
                loc_ = rest[0]
            elif readonly:
                # KVShare read-only draft step: all rows dropped by paged_write_back.
                loc_ = jnp.full((ql_.shape[0],), -1, jnp.int32)
            else:
                loc_ = _spec_token_slots(sl_, cuq_, cukv_, pi_, ql_.shape[0], page_size)
            t_local = ql_.shape[0] // tp_size
            # head-TP -> token-sharded: [T, H/tp, D] -> [T/tp, H, D]; ranks hold
            # contiguous token slices in rank order, heads concat in rank order
            # (matching the contiguous head-block sharding of q_b_proj).
            ql_t = jax.lax.all_to_all(ql_, "tensor", split_axis=0, concat_axis=1, tiled=True)
            qpe_t = jax.lax.all_to_all(qpe_, "tensor", split_axis=0, concat_axis=1, tiled=True)
            off = jax.lax.axis_index("tensor") * t_local
            tp_loc = jax.lax.dynamic_slice_in_dim(tp_, off, t_local, axis=0)
            pos_loc = jax.lax.dynamic_slice_in_dim(pos_, off, t_local, axis=0)
            o_t, cache_new = prefill_write_and_attend_ragged_qblock_tsa(
                ql_t,
                qpe_t,
                kvc_,
                kpe_,
                cache_,
                tp_loc,
                pos_loc,
                loc_,
                sl_,
                cuq_,
                cukv_,
                pi_,
                kv_lora_rank=kv_lora_rank,
                page_size=page_size,
                sm_scale=sm,
                query_block=_TSA_PREFILL_QB,
                q_token_offset=off,
            )
            # token-sharded -> head-TP: [T/tp, H, Dv] -> [T, H/tp, Dv]
            o = jax.lax.all_to_all(
                o_t.astype(ql_.dtype), "tensor", split_axis=1, concat_axis=0, tiled=True
            )
            return o, cache_new

        return jax.shard_map(_run, in_specs=in_specs, out_specs=out_specs, check_vma=False)(*args)

    def _run_dense(self, ql, qpe, kvc, kpe, cache, sm_scale, layer, dpa, md):
        in_specs = (
            P(dpa, "tensor", None),
            P(dpa, "tensor", None),
            P(dpa, None),
            P(dpa, None),
            P(dpa, None, None, None),
            P(dpa),
            P(dpa),
            P(dpa),
            P(dpa),
            P(dpa),
        )
        out_specs = (P(dpa, "tensor", None), P(dpa, None, None, None))
        sw = layer.sliding_window_size if layer is not None else None
        sc = layer.logit_cap if layer is not None else None

        def _run(ql_, qpe_, kvc_, kpe_, cache_, seq_lens_, pi_, cuq_, cukv_, dist_):
            return mla_ragged_paged_attention(
                ql_,
                qpe_,
                kvc_,
                kpe_,
                cache_,
                seq_lens_,
                pi_,
                cuq_,
                cukv_,
                dist_,
                sm_scale=sm_scale,
                sliding_window=sw,
                soft_cap=sc,
                num_kv_pages_per_block=self.num_kv_pages_per_block,
                num_queries_per_block=self.num_queries_per_block,
                decode_batch_size=self.decode_batch_size,
                vmem_limit_bytes=self.vmem_limit_bytes,
            )

        return jax.shard_map(_run, in_specs=in_specs, out_specs=out_specs, check_vma=False)(
            ql,
            qpe,
            kvc,
            kpe,
            cache,
            md.seq_lens,
            md.page_indices,
            md.cu_q_lens,
            md.cu_kv_lens,
            md.distribution,
        )


def _spec_token_slots(
    seq_lens: jax.Array,
    cu_q_lens: jax.Array,
    cu_kv_lens: jax.Array,
    page_indices: jax.Array,
    num_tokens: int,
    page_size: int,
) -> jax.Array:
    """Per-token KV slot for a verify / draft-extend batch, from ragged metadata.

    Rank-local (call inside the shard_map). Query token ``i`` of sequence ``s``
    lands at kv index ``seq_lens[s] - q_len[s] + i`` -- the placement the dense
    MLA v2 / FA kernels use -- inside the packed page table (sequence ``s``'s
    pages start at ``cu_kv_lens[s] // page_size``). Tokens past
    ``cu_q_lens[-1]`` (bucket padding) and tokens of empty sequences get -1,
    which the self-write drops.
    """
    num_seqs = seq_lens.shape[0]
    tok = jnp.arange(num_tokens, dtype=jnp.int32)
    seg = jnp.searchsorted(cu_q_lens, tok, side="right").astype(jnp.int32) - 1
    seg_c = jnp.clip(seg, 0, num_seqs - 1)
    q_start = cu_q_lens[seg_c]
    q_len = cu_q_lens[seg_c + 1] - q_start
    kv_pos = seq_lens[seg_c] - q_len + (tok - q_start)
    page_slot = cu_kv_lens[seg_c] // page_size + kv_pos // page_size
    page_slot = jnp.clip(page_slot, 0, page_indices.shape[0] - 1)
    slot = page_indices[page_slot] * page_size + kv_pos % page_size
    valid = (
        (tok < cu_q_lens[num_seqs])
        & (seg >= 0)
        & (seg < num_seqs)
        & (seq_lens[seg_c] > 0)
        & (q_len > 0)
        & (kv_pos >= 0)
    )
    return jnp.where(valid, slot, -1).astype(jnp.int32)


def _spec_pseudo_decode_metadata(
    seq_lens: jax.Array,
    cu_q_lens: jax.Array,
    cu_kv_lens: jax.Array,
    page_indices: jax.Array,
    num_tokens: int,
    page_size: int,
):
    """View every spec token as its own one-query decode sequence (rank-local).

    Token ``i`` (origin sequence ``s``, query offset ``t``) becomes pseudo-sequence
    ``i`` with ``kv_len = seq_lens[s] - q_len[s] + t + 1`` (its own slot + 1, so
    the decode causal bound ``pos < kv_len`` equals the prefill bound
    ``pos <= abs_q``) and ``cu_q = arange``.

    Page table: a stride view, not a copy. The page-level decode kernel locates a
    sequence's pages as ``page_indices[cu_kv_lens[seq] // page_size + local]`` and
    never assumes the segments are disjoint, so every pseudo-sequence simply
    points at its origin sequence's segment: ``cu_kv[i] = cu_kv_lens[s]`` and
    ``page_indices`` is passed through unchanged. (The previous per-token copy of
    the full ``pages_per_seq`` window was a ``[T, W]`` gather per layer: 256 x 1056
    int32 at cc64, ~40 ms of a 168 ms verify step.) Padding tokens and empty
    sequences get ``kv_len 0`` and point at segment 0.
    Returns ``(kv_len, cu_q_lens, cu_kv_lens, page_indices, distribution)``.
    """
    num_seqs = seq_lens.shape[0]
    tok = jnp.arange(num_tokens, dtype=jnp.int32)
    seg = jnp.searchsorted(cu_q_lens, tok, side="right").astype(jnp.int32) - 1
    seg_c = jnp.clip(seg, 0, num_seqs - 1)
    q_start = cu_q_lens[seg_c]
    q_len = cu_q_lens[seg_c + 1] - q_start
    valid = (
        (tok < cu_q_lens[num_seqs])
        & (seg >= 0)
        & (seg < num_seqs)
        & (seq_lens[seg_c] > 0)
        & (q_len > 0)
    )
    kv_len = jnp.where(valid, seq_lens[seg_c] - q_len + (tok - q_start) + 1, 0).astype(jnp.int32)
    cu_kv = jnp.where(valid, cu_kv_lens[seg_c], 0).astype(jnp.int32)
    cu_kv = jnp.concatenate([cu_kv, cu_kv[-1:]])  # [T + 1]: the kernel indexes cu_kv[seq_id] only
    cu_q = jnp.arange(num_tokens + 1, dtype=jnp.int32)
    n_valid = valid.sum().astype(jnp.int32)
    dist = jnp.stack([n_valid, n_valid, n_valid]).astype(jnp.int32)
    return kv_len, cu_q, cu_kv, page_indices.astype(jnp.int32), dist


def _gather_cache_rows(cache: jax.Array, loc: jax.Array, page_size: int) -> jax.Array:
    """Rows ``cache[loc[t]]`` of a ``[P, ps//pk, pk, D]`` paged cache; loc < 0 -> zeros."""
    pk = cache.shape[2]
    safe = jnp.maximum(loc, 0)
    page = safe // page_size
    off = safe % page_size
    rows = cache[page, off // pk, off % pk]
    return jnp.where((loc >= 0)[:, None], rows, jnp.zeros_like(rows))


def _tsa_eligible(num_tokens_global: int, dp_size: int, tp_size: int) -> bool:
    """TSA prefill needs the per-rank (after DP sharding) token count divisible by tp so the
    all_to_all tiles evenly; checking the global count is wrong (DP=2, tp=2, T=6 passes
    globally but each rank holds 3 tokens). Shapes are static at trace time."""
    if tp_size <= 1 or dp_size <= 0:
        return False
    return (num_tokens_global // dp_size) % tp_size == 0


def _spec_draft_group(forward_batch, num_tokens: int) -> int | None:
    """Draft tokens per request (G) on a decode-form TARGET_VERIFY batch whose
    token count is a whole number of requests; ``None`` otherwise."""
    if not forward_batch.forward_mode.is_target_verify():
        return None
    dtn = getattr(getattr(forward_batch, "spec_info", None), "draft_token_num", None)
    if dtn and int(dtn) > 1 and num_tokens % int(dtn) == 0:
        return int(dtn)
    return None


def _prefill_page_topk(
    q_,
    w_,
    cache3d,
    seq_lens_,
    pi_,
    cuq_,
    cukv_,
    dist_,
    *,
    k_pages: int,
    pages_per_seq: int,
    num_queries_per_block,
    q_group,
    kernel_cache_shape: tuple[int, ...] | None = None,
    precomputed_fixed_pi: jax.Array | None = None,
):
    """Per-query causal page-topk over ``cache3d`` [P, page_size, D] for one
    shard of a prefill-form batch; ``i32[T, k_pages]`` (-1 padded).
    ``kernel_cache_shape`` is the paged 4-D cache shape the Pallas kernel takes.

    Path order: batched grouped XLA op (opt-in, verify batches only) ->
    per-sequence Pallas kernel (``DSA_INDEXER_KERNEL_PREFILL``) -> loop ref.
    The page budget may exceed the (batch-sized) page table width; top_k needs
    k <= pages_per_seq. Clamp and right-pad back to the [T, k_pages] contract.
    """
    page_size = cache3d.shape[1]
    k_eff = min(k_pages, pages_per_seq)
    grouped = (
        q_group is not None
        and _IDX_VERIFY_BATCHED
        and seq_lens_.shape[0] >= _IDX_VERIFY_BATCHED_MIN_BS
        and pages_per_seq * page_size <= _IDX_VERIFY_BATCHED_MAX_KV
    )
    if grouped:
        topk_pages = streamindex_page_topk_ref_grouped(
            q_,
            w_,
            cache3d,
            seq_lens_,
            pi_,
            cuq_,
            cukv_,
            k_pages=k_eff,
            pages_per_seq=pages_per_seq,
            q_group=int(q_group),
        )
    elif _INDEXER_KERNEL_PREFILL:
        # dist_[2] == number of real (seq_len > 0) sequences in this
        # EXTEND batch: mla_backend builds distribution = [0, 0, N] for
        # ForwardMode.EXTEND (decode runs as a separate forward), so the
        # kernel's per-seq grid over [0, N) matches the ref's masked
        # full-batch loop exactly; padded seqs stay -1 on both paths.
        assert kernel_cache_shape is not None, "kernel path needs the paged 4-D cache shape"
        fpi_use = (
            precomputed_fixed_pi
            if precomputed_fixed_pi is not None
            else _fixed_stride_pages(pi_, cukv_, page_size, pages_per_seq)
        )
        topk_pages = streamindex_page_topk(
            q_,
            w_,
            cache3d.reshape(kernel_cache_shape),
            seq_lens_,
            fpi_use,
            cuq_,
            dist_[2],
            k_pages=k_eff,
            **(
                {}
                if num_queries_per_block is None
                else {"num_queries_per_block": num_queries_per_block}
            ),
        )
    else:
        topk_pages = streamindex_page_topk_ref(
            q_,
            w_,
            cache3d,
            seq_lens_,
            pi_,
            cuq_,
            cukv_,
            dist_,
            k_pages=k_eff,
            pages_per_seq=pages_per_seq,
            one_token_per_seq=False,  # prefill: T>1 tokens/seq, per-query causal
        )
    if k_eff < k_pages:
        topk_pages = _pad_topk_pages(topk_pages, k_pages)
    return topk_pages


def _pad_topk_pages(topk_pages: jax.Array, width: int) -> jax.Array:
    """Right-pad a ``[T, k]`` page-topk with -1 to ``width`` columns (no-op if wide enough)."""
    k = topk_pages.shape[1]
    if k >= width:
        return topk_pages
    return jnp.pad(topk_pages, ((0, 0), (0, width - k)), constant_values=-1)


def _placeholder_topk_like(topk_pages: jax.Array) -> jax.Array:
    """``[T, 1]`` all -1 token-topk placeholder in ``topk_pages``' placement.

    ``_run_sparse`` shard_maps the token topk with ``P(dpa, None)``; a fresh
    ``jnp.full`` inside the JIT is replicated on the explicit mesh and fails the
    in_specs check, so derive the placeholder from the data-sharded page topk.
    """
    return jnp.full_like(topk_pages[:, :1], -1, dtype=jnp.int32)


def _fixed_stride_pages(
    page_indices: jax.Array,
    cu_kv_lens: jax.Array,
    page_size: int,
    pages_per_seq: int,
) -> jax.Array:
    """Repack the packed page table into the kernel's fixed-stride layout.

    sglang packs seq i's pages starting at ``cu_kv_lens[i] // page_size``
    (cu_kv_lens is page-aligned by construction); the streamindex kernel
    indexes ``page_indices[seq_id * pages_per_seq + page_id]``. The two
    coincide only when every sequence occupies exactly ``pages_per_seq``
    slots (e.g. single-seq decode), so gather-repack here. Tail entries
    beyond seq i's actual pages may alias a later sequence's pages — same
    as the reference's ``dynamic_slice`` over the packed table — which is
    harmless because both mask scores past ``kv_len``.
    """
    starts = cu_kv_lens[:-1] // page_size
    gidx = starts[:, None] + jnp.arange(pages_per_seq)[None, :]
    gidx = jnp.minimum(gidx, page_indices.shape[0] - 1)
    return page_indices[gidx].reshape(-1)


def _scatter_paged(
    cache3d: jax.Array,
    new_tokens: jax.Array,
    seq_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    cu_kv_lens: jax.Array,
    pages_per_seq: int,
) -> jax.Array:
    """Write new_tokens[t] into cache at (page, offset) for each seq's tail slots.

    Jit-compatible reference for the paged cache write that the Pallas kernel
    does via input_output_aliases. For seq i with q tokens cu_q_lens[i]..[i+1),
    token j lands at absolute position seq_lens[i] - (q_end - q_start) + j.
    """
    page_size = cache3d.shape[1]
    T = new_tokens.shape[0]
    S = seq_lens.shape[0]

    t = jnp.arange(T)
    seq_id = jnp.searchsorted(cu_q_lens[1:], t, side="right")
    seq_id = jnp.clip(seq_id, 0, S - 1)
    q_start = cu_q_lens[seq_id]
    q_end = cu_q_lens[seq_id + 1]
    kv_len = seq_lens[seq_id]
    abs_pos = jnp.maximum(kv_len - (q_end - q_start) + (t - q_start), 0)
    valid = (t >= q_start) & (t < q_end) & (kv_len > 0)

    page_local = abs_pos // page_size
    offset = abs_pos % page_size
    page = page_indices[cu_kv_lens[seq_id] // page_size + page_local]

    # Padding rows must land on the reserved page: the allocator hands out
    # local pages 1..pages_per_rank and keeps page 0 (reads through it are
    # masked past kv_len), while the LAST page is allocatable — near-full
    # pools would otherwise get offset 0 of a live page's keys clobbered.
    sentinel = 0
    safe_page = jnp.where(valid, page, sentinel)
    safe_off = jnp.where(valid, offset, 0)
    return cache3d.at[safe_page, safe_off].set(new_tokens.astype(cache3d.dtype))
