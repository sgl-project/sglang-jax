# Vendored from vllm-project/tpu-inference @ 0641d9b (Apache-2.0)
# tpu_inference/kernels/experimental/deepseek_v4/indexer/streamindex_topk.py
# Local modification: `load_bkv` gains a static dtype branch so the same
# kernel serves both the DSv4 packed-FP8 cache format (uint8 records with
# inline e8m0 scales) and an unquantized bf16 cache (scale factor elided).
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""TPU-Friendly StreamIndex Top-K kernel."""

import enum
import functools
import os

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sgl_jax.srt.utils.jax_utils import is_tpu_runtime

Enum = enum.Enum
DEFAULT_VMEM_LIMIT_BYTES = 100 * 1024 * 1024


def cdiv(a, b):
    assert b != 0
    return (a + b - 1) // b


def align_to(x, a):
    return cdiv(x, a) * a


def get_dtype_bitwidth(dtype):
    return jax.dtypes.itemsize_bits(dtype)


def get_dtype_packing(dtype):
    bits = get_dtype_bitwidth(dtype)
    return 32 // bits


class MlaCase(Enum):
    """Represents the different cases for MLA.

    - DECODE: Sequences are in decode-only mode (q_len = 1).
    - PREFILL: Sequences are in prefill-only mode (q_len > 1, static).
    - MIXED: Sequences can be a mix of prefill and decode (q_len > 1, dynamic).
    """

    DECODE = 0
    PREFILL = 1
    MIXED = 2

    @property
    def symbol(self):
        return {
            MlaCase.DECODE: "d",
            MlaCase.PREFILL: "p",
            MlaCase.MIXED: "m",
        }[self]


def _scores_kernel(
    # Prefetch
    seq_lens_ref,  # [max_num_seqs]
    page_indices_ref,  # [num_page_indices]
    cu_q_lens_ref,  # [max_num_seqs + 1]
    cu_kv_pages_ref,  # [max_num_seqs + 1]
    start_end_seq_idx_ref,  # [2] (start_seq_idx, end_seq_idx)
    sem_ids_ref,  # [3] (bq_sem_idx, bkv_sem_idx, bo_sem_idx)
    bo_sz_ref,  # [2] row count of each output buffer's in-flight DMA (-1 = none)
    # Input
    q_hbm_ref,  # [max_num_tokens, num_q_heads, head_dim]
    indexer_weights_hbm_ref,  # [max_num_tokens, num_q_heads]
    cache_kv_hbm_ref,  # [total_num_pages, page_size_per_kv_packing, kv_packing, lkv_dim]
    *rest_refs,
    compression_ratio: int,
    static_q_len: int,
    bkv_p: int,
    bq_sz: int,
    seq_batch_size: int,
    pages_per_seq: int,
    page_pool_size: int | None = None,
    num_bkv_max: int | None = None,
    has_scores_in: bool = True,
    skip_causal_mask: bool = False,
    fast_token_scores: bool = False,
):
    if has_scores_in:
        (
            scores_in_hbm_ref,
            scores_hbm_ref,
            bkv_x2_ref,
            bq_x2_ref,
            bq_weights_x2_ref,
            scores_block_x2_ref,
            sems,
        ) = rest_refs[:7]
        sub_scores_ref = rest_refs[7] if len(rest_refs) > 7 else None
        del scores_in_hbm_ref
    else:
        (
            scores_hbm_ref,
            bkv_x2_ref,
            bq_x2_ref,
            bq_weights_x2_ref,
            scores_block_x2_ref,
            sems,
        ) = rest_refs[:6]
        sub_scores_ref = rest_refs[6] if len(rest_refs) > 6 else None
    _, num_q_heads, head_dim = q_hbm_ref.shape
    lkv_dim = cache_kv_hbm_ref.shape[-1]

    total_num_pages, page_size_per_kv_packing, kv_packing, _ = cache_kv_hbm_ref.shape

    num_page_indices = page_indices_ref.shape[0]

    # Validate against the KV dtype.
    kv_dtype = cache_kv_hbm_ref.dtype
    assert get_dtype_packing(kv_dtype) == kv_packing
    assert head_dim % 128 == 0

    bkv_sz_per_kv_packing = bkv_p * page_size_per_kv_packing
    bkv_sz = bkv_sz_per_kv_packing * kv_packing
    num_sublanes_bkv = bkv_sz // 128

    start_seq_idx = start_end_seq_idx_ref[0]
    end_seq_idx = start_end_seq_idx_ref[1]
    batch_start_seq_idx = start_seq_idx + pl.program_id(0) * seq_batch_size
    batch_end_seq_idx = batch_start_seq_idx + seq_batch_size - 1

    q_lens = []
    kv_lens = []
    seq_lens = []
    for batch_idx in range(seq_batch_size):
        q_start = cu_q_lens_ref[batch_start_seq_idx + batch_idx]
        q_end = cu_q_lens_ref[batch_start_seq_idx + batch_idx + 1]
        q_len = q_end - q_start
        q_lens.append(q_len)
        seq_len = seq_lens_ref[batch_start_seq_idx + batch_idx]
        seq_lens.append(seq_len)
        kv_len = seq_len // compression_ratio
        kv_lens.append(kv_len)

    def wait_send_scores(bo_sem_idx):
        # Wait for the output buffer's previous DMA (if any) before reusing it.
        old_sz = bo_sz_ref[bo_sem_idx]

        @pl.when(old_sz >= 0)
        def _():
            dst = scores_block_x2_ref.at[bo_sem_idx, pl.ds(0, seq_batch_size * old_sz)]
            _async_copy(dst, dst, sems.at[2, bo_sem_idx, 0], wait=True)

    def start_send_scores(bo_sem_idx, sz, token_start, bkv_idx):
        # All sequences in the batch have the same sz. Issue a single DMA for the
        # entire batch.
        bo_sz_ref[bo_sem_idx] = sz
        sublane_start = bkv_idx * num_sublanes_bkv
        _async_copy(
            scores_block_x2_ref.at[bo_sem_idx, pl.ds(0, seq_batch_size * sz)],
            scores_hbm_ref.at[
                pl.ds(token_start, seq_batch_size * sz),
                pl.ds(sublane_start, num_sublanes_bkv),
            ],
            sems.at[2, bo_sem_idx, 0],
            wait=False,
        )

    def start_send_page_scores(bo_sem_idx, sz, token_start):
        # Page mode: one DMA per bq block covering ALL page columns (the
        # accumulator already holds the max over every bkv block).
        bo_sz_ref[bo_sem_idx] = sz
        num_page_sublanes = scores_hbm_ref.shape[1]
        _async_copy(
            scores_block_x2_ref.at[bo_sem_idx, pl.ds(0, seq_batch_size * sz)],
            scores_hbm_ref.at[
                pl.ds(token_start, seq_batch_size * sz),
                pl.ds(0, num_page_sublanes),
            ],
            sems.at[2, bo_sem_idx, 0],
            wait=False,
        )

    def _async_copy(src, dst, sem, wait):
        cp = pltpu.make_async_copy(src, dst, sem)
        if wait:
            cp.wait()
        else:
            cp.start()

    def _fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx, *, wait=False):
        reshaped_cache_hbm_ref = cache_kv_hbm_ref.reshape(
            total_num_pages * page_size_per_kv_packing,
            kv_packing,
            lkv_dim,
        )
        max_hbm_pages = reshaped_cache_hbm_ref.shape[0]

        for batch_idx in range(seq_batch_size):
            sem = sems.at[0, bkv_sem_idx, batch_idx]
            bkv_vmem_ref = bkv_x2_ref.at[bkv_sem_idx, batch_idx]

            kv_p_start = bkv_idx * bkv_p
            page_indices_offset = cu_kv_pages_ref[seq_idx + batch_idx] + kv_p_start

            if not wait:

                def _start_fetch_page(
                    i,
                    carry,
                    page_indices_offset=page_indices_offset,
                    bkv_vmem_ref=bkv_vmem_ref,
                    sem=sem,
                ):
                    page_idx = jnp.minimum(page_indices_offset + i, num_page_indices - 1)
                    safe_page_offset = jnp.minimum(
                        page_indices_ref[page_idx] * page_size_per_kv_packing,
                        jnp.maximum(0, max_hbm_pages - page_size_per_kv_packing),
                    )
                    _async_copy(
                        reshaped_cache_hbm_ref.at[
                            pl.ds(safe_page_offset, page_size_per_kv_packing)
                        ],
                        bkv_vmem_ref.at[
                            pl.ds(i * page_size_per_kv_packing, page_size_per_kv_packing)
                        ],
                        sem,
                        wait=False,
                    )
                    return carry

                if bkv_p > 64:
                    # Large page blocks (page mode, bkv_p=128): only fetch pages
                    # up to this sequence's actual kv_len instead of over-fetching
                    # all 128 pages on partial blocks.
                    seq_kv_len = seq_lens_ref[seq_idx + batch_idx] // compression_ratio
                    page_tok_span = page_size_per_kv_packing * kv_packing
                    valid_pages = jnp.clip(cdiv(seq_kv_len, page_tok_span) - kv_p_start, 0, bkv_p)
                    lax.fori_loop(0, valid_pages, _start_fetch_page, None, unroll=False)
                else:
                    # Keep the merged decode path (bkv_p<=64) byte-identical.
                    for i in range(bkv_p):
                        _start_fetch_page(i, None)
            else:
                if bkv_p > 64:
                    seq_kv_len = seq_lens_ref[seq_idx + batch_idx] // compression_ratio
                    page_tok_span = page_size_per_kv_packing * kv_packing
                    valid_pages = jnp.clip(cdiv(seq_kv_len, page_tok_span) - kv_p_start, 0, bkv_p)
                    dma_bkv_sz = valid_pages * page_size_per_kv_packing
                    @pl.when(dma_bkv_sz > 0)
                    def _wait_valid(dma_bkv_sz=dma_bkv_sz, bkv_vmem_ref=bkv_vmem_ref, sem=sem):
                        dst_kv = bkv_vmem_ref.at[pl.ds(0, dma_bkv_sz)]
                        _async_copy(src=dst_kv, dst=dst_kv, sem=sem, wait=True)
                else:
                    dma_bkv_sz = bkv_p * page_size_per_kv_packing
                    dst_kv = bkv_vmem_ref.at[pl.ds(0, dma_bkv_sz)]
                    _async_copy(src=dst_kv, dst=dst_kv, sem=sem, wait=True)

    def _fetch_bq(seq_idx, bq_idx, bq_sem_idx, *, wait=False):
        for batch_idx in range(seq_batch_size):
            sem = sems.at[1, bq_sem_idx, batch_idx]
            weights_sem = sems.at[3, bq_sem_idx, batch_idx]
            bq_vmem_ref = bq_x2_ref.at[bq_sem_idx, batch_idx]
            bq_weights_vmem_ref = bq_weights_x2_ref.at[bq_sem_idx, batch_idx]

            q_len_start = cu_q_lens_ref[seq_idx + batch_idx] + bq_idx * bq_sz
            curr_q_end = cu_q_lens_ref[seq_idx + batch_idx + 1]
            sz = jnp.maximum(0, jnp.minimum(bq_sz, curr_q_end - q_len_start))

            if not wait:
                _async_copy(
                    q_hbm_ref.at[pl.ds(q_len_start, sz)],
                    bq_vmem_ref.at[pl.ds(0, sz)],
                    sem,
                    wait=False,
                )
                _async_copy(
                    indexer_weights_hbm_ref.at[pl.ds(q_len_start, sz)],
                    bq_weights_vmem_ref.at[pl.ds(0, sz)],
                    weights_sem,
                    wait=False,
                )
            else:
                dst = bq_vmem_ref.at[pl.ds(0, sz)]
                _async_copy(dst, dst, sem, wait=True)
                dst_w = bq_weights_vmem_ref.at[pl.ds(0, sz)]
                _async_copy(dst_w, dst_w, weights_sem, wait=True)

    def start_fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx):
        _fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx)

    def wait_fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx):
        _fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx, wait=True)

    def start_fetch_bq(seq_idx, bq_idx, bq_sem_idx):
        return _fetch_bq(seq_idx, bq_idx, bq_sem_idx)

    def wait_fetch_bq(seq_idx, bq_idx, bq_sem_idx):
        return _fetch_bq(seq_idx, bq_idx, bq_sem_idx, wait=True)

    def load_bq(bq_sem_idx):
        data = bq_x2_ref.at[bq_sem_idx, :, :bq_sz][...].reshape(
            seq_batch_size, bq_sz * num_q_heads, head_dim
        )
        bqs = []
        for batch_idx in range(seq_batch_size):
            bqs.append(data[batch_idx])
        return bqs

    def load_bq_weights(bq_sem_idx):
        data = bq_weights_x2_ref.at[bq_sem_idx, :, :bq_sz][...]
        bq_weights = []
        for batch_idx in range(seq_batch_size):
            bq_weights.append(data[batch_idx])
        return bq_weights

    def load_bkv(bkv_sem_idx):
        bkvs = []
        bkv_scales = []
        for batch_idx in range(seq_batch_size):
            bkv = bkv_x2_ref.at[bkv_sem_idx, batch_idx, :bkv_sz_per_kv_packing][...]

            flat_bkv = bkv.reshape(-1, bkv.shape[-1])
            if bkv.dtype == jnp.uint8:
                # Unpack quantized values and scales from the DSv4 FP8 cache
                # format.
                fp8_val = flat_bkv[:, :head_dim]
                fp8_val = pltpu.bitcast(fp8_val, jnp.float8_e4m3fn)
                scale_val = pltpu.bitcast(
                    flat_bkv[:, head_dim : head_dim + 1].T, jnp.float8_e8m0fnu
                ).astype(jnp.bfloat16)

                # NOTE: Do NOT multiply the scales here. Return them
                # separately.
                bkvs.append(fp8_val.reshape(bkv_sz, head_dim))
                bkv_scales.append(scale_val)
            else:
                # Unquantized (e.g. bf16) cache: keys are stored directly as
                # [*, head_dim] records, no scale factor.
                bkvs.append(flat_bkv[:, :head_dim].reshape(bkv_sz, head_dim))
                bkv_scales.append(None)
        return bkvs, bkv_scales

    def process():
        # num_bkv is determined by the longest sequence length in the batch.
        kv_len_max = jnp.max(jnp.array(kv_lens))
        num_bkv = jnp.maximum(1, cdiv(kv_len_max, bkv_sz))
        if static_q_len is None:
            assert seq_batch_size == 1
            num_bq = jnp.maximum(1, cdiv(q_lens[0], bq_sz))
        else:
            num_bq = jnp.maximum(1, cdiv(static_q_len, bq_sz))

        def get_next_bq_ids(seq_idx, bq_idx, bq_sem_idx):
            next_bq_idx = bq_idx + 1
            is_last_bq = next_bq_idx == num_bq
            next_bq_idx = lax.select(is_last_bq, 0, next_bq_idx)
            next_seq_idx = lax.select(is_last_bq, seq_idx + seq_batch_size, seq_idx)
            next_bq_sem_idx = lax.select(bq_sem_idx == 0, 1, 0)
            return next_seq_idx, next_bq_idx, next_bq_sem_idx

        def get_next_bkv_ids(seq_idx, bq_idx, bkv_idx, bkv_sem_idx):
            next_bkv_idx = bkv_idx + 1
            is_last_bkv = next_bkv_idx == num_bkv
            next_bkv_idx = lax.select(is_last_bkv, 0, next_bkv_idx)
            next_bq_idx = lax.select(is_last_bkv, bq_idx + 1, bq_idx)
            is_last_bq = next_bq_idx == num_bq
            next_bq_idx = lax.select(is_last_bq, 0, next_bq_idx)
            next_seq_idx = lax.select(is_last_bq, seq_idx + seq_batch_size, seq_idx)
            next_bkv_sem_idx = lax.select(bkv_sem_idx == 0, 1, 0)
            return next_seq_idx, next_bq_idx, next_bkv_idx, next_bkv_sem_idx

        def compute_scores(
            bq_vec,
            bkv_vec,
            scale_val_vec,
            bq_weights_vec,
            bq_pos_compressed_vec,
            bkv_idx,
        ):
            assert len(bq_vec) == seq_batch_size
            assert len(bkv_vec) == seq_batch_size
            assert len(scale_val_vec) == seq_batch_size
            assert len(bq_weights_vec) == seq_batch_size
            assert len(bq_pos_compressed_vec) == seq_batch_size
            ret = []

            for batch_idx in range(seq_batch_size):
                bq = bq_vec[batch_idx].reshape(-1, head_dim)
                bkv = bkv_vec[batch_idx]
                scale_val = scale_val_vec[batch_idx]
                bq_weights = bq_weights_vec[batch_idx]
                bq_pos_compressed = bq_pos_compressed_vec[batch_idx]

                s = jnp.einsum(
                    "nd,md->nm",
                    bq,
                    bkv,
                    preferred_element_type=jnp.float32,
                )
                s = s.reshape(-1, num_q_heads, s.shape[-1])
                s = jnp.maximum(s, 0.0)
                s = s * bq_weights.astype(jnp.float32)[:, :, None]
                s_summed = s.sum(axis=1)
                if scale_val is not None:
                    s_summed = s_summed * scale_val
                if not skip_causal_mask:
                    k_span = bkv_idx * bkv_sz + lax.broadcasted_iota(
                        jnp.int32, s_summed.shape, 1
                    )
                    valid_mask = k_span < kv_lens[batch_idx]
                    causal_mask = k_span <= bq_pos_compressed[:, None]
                    mask = jnp.logical_and(valid_mask, causal_mask)
                    s_summed = jnp.where(mask, s_summed, -jnp.inf)
                if page_pool_size is not None:
                    # Page mode: max-pool token scores within each page. Columns
                    # are linear (compressed) kv positions, and bkv_sz is a whole
                    # number of pages, so pooling groups are exact pages.
                    cols_per_page = page_pool_size // compression_ratio
                    ret.append(s_summed.reshape(-1, bkv_p, cols_per_page).max(axis=-1))
                else:
                    ret.append(s_summed.reshape(-1, num_sublanes_bkv, 128))
            return jnp.concatenate(ret, axis=0)

        use_fast_token_scores = (
            fast_token_scores
            and page_pool_size is None
            and seq_batch_size == 1
            and compression_ratio == 1
            and num_q_heads == 32
            and bq_sz >= 32
            and (bq_sz % 16 == 0)
            and bkv_sz >= 512
            and (bkv_sz % 512 == 0)
            and bkv_x2_ref.dtype != jnp.uint8
        )

        def num_bkv_for_bq(s_idx, q_blk):
            if not skip_causal_mask:
                kvl = seq_lens_ref[s_idx] // compression_ratio
                return jnp.maximum(1, cdiv(kvl, bkv_sz))
            q_s = cu_q_lens_ref[s_idx]
            q_e = cu_q_lens_ref[s_idx + 1]
            ql = q_e - q_s
            sl = seq_lens_ref[s_idx]
            kvl = sl // compression_ratio
            sz_q = jnp.maximum(0, jnp.minimum(bq_sz, ql - q_blk * bq_sz))
            max_vis = jnp.where(
                sz_q > 0,
                jnp.minimum(kvl, (sl - ql + q_blk * bq_sz + sz_q) // compression_ratio),
                0,
            )
            return jnp.maximum(1, cdiv(max_vis, bkv_sz))

        def get_next_bkv_ids_fast(seq_idx, bq_idx, bkv_idx, bkv_sem_idx):
            cur_nbkv = num_bkv_for_bq(seq_idx, bq_idx)
            next_bkv_idx = bkv_idx + 1
            is_last_bkv = next_bkv_idx == cur_nbkv
            next_bkv_idx = lax.select(is_last_bkv, 0, next_bkv_idx)
            next_bq_idx = lax.select(is_last_bkv, bq_idx + 1, bq_idx)
            is_last_bq = next_bq_idx == num_bq
            next_bq_idx = lax.select(is_last_bq, 0, next_bq_idx)
            next_seq_idx = lax.select(is_last_bq, seq_idx + seq_batch_size, seq_idx)
            next_bkv_sem_idx = lax.select(bkv_sem_idx == 0, 1, 0)
            return next_seq_idx, next_bq_idx, next_bkv_idx, next_bkv_sem_idx

        def compute_with_bq(bq_idx, _):

            bq_sem_idx = sem_ids_ref[0]
            next_seq_idx, next_bq_idx, next_bq_sem_idx = get_next_bq_ids(
                batch_start_seq_idx, bq_idx, bq_sem_idx
            )

            # Prefetch next bq
            @pl.when(next_seq_idx < end_seq_idx)
            def prefetch_next_bq():
                sem_ids_ref[0] = next_bq_sem_idx
                start_fetch_bq(next_seq_idx, next_bq_idx, next_bq_sem_idx)

            bq_pos_compressed_vec = []
            for batch_idx in range(seq_batch_size):
                q_pos = (
                    seq_lens[batch_idx]
                    - q_lens[batch_idx]
                    + bq_idx * bq_sz
                    + jnp.arange(bq_sz, dtype=jnp.int32)
                )
                # Last visible compressed entry: the one whose final token
                # (entry+1)*ratio-1 is at or before q_pos, i.e. entries
                # [0, (q_pos+1)//ratio). Identity for ratio == 1.
                bq_pos_compressed_vec.append((q_pos + 1) // compression_ratio - 1)

            # Wait for cur bq if not ready yet
            wait_fetch_bq(batch_start_seq_idx, bq_idx, bq_sem_idx)

            token_start = cu_q_lens_ref[batch_start_seq_idx] + bq_idx * bq_sz
            curr_q_end = cu_q_lens_ref[batch_start_seq_idx + 1]
            sz = jnp.maximum(0, jnp.minimum(bq_sz, curr_q_end - token_start))

            if use_fast_token_scores:
                bq_hm = bq_x2_ref.at[bq_sem_idx, 0, :bq_sz][...].transpose(1, 0, 2)
                q_g0 = bq_hm[:16].reshape(16 * bq_sz, head_dim)
                q_g1 = bq_hm[16:].reshape(16 * bq_sz, head_dim)
                w_raw = bq_weights_x2_ref.at[bq_sem_idx, 0, :bq_sz][...].astype(jnp.float32)
                lane_chunk = 512
                words_per_chunk = lane_chunk // kv_packing
                w_cols_g0 = [
                    jnp.broadcast_to(w_raw[:, i : i + 1], (bq_sz, lane_chunk))
                    for i in range(16)
                ]
                w_cols_g1 = [
                    jnp.broadcast_to(w_raw[:, 16 + i : 17 + i], (bq_sz, lane_chunk))
                    for i in range(16)
                ]
                cur_nbkv = num_bkv_for_bq(batch_start_seq_idx, bq_idx)

                def compute_with_bkv_fast(bkv_idx, _):
                    bkv_sem_idx = sem_ids_ref[1]
                    next_seq_idx, _, next_bkv_idx, next_bkv_sem_idx = get_next_bkv_ids_fast(
                        batch_start_seq_idx, bq_idx, bkv_idx, bkv_sem_idx
                    )

                    @pl.when(next_seq_idx < end_seq_idx)
                    def prefetch_next_bkv():
                        sem_ids_ref[1] = next_bkv_sem_idx
                        start_fetch_bkv(next_seq_idx, next_bkv_idx, next_bkv_sem_idx)

                    wait_fetch_bkv(batch_start_seq_idx, bkv_idx, bkv_sem_idx)
                    chunk_scores = []
                    for c in range(bkv_sz // lane_chunk):
                        bkv_c = bkv_x2_ref.at[
                            bkv_sem_idx, 0, pl.ds(c * words_per_chunk, words_per_chunk)
                        ][...].reshape(lane_chunk, lkv_dim)[:, :head_dim]
                        st0 = jnp.einsum(
                            "nd,md->nm",
                            q_g0,
                            bkv_c,
                            preferred_element_type=jnp.float32,
                        )
                        st1 = jnp.einsum(
                            "nd,md->nm",
                            q_g1,
                            bkv_c,
                            preferred_element_type=jnp.float32,
                        )
                        acc = None
                        for i in range(16):
                            r0 = jnp.maximum(
                                st0[i * bq_sz : (i + 1) * bq_sz].astype(jnp.bfloat16),
                                jnp.bfloat16(0.0),
                            )
                            t0 = r0.astype(jnp.float32) * w_cols_g0[i]
                            acc = t0 if acc is None else acc + t0
                            r1 = jnp.maximum(
                                st1[i * bq_sz : (i + 1) * bq_sz].astype(jnp.bfloat16),
                                jnp.bfloat16(0.0),
                            )
                            t1 = r1.astype(jnp.float32) * w_cols_g1[i]
                            acc = acc + t1
                        if not skip_causal_mask:
                            k_span = (
                                bkv_idx * bkv_sz
                                + c * lane_chunk
                                + lax.broadcasted_iota(jnp.int32, (bq_sz, lane_chunk), 1)
                            )
                            mask = (k_span < kv_lens[0]) & (
                                k_span <= bq_pos_compressed_vec[0][:, None]
                            )
                            acc = jnp.where(mask, acc, -jnp.inf)
                        chunk_scores.append(acc.reshape(bq_sz, lane_chunk // 128, 128))

                    scores = jnp.concatenate(chunk_scores, axis=1)
                    bo_sem_idx = sem_ids_ref[2]
                    wait_send_scores(bo_sem_idx)
                    scores_block_x2_ref[bo_sem_idx, ...] = scores
                    start_send_scores(bo_sem_idx, sz, token_start, bkv_idx)
                    sem_ids_ref[2] = lax.select(bo_sem_idx == 0, 1, 0)

                lax.fori_loop(0, cur_nbkv, compute_with_bkv_fast, None, unroll=False)
                return

            bq_vec = load_bq(bq_sem_idx)
            bq_weights_vec = load_bq_weights(bq_sem_idx)

            def compute_with_bkv(bkv_idx, _):
                bkv_sem_idx = sem_ids_ref[1]
                next_seq_idx, _, next_bkv_idx, next_bkv_sem_idx = get_next_bkv_ids(
                    batch_start_seq_idx, bq_idx, bkv_idx, bkv_sem_idx
                )

                # Prefetch next bkv
                @pl.when(next_seq_idx < end_seq_idx)
                def prefetch_next_bkv():
                    sem_ids_ref[1] = next_bkv_sem_idx
                    start_fetch_bkv(next_seq_idx, next_bkv_idx, next_bkv_sem_idx)

                # Wait for cur bkv
                wait_fetch_bkv(batch_start_seq_idx, bkv_idx, bkv_sem_idx)
                bkv_vec, scale_val_vec = load_bkv(bkv_sem_idx)

                scores = compute_scores(
                    bq_vec,
                    bkv_vec,
                    scale_val_vec,
                    bq_weights_vec,
                    bq_pos_compressed_vec,
                    bkv_idx,
                )

                # Double-buffered vreg -> VMEM -> HBM: reuse a buffer only after its
                # previous DMA has drained, so the HBM write overlaps the next compute.
                bo_sem_idx = sem_ids_ref[2]
                wait_send_scores(bo_sem_idx)
                scores_block_x2_ref[bo_sem_idx, ...] = scores
                start_send_scores(bo_sem_idx, sz, token_start, bkv_idx)
                sem_ids_ref[2] = lax.select(bo_sem_idx == 0, 1, 0)

            lax.fori_loop(0, num_bkv, compute_with_bkv, None, unroll=False)

        def compute_with_bq_paged(bq_idx, _):
            # Page-mode twin of compute_with_bq: pooled page scores accumulate in
            # a fori carry ([rows, num_bkv_max, bkv_p], untouched blocks stay
            # -inf) and are written back with ONE DMA per bq block — no
            # [T, max_kv] token-score materialization ever reaches HBM.
            bq_sem_idx = sem_ids_ref[0]
            next_seq_idx, next_bq_idx, next_bq_sem_idx = get_next_bq_ids(
                batch_start_seq_idx, bq_idx, bq_sem_idx
            )

            @pl.when(next_seq_idx < end_seq_idx)
            def prefetch_next_bq():
                sem_ids_ref[0] = next_bq_sem_idx
                start_fetch_bq(next_seq_idx, next_bq_idx, next_bq_sem_idx)

            bq_pos_compressed_vec = []
            for batch_idx in range(seq_batch_size):
                q_pos = (
                    seq_lens[batch_idx]
                    - q_lens[batch_idx]
                    + bq_idx * bq_sz
                    + jnp.arange(bq_sz, dtype=jnp.int32)
                )
                # Last visible compressed entry: the one whose final token
                # (entry+1)*ratio-1 is at or before q_pos, i.e. entries
                # [0, (q_pos+1)//ratio). Identity for ratio == 1.
                bq_pos_compressed_vec.append((q_pos + 1) // compression_ratio - 1)

            wait_fetch_bq(batch_start_seq_idx, bq_idx, bq_sem_idx)

            token_start = cu_q_lens_ref[batch_start_seq_idx] + bq_idx * bq_sz
            curr_q_end = cu_q_lens_ref[batch_start_seq_idx + 1]
            sz = jnp.maximum(0, jnp.minimum(bq_sz, curr_q_end - token_start))

            assert bkv_p == 128, "page mode requires bkv_p == 128 (one lane row per block)"

            # Acquire the output buffer up-front: wait_send_scores waits on the
            # DMA issued for this buffer TWO bq iterations ago (buffers
            # alternate), so the -inf fill below can never race an in-flight
            # read. Each bkv block then stores its pooled lane-row [rows, 128]
            # at sublane index bkv_idx; untouched trailing blocks (dynamic
            # num_bkv < num_bkv_max, which only sizes the output layout) stay
            # -inf and are masked to -1 after top_k.
            bo_sem_idx = sem_ids_ref[2]
            wait_send_scores(bo_sem_idx)
            scores_block_x2_ref[bo_sem_idx, ...] = jnp.full(
                scores_block_x2_ref.shape[1:], -jnp.inf, dtype=jnp.float32
            )

            use_fast_paged_scores = (
                sub_scores_ref is not None
                and seq_batch_size == 1
                and compression_ratio == 1
                and page_pool_size == 128
                and bkv_p == 128
                and num_q_heads == 32
                and (bq_sz % 64 == 0)
                and bkv_x2_ref.dtype != jnp.uint8
            )

            if use_fast_paged_scores:
                bq_hm = bq_x2_ref.at[bq_sem_idx, 0, :bq_sz][...].transpose(1, 0, 2)
                q_g0 = bq_hm[:16].reshape(16 * bq_sz, head_dim)
                q_g1 = bq_hm[16:].reshape(16 * bq_sz, head_dim)
                w_raw = bq_weights_x2_ref.at[bq_sem_idx, 0, :bq_sz][...].astype(jnp.float32)
                w_cols_g0 = [
                    jnp.broadcast_to(w_raw[:, i : i + 1], (bq_sz, 2048)) for i in range(16)
                ]
                w_cols_g1 = [
                    jnp.broadcast_to(w_raw[:, 16 + i : 17 + i], (bq_sz, 2048))
                    for i in range(16)
                ]
                min_q_pos = seq_lens[0] - q_lens[0] + bq_idx * bq_sz
                max_valid_k = jnp.where(
                    sz > 0, jnp.minimum(kv_lens[0] - 1, min_q_pos + sz - 1), -1
                )
                words_per_sub = 2048 // kv_packing

                def compute_with_bkv_paged_fast(bkv_idx, _):
                    bkv_sem_idx = sem_ids_ref[1]
                    next_seq_idx, _u, next_bkv_idx, next_bkv_sem_idx = get_next_bkv_ids(
                        batch_start_seq_idx, bq_idx, bkv_idx, bkv_sem_idx
                    )

                    @pl.when(next_seq_idx < end_seq_idx)
                    def prefetch_next_bkv():
                        sem_ids_ref[1] = next_bkv_sem_idx
                        start_fetch_bkv(next_seq_idx, next_bkv_idx, next_bkv_sem_idx)

                    wait_fetch_bkv(batch_start_seq_idx, bkv_idx, bkv_sem_idx)
                    sub_scores_ref[...] = jnp.full(
                        sub_scores_ref.shape, -jnp.inf, dtype=jnp.float32
                    )

                    for sub in range(8):
                        sub_k_start = bkv_idx * bkv_sz + sub * 2048
                        sub_k_end = sub_k_start + 2048

                        @pl.when(sub_k_start <= max_valid_k)
                        def _run_sub(
                            sub=sub,
                            sub_k_start=sub_k_start,
                            sub_k_end=sub_k_end,
                            bkv_sem_idx=bkv_sem_idx,
                        ):
                            bkv_sub = bkv_x2_ref.at[
                                bkv_sem_idx, 0, pl.ds(sub * words_per_sub, words_per_sub)
                            ][...].reshape(2048, bkv_x2_ref.shape[-1])[:, :head_dim]
                            st0 = jnp.einsum(
                                "nd,md->nm",
                                q_g0,
                                bkv_sub,
                                preferred_element_type=jnp.float32,
                            )
                            st1 = jnp.einsum(
                                "nd,md->nm",
                                q_g1,
                                bkv_sub,
                                preferred_element_type=jnp.float32,
                            )
                            acc = None
                            for i in range(16):
                                r0 = jnp.maximum(
                                    st0[i * bq_sz : (i + 1) * bq_sz].astype(jnp.bfloat16),
                                    jnp.bfloat16(0.0),
                                )
                                t0 = r0.astype(jnp.float32) * w_cols_g0[i]
                                acc = t0 if acc is None else acc + t0
                                r1 = jnp.maximum(
                                    st1[i * bq_sz : (i + 1) * bq_sz].astype(jnp.bfloat16),
                                    jnp.bfloat16(0.0),
                                )
                                t1 = r1.astype(jnp.float32) * w_cols_g1[i]
                                acc = acc + t1

                            is_interior = (
                                (sz == bq_sz)
                                & (sub_k_end <= min_q_pos + 1)
                                & (sub_k_end <= kv_lens[0])
                            )

                            def _mask_boundary(a):
                                k_span = sub_k_start + lax.broadcasted_iota(
                                    jnp.int32, (bq_sz, 2048), 1
                                )
                                mask = (k_span < kv_lens[0]) & (
                                    k_span <= bq_pos_compressed_vec[0][:, None]
                                )
                                return jnp.where(mask, a, -jnp.inf)

                            acc = lax.cond(is_interior, lambda a: a, _mask_boundary, acc)
                            sub_scores_ref[:, pl.ds(sub * 2048, 2048)] = acc

                    page_scores = sub_scores_ref[...].reshape(bq_sz, 128, 128).max(axis=-1)
                    scores_block_x2_ref[bo_sem_idx, :, bkv_idx, :] = page_scores
                    return None

                lax.fori_loop(0, num_bkv, compute_with_bkv_paged_fast, None, unroll=False)
            else:
                bq_vec = load_bq(bq_sem_idx)
                bq_weights_vec = load_bq_weights(bq_sem_idx)

                def compute_with_bkv_paged(bkv_idx, _):
                    bkv_sem_idx = sem_ids_ref[1]
                    next_seq_idx, _u, next_bkv_idx, next_bkv_sem_idx = get_next_bkv_ids(
                        batch_start_seq_idx, bq_idx, bkv_idx, bkv_sem_idx
                    )

                    @pl.when(next_seq_idx < end_seq_idx)
                    def prefetch_next_bkv():
                        sem_ids_ref[1] = next_bkv_sem_idx
                        start_fetch_bkv(next_seq_idx, next_bkv_idx, next_bkv_sem_idx)

                    wait_fetch_bkv(batch_start_seq_idx, bkv_idx, bkv_sem_idx)
                    bkv_vec, scale_val_vec = load_bkv(bkv_sem_idx)

                    page_scores = compute_scores(
                        bq_vec,
                        bkv_vec,
                        scale_val_vec,
                        bq_weights_vec,
                        bq_pos_compressed_vec,
                        bkv_idx,
                    )  # [rows, 128] — one pooled lane row per block
                    scores_block_x2_ref[bo_sem_idx, :, bkv_idx, :] = page_scores
                    return None

                lax.fori_loop(0, num_bkv, compute_with_bkv_paged, None, unroll=False)

            start_send_page_scores(bo_sem_idx, sz, token_start)
            sem_ids_ref[2] = lax.select(bo_sem_idx == 0, 1, 0)

        if page_pool_size is None:
            lax.fori_loop(0, num_bq, compute_with_bq, None, unroll=False)
        else:
            lax.fori_loop(0, num_bq, compute_with_bq_paged, None, unroll=False)

    ### ------- Kernel start ------- ###

    @pl.when(batch_start_seq_idx == start_seq_idx)
    def prologue():
        start_fetch_bq(start_seq_idx, 0, 0)
        start_fetch_bkv(start_seq_idx, 0, 0)

    process()

    @pl.when(batch_end_seq_idx == end_seq_idx - 1)
    def epilogue():
        for i in range(2):
            wait_send_scores(i)

    ### ------- Kernel end ------- ###


def prepare_q_inputs(
    q: jax.Array,  # [max_num_tokens, actual_num_q_heads, actual_head_dim],
):
    _, actual_num_q_heads, actual_head_dim = q.shape
    q_packing = get_dtype_packing(q.dtype)
    num_q_heads = align_to(actual_num_q_heads, q_packing)
    head_dim = align_to(actual_head_dim, 128)
    q = jnp.pad(
        q,
        (
            (0, 0),
            (0, num_q_heads - actual_num_q_heads),
            (0, head_dim - actual_head_dim),
        ),
        constant_values=0,
    )
    return q


def prepare_index_weights(
    index_weights: jax.Array,  # [max_num_tokens, actual_num_q_heads],
    q_dtype,
):
    _, actual_num_q_heads = index_weights.shape
    index_weights = index_weights.astype(jnp.float32)
    num_q_heads = align_to(actual_num_q_heads, get_dtype_packing(q_dtype))
    index_weights = jnp.pad(
        index_weights,
        (
            (0, 0),
            (0, num_q_heads - actual_num_q_heads),
        ),
        constant_values=0,
    )
    return index_weights


def prepare_outputs(out):
    if out.ndim == 3:
        out = out.reshape(out.shape[0], -1)
    return out


# ----------------------------------------------------------------------------
# Exit-stage selection: SparseCore radix select (exact) vs XLA approx_max_k.
#
# ``jax.lax.approx_max_k(recall_target=1.0)`` lowers to a full sort of every row on
# TPU (XLA short-circuits recall_target == 1.0 to log2_reduction=0), which at
# DeepSeek-V4 scale (E = 262144 compressed entries per query, k=512) is 56% (decode
# B=64) to 84% (prefill T=2048) of this kernel's wall time on v7x. The vendored
# SparseCore MSB radix-select kernel (``sc_topk``) is exact and 4-6x faster on that
# stage on both v6e and v7x. Small rows are cheaper on the XLA path (fixed SC launch
# cost), so the policy below keeps them there.
# ----------------------------------------------------------------------------

# Rows shorter than this stay on the XLA path. Measured: E=256 rows are ~30% slower on
# SparseCore, E=25000 rows are ~2.3x faster; tokamax switches to cooperative subcores
# above 4096 entries. Override with DSA_SC_TOPK_MIN_ENTRIES. Both env vars are read
# when the calling function is traced (jit-cached afterwards).
SC_TOPK_MIN_ENTRIES = int(os.environ.get("DSA_SC_TOPK_MIN_ENTRIES", "8192"))
# Fraction of one SparseCore subcore's VMEM the kernel may use for its per-subcore
# key + value slice (the rest holds histograms, output buffers and the carry-forward).
_SC_TOPK_VMEM_BUDGET = 0.5
# Above this many entries the vendored kernel splits each row across all subcores of a
# core (``num_cooperating_tiles = mesh.num_subcores``); at or below it one subcore
# owns the whole row.
_SC_TOPK_COOPERATIVE_ABOVE = 4096
_SC_TOPK_KEY_VALUE_BYTES = 8  # f32 key + int32 value per candidate


def _sparse_core_info():
    """Target SparseCore geometry; Pallas caches TPU info by trace context."""
    if not is_tpu_runtime():
        return None
    try:
        info = pltpu.get_tpu_info()
    except (RuntimeError, ValueError):
        return None
    if getattr(info, "generation", 0) < 6 or getattr(info, "sparse_core", None) is None:
        return None
    return info.sparse_core


def sc_topk_available() -> bool:
    """True when the SparseCore radix-select kernel can run on this device.

    DSA_SC_TOPK=0 disables the path; the check runs at trace time of the caller.
    """
    return os.environ.get("DSA_SC_TOPK", "1") != "0" and _sparse_core_info() is not None


def _sc_topk_max_entries(info) -> int:
    """Largest row whose per-subcore key+value slice fits the VMEM budget."""
    per_subcore = int(info.vmem_capacity_bytes * _SC_TOPK_VMEM_BUDGET)
    per_subcore //= _SC_TOPK_KEY_VALUE_BYTES
    per_subcore -= per_subcore % info.num_lanes
    return per_subcore * info.num_subcores


def should_use_sc_topk(num_entries: int, batch: int) -> bool:
    """Routing policy for the exit-stage top-k: pure function of shape and device.

    Evaluated on the device the caller is traced on; off-TPU it is always False.
    """
    del batch  # the kernel handles any batch; kept in the signature for future tuning
    info = _sparse_core_info()
    if info is None or num_entries < SC_TOPK_MIN_ENTRIES:
        return False
    return num_entries <= _sc_topk_max_entries(info)


def _sc_padded_width(n: int, info) -> int:
    """Smallest width >= n satisfying the kernel's layout constraints: the row is split
    into ``num_subcores`` tiles above the cooperative threshold (one tile below it), and
    each tile must be a whole number of ``num_lanes``-wide vectors."""
    tiles = 1 if n <= _SC_TOPK_COOPERATIVE_ABOVE else info.num_subcores
    unit = tiles * info.num_lanes
    padded = -(-n // unit) * unit
    if n <= _SC_TOPK_COOPERATIVE_ABOVE < padded:  # padding crossed the threshold
        unit = info.num_subcores * info.num_lanes
        padded = -(-n // unit) * unit
    return padded


def _sc_select(scores: jax.Array, k: int) -> jax.Array:
    from sgl_jax.srt.kernels.dsa import sc_topk

    info = _sparse_core_info()
    if info is None:
        raise ValueError(
            "SparseCore top-k requested but no SparseCore is available on backend "
            f"{jax.default_backend()!r}; use topk_backend='xla' or 'auto'."
        )
    n = scores.shape[-1]
    padded = _sc_padded_width(n, info)
    if padded != n:
        scores = jnp.pad(scores, ((0, 0), (0, padded - n)), constant_values=-jnp.inf)
    vals, idxs = sc_topk.top_k(keys=scores, k=k, num_seq_windows=1, digit_width=4, num_digits=8)
    # The kernel does not order its output; the indexer contract is descending values
    # with -1 (from -inf) packed at the tail.
    vals, idxs = jax.lax.sort((vals, idxs), dimension=-1)
    vals, idxs = jnp.flip(vals, axis=-1), jnp.flip(idxs, axis=-1)
    return jnp.where(vals == -jnp.inf, -1, idxs)


def _xla_select(scores: jax.Array, k: int) -> jax.Array:
    # jax.lax.approx_max_k(recall_target=1.0) is equivalent to jax.lax.top_k
    # but faster.
    top_vals, top_idxs = jax.lax.approx_max_k(scores, k, reduction_dimension=-1, recall_target=1.0)
    return jnp.where(top_vals == -jnp.inf, -1, top_idxs)


def select_topk_indices(scores: jax.Array, k: int, *, backend: str = "auto") -> jax.Array:
    """Exact top-k indices of ``scores`` ([T, E] f32, -inf = invalid), descending, -1 tail.

    backend: "auto" routes by ``should_use_sc_topk``; "sc" / "xla" force a path.
    """
    if scores.shape[-1] < k:
        scores = jnp.pad(scores, ((0, 0), (0, k - scores.shape[-1])), constant_values=-jnp.inf)
    if backend == "auto":
        use_sc = sc_topk_available() and should_use_sc_topk(scores.shape[-1], scores.shape[0])
    elif backend == "sc":
        if not sc_topk_available():
            raise ValueError(
                "topk_backend='sc' requires a TPU with a SparseCore (v6e or newer) and "
                "DSA_SC_TOPK unset or != '0'."
            )
        use_sc = True
    elif backend == "xla":
        use_sc = False
    else:
        raise ValueError(f"unknown top-k backend {backend!r}; expected auto | sc | xla")
    return _sc_select(scores, k) if use_sc else _xla_select(scores, k)


def _maybe_quantize_indexer_q_fp8(
    q: jax.Array,
    indexer_weights: jax.Array,
    cache_kv: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    if (
        is_tpu_runtime()
        and cache_kv.dtype in (jnp.float8_e4m3fn, jnp.uint8)
        and q.dtype != jnp.float8_e4m3fn
        and os.environ.get("DSA_INDEXER_FP8_Q", "1") == "1"
    ):
        q_f32 = q.astype(jnp.float32)
        q_amax = jnp.max(jnp.abs(q_f32), axis=-1, keepdims=True)
        q_scale = jnp.maximum(q_amax / jnp.float32(448.0), jnp.float32(1e-12))
        q = (q_f32 / q_scale).astype(jnp.float8_e4m3fn)
        indexer_weights = indexer_weights.astype(jnp.float32) * q_scale.squeeze(-1)
    return q, indexer_weights


@functools.partial(
    jax.jit,
    static_argnames=(
        "k",
        "compression_ratio",
        "num_kv_pages_per_block",
        "num_queries_per_block",
        "vmem_limit_bytes",
        "decode_req_batch_size",
        "topk_backend",
        "pages_per_seq",
        "prefill_only",
        "decode_only",
    ),
)
def streamindex_topk(
    q: jax.Array,  # [max_num_tokens, actual_num_q_heads, actual_head_dim]
    indexer_weights: jax.Array,  # [max_num_tokens, actual_num_q_heads]
    cache_kv: jax.Array,  # [total_num_pages, page_size_per_kv_packing, kv_packing, head_dim]
    seq_lens: jax.Array,  # i32[max_num_seqs]
    page_indices: jax.Array,  # i32[num_page_indices]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    k: int,
    compression_ratio: int,
    num_kv_pages_per_block: tuple[int, int, int] | int | None = None,
    num_queries_per_block: tuple[int, int, int] | int | None = None,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    decode_req_batch_size: int = 4,
    topk_backend: str = "auto",
    cu_kv_pages: jax.Array | None = None,
    pages_per_seq: int | None = None,
    prefill_only: bool = False,
    decode_only: bool = False,
) -> jax.Array:
    """StreamIndex Top-K retrieval.

    Args:
      q: concatenated all sequences' queries.
      indexer_weights: concatenated all sequences' indexer weights.
      cache_kv: the current kv cache.
      seq_lens: the length of each sequence in the kv cache (uncompressed).
      page_indices: flattened page indices look-up table by (seq_id, page_id).
      cu_q_lens: the cumulative sum of the effective query lengths. Similar to
        kv_lens, only the first num_seqs+1 values are valid.
      distribution: (i, j, k) represents that sequences[0:i] are decode-only,
        sequences[i:j] are chunked-prefill-only, and sequences[j:k] are mixed. The
        k is also the total number of sequences.
      k: Number of top-K elements to retrieve.
      compression_ratio: KV cache compression ratio. Compressed entry ``e``
        covers original positions ``[e*ratio, (e+1)*ratio-1]`` and is visible
        to a query only once its last token is at or before the query
        position (``e < (q_pos+1)//ratio``, the DeepSeek-V4 indexer rule).
      num_kv_pages_per_block: number of kv pages to be processed in one block in
        the pallas kernel. This is a tuple of (decode, prefill, mixed) cases.
      num_queries_per_block: number of queries to be processed in one block in the
        pallas kernel. This is a tuple of (decode, prefill, mixed) cases.
      vmem_limit_bytes: the vmem limit for the pallas kernel.
      topk_backend: exit-stage selector: "auto" (SparseCore radix select when
        available and the row is large enough, else XLA), "sc" or "xla".

    Returns:
      Top-K indices (in compressed space).
    """
    # Scale factors for the FP8 index cache format are packed directly inside
    # `cache_kv` along the width dimension, keeping HBM transactions fused.

    if num_kv_pages_per_block is None or num_queries_per_block is None:
        raise ValueError("num_kv_pages_per_block and num_queries_per_block must be specified.")

    if isinstance(num_kv_pages_per_block, int):
        num_kv_pages_per_blocks = [num_kv_pages_per_block for _ in range(3)]
    else:
        num_kv_pages_per_blocks = num_kv_pages_per_block

    if isinstance(num_queries_per_block, int):
        num_queries_per_blocks = [num_queries_per_block for _ in range(3)]
    else:
        num_queries_per_blocks = num_queries_per_block

    max_num_seqs = seq_lens.shape[0]
    q, indexer_weights = _maybe_quantize_indexer_q_fp8(q, indexer_weights, cache_kv)

    original_dtype = q.dtype

    prepared_indexer_weights = prepare_index_weights(indexer_weights, original_dtype)
    q = prepare_q_inputs(q)
    lkv_dim = cache_kv.shape[-1]
    _, page_size_per_kv_packing, kv_packing, _ = cache_kv.shape
    page_size = page_size_per_kv_packing * kv_packing
    if pages_per_seq is None:
        pages_per_seq = page_indices.shape[0] // max_num_seqs
    if cu_kv_pages is None:
        cu_kv_pages = jnp.arange(max_num_seqs + 1, dtype=jnp.int32) * pages_per_seq

    # Validate bkv_sz alignment due to TPU DMA constraints
    for bkv_p in num_kv_pages_per_blocks:
        bkv_sz = page_size * bkv_p
        if bkv_sz % 128 != 0:
            raise ValueError(
                f"bkv_sz ({page_size} * {bkv_p} = {bkv_sz}) must be a multiple" " of 128."
            )
    num_sublanes_total = max(
        align_to(pages_per_seq, bkv_p) * page_size // 128 for bkv_p in num_kv_pages_per_blocks
    )
    total_score_cols = num_sublanes_total * 128
    fast_token_scores = os.environ.get("DSA_INDEXER_FAST_TOKEN", "1") == "1"
    use_fast_sc_topk = (
        os.environ.get("DSA_FAST_SC_TOPK", "1") == "1"
        and topk_backend in ("auto", "sc")
        and sc_topk_available()
        and (k % 16 == 0)
        and (0 < k <= 4096)
        and (total_score_cols % 16 == 0)
        and (
            topk_backend == "sc"
            or total_score_cols >= int(os.environ.get("DSA_FAST_SC_TOPK_MIN_ENTRIES", "2048"))
        )
    )

    def run_topk_kernel(
        q,
        prepared_indexer_weights,
        cache_kv,
        scores,
        seq_lens,
        page_indices,
        cu_q_lens,
        start_seq_idx,
        end_seq_idx,
        static_q_len,
        num_kv_pages_per_block,
        num_queries_per_block,
        seq_batch_size,
        case=MlaCase.MIXED,
        skip_causal_mask: bool = False,
    ):
        _, num_q_heads, head_dim = q.shape
        if seq_batch_size > 1:
            assert static_q_len == 1

        bkv_p = num_kv_pages_per_block
        if static_q_len is not None:
            bq_sz = min(num_queries_per_block, static_q_len)
        else:
            bq_sz = num_queries_per_block
        bkv_sz_per_kv_packing = bkv_p * page_size_per_kv_packing
        bkv_buf_sz_per_kv_packing = bkv_sz_per_kv_packing
        num_sublanes_bkv = bkv_sz_per_kv_packing * kv_packing // 128

        grid = ((end_seq_idx - start_seq_idx) // seq_batch_size,)
        has_scores_in = scores is not None

        in_specs = [
            pl.BlockSpec(memory_space=pltpu.HBM),  # q
            pl.BlockSpec(memory_space=pltpu.HBM),  # prepared_indexer_weights
            pl.BlockSpec(memory_space=pltpu.HBM),  # cache_kv
        ]
        if has_scores_in:
            in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))  # scores_init
        out_specs = pl.BlockSpec(memory_space=pltpu.HBM)  # scores

        bkv_double_buf = pltpu.VMEM(
            (
                2,
                seq_batch_size,
                bkv_buf_sz_per_kv_packing,
                kv_packing,
                lkv_dim,
            ),
            cache_kv.dtype,
        )
        bq_double_bufq = pltpu.VMEM(
            (
                2,
                seq_batch_size,
                bq_sz,
                num_q_heads,
                head_dim,
            ),
            q.dtype,
        )
        bq_weights_double_buf = pltpu.VMEM(
            (
                2,
                seq_batch_size,
                bq_sz,
                num_q_heads,
            ),
            prepared_indexer_weights.dtype,
        )
        bo_scores_double_buf = pltpu.VMEM(
            (2, seq_batch_size * bq_sz, num_sublanes_bkv, 128), jnp.float32
        )

        scratch_shapes = [
            bkv_double_buf,
            bq_double_bufq,
            bq_weights_double_buf,
            bo_scores_double_buf,
            pltpu.SemaphoreType.DMA((4, 2, seq_batch_size)),
        ]

        scalar_prefetches = (
            seq_lens,
            page_indices,
            cu_q_lens,
            cu_kv_pages,
            jnp.array([start_seq_idx, end_seq_idx], jnp.int32),
            jnp.zeros((3,), jnp.int32),  # (bq, bkv, bo) sem indices
            jnp.full((2,), -1, jnp.int32),  # in-flight out DMA row counts
        )

        scope_name = f"StreamIdxTC-{case.symbol}-bq_{bq_sz}-bkvp_{bkv_p}"
        kernel = jax.named_scope(scope_name)(
            pl.pallas_call(
                functools.partial(
                    _scores_kernel,
                    compression_ratio=compression_ratio,
                    static_q_len=static_q_len,
                    bq_sz=bq_sz,
                    bkv_p=bkv_p,
                    seq_batch_size=seq_batch_size,
                    pages_per_seq=pages_per_seq,
                    has_scores_in=has_scores_in,
                    skip_causal_mask=skip_causal_mask,
                    fast_token_scores=fast_token_scores,
                ),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=len(scalar_prefetches),
                    in_specs=in_specs,
                    out_specs=out_specs,
                    grid=grid,
                    scratch_shapes=scratch_shapes,
                ),
                compiler_params=pltpu.CompilerParams(
                    dimension_semantics=("arbitrary",),
                    vmem_limit_bytes=vmem_limit_bytes,
                    disable_bounds_checks=True,
                ),
                out_shape=jax.ShapeDtypeStruct(
                    shape=(q.shape[0], num_sublanes_total, 128),
                    dtype=jnp.float32,
                ),
                input_output_aliases=(
                    {len(scalar_prefetches) + 3: 0} if has_scores_in else {}
                ),
                name=scope_name,
            )
        )
        operands = (q, prepared_indexer_weights, cache_kv) + ((scores,) if has_scores_in else ())
        return kernel(*scalar_prefetches, *operands)

    def _run_full_topk(_):
        if not is_tpu_runtime():
            # Pure-JAX CPU fallback so unit tests can trace both lax.cond branches on CPU.
            cache_flat = cache_kv.reshape(-1, lkv_dim).astype(jnp.float32)
            q_f32 = q.astype(jnp.float32)
            w_f32 = indexer_weights[: q.shape[0]].astype(jnp.float32)
            t_idx = jnp.arange(q.shape[0], dtype=jnp.int32)
            num_valid_s = jnp.clip(distribution[2].astype(jnp.int32), 0, max_num_seqs)
            seg = jnp.clip(
                jnp.searchsorted(cu_q_lens, t_idx, side="right").astype(jnp.int32) - 1,
                0,
                max(0, max_num_seqs - 1),
            )
            q_start = cu_q_lens[seg]
            q_end = cu_q_lens[seg + 1]
            q_len = q_end - q_start
            kv_len = seq_lens[seg]
            valid_q = (t_idx < cu_q_lens[num_valid_s]) & (t_idx >= q_start) & (t_idx < q_end) & (kv_len > 0)
            q_pos = kv_len - q_len + (t_idx - q_start)
            max_tok = pages_per_seq * page_size
            tok_cols = jnp.arange(max_tok, dtype=jnp.int32)
            pt_idx = jnp.clip(
                seg[:, None] * pages_per_seq + (tok_cols[None, :] // page_size),
                0,
                max(0, page_indices.shape[0] - 1),
            )
            phys = page_indices[pt_idx] * page_size + (tok_cols[None, :] % page_size)
            kv_g = cache_flat[jnp.clip(phys, 0, max(0, cache_flat.shape[0] - 1))]  # [T, max_tok, D]
            dots = jnp.maximum(jnp.einsum("thd,tkd->thk", q_f32, kv_g), 0.0)
            sc = jnp.einsum("thk,th->tk", dots, w_f32)
            vis = valid_q[:, None] & (tok_cols[None, :] <= q_pos[:, None]) & (tok_cols[None, :] < kv_len[:, None])
            sc = jnp.where(vis, sc, -jnp.inf)
            top_v, top_i = jax.lax.top_k(sc, min(k, max_tok))
            res = jnp.where(top_v > -jnp.inf, top_i, -1).astype(jnp.int32)
            if res.shape[1] < k:
                res = jnp.pad(res, ((0, 0), (0, k - res.shape[1])), constant_values=-1)
            return res

        if use_fast_sc_topk:
            from sgl_jax.srt.kernels.dsa.sparsecore_topk import sparsecore_topk

            t_idx = jnp.arange(q.shape[0], dtype=jnp.int32)
            num_valid_s = jnp.clip(distribution[2].astype(jnp.int32), 0, max_num_seqs)
            total_valid_q = cu_q_lens[num_valid_s]
            seg = jnp.clip(
                jnp.searchsorted(cu_q_lens, t_idx, side="right").astype(jnp.int32) - 1,
                0,
                max(0, max_num_seqs - 1),
            )
            q_start = cu_q_lens[seg]
            q_end = cu_q_lens[seg + 1]
            q_len = q_end - q_start
            seq_len_row = seq_lens[seg]
            kv_len_comp = seq_len_row // compression_ratio
            valid_q = (
                (t_idx < total_valid_q)
                & (t_idx >= q_start)
                & (t_idx < q_end)
                & (kv_len_comp > 0)
            )
            q_pos = seq_len_row - q_len + (t_idx - q_start)
            vis_len = (q_pos + 1) // compression_ratio
            causal_row_lengths = jnp.where(
                valid_q, jnp.clip(vis_len, 0, kv_len_comp), 0
            ).astype(jnp.int32)

            if prefill_only:
                scores = run_topk_kernel(
                    q,
                    prepared_indexer_weights,
                    cache_kv,
                    None,
                    seq_lens,
                    page_indices,
                    cu_q_lens,
                    num_kv_pages_per_block=num_kv_pages_per_blocks[2],
                    num_queries_per_block=num_queries_per_blocks[2],
                    start_seq_idx=jnp.array(0, dtype=jnp.int32),
                    end_seq_idx=distribution[2],
                    static_q_len=None,
                    seq_batch_size=1,
                    case=MlaCase.MIXED,
                    skip_causal_mask=True,
                )
            elif decode_only:
                if q.shape[0] >= decode_req_batch_size:
                    decode_batch_end = (
                        distribution[0] // decode_req_batch_size * decode_req_batch_size
                    )
                    scores = run_topk_kernel(
                        q,
                        prepared_indexer_weights,
                        cache_kv,
                        None,
                        seq_lens,
                        page_indices,
                        cu_q_lens,
                        num_kv_pages_per_block=num_kv_pages_per_blocks[0],
                        num_queries_per_block=num_queries_per_blocks[0],
                        start_seq_idx=jnp.array(0, dtype=jnp.int32),
                        end_seq_idx=decode_batch_end,
                        static_q_len=1,
                        seq_batch_size=decode_req_batch_size,
                        case=MlaCase.DECODE,
                        skip_causal_mask=True,
                    )
                else:
                    decode_batch_end = jnp.array(0, dtype=jnp.int32)
                    scores = None
                scores = run_topk_kernel(
                    q,
                    prepared_indexer_weights,
                    cache_kv,
                    scores,
                    seq_lens,
                    page_indices,
                    cu_q_lens,
                    num_kv_pages_per_block=num_kv_pages_per_blocks[0],
                    num_queries_per_block=num_queries_per_blocks[0],
                    start_seq_idx=decode_batch_end,
                    end_seq_idx=distribution[1],
                    static_q_len=1,
                    seq_batch_size=1,
                    case=MlaCase.DECODE,
                    skip_causal_mask=True,
                )
            else:
                if q.shape[0] >= decode_req_batch_size:
                    decode_batch_end = (
                        distribution[0] // decode_req_batch_size * decode_req_batch_size
                    )
                    scores = run_topk_kernel(
                        q,
                        prepared_indexer_weights,
                        cache_kv,
                        None,
                        seq_lens,
                        page_indices,
                        cu_q_lens,
                        num_kv_pages_per_block=num_kv_pages_per_blocks[0],
                        num_queries_per_block=num_queries_per_blocks[0],
                        start_seq_idx=jnp.array(0, dtype=jnp.int32),
                        end_seq_idx=decode_batch_end,
                        static_q_len=1,
                        seq_batch_size=decode_req_batch_size,
                        case=MlaCase.DECODE,
                        skip_causal_mask=True,
                    )
                else:
                    decode_batch_end = jnp.array(0, dtype=jnp.int32)
                    scores = None
                scores = run_topk_kernel(
                    q,
                    prepared_indexer_weights,
                    cache_kv,
                    scores,
                    seq_lens,
                    page_indices,
                    cu_q_lens,
                    num_kv_pages_per_block=num_kv_pages_per_blocks[0],
                    num_queries_per_block=num_queries_per_blocks[0],
                    start_seq_idx=decode_batch_end,
                    end_seq_idx=distribution[1],
                    static_q_len=1,
                    seq_batch_size=1,
                    case=MlaCase.DECODE,
                    skip_causal_mask=True,
                )
                scores = run_topk_kernel(
                    q,
                    prepared_indexer_weights,
                    cache_kv,
                    scores,
                    seq_lens,
                    page_indices,
                    cu_q_lens,
                    num_kv_pages_per_block=num_kv_pages_per_blocks[2],
                    num_queries_per_block=num_queries_per_blocks[2],
                    start_seq_idx=distribution[1],
                    end_seq_idx=distribution[2],
                    static_q_len=None,
                    seq_batch_size=1,
                    case=MlaCase.MIXED,
                    skip_causal_mask=True,
                )

            scores = scores.reshape(q.shape[0], -1)
            topk_idxs = sparsecore_topk(scores, k, row_lengths=causal_row_lengths)
            return topk_idxs[: q.shape[0], :k].astype(jnp.int32)

        # Pre-fill the output with -inf and alias it, so masked / unwritten
        # columns are already -inf.
        scores_init = jnp.full(
            (q.shape[0], num_sublanes_total, 128),
            -jnp.inf,
            dtype=jnp.float32,
        )

        # TODO: we shall sort the sequences by length, so that multiple decode
        # sequences in one batch have similar lengths to reduce waste of compute.
        # With the same batch size, the longest sequence will determine number of
        # blocks to run computation for.
        if q.shape[0] >= decode_req_batch_size:
            decode_batch_end = distribution[0] // decode_req_batch_size * decode_req_batch_size
            scores = run_topk_kernel(
                q,
                prepared_indexer_weights,
                cache_kv,
                scores_init,
                seq_lens,
                page_indices,
                cu_q_lens,
                num_kv_pages_per_block=num_kv_pages_per_blocks[0],
                num_queries_per_block=num_queries_per_blocks[0],
                start_seq_idx=jnp.array(0),
                end_seq_idx=decode_batch_end,
                static_q_len=1,
                seq_batch_size=decode_req_batch_size,
                case=MlaCase.DECODE,
            )
        else:
            decode_batch_end = jnp.array(0, dtype=jnp.int32)
            scores = scores_init
        # Handle num_decode_seqs % decode_req_batch_size != 0 case.
        scores = run_topk_kernel(
            q,
            prepared_indexer_weights,
            cache_kv,
            scores,
            seq_lens,
            page_indices,
            cu_q_lens,
            num_kv_pages_per_block=num_kv_pages_per_blocks[0],
            num_queries_per_block=num_queries_per_blocks[0],
            start_seq_idx=decode_batch_end,
            end_seq_idx=distribution[1],
            static_q_len=1,
            seq_batch_size=1,
            case=MlaCase.DECODE,
        )

        scores = run_topk_kernel(
            q,
            prepared_indexer_weights,
            cache_kv,
            scores,
            seq_lens,
            page_indices,
            cu_q_lens,
            num_kv_pages_per_block=num_kv_pages_per_blocks[2],
            num_queries_per_block=num_queries_per_blocks[2],
            start_seq_idx=distribution[1],
            end_seq_idx=distribution[2],
            static_q_len=None,
            seq_batch_size=1,
            case=MlaCase.MIXED,
        )

        scores = scores.reshape(q.shape[0], -1)
        topk_idxs = select_topk_indices(scores, k, backend=topk_backend)
        return topk_idxs[: q.shape[0], :k].astype(jnp.int32)

    if compression_ratio == 1 and os.environ.get("DSA_STREAMIDX_EARLY_EXIT", "1") == "1":
        num_seqs_valid = jnp.clip(distribution[2].astype(jnp.int32), 0, max_num_seqs)
        active_seq_lens = jnp.where(
            jnp.arange(max_num_seqs, dtype=jnp.int32) < num_seqs_valid, seq_lens, 0
        )

        def _early_exit_tokens(_):
            t_out = q.shape[0]
            t_idx = jnp.arange(t_out, dtype=jnp.int32)
            seg = jnp.clip(
                jnp.searchsorted(cu_q_lens, t_idx, side="right").astype(jnp.int32) - 1,
                0,
                max(0, max_num_seqs - 1),
            )
            q_start = cu_q_lens[seg]
            q_end = cu_q_lens[seg + 1]
            q_len = q_end - q_start
            kv_len = seq_lens[seg]
            valid_q = (
                (t_idx < cu_q_lens[num_seqs_valid])
                & (t_idx >= q_start)
                & (t_idx < q_end)
                & (kv_len > 0)
            )
            q_pos = kv_len - q_len + (t_idx - q_start)
            num_vis = jnp.where(valid_q & (q_pos >= 0), jnp.clip(q_pos + 1, 0, k), 0)
            cols = jnp.arange(k, dtype=jnp.int32)[None, :]
            return jnp.where(cols < num_vis[:, None], cols, -1).astype(jnp.int32)

        return jax.lax.cond(jnp.max(active_seq_lens) <= k, _early_exit_tokens, _run_full_topk, None)

    return _run_full_topk(None)


@functools.partial(
    jax.jit,
    static_argnames=(
        "k_pages",
        "compression_ratio",
        "num_kv_pages_per_block",
        "num_queries_per_block",
        "vmem_limit_bytes",
        "pages_per_seq",
    ),
)
def streamindex_page_topk(
    q: jax.Array,  # [max_num_tokens, num_q_heads, head_dim]
    indexer_weights: jax.Array,  # [max_num_tokens, num_q_heads]
    cache_kv: jax.Array,  # [total_pages, page_size_per_kv_packing, kv_packing, lkv]
    seq_lens: jax.Array,  # i32[max_num_seqs]
    page_indices: jax.Array,  # i32[num_page_indices]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    num_seqs: jax.Array,  # i32[] number of valid sequences
    *,
    k_pages: int,
    compression_ratio: int = 1,
    num_kv_pages_per_block: int = 128,
    num_queries_per_block: int = 512,
    vmem_limit_bytes: int | None = 64 * 1024 * 1024,
    cu_kv_pages: jax.Array | None = None,
    pages_per_seq: int | None = None,
) -> jax.Array:
    """Page-level lightning-indexer top-k (prefill/extend form).

    Pallas twin of ``ref.streamindex_page_topk_ref(one_token_per_seq=False)``:
    scores are max-pooled to page granularity inside the kernel (only
    ``[T, pages_per_seq]`` ever reaches HBM — no ``[T, max_kv]`` token-score
    materialization), then a cheap ``top_k`` over pages selects the budget.

    Returns:
      i32[T, k_pages] seq-local page ids per query token; -1 for padding.
    """
    max_num_seqs = seq_lens.shape[0]
    q, indexer_weights = _maybe_quantize_indexer_q_fp8(q, indexer_weights, cache_kv)
    original_dtype = q.dtype
    prepared_indexer_weights = prepare_index_weights(indexer_weights, original_dtype)
    q = prepare_q_inputs(q)
    _, num_q_heads, head_dim = q.shape
    lkv_dim = cache_kv.shape[-1]
    _, page_size_per_kv_packing, kv_packing, _ = cache_kv.shape
    page_size = page_size_per_kv_packing * kv_packing
    if pages_per_seq is None:
        pages_per_seq = page_indices.shape[0] // max_num_seqs
    if cu_kv_pages is None:
        cu_kv_pages = jnp.arange(max_num_seqs + 1, dtype=jnp.int32) * pages_per_seq
    if compression_ratio != 1:
        raise NotImplementedError(
            "page mode is validated for compression_ratio=1 only (GLM); the"
            " compressed causal bound interacts with page pooling and needs its"
            " own parity gate before enabling."
        )

    bkv_p = num_kv_pages_per_block
    if bkv_p != 128:
        raise ValueError("page mode requires num_kv_pages_per_block == 128")
    bq_sz = num_queries_per_block
    num_bkv_max = cdiv(pages_per_seq, bkv_p)
    num_page_cols = align_to(num_bkv_max * bkv_p, 128)
    num_page_sublanes = num_page_cols // 128
    # Cap bq_sz at long context or large bkv_sz so double-buffered page scores
    # f32[2, bq_sz, num_page_sublanes, 128] + bq buffers + vreg spill slots fit in 64 MiB VMEM.
    if num_page_sublanes >= 32 or page_size * bkv_p >= 16384:
        bq_sz = min(bq_sz, 64)
    bkv_sz = page_size * bkv_p // compression_ratio
    if bkv_sz % 128 != 0:
        raise ValueError(f"bkv block token span ({bkv_sz}) must be a multiple of 128.")

    T = q.shape[0]

    def _run_full_page_topk(_):
        if not is_tpu_runtime():
            cache_pages = cache_kv.reshape(-1, page_size, lkv_dim).astype(jnp.float32)
            q_f32 = q.astype(jnp.float32)
            w_f32 = indexer_weights[:T].astype(jnp.float32)
            t_idx = jnp.arange(T, dtype=jnp.int32)
            num_valid_s = jnp.clip(num_seqs.astype(jnp.int32), 0, max_num_seqs)
            seg = jnp.clip(
                jnp.searchsorted(cu_q_lens, t_idx, side="right").astype(jnp.int32) - 1,
                0,
                max(0, max_num_seqs - 1),
            )
            q_start = cu_q_lens[seg]
            q_end = cu_q_lens[seg + 1]
            q_len = q_end - q_start
            kv_len = seq_lens[seg]
            valid_q = (t_idx < cu_q_lens[num_valid_s]) & (t_idx >= q_start) & (t_idx < q_end) & (kv_len > 0)
            q_pos = kv_len - q_len + (t_idx - q_start)
            p_cols = jnp.arange(pages_per_seq, dtype=jnp.int32)
            pt_base = cu_kv_pages[seg]
            pt_end = cu_kv_pages[seg + 1]
            pt_unclipped = pt_base[:, None] + p_cols[None, :]
            pt_idx = jnp.clip(pt_unclipped, 0, max(0, page_indices.shape[0] - 1))
            phys_p = jnp.clip(page_indices[pt_idx], 0, max(0, cache_pages.shape[0] - 1))
            kv_p = cache_pages[phys_p]  # [T, pages_per_seq, page_size, D]
            dots = jnp.maximum(jnp.einsum("thd,tpmd->tphm", q_f32, kv_p), 0.0)
            tok_sc = jnp.einsum("tphm,th->tpm", dots, w_f32)
            tok_idx = p_cols[None, :, None] * page_size + jnp.arange(page_size, dtype=jnp.int32)[None, None, :]
            vis = (
                valid_q[:, None, None]
                & (pt_unclipped[:, :, None] < pt_end[:, None, None])
                & (tok_idx <= q_pos[:, None, None])
                & (tok_idx < kv_len[:, None, None])
            )
            tok_sc = jnp.where(vis, tok_sc, -jnp.inf)
            page_sc = jnp.max(tok_sc, axis=-1)
            top_v, top_i = jax.lax.top_k(page_sc, min(k_pages, pages_per_seq))
            res = jnp.where(top_v > -jnp.inf, top_i, -1).astype(jnp.int32)
            if res.shape[1] < k_pages:
                res = jnp.pad(res, ((0, 0), (0, k_pages - res.shape[1])), constant_values=-1)
            return res

        scores_init = jnp.full((T, num_page_sublanes, 128), -jnp.inf, dtype=jnp.float32)

        in_specs = [
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ]
        out_specs = pl.BlockSpec(memory_space=pltpu.HBM)

        use_fast_paged_scratch = (
            compression_ratio == 1
            and page_size == 128
            and bkv_p == 128
            and num_q_heads == 32
            and (bq_sz % 64 == 0)
            and cache_kv.dtype != jnp.uint8
            and os.environ.get("DSA_INDEXER_FAST_PAGED", "1") == "1"
        )
        scratch_shapes = [
            pltpu.VMEM(
                (2, 1, bkv_p * page_size_per_kv_packing, kv_packing, lkv_dim), cache_kv.dtype
            ),
            pltpu.VMEM((2, 1, bq_sz, num_q_heads, head_dim), q.dtype),
            pltpu.VMEM((2, 1, bq_sz, num_q_heads), prepared_indexer_weights.dtype),
            pltpu.VMEM((2, bq_sz, num_page_sublanes, 128), jnp.float32),
            pltpu.SemaphoreType.DMA((4, 2, 1)),
            pltpu.VMEM((bq_sz, bkv_sz), jnp.float32) if use_fast_paged_scratch else None,
        ]

        scalar_prefetches = (
            seq_lens,
            page_indices,
            cu_q_lens,
            cu_kv_pages,
            jnp.stack([jnp.int32(0), num_seqs.astype(jnp.int32)]),
            jnp.zeros((3,), jnp.int32),
            jnp.full((2,), -1, jnp.int32),
        )

        scope_name = f"StreamIdxPageTC-bq_{bq_sz}-bkvp_{bkv_p}"
        kernel = jax.named_scope(scope_name)(
            pl.pallas_call(
                functools.partial(
                    _scores_kernel,
                    compression_ratio=compression_ratio,
                    static_q_len=None,
                    bq_sz=bq_sz,
                    bkv_p=bkv_p,
                    seq_batch_size=1,
                    pages_per_seq=pages_per_seq,
                    page_pool_size=page_size,
                    num_bkv_max=num_bkv_max,
                ),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=len(scalar_prefetches),
                    in_specs=in_specs,
                    out_specs=out_specs,
                    grid=(num_seqs.astype(jnp.int32),),
                    scratch_shapes=scratch_shapes,
                ),
                compiler_params=pltpu.CompilerParams(
                    dimension_semantics=("arbitrary",),
                    vmem_limit_bytes=vmem_limit_bytes,
                    disable_bounds_checks=True,
                ),
                out_shape=jax.ShapeDtypeStruct(
                    shape=(T, num_page_sublanes, 128), dtype=jnp.float32
                ),
                input_output_aliases={len(scalar_prefetches) + 3: 0},
                name=scope_name,
            )
        )
        page_scores = kernel(*scalar_prefetches, q, prepared_indexer_weights, cache_kv, scores_init)

        page_scores = page_scores.reshape(T, num_page_cols)[:, :pages_per_seq]
        top_vals, top_idxs = jax.lax.top_k(page_scores, k_pages)
        return jnp.where(top_vals > -jnp.inf, top_idxs, -1).astype(jnp.int32)

    if compression_ratio == 1 and os.environ.get("DSA_STREAMIDX_EARLY_EXIT", "1") == "1":
        num_seqs_valid = jnp.clip(num_seqs.astype(jnp.int32), 0, max_num_seqs)
        active_seq_lens = jnp.where(
            jnp.arange(max_num_seqs, dtype=jnp.int32) < num_seqs_valid, seq_lens, 0
        )

        def _early_exit_pages(_):
            t_idx = jnp.arange(T, dtype=jnp.int32)
            seg = jnp.clip(
                jnp.searchsorted(cu_q_lens, t_idx, side="right").astype(jnp.int32) - 1,
                0,
                max(0, max_num_seqs - 1),
            )
            q_start = cu_q_lens[seg]
            q_end = cu_q_lens[seg + 1]
            q_len = q_end - q_start
            kv_len = seq_lens[seg]
            valid_q = (
                (t_idx < cu_q_lens[num_seqs_valid])
                & (t_idx >= q_start)
                & (t_idx < q_end)
                & (kv_len > 0)
            )
            q_pos = kv_len - q_len + (t_idx - q_start)
            max_vis_p = min(k_pages, pages_per_seq)
            num_vis_p = jnp.where(
                valid_q & (q_pos >= 0), jnp.clip(q_pos // page_size + 1, 0, max_vis_p), 0
            )
            pcols = jnp.arange(k_pages, dtype=jnp.int32)[None, :]
            return jnp.where(pcols < num_vis_p[:, None], pcols, -1).astype(jnp.int32)

        return jax.lax.cond(
            jnp.max(active_seq_lens) <= k_pages * page_size,
            _early_exit_pages,
            _run_full_page_topk,
            None,
        )

    return _run_full_page_topk(None)
