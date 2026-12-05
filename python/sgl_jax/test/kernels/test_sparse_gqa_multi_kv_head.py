"""Sparse GQA attention with more than one KV head per device.

At TP=1 (one chip) Qwen4's two KV heads share a device, so the fused cache's
head axes hold [K0, V0, K1, V1]. The kernel runs once per KV head over that
head's query group; this checks it against the reference, which shares no
index arithmetic with the kernel.
"""

import unittest

import jax.numpy as jnp
import numpy as np

from sgl_jax.srt.kernels.qsa.ref import sparse_gqa_attention_ref
from sgl_jax.srt.kernels.qsa.sparse_gqa_attention import sparse_gqa_attention

RATIO, PAGE_SIZE, PAGES_PER_SEQ, HEAD_DIM = 4, 16, 4, 128


def _case(n_kv_heads, heads_per_kv, seq_lens, k_blocks, dtype, seed=0):
    rng = np.random.default_rng(seed)
    n_seqs = len(seq_lens)
    n_pages = 1 + n_seqs * PAGES_PER_SEQ
    table = rng.permutation(np.arange(1, n_pages))[: n_seqs * PAGES_PER_SEQ]
    table = table.reshape(n_seqs, PAGES_PER_SEQ).astype(np.int32)
    k = rng.standard_normal((n_pages, PAGE_SIZE, n_kv_heads, HEAD_DIM)).astype(np.float32)
    v = rng.standard_normal((n_pages, PAGE_SIZE, n_kv_heads, HEAD_DIM)).astype(np.float32)
    k = np.asarray(jnp.asarray(k, dtype).astype(jnp.float32))
    v = np.asarray(jnp.asarray(v, dtype).astype(jnp.float32))
    # the pool's layout: [..., K0, V0, K1, V1, ...] split as (heads*2 // packing, packing)
    packing = 4 // jnp.dtype(dtype).itemsize
    kv = np.stack([k, v], axis=3).reshape(n_pages, PAGE_SIZE, n_kv_heads * 2, HEAD_DIM)
    cache = jnp.asarray(kv, dtype).reshape(
        n_pages, PAGE_SIZE, n_kv_heads * 2 // packing, packing, HEAD_DIM
    )
    # one decode query per request, at its last position
    positions = np.asarray([s - 1 for s in seq_lens], np.int32)
    token_to_req = np.arange(n_seqs, dtype=np.int32)
    block_ids = np.full((n_seqs, k_blocks), -1, np.int32)
    for t, pos in enumerate(positions):
        closed = (pos + 1) // RATIO
        pick = rng.permutation(closed)[: min(k_blocks, closed)]
        block_ids[t, : len(pick)] = pick
    q = rng.standard_normal((n_seqs, n_kv_heads * heads_per_kv, HEAD_DIM)).astype(np.float32)
    q = jnp.asarray(q, dtype)
    return q, block_ids, positions, token_to_req, table, cache, k, v


class TestMultiKvHead(unittest.TestCase):
    def _check(self, n_kv_heads, heads_per_kv, dtype):
        q, blk, pos, t2r, table, cache, k, v = _case(
            n_kv_heads, heads_per_kv, seq_lens=[37, 61, 9], k_blocks=6, dtype=dtype
        )
        scale = HEAD_DIM**-0.5
        got = sparse_gqa_attention(
            q,
            jnp.asarray(blk),
            jnp.asarray(pos),
            jnp.asarray(t2r),
            jnp.asarray(table),
            cache,
            sm_scale=scale,
            ratio=RATIO,
            interpret=True,
        )
        want = sparse_gqa_attention_ref(
            q.astype(jnp.float32),
            jnp.asarray(blk),
            jnp.asarray(pos),
            jnp.asarray(k),
            jnp.asarray(v),
            jnp.asarray(table),
            jnp.asarray(t2r),
            compress_ratio=RATIO,
            sm_scale=scale,
        )
        self.assertEqual(got.shape, want.shape)
        err = float(jnp.max(jnp.abs(got - want)) / jnp.max(jnp.abs(want)))
        self.assertLess(err, 1e-5 if dtype == jnp.float32 else 2e-2, (n_kv_heads, dtype, err))

    def test_one_kv_head_is_unchanged(self):
        self._check(1, 4, jnp.float32)

    def test_two_kv_heads_fp32(self):
        self._check(2, 8, jnp.float32)

    def test_four_kv_heads_fp32(self):
        self._check(4, 2, jnp.float32)

    def test_two_kv_heads_bf16_packed(self):
        self._check(2, 8, jnp.bfloat16)

    def test_query_heads_must_split_over_kv_heads(self):
        q, blk, pos, t2r, table, cache, _, _ = _case(2, 3, [20], 2, jnp.float32)
        with self.assertRaisesRegex(ValueError, "do not split"):
            sparse_gqa_attention(
                q[:, :5],
                jnp.asarray(blk),
                jnp.asarray(pos),
                jnp.asarray(t2r),
                jnp.asarray(table),
                cache,
                sm_scale=1.0,
                ratio=RATIO,
                interpret=True,
            )


if __name__ == "__main__":
    unittest.main()
