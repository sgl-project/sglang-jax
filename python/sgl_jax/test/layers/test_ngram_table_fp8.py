"""FP8 E4M3 PLE table: vLLM's ``ple_embedding_dtype = "float8_e4m3fn"`` format.

The checkpoint holds ``ngram_embedding.shard_<i>.weight`` as F8_E4M3 plus one
global ``ngram_embedding.weight_scale``; vLLM dequantizes gathered rows as
``rows.to(bf16) * scale.to(bf16)``. The host table keeps one byte per value and
dequantizes only the gathered rows. Synthetic shards, CPU only.
"""

import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import jax.numpy as jnp
import ml_dtypes
import numpy as np

from sgl_jax.srt.layers.ngram_table import (
    FP8_E4M3,
    NGramTable,
    fp8_dequant_lut,
    shard_placements,
)
from sgl_jax.test.layers.test_ngram_table import (
    DIM,
    HEADS,
    PLE_EMBED_DIM,
    PREFIX,
    SPLIT_PARTS,
    _Config,
    _params,
)
from sgl_jax.test.test_utils import CustomTestCase

FP8_MAX = 448.0


class _Fp8Config(_Config):
    ple_embedding_dtype = "float8_e4m3fn"


def _save_raw(path, tensors):
    """Minimal safetensors writer: numpy's backend has no FP8 dtype.

    tensors: name -> (safetensors dtype tag, shape, raw bytes).
    """
    header, offset = {}, 0
    for name, (tag, shape, raw) in tensors.items():
        header[name] = {
            "dtype": tag,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
    blob = json.dumps(header).encode()
    blob += b" " * (-len(blob) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)) + blob)
        for _, _, raw in tensors.values():
            f.write(raw)


def _quantize(x_bf16, scale):
    """Qwen's FP8 PLE recipe, written independently of the module under test:
    q = fp8(clip(bf16(x / scale), -448, 448))."""
    s = np.float32(ml_dtypes.bfloat16(scale))
    y = (x_bf16.astype(np.float32) / s).astype(ml_dtypes.bfloat16).astype(np.float32)
    return np.clip(y, -FP8_MAX, FP8_MAX).astype(ml_dtypes.float8_e4m3fn)


def _reference_rows(padded, seed=0):
    """bf16 rows with a realistic spread: mostly small, a few large, some zeros."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((padded, DIM)).astype(np.float32) * 0.02
    x[rng.random((padded, DIM)) < 0.01] *= 40.0
    x[rng.random((padded, DIM)) < 0.01] = 0.0
    return x.astype(ml_dtypes.bfloat16)


def _write_fp8_checkpoint(
    directory,
    params,
    *,
    scale_tag="BF16",
    drop_scale=False,
    mixed=False,
    bf16=False,
    single_file=False,
):
    """bf16 reference table + its FP8 checkpoint, sharded as the exporter does."""
    padded = ((params.total_vocab_size + 127) // 128) * 128
    ref = _reference_rows(padded)
    amax = float(np.abs(ref.astype(np.float32)).max())
    scale = float(np.float32(ml_dtypes.bfloat16(np.float32(amax) / np.float32(FP8_MAX))))
    q = _quantize(ref, scale)
    shard_rows = padded // SPLIT_PARTS
    files = {}
    if single_file:  # every shard in one file, stored in reverse shard order
        order = range(SPLIT_PARTS)[::-1]
        tensors = {
            f"{PREFIX}.ngram_embedding.shard_{i}.weight": (
                "F8_E4M3",
                (shard_rows, DIM),
                q[i * shard_rows : (i + 1) * shard_rows].tobytes(),
            )
            for i in order
        }
        path = Path(directory) / "ple.safetensors"
        _save_raw(path, tensors)
        files = {name: str(path) for name in tensors}
    for index in range(SPLIT_PARTS if not single_file else 0):
        rows = slice(index * shard_rows, (index + 1) * shard_rows)
        name = f"{PREFIX}.ngram_embedding.shard_{index}.weight"
        as_bf16 = bf16 or (mixed and index == SPLIT_PARTS - 1)
        tag, raw = ("BF16", ref[rows].tobytes()) if as_bf16 else ("F8_E4M3", q[rows].tobytes())
        path = Path(directory) / f"ple_{index}.safetensors"
        _save_raw(path, {name: (tag, (shard_rows, DIM), raw)})
        files[name] = str(path)
    extra = {}
    for short, value in (
        ("layer_multipliers", params.multipliers),
        ("ngram_heads_vocab_sizes", params.sizes),
        ("ngram_heads_offsets", params.offsets),
    ):
        arr = np.asarray(value, np.int64)
        extra[f"{PREFIX}.{short}"] = ("I64", arr.shape, arr.tobytes())
    if not drop_scale:
        dtype = {"BF16": ml_dtypes.bfloat16, "F32": np.float32}[scale_tag]
        extra[f"{PREFIX}.ngram_embedding.weight_scale"] = (
            scale_tag,
            (1,),
            np.array([scale], dtype).tobytes(),
        )
    path = Path(directory) / "extra.safetensors"
    _save_raw(path, extra)
    files.update({name: str(path) for name in extra})
    return files, ref, q, scale


def _vllm_dequant(codes, scale):
    """vLLM's Qwen4ExpPLEFp8EmbeddingMethod.dequantize, in jax:
    embeddings.to(bf16) * weight_scale.to(bf16)."""
    rows = jnp.asarray(codes.view(ml_dtypes.float8_e4m3fn)).astype(jnp.bfloat16)
    return np.asarray(rows * jnp.asarray(np.float32(scale)).astype(jnp.bfloat16))


class TestFp8DequantTable(CustomTestCase):
    def test_lut_is_vllms_dequant_for_every_code(self):
        codes = np.arange(256, dtype=np.uint8)
        for scale in (0.00512695, 1.0, 3.0e-5, 117.5):
            with self.subTest(scale=scale):
                want = _vllm_dequant(codes, scale).view(np.uint16)
                got = fp8_dequant_lut(scale)
                finite = np.isfinite(codes.view(ml_dtypes.float8_e4m3fn).astype(np.float32))
                np.testing.assert_array_equal(got[finite], want[finite])
                # 0x7f / 0xff are E4M3's NaNs; they never come out of the quantizer.
                self.assertTrue(
                    np.isnan(got[~finite].view(ml_dtypes.bfloat16).astype(np.float32)).all()
                )


class TestFp8LoadAndGather(CustomTestCase):
    def test_gather_matches_vllm_and_bf16_within_fp8_bound(self):
        params = _params()
        for scale_tag in ("BF16", "F32"):
            with self.subTest(scale_tag=scale_tag), tempfile.TemporaryDirectory() as d:
                files, ref, q, scale = _write_fp8_checkpoint(d, params, scale_tag=scale_tag)
                table = NGramTable.from_safetensors(files, _Fp8Config())
                self.assertEqual(table.storage, FP8_E4M3)
                self.assertEqual(table.data.dtype, np.uint8)
                self.assertEqual(table.data.nbytes, table.padded_rows * DIM)
                self.assertEqual(table.scale, scale)
                np.testing.assert_array_equal(table.data, q.view(np.uint8))

                rng = np.random.default_rng(3)
                ids = rng.integers(0, table.rows, size=(64, HEADS)).astype(np.int32)
                ids[0] = [0, table.rows - 1, table.padded_rows // SPLIT_PARTS, 1]
                got = table.gather(ids)
                self.assertEqual(got.dtype, ml_dtypes.bfloat16)
                self.assertEqual(got.shape, (64, PLE_EMBED_DIM))
                # Bit-exact with vLLM's dequantization of the same bytes.
                want = _vllm_dequant(q.view(np.uint8)[ids], scale).reshape(64, PLE_EMBED_DIM)
                np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))
                # And within E4M3's bound of the bf16 rows: half an ulp (2^-4
                # relative) for normals, half the subnormal step (2^-10 * scale)
                # below 2^-6 * scale, plus the two bf16 roundings.
                x = ref[ids].reshape(64, PLE_EMBED_DIM).astype(np.float32)
                err = np.abs(got.astype(np.float32) - x)
                bound = np.abs(x) * (2.0**-4 + 2.0**-7) + scale * 2.0**-10 * 1.01
                self.assertTrue((err <= bound).all(), float((err - bound).max()))
                cos = (got.astype(np.float32) * x).sum() / (
                    np.linalg.norm(got.astype(np.float32)) * np.linalg.norm(x)
                )
                self.assertGreater(cos, 0.999)

    def test_threaded_gather_and_reused_out_buffer(self):
        from sgl_jax.srt.layers import ngram_table as mod

        params = _params()
        with tempfile.TemporaryDirectory() as d:
            files, *_ = _write_fp8_checkpoint(d, params)
            table = NGramTable.from_safetensors(files, _Fp8Config())
            ids = np.random.default_rng(1).integers(0, table.rows, size=(4096, HEADS))
            ids = ids.astype(np.int32)
            self.assertGreater(mod._thread_count(ids.size), 1)
            threaded = table.gather(ids).view(np.uint16).copy()
            with patch.object(mod, "_ROWS_PER_THREAD", 1 << 40):
                single = table.gather(ids).view(np.uint16).copy()
            np.testing.assert_array_equal(threaded, single)
            out = np.empty((4096, HEADS, DIM), np.uint16)
            got = table.gather(ids, out=out)
            self.assertTrue(np.shares_memory(got, out))
            np.testing.assert_array_equal(got.view(np.uint16), threaded)

    def test_shards_sharing_one_file_in_any_order(self):
        params = _params()
        with tempfile.TemporaryDirectory() as d:
            files, _, q, scale = _write_fp8_checkpoint(d, params, single_file=True)
            self.assertEqual(len(set(files[n] for n in files if ".shard_" in n)), 1)
            table = NGramTable.from_safetensors(files, _Fp8Config())
            self.assertEqual((table.storage, table.scale), (FP8_E4M3, scale))
            np.testing.assert_array_equal(table.data, q.view(np.uint8))
        with tempfile.TemporaryDirectory() as d:
            files, _, q, scale = _write_fp8_checkpoint(d, params, scale_tag="F32")
            table = NGramTable.from_safetensors(files, _Fp8Config())
            self.assertEqual(table.scale, scale)
            np.testing.assert_array_equal(table.data, q.view(np.uint8))

    def test_validation(self):
        params = _params()
        with tempfile.TemporaryDirectory() as d:
            files, *_ = _write_fp8_checkpoint(d, params)
            # FP8 shards need the config to say so (vLLM selects the format there too).
            with self.assertRaisesRegex(ValueError, "ple_embedding_dtype"):
                NGramTable.from_safetensors(files, _Config())

            class Bad(_Config):
                ple_embedding_dtype = "nvfp4"

            with self.assertRaisesRegex(ValueError, "not supported"):
                NGramTable.from_safetensors(files, Bad())
        with tempfile.TemporaryDirectory() as d:
            files, *_ = _write_fp8_checkpoint(d, params, drop_scale=True)
            with self.assertRaisesRegex(KeyError, "weight_scale"):
                NGramTable.from_safetensors(files, _Fp8Config())
        with tempfile.TemporaryDirectory() as d:
            files, *_ = _write_fp8_checkpoint(d, params, mixed=True)
            with self.assertRaisesRegex(ValueError, "must all be F8_E4M3"):
                NGramTable.from_safetensors(files, _Fp8Config())
        with tempfile.TemporaryDirectory() as d:
            files, *_ = _write_fp8_checkpoint(d, params, bf16=True)
            with self.assertRaisesRegex(ValueError, "shards are bfloat16"):
                NGramTable.from_safetensors(files, _Fp8Config())
        table = NGramTable(params, DIM, storage=FP8_E4M3, scale=0.5)
        placement = shard_placements(table.padded_rows, SPLIT_PARTS)[0]
        with self.assertRaisesRegex(ValueError, "do not fit"):
            table.load_shard(placement, np.zeros((placement.rows, DIM), np.uint16))
        for kwargs in ({"storage": FP8_E4M3}, {"scale": 1.0}, {"storage": "int8", "scale": 1.0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                NGramTable(params, DIM, **kwargs)
        for scale in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                NGramTable(params, DIM, storage=FP8_E4M3, scale=scale)


if __name__ == "__main__":
    unittest.main()
