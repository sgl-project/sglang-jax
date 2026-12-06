"""Host-resident PLE table: 320,001,446 rows x 160 bf16 = 95.4 GiB.

It does not fit in v6e HBM, and XLA:TPU cannot gather from a pinned_host
array, so the host gathers 16 rows per token and only [T, 16*160] crosses to
the device. The gather is memory-latency-bound, so _thread_count scales the
thread count with the row count.

The table can also be stored as FP8 E4M3 with one global scale (vLLM's
``ple_embedding_dtype = "float8_e4m3fn"`` checkpoint format, the bytes Qwen's
FP8 release ships): host RAM then holds 1 byte per value and :meth:`gather`
dequantizes only the gathered rows, through a 256-entry table that reproduces
vLLM's ``bf16(bf16(row) * bf16(scale))`` bit for bit.
"""

from __future__ import annotations

import json
import logging
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import ml_dtypes
import numpy as np

from sgl_jax.srt.layers.ngram_embedding import NGramHashParams, build_hash_params

logger = logging.getLogger(__name__)

_ROWS_PER_THREAD = 1024  # 128 rows -> 1t, 4,096 -> 4t, 131,072 -> 32t
_MAX_THREADS = 32  # past this the box fights itself

BF16 = "bfloat16"
FP8_E4M3 = "float8_e4m3fn"
_STORAGE_NUMPY = {BF16: np.uint16, FP8_E4M3: np.uint8}


def _thread_count(rows: int, cap: int | None = None) -> int:
    cap = _MAX_THREADS if cap is None else cap
    return max(1, min(cap, rows // _ROWS_PER_THREAD))


@dataclass(frozen=True)
class ShardPlacement:
    """Where checkpoint shard ``index`` lands in the full table."""

    index: int
    start: int
    rows: int


def shard_placements(total_rows: int, split_parts: int) -> list[ShardPlacement]:
    """Row range of every ``ngram_embedding.shard_{i}.weight``.

    ``total_rows`` is the padded height: the exporter shards after padding.
    """
    if split_parts <= 0:
        raise ValueError(f"split_ngram_parts must be positive, got {split_parts}")
    shard_size = (total_rows + split_parts - 1) // split_parts
    out = []
    for i in range(split_parts):
        start = i * shard_size
        rows = max(0, min(shard_size, total_rows - start))
        if rows:
            out.append(ShardPlacement(index=i, start=start, rows=rows))
    return out


class NGramTable:
    """data [padded_rows, dim] uint16 (bf16 bits) or uint8 (FP8 E4M3 bits) --
    numpy has neither dtype natively and the gather is pure byte movement;
    :meth:`gather` returns bfloat16 either way."""

    def __init__(
        self,
        params: NGramHashParams,
        dim: int,
        padded_rows: int | None = None,
        *,
        storage: str = BF16,
        scale: float | None = None,
    ):
        self.params = params
        self.dim = int(dim)
        self.rows = int(params.total_vocab_size)
        self.padded_rows = int(padded_rows) if padded_rows else self.rows
        if self.padded_rows < self.rows:
            raise ValueError(
                f"padded_rows {self.padded_rows} is smaller than the table's {self.rows}"
            )
        if storage not in _STORAGE_NUMPY:
            raise ValueError(f"N-gram table storage must be one of {sorted(_STORAGE_NUMPY)}")
        self.storage = storage
        self.scale: float | None = None
        self._lut: np.ndarray | None = None  # [256] uint16, FP8 code -> bf16 bits
        if storage == FP8_E4M3:
            if scale is None:
                raise ValueError("an FP8 N-gram table needs its global scale")
            self.set_scale(scale)
        elif scale is not None:
            raise ValueError("only an FP8 N-gram table takes a scale")
        self.data = np.zeros((self.padded_rows, self.dim), dtype=_STORAGE_NUMPY[storage])
        self._pool: ThreadPoolExecutor | None = None
        logger.info(
            "N-gram table allocated (%s): %s rows x %d = %.1f GiB host RAM",
            storage,
            f"{self.padded_rows:,}",
            self.dim,
            self.data.nbytes / 2**30,
        )

    def set_scale(self, scale: float) -> None:
        """Install the FP8 global scale and its dequantization table."""
        scale_bf16 = np.float32(ml_dtypes.bfloat16(scale))
        if not np.isfinite(scale_bf16) or scale_bf16 <= 0:
            raise ValueError(f"FP8 N-gram table scale must be finite and positive, got {scale}")
        self.scale = float(scale_bf16)
        self._lut = fp8_dequant_lut(self.scale)

    # -- gather --------------------------------------------------------------

    def gather(self, ids: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        """ids [T, HEADS] -> [T, HEADS*dim] bf16, the batch's ple_embeddings.

        bf16 not uint16: device_array would otherwise put an integer array on
        the device and key_proj would matmul the bit patterns. ``out``, if
        given, is [T, HEADS, dim] uint16 and is reused across steps. An FP8
        table dequantizes the gathered rows only.
        """
        ids = np.asarray(ids)
        if ids.ndim != 2 or ids.shape[1] != self.params.ngram_heads:
            raise ValueError(f"ids must be [T, {self.params.ngram_heads}], got {tuple(ids.shape)}")
        num_tokens, heads = ids.shape  # T, HEADS
        if out is None:
            out = np.empty((num_tokens, heads, self.dim), np.uint16)  # [T, HEADS, dim]
        flat_ids = ids.reshape(-1)  # [T*HEADS]
        flat_out = out.reshape(-1, self.dim)  # [T*HEADS, dim]

        if self._lut is None:

            def work(lo: int, hi: int) -> None:
                np.take(self.data, flat_ids[lo:hi], axis=0, out=flat_out[lo:hi])

        else:
            lut = self._lut

            def work(lo: int, hi: int) -> None:
                codes = np.take(self.data, flat_ids[lo:hi], axis=0)  # [n, dim] uint8
                np.take(lut, codes, out=flat_out[lo:hi])

        nthreads = _thread_count(flat_ids.shape[0])
        if nthreads == 1:
            work(0, flat_ids.shape[0])
        else:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(
                    max_workers=_MAX_THREADS, thread_name_prefix="ngram-gather"
                )
            bounds = np.linspace(0, flat_ids.shape[0], nthreads + 1).astype(int)
            list(  # np.take drops the GIL, so these actually overlap
                self._pool.map(lambda k: work(bounds[k], bounds[k + 1]), range(nthreads))
            )
        return out.reshape(num_tokens, heads * self.dim).view(ml_dtypes.bfloat16)

    # -- checkpoint ----------------------------------------------------------

    def load_shard(self, placement: ShardPlacement, weight: np.ndarray) -> None:
        """Copy one checkpoint shard into its row range. The shard must already
        be in the table's storage format: a cast would reinterpret its bits."""
        if weight.shape != (placement.rows, self.dim):
            raise ValueError(
                f"shard {placement.index}: expected {(placement.rows, self.dim)}, "
                f"got {tuple(weight.shape)}"
            )
        if weight.dtype.itemsize != self.data.dtype.itemsize:
            raise ValueError(
                f"shard {placement.index}: {weight.dtype} rows do not fit a {self.storage} table"
            )
        dst = self.data[placement.start : placement.start + placement.rows]  # [rows, dim]
        dst[:] = weight.view(self.data.dtype) if weight.dtype != self.data.dtype else weight

    @classmethod
    def from_safetensors(
        cls,
        weight_files: dict[str, str | Path],
        config,
        *,
        ple_dense_layer_id: int = 0,
        prefix: str = "model.language_model.layers.1.ple.ple_embedding",
    ) -> NGramTable:
        """Stream the shards into RAM. ``weight_files`` is the checkpoint
        index's weight_map (tensor name -> safetensors file)."""
        from safetensors import safe_open

        params = build_hash_params(
            ngram_size=config.ngram_size,
            heads_per_ngram=config.heads_per_ngram,
            vocab_size=config.vocab_size,
            ngram_vocab_size_base=config.ngram_vocab_size_base,
            eos_token_id=_eos_token_id(config),
            ple_dense_layer_id=ple_dense_layer_id,
        )
        divisor = int(config.make_ngram_vocab_size_divisible_by)  # 128
        padded = ((params.total_vocab_size + divisor - 1) // divisor) * divisor  # 320,001,536
        dim = int(config.ple_embed_dim) // params.ngram_heads  # 2560 // 16 = 160

        # Group by file so each one is opened once, in index order.
        placements = shard_placements(padded, int(config.split_ngram_parts))
        by_file: dict[str, list[ShardPlacement]] = {}
        for p in placements:
            name = f"{prefix}.ngram_embedding.shard_{p.index}.weight"
            if name not in weight_files:
                raise KeyError(f"checkpoint is missing {name}")
            by_file.setdefault(str(weight_files[name]), []).append(p)

        storage = _checkpoint_storage(by_file, prefix, getattr(config, "ple_embedding_dtype", None))
        scale = _read_fp8_scale(weight_files, prefix) if storage == FP8_E4M3 else None
        table = cls(params, dim, padded_rows=padded, storage=storage, scale=scale)

        done = 0
        for path, group in by_file.items():
            if storage == BF16:
                with safe_open(path, framework="np") as f:
                    for p in group:
                        table.load_shard(
                            p, f.get_tensor(f"{prefix}.ngram_embedding.shard_{p.index}.weight")
                        )
                        done += 1
            else:
                # safetensors' numpy backend has no FP8 dtype: read the raw
                # bytes straight into the row range, with no staging copy.
                header, base = _safetensors_header(path)
                with open(path, "rb", buffering=0) as f:
                    for p in group:
                        name = f"{prefix}.ngram_embedding.shard_{p.index}.weight"
                        info = header[name]
                        if info["dtype"] != "F8_E4M3" or tuple(info["shape"]) != (p.rows, dim):
                            raise ValueError(
                                f"{name}: expected F8_E4M3 {(p.rows, dim)}, "
                                f"got {info['dtype']} {tuple(info['shape'])}"
                            )
                        start, end = info["data_offsets"]
                        dst = table.data[p.start : p.start + p.rows]
                        if end - start != dst.nbytes:
                            raise ValueError(f"{name}: {end - start} bytes, expected {dst.nbytes}")
                        _readinto_exact(f, base + start, memoryview(dst.reshape(-1)), name)
                        done += 1
            logger.info("N-gram table: %d/%d shards", done, len(placements))

        table.verify_against_checkpoint(weight_files, prefix=prefix)
        return table

    def verify_against_checkpoint(self, weight_files, *, prefix: str) -> None:
        """Check the derived hash layout against the exporter's buffers. A wrong
        multiplier would silently read valid but wrong rows."""
        from safetensors import safe_open

        expected = {
            "layer_multipliers": self.params.multipliers,
            "ngram_heads_vocab_sizes": self.params.sizes,
            "ngram_heads_offsets": self.params.offsets,
        }
        for short, derived in expected.items():
            name = f"{prefix}.{short}"
            path = weight_files.get(name)
            if path is None:
                logger.warning("checkpoint has no %s; keeping the derived values", name)
                continue
            with safe_open(str(path), framework="np") as f:
                shipped = np.asarray(f.get_tensor(name), dtype=np.int64)
            if not np.array_equal(shipped, derived):
                bad = int(np.argmax(shipped != derived))
                raise ValueError(
                    f"{name} does not match the derived hash layout at index {bad}: "
                    f"checkpoint {shipped[bad]} vs derived {derived[bad]}. "
                    "Every N-gram lookup would silently read the wrong row."
                )


def fp8_dequant_lut(scale: float) -> np.ndarray:
    """[256] uint16: bf16 bits of ``bf16(bf16(fp8(code)) * bf16(scale))``.

    vLLM's FP8 PLE dequantization is ``rows.to(bf16) * scale.to(bf16)``: the
    E4M3 -> bf16 cast is exact and the bf16 product rounds the exact float32
    product to nearest even, which is what this table holds.
    """
    codes = np.arange(256, dtype=np.uint8).view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    scale_bf16 = np.float32(ml_dtypes.bfloat16(scale))
    return (codes * scale_bf16).astype(ml_dtypes.bfloat16).view(np.uint16)


def _safetensors_header(path: str | Path) -> tuple[dict, int]:
    """(tensor name -> {dtype, shape, data_offsets}, byte offset of the data)."""
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    return header, 8 + length


def _readinto_exact(f, offset: int, view: memoryview, name: str) -> None:
    f.seek(offset)
    view = view.cast("B")
    got = 0
    while got < len(view):
        n = f.readinto(view[got:])
        if not n:
            raise ValueError(f"{name}: file ended after {got} of {len(view)} bytes")
        got += n


def _checkpoint_storage(by_file: dict, prefix: str, configured: str | None) -> str:
    """The shards' storage format, which must be one format throughout and
    agree with ``ple_embedding_dtype`` when the config names one."""
    if configured is not None and configured not in _STORAGE_NUMPY:
        raise ValueError(
            f"ple_embedding_dtype {configured!r} is not supported for the N-gram table; "
            f"expected one of {sorted(_STORAGE_NUMPY)}"
        )
    tags = set()
    for path, group in by_file.items():
        header, _ = _safetensors_header(path)
        for p in group:
            tags.add(header[f"{prefix}.ngram_embedding.shard_{p.index}.weight"]["dtype"])
    if "F8_E4M3" in tags and len(tags) != 1:
        raise ValueError(f"N-gram table shards must all be F8_E4M3 or none, got {sorted(tags)}")
    # Anything else is loaded as bf16 bits, as before FP8 tables existed.
    storage = FP8_E4M3 if "F8_E4M3" in tags else BF16
    if storage == FP8_E4M3 and configured != FP8_E4M3:
        raise ValueError(
            "the N-gram table shards are F8_E4M3 but the config does not set "
            "ple_embedding_dtype = 'float8_e4m3fn'"
        )
    if configured is not None and configured != storage:
        raise ValueError(f"ple_embedding_dtype is {configured!r} but the shards are {storage}")
    return storage


def _read_fp8_scale(weight_files, prefix: str) -> float:
    """The FP8 table's one global scale (BF16 or F32, one element)."""
    name = f"{prefix}.ngram_embedding.weight_scale"
    path = weight_files.get(name)
    if path is None:
        raise KeyError(f"FP8 N-gram table checkpoint is missing {name}")
    header, base = _safetensors_header(path)
    info = header[name]
    dtypes = {"BF16": ml_dtypes.bfloat16, "F32": np.float32}
    if info["dtype"] not in dtypes or int(np.prod(info["shape"], dtype=np.int64)) != 1:
        raise ValueError(
            f"{name} must be one BF16 or F32 value, got {info['dtype']} {info['shape']}"
        )
    start, end = info["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + start)
        raw = f.read(end - start)
    return float(np.frombuffer(raw, dtype=dtypes[info["dtype"]])[0])


def _eos_token_id(config) -> int:
    eos = getattr(config, "eos_token_id", None)
    if isinstance(eos, (list, tuple)):
        eos = eos[0]
    if eos is None:
        raise ValueError("config has no eos_token_id; the N-gram hash needs it as a barrier")
    return int(eos)


# -- process-global handle: one 95 GiB table per process ---------------------

_TABLE: NGramTable | None = None


def set_ngram_table(table: NGramTable | None) -> None:
    """Install the table for the scheduler's host-side lookup. Call once at
    weight load; ``None`` uninstalls it."""
    global _TABLE
    _TABLE = table


def get_ngram_table() -> NGramTable | None:
    """The installed table, or None for every model without a PLE layer."""
    return _TABLE


__all__ = [
    "BF16",
    "FP8_E4M3",
    "NGramTable",
    "fp8_dequant_lut",
    "ShardPlacement",
    "get_ngram_table",
    "set_ngram_table",
    "shard_placements",
]
