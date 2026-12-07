"""64-byte-aligned memory-mapped expert pack (PROMPK01, inspired by Sonapse-OMEGACORE
OMEGPK01) with lazy expert loading, bounded LRU cache, prefetch, SHA-256 block
validation, and explicit separate disk vs active resident RAM accounting.
"""
from __future__ import annotations

import hashlib
import json
import mmap
import struct
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from .pico import pack_i4, quantize_rowwise, unpack_i4

PROMPK_MAGIC = b"PROMPK01"
BLOCK_ALIGN = 64


class DiskPackFormatError(ValueError):
    """Raised when a PROMPK01 capsule fails header or SHA-256 block integrity checks."""


def _align64(n: int) -> int:
    return ((n + BLOCK_ALIGN - 1) // BLOCK_ALIGN) * BLOCK_ALIGN


def write_expert_pack(
    path: str | Path,
    resident_tensors: dict[str, np.ndarray],
    expert_blocks: dict[str, dict[str, np.ndarray]],
    precision_map: dict[str, str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize resident core + specialist expert blocks into a 64-byte-aligned PROMPK01 capsule."""
    precision_map = precision_map or {}
    all_blocks: dict[str, dict[str, np.ndarray]] = {"resident": resident_tensors, **expert_blocks}

    encoded_blocks: list[tuple[str, bytes, list[dict[str, Any]]]] = []
    for bname, tensors in all_blocks.items():
        b_chunks: list[bytes] = []
        t_descs: list[dict[str, Any]] = []
        off = 0
        default_dt = "f32" if bname == "resident" else precision_map.get(bname, "i4")
        for tname, arr in tensors.items():
            w = np.asarray(arr, dtype=np.float32)
            if w.ndim == 1:
                w = w[None, :]
            rows, cols = w.shape
            dt = precision_map.get(f"{bname}.{tname}", "f32" if rows == 1 else default_dt)
            if dt == "f32":
                raw = w.astype("<f4").tobytes()
                t_descs.append({"name": tname, "dtype": "f32", "shape": [rows, cols], "offset": off, "nbytes": len(raw)})
                b_chunks.append(raw)
                off += len(raw)
            elif dt == "f16":
                raw = w.astype("<f2").tobytes()
                t_descs.append({"name": tname, "dtype": "f16", "shape": [rows, cols], "offset": off, "nbytes": len(raw)})
                b_chunks.append(raw)
                off += len(raw)
            elif dt in ("i8", "i4"):
                bits = 8 if dt == "i8" else 4
                q, sc_f16 = quantize_rowwise(w, bits=bits)
                sc_b = sc_f16.tobytes()
                q_b = q.astype(np.int8).tobytes() if dt == "i8" else pack_i4(q)
                raw = sc_b + q_b
                t_descs.append({
                    "name": tname,
                    "dtype": dt,
                    "shape": [rows, cols],
                    "offset": off,
                    "nbytes": len(raw),
                    "scale_nbytes": len(sc_b),
                })
                b_chunks.append(raw)
                off += len(raw)
            else:
                raise ValueError(f"Unsupported codec {dt}")
        blob = b"".join(b_chunks)
        encoded_blocks.append((bname, blob, t_descs))

    # Two-pass layout so every block offset is exact relative to the 64-byte-aligned block region
    block_entries = []
    rel_off = 0
    padded_blobs: list[bytes] = []
    for bname, blob, t_descs in encoded_blocks:
        digest = hashlib.sha256(blob).hexdigest()
        block_entries.append({
            "block": bname,
            "rel_offset": rel_off,
            "byte_length": len(blob),
            "sha256": digest,
            "tensors": t_descs,
        })
        padded_len = _align64(len(blob))
        padded_blobs.append(blob + b"\x00" * (padded_len - len(blob)))
        rel_off += padded_len

    index_obj = {
        "format": "PROMPK01",
        "metadata": metadata or {},
        "blocks": block_entries,
    }
    index_bytes = json.dumps(index_obj, separators=(",", ":")).encode("utf-8")
    prefix = struct.pack("<8sII", PROMPK_MAGIC, len(index_bytes), 0) + index_bytes
    block_region_start = _align64(len(prefix))
    header_pad = b"\x00" * (block_region_start - len(prefix))
    full_file = prefix + header_pad + b"".join(padded_blobs)
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(full_file)
    return {
        "path": str(out_p),
        "total_disk_bytes": len(full_file),
        "file_sha256": hashlib.sha256(full_file).hexdigest(),
        "num_blocks": len(block_entries),
        "block_region_start": block_region_start,
    }


class DiskBackedExpertPack:
    """Read-only memory-mapped PROMPK01 expert bank with bounded LRU RAM cache,
    SHA-256 verification on first block touch, sequential/async prefetch, and telemetry.
    """

    def __init__(
        self,
        path: str | Path,
        max_cached_experts: int = 2,
        max_active_ram_bytes: int | None = None,
        enable_async_prefetch: bool = True,
    ) -> None:
        self.path = Path(path)
        self.max_cached_experts = max(1, int(max_cached_experts))
        self.max_active_ram_bytes = max_active_ram_bytes
        self._fh = self.path.open("rb")
        self.total_disk_bytes = self.path.stat().st_size
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)

        if self.total_disk_bytes < 16:
            raise DiskPackFormatError("PROMPK01 file too small")
        magic, idx_len, _flags = struct.unpack_from("<8sII", self._mm, 0)
        if magic != PROMPK_MAGIC:
            raise DiskPackFormatError(f"Invalid PROMPK01 magic {magic!r}")
        if 16 + idx_len > self.total_disk_bytes:
            raise DiskPackFormatError("Corrupt index length")

        self.index = json.loads(bytes(self._mm[16 : 16 + idx_len]).decode("utf-8"))
        self.block_region_start = _align64(16 + idx_len)
        self.blocks_meta: dict[str, dict[str, Any]] = {b["block"]: b for b in self.index["blocks"]}
        self._verified_blocks: set[str] = set()
        self._lru: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()
        self._executor = ThreadPoolExecutor(max_workers=1) if enable_async_prefetch else None
        self._prefetch_futures: dict[str, Future[dict[str, np.ndarray]]] = {}

        # Telemetry
        self.cache_hits = 0
        self.cache_misses = 0
        self.evictions = 0
        self.bytes_paged_from_disk = 0
        self.load_latencies_ms: list[float] = []

        # Resident block stays pinned
        self.resident = self._decode_block("resident")

    def _decode_block(self, block_name: str) -> dict[str, np.ndarray]:
        if block_name not in self.blocks_meta:
            raise KeyError(f"Unknown expert block {block_name!r}")
        t0 = time.perf_counter()
        bmeta = self.blocks_meta[block_name]
        start = self.block_region_start + int(bmeta["rel_offset"])
        end = start + int(bmeta["byte_length"])
        if end > self.total_disk_bytes:
            raise DiskPackFormatError(f"Block {block_name} exceeds file bounds")
        raw_block = bytes(self._mm[start:end])
        if block_name not in self._verified_blocks:
            if hashlib.sha256(raw_block).hexdigest() != bmeta["sha256"]:
                raise DiskPackFormatError(f"SHA-256 mismatch on block {block_name}")
            self._verified_blocks.add(block_name)

        out: dict[str, np.ndarray] = {}
        for td in bmeta["tensors"]:
            rows, cols = td["shape"]
            o, nb = int(td["offset"]), int(td["nbytes"])
            chunk = raw_block[o : o + nb]
            dt = td["dtype"]
            if dt == "f32":
                arr = np.frombuffer(chunk, dtype="<f4").astype(np.float32).reshape(rows, cols).copy()
            elif dt == "f16":
                arr = np.frombuffer(chunk, dtype="<f2").astype(np.float32).reshape(rows, cols).copy()
            elif dt in ("i8", "i4"):
                s_nb = int(td["scale_nbytes"])
                sc = np.frombuffer(chunk[:s_nb], dtype="<f2").astype(np.float32)
                q_raw = chunk[s_nb:]
                q = np.frombuffer(q_raw, dtype=np.int8) if dt == "i8" else unpack_i4(q_raw, rows * cols)
                arr = (q.astype(np.float32).reshape(rows, cols) * sc[:, None]).astype(np.float32)
            else:
                raise DiskPackFormatError(f"Unknown dtype {dt}")
            out[td["name"]] = arr
        self.bytes_paged_from_disk += len(raw_block)
        self.load_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        return out

    @staticmethod
    def _dict_nbytes(d: dict[str, np.ndarray]) -> int:
        return sum(int(v.nbytes) for v in d.values())

    @property
    def active_resident_ram_bytes(self) -> int:
        res_b = self._dict_nbytes(self.resident)
        cache_b = sum(self._dict_nbytes(v) for v in self._lru.values())
        return res_b + cache_b

    def prefetch(self, block_names: list[str]) -> None:
        for bname in block_names:
            if bname == "resident" or bname in self._lru or bname in self._prefetch_futures:
                continue
            if self._executor is not None:
                self._prefetch_futures[bname] = self._executor.submit(self._decode_block, bname)

    def get_expert(self, block_name: str) -> dict[str, np.ndarray]:
        if block_name == "resident":
            return self.resident
        if block_name in self._lru:
            self.cache_hits += 1
            self._lru.move_to_end(block_name)
            return self._lru[block_name]

        self.cache_misses += 1
        if block_name in self._prefetch_futures:
            decoded = self._prefetch_futures.pop(block_name).result()
        else:
            decoded = self._decode_block(block_name)

        self._lru[block_name] = decoded
        while len(self._lru) > self.max_cached_experts or (
            self.max_active_ram_bytes is not None
            and len(self._lru) > 1
            and self.active_resident_ram_bytes > self.max_active_ram_bytes
        ):
            self._lru.popitem(last=False)
            self.evictions += 1
        return decoded

    def telemetry(self) -> dict[str, Any]:
        total_req = self.cache_hits + self.cache_misses
        return {
            "total_disk_storage_bytes": self.total_disk_bytes,
            "active_resident_ram_bytes": self.active_resident_ram_bytes,
            "resident_pinned_bytes": self._dict_nbytes(self.resident),
            "cached_expert_names": list(self._lru.keys()),
            "max_cached_experts": self.max_cached_experts,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "hit_rate": (self.cache_hits / total_req) if total_req else 0.0,
            "evictions": self.evictions,
            "bytes_paged_from_disk": self.bytes_paged_from_disk,
            "mean_page_latency_ms": float(np.mean(self.load_latencies_ms)) if self.load_latencies_ms else 0.0,
        }

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fh is not None:
            self._fh.close()
            self._fh = None
