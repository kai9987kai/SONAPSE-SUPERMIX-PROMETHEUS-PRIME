"""Multi-runtime .pico v1 & v2 container reader/writer, migration tooling, and
compatible PyTorch, NumPy, C99 (FP32, PACKED, MMAP_STREAM), and WASM bridges.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import mmap
import struct
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover - allows completely PyTorch-free NumPy/C99 standalone deployments
    torch = None  # type: ignore[assignment]

MAGIC_V1 = b"PICO"
MAGIC_V2 = b"PIC2"
VERSION_V1 = 1
MAX_HEADER = 65536
MAX_DIM = 1 << 16
DTYPE_BYTES = {"i8": 1.0, "i4": 0.5, "f16": 2.0, "f32": 4.0}
PIC2_GRU_NAMES = ("w_ih", "w_hh", "b_ih", "b_hh", "head_w", "head_b")
PIC2_CODE_TO_BITS = {2: 2, 3: 3, 4: 4, 8: 8, 16: 16, 32: 32}


class PicoFormatError(ValueError):
    """Raised when a .pico v1 or v2 file violates format or SHA-256 invariants."""


def pack_i4(q: np.ndarray) -> bytes:
    flat = np.asarray(q, dtype=np.int8).ravel()
    if flat.size % 2 == 1:
        flat = np.concatenate([flat, np.zeros(1, dtype=np.int8)])
    lo = (flat[0::2].astype(np.int16) & 0x0F).astype(np.uint8)
    hi = ((flat[1::2].astype(np.int16) & 0x0F) << 4).astype(np.uint8)
    return (lo | hi).tobytes()


def unpack_i4(buf: bytes | memoryview, n: int) -> np.ndarray:
    b = np.frombuffer(buf, dtype=np.uint8)
    lo = (b & 0x0F).astype(np.int8)
    hi = (b >> 4).astype(np.int8)
    v = np.empty(b.size * 2, dtype=np.int8)
    v[0::2] = lo
    v[1::2] = hi
    v[v > 7] -= 16
    return v[:n]


def pack_bitstream_signed(q: np.ndarray, bits: int) -> bytes:
    """Pack signed integers in [-2^(b-1), 2^(b-1)-1] as LSB-first bitstream (.pico v2)."""
    flat = np.asarray(q, dtype=np.int16).ravel()
    mask = (1 << bits) - 1
    codes = (flat & mask).astype(np.uint16)
    total_bits = flat.size * bits
    out = np.zeros((total_bits + 7) // 8, dtype=np.uint8)
    bit_pos = 0
    for val in codes:
        for b in range(bits):
            if (int(val) >> b) & 1:
                out[bit_pos >> 3] |= 1 << (bit_pos & 7)
            bit_pos += 1
    return out.tobytes()


def unpack_bitstream_signed(buf: bytes | memoryview, n: int, bits: int) -> np.ndarray:
    b_arr = np.frombuffer(buf, dtype=np.uint8)
    out = np.zeros(n, dtype=np.int8)
    sign_bit = 1 << (bits - 1)
    full = 1 << bits
    bit_pos = 0
    for i in range(n):
        val = 0
        for b in range(bits):
            if (int(b_arr[bit_pos >> 3]) >> (bit_pos & 7)) & 1:
                val |= 1 << b
            bit_pos += 1
        if val >= sign_bit:
            val -= full
        out[i] = val
    return out


def quantize_rowwise(
    w: np.ndarray,
    bits: int = 4,
    per_matrix: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantise a 2D float32 array against IEEE-754 float16-rounded scales."""
    arr = np.asarray(w, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    rows, _ = arr.shape
    qmax = (1 << (bits - 1)) - 1
    if per_matrix:
        peak = max(float(np.max(np.abs(arr))), 2.0**-24)
        sc_f16 = np.full(rows, np.float16(peak / qmax), dtype="<f2")
    else:
        peaks = np.maximum(np.max(np.abs(arr), axis=1), 2.0**-24)
        sc_f16 = (peaks / qmax).astype("<f2")
    sc_f32 = sc_f16.astype(np.float32)
    q = np.clip(np.rint(arr / sc_f32[:, None]), -qmax, qmax).astype(np.int8)
    return q, sc_f16


def parse_pico_v1(data: bytes | memoryview, verify: bool = True) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    raw_bytes = bytes(data)
    if len(raw_bytes) < 12 + 32:
        raise PicoFormatError("file too small")
    magic, ver, _flags, hlen = struct.unpack_from("<4sHHI", raw_bytes, 0)
    if magic != MAGIC_V1:
        raise PicoFormatError(f"bad magic {magic!r}")
    if ver != VERSION_V1:
        raise PicoFormatError(f"unsupported .pico version {ver}")
    if hlen > MAX_HEADER or 12 + hlen > len(raw_bytes) - 32:
        raise PicoFormatError("bad header length")
    if verify and hashlib.sha256(raw_bytes[:-32]).digest() != raw_bytes[-32:]:
        raise PicoFormatError("SHA-256 checksum mismatch")
    hdr = json.loads(raw_bytes[12 : 12 + hlen].decode("utf-8"))
    p0 = ((12 + hlen + 7) // 8) * 8
    plen = len(raw_bytes) - 32 - p0
    tensors: dict[str, np.ndarray] = {}
    for t in hdr.get("tensors", []):
        shape = tuple(t["shape"])
        dt = t["dtype"]
        if dt not in DTYPE_BYTES or len(shape) != 2 or not all(isinstance(d, int) and 0 < d <= MAX_DIM for d in shape):
            raise PicoFormatError(f"bad tensor spec {t.get('name')}")
        n = shape[0] * shape[1]
        need = int(np.ceil(n * DTYPE_BYTES[dt]))
        o, nb = int(t["offset"]), int(t["nbytes"])
        if nb != need or o < 0 or o + nb > plen:
            raise PicoFormatError(f"bad offset/size for {t['name']}")
        sl = raw_bytes[p0 + o : p0 + o + nb]
        if dt == "f32":
            w = np.frombuffer(sl, dtype="<f4").astype(np.float32)
        elif dt == "f16":
            w = np.frombuffer(sl, dtype="<f2").astype(np.float32)
        else:
            q = np.frombuffer(sl, dtype=np.int8) if dt == "i8" else unpack_i4(sl, n)
            s = t.get("scale")
            if s is None or s["nbytes"] != 2 * shape[0] or s["offset"] < 0 or s["offset"] + s["nbytes"] > plen:
                raise PicoFormatError(f"bad scale for {t['name']}")
            sc = np.frombuffer(raw_bytes[p0 + s["offset"] : p0 + s["offset"] + s["nbytes"]], dtype="<f2").astype(np.float32)
            w = (q.astype(np.float32).reshape(shape) * sc[:, None]).ravel()
        tensors[t["name"]] = w.reshape(shape).copy()
    return hdr, tensors


def export_pico_v1(
    path: str | Path | None,
    model_cfg: dict[str, Any],
    tensors: dict[str, np.ndarray],
    dtypes: dict[str, str] | None = None,
    per_matrix_scale: bool = False,
    meta: dict[str, Any] | None = None,
) -> bytes:
    """Serialize a GRU or Connectome model into a strict .pico v1 container."""
    dtypes = dtypes or {}
    payload_chunks: list[bytes] = []
    tensor_entries: list[dict[str, Any]] = []
    offset = 0

    for name, arr in tensors.items():
        w = np.asarray(arr, dtype=np.float32)
        if w.ndim == 1:
            w = w[None, :]
        rows, cols = w.shape
        dt = dtypes.get(name, "f32" if rows == 1 else "i4")
        entry: dict[str, Any] = {"name": name, "dtype": dt, "shape": [int(rows), int(cols)]}
        if dt == "f32":
            raw = w.astype("<f4").tobytes()
            entry["offset"] = offset
            entry["nbytes"] = len(raw)
            payload_chunks.append(raw)
            offset += len(raw)
        elif dt == "f16":
            raw = w.astype("<f2").tobytes()
            entry["offset"] = offset
            entry["nbytes"] = len(raw)
            payload_chunks.append(raw)
            offset += len(raw)
        elif dt in ("i8", "i4"):
            bits = 8 if dt == "i8" else 4
            q, sc_f16 = quantize_rowwise(w, bits=bits, per_matrix=per_matrix_scale)
            sc_bytes = sc_f16.tobytes()
            entry["scale"] = {"offset": offset, "nbytes": len(sc_bytes)}
            payload_chunks.append(sc_bytes)
            offset += len(sc_bytes)
            raw = q.astype(np.int8).tobytes() if dt == "i8" else pack_i4(q)
            entry["offset"] = offset
            entry["nbytes"] = len(raw)
            payload_chunks.append(raw)
            offset += len(raw)
        else:
            raise ValueError(f"Unsupported .pico v1 dtype {dt}")
        tensor_entries.append(entry)

    hdr_obj = {"model": model_cfg, "tensors": tensor_entries, "meta": meta or {}}
    hdr_bytes = json.dumps(hdr_obj, separators=(",", ":")).encode("utf-8")
    prefix = struct.pack("<4sHHI", MAGIC_V1, VERSION_V1, 0, len(hdr_bytes)) + hdr_bytes
    pad_len = ((len(prefix) + 7) // 8) * 8 - len(prefix)
    body = prefix + (b"\x00" * pad_len) + b"".join(payload_chunks)
    digest = hashlib.sha256(body).digest()
    blob = body + digest
    if path is not None:
        Path(path).write_bytes(blob)
    return blob


def export_pico_v2(
    path: str | Path | None,
    in_dim: int,
    hidden: int,
    out_dim: int,
    tensors: dict[str, np.ndarray],
    weight_bits: int = 4,
    bias_bits: int = 16,
) -> bytes:
    """Compact .pico v2 (PIC2) binary container supporting INT2/INT3/INT4/INT8/FP16/FP32."""
    header = struct.pack("<4sHHHHHH", MAGIC_V2, 2, int(in_dim), int(hidden), int(out_dim), 0, 0)
    descs: list[bytes] = []
    chunks: list[bytes] = []
    for name in PIC2_GRU_NAMES:
        w = np.asarray(tensors[name], dtype=np.float32)
        if w.ndim == 1:
            w = w[None, :]
        rows, cols = w.shape
        code = bias_bits if rows == 1 else weight_bits
        if code == 32:
            raw = w.astype("<f4").tobytes()
        elif code == 16:
            raw = w.astype("<f2").tobytes()
        elif code == 8:
            q, sc = quantize_rowwise(w, bits=8)
            raw = sc.tobytes() + q.astype(np.int8).tobytes()
        elif code in (2, 3, 4):
            q, sc = quantize_rowwise(w, bits=code)
            raw = sc.tobytes() + pack_bitstream_signed(q, bits=code)
        else:
            raise ValueError(f"Unsupported PIC2 code {code}")
        descs.append(struct.pack("<BBI", code, 0, len(raw)))
        chunks.append(raw)
    body = header + b"".join(descs) + b"".join(chunks)
    blob = body + hashlib.sha256(body).digest()[:8]
    if path is not None:
        Path(path).write_bytes(blob)
    return blob


def parse_pico_v2(data: bytes | memoryview, verify: bool = True) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    raw = bytes(data)
    if len(raw) < 16 + 36 + 8:
        raise PicoFormatError("PIC2 file too small")
    magic, ver, in_dim, hidden, out_dim, _f1, _f2 = struct.unpack_from("<4sHHHHHH", raw, 0)
    if magic != MAGIC_V2 or ver != 2:
        raise PicoFormatError("bad PIC2 header")
    if verify and hashlib.sha256(raw[:-8]).digest()[:8] != raw[-8:]:
        raise PicoFormatError("PIC2 SHA-256[:8] checksum mismatch")
    shapes = {
        "w_ih": (3 * hidden, in_dim),
        "w_hh": (3 * hidden, hidden),
        "b_ih": (1, 3 * hidden),
        "b_hh": (1, 3 * hidden),
        "head_w": (out_dim, hidden),
        "head_b": (1, out_dim),
    }
    pos = 16 + 36
    tensors: dict[str, np.ndarray] = {}
    tensor_meta = []
    for idx, name in enumerate(PIC2_GRU_NAMES):
        code, _rsv, nbytes = struct.unpack_from("<BBI", raw, 16 + idx * 6)
        sl = raw[pos : pos + nbytes]
        pos += nbytes
        rows, cols = shapes[name]
        n = rows * cols
        if code == 32:
            w = np.frombuffer(sl, dtype="<f4").astype(np.float32).reshape(rows, cols)
        elif code == 16:
            w = np.frombuffer(sl, dtype="<f2").astype(np.float32).reshape(rows, cols)
        elif code == 8:
            sc = np.frombuffer(sl[: 2 * rows], dtype="<f2").astype(np.float32)
            q = np.frombuffer(sl[2 * rows :], dtype=np.int8).reshape(rows, cols)
            w = q.astype(np.float32) * sc[:, None]
        elif code in (2, 3, 4):
            sc = np.frombuffer(sl[: 2 * rows], dtype="<f2").astype(np.float32)
            q = unpack_bitstream_signed(sl[2 * rows :], n, bits=code).reshape(rows, cols)
            w = q.astype(np.float32) * sc[:, None]
        else:
            raise PicoFormatError(f"Unknown PIC2 dtype code {code}")
        tensors[name] = w.copy()
        tensor_meta.append({"name": name, "pic2_code": code, "shape": [rows, cols], "nbytes": nbytes})
    hdr = {
        "container": "PIC2",
        "model": {"kind": "gru", "in_dim": in_dim, "hidden": hidden, "out_dim": out_dim},
        "tensors": tensor_meta,
    }
    return hdr, tensors


def load_pico_any(path_or_bytes: str | Path | bytes | memoryview, verify: bool = True) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Backwards-compatible loader reading both .pico v1 ('PICO') and .pico v2 ('PIC2')."""
    raw = Path(path_or_bytes).read_bytes() if isinstance(path_or_bytes, (str, Path)) else bytes(path_or_bytes)
    if raw[:4] == MAGIC_V1:
        return parse_pico_v1(raw, verify=verify)
    if raw[:4] == MAGIC_V2:
        return parse_pico_v2(raw, verify=verify)
    raise PicoFormatError(f"Unrecognised container magic {raw[:4]!r}")


def migrate_pico_v1_to_v2(v1_path: str | Path, v2_out_path: str | Path | None = None, weight_bits: int = 4) -> bytes:
    hdr, tensors = load_pico_any(v1_path, verify=True)
    cfg = hdr["model"]
    if cfg.get("kind") != "gru":
        raise PicoFormatError("PIC2 v2 supports canonical 6-tensor GRU policies")
    out_dim = int(tensors["head_w"].shape[0])
    return export_pico_v2(v2_out_path, int(cfg["in_dim"]), int(cfg["hidden"]), out_dim, tensors, weight_bits=weight_bits)


def migrate_pico_v2_to_v1(v2_path: str | Path, v1_out_path: str | Path | None = None) -> bytes:
    hdr, tensors = load_pico_any(v2_path, verify=True)
    cfg = {"kind": "gru", "in_dim": hdr["model"]["in_dim"], "hidden": hdr["model"]["hidden"]}
    dtypes = {"w_ih": "i4", "w_hh": "i4", "b_ih": "f16", "b_hh": "f16", "head_w": "i4", "head_b": "f16"}
    return export_pico_v1(v1_out_path, cfg, tensors, dtypes=dtypes, meta={"migrated_from": "PIC2"})


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))


class NumPyPicoAgent:
    """Pathway 2: NumPy reference implementation supporting .pico v1 and v2."""

    def __init__(self, path_or_bytes: str | Path | bytes) -> None:
        self.hdr, self.t = load_pico_any(path_or_bytes, verify=True)
        self.cfg = self.hdr["model"]
        self.kind = self.cfg["kind"]
        if self.kind == "connectome":
            self.R = int(self.cfg["regions"])
            self.Hr = int(self.cfg["region_size"])
            self.edges = [tuple(e) for e in self.cfg["edges"]]
        self.h: np.ndarray | None = None
        self.logits: np.ndarray | None = None

    def reset(self, batch: int = 1) -> None:
        n = int(self.cfg["hidden"]) if self.kind == "gru" else self.R * self.Hr
        self.h = np.zeros((batch, n), dtype=np.float32)

    def step(self, obs: np.ndarray, return_logits: bool = False) -> Any:
        x = np.asarray(obs, dtype=np.float32)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        assert self.h is not None
        T = self.t
        if self.kind == "gru":
            H = int(self.cfg["hidden"])
            gi = x @ T["w_ih"].T + T["b_ih"][0]
            gh = self.h @ T["w_hh"].T + T["b_hh"][0]
            r = _sigmoid_np(gi[:, :H] + gh[:, :H])
            z = _sigmoid_np(gi[:, H : 2 * H] + gh[:, H : 2 * H])
            n = np.tanh(gi[:, 2 * H :].astype(np.float64) + r * gh[:, 2 * H :].astype(np.float64))
            self.h = ((1.0 - z) * n + z * self.h.astype(np.float64)).astype(np.float32)
            out = self.h
        else:
            R, Hr = self.R, self.Hr
            N = R * Hr
            xi = x @ T["w_in"].T + T["b_in"][0]
            hr = self.h.reshape(-1, R, Hr)
            zc = np.zeros((x.shape[0], R, Hr), dtype=np.float32)
            zg = np.zeros_like(zc)
            for k, (d, s) in enumerate(self.edges):
                W = T[f"blk{k}"]
                zc[:, d] += hr[:, s] @ W[:Hr].T
                zg[:, d] += hr[:, s] @ W[Hr:].T
            g = _sigmoid_np(xi[:, N:] + zg.reshape(-1, N))
            cand = np.tanh(xi[:, :N].astype(np.float64) + zc.reshape(-1, N).astype(np.float64))
            self.h = ((1.0 - g) * self.h.astype(np.float64) + g * cand).astype(np.float32)
            out = self.h[:, -Hr:]
        self.logits = (out @ T["head_w"].T + T["head_b"][0]).astype(np.float32)
        acts = self.logits.argmax(axis=-1)
        if return_logits:
            return (int(acts[0]), self.logits[0].copy()) if single else (acts, self.logits.copy())
        return acts


class PyTorchPicoAgent:
    """Pathway 1: PyTorch reference implementation matching .pico v1/v2 weights."""

    def __init__(self, path_or_bytes: str | Path | bytes, device: str = "cpu") -> None:
        self.hdr, np_tensors = load_pico_any(path_or_bytes, verify=True)
        self.cfg = self.hdr["model"]
        self.kind = self.cfg["kind"]
        self.device = torch.device(device)
        self.t = {k: torch.from_numpy(v).to(self.device) for k, v in np_tensors.items()}
        if self.kind == "connectome":
            self.R = int(self.cfg["regions"])
            self.Hr = int(self.cfg["region_size"])
            self.edges = [tuple(e) for e in self.cfg["edges"]]
        self.h: torch.Tensor | None = None
        self.logits: np.ndarray | None = None

    def reset(self, batch: int = 1) -> None:
        n = int(self.cfg["hidden"]) if self.kind == "gru" else self.R * self.Hr
        self.h = torch.zeros((batch, n), dtype=torch.float32, device=self.device)

    def step(self, obs: np.ndarray, return_logits: bool = False) -> Any:
        if torch is None:
            raise RuntimeError("PyTorchPicoAgent requires PyTorch; use NumPyPicoAgent or C99PicoAgent.")
        with torch.no_grad():
            return self._step_impl(obs, return_logits=return_logits)

    def _step_impl(self, obs: np.ndarray, return_logits: bool = False) -> Any:
        x_np = np.asarray(obs, dtype=np.float32)
        single = x_np.ndim == 1
        if single:
            x_np = x_np[None, :]
        x = torch.from_numpy(x_np).to(self.device)
        assert self.h is not None
        T = self.t
        if self.kind == "gru":
            H = int(self.cfg["hidden"])
            gi = x @ T["w_ih"].t() + T["b_ih"][0]
            gh = self.h @ T["w_hh"].t() + T["b_hh"][0]
            r = torch.sigmoid((gi[:, :H] + gh[:, :H]).double())
            z = torch.sigmoid((gi[:, H : 2 * H] + gh[:, H : 2 * H]).double())
            n = torch.tanh(gi[:, 2 * H :].double() + r * gh[:, 2 * H :].double())
            self.h = ((1.0 - z) * n + z * self.h.double()).float()
            out = self.h
        else:
            R, Hr = self.R, self.Hr
            N = R * Hr
            xi = x @ T["w_in"].t() + T["b_in"][0]
            hr = self.h.view(-1, R, Hr)
            zc = torch.zeros((x.shape[0], R, Hr), dtype=torch.float32, device=self.device)
            zg = torch.zeros_like(zc)
            for k, (d, s) in enumerate(self.edges):
                W = T[f"blk{k}"]
                zc[:, d] += hr[:, s] @ W[:Hr].t()
                zg[:, d] += hr[:, s] @ W[Hr:].t()
            g = torch.sigmoid((xi[:, N:] + zg.view(-1, N)).double())
            cand = torch.tanh(xi[:, :N].double() + zc.view(-1, N).double())
            self.h = ((1.0 - g) * self.h.double() + g * cand).float()
            out = self.h[:, -Hr:]
        logits_t = out @ T["head_w"].t() + T["head_b"][0]
        self.logits = logits_t.cpu().numpy()
        acts = self.logits.argmax(axis=-1)
        if return_logits:
            return (int(acts[0]), self.logits[0].copy()) if single else (acts, self.logits.copy())
        return acts


def _load_c99_dll() -> ctypes.CDLL:
    repo_root = Path(__file__).resolve().parents[2]
    dll_path = repo_root / "runtime_c99" / "prometheus_pico.dll"
    lib = ctypes.CDLL(str(dll_path))
    lib.prom_pico_open_file.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    lib.prom_pico_open_file.restype = ctypes.c_void_p
    lib.prom_pico_open_buffer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.prom_pico_open_buffer.restype = ctypes.c_void_p
    lib.prom_pico_close.argtypes = [ctypes.c_void_p]
    lib.prom_pico_close.restype = None
    lib.prom_pico_reset.argtypes = [ctypes.c_void_p]
    lib.prom_pico_reset.restype = None
    lib.prom_pico_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.prom_pico_step.restype = ctypes.c_int
    lib.prom_pico_in_dim.argtypes = [ctypes.c_void_p]
    lib.prom_pico_in_dim.restype = ctypes.c_uint32
    lib.prom_pico_out_dim.argtypes = [ctypes.c_void_p]
    lib.prom_pico_out_dim.restype = ctypes.c_uint32
    lib.prom_pico_state_dim.argtypes = [ctypes.c_void_p]
    lib.prom_pico_state_dim.restype = ctypes.c_size_t
    lib.prom_pico_get_state.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
    lib.prom_pico_get_state.restype = ctypes.c_int
    lib.prom_pico_set_state.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
    lib.prom_pico_set_state.restype = ctypes.c_int
    lib.prom_pico_heap_weight_bytes.argtypes = [ctypes.c_void_p]
    lib.prom_pico_heap_weight_bytes.restype = ctypes.c_size_t
    lib.prom_pico_state_bytes.argtypes = [ctypes.c_void_p]
    lib.prom_pico_state_bytes.restype = ctypes.c_size_t
    return lib


_C99_LIB: ctypes.CDLL | None = None


class C99PicoAgent:
    """Pathways 3, 4, and 5: Native C99 runtime in FP32, PACKED, or MMAP_STREAM mode."""

    MODE_MAP = {"fp32": 0, "packed": 1, "mmap_stream": 2}

    def __init__(self, path: str | Path, mode: str = "packed") -> None:
        global _C99_LIB
        if _C99_LIB is None:
            _C99_LIB = _load_c99_dll()
        self.lib = _C99_LIB
        self.path = Path(path)
        self.mode = mode
        if mode not in self.MODE_MAP:
            raise ValueError(f"Unknown C99 mode {mode}")
        self._mode_id = self.MODE_MAP[mode]
        self._fh = None
        self._mm: mmap.mmap | None = None
        self._buf_keepalive: ctypes.Array[ctypes.c_char] | None = None
        self._handles: list[int] = []
        self._open_handles(1)

    def _close_handles(self) -> None:
        for h in self._handles:
            if h:
                self.lib.prom_pico_close(ctypes.c_void_p(h))
        self._handles.clear()
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        self._buf_keepalive = None

    def _open_handles(self, batch: int) -> None:
        self._close_handles()
        st = ctypes.c_int(0)
        if self.mode == "mmap_stream":
            self._fh = self.path.open("rb")
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
            self._buf_keepalive = (ctypes.c_char * len(self._mm)).from_buffer_copy(self._mm)
            ptr = ctypes.cast(self._buf_keepalive, ctypes.c_void_p)
            for _ in range(batch):
                h = self.lib.prom_pico_open_buffer(ptr, len(self._mm), 2, 1, ctypes.byref(st))
                if not h or st.value != 0:
                    raise PicoFormatError(f"C99 mmap_stream open failed with status {st.value}")
                self._handles.append(h)
        else:
            p_bytes = str(self.path).encode("utf-8")
            for _ in range(batch):
                h = self.lib.prom_pico_open_file(p_bytes, self._mode_id, 1, ctypes.byref(st))
                if not h or st.value != 0:
                    raise PicoFormatError(f"C99 open failed with status {st.value}")
                self._handles.append(h)
        self.in_dim = int(self.lib.prom_pico_in_dim(ctypes.c_void_p(self._handles[0])))
        self.out_dim = int(self.lib.prom_pico_out_dim(ctypes.c_void_p(self._handles[0])))
        self.state_dim = int(self.lib.prom_pico_state_dim(ctypes.c_void_p(self._handles[0])))

    @property
    def heap_weight_bytes(self) -> int:
        return int(self.lib.prom_pico_heap_weight_bytes(ctypes.c_void_p(self._handles[0])))

    @property
    def state_bytes(self) -> int:
        return int(self.lib.prom_pico_state_bytes(ctypes.c_void_p(self._handles[0])))

    def reset(self, batch: int = 1) -> None:
        if len(self._handles) != batch:
            self._open_handles(batch)
        else:
            for h in self._handles:
                self.lib.prom_pico_reset(ctypes.c_void_p(h))

    def get_state(self) -> np.ndarray:
        out = np.zeros((len(self._handles), self.state_dim), dtype=np.float32)
        for i, h in enumerate(self._handles):
            row = np.ascontiguousarray(out[i])
            self.lib.prom_pico_get_state(
                ctypes.c_void_p(h),
                row.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.state_dim,
            )
            out[i] = row
        return out

    def step(self, obs: np.ndarray, return_logits: bool = False) -> Any:
        x = np.ascontiguousarray(obs, dtype=np.float32)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        B = x.shape[0]
        if len(self._handles) != B:
            self._open_handles(B)
        acts = np.zeros(B, dtype=np.int64)
        logits = np.zeros((B, self.out_dim), dtype=np.float32)
        for b in range(B):
            row = np.ascontiguousarray(x[b])
            lrow = np.ascontiguousarray(logits[b])
            a = self.lib.prom_pico_step(
                ctypes.c_void_p(self._handles[b]),
                row.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                lrow.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            acts[b] = a
            logits[b] = lrow
        if return_logits:
            return (int(acts[0]), logits[0].copy()) if single else (acts, logits)
        return acts

    def close(self) -> None:
        self._close_handles()

    def __del__(self) -> None:
        try:
            self._close_handles()
        except Exception:
            pass
