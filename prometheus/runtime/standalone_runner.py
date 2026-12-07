"""Framework-independent standalone inference runner (Python stdlib + NumPy + optional C99 DLL ONLY).

Does NOT import `torch`, `scipy`, `sklearn`, or any training framework modules.
Satisfies Section 16 ("An exported model that can run independently of the training framework").
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import mmap
import struct
from pathlib import Path
from typing import Any

import numpy as np

MAGIC_V1 = b"PICO"
PROMPK_MAGIC = b"PROMPK01"
DTYPE_BYTES = {"i8": 1.0, "i4": 0.5, "f16": 2.0, "f32": 4.0}


def _unpack_i4(buf: bytes, n: int) -> np.ndarray:
    b = np.frombuffer(buf, dtype=np.uint8)
    lo = (b & 0x0F).astype(np.int8)
    hi = (b >> 4).astype(np.int8)
    v = np.empty(b.size * 2, dtype=np.int8)
    v[0::2] = lo
    v[1::2] = hi
    v[v > 7] -= 16
    return v[:n]


def load_standalone_pico_v1(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    raw = Path(path).read_bytes()
    magic, ver, _flags, hlen = struct.unpack_from("<4sHHI", raw, 0)
    if magic != MAGIC_V1 or ver != 1:
        raise ValueError("Invalid .pico v1 header")
    if hashlib.sha256(raw[:-32]).digest() != raw[-32:]:
        raise ValueError("SHA-256 verification failed")
    hdr = json.loads(raw[12 : 12 + hlen].decode("utf-8"))
    p0 = ((12 + hlen + 7) // 8) * 8
    tensors: dict[str, np.ndarray] = {}
    for td in hdr["tensors"]:
        rows, cols = td["shape"]
        o, nb = int(td["offset"]), int(td["nbytes"])
        sl = raw[p0 + o : p0 + o + nb]
        dt = td["dtype"]
        if dt == "f32":
            arr = np.frombuffer(sl, dtype="<f4").astype(np.float32).reshape(rows, cols)
        elif dt == "f16":
            arr = np.frombuffer(sl, dtype="<f2").astype(np.float32).reshape(rows, cols)
        else:
            q = np.frombuffer(sl, dtype=np.int8) if dt == "i8" else _unpack_i4(sl, rows * cols)
            s = td["scale"]
            sc = np.frombuffer(raw[p0 + s["offset"] : p0 + s["offset"] + s["nbytes"]], dtype="<f2").astype(np.float32)
            arr = q.astype(np.float32).reshape(rows, cols) * sc[:, None]
        tensors[td["name"]] = arr.copy()
    return hdr, tensors


class StandaloneGruRunner:
    """Zero-PyTorch NumPy recurrent runner for exported .pico v1 policies."""

    def __init__(self, path: str | Path) -> None:
        self.hdr, self.t = load_standalone_pico_v1(path)
        self.hidden = int(self.hdr["model"]["hidden"])
        self.in_dim = int(self.hdr["model"]["in_dim"])
        self.h = np.zeros((1, self.hidden), dtype=np.float32)

    def reset(self, batch: int = 1) -> None:
        self.h = np.zeros((batch, self.hidden), dtype=np.float32)

    def step(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(obs, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        H = self.hidden
        T = self.t
        gi = x @ T["w_ih"].T + T["b_ih"][0]
        gh = self.h @ T["w_hh"].T + T["b_hh"][0]
        r = 1.0 / (1.0 + np.exp(-(gi[:, :H] + gh[:, :H]).astype(np.float64)))
        z = 1.0 / (1.0 + np.exp(-(gi[:, H : 2 * H] + gh[:, H : 2 * H]).astype(np.float64)))
        n = np.tanh(gi[:, 2 * H :].astype(np.float64) + r * gh[:, 2 * H :].astype(np.float64))
        self.h = ((1.0 - z) * n + z * self.h.astype(np.float64)).astype(np.float32)
        logits = (self.h @ T["head_w"].T + T["head_b"][0]).astype(np.float32)
        return logits.argmax(axis=-1), logits


def main() -> None:
    parser = argparse.ArgumentParser(description="Framework-free standalone .pico runner")
    parser.add_argument("model_path", type=str)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()

    runner = StandaloneGruRunner(args.model_path)
    rng = np.random.default_rng(7)
    runner.reset(1)
    actions = []
    for _ in range(args.steps):
        obs = (rng.random(runner.in_dim) > 0.8).astype(np.float32)
        act, _ = runner.step(obs)
        actions.append(int(act[0]))
    print(json.dumps({
        "model": args.model_path,
        "in_dim": runner.in_dim,
        "hidden": runner.hidden,
        "steps": args.steps,
        "actions": actions,
    }))


if __name__ == "__main__":
    main()
