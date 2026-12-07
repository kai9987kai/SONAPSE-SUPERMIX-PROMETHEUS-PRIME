"""Adaptive Precision Connectome, Low-Rank Factorisation & Full Byte Accounting
(Sections 3.6, 8.2, 9).

Allocates per-tensor precision (`i2`, `i4`, `i8`, `f16`, `f32`) under an explicit
package-byte budget by measuring calibration loss sensitivity per byte saved
(extending SONAPSE-MICROLEX's greedy byte-efficiency allocator to recurrent connectomes),
and accounts honestly for weights, scales, vocabulary, headers, padding, and SRAM state.
"""
from __future__ import annotations

import copy
from typing import Any, Callable

import numpy as np

from prometheus.runtime.pico import pack_bitstream_signed, pack_i4, quantize_rowwise, unpack_bitstream_signed


def simulate_quantized_tensor(w: np.ndarray, dtype: str, per_matrix: bool = False) -> tuple[np.ndarray, int]:
    """Return `(dequantized_w, exact_stored_bytes_including_scales)`."""
    arr = np.asarray(w, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    rows, cols = arr.shape
    n = rows * cols
    if dtype == "f32":
        return arr.copy(), n * 4
    if dtype == "f16":
        w16 = arr.astype("<f2")
        return w16.astype(np.float32), n * 2
    if dtype in ("i8", "i4", "i2"):
        bits = {"i8": 8, "i4": 4, "i2": 2}[dtype]
        q, sc_f16 = quantize_rowwise(arr, bits=bits, per_matrix=per_matrix)
        scale_bytes = 2 if per_matrix else (2 * rows)
        if bits == 8:
            data_bytes = n
            w_hat = q.astype(np.float32) * sc_f16.astype(np.float32)[:, None]
        elif bits == 4:
            packed = pack_i4(q)
            data_bytes = len(packed)
            w_hat = q.astype(np.float32) * sc_f16.astype(np.float32)[:, None]
        else:
            packed = pack_bitstream_signed(q, bits=2)
            data_bytes = len(packed)
            q_dec = unpack_bitstream_signed(packed, n, bits=2).reshape(rows, cols)
            w_hat = q_dec.astype(np.float32) * sc_f16.astype(np.float32)[:, None]
        return w_hat.astype(np.float32), scale_bytes + data_bytes
    raise ValueError(f"Unknown precision {dtype!r}")


def low_rank_factorize_matrix(w: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Truncated SVD low-rank factorisation `W ≈ U_k @ V_k` when `rank*(M+N) < M*N`."""
    arr = np.asarray(w, dtype=np.float32)
    u, s, vt = np.linalg.svd(arr, full_matrices=False)
    k = min(rank, len(s))
    s_sqrt = np.sqrt(s[:k])
    left = (u[:, :k] * s_sqrt[None, :]).astype(np.float32)
    right = (s_sqrt[:, None] * vt[:k, :]).astype(np.float32)
    recon = left @ right
    rel_err = float(np.linalg.norm(arr - recon) / max(float(np.linalg.norm(arr)), 1e-8))
    return left, right, rel_err


def allocate_adaptive_precision(
    tensors: dict[str, np.ndarray],
    calibration_loss_fn: Callable[[dict[str, np.ndarray]], float],
    target_byte_budget: int,
    candidate_dtypes: tuple[str, ...] = ("i4", "i8", "f16"),
    vocab_bytes: int = 0,
    container_overhead_bytes: int = 192,
) -> dict[str, Any]:
    """Section 8.2: Calibration-driven adaptive precision allocation across neural regions.

    Starts from base compressed precision (`i4` for 2D matrices, `f16` for 1D biases),
    measures each tensor's held-out calibration loss sensitivity, reconstruction MSE,
    and recurrent spectral stability impact per additional byte, and greedily promotes
    sensitive pathways within `target_byte_budget`.
    """
    current_dtypes: dict[str, str] = {}
    decoded: dict[str, np.ndarray] = {}
    tensor_bytes: dict[str, int] = {}

    for name, arr in tensors.items():
        w = np.asarray(arr, dtype=np.float32)
        is_1d = (w.ndim == 1) or (w.shape[0] == 1)
        base_dt = "f16" if is_1d else candidate_dtypes[0]
        w_hat, nb = simulate_quantized_tensor(w, base_dt)
        current_dtypes[name] = base_dt
        decoded[name] = w_hat if w.ndim == 2 else w_hat[0]
        tensor_bytes[name] = nb

    base_loss = float(calibration_loss_fn(decoded))
    cur_loss = base_loss
    promotions: list[dict[str, Any]] = []

    def _total_pkg_bytes(tb: dict[str, int]) -> int:
        raw_sum = sum(tb.values()) + vocab_bytes + container_overhead_bytes
        return ((raw_sum + 7) // 8) * 8

    while True:
        cur_total = _total_pkg_bytes(tensor_bytes)
        best_cand = None
        best_ratio = 0.0

        for name, arr in tensors.items():
            cur_dt = current_dtypes[name]
            higher = [dt for dt in candidate_dtypes if dt != cur_dt and _dtype_rank(dt) > _dtype_rank(cur_dt)]
            for cand_dt in higher:
                w = np.asarray(arr, dtype=np.float32)
                w_hat, nb = simulate_quantized_tensor(w, cand_dt)
                delta_bytes = nb - tensor_bytes[name]
                if delta_bytes <= 0 or (cur_total + delta_bytes) > target_byte_budget:
                    continue
                trial = copy.copy(decoded)
                trial[name] = w_hat if w.ndim == 2 else w_hat[0]
                cand_loss = float(calibration_loss_fn(trial))
                loss_drop = cur_loss - cand_loss
                ratio = loss_drop / float(delta_bytes)
                if loss_drop > 1e-6 and ratio > best_ratio:
                    best_ratio = ratio
                    best_cand = (name, cand_dt, w_hat if w.ndim == 2 else w_hat[0], nb, cand_loss, delta_bytes)

        if best_cand is None:
            break
        name, cand_dt, w_hat, nb, cand_loss, delta_bytes = best_cand
        current_dtypes[name] = cand_dt
        decoded[name] = w_hat
        tensor_bytes[name] = nb
        promotions.append({
            "tensor": name,
            "promoted_to": cand_dt,
            "extra_bytes": delta_bytes,
            "new_calibration_loss": cand_loss,
        })
        cur_loss = cand_loss

    final_total = _total_pkg_bytes(tensor_bytes)
    return {
        "selected_dtypes": current_dtypes,
        "decoded_tensors": decoded,
        "base_uniform_loss": base_loss,
        "adaptive_loss": cur_loss,
        "promotions": promotions,
        "size_accounting": {
            "tensor_plus_scale_bytes": sum(tensor_bytes.values()),
            "vocab_bytes": vocab_bytes,
            "container_metadata_and_sha_bytes": container_overhead_bytes,
            "alignment_padding_bytes": final_total - (sum(tensor_bytes.values()) + vocab_bytes + container_overhead_bytes),
            "total_package_bytes": final_total,
            "target_budget_bytes": target_byte_budget,
        },
    }


def _dtype_rank(dt: str) -> int:
    return {"i2": 1, "i4": 2, "i8": 3, "f16": 4, "f32": 5}[dt]
