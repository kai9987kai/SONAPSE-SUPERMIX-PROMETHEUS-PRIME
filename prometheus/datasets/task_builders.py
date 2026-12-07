"""Modality-native tensor builders over `Kai9987kai/supermix-dataproject` configurations.

Builds clean `[N, ...]` feature and target arrays per split (`train`, `validation`, `test`)
preserving official split boundaries and zero target/ID/filename leakage.
"""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import numpy as np

from .dataproject import SupermixDataprojectLoader, featurize_payload

MEMORY_FORK_VOCAB = {
    "<pad>": 0,
    "cue_left": 1,
    "cue_right": 2,
    "swap": 3,
    "wait": 4,
    "decoy_left": 5,
    "decoy_right": 6,
    "static": 7,
    "fork": 8,
    "<other>": 9,
}

KEYDOOR_ACTIONS = {"N": 0, "S": 1, "E": 2, "W": 3, "NONE": 4}
PHONE_ACTIVITIES: dict[str, int] = {}


def encode_handwritten_image(inp: dict[str, Any]) -> np.ndarray:
    """Return normalised 64-D (8x8) image patch vector in [0, 1]."""
    pix = np.asarray(inp.get("pixels", [0] * 64), dtype=np.float32).ravel()
    pmax = max(float(inp.get("pixel_max", 16.0)), 1.0)
    out = np.zeros(64, dtype=np.float32)
    take = min(64, pix.size)
    out[:take] = pix[:take] / pmax
    return out


def encode_spoken_audio(inp: dict[str, Any]) -> np.ndarray:
    """Return normalised 64-D time-frequency audio feature vector from `log_bands`."""
    bands = np.asarray(inp.get("log_bands", []), dtype=np.float32).ravel()
    out = np.zeros(64, dtype=np.float32)
    if bands.size > 0:
        # Standardise utterance energy + resize/pool into 64 bins
        b_norm = (bands - float(bands.mean())) / max(float(bands.std()), 1e-5)
        if b_norm.size >= 64:
            chunks = np.array_split(b_norm, 64)
            out = np.array([float(c.mean()) for c in chunks], dtype=np.float32)
        else:
            out[: b_norm.size] = b_norm
    return out


def build_memory_fork_dataset(
    loader: SupermixDataprojectLoader,
    split: str,
    max_records: int = 2000,
    max_seq_len: int = 32,
) -> dict[str, np.ndarray]:
    """Sequential working-memory task: returns one-hot event sequences `[N, T, 10]` and binary labels `[N]`."""
    xs = []
    ys = []
    for s in loader.stream_split("memory_fork", split, max_records=max_records, deduplicate=False):
        events = s.input_payload.get("events", [])
        seq = np.zeros((max_seq_len, len(MEMORY_FORK_VOCAB)), dtype=np.float32)
        trimmed = events[-max_seq_len:]
        offset = max_seq_len - len(trimmed)
        for i, ev in enumerate(trimmed):
            tok_id = MEMORY_FORK_VOCAB.get(str(ev), MEMORY_FORK_VOCAB["<other>"])
            seq[offset + i, tok_id] = 1.0
        label = 0 if str(s.target_payload.get("direction", "left")).lower() == "left" else 1
        xs.append(seq)
        ys.append(label)
    return {
        "x_seq": np.stack(xs, axis=0),
        "x_flat": np.stack(xs, axis=0).reshape(len(xs), -1),
        "y": np.asarray(ys, dtype=np.int64),
    }


def build_keydoor_dataset(
    loader: SupermixDataprojectLoader,
    split: str,
    max_records: int = 2000,
) -> dict[str, np.ndarray]:
    """Spatial key-and-door planning task: 128-D grid+coord encoding -> 5-way optimal first action."""
    xs = []
    ys = []
    for s in loader.stream_split("keydoor", split, max_records=max_records):
        inp = s.input_payload
        grid_rows = inp.get("grid", [])
        H = len(grid_rows)
        W = len(grid_rows[0]) if H > 0 else 0
        # 5 channels over up to 10x10 padded/cropped spatial map -> flattened + summary
        walls = np.zeros((10, 10), dtype=np.float32)
        key_pos = np.array([-1.0, -1.0], dtype=np.float32)
        door_pos = np.array([-1.0, -1.0], dtype=np.float32)
        for r in range(min(10, H)):
            for c in range(min(10, W)):
                ch = grid_rows[r][c]
                if ch == "#":
                    walls[r, c] = 1.0
                elif ch == "K":
                    key_pos = np.array([r / 9.0, c / 9.0], dtype=np.float32)
                elif ch == "D":
                    door_pos = np.array([r / 9.0, c / 9.0], dtype=np.float32)
        st = np.asarray(inp.get("start", [0, 0]), dtype=np.float32) / 9.0
        gl = np.asarray(inp.get("goal", [0, 0]), dtype=np.float32) / 9.0
        hk = np.array([1.0 if inp.get("initial_has_key") else 0.0], dtype=np.float32)
        diff_goal = gl - st
        diff_key = (key_pos - st) if key_pos[0] >= 0 else np.zeros(2, dtype=np.float32)
        diff_door = (door_pos - st) if door_pos[0] >= 0 else np.zeros(2, dtype=np.float32)
        # Local 3x3 obstacle neighborhood around start
        sr, sc = int(round(st[0] * 9.0)), int(round(st[1] * 9.0))
        local = np.ones((3, 3), dtype=np.float32)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = sr + dr, sc + dc
                if 0 <= nr < 10 and 0 <= nc < 10:
                    local[dr + 1, dc + 1] = walls[nr, nc]
        feat = np.concatenate([
            walls.ravel(),          # 100
            local.ravel(),          # 9
            st, gl, key_pos, door_pos, hk, diff_goal, diff_key, diff_door,  # 15
            np.zeros(4, dtype=np.float32),                                  # pad -> 128
        ])[:128]
        opts = s.target_payload.get("optimal_first_steps") or []
        act_str = str(opts[0]) if opts else "NONE"
        xs.append(feat)
        ys.append(KEYDOOR_ACTIONS.get(act_str, 4))
    return {"x": np.stack(xs, axis=0), "y": np.asarray(ys, dtype=np.int64)}


def build_digits_and_paired_multimodal(
    loader: SupermixDataprojectLoader,
    split: str,
    max_records: int = 2000,
) -> dict[str, Any]:
    """Image (`handwritten_digits`), Audio (`spoken_digits`), and Cross-Modal Agreement (`paired_digits`)."""
    img_x, img_y = [], []
    for s in loader.stream_split("handwritten_digits", split, max_records=max_records):
        img_x.append(encode_handwritten_image(s.input_payload))
        img_y.append(int(s.target_payload["digit"]))

    aud_x, aud_y = [], []
    for s in loader.stream_split("spoken_digits", split, max_records=max_records):
        aud_x.append(encode_spoken_audio(s.input_payload))
        aud_y.append(int(s.target_payload["digit"]))

    pair_img, pair_aud, pair_y = [], [], []
    for s in loader.stream_split("paired_digits", split, max_records=max_records, deduplicate=False):
        res = s.input_payload.get("resolved_modalities", {}) if isinstance(s.input_payload, dict) else {}
        if "image" in res and "audio" in res:
            pair_img.append(encode_handwritten_image(res["image"]))
            pair_aud.append(encode_spoken_audio(res["audio"]))
            pair_y.append(1 if bool(s.target_payload.get("match")) else 0)

    return {
        "image": {"x": np.stack(img_x, axis=0), "y": np.asarray(img_y, dtype=np.int64)},
        "audio": {"x": np.stack(aud_x, axis=0), "y": np.asarray(aud_y, dtype=np.int64)},
        "paired": {
            "x_image": np.stack(pair_img, axis=0),
            "x_audio": np.stack(pair_aud, axis=0),
            "y": np.asarray(pair_y, dtype=np.int64),
        },
    }


def build_phone_motion_dataset(
    loader: SupermixDataprojectLoader,
    split: str,
    activity_vocab: dict[str, int] | None = None,
    max_records: int = 2000,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Decode base64 int8 smartphone motion sequences into 128-D trajectory tensors."""
    vocab = dict(activity_vocab or {})
    xs, ys = [], []
    for s in loader.stream_split("phone_motion", split, max_records=max_records):
        b64 = s.input_payload.get("sequence_b64", "")
        raw = np.frombuffer(base64.b64decode(b64), dtype=np.int8).astype(np.float32) / 128.0
        vec = np.zeros(128, dtype=np.float32)
        take = min(120, raw.size)
        vec[:take] = raw[:take]
        if raw.size > 0:
            vec[120] = float(raw.mean())
            vec[121] = float(raw.std())
            vec[122] = float(np.max(np.abs(raw)))
            vec[123] = float(np.mean(np.abs(np.diff(raw)))) if raw.size > 1 else 0.0
        act = str(s.target_payload.get("activity", "unknown"))
        if act not in vocab:
            vocab[act] = len(vocab)
        xs.append(vec)
        ys.append(vocab[act])
    return {"x": np.stack(xs, axis=0), "y": np.asarray(ys, dtype=np.int64)}, vocab


def build_mesh_passage_dataset(
    loader: SupermixDataprojectLoader,
    split: str,
    max_records: int = 1500,
    num_classes: int = 8,
) -> dict[str, np.ndarray]:
    """3D mesh geometry + trajectory first-contact prediction."""
    xs, ys = [], []
    for s in loader.stream_split("mesh_passage", split, max_records=max_records):
        fc = s.target_payload.get("first_contact")
        label = (int(fc) + 1) if isinstance(fc, int) and 0 <= int(fc) < (num_classes - 1) else 0
        xs.append(featurize_payload(s.input_payload, dim=128))
        ys.append(label)
    return {"x": np.stack(xs, axis=0), "y": np.asarray(ys, dtype=np.int64)}


def build_counterfactual_pair_dataset(
    loader: SupermixDataprojectLoader,
    config_name: str,
    split: str,
    max_pairs: int = 600,
) -> dict[str, np.ndarray]:
    """Load matched minimal-change counterfactual pairs `(x_a, y_a, x_b, y_b)`."""
    pairs = loader.load_counterfactual_pairs(config_name, split, max_pairs=max_pairs)
    xa, xb, ya, yb = [], [], [], []
    verdict_map = {"worsened": 0, "unchanged": 1, "improved": 2}
    for sa, sb in pairs:
        xa.append(featurize_payload(sa.input_payload, dim=128))
        xb.append(featurize_payload(sb.input_payload, dim=128))
        ta, tb = sa.target_payload, sb.target_payload
        if config_name == "contrast":
            la = 1 if bool(ta.get("matches")) else 0
            lb = 1 if bool(tb.get("matches")) else 0
        elif config_name == "rain_garden":
            la = verdict_map.get(str(ta.get("verdict", "unchanged")), 1)
            lb = verdict_map.get(str(tb.get("verdict", "unchanged")), 1)
        elif config_name == "ledger_restore":
            la = 1 if bool(ta.get("meets_minimum")) else 0
            lb = 1 if bool(tb.get("meets_minimum")) else 0
        else:
            la = 1 if bool(ta.get("accepted")) else 0
            lb = 1 if bool(tb.get("accepted")) else 0
        ya.append(la)
        yb.append(lb)
    return {
        "x_a": np.stack(xa, axis=0),
        "x_b": np.stack(xb, axis=0),
        "y_a": np.asarray(ya, dtype=np.int64),
        "y_b": np.asarray(yb, dtype=np.int64),
    }


def build_unit_chains_dataset(
    loader: SupermixDataprojectLoader,
    split: str,
    max_records: int = 2000,
) -> dict[str, np.ndarray]:
    """Symbolic arithmetic / unit conversion chains: predict log-ratio sign/magnitude bucket (6 classes)."""
    xs, ys = [], []
    for s in loader.stream_split("unit_chains", split, max_records=max_records):
        num = float(s.target_payload.get("numerator", 1))
        den = max(float(s.target_payload.get("denominator", 1)), 1e-9)
        ratio = num / den
        lr = np.log10(max(abs(ratio), 1e-9))
        # 6 balanced log-magnitude bins
        bins = [-2.0, -0.5, 0.0, 0.5, 2.0]
        lbl = int(np.digitize(lr, bins))
        xs.append(featurize_payload(s.input_payload, dim=128))
        ys.append(lbl)
    return {"x": np.stack(xs, axis=0), "y": np.asarray(ys, dtype=np.int64)}
