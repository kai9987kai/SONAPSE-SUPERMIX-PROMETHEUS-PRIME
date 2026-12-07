"""Section 10.3: PROMETHEUS Multimodal Lab — Interactive & Programmatic Workspace.

Accepts and fuses supported combinations of:
- Text (`grounded_lookup` / `lexical_hard`)
- Images (`handwritten_digits` 8x8 rasters)
- Audio (`spoken_digits` log-frequency bands)
- Tables (`wine_quality` measurements)
- Motion data (`phone_motion` base64 IMU trajectories)
- 3D Meshes (`mesh_passage` vertices, triangles & rays)
- Environmental states (`keydoor` / `gridworld` 55-D egocentric sensor stream)

Demonstrates actual trained multimodal fusion and cross-modal retrieval using
trained `PrometheusPrimeModel` weights.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prometheus.architecture import PrometheusConfig, PrometheusPrimeModel
from prometheus.datasets import (
    resolve_cache_dir,
    SupermixDataprojectLoader,
    build_digits_and_paired_multimodal,
    build_keydoor_dataset,
    build_mesh_passage_dataset,
    build_phone_motion_dataset,
    featurize_payload,
)
from prometheus.modalities import apply_procrustes, cross_modal_retrieval_at_k, fit_orthogonal_procrustes

DATAPROJECT_CACHE = resolve_cache_dir('dataproject_cache')


def _load_trained_multimodal_core() -> PrometheusPrimeModel:
    for ckpt in (
        REPO_ROOT / "checkpoints" / "prometheus_prime_flagship.pt",
        REPO_ROOT / "checkpoints" / "prometheus_core_baseline.pt",
    ):
        if ckpt.exists():
            payload = torch.load(ckpt, map_location="cpu", weights_only=True)
            cfg = PrometheusConfig(**payload["config"])
            core28_p = REPO_ROOT / "checkpoints" / "upstream_baselines" / "ascent_core28_5k.pico"
            m = PrometheusPrimeModel(cfg, graft_pico_path=core28_p if cfg.use_neural_grafts else None)
            m.load_state_dict(payload["model_state_dict"])
            m.eval()
            return m
    raise FileNotFoundError("No trained PROMETHEUS core checkpoint found in checkpoints/")


def inspect_multimodal_bundle(inputs: dict[str, Any]) -> dict[str, Any]:
    """Encode any subset of {text, image_patch, audio_speech, structured_numeric,
    temporal_sequence, graph_mesh, spatial_obs} into the trained shared latent workspace.
    """
    model = _load_trained_multimodal_core()
    encoded_tensors: dict[str, torch.Tensor] = {}
    per_modality_norms: dict[str, float] = {}

    with torch.no_grad():
        for mod_key, raw_val in inputs.items():
            if isinstance(raw_val, (list, np.ndarray)) and len(raw_val) > 0 and isinstance(raw_val[0], (int, float)):
                arr = np.asarray(raw_val, dtype=np.float32)
            else:
                arr = featurize_payload(raw_val, dim=128)
            xt = torch.from_numpy(arr[None, :]).float()
            zt = model.encoder.encode(xt, modality=mod_key)
            encoded_tensors[mod_key] = zt
            per_modality_norms[mod_key] = round(float(zt.norm().item()), 4)

        fused_z = torch.stack(list(encoded_tensors.values()), dim=0).mean(dim=0)
        mods = list(encoded_tensors.keys())
        pairwise_cos: dict[str, float] = {}
        for i in range(len(mods)):
            for j in range(i + 1, len(mods)):
                c = float(F.cosine_similarity(encoded_tensors[mods[i]], encoded_tensors[mods[j]]).item())
                pairwise_cos[f"{mods[i]}_vs_{mods[j]}"] = round(c, 4)

    return {
        "telemetry_kind": "ACTUAL_TRAINED_MULTIMODAL_ENCODER",
        "active_modalities": mods,
        "shared_latent_dim": int(fused_z.shape[-1]),
        "per_modality_l2_norm": per_modality_norms,
        "pairwise_latent_cosine": pairwise_cos,
        "fused_workspace_preview_8d": [round(float(v), 4) for v in fused_z[0, :8].tolist()],
    }


def run_multimodal_lab_demo() -> dict[str, Any]:
    model = _load_trained_multimodal_core()
    loader = SupermixDataprojectLoader(DATAPROJECT_CACHE)
    mm_te = build_digits_and_paired_multimodal(loader, "test", max_records=600)
    mm_tr = build_digits_and_paired_multimodal(loader, "train", max_records=2000)
    kd_te = build_keydoor_dataset(loader, "test", max_records=16)
    pm_te, _ = build_phone_motion_dataset(loader, "test", max_records=16)
    mp_te = build_mesh_passage_dataset(loader, "test", max_records=16)
    wine_sample = next(loader.stream_split("wine_quality", "test", max_records=1)).input_payload
    text_sample = next(loader.stream_split("lexical_hard", "test", max_records=1)).input_payload

    # 1. Seven-modality simultaneous fusion inspection
    bundle_res = inspect_multimodal_bundle({
        "text": text_sample,
        "image_patch": mm_te["image"]["x"][0].tolist(),
        "audio_speech": mm_te["audio"]["x"][0].tolist(),
        "structured_numeric": wine_sample,
        "temporal_sequence": pm_te["x"][0].tolist(),
        "graph_mesh": mp_te["x"][0].tolist(),
        "spatial_obs": kd_te["x"][0, :55].tolist(),
    })

    # 2. Cross-modal Audio -> Image class-prototype retrieval with trained encoder + Procrustes
    with torch.no_grad():
        zi_tr = model.encoder.encode(torch.from_numpy(mm_tr["image"]["x"]).float(), "image_patch").numpy()
        za_tr = model.encoder.encode(torch.from_numpy(mm_tr["audio"]["x"]).float(), "audio_speech").numpy()
        zi_te = model.encoder.encode(torch.from_numpy(mm_te["image"]["x"]).float(), "image_patch").numpy()
        za_te = model.encoder.encode(torch.from_numpy(mm_te["audio"]["x"]).float(), "audio_speech").numpy()

    src_p, tgt_p = [], []
    for c in range(10):
        ii = np.where(mm_tr["image"]["y"] == c)[0]
        ai = np.where(mm_tr["audio"]["y"] == c)[0]
        k = min(len(ii), len(ai), 60)
        src_p.append(za_tr[ai[:k]])
        tgt_p.append(zi_tr[ii[:k]])
    R, mu_a, mu_b = fit_orthogonal_procrustes(np.vstack(src_p), np.vstack(tgt_p))
    proto_aud_te = np.stack([apply_procrustes(za_te[mm_te["audio"]["y"] == c].mean(0, keepdims=True), R, mu_a, mu_b)[0] for c in range(10)])
    proto_img_te = np.stack([zi_te[mm_te["image"]["y"] == c].mean(0) for c in range(10)])
    retrieval = cross_modal_retrieval_at_k(proto_aud_te, proto_img_te, ks=(1, 3))

    # 3. Trained paired_digits audio-image agreement evaluation if head present
    paired_acc = None
    if "paired_digits" in model.heads:
        with torch.no_grad():
            xb_img = torch.from_numpy(mm_te["paired"]["x_image"]).float()
            xb_aud = torch.from_numpy(mm_te["paired"]["x_audio"]).float()
            st = model.init_runtime_state(len(xb_img))
            _, st, _ = model.forward_step(xb_img, "paired_digits", "image_patch", state=st)
            lg, _, _ = model.forward_step(xb_aud, "paired_digits", "audio_speech", state=st)
            paired_acc = float((lg.argmax(-1).numpy() == mm_te["paired"]["y"]).mean())

    report = {
        "seven_modality_fusion_probe": bundle_res,
        "heldout_test_audio_to_image_prototype_retrieval": retrieval,
        "paired_digits_multimodal_agreement_test_acc": paired_acc,
    }
    out_p = REPO_ROOT / "research" / "evidence" / "app_multimodal_lab_verification.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="PROMETHEUS Multimodal Lab")
    parser.add_argument("--headless-demo", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_multimodal_lab_demo(), indent=2))


if __name__ == "__main__":
    main()
