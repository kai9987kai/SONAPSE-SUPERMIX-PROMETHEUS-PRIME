"""Phase 2: SUPERMIX Dataproject Audit, Adaptive Curriculum Study, Conventional
Baselines & First Trained PROMETHEUS Intelligence Core (Sections 4, 5.1, 11, 15, 16).

Trains real multi-task recurrent & multimodal models on CPU across multiple seeds,
compares adaptive vs uniform vs fixed curricula, benchmarks Linear/1-NN/MLP/GRU/LSTM/
Small-Transformer/Reservoir baselines, verifies multimodal vs unimodal fusion on
`paired_digits`, tests Platonic CKA/RSA/Procrustes transfer, and saves resumable
checkpoints plus standalone framework-independent exports.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from environments.gridworld import TEST0, TRAIN0, VAL0, EgoConsensusWrapper, evaluate_gridworld
from prometheus.architecture import PrometheusConfig, PrometheusPrimeModel
from prometheus.datasets import (
    resolve_cache_dir,
    AdaptiveCurriculumScheduler,
    SupermixDataprojectLoader,
    build_digits_and_paired_multimodal,
    build_keydoor_dataset,
    build_memory_fork_dataset,
    build_mesh_passage_dataset,
    build_phone_motion_dataset,
    build_unit_chains_dataset,
)
from prometheus.distillation import CompactGRUPolicy, collect_teacher_trajectories, distillation_step_loss
from prometheus.evaluation.nexus_bridge import NexusExperimentManifest, paired_bootstrap_ci
from prometheus.learning import EchoStateReservoirClassifier
from prometheus.modalities import (
    apply_procrustes,
    cross_modal_retrieval_at_k,
    fit_orthogonal_procrustes,
    linear_cka,
    representational_similarity_rsa,
)
from prometheus.runtime import NumPyPicoAgent, write_expert_pack

DATAPROJECT_CACHE = resolve_cache_dir('dataproject_cache')


class SequenceBaselineModel(nn.Module):
    """Parameter-matched MLP, GRU, LSTM, or Small Transformer baseline for sequential & tabular benchmarks."""

    def __init__(self, kind: str, in_dim: int, seq_len: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.kind = kind
        self.in_dim = in_dim
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim

        if kind == "mlp":
            self.net = nn.Sequential(
                nn.Linear(in_dim * seq_len, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, out_dim),
            )
        elif kind == "gru":
            self.rnn = nn.GRU(in_dim, hidden_dim, batch_first=True)
            self.head = nn.Linear(hidden_dim, out_dim)
        elif kind == "lstm":
            self.rnn = nn.LSTM(in_dim, hidden_dim, batch_first=True)
            self.head = nn.Linear(hidden_dim, out_dim)
        elif kind == "transformer":
            d_model = max(16, (hidden_dim // 4) * 4)
            self.in_proj = nn.Linear(in_dim, d_model)
            self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=4,
                dim_feedforward=d_model * 2,
                dropout=0.05,
                batch_first=True,
                activation="gelu",
            )
            self.tr = nn.TransformerEncoder(enc_layer, num_layers=2)
            self.head = nn.Linear(d_model, out_dim)
        else:
            raise ValueError(f"Unknown baseline kind {kind}")

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        if self.kind == "mlp":
            return self.net(x_seq.reshape(x_seq.shape[0], -1))
        if self.kind in ("gru", "lstm"):
            out, _ = self.rnn(x_seq)
            return self.head(out[:, -1, :])
        h = self.in_proj(x_seq) + self.pos_emb[:, : x_seq.shape[1], :]
        h = self.tr(h)
        return self.head(h[:, -1, :])


def _eval_classifier_torch(model: nn.Module, x: np.ndarray, y: np.ndarray, batch_size: int = 256) -> tuple[float, float]:
    model.eval()
    correct = 0
    total_loss = 0.0
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            xb = torch.from_numpy(x[i : i + batch_size]).float()
            yb = torch.from_numpy(y[i : i + batch_size]).long()
            lg = model(xb)
            total_loss += float(F.cross_entropy(lg, yb, reduction="sum").item())
            correct += int((torch.argmax(lg, dim=-1) == yb).sum().item())
    return correct / max(1, len(x)), total_loss / max(1, len(x))


def train_multitask_core(
    tasks_data: dict[str, dict[str, Any]],
    curriculum_mode: str,
    seed: int,
    steps: int = 420,
    batch_size: int = 64,
) -> tuple[PrometheusPrimeModel, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    task_heads = {t: info["num_classes"] for t, info in tasks_data.items()}
    task_heads["gridworld"] = 4
    cfg = PrometheusConfig(
        latent_dim=64,
        hidden_dim=64,
        connectome_mode="gru",
        task_heads=task_heads,
    )
    model = PrometheusPrimeModel(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = AdaptiveCurriculumScheduler(list(tasks_data.keys()), mode=curriculum_mode, seed=seed)

    loss_curve: list[float] = []
    for step in range(steps):
        tname = sched.sample_task()
        tinfo = tasks_data[tname]
        x_tr, y_tr = tinfo["train_x"], tinfo["train_y"]
        idx = rng.integers(0, len(x_tr), size=min(batch_size, len(x_tr)))
        xb = torch.from_numpy(x_tr[idx]).float()
        yb = torch.from_numpy(y_tr[idx]).long()

        model.train()
        opt.zero_grad()
        if tinfo.get("is_sequence"):
            # True recurrent step-by-step roll over sequence events (e.g. memory_fork)
            st = model.init_runtime_state(xb.shape[0])
            logits = None
            for t_i in range(xb.shape[1]):
                logits, st, tel = model.forward_step(xb[:, t_i, :], task_name=tname, modality=tinfo["modality"], state=st)
            assert logits is not None
        elif tinfo.get("is_paired_multimodal"):
            z_img = model.encoder.encode(xb[:, :64], modality="image_patch")
            z_aud = model.encoder.encode(xb[:, 64:], modality="audio_speech")
            # Fuse into recurrent core via two sequential multimodalworkspace steps
            st = model.init_runtime_state(xb.shape[0])
            _, st, _ = model.forward_step(xb[:, :64], task_name=tname, modality="image_patch", state=st)
            logits, st, tel = model.forward_step(xb[:, 64:], task_name=tname, modality="audio_speech", state=st)
            # Auxiliary contrastive alignment when audio and image match (y == 1)
            match_mask = (yb == 1)
            aux = (
                0.20 * model.encoder.contrastive_alignment_loss(z_img[match_mask], z_aud[match_mask])
                if int(match_mask.sum().item()) >= 4
                else torch.tensor(0.0)
            )
            loss = F.cross_entropy(logits, yb) + aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.update(tname, float(loss.item()), float(tel["entropy_mean"]))
            loss_curve.append(float(loss.item()))
            continue
        else:
            logits, _, tel = model.forward_step(xb, task_name=tname, modality=tinfo["modality"])

        loss = F.cross_entropy(logits, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        sched.update(tname, float(loss.item()), float(tel["entropy_mean"]))
        loss_curve.append(float(loss.item()))

    # Evaluate across all tasks on validation and test splits
    model.eval()
    eval_metrics: dict[str, dict[str, float]] = {"validation": {}, "test": {}}
    with torch.no_grad():
        for sp_key, x_field, y_field in [("validation", "val_x", "val_y"), ("test", "test_x", "test_y")]:
            for tname, tinfo in tasks_data.items():
                xe, ye = tinfo[x_field], tinfo[y_field]
                xb = torch.from_numpy(xe).float()
                yb = torch.from_numpy(ye).long()
                if tinfo.get("is_sequence"):
                    st = model.init_runtime_state(xb.shape[0])
                    lg = None
                    for t_i in range(xb.shape[1]):
                        lg, st, _ = model.forward_step(xb[:, t_i, :], task_name=tname, modality=tinfo["modality"], state=st)
                    assert lg is not None
                elif tinfo.get("is_paired_multimodal"):
                    st = model.init_runtime_state(xb.shape[0])
                    _, st, _ = model.forward_step(xb[:, :64], task_name=tname, modality="image_patch", state=st)
                    lg, st, _ = model.forward_step(xb[:, 64:], task_name=tname, modality="audio_speech", state=st)
                else:
                    lg, _, _ = model.forward_step(xb, task_name=tname, modality=tinfo["modality"])
                acc = float((torch.argmax(lg, dim=-1) == yb).float().mean().item())
                eval_metrics[sp_key][tname] = acc

    return model, {
        "curriculum_mode": curriculum_mode,
        "seed": seed,
        "visit_counts": sched.visit_counts,
        "final_train_loss_ema": float(np.mean(loss_curve[-30:])),
        "validation": eval_metrics["validation"],
        "test": eval_metrics["test"],
        "validation_mean": float(np.mean(list(eval_metrics["validation"].values()))),
        "test_mean": float(np.mean(list(eval_metrics["test"].values()))),
    }


def main() -> None:
    t_start = time.perf_counter()
    loader = SupermixDataprojectLoader(DATAPROJECT_CACHE)

    # 1. Audit representative Dataproject splits & contamination
    print("[Phase 2.1] Auditing supermix-dataproject splits, licences, and group independence...", flush=True)
    audited_configs = [
        "memory_fork", "keydoor", "grid_planning", "handwritten_digits", "spoken_digits",
        "paired_digits", "phone_motion", "mesh_passage", "unit_chains", "contrast",
        "rain_garden", "ledger_restore", "plan_verification", "lexical", "lexical_hard",
    ]
    audit_results = {cfg: loader.audit_config(cfg) for cfg in audited_configs}
    for cfg, ar in audit_results.items():
        print(
            f"  {cfg:20s}: counts={ar['raw_counts']} groups={ar['independent_group_counts']['train']} "
            f"train_test_group_overlap={ar['train_test_group_overlap']} lic={ar['licence']}",
            flush=True,
        )

    # 2. Build multimodal & sequential task suite
    print("[Phase 2.2] Loading modality-native training, validation, and sealed test tensors...", flush=True)
    mf_tr = build_memory_fork_dataset(loader, "train", max_records=1600, max_seq_len=24)
    mf_va = build_memory_fork_dataset(loader, "validation", max_records=400, max_seq_len=24)
    mf_te = build_memory_fork_dataset(loader, "test", max_records=400, max_seq_len=24)

    kd_tr = build_keydoor_dataset(loader, "train", max_records=1800)
    kd_va = build_keydoor_dataset(loader, "validation", max_records=400)
    kd_te = build_keydoor_dataset(loader, "test", max_records=400)

    uc_tr = build_unit_chains_dataset(loader, "train", max_records=1800)
    uc_va = build_unit_chains_dataset(loader, "validation", max_records=400)
    uc_te = build_unit_chains_dataset(loader, "test", max_records=400)

    mm_tr = build_digits_and_paired_multimodal(loader, "train", max_records=2000)
    mm_va = build_digits_and_paired_multimodal(loader, "validation", max_records=500)
    mm_te = build_digits_and_paired_multimodal(loader, "test", max_records=500)

    pm_tr, pm_vocab = build_phone_motion_dataset(loader, "train", max_records=1800)
    pm_va, _ = build_phone_motion_dataset(loader, "validation", activity_vocab=pm_vocab, max_records=400)
    pm_te, _ = build_phone_motion_dataset(loader, "test", activity_vocab=pm_vocab, max_records=400)

    mp_tr = build_mesh_passage_dataset(loader, "train", max_records=1600)
    mp_va = build_mesh_passage_dataset(loader, "validation", max_records=400)
    mp_te = build_mesh_passage_dataset(loader, "test", max_records=400)

    tasks_data = {
        "memory_fork": {
            "modality": "temporal_sequence",
            "is_sequence": True,
            "num_classes": 2,
            "train_x": mf_tr["x_seq"], "train_y": mf_tr["y"],
            "val_x": mf_va["x_seq"], "val_y": mf_va["y"],
            "test_x": mf_te["x_seq"], "test_y": mf_te["y"],
        },
        "keydoor": {
            "modality": "spatial_obs",
            "num_classes": 5,
            "train_x": kd_tr["x"], "train_y": kd_tr["y"],
            "val_x": kd_va["x"], "val_y": kd_va["y"],
            "test_x": kd_te["x"], "test_y": kd_te["y"],
        },
        "unit_chains": {
            "modality": "structured_numeric",
            "num_classes": 6,
            "train_x": uc_tr["x"], "train_y": uc_tr["y"],
            "val_x": uc_va["x"], "val_y": uc_va["y"],
            "test_x": uc_te["x"], "test_y": uc_te["y"],
        },
        "handwritten_digits": {
            "modality": "image_patch",
            "num_classes": 10,
            "train_x": mm_tr["image"]["x"], "train_y": mm_tr["image"]["y"],
            "val_x": mm_va["image"]["x"], "val_y": mm_va["image"]["y"],
            "test_x": mm_te["image"]["x"], "test_y": mm_te["image"]["y"],
        },
        "spoken_digits": {
            "modality": "audio_speech",
            "num_classes": 10,
            "train_x": mm_tr["audio"]["x"], "train_y": mm_tr["audio"]["y"],
            "val_x": mm_va["audio"]["x"], "val_y": mm_va["audio"]["y"],
            "test_x": mm_te["audio"]["x"], "test_y": mm_te["audio"]["y"],
        },
        "paired_digits": {
            "modality": "image_patch",
            "is_paired_multimodal": True,
            "num_classes": 2,
            "train_x": np.concatenate([mm_tr["paired"]["x_image"], mm_tr["paired"]["x_audio"]], axis=1),
            "train_y": mm_tr["paired"]["y"],
            "val_x": np.concatenate([mm_va["paired"]["x_image"], mm_va["paired"]["x_audio"]], axis=1),
            "val_y": mm_va["paired"]["y"],
            "test_x": np.concatenate([mm_te["paired"]["x_image"], mm_te["paired"]["x_audio"]], axis=1),
            "test_y": mm_te["paired"]["y"],
        },
        "phone_motion": {
            "modality": "temporal_sequence",
            "num_classes": len(pm_vocab),
            "train_x": pm_tr["x"], "train_y": pm_tr["y"],
            "val_x": pm_va["x"], "val_y": pm_va["y"],
            "test_x": pm_te["x"], "test_y": pm_te["y"],
        },
        "mesh_passage": {
            "modality": "graph_mesh",
            "num_classes": 8,
            "train_x": mp_tr["x"], "train_y": mp_tr["y"],
            "val_x": mp_va["x"], "val_y": mp_va["y"],
            "test_x": mp_te["x"], "test_y": mp_te["y"],
        },
    }

    # 3. Conventional Baselines on `memory_fork` (sequential memory) & `handwritten_digits` (Section 11)
    print("[Phase 2.3] Running matched conventional baselines (Random, 1-NN, Linear, Reservoir, MLP, GRU, LSTM, Transformer)...", flush=True)
    conventional_baselines: dict[str, Any] = {}
    rng0 = np.random.default_rng(7)
    conventional_baselines["random_guess"] = {
        "memory_fork_test_acc": float(np.mean(rng0.integers(0, 2, size=len(mf_te["y"])) == mf_te["y"])),
        "digits_test_acc": float(np.mean(rng0.integers(0, 10, size=len(mm_te["image"]["y"])) == mm_te["image"]["y"])),
    }

    knn_mf = KNeighborsClassifier(n_neighbors=3).fit(mf_tr["x_flat"], mf_tr["y"])
    knn_dg = KNeighborsClassifier(n_neighbors=3).fit(mm_tr["image"]["x"], mm_tr["image"]["y"])
    conventional_baselines["nearest_neighbour_3nn"] = {
        "memory_fork_test_acc": float(np.mean(knn_mf.predict(mf_te["x_flat"]) == mf_te["y"])),
        "digits_test_acc": float(np.mean(knn_dg.predict(mm_te["image"]["x"]) == mm_te["image"]["y"])),
    }

    lin_mf = RidgeClassifier(alpha=1.0).fit(mf_tr["x_flat"], mf_tr["y"])
    lin_dg = RidgeClassifier(alpha=1.0).fit(mm_tr["image"]["x"], mm_tr["image"]["y"])
    conventional_baselines["linear_ridge"] = {
        "memory_fork_test_acc": float(np.mean(lin_mf.predict(mf_te["x_flat"]) == mf_te["y"])),
        "digits_test_acc": float(np.mean(lin_dg.predict(mm_te["image"]["x"]) == mm_te["image"]["y"])),
    }

    res_mf = EchoStateReservoirClassifier(in_dim=mf_tr["x_flat"].shape[1], reservoir_dim=128)
    res_mf.fit(mf_tr["x_flat"], mf_tr["y"], num_classes=2)
    res_dg = EchoStateReservoirClassifier(in_dim=64, reservoir_dim=128)
    res_dg.fit(mm_tr["image"]["x"], mm_tr["image"]["y"], num_classes=10)
    conventional_baselines["echo_state_reservoir"] = {
        "memory_fork_test_acc": float(np.mean(res_mf.predict(mf_te["x_flat"]) == mf_te["y"])),
        "digits_test_acc": float(np.mean(res_dg.predict(mm_te["image"]["x"]) == mm_te["image"]["y"])),
    }

    for b_kind in ("mlp", "gru", "lstm", "transformer"):
        torch.manual_seed(7)
        bm = SequenceBaselineModel(b_kind, in_dim=10, seq_len=24, hidden_dim=48, out_dim=2)
        bopt = torch.optim.AdamW(bm.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ep in range(18):
            perm = np.random.permutation(len(mf_tr["x_seq"]))
            for i in range(0, len(perm), 64):
                sl = perm[i : i + 64]
                xb = torch.from_numpy(mf_tr["x_seq"][sl]).float()
                yb = torch.from_numpy(mf_tr["y"][sl]).long()
                bopt.zero_grad()
                loss = F.cross_entropy(bm(xb), yb)
                loss.backward()
                bopt.step()
        val_acc, _ = _eval_classifier_torch(bm, mf_va["x_seq"], mf_va["y"])
        test_acc, _ = _eval_classifier_torch(bm, mf_te["x_seq"], mf_te["y"])
        params_b = sum(p.numel() for p in bm.parameters())
        conventional_baselines[b_kind] = {
            "parameters": int(params_b),
            "memory_fork_val_acc": val_acc,
            "memory_fork_test_acc": test_acc,
        }
        print(f"  Baseline {b_kind:12s} ({params_b:6d} params): memory_fork val={val_acc*100:.1f}% test={test_acc*100:.1f}%", flush=True)

    # 4. Compare Adaptive Curriculum vs Uniform vs Fixed Schedule across 3 seeds [7, 23, 42]
    print("[Phase 2.4] Comparing Adaptive Curriculum vs Uniform vs Fixed Schedule across seeds [7, 23, 42]...", flush=True)
    curriculum_results: dict[str, list[dict[str, Any]]] = {"uniform": [], "fixed_schedule": [], "adaptive": []}
    best_core_model: PrometheusPrimeModel | None = None
    best_val_score = -1.0

    tracemalloc.start()
    for mode in ("uniform", "fixed_schedule", "adaptive"):
        for s in (7, 23, 42):
            m_trained, stats = train_multitask_core(tasks_data, curriculum_mode=mode, seed=s, steps=450)
            curriculum_results[mode].append(stats)
            if stats["validation_mean"] > best_val_score:
                best_val_score = stats["validation_mean"]
                best_core_model = copy.deepcopy(m_trained)
        val_means = [r["validation_mean"] for r in curriculum_results[mode]]
        test_means = [r["test_mean"] for r in curriculum_results[mode]]
        print(
            f"  Curriculum {mode:15s}: val_mean={np.mean(val_means)*100:.2f}% ± {np.std(val_means)*100:.2f}% | "
            f"test_mean={np.mean(test_means)*100:.2f}% ± {np.std(test_means)*100:.2f}%",
            flush=True,
        )
    _, peak_ram_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert best_core_model is not None

    # 5. Full Multimodal vs Single-Modality Ablation + Platonic Alignment Diagnostics (Sections 5.1 & 11)
    print("[Phase 2.5] Evaluating Multimodal vs Single-Modality inputs & Platonic CKA/RSA/Procrustes transfer...", flush=True)
    px_te = tasks_data["paired_digits"]["test_x"]
    py_te = tasks_data["paired_digits"]["test_y"]
    with torch.no_grad():
        xb_full = torch.from_numpy(px_te).float()
        # Full audio + image
        st_f = best_core_model.init_runtime_state(len(xb_full))
        _, st_f, _ = best_core_model.forward_step(xb_full[:, :64], "paired_digits", "image_patch", st_f)
        lg_full, _, _ = best_core_model.forward_step(xb_full[:, 64:], "paired_digits", "audio_speech", st_f)
        acc_full_mm = float((torch.argmax(lg_full, dim=-1).numpy() == py_te).mean())

        # Image-only ablation (audio zeroed)
        st_i = best_core_model.init_runtime_state(len(xb_full))
        _, st_i, _ = best_core_model.forward_step(xb_full[:, :64], "paired_digits", "image_patch", st_i)
        lg_img_only, _, _ = best_core_model.forward_step(torch.zeros_like(xb_full[:, 64:]), "paired_digits", "audio_speech", st_i)
        acc_img_only = float((torch.argmax(lg_img_only, dim=-1).numpy() == py_te).mean())

        # Audio-only ablation (image zeroed)
        st_a = best_core_model.init_runtime_state(len(xb_full))
        _, st_a, _ = best_core_model.forward_step(torch.zeros_like(xb_full[:, :64]), "paired_digits", "image_patch", st_a)
        lg_aud_only, _, _ = best_core_model.forward_step(xb_full[:, 64:], "paired_digits", "audio_speech", st_a)
        acc_aud_only = float((torch.argmax(lg_aud_only, dim=-1).numpy() == py_te).mean())

        # Platonic Representation Alignment test: transfer frozen image digit head to Procrustes-aligned audio embeddings!
        z_img_tr = best_core_model.encoder.encode(torch.from_numpy(mm_tr["image"]["x"]).float(), "image_patch").numpy()
        z_aud_tr = best_core_model.encoder.encode(torch.from_numpy(mm_tr["audio"]["x"]).float(), "audio_speech").numpy()
        # Pair by digit class prototypes (0..9) + matched class samples for Procrustes alignment
        paired_src, paired_tgt = [], []
        for d_cls in range(10):
            i_idx = np.where(mm_tr["image"]["y"] == d_cls)[0]
            a_idx = np.where(mm_tr["audio"]["y"] == d_cls)[0]
            m_cnt = min(len(i_idx), len(a_idx), 120)
            paired_src.append(z_aud_tr[a_idx[:m_cnt]])
            paired_tgt.append(z_img_tr[i_idx[:m_cnt]])
        A_aud = np.vstack(paired_src)
        B_img = np.vstack(paired_tgt)
        R_proc, mu_aud, mu_img = fit_orthogonal_procrustes(A_aud, B_img)
        A_aligned = apply_procrustes(A_aud, R_proc, mu_aud, mu_img)
        cka_val = linear_cka(A_aud, B_img)
        rsa_val = representational_similarity_rsa(A_aud, B_img)
        # Cross-modal class prototype retrieval
        proto_aud = np.stack([apply_procrustes(z_aud_tr[mm_tr["audio"]["y"] == c].mean(0, keepdims=True), R_proc, mu_aud, mu_img)[0] for c in range(10)])
        proto_img = np.stack([z_img_tr[mm_tr["image"]["y"] == c].mean(0) for c in range(10)])
        retrieval = cross_modal_retrieval_at_k(proto_aud, proto_img, ks=(1, 3))

        # Test zero-shot frozen linear readout transfer before vs after Orthogonal Procrustes
        img_probe = RidgeClassifier(alpha=1.0).fit(z_img_tr, mm_tr["image"]["y"])
        z_aud_te = best_core_model.encoder.encode(torch.from_numpy(mm_te["audio"]["x"]).float(), "audio_speech").numpy()
        zeroshot_unaligned_acc = float(np.mean(img_probe.predict(z_aud_te) == mm_te["audio"]["y"]))
        zeroshot_procrustes_acc = float(
            np.mean(img_probe.predict(apply_procrustes(z_aud_te, R_proc, mu_aud, mu_img)) == mm_te["audio"]["y"])
        )

    print(
        f"  Paired digits: Full Multimodal={acc_full_mm*100:.1f}% vs Image-only={acc_img_only*100:.1f}% vs Audio-only={acc_aud_only*100:.1f}%",
        flush=True,
    )
    print(
        f"  Platonic Alignment (Audio->Image): CKA={cka_val:.3f}, RSA={rsa_val:.3f}, "
        f"Zero-Shot Frozen Readout Transfer: unaligned={zeroshot_unaligned_acc*100:.1f}% -> Procrustes={zeroshot_procrustes_acc*100:.1f}%",
        flush=True,
    )

    # 6. Train Closed-Loop PROMETHEUS-EDGE Recurrent Navigation Agent (H=40, QAT INT4) & Verify Save/Restore
    print("[Phase 2.6] Training real closed-loop PROMETHEUS-EDGE recurrent GridWorld agent (H=40, QAT-INT4 + DAgger)...", flush=True)
    pico1_teacher = NumPyPicoAgent(REPO_ROOT / "checkpoints" / "upstream_baselines" / "pico1_teacher.pico")
    traj_r1 = collect_teacher_trajectories(pico1_teacher, range(TRAIN0, TRAIN0 + 320), seq_len=45)

    torch.manual_seed(7)
    edge_student = CompactGRUPolicy(in_dim=55, hidden_dim=40, out_dim=4, qat_bits=4)
    e_opt = torch.optim.AdamW(edge_student.parameters(), lr=4e-3, weight_decay=1e-4)
    for ep in range(28):
        perm = np.random.permutation(len(traj_r1["obs"]))
        for i in range(0, len(perm), 32):
            sl = perm[i : i + 32]
            obs_b = torch.from_numpy(traj_r1["obs"][sl]).float()
            tl_b = torch.from_numpy(traj_r1["teacher_logits"][sl]).float()
            ta_b = torch.from_numpy(traj_r1["teacher_actions"][sl]).long()
            e_opt.zero_grad()
            slg, sh = edge_student.forward_sequence(obs_b)
            loss = distillation_step_loss(slg, sh, tl_b, None, ta_b, mode="logit_kd")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(edge_student.parameters(), 1.5)
            e_opt.step()

    # One DAgger on-policy refinement round
    tmp_edge_bytes = edge_student.export_v1(None, weight_dtype="i4", bias_dtype="f16")
    traj_r2 = collect_teacher_trajectories(
        pico1_teacher,
        range(TRAIN0 + 500, TRAIN0 + 740),
        seq_len=45,
        student_rollout_agent=NumPyPicoAgent(tmp_edge_bytes),
    )
    all_obs = np.concatenate([traj_r1["obs"], traj_r2["obs"]], axis=0)
    all_tl = np.concatenate([traj_r1["teacher_logits"], traj_r2["teacher_logits"]], axis=0)
    all_ta = np.concatenate([traj_r1["teacher_actions"], traj_r2["teacher_actions"]], axis=0)
    for ep in range(20):
        perm = np.random.permutation(len(all_obs))
        for i in range(0, len(perm), 32):
            sl = perm[i : i + 32]
            e_opt.zero_grad()
            slg, sh = edge_student.forward_sequence(torch.from_numpy(all_obs[sl]).float())
            loss = distillation_step_loss(
                slg,
                sh,
                torch.from_numpy(all_tl[sl]).float(),
                None,
                torch.from_numpy(all_ta[sl]).long(),
                mode="logit_kd",
            )
            loss.backward()
            e_opt.step()

    edge_export_path = REPO_ROOT / "exports" / "prometheus_micro_h40.pico"
    edge_export_path.parent.mkdir(parents=True, exist_ok=True)
    edge_blob = edge_student.export_v1(
        edge_export_path,
        weight_dtype="i4",
        bias_dtype="f16",
        meta={"name": "PROMETHEUS-MICRO-H40", "tag": "trained_qat4_dagger"},
    )
    standalone_edge = NumPyPicoAgent(edge_export_path)
    edge_val = evaluate_gridworld(standalone_edge, range(VAL0, VAL0 + 128), {"noise": 0.0})
    edge_test_clean = evaluate_gridworld(standalone_edge, range(TEST0, TEST0 + 128), {"noise": 0.0})
    edge_test_noisy_ego = evaluate_gridworld(
        EgoConsensusWrapper(NumPyPicoAgent(edge_export_path)),
        range(TEST0, TEST0 + 128),
        {"noise": 0.05},
    )
    print(
        f"  Trained PROMETHEUS-MICRO-H40 ({len(edge_blob)} B): val={edge_val['success_rate']*100:.1f}%, "
        f"test_clean={edge_test_clean['success_rate']*100:.1f}%, test_5%noise+Ego={edge_test_noisy_ego['success_rate']*100:.1f}%",
        flush=True,
    )

    # 7. Save Resumable Core Checkpoint & Verify Bit-Exact Restore + PROMPK01 Disk Capsule
    ckpt_dir = REPO_ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    core_ckpt_path = ckpt_dir / "prometheus_core_baseline.pt"
    torch.save(
        {
            "config": best_core_model.cfg.__dict__,
            "model_state_dict": best_core_model.state_dict(),
            "steps_completed": 450,
            "best_validation_mean": best_val_score,
            "phone_motion_vocab": pm_vocab,
        },
        core_ckpt_path,
    )
    # Verify bit-exact restore
    restored_payload = torch.load(core_ckpt_path, map_location="cpu", weights_only=True)
    restored_model = PrometheusPrimeModel(PrometheusConfig(**restored_payload["config"]))
    restored_model.load_state_dict(restored_payload["model_state_dict"])
    restored_model.eval()
    best_core_model.eval()
    with torch.no_grad():
        probe_x = torch.from_numpy(kd_te["x"][:16]).float()
        lg_orig, _, _ = best_core_model.forward_step(probe_x, "keydoor", "spatial_obs")
        lg_rest, _, _ = restored_model.forward_step(probe_x, "keydoor", "spatial_obs")
        restore_max_diff = float((lg_orig - lg_rest).abs().max().item())
    assert restore_max_diff == 0.0, f"Checkpoint restore drift {restore_max_diff}"

    # Measure core inference latency
    t_lat0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(200):
            best_core_model.forward_step(probe_x[:1], "keydoor", "spatial_obs")
    core_step_latency_ms = ((time.perf_counter() - t_lat0) * 1000.0) / 200.0

    # Export memory-mapped PROMPK01 capsule
    resident_np = {
        k: v.detach().cpu().numpy()
        for k, v in best_core_model.state_dict().items()
        if not k.startswith("heads.")
    }
    head_blocks = {
        f"head_{tname}": {
            "weight": best_core_model.heads[tname].weight.detach().cpu().numpy(),
            "bias": best_core_model.heads[tname].bias.detach().cpu().numpy(),
        }
        for tname in best_core_model.heads
    }
    pack_receipt = write_expert_pack(
        REPO_ROOT / "exports" / "prometheus_core_baseline.prompk",
        resident_tensors=resident_np,
        expert_blocks=head_blocks,
        precision_map={f"head_{t}": "i8" for t in best_core_model.heads},
        metadata={"architecture": "PROMETHEUS-CORE-BASELINE", "val_mean": best_val_score},
    )

    phase2_summary = {
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "peak_training_traced_ram_mb": round(peak_ram_bytes / (1024 * 1024), 2),
        "core_inference_latency_ms": round(core_step_latency_ms, 4),
        "core_parameters": best_core_model.parameter_accounting(),
        "core_checkpoint": {
            "path": "checkpoints/prometheus_core_baseline.pt",
            "bytes": core_ckpt_path.stat().st_size,
            "sha256": hashlib.sha256(core_ckpt_path.read_bytes()).hexdigest(),
            "restore_max_logit_diff": restore_max_diff,
        },
        "prompk_capsule": pack_receipt,
        "trained_navigation_agent": {
            "path": "exports/prometheus_micro_h40.pico",
            "bytes": len(edge_blob),
            "sha256": hashlib.sha256(edge_blob).hexdigest(),
            "parameters": sum(int(p.numel()) for p in edge_student.parameters()),
            "val_clean_128": edge_val["success_rate"],
            "test_clean_128": edge_test_clean["success_rate"],
            "test_noisy5_ego_128": edge_test_noisy_ego["success_rate"],
        },
        "dataproject_split_audit": audit_results,
        "conventional_baselines": conventional_baselines,
        "curriculum_comparison": {
            mode: {
                "runs": runs,
                "val_mean": float(np.mean([r["validation_mean"] for r in runs])),
                "val_std": float(np.std([r["validation_mean"] for r in runs])),
                "test_mean": float(np.mean([r["test_mean"] for r in runs])),
                "test_std": float(np.std([r["test_mean"] for r in runs])),
            }
            for mode, runs in curriculum_results.items()
        },
        "multimodal_vs_unimodal_paired_digits": {
            "full_audio_plus_image_test_acc": acc_full_mm,
            "image_only_test_acc": acc_img_only,
            "audio_only_test_acc": acc_aud_only,
            "multimodal_gain_over_best_unimodal_pp": round((acc_full_mm - max(acc_img_only, acc_aud_only)) * 100.0, 2),
        },
        "platonic_representation_alignment": {
            "audio_image_linear_cka": round(cka_val, 4),
            "audio_image_rsa_spearman": round(rsa_val, 4),
            "prototype_cross_modal_retrieval": retrieval,
            "zeroshot_frozen_readout_unaligned_acc": zeroshot_unaligned_acc,
            "zeroshot_frozen_readout_procrustes_acc": zeroshot_procrustes_acc,
            "zeroshot_transfer_gain_pp": round((zeroshot_procrustes_acc - zeroshot_unaligned_acc) * 100.0, 2),
        },
    }

    out_path = REPO_ROOT / "research" / "evidence" / "phase2_core_results.json"
    out_path.write_text(json.dumps(phase2_summary, indent=2), encoding="utf-8")

    NexusExperimentManifest(
        experiment_id="EXP-P2-CORE-AND-CURRICULUM",
        architecture_identity="PROMETHEUS-CORE-BASELINE_GRU64_MultimodalWorkspace",
        protocol="phase2_multitask_curriculum_and_conventional_baselines",
        hypothesis="Test adaptive curriculum vs uniform/fixed schedules, multimodal vs unimodal fusion, Platonic Procrustes zero-shot transfer, and first trained recurrent intelligence core.",
        training_steps=450,
        evaluation_metrics={
            "curriculum_uniform_val_acc": phase2_summary["curriculum_comparison"]["uniform"]["val_mean"],
            "curriculum_fixed_val_acc": phase2_summary["curriculum_comparison"]["fixed_schedule"]["val_mean"],
            "curriculum_adaptive_val_acc": phase2_summary["curriculum_comparison"]["adaptive"]["val_mean"],
            "curriculum_adaptive_test_acc": phase2_summary["curriculum_comparison"]["adaptive"]["test_mean"],
            "paired_digits_multimodal_acc": acc_full_mm,
            "paired_digits_image_only_acc": acc_img_only,
            "paired_digits_audio_only_acc": acc_aud_only,
            "platonic_zeroshot_unaligned_acc": zeroshot_unaligned_acc,
            "platonic_zeroshot_procrustes_acc": zeroshot_procrustes_acc,
            "trained_nav_micro_h40_clean_acc": edge_test_clean["success_rate"],
            "trained_nav_micro_h40_noisy5_ego_acc": edge_test_noisy_ego["success_rate"],
            "core_inference_latency_ms": core_step_latency_ms,
        },
        checkpoint_refs=["checkpoints/prometheus_core_baseline.pt", "exports/prometheus_micro_h40.pico"],
        evidence_quality="controlled_experiment",
    ).save(REPO_ROOT / "exports" / "nexus_central")

    print(f"[Phase 2] Complete in {phase2_summary['elapsed_seconds']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
