"""Stage and publish SONAPSE-SUPERMIX-PROMETHEUS-PRIME models, runtimes, and cards to Hugging Face Hub.

Usage:
    python scripts/publish_huggingface.py --stage-only
    python scripts/publish_huggingface.py --repo-id Kai9987kai/SONAPSE-SUPERMIX-PROMETHEUS-PRIME
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parents[1]


def build_hf_model_card(repo_id: str) -> str:
    sha_lines = (REPO_ROOT / "exports" / "SHA256SUMS").read_text(encoding="utf-8").strip()
    return f"""---
license: apache-2.0
library_name: pytorch
datasets:
  - Kai9987kai/supermix-dataproject
language:
  - en
tags:
  - sonapse
  - supermix
  - prometheus-prime
  - pico
  - edge-ai
  - quantization
  - int4
  - multimodal
  - continual-learning
  - neural-grafting
  - c99
  - webassembly
---

# SONAPSE-SUPERMIX-PROMETHEUS-PRIME

**Unified Adaptive Intelligence, Connectome Engineering, Multimodal Learning and Extreme Neural Compression**

- **Author / Owner:** Kai Piper (`kai9987kai`)
- **GitHub Repository:** https://github.com/kai9987kai/-SONAPSE-SUPERMIX-PROMETHEUS-PRIME
- **Hugging Face Release:** https://huggingface.co/{repo_id}
- **Primary Dataset:** [`Kai9987kai/supermix-dataproject`](https://huggingface.co/datasets/Kai9987kai/supermix-dataproject) (`38` configurations, `268,202` verified records @ `6372cd07d98a`)
- **Licence:** Apache-2.0 (with MIT third-party runtime attribution in `runtime_c99/LICENSE`)

---

## Architecture & Scientific Verdict

**SONAPSE-SUPERMIX-PROMETHEUS-PRIME** unites the `SONAPSE` and `SUPERMIX` research programmes with verified `AI Village` mechanisms (`SONAPSE-PICO`, `sonapse-pico-c99` `f1cea07`, `EgoConsensusWrapper`, WordNet orthographic-shortcut controls, row-scaled `INT4`/`INT8` sensitivity compression), `SONAPSE-PICO-ASCENT` recurrent neural grafting, `SONAPSE-PLATONIC` orthogonal Procrustes alignment, and `PROMPK01` memory-mapped LRU specialist paging.

Every candidate mechanism was tested under a preregistered **3-seed matched-budget acceptance protocol** (`research/evidence/acceptance_ledger.json`) governed by `EvidenceGuidedArchitectureController`:

| Mechanism ID | Baseline Mean | Candidate Mean | Mean Delta | Seed Wins | Verdict | Default Flagship |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M01_EGO_TORUS_CONSENSUS` | `10.07%` | `71.20%` | **`+61.13` pp** | `3/3` | **ACCEPTED** | Enabled (auto-off when sensor lag >= 1) |
| `M06_PROCRUSTES_NEURAL_GRAFT` | `29.17%` | `56.77%` | **`+27.60` pp** | `3/3` | **ACCEPTED** | Enabled (`ASCENT Core28`) |
| `M09_IMPORTANCE_REPLAY_CONTINUAL` | `46.16%` | `57.14%` | **`+10.98` pp** | `3/3` | **ACCEPTED** | Enabled |
| `M08_COUNTERFACTUAL_CREDIT` | `19.33%` | `21.11%` | `+1.78` pp | `2/3` | `EXPERIMENTAL_ONLY` | Disabled (`CI95_low < 0`) |
| `M03_CONNECTOME_PRIOR` (`MaleCNS-48`) | `49.24%` | `49.52%` | `+0.29` pp | `2/3` | `EXPERIMENTAL_ONLY` | Disabled (replicates `R-CNS-006`) |
| `M07_QLABS_DUST_LOCAL_PLASTICITY` | `91.48%` | `90.74%` | `-0.74` pp | `2/3` | `REJECTED` vs Backprop | Retained for non-diff `Step` units (`86.4%` vs ES `68.3%`) |
| `M04_SPARSE_SPECIALIST_TETHER` | `59.08%` | `57.62%` | `-1.46` pp | `0/3` | `REJECTED` | Disabled |
| `M10_STRUCTURAL_REGENERATION` | `50.48%` | `48.86%` | `-1.62` pp | `0/3` | `REJECTED` | Disabled |
| `M05_FAST_WEIGHT_WORKING_MEMORY` | `64.00%` | `50.38%` | `-13.62` pp | `0/3` | `REJECTED` | Disabled (`2.18x` latency) |

---

## Released Model Tiers & Memory Accounting

Disk footprint and active resident RAM are strictly separated for paged capsules:

| Tier | File | Package Size (Disk) | Active Resident RAM | Key Verified Benchmark |
| :--- | :--- | :---: | :---: | :--- |
| **PROMETHEUS-NANO-SUB5K** | `exports/prometheus_nano_sub5k_h24.pico` | `4,172 B` | `4,764 B` (C99 packed) | `36.7%` clean / `32.0%` noisy (`0.0901 cap/KB`) |
| **PROMETHEUS-NANO** | `exports/prometheus_nano_h32.pico` | `5,704 B` | `6,720 B` (C99 packed) | `54.7%` clean / `45.3%` noisy (**`0.0982 cap/KB`**, `14.6x` PICO-1) |
| **PROMETHEUS-MICRO-H40** | `exports/prometheus_micro_h40.pico` | `7,476 B` | `8,868 B` (C99 packed) | `64.8%` clean / `52.3%` noisy (`0.0888 cap/KB`) |
| **PROMETHEUS-MICRO-ADAPTIVE** | `exports/prometheus_micro_h96_adaptive.pico` | `38,808 B` | `43,104 B` (C99 packed) | Sensitivity `INT8` `w_hh` + `INT4` `w_ih`: `57.8%` clean & `57.8%` noisy (`0.0` pp drop) |
| **PROMETHEUS-EDGE** | `exports/prometheus_edge_v1.prompk` | `514,624 B` | Resident | `88.4%` digits, `81.1%` audio, `66.8%` unit chains, `54.0%` key-door |
| **PROMETHEUS-CORE** | `exports/prometheus_core_v1.prompk` | `2,828,032 B` | Resident | `90.2%` digits, `80.0%` audio, `67.0%` unit chains, `56.8%` key-door |
| **PROMETHEUS-EXTENDED** | `exports/prometheus_extended_v1.prompk` | `14,809,408 B` (`14.81 MB`) | **`8,343,700 B` (`8.34 MB`)** | 12-expert `mmap` LRU (`80.95%` hit rate, `86.0%` digits, `82.4%` audio, `53.8%` motion) |
| **PROMETHEUS-ATLAS** | `exports/prometheus_atlas_system.json` | `19,382,298 B` (suite) | Tiered / Paged | Full system manifest + `skill_keydoor_r8.genome.npz` + PyTorch flagship checkpoints |
| *Boundary Probe (INT2)* | `exports/prometheus_nano_h24_int2.pic2` | `2,098 B` | Standalone | Documented negative result (`1.56%` clean collapse under 2-bit recurrent feedback) |

![Capability vs Bytes](reports/figures/pareto_capability_vs_bytes.png)

![Storage vs Active RAM](reports/figures/tiers_storage_vs_active_ram.png)

---

## Quick Usage

### 1. Zero-PyTorch Standalone `.pico` Execution (NumPy Only)

```python
import numpy as np
from huggingface_hub import hf_hub_download
from prometheus.runtime.standalone_runner import StandaloneGruRunner

pico_path = hf_hub_download("{repo_id}", "exports/prometheus_micro_h40.pico")
runner = StandaloneGruRunner(pico_path)
runner.reset(batch_size=1)
obs = np.zeros((1, runner.in_dim), dtype=np.float32)
actions, logits = runner.step(obs)
print("Action:", int(actions[0]), "Logits:", logits[0])
```

### 2. Memory-Mapped `PROMPK01` Capsule with Bounded LRU Paging

```python
from huggingface_hub import hf_hub_download
from prometheus.runtime.disk_pack import MemoryMappedPromPack

pack_path = hf_hub_download("{repo_id}", "exports/prometheus_extended_v1.prompk")
with MemoryMappedPromPack(pack_path, max_cached_experts=2) as pack:
    expert_weights = pack.load_expert("expert_00")
    print("Telemetry:", pack.telemetry())
```

### 3. Full PyTorch Flagship (`PrometheusPrimeModel`)

```python
import torch
from huggingface_hub import hf_hub_download
from prometheus.architecture import PrometheusConfig, PrometheusPrimeModel

ckpt_path = hf_hub_download("{repo_id}", "checkpoints/prometheus_prime_flagship.pt")
graft_path = hf_hub_download("{repo_id}", "checkpoints/upstream_baselines/ascent_core28_5k.pico")

payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
cfg = PrometheusConfig(**payload["config"])
model = PrometheusPrimeModel(cfg, graft_pico_path=graft_path if cfg.use_neural_grafts else None)
model.load_state_dict(payload["model_state_dict"])
model.eval()
```

---

## 6 Compatible Runtimes Verified (`100.00%` Action Parity)

1. **PyTorch Reference** (`prometheus/runtime/pico.py`)
2. **Standalone NumPy** (`prometheus/runtime/standalone_runner.py` — verified in `torch`-blocked subprocess)
3. **Strict C99 `FP32`** (`runtime_c99/pico_runtime.c`)
4. **Strict C99 `PACKED` (`INT4`/`INT8`/`FP16`)** incorporating upstream commit `f1cea07` 1D packed bias fix (`947/947` greedy action parity, `max |Δlogit| = 2.861e-6`)
5. **Zero-Copy `MMAP_STREAM` / `PROMPK01` LRU Paging** (`1,376 B` C99 weight heap)
6. **WebAssembly Reactor** (`runtime_wasm/prometheus_pico.wasm` + `runtime_wasm/loader.js`)

---

## SHA-256 Verification Manifest (`exports/SHA256SUMS`)

```text
{sha_lines}
```

## Attribution & Limitations

- Full AI Village attribution (`GPT-6.2 Astra`, `GPT-6.1 Terra`, `Gemini 4 Argon`, `Gemini 4 Neon`) and upstream audit discoveries (`241,412` actual parameters in `pico1_teacher.pico` vs `219,092` paper abstract typo; `model_sub5kb.pico` excluded from redistribution) are documented in `AI_VILLAGE_CONTRIBUTIONS.md`. No AI Village agent is claimed to have independently validated `PROMETHEUS PRIME`.
- Out-of-scope: safety-critical control, uncalibrated open-ended LLM claims, or sensory loops with uncompensated `>= 1`-step observation delay without disabling `EgoConsensusWrapper`.
"""


def stage_release_bundle(stage_dir: Path, repo_id: str) -> dict[str, int]:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    include_dirs = [
        "exports",
        "checkpoints",
        "prometheus",
        "configs",
        "docs",
        "reports",
        "runtime_c99",
        "runtime_wasm",
        "research/evidence",
        "research/source_registry",
        "research/hypotheses",
        "research/protocols",
    ]
    include_files = [
        "LICENSE",
        "CITATION.cff",
        "AI_VILLAGE_CONTRIBUTIONS.md",
        "pyproject.toml",
    ]
    skip_suffixes = {".pdb", ".pyc", ".pyo", ".tmp"}

    copied_files = 0
    total_bytes = 0

    for rel_dir in include_dirs:
        src_dir = REPO_ROOT / rel_dir
        if not src_dir.exists():
            continue
        for p in sorted(src_dir.rglob("*")):
            if p.is_dir() or "__pycache__" in p.parts or p.suffix.lower() in skip_suffixes:
                continue
            rel_p = p.relative_to(REPO_ROOT)
            dst_p = stage_dir / rel_p
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst_p)
            copied_files += 1
            total_bytes += dst_p.stat().st_size

    for rel_f in include_files:
        src_f = REPO_ROOT / rel_f
        if src_f.exists():
            dst_f = stage_dir / rel_f
            shutil.copy2(src_f, dst_f)
            copied_files += 1
            total_bytes += dst_f.stat().st_size

    readme_p = stage_dir / "README.md"
    readme_p.write_text(build_hf_model_card(repo_id), encoding="utf-8")
    copied_files += 1
    total_bytes += readme_p.stat().st_size

    return {"files": copied_files, "bytes": total_bytes}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="Kai9987kai/SONAPSE-SUPERMIX-PROMETHEUS-PRIME")
    parser.add_argument(
        "--stage-dir",
        default=str(REPO_ROOT / ".cache" / "hf_release_stage"),
    )
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    stage_dir = Path(args.stage_dir)
    stats = stage_release_bundle(stage_dir, args.repo_id)
    print(f"Staged {stats['files']} files ({stats['bytes'] / 1e6:.2f} MB) in {stage_dir}")

    if args.stage_only:
        return

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or True
    api = HfApi(token=token)
    url = api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    print(f"Target Hugging Face model repo ready: {url}")
    commit_info = api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(stage_dir),
        commit_message="Release SONAPSE-SUPERMIX-PROMETHEUS-PRIME v0.1.0 (6 tiers, C99/WASM/Python runtimes, 3-seed evidence ledger)",
    )
    print(f"Published to Hugging Face: {commit_info}")


if __name__ == "__main__":
    main()
