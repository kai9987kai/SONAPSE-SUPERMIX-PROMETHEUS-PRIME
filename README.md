# SONAPSE-SUPERMIX-PROMETHEUS-PRIME

**Unified Adaptive Intelligence, Connectome Engineering, Multimodal Learning and Extreme Neural Compression**

**Owner:** Kai Piper (`kai9987kai`) · **Licence:** Apache-2.0 (with MIT C99 runtime notices) · **Substrate:** CPU-First Python / Strict C99 / WebAssembly  
**GitHub:** https://github.com/kai9987kai/-SONAPSE-SUPERMIX-PROMETHEUS-PRIME · **Hugging Face Models:** https://huggingface.co/Kai9987kai/SONAPSE-SUPERMIX-PROMETHEUS-PRIME

---

## Overview

**SONAPSE-SUPERMIX-PROMETHEUS-PRIME** is the flagship experimental AI architecture and deployable intelligence system unifying the `SONAPSE` and `SUPERMIX` research programmes with verified `AI Village` contributions and the `268,202`-record `Kai9987kai/supermix-dataproject` multimodal suite. Every mechanism is governed by an `EvidenceGuidedArchitectureController` that retains components only when they pass matched multi-seed validation ablations without unacceptable byte, RAM, or latency regressions.

## Key Verified Results

- **Bit-Exact PICO & C99 Parity (`f1cea07`):** Reproduces `SONAPSE-PICO-1` (`166/200 = 83.0%` clean, `0.0` pp clean drop and `+59.0` to `+65.0` pp noisy recovery under `EgoConsensusWrapper`) and achieves **`100.00%` greedy action parity** (`max |Δlogit| = 2.86e-6`) across PyTorch, NumPy, C99 `FP32`, C99 `PACKED`, and zero-copy C99 `MMAP_STREAM` (`1,376` B weight heap), plus compiled WebAssembly (`runtime_wasm/prometheus_pico.wasm`).
- **Multimodal Workspace & Platonic Alignment:** Achieves `84.0%` on `paired_digits` cross-modal audio-image agreement (vs `51.8%` image-only and `51.2%` audio-only, `+32.2` pp), and lifts zero-shot frozen cross-modal readout transfer from `16.6%` to `68.2%` via Orthogonal Procrustes.
- **Six Trained Deployment Tiers (`NANO` -> `ATLAS`):** From sub-5 KB (`4,172 B`) and `5,704 B` row-scaled INT4 `.pico` policies (`14.6x` higher capability/KB than `SONAPSE-PICO-1`) up to a `14.81 MB` disk-backed `PROMPK01` 12-specialist capsule executing within a bounded `8.34 MB` active resident LRU RAM window (`80.95%` cache hit rate).
- **Transparent Negative & Boundary Findings:** Documents 1-step sensory delay breaking ego-shift consensus (`-20.0` pp), coarsened MaleCNS biological adjacency matching degree-preserving shuffles (`R-CNS-006` replicated), matrix-scaled INT4 losing `-25.0` pp vs row-scaled INT4, and WordNet character n-grams collapsing from `80.4%` (`lexical`) to `26.1%` (`lexical_hard`).

## Quick Start (CPU-Only)

```powershell
python -m pip install -e . --no-build-isolation --no-deps
python -m prometheus.evaluation.cli doctor
python -m pytest -q

# Launch or verify the four flagship applications (using actual trained checkpoints)
python -m applications.world.app --headless-demo            # or --serve --port 8771
python -m applications.chat.app --benchmark
python -m applications.multimodal_lab.app --headless-demo
python -m applications.connectome_studio.app --headless-demo # or --serve --port 8774
```

## Scientific Reports & Cards

- [Scientific Report](reports/SCIENTIFIC_REPORT.md)
- [Benchmark Report](reports/BENCHMARK_REPORT.md)
- [Negative & Boundary Results](reports/NEGATIVE_RESULTS.md)
- [Extreme Compression & Disk-Backed Paging Report](reports/COMPRESSION_REPORT.md)
- [Continual Learning, Skill Genomes & Regeneration Report](reports/CONTINUAL_LEARNING_REPORT.md)
- [AI Village Contributions & Verification Audit](reports/AI_VILLAGE_CONTRIBUTIONS.md)
- [Reproducibility Report & SHA-256 Manifest](reports/REPRODUCIBILITY_REPORT.md)
- [Limitations & Future Research](reports/FUTURE_RESEARCH.md)
- [Architecture](docs/ARCHITECTURE.md) · [Model Card](docs/MODEL_CARD.md) · [Dataset Card](docs/DATASET_CARD.md) · [Runtime Compatibility](docs/RUNTIME_COMPATIBILITY.md)
