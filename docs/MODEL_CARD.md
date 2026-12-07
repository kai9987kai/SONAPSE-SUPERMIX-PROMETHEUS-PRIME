# Model Card — SONAPSE-SUPERMIX-PROMETHEUS-PRIME

- **Developer:** Kai Piper (`kai9987kai`)
- **Licence:** Apache-2.0 (with MIT third-party runtime notices in `runtime_c99/LICENSE`)
- **Architecture:** Modular Shared-Workspace Recurrent Intelligence System (`PrometheusPrimeModel`) + `.pico` v1/v2 & `PROMPK01` memory-mapped specialist capsules.
- **Flagship Parameters:** `{'total_parameters': 282707, 'active_parameters_per_step': 282707}`
- **Accepted Default Mechanisms:** `['M01_EGO_TORUS_CONSENSUS', 'M06_PROCRUSTES_NEURAL_GRAFT', 'M09_IMPORTANCE_REPLAY_CONTINUAL']`

## Released Deployment Tiers

| Tier | Target Envelope | Exported Artifact | Total Disk Bytes | Active Resident RAM |
| :--- | :--- | :--- | :---: | :---: |
| `PROMETHEUS-NANO` | 5–32 KB | `exports/prometheus_nano_h32.pico` (`+` `prometheus_nano_sub5k_h24.pico` `4,172` B) | `5,704` B | `6,720` B (C99 packed) |
| `PROMETHEUS-MICRO` | 32–128 KB | `exports/prometheus_micro_h96_adaptive.pico` (`+` `prometheus_micro_h40.pico` `7,476` B) | `38,808` B | `43,104` B (C99 packed) |
| `PROMETHEUS-EDGE` | 128 KB–1 MB | `exports/prometheus_edge_v1.prompk` | `514,624` B | `resident` |
| `PROMETHEUS-CORE` | 1–5 MB | `exports/prometheus_core_v1.prompk` | `2,828,032` B | `resident` |
| `PROMETHEUS-EXTENDED` | 5–50 MB | `exports/prometheus_extended_v1.prompk` | `14,809,408` B | `8,343,700` B (2-expert LRU) |
| `PROMETHEUS-ATLAS` | Evidence-dependent | `exports/prometheus_atlas_system.json` | `19,382,298` B | `tiered / paged` |

## Intended Use & Out-of-Scope Use
- **Intended:** CPU-first edge/embedded navigation under sensor noise, multimodal classification and cross-modal retrieval, continual multi-task learning research, and byte-accurate compression benchmarking.
- **Out-of-Scope:** Safety-critical autonomous control, biometric/speaker identification, or claims of general-purpose large-language-model equivalence.
