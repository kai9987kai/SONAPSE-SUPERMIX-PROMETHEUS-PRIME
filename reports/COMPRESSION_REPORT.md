# Extreme Neural Compression, Distillation & Disk-Backed Intelligence Report

## 1. Six Released Deployment Tiers

| Tier | Engineering Target | Exported Artifact | Total Packaged Bytes | Active Resident RAM |
|---|---|---|---:|---:|
| `PROMETHEUS-NANO` | 5–32 KB | `exports/prometheus_nano_h32.pico` | `5,704` B | `resident` |
| `PROMETHEUS-MICRO` | 32–128 KB | `exports/prometheus_micro_h96_adaptive.pico` | `38,808` B | `resident` |
| `PROMETHEUS-EDGE` | 128 KB–1 MB | `exports/prometheus_edge_v1.prompk` | `514,624` B | `resident` |
| `PROMETHEUS-CORE` | 1–5 MB | `exports/prometheus_core_v1.prompk` | `2,828,032` B | `resident` |
| `PROMETHEUS-EXTENDED` | 5–50 MB | `exports/prometheus_extended_v1.prompk` | `14,809,408` B | `8343700` |
| `PROMETHEUS-ATLAS` | Evidence-dependent | `exports/prometheus_atlas_system.json` | `19,382,298` B | `resident` |

## 2. Distillation Regime Comparison (`H=24` Pruned QAT-INT4 Student, `4,464` B)

| Distillation Objective | Packaged Size | Validation Clean (`100` eps) | Sealed Test Clean (`100` eps) |
|---|---:|---:|---:|
| Behavioral Cloning | `4140` B | 38.0% | 40.0% |
| Logit KD (`T=2.0`) | `4140` B | 42.0% | 50.0% |
| Procrustes Hidden + Logit KD | `4140` B | 40.0% | 49.0% |
| 2-Round DAgger Trajectory KD | `4140` B | 44.0% | 36.0% |

## 3. Adaptive Precision Connectome (`PROMETHEUS-MICRO H=96`, Budget `48,000` B)

- **Selected Per-Tensor Precisions:** `{'w_ih': 'i4', 'w_hh': 'i8', 'b_ih': 'f16', 'b_hh': 'f16', 'head_w': 'i4', 'head_b': 'f16'}`
- **Calibration Logit MSE:** Uniform Base `1.61734` -> Adaptive `1.60469`
- **Full Size Accounting:** `{'tensor_plus_scale_bytes': 38080, 'vocab_bytes': 0, 'container_metadata_and_sha_bytes': 192, 'alignment_padding_bytes': 0, 'total_package_bytes': 38272, 'target_budget_bytes': 48000}`

## 4. Capability-per-Byte Pareto Frontier (`TEST0`, 128 Sealed Layouts)

| Model | Packaged Bytes | C99 Packed Working RAM | Clean Success | 5% Noise + Consensus | Success / KB |
|---|---:|---:|---:|---:|---:|
| PROMETHEUS-NANO-INT2 (H=24) | `2,098` B | `None` B | 1.6% | 0.8% | 0.0076 |
| PROMETHEUS-NANO-SUB5K (H=24) | `4,172` B | `4764` B | 36.7% | 32.0% | 0.0901 |
| PROMETHEUS-NANO (H=32) | `5,704` B | `6720` B | 54.7% | 45.3% | 0.0982 |
| PROMETHEUS-MICRO-H40 | `7,476` B | `8868` B | 64.8% | 52.3% | 0.0888 |
| PROMETHEUS-MICRO-H96-ADAPTIVE | `38,808` B | `43104` B | 57.8% | 57.8% | 0.0153 |
| SONAPSE-PICO-1-TEACHER (H=256) | `129,896` B | `139440` B | 85.2% | 71.1% | 0.0067 |

See generated figures:
- `reports/figures/pareto_capability_vs_bytes.png`
- `reports/figures/tiers_storage_vs_active_ram.png`

## 5. Disk-Backed `PROMPK01` Memory-Mapped Specialist Paging (`PROMETHEUS-EXTENDED`)

- **Prior Art Context:** Combines `Sonapse-OMEGACORE` (`OMEGPK01` 64-byte-aligned SHA-256-verified memory-mapped blocks) and flash-resident sparse MoE paging principles (Alizadeh et al., *LLM in a Flash*).
- **Total Disk Footprint (12 Specialists + Resident Trunk):** `14,809,408` bytes (`14.81` MB)
- **Active Resident RAM (`max_cached_experts=2` LRU):** `8,343,700` bytes (`8.34` MB) — **reported strictly separately from total disk footprint**.
- **Cold-Start First Block Verification & Load:** `264.639` ms
- **Warm LRU Cache Hit:** `0.00134` ms
- **Async Prefetched Sequential 12-Expert Sweep:** `8.838` ms/expert (`10` bounded LRU evictions).
