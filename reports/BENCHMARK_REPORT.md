# Benchmark Report — Per-Task, Cross-Runtime & Baseline Evaluations

All results below are measured directly on held-out splits without pooling incompatible tasks.

## 1. SONAPSE-PICO-1 & Sensorimotor Corruption Suite (`TEST0`, 9 Regimes)

- **Baseline Verification (`pico1_teacher.pico`, `129,896` B, `241,412` actual params):**
  - Random Policy (`TEST0..+199`): `0.0%`
  - Rule-Based Local Mapper (`TEST0..+199`): `9.0%`
  - PICO-1 Clean (`TEST0..+199`): `166/200` (`83.0%`)
  - PICO-1 + `EgoConsensusWrapper` Clean (`TEST0..+199`): `166/200` (`83.0%`, `0.0` pp degradation)

| Corruption / Layout Regime | Raw Policy | + Invariant Consensus | Paired Delta | 95% Bootstrap CI |
|---|---:|---:|---:|---:|
| `iid_5pct` | 13.0% | 73.0% | +60.0 pp | [+50.0, +70.0] pp |
| `temporal_correlated_5pct` | 13.0% | 71.0% | +58.0 pp | [+48.0, +68.0] pp |
| `sensor_dropout_15pct` | 65.0% | 73.0% | +8.0 pp | [-3.0, +19.0] pp |
| `missing_obs_20pct` | 46.0% | 73.0% | +27.0 pp | [+17.0, +38.0] pp |
| `structured_row_25pct` | 26.0% | 71.0% | +45.0 pp | [+35.0, +55.0] pp |
| `delayed_1step` | 28.0% | 8.0% | -20.0 pp | [-30.0, -10.0] pp |
| `common_mode_10pct` | 51.0% | 72.0% | +21.0 pp | [+9.0, +32.0] pp |
| `unseen_rooms_noisy` | 12.0% | 56.0% | +44.0 pp | [+33.0, +55.0] pp |
| `unseen_corridors_noisy` | 11.0% | 67.0% | +56.0 pp | [+45.0, +66.0] pp |

## 2. Five-Pathway Cross-Runtime Numerical & Action Parity (`ascent_core28_5k.pico`, 20 TEST0 Episodes = 947 Steps)

| Runtime Pathway | Greedy Action Parity | Max `|Δlogit|` vs NumPy | Mean Step Latency | C99 Weight Heap (B) |
|---|---:|---:|---:|---:|
| `pytorch_fp32` | 947/947 (100.00%) | `1.907e-06` | 730.59 µs | host |
| `numpy_fp32` | 947/947 (100.00%) | `0.000e+00` | 147.03 µs | host |
| `c99_fp32` | 947/947 (100.00%) | `2.861e-06` | 74.72 µs | 29024 |
| `c99_packed` | 947/947 (100.00%) | `2.861e-06` | 92.60 µs | 4918 |
| `c99_mmap_stream` | 947/947 (100.00%) | `2.861e-06` | 94.38 µs | 1376 |

*(Plus compiled WebAssembly reactor `runtime_wasm/prometheus_pico.wasm` at `1122644` bytes, SHA-256 `475e54c78888809d...`)*

## 3. AI Village WordNet Spelling-Heuristic Audit (`lexical` vs `lexical_hard`, `n = 1,000` Validation Items Each)

| Method | Unscreened `lexical` | Spelling-Controlled `lexical_hard` | Zero-Overlap Stratum (`lexical_hard`) |
|---|---:|---:|---:|
| Character 3/4-gram cosine | 80.4% | 26.1% | 25.5% |
| Levenshtein edit similarity | 77.5% | 25.6% | 26.0% |
| Lexical + 4-char stem overlap | 68.7% | 26.2% | 25.9% |
| Co-occurrence dictionary | 29.4% | 27.6% | 27.4% |

## 4. Conventional Baselines (`memory_fork` & `handwritten_digits`)

| Baseline Architecture | `memory_fork` Test Acc | `handwritten_digits` Test Acc |
|---|---:|---:|
| Random Guess | 50.5% | 9.6% |
| Nearest-Neighbour (3-NN) | 52.0% | 97.4% |
| Linear Ridge | 55.0% | 90.0% |
| Echo-State Reservoir (`D=128`) | 48.5% | 93.2% |
| 2-Layer MLP (`14018` params) | 53.5% | — |
| LSTM (`11618` params) | 50.5% | — |
| 2-Layer Transformer (`39698` params) | 57.0% | — |
| Recurrent GRU (`8738` params) | **73.2%** | — |

## 5. Multi-Task Curriculum Comparison (8 Modalities, 3 Seeds `[7, 23, 42]`)

- **Uniform Sampling:** val `58.76% ± 0.89%`, test `67.83% ± 0.50%`
- **Fixed Round-Robin Schedule:** val `58.80% ± 0.64%`, test `67.06% ± 0.75%`
- **Adaptive Curriculum:** val `58.92% ± 0.25%`, test `68.06% ± 1.13%`

## 6. Biological Connectome vs Matched Topology Controls (`memory_fork`, 3 Seeds)

| Recurrent Topology (`N=48`) | Validation Mean | Sealed Test Mean |
|---|---:|---:|
| `conventional_gru` | 46.86% | 49.62% |
| `biological_malecns` | 49.52% | 48.67% |
| `degree_preserving_shuffle` | 49.24% | 49.90% |
| `small_world` | 48.29% | 49.33% |
| `random_erdos_renyi` | 48.57% | 49.52% |
| `dense_compartment` | 49.90% | 50.86% |

## 7. Multi-Teacher Disagreement & Counterfactual Credit Assignment

- **Multi-Teacher Distillation (Strong + Partial-Domain + Corrupted Teacher):** Naive Averaging `82.22%` vs Tether Disagreement Verifier `92.22%`.
- **Counterfactual Pair Accuracy (`ledger_restore`, both pair items simultaneously correct):** Ordinary Supervised `24.89%`, Standard Contrastive `25.33%`, Counterfactual Credit Assignment `25.11%`.
