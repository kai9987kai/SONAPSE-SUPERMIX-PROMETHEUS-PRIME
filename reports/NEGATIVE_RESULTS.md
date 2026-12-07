# Negative, Null & Boundary Results Ledger

Per `AGENTS.md` and Section 12, negative, null, and boundary findings are preserved immutably and inform automatic simplification by `EvidenceGuidedArchitectureController`.

## 1. Preregistered Mechanisms Rejected or Held Experimental

| Mechanism ID | Controller Verdict | Validation Mean `Δ` | Seed Wins | Rejection / Boundary Reason |
|---|---|---:|---:|---|
| `M03_CONNECTOME_PRIOR` | `EXPERIMENTAL_ONLY` | `+0.0029` | `2/3` | positive_but_subthreshold_or_noisy_delta=+0.0029 (ci_low=-0.0088) |
| `M04_SPARSE_SPECIALIST_TETHER` | `REJECTED` | `-0.0146` | `0/3` | non_positive_validation_delta=-0.0146 |
| `M05_FAST_WEIGHT_WORKING_MEMORY` | `REJECTED` | `-0.1362` | `0/3` | non_positive_validation_delta=-0.1362 |
| `M07_QLABS_DUST_LOCAL_PLASTICITY` | `REJECTED` | `-0.0074` | `2/3` | non_positive_validation_delta=-0.0074 |
| `M08_COUNTERFACTUAL_CREDIT` | `EXPERIMENTAL_ONLY` | `+0.0178` | `2/3` | positive_but_subthreshold_or_noisy_delta=+0.0178 (ci_low=-0.0209) |
| `M10_STRUCTURAL_REGENERATION` | `REJECTED` | `-0.0162` | `0/3` | non_positive_validation_delta=-0.0162 |

## 2. Detailed Scientific Analysis of Negative & Boundary Findings

1. **NR-PROM-001 — 1-Step Observation Delay Breaks Ego-Shift Sensory Consensus (`-20.0` pp):**
   - Under `delayed_1step` sensory lag (`TEST0`, 100 layouts), raw `SONAPSE-PICO-1` achieved `28.0%`, whereas `EgoConsensusWrapper` dropped to `8.0%` (`-20.0` pp).
   - **Root Cause:** `EgoConsensusWrapper` updates its internal coordinate `(ry, rx)` immediately from `last_action`, assuming the `5×5` observation reflects the *post-move* position. Under a 1-step sensory delay, the observation still reflects step `t-1`, creating systematic 1-cell wall/resource misregistration and false invariant triggers on every step.
2. **NR-PROM-002 — Coarsened Biological MaleCNS Connectome Does Not Outperform Shuffled or GRU Controls:**
   - Coarsened `malecns_hemispheres_256` (`N=48`, 25% density) scored `49.52%` vs `49.24%` for degree-preserving shuffled graphs and `46.86%` for conventional GRU—reproducing `SONAPSE-central` Campaign III `R-CNS-006`. Static biological adjacency without specialized neuromorphic dynamics does not confer free sequence-reasoning capability.
3. **NR-PROM-003 — Matrix-Scaled INT4 Collapses Recurrent Policy Fidelity (`-25.0` pp):**
   - Applying a single per-matrix FP16 scale instead of per-row FP16 scales to `ascent_core28_5k` dropped `TEST0` clean navigation from `66.0%` (`116.5` dB vs reference row-quantised weights) to `41.0%` (`16.0` dB SNR).
4. **NR-PROM-004 — Q-Labs `Dust` Forward-Only Perturbation vs AdamW Backpropagation on Smooth Layers:**
   - While verified Q-Labs `Dust` (`K=16` orthogonal draws) strongly outperformed parameter-space ES across all activations (including non-differentiable `step` units where analytic gradients vanish), on smooth differentiable `ReLU` layers standard AdamW backpropagation achieved `91.5%` vs `90.7%` for `Dust` at lower wall-clock cost.
5. **NR-PROM-005 — Upstream Artifact Discrepancies Caught During Verification:**
   - `pico1_teacher.pico` (`sha256: 96d2bff1...`) contains `241,412` actual tensor parameters (`768×55 + 768×256 + 768 + 768 + 4×256 + 4`), whereas the upstream AI Village paper abstract misreported `219,092`.
   - Upstream `model_sub5kb.pico` (`4,572` B) hashes to `823a94f96a8aa6f2...` (matching the paper abstract), whereas Section 9.1 of the same paper cited `0003711d11cf2563...`; per our licence audit, `model_sub5kb.pico` is therefore **not redistributed** in `exports/`.
