# Scientific Report — SONAPSE-SUPERMIX-PROMETHEUS-PRIME

**Owner:** Kai Piper (`kai9987kai`)  
**Date:** 2026-12-07  
**Execution Substrate:** CPU-only Python 3.11 / PyTorch 2.5.1 / NumPy 1.26.4 / Strict C99 (`zig cc -std=c99`) / WebAssembly (`wasm32-wasi`)

## 1. Overarching Falsifiable Hypothesis

> *Can experimentally selected biological neural mechanisms, specialist model distillation, multimodal representation learning, adaptive structural plasticity and extreme model compression produce a more capable intelligence system per byte, per parameter and per unit of computation than conventional small neural networks?*

### Empirical Verdict: **Conditionally Supported for Evidence-Selected Subsystems; Falsified for Indiscriminate Complexity**

Across five preregistered experimental phases (`EXP-P1` through `EXP-P5`) evaluated with 3 independent seeds (`[7, 23, 42]`), strict validation-only selection, and sealed test splits:

1. **Where the Hypothesis Holds Strongly (Capability per Byte & Robustness):**
   - **Distillation + Row-Scaled Adaptive INT4/INT8 Compression:** Causal unit pruning + DAgger trajectory distillation + row-wise FP16-scaled quantisation compresses the `129,896`-byte `SONAPSE-PICO-1` teacher (`241,412` actual parameters) into `4.4–48 KB` standalone `.pico` agents that retain high closed-loop GridWorld capability at **2.7× to 29× smaller byte footprints**, whereas matrix-scaled INT4 loses `-25.0` percentage points on identical weights (`66.0%` -> `41.0%`).
   - **Zero-Weight Invariant-Gated Sensory Consensus (`M01`):** Preserves `100.0%` of clean episodes (`166/200 = 83.0%`, `0.0` pp drop) while lifting 5% i.i.d. noisy GridWorld success from `10.0%` to `69.0%` (`+59.0` pp paired) and `8.5%` to `73.5%` (`+65.0` pp official noise split), and generalising to unseen 4-room (`+44.0` pp) and corridor (`+56.0` pp) topologies.
   - **Recurrent Working Memory vs Larger Feedforward / Attention Baselines:** On sequential `memory_fork` histories, a compact `8,738`-parameter recurrent GRU achieves `73.2%` test (`94.0%` val) accuracy, outperforming a `1.6×` larger flattened MLP (`53.5%`) and a `4.5×` larger 2-layer Transformer (`57.0%`).
   - **Shared Multimodal Latent Fusion & Platonic Alignment:** On `paired_digits` cross-modal audio-image agreement, joint multimodal fusion reaches `84.0%` versus `51.8%` (image-only) and `51.2%` (audio-only) (`+32.2` pp). Closed-form Orthogonal Procrustes boosts zero-shot frozen-readout cross-modal transfer (`Audio -> Image`) from `16.6%` to `68.2%` (`+51.6` pp, `CKA=0.5345`, `RSA=0.7223`).
   - **Importance-Anchored Prioritized Continual Replay (`M09`) & Functional Skill Genomes:** Across 4 sequential tasks, importance anchoring + prioritized replay lifts final average retention accuracy from `46.16%` (naive sequential, forgetting `29.05` pp) to `57.14%` (forgetting `13.80` pp). Compact rank-8 `FunctionalSkillGenome` transplantation achieves `38.9%` on `keydoor` (vs `22.9%` few-shot scratch head) while preserving `93.3%` host accuracy.
   - **Function-Preserving Neural Grafting (`M06`):** Under low-data adaptation (96 episodes), grafting the frozen `ASCENT Core28` circuit reaches `50.0%` test navigation success versus `21.4%` (`no_graft`) and `19.3%` (`shuffled_graft`).

2. **Where the Hypothesis is Falsified or Bounded (Automatic Simplification):**
   - **Biological Connectome Topology (`M03`):** Coarsened Drosophila `malecns_hemispheres_256` topology (`49.52%` val) showed no statistically significant superiority over degree-preserving shuffled (`49.24%`) or conventional GRU (`46.86%`) layers—independently confirming `SONAPSE-central` Campaign III `R-CNS-006`. The `EvidenceGuidedArchitectureController` therefore kept `GRU` as the default recurrent core.
   - **Backprop-Free Q-Labs `Dust` (`M07`):** Verified forward-only `Dust` dramatically outperforms parameter-space Evolution Strategies across `ReLU` (`90.7%` vs `78.4%`), non-differentiable `Step` (`86.4%` vs `68.3%`), and `4-level Quantised` (`89.5%` vs `82.1%`) units, proving genuine non-differentiable local learning; however, on smooth differentiable layers AdamW backpropagation remains faster and higher accuracy (`91.5%`).

## 2. Evidence-Gated Mechanism Acceptance Summary

- **Accepted into Flagship Default:** `['M01_EGO_TORUS_CONSENSUS', 'M06_PROCRUSTES_NEURAL_GRAFT', 'M09_IMPORTANCE_REPLAY_CONTINUAL']`
- **Rejected or Retained as Experimental-Only:** `['M03_CONNECTOME_PRIOR (EXPERIMENTAL_ONLY)', 'M04_SPARSE_SPECIALIST_TETHER (REJECTED)', 'M05_FAST_WEIGHT_WORKING_MEMORY (REJECTED)', 'M07_QLABS_DUST_LOCAL_PLASTICITY (REJECTED)', 'M08_COUNTERFACTUAL_CREDIT (EXPERIMENTAL_ONLY)', 'M10_STRUCTURAL_REGENERATION (REJECTED)']`

Full raw receipts and NEXUS `ExperimentManifest` files are archived in `research/evidence/` and `exports/nexus_central/`.
