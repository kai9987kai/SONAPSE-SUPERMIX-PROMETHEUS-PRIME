# ADR-001: Evidence-Guided Architecture Selection Informed by SONAPSE-central and SUPERMIX-central

## Status
Accepted (2026-12-07)

## Context
Inspection of `SONAPSE-central` (`45cc4dd41b88`) and `SUPERMIX-central` (`96742d0aaea0`) Campaign II and Campaign III syntheses (`BEST_SUPPORTED_MECHANISMS.md`) reveals a critical empirical pattern across 40+ prior repositories:
- **Strongly Supported:** Zero-latency invariant-gated sensory consensus (`+59` to `+65` pp under noise), row-scaled & sensitivity-allocated INT4/INT8 quantisation (`+5.48` dB SNR), Tether specialist reliability weighting & abstention (`+17` to `+23` pts under double specialist failure), importance-weighted continual protection with prioritized replay (`~4x` sample efficiency), and memory-mapped packed expert capsules (`OMEGPK01` / `.pico` v1/v2).
- **Empirically Demoted in Prior Campaigns:** Indiscriminate raw fly-connectome adjacency wiring (`-0.11%` loss vs degree-preserving shuffle, `p >= 0.63`), open dual-soma neurons (`0` gain across 20 seeds), unweighted negative-only curricula, and bloated unablated stacks (`OMNIS` full stack lost to simpler adaptive cores).
- **Nuanced / Conditional:** Orthogonal Procrustes alignment helps *zero-shot frozen-readout* grafting (`+5.7%`) while retrained unconstrained heads absorb orthogonal rotations; Q-Labs `Dust` forward-only perturbation beats parameter-space ES (`+4.7` to `+8.1` pp) and handles non-differentiable/quantised units, while standard backprop remains `~9.6x` faster per wall-clock second on smooth differentiable layers.

## Decision
1. Build a clean, fast, conventional **GRU + Multimodal Shared Workspace** baseline first (`PROMETHEUS-BASELINE`).
2. Gate every experimental mechanism (`M01`–`M11`) behind an `EvidenceGuidedController` that reads empirical validation receipts and automatically disables components that fail matched ablations (simplifying the production flagship whenever evidence favours simplicity).
3. Use biological connectomes (`malecns_hemispheres_256` / `384`) as **testable structural priors** compared directly against random, degree-preserving shuffled, small-world, learned-sparse, and dense parameter-matched graphs rather than assuming biological superiority.
4. Implement compatible `.pico` v1, `.pico` v2, and `PROMPK01` memory-mapped disk-backed containers with PyTorch, NumPy, C99 (FP32, Packed, Streaming/mmap), and WebAssembly runtimes.
