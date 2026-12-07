# Evidence-Gated Research Acceptance Protocol

Every experimental mechanism (`M01`–`M11`) in **SONAPSE-SUPERMIX-PROMETHEUS-PRIME** starts disabled behind an explicit feature flag (except systems-only lossless memory mapping `M11`, which is still parity-tested) and follows a strict 10-step gate:

1. **Verify Original Implementation:** Confirm upstream commit hash, SHA-256 digest, and licence in `research/source_registry/`.
2. **Reproduce Prior Result:** Re-run upstream baseline (PICO-1 `83.0%` clean, Argon `EgoConsensusWrapper`, Neon C99 `f1cea07`, WordNet spelling heuristics, MICROLEX row-vs-matrix INT4).
3. **Feature-Flagged Integration:** Isolate the mechanism inside `prometheus/` with zero hidden side effects when disabled.
4. **Matched Baseline Comparison:** Match parameter count, byte budget, or forward/gradient compute budget against conventional MLP/GRU/LSTM/Transformer baselines.
5. **Resource Overhead Accounting:** Measure total bytes (weights + scales + metadata + padding + vocab), active parameters, peak RAM, and median/P95 step latency.
6. **Validation Generalisation:** Select hyperparameters and architecture flags strictly on `validation` splits.
7. **Non-Regression Gate:** Reject any mechanism causing >1.0 percentage-point uncompensated regression on core capabilities.
8. **Multi-Seed Confirmation:** Evaluate across independent seeds (`[7, 23, 42]`) with paired confidence intervals / bootstrap statistics.
9. **Sealed Test Evaluation:** Evaluate frozen configurations once on held-out `test` splits without subsequent tuning.
10. **Immutable Verdict:** Record `ACCEPTED`, `REJECTED`, or `EXPERIMENTAL_ONLY` in `research/evidence/acceptance_ledger.json` and `reports/NEGATIVE_RESULTS.md`.
