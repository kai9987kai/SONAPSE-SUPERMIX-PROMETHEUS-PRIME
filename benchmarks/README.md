# PROMETHEUS PRIME Scientific Benchmark Suite

## Running Benchmarks

- **Fast Smoke & Doctor Check (< 15 seconds on CPU):**
  ```powershell
  python benchmarks/run_all_benchmarks.py --profile smoke
  ```
- **Full Confirmatory Multi-Seed Campaign (Phases 1–5 + Report Generation):**
  ```powershell
  python benchmarks/run_all_benchmarks.py --profile full
  ```

## Statistical & Methodological Controls
- Independent random seeds (`[7, 23, 42]`) with paired percentile bootstrap 95% confidence intervals (`prometheus/evaluation/nexus_bridge.py`).
- Typed NEXUS `MetricClass` guards ensuring random seeds, batch sizes, and step counters are never pooled with outcome metrics.
- Strict separation of `validation` (used by `EvidenceGuidedArchitectureController` and adaptive precision calibration) from sealed `test` splits.
