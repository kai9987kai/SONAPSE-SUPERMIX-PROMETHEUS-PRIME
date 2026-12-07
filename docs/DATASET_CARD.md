# Dataset Card — SUPERMIX Dataproject Integration

- **Upstream Source:** `Kai9987kai/supermix-dataproject` @ `6372cd07d98afe70502529d942ac068e2be63c5b`
- **Verified Totals:** `38` configurations, `268,202` total Parquet rows (`190,506` train / `37,390` validation / `40,306` test).
- **Split & Contamination Audit:** Verified `0` train-test group overlap across all 15 audited training/benchmark configurations (`research/evidence/phase2_core_results.json`). Derived counterfactual pairs and time windows share `group` identifiers and are tracked separately from independent observations.
- **Per-Configuration Licences:** `CC0-1.0` (29 synthetic/planning/counterfactual configurations), `LicenseRef-Princeton-WordNet-3.0` (`lexical`, `lexical_hard`), `CC-BY-4.0` (UCI `appliance_energy`, `bike_demand`, `handwritten_digits`, `wine_quality`, `phone_motion`), and `CC-BY-SA-4.0` (`spoken_digits`, `paired_digits`). Raw shards remain in the local acquisition cache and are not relicensed inside Apache-2.0 source files.
