# Reproducibility Report & Frozen Artifact Manifest

## 1. Environment & Determinism

- **OS / Architecture:** Windows CPU-only (`x86_64` / Surface-compatible, zero GPU dependency)
- **Toolchain:** Python `3.11`, PyTorch `2.5.1+cpu`, NumPy `1.26.4`, SciPy `1.15.2`, scikit-learn `1.6.1`, PyArrow `17.0.0`, `ziglang` C99 + `wasm32-wasi` compiler
- **Seeds:** Preregistered `[7, 23, 42]` (`research/hypotheses/PREREGISTERED_HYPOTHESES.json`)
- **Split Hygiene:** Hyperparameters and `EvidenceGuidedArchitectureController` flags were selected strictly on `validation` splits; `test` splits were evaluated once per frozen phase.

## 2. End-to-End Reproduction Commands

```powershell
# 0. Install package in editable mode & verify environment
python -m pip install -e . --no-build-isolation --no-deps
python -m prometheus.evaluation.cli doctor

# 1. Rebuild Phase 0 registry & compile C99 CLI, C99 DLL, and WebAssembly runtimes
python scripts/build_research_registry.py
python scripts/setup_and_build_runtimes.py

# 2. Acquire bounded supermix-dataproject Parquet cache (22.32 MB) & upstream priors
python scripts/acquire_dataproject_and_priors.py

# 3. Execute Phases 1–5 experimental campaigns
python -u scripts/run_phase1_reproduction.py
python -u scripts/run_phase2_core_and_curriculum.py
python -u scripts/run_phase3_4_ablations_and_learning.py
python -u scripts/run_phase5_tiers_and_compression.py

# 4. Verify all four flagship applications offline
python -m applications.world.app --headless-demo
python -m applications.chat.app --benchmark
python -m applications.multimodal_lab.app --headless-demo
python -m applications.connectome_studio.app --headless-demo

# 5. Run automated pytest suite & regenerate reports
python -m pytest -q
python scripts/generate_all_reports_and_cards.py
```

## 3. SHA-256 Checksum Manifest (`exports/SHA256SUMS`)

```text
a655a2d4ba0586859803f9a1bfa7b9c903ba75e9fe44b50661981d6b8347ba60  exports/nexus_central/EXP-P1-BASELINE-REPRODUCTION.manifest.json
3f907810226f1a3a853067d62f6817fe44ce473a52e13c0daf4df8a8bd9bcbff  exports/nexus_central/EXP-P2-CORE-AND-CURRICULUM.manifest.json
6a892ffe774d2691e5fd864360d6d20671c3b9d4fc9438960e29cb64c644aca3  exports/nexus_central/EXP-P3-P4-EVIDENCE-GATED-ABLATIONS.manifest.json
b0c557d596571f12bd4246b291bf70a5c9d7223cd8fe90b2095942546d181852  exports/prometheus_atlas_system.json
d12002e1c1d213a881eb0bed3e531d5442609a2ccf44b5b111fe96877b58c027  exports/prometheus_core_baseline.prompk
4af5526ca04b09fb2bf59182fe7ca1c125ff85be0a66b304c1b06f4b3b3321a0  exports/prometheus_core_v1.prompk
a377a3ca300a1cfae6a798798d3e3100199e99670c7f0229d74b0b701939ff30  exports/prometheus_edge_v1.prompk
c79c950c3f82fbe47bc98ad253cce20bf55be3e40f1178d3693500eeebdb444e  exports/prometheus_extended_v1.prompk
5d4e6340fa3f7c4999296aa1e9a36ba8aeaa210042b21114b70a0d8a65a1b0e8  exports/prometheus_micro_h40.pico
5b75039967cfd6060f457159530c436137c7b558003bbfea5c0a0491f198aa13  exports/prometheus_micro_h96_adaptive.pico
24664a0d3b1366e6c5246473e80a7e73b2931b142fbf4a3f72e5ea392c72fb46  exports/prometheus_nano_h24_int2.pic2
0b4ba037549189e539105d5bf262981fa18af9bb8a476550f4c5491a91d60f3e  exports/prometheus_nano_h32.pico
9719bda7f88197c985854f94ed8f971a54ae82f5098075f482c33774879543b3  exports/prometheus_nano_sub5k_h24.pico
5200a044d69f63a38e0dad5d0d21fad1b1e51a364417b455d30022e2766359fe  exports/skill_keydoor_r8.genome.npz
7f201ea6e20aa61a05586e44a6cb78a1859d663677ba0d99dcdb0e62a97785f4  checkpoints/prometheus_core_baseline.pt
d5d4c6cff9581ddf6a967169b7502689f4b1b4c21925326326e56e100d022484  checkpoints/prometheus_prime_flagship.pt
89bffac63bdcbe52fb4a35d40748ed0b3c07f5fd7c75293870d43aceb2f84453  checkpoints/upstream_baselines/ascent_core28_5k.pico
96d2bff1aaeb945320215af62a3177dcd7e0a8044672be3bb8895ea24dfc12a5  checkpoints/upstream_baselines/pico1_teacher.pico
```
