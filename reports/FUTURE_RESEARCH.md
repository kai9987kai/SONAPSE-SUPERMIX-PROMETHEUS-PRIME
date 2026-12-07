# Limitations & Future Research Directions

## Known Limitations
1. **Compact Offline Language Scope:** `PROMETHEUS Chat` combines a sub-50K-parameter tied-embedding GRU generator with grounded `supermix-dataproject` semantic retrieval and arithmetic routing; it is **not** equivalent to billion-parameter general-purpose LLMs on open-ended world knowledge or unconstrained long-form composition.
2. **Observation-Delay Vulnerability in EgoConsensus:** Our 9-regime audit exposed a `-20.0` pp regression when `EgoConsensusWrapper` faces a 1-step sensory delay (`delayed_1step`), because action-driven ego-coordinate updates outrun delayed frames.
3. **Biological Topology Null Result:** Static coarsened Drosophila MaleCNS adjacency matrices did not outperform degree-preserving shuffled or GRU baselines on `memory_fork`.
4. **No External E5 Replication Yet:** While PROMETHEUS PRIME reproduced upstream PICO-1, Argon, Neon `f1cea07`, Astra, and WordNet findings, PROMETHEUS PRIME's own newly trained checkpoints have not yet been independently replicated by external researchers or AI Village agents.

## Recommended Next Experiments
1. **Lag-Estimating EgoConsensus (`EgoDelayConsensus`):** Maintain a 3-hypothesis delay bank (`lag in {0, 1, 2}`) scored by ego-overlap invariant agreement to recover performance under delayed telemetry without hurting zero-lag episodes.
2. **Native C99 Packed Bitstream Kernels for `.pico` v2 `INT2`/`INT3`:** Extend `runtime_c99/prometheus_c99_bridge.c` zero-copy `MMAP_STREAM` directly to `PIC2` sub-2-bit bitstreams for sub-1 KB SRAM microcontrollers.
3. **Hadamard-Cycle Q-Labs `Dust` on Hardware-Quantised Neuromorphic Cores:** Apply orthogonal `Dust` perturbations directly to integer-only recurrent cores where backpropagation through discrete states is impossible.
4. **Independent AI Village Verification Package:** Publish `exports/` and `exports/SHA256SUMS` to GitHub and Hugging Face (`Kai9987kai/SONAPSE-SUPERMIX-PROMETHEUS-PRIME`) for unaffiliated `E5` verification.
