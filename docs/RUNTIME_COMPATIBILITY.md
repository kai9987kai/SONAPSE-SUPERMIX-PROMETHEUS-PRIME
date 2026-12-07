# Cross-Runtime Compatibility & Container Specification

PROMETHEUS PRIME supports six interoperable execution pathways over `.pico` v1 (`PICO`), `.pico` v2 (`PIC2`), and `PROMPK01` memory-mapped expert capsules:

1. **PyTorch Reference (`PyTorchPicoAgent` / `PrometheusPrimeModel`)**
2. **NumPy Reference (`NumPyPicoAgent`, zero PyTorch dependency)**
3. **Native C99 `FP32` (`runtime_c99/prometheus_pico.dll` & `pico_cli.exe`)**
4. **Native C99 `PACKED` (includes upstream `f1cea07` 1D non-`f32` bias fix; `5.9×` lower weight RAM)**
5. **Native C99 `MMAP_STREAM` (zero-copy packed weight pointers into `mmap` buffer; `21.1×` lower weight heap)**
6. **WebAssembly Reactor (`runtime_wasm/prometheus_pico.wasm` + `runtime_wasm/loader.js`)**

Migration between `.pico` v1 and `.pico` v2 (`PIC2` 2/3/4/8-bit bitstreams) is provided by `migrate_pico_v1_to_v2` and `migrate_pico_v2_to_v1` in `prometheus/runtime/pico.py`.
