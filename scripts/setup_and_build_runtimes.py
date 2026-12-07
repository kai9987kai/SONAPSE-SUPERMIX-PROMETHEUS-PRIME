"""Vendor MIT-licensed sonapse-pico-c99 (@ f63b6d5d / f1cea07) and baseline .pico
checkpoints with SHA-256 verification, and compile native C99 CLI, C99 shared DLL,
and WebAssembly (.wasm) runtimes via ziglang cc.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys as _sys
if str(REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(REPO_ROOT))
from prometheus.datasets import resolve_cache_dir
C99_DIR = REPO_ROOT / "runtime_c99"
WASM_DIR = REPO_ROOT / "runtime_wasm"
CKPT_BASE = REPO_ROOT / "checkpoints" / "upstream_baselines"
CLONES = resolve_cache_dir('raw_research/clones')


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    C99_DIR.mkdir(parents=True, exist_ok=True)
    WASM_DIR.mkdir(parents=True, exist_ok=True)
    (C99_DIR / "fixtures").mkdir(parents=True, exist_ok=True)
    CKPT_BASE.mkdir(parents=True, exist_ok=True)

    # 1. Vendor sonapse-pico-c99 MIT sources & regression fixtures
    src_c99 = CLONES / "sonapse-pico-c99"
    for rel in [
        "LICENSE",
        "src/pico_runtime.h",
        "src/pico_runtime.c",
        "src/pico_cli.c",
        "fixtures/connectome_mixed.pico",
        "fixtures/connectome_ref_trace.bin",
        "fixtures/gru_quant_bias.pico",
        "fixtures/gru_quant_bias_trace.bin",
    ]:
        src_p = src_c99 / rel
        dst_p = C99_DIR / (Path(rel).name if rel.startswith("src/") else rel)
        shutil.copy2(src_p, dst_p)

    # Verify f1cea07 regression fixture SHA-256
    assert sha256_file(C99_DIR / "fixtures" / "gru_quant_bias.pico") == (
        "8574993b9333eba71bec2e277b34543861289be3fe97bafa0acd8af5907ca322"
    )
    assert sha256_file(C99_DIR / "fixtures" / "connectome_mixed.pico") == (
        "6a422679f9ff9dba12ed80eb5308228eb7c56d9f898149c0ebb377e104fe4511"
    )

    # 2. Copy MIT-licensed upstream PICO-1 & ASCENT baseline models with SHA-256 checks
    pico1_src = CLONES / "SONAPSE-PICO" / "exports" / "pico-1" / "model.pico"
    pico1_dst = CKPT_BASE / "pico1_teacher.pico"
    shutil.copy2(pico1_src, pico1_dst)
    assert pico1_dst.stat().st_size == 129896
    assert sha256_file(pico1_dst) == "96d2bff1aaeb945320215af62a3177dcd7e0a8044672be3bb8895ea24dfc12a5"

    core28_src = CLONES / "SONAPSE-PICO-ASCENT" / "models" / "finalists" / "ascent_core28_5k.pico"
    core28_dst = CKPT_BASE / "ascent_core28_5k.pico"
    shutil.copy2(core28_src, core28_dst)
    assert core28_dst.stat().st_size == 4888
    assert sha256_file(core28_dst) == "89bffac63bdcbe52fb4a35d40748ed0b3c07f5fd7c75293870d43aceb2f84453"

    # 3. Compile strict C99 pico_cli.exe
    import os
    import ziglang
    zig_dir = Path(ziglang.__file__).resolve().parent
    zig_exe = str(zig_dir / "zig.exe")
    zig_lib = str(zig_dir / "lib")
    zig_cache = REPO_ROOT / ".zig-cache"
    zig_cache.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["ZIG_LIB_DIR"] = zig_lib
    env["ZIG_GLOBAL_CACHE_DIR"] = str(zig_cache / "global")
    env["ZIG_LOCAL_CACHE_DIR"] = str(zig_cache / "local")

    cli_exe = C99_DIR / "pico_cli.exe"
    cmd_cli = [
        zig_exe, "cc",
        "-std=c99", "-O2", "-g0", "-Wall", "-Wextra",
        str(C99_DIR / "pico_runtime.c"),
        str(C99_DIR / "pico_cli.c"),
        "-o", str(cli_exe),
    ]
    print("Compiling strict C99 pico_cli.exe...")
    subprocess.run(cmd_cli, check=True, env=env)

    # 4. Compile shared C99 DLL prometheus_pico.dll for Python ctypes FFI (FP32, PACKED, MMAP_STREAM)
    dll_path = C99_DIR / "prometheus_pico.dll"
    cmd_dll = [
        zig_exe, "cc",
        "-std=c99", "-O2", "-g0", "-shared",
        str(C99_DIR / "pico_runtime.c"),
        str(C99_DIR / "prometheus_c99_bridge.c"),
        "-o", str(dll_path),
    ]
    print("Compiling C99 shared library prometheus_pico.dll...")
    subprocess.run(cmd_dll, check=True, env=env)

    # 5. Compile WebAssembly reactor module runtime_wasm/prometheus_pico.wasm
    wasm_path = WASM_DIR / "prometheus_pico.wasm"
    cmd_wasm = [
        zig_exe, "cc",
        "-target", "wasm32-wasi",
        "-mexec-model=reactor",
        "-std=c99", "-O2", "-g0", "-Wl,--strip-debug",
        "-Wl,--export=prom_pico_open_buffer",
        "-Wl,--export=prom_pico_close",
        "-Wl,--export=prom_pico_reset",
        "-Wl,--export=prom_pico_step",
        "-Wl,--export=prom_pico_run_sequence",
        "-Wl,--export=prom_pico_in_dim",
        "-Wl,--export=prom_pico_out_dim",
        "-Wl,--export=prom_pico_state_dim",
        "-Wl,--export=prom_pico_get_state",
        "-Wl,--export=prom_pico_set_state",
        "-Wl,--export=prom_pico_heap_weight_bytes",
        "-Wl,--export=prom_pico_state_bytes",
        "-Wl,--export=prom_row_quant_matvec",
        "-Wl,--export=malloc",
        "-Wl,--export=free",
        str(C99_DIR / "pico_runtime.c"),
        str(C99_DIR / "prometheus_c99_bridge.c"),
        "-o", str(wasm_path),
    ]
    print("Compiling WebAssembly runtime prometheus_pico.wasm...")
    subprocess.run(cmd_wasm, check=True, env=env)

    # 6. Run upstream f1cea07 C99 parity tests immediately!
    print("Running upstream C99 selftests and f1cea07 parity traces...")
    for args in [
        ["selftest", str(C99_DIR / "fixtures" / "connectome_mixed.pico")],
        ["verify", str(C99_DIR / "fixtures" / "connectome_mixed.pico"), str(C99_DIR / "fixtures" / "connectome_ref_trace.bin")],
        ["verify", str(C99_DIR / "fixtures" / "connectome_mixed.pico"), str(C99_DIR / "fixtures" / "connectome_ref_trace.bin"), "--packed"],
        ["selftest", str(C99_DIR / "fixtures" / "gru_quant_bias.pico")],
        ["verify", str(C99_DIR / "fixtures" / "gru_quant_bias.pico"), str(C99_DIR / "fixtures" / "gru_quant_bias_trace.bin")],
        ["verify", str(C99_DIR / "fixtures" / "gru_quant_bias.pico"), str(C99_DIR / "fixtures" / "gru_quant_bias_trace.bin"), "--packed"],
    ]:
        out = subprocess.check_output([str(cli_exe), *args], text=True)
        print(" ", out.strip().replace("\n", " | "))

    print(
        f"Build complete: pico_cli.exe ({cli_exe.stat().st_size} B), "
        f"prometheus_pico.dll ({dll_path.stat().st_size} B), "
        f"prometheus_pico.wasm ({wasm_path.stat().st_size} B)."
    )


if __name__ == "__main__":
    main()
