"""Command-line evaluation & doctor entrypoint (`prometheus-eval`)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_doctor() -> dict[str, object]:
    checks = {}
    for rel in [
        "research/source_registry/repositories.json",
        "research/source_registry/datasets.json",
        "research/source_registry/mechanism_dependency_graph.json",
        "runtime_c99/pico_cli.exe",
        "runtime_c99/prometheus_pico.dll",
        "runtime_wasm/prometheus_pico.wasm",
        "checkpoints/upstream_baselines/pico1_teacher.pico",
    ]:
        p = REPO_ROOT / rel
        checks[rel] = {
            "exists": p.exists(),
            "bytes": p.stat().st_size if p.exists() else 0,
            "sha256_prefix": hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else None,
        }
    return {"status": "ok" if all(v["exists"] for v in checks.values()) else "incomplete", "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description="SONAPSE-SUPERMIX-PROMETHEUS-PRIME CLI")
    parser.add_argument("command", choices=["doctor", "summary"], default="doctor", nargs="?")
    args = parser.parse_args()
    if args.command == "doctor":
        print(json.dumps(run_doctor(), indent=2))
    else:
        ev_dir = REPO_ROOT / "research" / "evidence"
        files = sorted(p.name for p in ev_dir.glob("*.json"))
        print(json.dumps({"evidence_files": files}, indent=2))


if __name__ == "__main__":
    main()
