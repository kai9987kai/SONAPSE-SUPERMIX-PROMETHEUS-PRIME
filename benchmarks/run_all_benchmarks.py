"""Unified benchmark orchestrator (`benchmarks/run_all_benchmarks.py`)."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PROMETHEUS PRIME benchmark campaigns")
    parser.add_argument("--profile", choices=["smoke", "full"], default="smoke")
    args = parser.parse_args()

    py = sys.executable
    if args.profile == "smoke":
        subprocess.run([py, "-m", "prometheus.evaluation.cli", "doctor"], cwd=REPO_ROOT, check=True)
        subprocess.run([py, "-m", "pytest", "-q"], cwd=REPO_ROOT, check=True)
    else:
        for script in [
            "scripts/run_phase1_reproduction.py",
            "scripts/run_phase2_core_and_curriculum.py",
            "scripts/run_phase3_4_ablations_and_learning.py",
            "scripts/run_phase5_tiers_and_compression.py",
            "scripts/generate_all_reports_and_cards.py",
        ]:
            subprocess.run([py, "-u", str(REPO_ROOT / script)], cwd=REPO_ROOT, check=True)


if __name__ == "__main__":
    main()
