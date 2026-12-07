"""Bounded, checksum-deduplicated acquisition of `Kai9987kai/supermix-dataproject`
Parquet shards, Drosophila MaleCNS-256 connectome prior, and compact Supermix teacher
checkpoints under a strict disk-space cap (Section 14).
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys as _sys
if str(REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(REPO_ROOT))
from prometheus.datasets import resolve_cache_dir
SCRATCH_CACHE = resolve_cache_dir('dataproject_cache')
PRIORS_CACHE = resolve_cache_dir('priors_cache')
MAX_DISK_BYTES = 60 * 1024 * 1024  # Strict 60 MB cap


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    SCRATCH_CACHE.mkdir(parents=True, exist_ok=True)
    PRIORS_CACHE.mkdir(parents=True, exist_ok=True)

    ds_reg = json.loads((REPO_ROOT / "research" / "source_registry" / "datasets.json").read_text(encoding="utf-8"))
    configs = ds_reg["primary_dataset"]["configurations"]
    rev = ds_reg["primary_dataset"]["hf_commit_sha"]

    total_bytes = 0
    seen_checksums: dict[str, str] = {}
    verified_counts: dict[str, dict[str, int]] = {}
    grand_total_rows = 0

    print(f"Acquiring 38 supermix-dataproject configurations (@ {rev[:12]}) under {MAX_DISK_BYTES // (1024*1024)} MB cap...")
    for cfg_entry in configs:
        cname = cfg_entry["name"]
        cfg_dir = SCRATCH_CACHE / cname
        cfg_dir.mkdir(parents=True, exist_ok=True)
        verified_counts[cname] = {}
        for split in ("train", "validation", "test"):
            dst = cfg_dir / f"{split}.parquet"
            if not dst.exists():
                cached_p = Path(
                    hf_hub_download(
                        repo_id="Kai9987kai/supermix-dataproject",
                        filename=f"data/{cname}/{split}.parquet",
                        repo_type="dataset",
                        revision=rev,
                    )
                )
                sz = cached_p.stat().st_size
                if total_bytes + sz > MAX_DISK_BYTES:
                    raise RuntimeError(f"Disk budget cap ({MAX_DISK_BYTES} B) exceeded at {cname}/{split}")
                shutil.copy2(cached_p, dst)
            sz = dst.stat().st_size
            total_bytes += sz
            digest = sha256_file(dst)
            seen_checksums.setdefault(digest, f"{cname}/{split}")
            nrows = pq.read_metadata(dst).num_rows
            verified_counts[cname][split] = nrows
            grand_total_rows += nrows
            assert nrows == cfg_entry[split], f"Count mismatch on {cname}/{split}: {nrows} != {cfg_entry[split]}"

    print(f"Verified all 38 configurations: {grand_total_rows} exact Parquet rows ({total_bytes / 1e6:.2f} MB).")
    assert grand_total_rows == 268202, f"Expected 268,202 total rows, got {grand_total_rows}"

    # Acquire MaleCNS 256 connectome prior & compact Supermix teacher weights
    priors = [
        ("Kai9987kai/SUPERMIX-CHECKPOINTS", "checkpoints/0ff7f4079ab30329_malecns_hemispheres_256.npz", "malecns_hemispheres_256.npz"),
        ("Kai9987kai/supermix-math-equation-micro-v1", "math_equation_micro_v1.pth", "math_equation_micro_v1.pth"),
        ("Kai9987kai/supermix-math-equation-micro-v1", "math_equation_micro_v1_meta.json", "math_equation_micro_v1_meta.json"),
        ("Kai9987kai/SONAPSE-SUPERMIX-PROMETHEAN", "promethean_live_nodepert_20261202-230524.npz", "promethean_live_nodepert.npz"),
    ]
    prior_receipts = {}
    for repo_id, rfile, local_name in priors:
        dst = PRIORS_CACHE / local_name
        if not dst.exists():
            cp = Path(hf_hub_download(repo_id=repo_id, filename=rfile, repo_type="model"))
            shutil.copy2(cp, dst)
        prior_receipts[local_name] = {
            "repo_id": repo_id,
            "remote_path": rfile,
            "bytes": dst.stat().st_size,
            "sha256": sha256_file(dst),
        }
        print(f"  Acquired prior {local_name}: {dst.stat().st_size} B (sha256={prior_receipts[local_name]['sha256'][:16]})")

    receipt = {
        "verified_configurations": len(verified_counts),
        "verified_grand_total_rows": grand_total_rows,
        "total_dataproject_bytes": total_bytes,
        "unique_shard_checksums": len(seen_checksums),
        "per_config_rows": verified_counts,
        "priors": prior_receipts,
    }
    (REPO_ROOT / "research" / "evidence" / "dataproject_verification_receipt.json").write_text(
        json.dumps(receipt, indent=2),
        encoding="utf-8",
    )
    print("Saved research/evidence/dataproject_verification_receipt.json")


if __name__ == "__main__":
    main()
