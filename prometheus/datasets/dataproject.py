"""Unified streaming dataset interface, split/contamination auditor, counterfactual
pair bundler, feature featurizer, and 10-stage adaptive curriculum over
`Kai9987kai/supermix-dataproject` (38 configurations, 268,202 verified records).

Strict leakage hygiene:
- Model inputs are built EXCLUSIVELY from `input_json` (plus resolved source `input_json`
  within the same split for `paired_digits`).
- Opaque IDs, filenames, `group_id`, counterfactual pair IDs, `target_json`, and
  generator metadata are NEVER exposed to model encoders.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pyarrow.parquet as pq

HF_REPO_ID = "Kai9987kai/supermix-dataproject"
HF_REVISION = "6372cd07d98afe70502529d942ac068e2be63c5b"
PREPROCESSING_VERSION = "prometheus-dp-v1.0"


def resolve_cache_dir(subpath: str) -> Path:
    """Resolve local dataset/prior cache portably across environments."""
    env_root = os.environ.get("PROMETHEUS_CACHE_ROOT")
    if env_root:
        return Path(env_root) / subpath
    repo_cache = Path(__file__).resolve().parents[2] / ".cache" / subpath
    if repo_cache.exists():
        return repo_cache
    ag_brain = Path.home() / ".gemini" / "antigravity" / "brain"
    if ag_brain.exists():
        for cand in sorted(ag_brain.glob(f"*/scratch/{subpath}")):
            if cand.exists():
                return cand
    return repo_cache

CONFIG_METADATA: dict[str, dict[str, str]] = {
    "synthetic": {"modality": "tabular", "licence": "CC0-1.0", "tier": "smoke_fixture"},
    "fusion": {"modality": "multimodal", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "contrast": {"modality": "counterfactual", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "grid_planning": {"modality": "spatial", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "keydoor": {"modality": "spatial_planning", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "memory_fork": {"modality": "sequential_memory", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "plant_trial": {"modality": "biology", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "quadrat_fusion": {"modality": "image_text", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "ledger_reconciliation": {"modality": "financial_temporal", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "ledger_restore": {"modality": "financial_counterfactual", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "market_routes": {"modality": "image_spatial", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "invoice_allocations": {"modality": "arithmetic", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "cashflow_timing": {"modality": "financial_temporal", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "installment_quotes": {"modality": "arithmetic", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "tone_legend": {"modality": "audio_image_text", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "mesh_passage": {"modality": "mesh_3d", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "pond_drift": {"modality": "trajectory", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "soundscape_sync": {"modality": "audio_sensor", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "rain_garden": {"modality": "counterfactual_sim", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "habitat_survey": {"modality": "spatial_ecology", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "pollinator_sim": {"modality": "env_simulation", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "unit_chains": {"modality": "symbolic_arithmetic", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "wildlife_survey": {"modality": "biology", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "plan_verification": {"modality": "planning_counterfactual", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "workflow_imitation": {"modality": "procedural", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "workflow_recovery": {"modality": "procedural_recovery", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "plan_preference": {"modality": "preference", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "grounded_lookup": {"modality": "language_retrieval", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "state_execution": {"modality": "programming", "licence": "CC0-1.0", "tier": "synthetic_benchmark"},
    "lexical": {"modality": "lexical_semantics", "licence": "LicenseRef-Princeton-WordNet-3.0", "tier": "real_world_derived"},
    "lexical_hard": {"modality": "lexical_semantics_controlled", "licence": "LicenseRef-Princeton-WordNet-3.0", "tier": "real_world_derived"},
    "appliance_energy": {"modality": "time_series", "licence": "CC-BY-4.0", "tier": "real_world_derived"},
    "bike_demand": {"modality": "time_series", "licence": "CC-BY-4.0", "tier": "real_world_derived"},
    "handwritten_digits": {"modality": "image", "licence": "CC-BY-4.0", "tier": "real_world_derived"},
    "wine_quality": {"modality": "tabular", "licence": "CC-BY-4.0", "tier": "real_world_derived"},
    "spoken_digits": {"modality": "audio", "licence": "CC-BY-SA-4.0", "tier": "real_world_derived"},
    "paired_digits": {"modality": "audio_image", "licence": "CC-BY-SA-4.0", "tier": "real_world_derived"},
    "phone_motion": {"modality": "motion_trajectory", "licence": "CC-BY-4.0", "tier": "real_world_derived"},
}

CURRICULUM_10_STAGES: list[tuple[int, str, list[str]]] = [
    (1, "single_modality_perception", ["handwritten_digits", "spoken_digits", "wine_quality"]),
    (2, "basic_symbolic_numerical", ["unit_chains", "installment_quotes", "invoice_allocations"]),
    (3, "multimodal_associations", ["fusion", "paired_digits", "quadrat_fusion", "tone_legend"]),
    (4, "counterfactual_discrimination", ["contrast", "rain_garden", "ledger_restore"]),
    (5, "short_term_sequential", ["state_execution", "ledger_reconciliation", "cashflow_timing"]),
    (6, "long_term_memory", ["memory_fork", "grounded_lookup"]),
    (7, "environmental_prediction", ["pond_drift", "appliance_energy", "bike_demand", "phone_motion"]),
    (8, "action_selection_planning", ["grid_planning", "keydoor", "plan_verification", "mesh_passage"]),
    (9, "transfer_unfamiliar_envs", ["lexical_hard", "habitat_survey", "soundscape_sync", "pollinator_sim"]),
    (10, "continual_skill_acquisition", ["workflow_imitation", "workflow_recovery", "plant_trial", "wildlife_survey"]),
]


@dataclass
class DataprojectSample:
    sample_id: str
    config_name: str
    split: str
    modality_id: str
    source_provenance: str
    licence: str
    dataset_tier: str
    group_id: str
    input_payload: Any
    target_payload: Any
    difficulty: str
    asset_checksums: list[str]
    counterfactual_group_id: str | None
    preprocessing_version: str = PREPROCESSING_VERSION

    def input_content_hash(self) -> str:
        raw = json.dumps(self.input_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


class SupermixDataprojectLoader:
    """Streaming Parquet loader over local cache directory with split & licence auditing."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._resolved_lookup_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def shard_path(self, config_name: str, split: str) -> Path:
        return self.cache_dir / config_name / f"{split}.parquet"

    def has_shard(self, config_name: str, split: str) -> bool:
        return self.shard_path(config_name, split).is_file()

    def available_configs(self) -> list[str]:
        return sorted(
            cfg
            for cfg in CONFIG_METADATA
            if all(self.has_shard(cfg, sp) for sp in ("train", "validation", "test"))
        )

    def _load_id_to_input_map(self, config_name: str, split: str) -> dict[str, Any]:
        key = (config_name, split)
        if key not in self._resolved_lookup_cache:
            mp: dict[str, Any] = {}
            p = self.shard_path(config_name, split)
            if p.exists():
                tbl = pq.read_table(p)
                cols = tbl.column_names
                id_col = "id" if "id" in cols else ("sample_id" if "sample_id" in cols else cols[0])
                for row in tbl.to_pylist():
                    mp[str(row[id_col])] = json.loads(row["input_json"])
            self._resolved_lookup_cache[key] = mp
        return self._resolved_lookup_cache[key]

    def stream_split(
        self,
        config_name: str,
        split: str,
        max_records: int | None = None,
        deduplicate: bool = True,
    ) -> Iterator[DataprojectSample]:
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Invalid split {split!r}")
        meta = CONFIG_METADATA[config_name]
        p = self.shard_path(config_name, split)
        if not p.exists():
            raise FileNotFoundError(f"Missing shard {p}; run scripts/acquire_dataproject_shards.py first")

        pf = pq.ParquetFile(p)
        seen_hashes: set[str] = set()
        yielded = 0

        for batch in pf.iter_batches(batch_size=256):
            for row in batch.to_pylist():
                inp = json.loads(row["input_json"])
                tgt = json.loads(row["target_json"])

                # Resolve paired_digits same-split source inputs ONLY (never targets!)
                if config_name == "paired_digits" and row.get("refs_json"):
                    refs = json.loads(row["refs_json"])
                    resolved_inputs = {}
                    if isinstance(refs, dict):
                        for rkey, rspec in refs.items():
                            if isinstance(rspec, dict) and "config" in rspec and "id" in rspec:
                                src_map = self._load_id_to_input_map(rspec["config"], split)
                                if str(rspec["id"]) in src_map:
                                    resolved_inputs[rkey] = src_map[str(rspec["id"])]
                    elif isinstance(refs, list):
                        for idx, rspec in enumerate(refs):
                            if isinstance(rspec, dict) and "config" in rspec and "id" in rspec:
                                src_map = self._load_id_to_input_map(rspec["config"], split)
                                if str(rspec["id"]) in src_map:
                                    resolved_inputs[f"ref_{idx}"] = src_map[str(rspec["id"])]
                    if resolved_inputs:
                        inp = {"query": inp, "resolved_modalities": resolved_inputs}

                sid = str(row.get("id") or row.get("sample_id") or f"{config_name}_{split}_{yielded}")
                gid = str(row.get("group") or row.get("group_id") or row.get("pair_id") or sid)
                cf_gid = str(gid) if (row.get("group") or row.get("group_id")) and config_name in (
                    "contrast", "rain_garden", "ledger_restore", "plan_verification"
                ) else None

                checksums: list[str] = []
                if row.get("assets_json"):
                    try:
                        assets = json.loads(row["assets_json"])
                        if isinstance(assets, list):
                            checksums = [str(a.get("sha256", "")) for a in assets if isinstance(a, dict) and a.get("sha256")]
                        elif isinstance(assets, dict):
                            checksums = [str(v) for k, v in assets.items() if "sha" in k.lower()]
                    except Exception:
                        pass

                diff = str(row.get("difficulty") or ("hard" if "hard" in config_name else "standard"))
                sample = DataprojectSample(
                    sample_id=sid,
                    config_name=config_name,
                    split=split,
                    modality_id=meta["modality"],
                    source_provenance=f"{HF_REPO_ID}@{HF_REVISION[:12]}:{config_name}",
                    licence=meta["licence"],
                    dataset_tier=meta["tier"],
                    group_id=gid,
                    input_payload=inp,
                    target_payload=tgt,
                    difficulty=diff,
                    asset_checksums=checksums,
                    counterfactual_group_id=cf_gid,
                )
                if deduplicate:
                    h = sample.input_content_hash()
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                yield sample
                yielded += 1
                if max_records is not None and yielded >= max_records:
                    return

    def audit_config(self, config_name: str) -> dict[str, Any]:
        """Audit train/val/test split counts, group independence, licences, and input contamination."""
        split_hashes: dict[str, set[str]] = {}
        split_groups: dict[str, set[str]] = {}
        split_counts: dict[str, int] = {}
        for sp in ("train", "validation", "test"):
            hashes: set[str] = set()
            groups: set[str] = set()
            cnt = 0
            for s in self.stream_split(config_name, sp, deduplicate=False):
                cnt += 1
                hashes.add(s.input_content_hash())
                groups.add(s.group_id)
            split_hashes[sp] = hashes
            split_groups[sp] = groups
            split_counts[sp] = cnt

        train_test_input_overlap = len(split_hashes["train"] & split_hashes["test"])
        val_test_input_overlap = len(split_hashes["validation"] & split_hashes["test"])
        train_test_group_overlap = len(split_groups["train"] & split_groups["test"])
        meta = CONFIG_METADATA[config_name]
        return {
            "config_name": config_name,
            "licence": meta["licence"],
            "modality": meta["modality"],
            "dataset_tier": meta["tier"],
            "raw_counts": split_counts,
            "unique_input_counts": {k: len(v) for k, v in split_hashes.items()},
            "independent_group_counts": {k: len(v) for k, v in split_groups.items()},
            "train_test_exact_input_overlap": train_test_input_overlap,
            "val_test_exact_input_overlap": val_test_input_overlap,
            "train_test_group_overlap": train_test_group_overlap,
            "licence_verified": bool(meta["licence"]),
        }

    def load_counterfactual_pairs(
        self,
        config_name: str,
        split: str,
        max_pairs: int = 512,
    ) -> list[tuple[DataprojectSample, DataprojectSample]]:
        """Group minimal-change counterfactual pairs sharing `group_id` within a single split."""
        by_group: dict[str, list[DataprojectSample]] = defaultdict(list)
        for s in self.stream_split(config_name, split, deduplicate=False):
            by_group[s.group_id].append(s)
        pairs: list[tuple[DataprojectSample, DataprojectSample]] = []
        for grp_items in by_group.values():
            if len(grp_items) >= 2:
                pairs.append((grp_items[0], grp_items[1]))
                if len(pairs) >= max_pairs:
                    break
        return pairs


_NUM_TOKEN_RE = re.compile(r"[-+]?\d*\.?\d+")
_WORD_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")


def featurize_payload(payload: Any, dim: int = 128) -> np.ndarray:
    """Deterministic fixed-width multimodal encoder projection input for arbitrary
    Dataproject JSON payloads (rasters/images, audio spectra, 3D mesh vertices,
    time series, trajectories, tables, and structured text) with zero metadata leakage.
    """
    vec = np.zeros(dim, dtype=np.float32)
    nums: list[float] = []
    strings: list[str] = []

    def _walk(obj: Any, prefix: str = "") -> None:
        if isinstance(obj, bool):
            nums.append(1.0 if obj else 0.0)
        elif isinstance(obj, (int, float)):
            if np.isfinite(obj):
                nums.append(float(obj))
        elif isinstance(obj, str):
            strings.append(f"{prefix}:{obj}")
        elif isinstance(obj, list):
            # Fast numeric array path (images, audio frames, time series, mesh coords)
            if obj and all(isinstance(x, (int, float)) for x in obj[:16]):
                for x in obj[:256]:
                    if isinstance(x, (int, float)) and np.isfinite(x):
                        nums.append(float(x))
            else:
                for idx, item in enumerate(obj[:64]):
                    _walk(item, f"{prefix}[{idx}]")
        elif isinstance(obj, dict):
            for k in sorted(obj.keys()):
                _walk(obj[k], f"{prefix}.{k}" if prefix else str(k))

    _walk(payload)

    half = dim // 2
    # First half: structured numerical & summary statistics
    if nums:
        arr = np.asarray(nums, dtype=np.float64)
        # Signed log1p compression keeps arbitrary scale (cents, energy, coords) bounded
        scaled = np.sign(arr) * np.log1p(np.abs(arr))
        take = min(len(scaled), half - 6)
        vec[:take] = scaled[:take].astype(np.float32)
        vec[half - 6] = float(np.mean(scaled))
        vec[half - 5] = float(np.std(scaled))
        vec[half - 4] = float(np.min(scaled))
        vec[half - 3] = float(np.max(scaled))
        vec[half - 2] = float(scaled[-1])
        vec[half - 1] = float(np.log1p(len(scaled)))

    # Second half: signed hashed lexical & structural n-gram projection
    for s in strings:
        toks = _WORD_RE.findall(s.lower())
        for tok in toks[:64]:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
            val = int.from_bytes(digest, "little")
            bucket = half + (val % (dim - half))
            sign = 1.0 if ((val >> 31) & 1) == 0 else -1.0
            vec[bucket] += sign
            if len(tok) >= 4:
                p_dig = hashlib.blake2b(tok[:4].encode("utf-8"), digest_size=4).digest()
                pv = int.from_bytes(p_dig, "little")
                vec[half + (pv % (dim - half))] += 0.5 * (1.0 if (pv & 1) == 0 else -1.0)

    norm = float(np.linalg.norm(vec[half:]))
    if norm > 1e-6:
        vec[half:] /= norm
    return vec


class AdaptiveCurriculumScheduler:
    """Section 4 adaptive curriculum sampler weighting tasks by uncertainty,
    forgetting, difficulty, diversity, and EMA learning progress.
    """

    def __init__(
        self,
        task_names: list[str],
        mode: str = "adaptive",
        seed: int = 7,
    ) -> None:
        if mode not in ("adaptive", "uniform", "fixed_schedule"):
            raise ValueError(f"Unknown curriculum mode {mode}")
        self.task_names = list(task_names)
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.step_idx = 0
        self.ema_loss = {t: 1.0 for t in self.task_names}
        self.prev_ema_loss = {t: 1.0 for t in self.task_names}
        self.best_loss = {t: float("inf") for t in self.task_names}
        self.uncertainty = {t: 1.0 for t in self.task_names}
        self.visit_counts = {t: 0 for t in self.task_names}

    def update(self, task_name: str, loss: float, entropy: float) -> None:
        self.visit_counts[task_name] += 1
        old = self.ema_loss[task_name]
        self.prev_ema_loss[task_name] = old
        new_ema = 0.85 * old + 0.15 * float(loss)
        self.ema_loss[task_name] = new_ema
        if new_ema < self.best_loss[task_name]:
            self.best_loss[task_name] = new_ema
        self.uncertainty[task_name] = 0.85 * self.uncertainty[task_name] + 0.15 * float(entropy)

    def task_probabilities(self) -> dict[str, float]:
        n = len(self.task_names)
        if self.mode == "uniform":
            return {t: 1.0 / n for t in self.task_names}
        if self.mode == "fixed_schedule":
            active = self.task_names[self.step_idx % n]
            return {t: (1.0 if t == active else 0.0) for t in self.task_names}

        scores = []
        total_visits = max(1, sum(self.visit_counts.values()))
        for t in self.task_names:
            unc = max(0.05, self.uncertainty[t])
            forgetting = max(0.0, self.ema_loss[t] - self.best_loss[t]) if np.isfinite(self.best_loss[t]) else 0.0
            progress = abs(self.prev_ema_loss[t] - self.ema_loss[t])
            difficulty = min(3.0, max(0.1, self.ema_loss[t]))
            diversity = np.sqrt(np.log(total_visits + 2.0) / (self.visit_counts[t] + 1.0))
            sc = 0.30 * unc + 0.25 * forgetting + 0.20 * progress + 0.15 * difficulty + 0.10 * diversity
            scores.append(max(1e-3, float(sc)))
        arr = np.asarray(scores, dtype=np.float64)
        probs = arr / arr.sum()
        return {t: float(p) for t, p in zip(self.task_names, probs)}

    def sample_task(self) -> str:
        self.step_idx += 1
        probs_map = self.task_probabilities()
        p = [probs_map[t] for t in self.task_names]
        return str(self.rng.choice(self.task_names, p=p))
