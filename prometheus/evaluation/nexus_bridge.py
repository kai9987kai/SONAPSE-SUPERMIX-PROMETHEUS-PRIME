"""NEXUS-Research schema 1.0.0 bridge for SONAPSE-central & SUPERMIX-central compatibility.

Mirrors `nexus_research.schemas.ExperimentManifest`, `CheckpointManifest`,
`SonapseTelemetry`, `SupermixTelemetry`, `FailureRecord`, and typed `MetricClass`
guards without requiring external installation of SONAPSE-central.
"""
from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCHEMA_VERSION = "1.0.0"

_CONFIG_SUBSTRINGS = (
    "seed", "world_id", "run_id", "exp_id", "interval", "batch_size",
    "num_experts", "hidden_dim", "input_dim", "schema", "version", "port", "pid",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_canonical_json(obj: dict[str, Any]) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def is_valid_scientific_metric_key(name: str) -> bool:
    low = name.lower().split(".")[-1]
    if low in ("seed", "random_seed", "steps", "epochs"):
        return False
    return not any(k in low for k in _CONFIG_SUBSTRINGS)


@dataclass
class SonapseTelemetryRecord:
    neuron_count: int | None = None
    active_neuron_count: int | None = None
    synapse_count: int | None = None
    connection_density: float | None = None
    ei_balance: float | None = None
    mean_firing_rate: float | None = None
    effective_dimensionality: float | None = None
    plasticity_events: int | None = None
    pruned_synapses: int | None = None
    neurogenesis_events: int | None = None
    graft_count: int | None = None
    homeostatic_stability: float | None = None
    memory_retention_score: float | None = None
    prediction_error: float | None = None
    imagination_accuracy: float | None = None
    connectome_stability: float | None = None


@dataclass
class SupermixTelemetryRecord:
    train_loss: float | None = None
    val_loss: float | None = None
    test_accuracy: float | None = None
    benchmark_score: float | None = None
    dataset_exposures: int | None = None
    grad_norm: float | None = None
    learning_rate: float | None = None
    parameter_count: int | None = None
    active_parameter_count: int | None = None
    expert_utilisation_entropy: float | None = None
    expert_disagreement: float | None = None
    forgetting_rate: float | None = None
    inference_latency_ms: float | None = None
    throughput_samples_sec: float | None = None
    peak_memory_mb: float | None = None
    checkpoint_size_bytes: int | None = None


@dataclass
class NexusExperimentManifest:
    experiment_id: str
    architecture_identity: str
    protocol: str
    hypothesis: str
    programme: str = "shared"
    project_id: str = "SONAPSE-SUPERMIX-PROMETHEUS-PRIME"
    repository_url: str = "https://github.com/kai9987kai/SONAPSE-SUPERMIX-PROMETHEUS-PRIME"
    git_revision: str = "0.1.0-local"
    dataset_identity: str | None = "Kai9987kai/supermix-dataproject"
    dataset_revision: str | None = "6372cd07d98afe70502529d942ac068e2be63c5b"
    training_config: dict[str, Any] = field(default_factory=dict)
    random_seed: int | None = None
    baseline_identity: str | None = None
    status: str = "completed"
    runtime_tier: str = "pilot"
    training_steps: int = 0
    environment_interactions: int = 0
    evaluation_metrics: dict[str, float] = field(default_factory=dict)
    metric_definitions: dict[str, str] = field(default_factory=dict)
    sonapse_telemetry: dict[str, Any] | None = None
    supermix_telemetry: dict[str, Any] | None = None
    checkpoint_refs: list[str] = field(default_factory=list)
    statistical_results: dict[str, Any] = field(default_factory=dict)
    failure_classifications: list[str] = field(default_factory=list)
    known_limitations: list[str] = field(default_factory=list)
    evidence_quality: str = "controlled_experiment"

    def to_dict(self) -> dict[str, Any]:
        clean_metrics = {
            k: float(v)
            for k, v in self.evaluation_metrics.items()
            if is_valid_scientific_metric_key(k) and v is not None and np.isfinite(float(v))
        }
        d: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": self.experiment_id,
            "parent_experiment_ids": [],
            "project_id": self.project_id,
            "programme": self.programme,
            "repository_url": self.repository_url,
            "git_revision": self.git_revision,
            "source_modified": False,
            "adapter_version": "0.1.0",
            "protocol": self.protocol,
            "hypothesis": self.hypothesis,
            "architecture_identity": self.architecture_identity,
            "dataset_identity": self.dataset_identity,
            "dataset_revision": self.dataset_revision,
            "training_config": self.training_config,
            "random_seed": self.random_seed,
            "baseline_identity": self.baseline_identity,
            "hardware_info": {
                "platform": platform.platform(),
                "processor": platform.processor(),
                "device": "cpu",
            },
            "dependency_versions": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": np.__version__,
            },
            "start_timestamp": utc_now_iso(),
            "end_timestamp": utc_now_iso(),
            "status": self.status,
            "runtime_tier": self.runtime_tier,
            "computational_budget": {"device": "cpu"},
            "training_steps": self.training_steps,
            "environment_interactions": self.environment_interactions,
            "evaluation_metrics": clean_metrics,
            "metric_definitions": self.metric_definitions,
            "sonapse_telemetry": self.sonapse_telemetry,
            "supermix_telemetry": self.supermix_telemetry,
            "raw_artifact_refs": [],
            "checkpoint_refs": self.checkpoint_refs,
            "statistical_results": self.statistical_results,
            "failure_classifications": self.failure_classifications,
            "known_limitations": self.known_limitations,
            "evidence_quality": self.evidence_quality,
        }
        d["integrity_hash"] = sha256_canonical_json(d)
        return d

    def save(self, out_dir: str | Path) -> Path:
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        fp = p / f"{self.experiment_id}.manifest.json"
        fp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return fp


def paired_bootstrap_ci(
    a: list[float] | np.ndarray,
    b: list[float] | np.ndarray,
    n_boot: int = 2000,
    seed: int = 17,
) -> dict[str, float]:
    """Compute paired difference (b - a) mean and 95% percentile bootstrap CI."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_b - arr_a
    n = diff.size
    if n == 0:
        return {"mean_diff": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return {
        "mean_a": float(arr_a.mean()),
        "mean_b": float(arr_b.mean()),
        "mean_diff": float(diff.mean()),
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
        "wins_b": int(np.sum(diff > 0)),
        "wins_a": int(np.sum(diff < 0)),
        "ties": int(np.sum(diff == 0)),
    }
