"""Integration tests for framework-free standalone execution, biological connectome
loading (`allow_pickle=False`), and the four flagship applications.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prometheus.datasets import resolve_cache_dir

from prometheus.connectome import coarsen_connectome, load_biological_connectome_matrix

PRIORS_CACHE = resolve_cache_dir('priors_cache')


def test_biological_connectome_loads_with_allow_pickle_false() -> None:
    npz_p = PRIORS_CACHE / "malecns_hemispheres_256.npz"
    if not npz_p.exists():
        pytest.skip("Prior cache not populated")
    adj = load_biological_connectome_matrix(npz_p)
    assert adj.ndim == 2 and adj.shape[0] == adj.shape[1] == 512
    coarse, stats = coarsen_connectome(adj, target_nodes=32, target_density=0.25)
    assert coarse.shape == (32, 32)
    assert stats["edge_count"] >= 32


def test_exported_model_runs_completely_without_pytorch() -> None:
    """Verify an exported .pico model executes in a subprocess where `torch` is blocked."""
    candidates = [
        REPO_ROOT / "exports" / "prometheus_micro_h40.pico",
        REPO_ROOT / "checkpoints" / "upstream_baselines" / "ascent_core28_5k.pico",
    ]
    model_p = next((p for p in candidates if p.exists()), None)
    assert model_p is not None

    code = (
        "import sys; sys.modules['torch'] = None; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "from prometheus.runtime.standalone_runner import StandaloneGruRunner; "
        "import numpy as np; "
        f"r = StandaloneGruRunner({str(model_p)!r}); "
        "r.reset(2); a, lg = r.step(np.zeros((2, r.in_dim), np.float32)); "
        "assert a.shape == (2,) and lg.shape == (2, 4); "
        "print('TORCH_FREE_OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert "TORCH_FREE_OK" in out


def test_flagship_applications_headless_smoke() -> None:
    from applications.chat.app import PrometheusOfflineChatEngine
    from applications.connectome_studio.app import execute_causal_intervention
    from applications.multimodal_lab.app import inspect_multimodal_bundle
    from applications.world.app import simulate_world_episode

    ep = simulate_world_episode(noise=0.05, use_consensus=True)
    assert ep["telemetry_kind"] == "ACTUAL_TRAINED_MODEL_RUNTIME"
    assert ep["c99_step_parity_pct"] == 100.0

    chat = PrometheusOfflineChatEngine(memory_enabled=True)
    r_math = chat.respond("Compute 25 * 4")
    assert r_math["route"] == "specialist_arithmetic" and "100" in r_math["reply"]

    mm = inspect_multimodal_bundle({"text": "hello world", "image_patch": [0.1] * 64, "audio_speech": [0.2] * 64})
    assert len(mm["active_modalities"]) == 3

    studio = execute_causal_intervention(disable_fast_memory=True, lesion_hidden_fraction=0.25)
    assert "actual_runtime_telemetry" in studio
    assert "explanatory_topology_summary" in studio
