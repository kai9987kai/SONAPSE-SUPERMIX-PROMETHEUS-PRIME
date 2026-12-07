"""Section 10.4: PROMETHEUS Connectome Studio — Interactive Neural Architecture
Visualiser & Live Causal Intervention Workbench.

Clearly distinguishes:
- `ACTUAL_RUNTIME_TELEMETRY`: measured live neuron activations, sparse top-k expert
  routing weights, Tether specialist disagreement, fast-weight memory Frobenius norm,
  graft gate contribution, and live accuracy deltas under causal lesion/disablement!
- `EXPLANATORY_TOPOLOGY_SUMMARY`: static architectural module graph layout metadata.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prometheus.architecture import PrometheusConfig, PrometheusPrimeModel
from prometheus.datasets import SupermixDataprojectLoader, build_keydoor_dataset, build_memory_fork_dataset, resolve_cache_dir
from prometheus.experts import SPECIALIST_NAMES

DATAPROJECT_CACHE = resolve_cache_dir('dataproject_cache')


def _load_flagship() -> PrometheusPrimeModel:
    for ckpt in (
        REPO_ROOT / "checkpoints" / "prometheus_prime_flagship.pt",
        REPO_ROOT / "checkpoints" / "prometheus_core_baseline.pt",
    ):
        if ckpt.exists():
            payload = torch.load(ckpt, map_location="cpu", weights_only=True)
            cfg = PrometheusConfig(**payload["config"])
            core28_p = REPO_ROOT / "checkpoints" / "upstream_baselines" / "ascent_core28_5k.pico"
            m = PrometheusPrimeModel(cfg, graft_pico_path=core28_p if cfg.use_neural_grafts else None)
            m.load_state_dict(payload["model_state_dict"])
            m.eval()
            return m
    raise FileNotFoundError("No trained PROMETHEUS checkpoint found")


def execute_causal_intervention(
    disable_experts: list[int] | None = None,
    disable_fast_memory: bool = False,
    disable_graft: bool = False,
    lesion_hidden_fraction: float = 0.0,
) -> dict[str, Any]:
    """Run live causal ablation on the trained flagship model and measure exact accuracy & telemetry delta."""
    base_model = _load_flagship()
    intervened = copy.deepcopy(base_model)
    if disable_fast_memory:
        intervened.fast_memory = None
    if disable_graft and intervened.graft is not None:
        intervened.graft.ablation_mode = "no_graft"
    if disable_experts and intervened.experts is not None:
        for e_idx in disable_experts:
            if 0 <= e_idx < intervened.experts.num_experts:
                intervened.experts.active_expert_mask[e_idx] = False
        if int(intervened.experts.active_expert_mask.sum().item()) == 0:
            intervened.experts = None
    if lesion_hidden_fraction > 0.0:
        with torch.no_grad():
            for name, p in intervened.connectome.named_parameters():
                if "weight" in name or "rec" in name:
                    rng = np.random.default_rng(7)
                    keep = torch.from_numpy((rng.random(p.shape) >= lesion_hidden_fraction).astype(np.float32))
                    p.mul_(keep)

    loader = SupermixDataprojectLoader(DATAPROJECT_CACHE)
    kd_te = build_keydoor_dataset(loader, "test", max_records=200)
    mf_te = build_memory_fork_dataset(loader, "test", max_records=200, max_seq_len=20)

    def _probe(m: PrometheusPrimeModel) -> dict[str, Any]:
        with torch.no_grad():
            lg_k, st_k, tel_k = m.forward_step(torch.from_numpy(kd_te["x"]).float(), "keydoor", "spatial_obs")
            kd_acc = float((lg_k.argmax(-1).numpy() == kd_te["y"]).mean())

            xb_mf = torch.from_numpy(mf_te["x_seq"]).float()
            st_m = m.init_runtime_state(len(xb_mf))
            lg_m = None
            for t_i in range(xb_mf.shape[1]):
                lg_m, st_m, tel_m = m.forward_step(xb_mf[:, t_i, :], "memory_fork", "temporal_sequence", state=st_m)
            assert lg_m is not None
            mf_acc = float((lg_m.argmax(-1).numpy() == mf_te["y"]).mean())

            routing_dist = []
            if m.experts is not None:
                _, exp_info = m.experts(st_k["h"])
                routing_dist = [
                    {"expert": SPECIALIST_NAMES[i], "mean_gate_weight": round(float(w), 4)}
                    for i, w in enumerate(exp_info["routing_weights"].mean(dim=0).tolist())
                ]

            fast_mem_norm = float(st_m["fast_S"].norm().item()) if "fast_S" in st_m else 0.0
            neuron_act_profile = [round(float(v), 4) for v in st_k["h"].abs().mean(dim=0)[:16].tolist()]

            return {
                "keydoor_test_acc": round(kd_acc, 4),
                "memory_fork_test_acc": round(mf_acc, 4),
                "neuron_mean_abs_activity_first16": neuron_act_profile,
                "expert_routing_distribution": routing_dist,
                "expert_disagreement": round(tel_k["expert_disagreement_mean"], 5),
                "prediction_entropy": round(tel_k["entropy_mean"], 4),
                "fast_weight_memory_frobenius_norm": round(fast_mem_norm, 4),
            }

    intact_telemetry = _probe(base_model)
    intervened_telemetry = _probe(intervened)

    return {
        "actual_runtime_telemetry": {
            "badge": "LIVE_MEASURED_TENSOR_TELEMETRY",
            "intact_model": intact_telemetry,
            "after_causal_intervention": intervened_telemetry,
            "causal_impact_delta": {
                "keydoor_acc_delta": round(intervened_telemetry["keydoor_test_acc"] - intact_telemetry["keydoor_test_acc"], 4),
                "memory_fork_acc_delta": round(intervened_telemetry["memory_fork_test_acc"] - intact_telemetry["memory_fork_test_acc"], 4),
            },
        },
        "explanatory_topology_summary": {
            "badge": "ARCHITECTURAL_DIAGRAM_METADATA",
            "modules": [
                "MultimodalWorkspaceEncoder (9 modalities -> 64D shared workspace)",
                f"AdaptiveConnectomeCore (mode={base_model.cfg.connectome_mode}, H={base_model.cfg.hidden_dim})",
                f"GatedDeltaFastWeightMemory (enabled={base_model.fast_memory is not None})",
                f"SparseSpecialistMixture (enabled={base_model.experts is not None}, specialists={len(SPECIALIST_NAMES)})",
                f"FunctionPreservingRecurrentGraft (enabled={base_model.graft is not None})",
                "EnsembleWorldModel (M=3 epistemic heads) + VerifierAndController",
            ],
        },
    }


STUDIO_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>PROMETHEUS Connectome Studio</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0d1117; color: #e6edf3; padding: 18px; margin: 0; }
  .bar { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; background: #161b22; padding: 12px; border-radius: 8px; border: 1px solid #30363d; }
  .badge-live { background: #1f6feb; color: #fff; padding: 3px 8px; border-radius: 4px; font-size: 11px; font-weight: 700; }
  .badge-diag { background: #6e7681; color: #fff; padding: 3px 8px; border-radius: 4px; font-size: 11px; font-weight: 700; }
  .cols { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 16px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 14px; }
  button, input { background: #21262d; color: #e6edf3; border: 1px solid #30363d; padding: 6px 10px; border-radius: 6px; }
  pre { font-size: 12px; color: #a5d6ff; overflow-x: auto; }
</style></head><body>
<div class="bar">
  <strong>PROMETHEUS Connectome Studio</strong>
  <label><input id="disMem" type="checkbox"> Disable Fast-Weight Memory</label>
  <label><input id="disGraft" type="checkbox"> Disable Neural Graft</label>
  <label>Lesion Recurrent Synapses (%) <input id="lesion" type="number" min="0" max="90" value="35" style="width:60px"></label>
  <button onclick="runProbe()">Execute Live Causal Intervention</button>
</div>
<div class="cols">
  <div class="card"><h4><span class="badge-live">ACTUAL RUNTIME TELEMETRY</span> Live Tensor & Causal Ablation Measurements</h4><pre id="liveOut">Running...</pre></div>
  <div class="card"><h4><span class="badge-diag">EXPLANATORY TOPOLOGY DIAGRAM</span> Active Flagship Architecture Graph</h4><pre id="diagOut">Loading...</pre></div>
</div>
<script>
async function runProbe() {
  const r = await fetch('/api/intervene', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      disable_fast_memory: document.getElementById('disMem').checked,
      disable_graft: document.getElementById('disGraft').checked,
      lesion_hidden_fraction: parseFloat(document.getElementById('lesion').value) / 100.0
    })
  });
  const d = await r.json();
  document.getElementById('liveOut').textContent = JSON.stringify(d.actual_runtime_telemetry, null, 2);
  document.getElementById('diagOut').textContent = JSON.stringify(d.explanatory_topology_summary, null, 2);
}
runProbe();
</script></body></html>
"""


def create_studio_app() -> Any:
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse

    app = FastAPI(title="PROMETHEUS Connectome Studio")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return STUDIO_HTML

    @app.post("/api/intervene")
    def intervene(req: dict[str, Any]) -> dict[str, Any]:
        return execute_causal_intervention(
            disable_experts=req.get("disable_experts"),
            disable_fast_memory=bool(req.get("disable_fast_memory", False)),
            disable_graft=bool(req.get("disable_graft", False)),
            lesion_hidden_fraction=float(req.get("lesion_hidden_fraction", 0.0)),
        )

    return app


def run_connectome_studio_demo() -> dict[str, Any]:
    res = execute_causal_intervention(disable_fast_memory=True, lesion_hidden_fraction=0.40)
    out_p = REPO_ROOT / "research" / "evidence" / "app_connectome_studio_verification.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="PROMETHEUS Connectome Studio")
    parser.add_argument("--headless-demo", action="store_true")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8774)
    args = parser.parse_args()
    if args.serve:
        import uvicorn
        uvicorn.run(create_studio_app(), host="127.0.0.1", port=args.port)
    else:
        print(json.dumps(run_connectome_studio_demo(), indent=2))


if __name__ == "__main__":
    main()
