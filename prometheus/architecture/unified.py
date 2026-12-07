"""Unified PROMETHEUS PRIME Recurrent Workspace & Evidence-Guided Controller
(Sections 5, 5.4, 8.1, 8.7).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from prometheus.connectome import AdaptiveConnectomeCore
from prometheus.experts import SparseSpecialistMixture
from prometheus.grafting import FunctionPreservingRecurrentGraft
from prometheus.memory import GatedDeltaFastWeightMemory
from prometheus.modalities import MultimodalWorkspaceEncoder
from prometheus.world_model import EnsembleWorldModel


@dataclass
class PrometheusConfig:
    latent_dim: int = 64
    hidden_dim: int = 64
    expert_bottleneck: int = 32
    top_k_experts: int = 2
    # Feature flags (all experimental extensions default to False until evidence-gated!)
    connectome_mode: str = "gru"          # "gru" | "connectome"
    use_sparse_tether_experts: bool = False
    use_fast_weight_memory: bool = False
    use_neural_grafts: bool = False
    use_adaptive_halting: bool = False
    use_hierarchical_timescales: bool = False
    max_ponder_steps: int = 3
    halt_entropy_threshold: float = 0.75
    task_heads: dict[str, int] = field(default_factory=lambda: {"gridworld": 4})


class PrometheusPrimeModel(nn.Module):
    """Modular multi-task recurrent intelligence core implementing:
        z_t = ModalityEncoder(x_t)
        h_t = AdaptiveConnectome(h_{t-1}, z_t, episodic_memory, neuromod_state)
        expert_outputs = SparseExperts(h_t)
        prediction = WorldModel(h_t, candidate_action)
        decision = VerifierAndController(expert_outputs, prediction, uncertainty)
    """

    def __init__(
        self,
        cfg: PrometheusConfig,
        adjacency_mask: np.ndarray | None = None,
        graft_pico_path: str | Path | None = None,
        graft_ablation_mode: str = "intact",
    ) -> None:
        super().__init__()
        self.cfg = cfg
        D = cfg.latent_dim
        H = cfg.hidden_dim

        self.encoder = MultimodalWorkspaceEncoder(latent_dim=D)
        self.connectome = AdaptiveConnectomeCore(
            latent_dim=D,
            hidden_dim=H,
            mode=cfg.connectome_mode,
            adjacency_mask=adjacency_mask,
        )
        self.latent_to_hidden = nn.Linear(D, H) if D != H else nn.Identity()

        self.fast_memory = GatedDeltaFastWeightMemory(dim=H) if cfg.use_fast_weight_memory else None
        self.experts = (
            SparseSpecialistMixture(
                hidden_dim=H,
                bottleneck_dim=cfg.expert_bottleneck,
                top_k=cfg.top_k_experts,
            )
            if cfg.use_sparse_tether_experts
            else None
        )
        self.graft = (
            FunctionPreservingRecurrentGraft(
                pico_path=graft_pico_path,
                host_hidden_dim=H,
                ablation_mode=graft_ablation_mode,
            )
            if (cfg.use_neural_grafts and graft_pico_path is not None)
            else None
        )

        # Intermediate-timescale skill adapter (Section 8.7 hierarchical timescales)
        if cfg.use_hierarchical_timescales:
            self.intermediate_down = nn.Linear(H, 16, bias=False)
            self.intermediate_up = nn.Linear(16, H, bias=False)
            nn.init.zeros_(self.intermediate_up.weight)
        else:
            self.intermediate_down = None
            self.intermediate_up = None

        self.ponder_proj = nn.Linear(H, D)
        self.world_model = EnsembleWorldModel(state_dim=H, num_actions=4, ensemble_size=3)
        self.neuromod_gate = nn.Linear(H, H)
        self.heads = nn.ModuleDict({
            tname: nn.Linear(H, out_d) for tname, out_d in cfg.task_heads.items()
        })

    def parameter_accounting(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        inactive_experts = 0
        if self.experts is not None:
            inactive_experts = self.experts.total_parameters() - self.experts.active_parameters_per_step()
        return {
            "total_parameters": int(total),
            "active_parameters_per_step": int(total - inactive_experts),
        }

    def init_runtime_state(self, batch_size: int, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        state: dict[str, torch.Tensor] = {
            "h": torch.zeros(batch_size, self.cfg.hidden_dim, dtype=torch.float32, device=device),
        }
        if self.fast_memory is not None:
            state["fast_S"] = self.fast_memory.init_state(batch_size, device=device)
        if self.graft is not None:
            state["graft_h"] = self.graft.init_state(batch_size, device=device)
        return state

    def forward_step(
        self,
        x: torch.Tensor,
        task_name: str,
        modality: str = "structured_numeric",
        state: dict[str, torch.Tensor] | None = None,
        episodic_context: torch.Tensor | None = None,
        corrupt_experts: list[int] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        B = x.shape[0]
        if state is None:
            state = self.init_runtime_state(B, device=x.device)

        z_t = self.encoder.encode(x, modality=modality)
        h_cur = state["h"]
        neuromod = self.neuromod_gate(h_cur)

        max_steps = self.cfg.max_ponder_steps if self.cfg.use_adaptive_halting else 1
        ponder_steps_used = 0
        z_drive = z_t
        conn_telemetry: dict[str, Any] = {}
        expert_info: dict[str, Any] = {}
        logits: torch.Tensor | None = None

        for p_step in range(max_steps):
            ponder_steps_used += 1
            h_cur, conn_telemetry = self.connectome(
                h_cur,
                z_drive,
                episodic_ctx=episodic_context,
                neuromod_state=neuromod,
            )

            if self.fast_memory is not None:
                mem_out, state["fast_S"] = self.fast_memory(h_cur, state["fast_S"])
                h_cur = h_cur + 0.5 * mem_out

            if self.intermediate_down is not None and self.intermediate_up is not None:
                h_cur = h_cur + self.intermediate_up(F.gelu(self.intermediate_down(h_cur)))

            if self.experts is not None:
                h_cur, expert_info = self.experts(h_cur, corrupt_expert_indices=corrupt_experts)

            graft_logits = None
            if self.graft is not None and modality == "spatial_obs":
                g_delta, graft_logits, state["graft_h"] = self.graft(x, state["graft_h"])
                h_cur = h_cur + g_delta

            logits = self.heads[task_name](h_cur)
            if graft_logits is not None and task_name == "gridworld" and logits.shape[-1] == graft_logits.shape[-1]:
                logits = logits + 0.35 * graft_logits

            if not self.cfg.use_adaptive_halting or p_step == max_steps - 1:
                break

            probs = F.softmax(logits, dim=-1).clamp_min(1e-7)
            ent = -(probs * probs.log()).sum(dim=-1)
            if float(ent.mean().item()) <= self.cfg.halt_entropy_threshold:
                break
            z_drive = 0.5 * z_t + 0.5 * torch.tanh(self.ponder_proj(h_cur))

        assert logits is not None
        state["h"] = h_cur

        probs_final = F.softmax(logits, dim=-1).clamp_min(1e-7)
        pred_entropy = -(probs_final * probs_final.log()).sum(dim=-1)
        disagreement = expert_info.get("disagreement", torch.zeros(B, device=x.device))
        total_uncertainty = pred_entropy + disagreement

        telemetry = {
            "ponder_steps": ponder_steps_used,
            "entropy_mean": float(pred_entropy.mean().item()),
            "uncertainty_mean": float(total_uncertainty.mean().item()),
            "connectome": {
                k: float(v.detach().cpu().item()) if isinstance(v, torch.Tensor) else v
                for k, v in conn_telemetry.items()
            },
            "expert_disagreement_mean": float(disagreement.mean().item()),
            "active_experts": expert_info.get("active_experts_count", 0),
            "latent_z": z_t,
            "hidden_h": h_cur,
        }
        return logits, state, telemetry


class EvidenceGuidedArchitectureController:
    """Section 8.1: Evidence-guided architecture selection controller informed by
    SONAPSE-central and SUPERMIX-central empirical findings.

    Evaluates candidate mechanisms on validation splits against matched baselines and
    automatically rejects/disables mechanisms that fail statistical, cost, or
    non-regression thresholds.
    """

    CENTRAL_PRIORS: dict[str, dict[str, Any]] = {
        "M01_EGO_TORUS_CONSENSUS": {"prior": "promoted", "min_delta": 0.05, "max_regression": 0.0},
        "M02_ROW_ADAPTIVE_QUANT": {"prior": "promoted", "min_delta": 0.001, "max_regression": 0.01},
        "M03_CONNECTOME_PRIOR": {"prior": "demoted_in_campaign_iii_rcns006", "min_delta": 0.015, "max_regression": 0.005},
        "M04_SPARSE_SPECIALIST_TETHER": {"prior": "promoted_in_campaign_iii_rank1", "min_delta": 0.01, "max_regression": 0.01},
        "M05_FAST_WEIGHT_WORKING_MEMORY": {"prior": "supported_conditional", "min_delta": 0.01, "max_regression": 0.01},
        "M06_PROCRUSTES_NEURAL_GRAFT": {"prior": "supported_zero_shot_and_recurrent", "min_delta": 0.015, "max_regression": 0.01},
        "M07_QLABS_DUST_LOCAL_PLASTICITY": {"prior": "supported_nondiff_only", "min_delta": 0.01, "max_regression": 0.015},
        "M08_COUNTERFACTUAL_CREDIT": {"prior": "novel_hypothesis", "min_delta": 0.01, "max_regression": 0.01},
        "M09_IMPORTANCE_REPLAY_CONTINUAL": {"prior": "promoted_in_campaign_iii_rank2_and_6", "min_delta": 0.02, "max_regression": 0.01},
        "M10_STRUCTURAL_REGENERATION": {"prior": "experimental", "min_delta": 0.02, "max_regression": 0.01},
    }

    def __init__(self) -> None:
        self.decisions: list[dict[str, Any]] = []

    def evaluate_mechanism(
        self,
        mechanism_id: str,
        baseline_val_scores: list[float],
        candidate_val_scores: list[float],
        max_capability_regression: float = 0.0,
        latency_ratio: float = 1.0,
        byte_ratio: float = 1.0,
        notes: str = "",
    ) -> dict[str, Any]:
        prior_rule = self.CENTRAL_PRIORS.get(
            mechanism_id,
            {"prior": "neutral", "min_delta": 0.01, "max_regression": 0.01},
        )
        b_arr = np.asarray(baseline_val_scores, dtype=np.float64)
        c_arr = np.asarray(candidate_val_scores, dtype=np.float64)
        diffs = c_arr - b_arr
        mean_delta = float(diffs.mean())
        se = float(diffs.std(ddof=1) / np.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
        ci_low = mean_delta - 1.96 * se
        wins = int(np.sum(diffs > 0))

        reasons = []
        if max_capability_regression > prior_rule["max_regression"] + 1e-9:
            verdict = "REJECTED"
            reasons.append(f"capability_regression={max_capability_regression:.4f} > {prior_rule['max_regression']}")
        elif latency_ratio > 3.5:
            verdict = "EXPERIMENTAL_ONLY"
            reasons.append(f"excessive_latency_ratio={latency_ratio:.2f}x")
        elif mean_delta >= prior_rule["min_delta"] and (ci_low >= -0.002 or wins == len(diffs)):
            verdict = "ACCEPTED"
            reasons.append(f"mean_delta={mean_delta:+.4f} meets threshold {prior_rule['min_delta']} ({wins}/{len(diffs)} seeds)")
        elif mean_delta > 0.0:
            verdict = "EXPERIMENTAL_ONLY"
            reasons.append(f"positive_but_subthreshold_or_noisy_delta={mean_delta:+.4f} (ci_low={ci_low:+.4f})")
        else:
            verdict = "REJECTED"
            reasons.append(f"non_positive_validation_delta={mean_delta:+.4f}")

        record = {
            "mechanism_id": mechanism_id,
            "central_prior": prior_rule["prior"],
            "baseline_mean": float(b_arr.mean()),
            "candidate_mean": float(c_arr.mean()),
            "mean_delta": mean_delta,
            "ci95_low": ci_low,
            "seed_wins": f"{wins}/{len(diffs)}",
            "max_capability_regression": max_capability_regression,
            "latency_ratio": round(latency_ratio, 3),
            "byte_ratio": round(byte_ratio, 3),
            "verdict": verdict,
            "enabled_in_flagship_default": verdict == "ACCEPTED",
            "reasons": reasons,
            "notes": notes,
        }
        self.decisions.append(record)
        return record
