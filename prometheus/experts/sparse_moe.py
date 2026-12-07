"""SUPERMIX Sparse Specialist Mixture & Tether Reliability Verifier (Section 5.3 & 8.6).

Implements:
- 10 named specialist modules (language, math, semantic_memory, vision, audio,
  spatial, temporal, world_modelling, planning, code) with dormant-expert gating.
- Top-k learned routing vs fixed domain routing vs dense mixture comparisons.
- Separate active vs total parameter accounting.
- Supermix-Tether reliability weighting, multi-teacher disagreement calibration,
  and selective abstention / uncertainty reporting.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

SPECIALIST_NAMES = (
    "language",
    "mathematical_reasoning",
    "semantic_memory",
    "visual_perception",
    "audio_perception",
    "spatial_reasoning",
    "temporal_forecasting",
    "world_modelling",
    "planning",
    "code_understanding",
)


class SpecialistModule(nn.Module):
    def __init__(self, hidden_dim: int, bottleneck_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, bottleneck_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(bottleneck_dim, hidden_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(h)))


class SparseSpecialistMixture(nn.Module):
    """Top-k sparse mixture of 10 specialist modules with dormant-expert support
    and Tether-inspired reliability & disagreement verification.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        bottleneck_dim: int = 32,
        top_k: int = 2,
        routing_mode: str = "topk",
        initial_active_experts: int = 6,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.bottleneck_dim = bottleneck_dim
        self.num_experts = len(SPECIALIST_NAMES)
        self.top_k = min(top_k, self.num_experts)
        self.routing_mode = routing_mode

        self.experts = nn.ModuleList([
            SpecialistModule(hidden_dim, bottleneck_dim) for _ in range(self.num_experts)
        ])
        self.router = nn.Linear(hidden_dim, self.num_experts)
        # Tether reliability log-weights per specialist (learned or calibrated on validation)
        self.reliability_logits = nn.Parameter(torch.zeros(self.num_experts))

        active_mask = torch.zeros(self.num_experts, dtype=torch.bool)
        active_mask[: max(self.top_k, min(initial_active_experts, self.num_experts))] = True
        self.register_buffer("active_expert_mask", active_mask)

    def recruit_dormant_expert(self, expert_idx: int | None = None) -> int:
        """Activate a dormant specialist module when novel task uncertainty demands capacity."""
        dormant = (~self.active_expert_mask).nonzero(as_tuple=False).view(-1)
        if dormant.numel() == 0:
            return -1
        chosen = int(dormant[0].item()) if expert_idx is None else int(expert_idx)
        self.active_expert_mask[chosen] = True
        return chosen

    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def active_parameters_per_step(self) -> int:
        per_exp = sum(p.numel() for p in self.experts[0].parameters())
        router_p = sum(p.numel() for p in self.router.parameters()) + self.reliability_logits.numel()
        if self.routing_mode == "dense":
            k_eff = int(self.active_expert_mask.sum().item())
        else:
            k_eff = min(self.top_k, int(self.active_expert_mask.sum().item()))
        return router_p + k_eff * per_exp

    def forward(
        self,
        h: torch.Tensor,
        fixed_expert_idx: int | None = None,
        corrupt_expert_indices: list[int] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        B = h.shape[0]
        raw_scores = self.router(h)
        tether_rel = torch.sigmoid(self.reliability_logits)
        # Mask out dormant specialists
        masked_scores = raw_scores.masked_fill(~self.active_expert_mask.unsqueeze(0), -1e9)
        weighted_scores = masked_scores + torch.log(tether_rel.clamp_min(1e-4)).unsqueeze(0)

        if self.routing_mode == "fixed" and fixed_expert_idx is not None:
            weights = F.one_hot(
                torch.full((B,), int(fixed_expert_idx), dtype=torch.long, device=h.device),
                num_classes=self.num_experts,
            ).float()
            selected_indices = torch.full((B, 1), int(fixed_expert_idx), dtype=torch.long, device=h.device)
        elif self.routing_mode == "dense":
            weights = F.softmax(weighted_scores, dim=-1)
            selected_indices = torch.arange(self.num_experts, device=h.device).unsqueeze(0).expand(B, -1)
        else:
            k_eff = min(self.top_k, int(self.active_expert_mask.sum().item()))
            top_vals, selected_indices = torch.topk(weighted_scores, k=k_eff, dim=-1)
            top_w = F.softmax(top_vals, dim=-1)
            weights = torch.zeros(B, self.num_experts, device=h.device, dtype=h.dtype)
            weights.scatter_(1, selected_indices, top_w)

        # Evaluate only experts with non-zero batch weight for true sparse execution
        expert_outs = torch.zeros(B, self.num_experts, self.hidden_dim, device=h.device, dtype=h.dtype)
        used_mask = (weights.sum(dim=0) > 0)
        for e_idx in range(self.num_experts):
            if bool(used_mask[e_idx]):
                out_e = self.experts[e_idx](h)
                if corrupt_expert_indices and e_idx in corrupt_expert_indices:
                    out_e = -2.5 * out_e + torch.randn_like(out_e) * 1.5
                expert_outs[:, e_idx, :] = out_e

        # Pairwise disagreement among active top-k experts (Tether uncertainty signal)
        combined = torch.einsum("be,bed->bd", weights, expert_outs)
        diffs = (expert_outs - combined.unsqueeze(1)).pow(2).mean(dim=-1)
        disagreement = (weights * diffs).sum(dim=-1)

        # Load-balancing entropy diagnostic
        mean_usage = weights.mean(dim=0).clamp_min(1e-8)
        routing_entropy = -(mean_usage * mean_usage.log()).sum()

        info = {
            "routing_weights": weights,
            "selected_indices": selected_indices,
            "disagreement": disagreement,
            "routing_entropy": routing_entropy,
            "reliability": tether_rel,
            "active_experts_count": int(self.active_expert_mask.sum().item()),
        }
        return h + combined, info


class MultiTeacherDisagreementAggregator:
    """Section 8.6 Multi-teacher disagreement learning & verifier-weighted target synthesis.

    Instead of blindly averaging conflicting teacher logits, weights teachers by
    domain-calibrated reliability, flags high-JS-divergence disagreement examples
    for targeted ground-truth replay, and falls back to verified ground truth when
    teacher disagreement exceeds threshold.
    """

    def __init__(self, num_teachers: int, disagree_threshold: float = 0.22) -> None:
        self.num_teachers = num_teachers
        self.disagree_threshold = disagree_threshold
        self.domain_reliability: dict[str, np.ndarray] = {}

    def calibrate_domain(self, domain: str, teacher_probs_list: list[Any], gold_labels: Any) -> None:
        import numpy as np
        gold = np.asarray(gold_labels, dtype=np.int64)
        accs = []
        for probs in teacher_probs_list:
            p = np.asarray(probs, dtype=np.float64)
            acc = float(np.mean(np.argmax(p, axis=-1) == gold))
            accs.append(max(0.05, acc))
        arr = np.asarray(accs, dtype=np.float64)
        # Sharpened reliability weights
        w = np.exp(3.0 * arr)
        self.domain_reliability[domain] = (w / w.sum()).astype(np.float32)

    def combine(
        self,
        domain: str,
        teacher_probs_list: list[torch.Tensor],
        ground_truth_onehot: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (calibrated_target_probs, per_sample_disagreement_js)."""
        K = len(teacher_probs_list)
        stacked = torch.stack(teacher_probs_list, dim=1)  # [B, K, C]
        if domain in self.domain_reliability:
            w = torch.tensor(self.domain_reliability[domain], device=stacked.device, dtype=stacked.dtype)
        else:
            w = torch.full((K,), 1.0 / K, device=stacked.device, dtype=stacked.dtype)
        w_prob = torch.einsum("k,bkc->bc", w, stacked).clamp_min(1e-7)
        w_prob = w_prob / w_prob.sum(dim=-1, keepdim=True)

        # Jensen-Shannon disagreement across teachers
        mean_p = stacked.mean(dim=1).clamp_min(1e-7)
        ent_mean = -(mean_p * mean_p.log()).sum(dim=-1)
        ent_each = -(stacked.clamp_min(1e-7) * stacked.clamp_min(1e-7).log()).sum(dim=-1).mean(dim=1)
        js_div = (ent_mean - ent_each).clamp_min(0.0)

        if ground_truth_onehot is not None:
            high_dis = (js_div > self.disagree_threshold).float().unsqueeze(-1)
            # When teachers strongly disagree, anchor target toward verified ground truth
            target = (1.0 - 0.7 * high_dis) * w_prob + (0.7 * high_dis) * ground_truth_onehot
        else:
            target = w_prob
        return target, js_div
