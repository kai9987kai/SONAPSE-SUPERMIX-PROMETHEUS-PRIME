"""Computationally Bounded Cross-Entropy Method (CEM) & Lookahead Planner (Section 5.5)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from prometheus.world_model import EnsembleWorldModel


class BoundedLookaheadPlanner:
    """Bounded CEM / rollouts over discrete action sequences with strict compute caps."""

    def __init__(
        self,
        world_model: EnsembleWorldModel,
        num_actions: int = 4,
        horizon: int = 3,
        num_candidates: int = 12,
        num_iterations: int = 2,
        elite_frac: float = 0.25,
        uncertainty_penalty: float = 0.35,
    ) -> None:
        self.world_model = world_model
        self.num_actions = num_actions
        self.horizon = min(max(1, horizon), 4)
        self.num_candidates = min(max(4, num_candidates), 24)
        self.num_iterations = min(max(1, num_iterations), 3)
        self.elite_k = max(2, int(round(self.num_candidates * elite_frac)))
        self.uncertainty_penalty = uncertainty_penalty

    @torch.no_grad()
    def plan(
        self,
        h_start: torch.Tensor,
        prior_logits: torch.Tensor | None = None,
        value_head: nn.Module | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Plan best first action for batch `h_start` [B, D] under strict rollout budget."""
        B, D = h_start.shape
        K = self.num_candidates
        H = self.horizon
        device = h_start.device

        if prior_logits is not None:
            init_probs = F.softmax(prior_logits, dim=-1).unsqueeze(1).expand(B, H, self.num_actions).clone()
        else:
            init_probs = torch.full((B, H, self.num_actions), 1.0 / self.num_actions, device=device)

        probs = init_probs
        best_return = torch.full((B,), -1e9, device=device)
        best_first_action = torch.zeros(B, dtype=torch.long, device=device)

        for _it in range(self.num_iterations):
            # Sample K candidate sequences per batch item: [B, K, H]
            flat_p = probs.reshape(B * H, self.num_actions)
            sampled = torch.multinomial(flat_p, num_samples=K, replacement=True)  # [B*H, K]
            seqs = sampled.view(B, H, K).permute(0, 2, 1).contiguous()            # [B, K, H]

            h_cur = h_start.unsqueeze(1).expand(B, K, D).reshape(B * K, D)
            cum_return = torch.zeros(B * K, device=device)
            discount = 1.0
            for t in range(H):
                a_t = seqs[:, :, t].reshape(B * K)
                pred = self.world_model.predict(h_cur, a_t)
                step_score = (
                    pred["expected_reward"]
                    + 0.5 * pred["completion_prob"]
                    - self.uncertainty_penalty * pred["uncertainty"]
                )
                cum_return = cum_return + discount * step_score
                h_cur = pred["next_state"]
                discount *= 0.92

            if value_head is not None:
                cum_return = cum_return + discount * value_head(h_cur).squeeze(-1)

            returns = cum_return.view(B, K)
            elite_vals, elite_idx = torch.topk(returns, k=self.elite_k, dim=-1)
            improved = elite_vals[:, 0] > best_return
            first_elite_a = seqs.gather(1, elite_idx[:, :1].unsqueeze(-1).expand(B, 1, H))[:, 0, 0]
            best_first_action = torch.where(improved, first_elite_a, best_first_action)
            best_return = torch.maximum(best_return, elite_vals[:, 0])

            # Refit categorical distribution toward elite action sequences
            elite_seqs = seqs.gather(1, elite_idx.unsqueeze(-1).expand(B, self.elite_k, H))
            oh = F.one_hot(elite_seqs, num_classes=self.num_actions).float().mean(dim=1)
            probs = (0.3 * probs + 0.7 * oh).clamp_min(1e-3)
            probs = probs / probs.sum(dim=-1, keepdim=True)

        return best_first_action, {"planned_expected_return": best_return, "action_distribution": probs[:, 0, :]}
