"""Predictive World Model & Bounded Functional Imagination (Sections 5.5 & 8.8).

Compares deterministic recurrent predictors, residual latent dynamics, and a
lightweight M=3 probabilistic ensemble predicting next latent observation,
expected reward, task completion, epistemic uncertainty, and counterfactual deltas.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TransitionHead(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, residual: bool = True) -> None:
        super().__init__()
        self.residual = residual
        in_d = state_dim + action_dim
        self.net = nn.Sequential(
            nn.Linear(in_d, state_dim * 2),
            nn.GELU(),
            nn.Linear(state_dim * 2, state_dim + 2),  # next_state (D) + reward (1) + done_logit (1)
        )
        self.state_dim = state_dim

    def forward(self, h: torch.Tensor, a_onehot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.net(torch.cat([h, a_onehot], dim=-1))
        delta = out[..., : self.state_dim]
        next_h = (h + delta) if self.residual else delta
        reward = out[..., self.state_dim]
        done_logit = out[..., self.state_dim + 1]
        return next_h, reward, done_logit


class EnsembleWorldModel(nn.Module):
    """Lightweight probabilistic ensemble world model with epistemic uncertainty."""

    def __init__(
        self,
        state_dim: int = 64,
        num_actions: int = 4,
        ensemble_size: int = 3,
        mode: str = "ensemble",
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.mode = mode
        m = ensemble_size if mode == "ensemble" else 1
        residual = mode != "direct_recurrent"
        self.heads = nn.ModuleList([TransitionHead(state_dim, num_actions, residual=residual) for _ in range(m)])

    def _action_vec(self, actions: torch.Tensor) -> torch.Tensor:
        if actions.dim() == 1 or actions.shape[-1] != self.num_actions:
            return F.one_hot(actions.long(), num_classes=self.num_actions).float()
        return actions.float()

    def predict(self, h: torch.Tensor, candidate_action: torch.Tensor) -> dict[str, torch.Tensor]:
        a_vec = self._action_vec(candidate_action)
        next_states = []
        rewards = []
        dones = []
        for head in self.heads:
            nh, rw, dn = head(h, a_vec)
            next_states.append(nh)
            rewards.append(rw)
            dones.append(torch.sigmoid(dn))
        st_stack = torch.stack(next_states, dim=0)  # [M, B, D]
        rw_stack = torch.stack(rewards, dim=0)      # [M, B]
        dn_stack = torch.stack(dones, dim=0)        # [M, B]

        mean_next = st_stack.mean(dim=0)
        if st_stack.shape[0] > 1:
            epistemic_unc = st_stack.var(dim=0, unbiased=False).mean(dim=-1) + rw_stack.var(dim=0, unbiased=False)
        else:
            epistemic_unc = torch.zeros(h.shape[0], device=h.device, dtype=h.dtype)

        return {
            "next_state": mean_next,
            "expected_reward": rw_stack.mean(dim=0),
            "completion_prob": dn_stack.mean(dim=0),
            "uncertainty": epistemic_unc,
        }

    def counterfactual_outcomes(self, h: torch.Tensor) -> dict[int, dict[str, torch.Tensor]]:
        """Predict parallel counterfactual consequences for every discrete action."""
        B = h.shape[0]
        outcomes: dict[int, dict[str, torch.Tensor]] = {}
        for a in range(self.num_actions):
            act_t = torch.full((B,), a, dtype=torch.long, device=h.device)
            outcomes[a] = self.predict(h, act_t)
        return outcomes

    def loss(
        self,
        h_t: torch.Tensor,
        a_t: torch.Tensor,
        h_next_true: torch.Tensor,
        reward_true: torch.Tensor,
        done_true: torch.Tensor,
    ) -> torch.Tensor:
        a_vec = self._action_vec(a_t)
        total = torch.tensor(0.0, device=h_t.device)
        for head in self.heads:
            nh, rw, dn = head(h_t, a_vec)
            l_s = F.mse_loss(nh, h_next_true.detach())
            l_r = F.mse_loss(rw, reward_true.float())
            l_d = F.binary_cross_entropy_with_logits(dn, done_true.float())
            total = total + (l_s + 0.5 * l_r + 0.25 * l_d)
        return total / len(self.heads)

    @torch.no_grad()
    def imagine_trajectories(
        self,
        start_states: torch.Tensor,
        policy_head: nn.Module,
        horizon: int = 3,
        max_uncertainty: float = 0.35,
    ) -> list[dict[str, np.ndarray]]:
        """Section 8.8: Generate bounded imagined rollouts strictly from training states,
        retaining only well-calibrated low-uncertainty transitions for rehearsal.
        """
        horizon = min(max(1, int(horizon)), 5)
        h = start_states.detach().clone()
        accepted: list[dict[str, np.ndarray]] = []
        for _step in range(horizon):
            logits = policy_head(h)
            probs = F.softmax(logits, dim=-1)
            actions = torch.argmax(probs, dim=-1)
            pred = self.predict(h, actions)
            keep = (pred["uncertainty"] <= max_uncertainty).cpu().numpy()
            h_np = h.cpu().numpy()
            nh_np = pred["next_state"].cpu().numpy()
            rw_np = pred["expected_reward"].cpu().numpy()
            act_np = actions.cpu().numpy()
            for i in range(len(h_np)):
                if bool(keep[i]):
                    accepted.append({
                        "state": h_np[i],
                        "action": int(act_np[i]),
                        "next_state": nh_np[i],
                        "reward": float(rw_np[i]),
                    })
            h = pred["next_state"]
        return accepted
