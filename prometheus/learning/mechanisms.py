"""Experimental Local, Backprop-Free, Counterfactual & Continual Learning Lab
(Sections 7.1–7.5, 8.3).

All backprop-free algorithms operate inside `@torch.no_grad()` so gradient usage is
explicitly zero and verifiable.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ForwardOnlyMLP(nn.Module):
    """Two-layer MLP exposing clean layer inputs/outputs and non-differentiable
    activation modes (`relu`, `step`, `quant4`) for Q-Labs Dust & local learning assays.
    """

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, activation: str = "relu") -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.activation = activation

    def _act(self, u: torch.Tensor) -> torch.Tensor:
        if self.activation == "relu":
            return F.relu(u)
        if self.activation == "step":
            return (u > 0.0).float()
        if self.activation == "quant4":
            return torch.clamp(torch.round(u * 2.0) / 2.0, -1.5, 1.5)
        return torch.tanh(u)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self._act(self.fc1(x)))


@torch.no_grad()
def qlabs_dust_step(
    model: ForwardOnlyMLP,
    x: torch.Tensor,
    y: torch.Tensor,
    velocities: dict[str, torch.Tensor],
    k_draws: int = 16,
    sigma_hidden: float = 0.20,
    sigma_head: float = 0.05,
    lr: float = 0.05,
    momentum: float = 0.95,
    orthogonal_draws: bool = False,
) -> float:
    """Verified reduced-scale implementation of Q Labs *Dust* (2026, qlabs-eng/dust, MIT).

    Strictly forward-only (`@torch.no_grad()`):
    - Clean forward caches layer inputs `x` and `h1`.
    - Adds one-sided Gaussian (or Hadamard/QR orthogonal) noise `sigma * a` to each linear
      site's output across `k_draws` chunked evaluations at fixed theta.
    - Computes per-example reward `R_k = l_clean - l_k`, chunk-mean baseline
      `c_k = R_k - mean_j R_j`, local error `g_hat = -(1/(K*sigma)) sum_k c_k a_k`,
      and local outer-product gradient `G = X^T g_hat / B`.
    """
    B = x.shape[0]
    u1_clean = model.fc1(x)
    h1_clean = model._act(u1_clean)
    logits_clean = model.fc2(h1_clean)
    loss_clean = F.cross_entropy(logits_clean, y, reduction="none")  # [B]

    def _draw_noise(k: int, b_sz: int, dim: int) -> torch.Tensor:
        raw = torch.randn(k, b_sz, dim, device=x.device, dtype=x.dtype)
        if orthogonal_draws and k <= dim:
            # Orthogonalize across draws per batch item to reduce estimator variance
            perm = raw.permute(1, 2, 0)  # [B, D, K]
            q, _ = torch.linalg.qr(perm, mode="reduced")
            return (q * (dim**0.5)).permute(2, 0, 1).contiguous()
        return raw

    # Site 1: hidden layer fc1 output perturbation
    a1 = _draw_noise(k_draws, B, u1_clean.shape[-1])
    u1_pert = u1_clean.unsqueeze(0) + sigma_hidden * a1             # [K, B, H]
    h1_pert = model._act(u1_pert)
    logits_p1 = model.fc2(h1_pert.reshape(k_draws * B, -1))
    loss_p1 = F.cross_entropy(logits_p1, y.repeat(k_draws), reduction="none").view(k_draws, B)
    r1 = loss_clean.unsqueeze(0) - loss_p1
    c1 = r1 - r1.mean(dim=0, keepdim=True)
    ghat1 = -(1.0 / (k_draws * sigma_hidden)) * torch.einsum("kb,kbh->bh", c1, a1)
    grad_w1 = (ghat1.t() @ x) / float(B)
    grad_b1 = ghat1.mean(dim=0)

    # Site 2: readout layer fc2 output perturbation
    a2 = _draw_noise(k_draws, B, logits_clean.shape[-1])
    logits_p2 = logits_clean.unsqueeze(0) + sigma_head * a2         # [K, B, C]
    loss_p2 = F.cross_entropy(logits_p2.reshape(k_draws * B, -1), y.repeat(k_draws), reduction="none").view(k_draws, B)
    r2 = loss_clean.unsqueeze(0) - loss_p2
    c2 = r2 - r2.mean(dim=0, keepdim=True)
    ghat2 = -(1.0 / (k_draws * sigma_head)) * torch.einsum("kb,kbc->bc", c2, a2)
    grad_w2 = (ghat2.t() @ h1_clean) / float(B)
    grad_b2 = ghat2.mean(dim=0)

    # Single-theta simultaneous SGD+momentum update
    for name, param, grad in [
        ("fc1.w", model.fc1.weight, grad_w1),
        ("fc1.b", model.fc1.bias, grad_b1),
        ("fc2.w", model.fc2.weight, grad_w2),
        ("fc2.b", model.fc2.bias, grad_b2),
    ]:
        v = velocities.setdefault(name, torch.zeros_like(param))
        v.mul_(momentum).add_(grad)
        param.sub_(lr * v)

    return float(loss_clean.mean().item())


@torch.no_grad()
def feedback_alignment_step(
    model: ForwardOnlyMLP,
    x: torch.Tensor,
    y: torch.Tensor,
    b_rand: torch.Tensor,
    lr: float = 0.05,
) -> float:
    """Lillicrap et al. (2016) Random Feedback Alignment (zero weight transport, no autograd)."""
    B = x.shape[0]
    u1 = model.fc1(x)
    h1 = F.relu(u1)
    logits = model.fc2(h1)
    probs = F.softmax(logits, dim=-1)
    onehot = F.one_hot(y, num_classes=logits.shape[-1]).float()
    loss = float(F.cross_entropy(logits, y).item())

    e2 = (probs - onehot) / float(B)             # [B, C]
    gw2 = e2.t() @ h1
    gb2 = e2.sum(dim=0)
    # Fixed random feedback matrix B_rand [C, H] instead of W2^T
    dh1 = (e2 @ b_rand) * (u1 > 0.0).float()
    gw1 = dh1.t() @ x
    gb1 = dh1.sum(dim=0)

    model.fc1.weight.sub_(lr * gw1)
    model.fc1.bias.sub_(lr * gb1)
    model.fc2.weight.sub_(lr * gw2)
    model.fc2.bias.sub_(lr * gb2)
    return loss


@torch.no_grad()
def forward_forward_step(
    w1: torch.Tensor,
    b1: torch.Tensor,
    readout_w: torch.Tensor,
    readout_b: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    num_classes: int,
    threshold: float = 2.0,
    lr: float = 0.05,
) -> float:
    """Hinton (2022) Forward-Forward local goodness update + local linear probe."""
    B = x.shape[0]
    y_pos = F.one_hot(y, num_classes=num_classes).float()
    y_neg_idx = (y + torch.randint(1, num_classes, (B,), device=x.device)) % num_classes
    y_neg = F.one_hot(y_neg_idx, num_classes=num_classes).float()

    x_pos = torch.cat([x, y_pos], dim=-1)
    x_neg = torch.cat([x, y_neg], dim=-1)

    h_pos = F.relu(x_pos @ w1.t() + b1)
    h_neg = F.relu(x_neg @ w1.t() + b1)

    g_pos = h_pos.pow(2).mean(dim=-1, keepdim=True)
    g_neg = h_neg.pow(2).mean(dim=-1, keepdim=True)
    p_pos = torch.sigmoid(g_pos - threshold)
    p_neg = torch.sigmoid(g_neg - threshold)

    # Local derivative of goodness wrt pre-activation
    d_pos = -(1.0 - p_pos) * (2.0 / h_pos.shape[-1]) * h_pos
    d_neg = p_neg * (2.0 / h_neg.shape[-1]) * h_neg
    gw1 = (d_pos.t() @ x_pos + d_neg.t() @ x_neg) / float(B)
    gb1 = (d_pos + d_neg).mean(dim=0)
    w1.sub_(lr * gw1)
    b1.sub_(lr * gb1)

    # Label-neutral representation for fast local readout evaluation
    y_neutral = torch.full((B, num_classes), 1.0 / num_classes, device=x.device)
    h_neu = F.normalize(F.relu(torch.cat([x, y_neutral], dim=-1) @ w1.t() + b1), dim=-1)
    logits = h_neu @ readout_w.t() + readout_b
    probs = F.softmax(logits, dim=-1)
    err = (probs - y_pos) / float(B)
    readout_w.sub_(lr * (err.t() @ h_neu))
    readout_b.sub_(lr * err.sum(dim=0))
    return float(F.cross_entropy(logits, y).item())


@torch.no_grad()
def three_factor_oja_hebbian_step(
    model: ForwardOnlyMLP,
    x: torch.Tensor,
    y: torch.Tensor,
    eligibility: torch.Tensor,
    lr_hebb: float = 0.01,
    lr_head: float = 0.05,
) -> float:
    """Three-factor reward-modulated Oja/Hebbian hidden plasticity + local delta readout."""
    B = x.shape[0]
    h1 = torch.tanh(model.fc1(x))
    logits = model.fc2(h1)
    probs = F.softmax(logits, dim=-1)
    onehot = F.one_hot(y, num_classes=logits.shape[-1]).float()
    loss = float(F.cross_entropy(logits, y).item())

    # Reward modulation: +1 for correct prediction minus expected accuracy baseline
    preds = torch.argmax(probs, dim=-1)
    r = (preds == y).float()
    mod = (r - r.mean()).unsqueeze(-1)  # [B, 1]

    # Oja-stabilised Hebbian trace: y * x - y^2 * w
    hebb = ((mod * h1).t() @ x) / float(B) - 0.1 * (h1.pow(2).mean(dim=0).unsqueeze(1) * model.fc1.weight)
    eligibility.mul_(0.85).add_(0.15 * hebb)
    model.fc1.weight.add_(lr_hebb * eligibility)

    # Local delta rule on readout layer
    err = (probs - onehot) / float(B)
    model.fc2.weight.sub_(lr_head * (err.t() @ h1))
    model.fc2.bias.sub_(lr_head * err.sum(dim=0))
    return loss


@torch.no_grad()
def parameter_es_step(
    model: ForwardOnlyMLP,
    x: torch.Tensor,
    y: torch.Tensor,
    n_pairs: int = 8,
    sigma: float = 0.03,
    lr: float = 0.03,
) -> float:
    """Antithetic parameter-space Evolution Strategies baseline."""
    params = list(model.parameters())
    base_loss = float(F.cross_entropy(model(x), y).item())
    grads = [torch.zeros_like(p) for p in params]
    for _ in range(n_pairs):
        eps = [torch.randn_like(p) for p in params]
        for p, e in zip(params, eps):
            p.add_(sigma * e)
        l_pos = float(F.cross_entropy(model(x), y).item())
        for p, e in zip(params, eps):
            p.sub_(2.0 * sigma * e)
        l_neg = float(F.cross_entropy(model(x), y).item())
        for p, e in zip(params, eps):
            p.add_(sigma * e)
        coeff = (l_pos - l_neg) / (2.0 * sigma * n_pairs)
        for g, e in zip(grads, eps):
            g.add_(coeff * e)
    for p, g in zip(params, grads):
        p.sub_(lr * g)
    return base_loss


class EchoStateReservoirClassifier:
    """Fixed recurrent reservoir computing baseline with closed-form ridge readout."""

    def __init__(self, in_dim: int, reservoir_dim: int = 128, spectral_radius: float = 0.9, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        self.w_in = (rng.standard_normal((reservoir_dim, in_dim)) * 0.35).astype(np.float32)
        w_rec = rng.standard_normal((reservoir_dim, reservoir_dim)).astype(np.float32)
        mask = (rng.random(w_rec.shape) < 0.20).astype(np.float32)
        w_rec *= mask
        eigs = np.linalg.eigvals(w_rec)
        max_eig = max(float(np.max(np.abs(eigs))), 1e-6)
        self.w_rec = (w_rec * (spectral_radius / max_eig)).astype(np.float32)
        self.w_out: np.ndarray | None = None

    def states(self, x: np.ndarray, steps: int = 3) -> np.ndarray:
        B = x.shape[0]
        h = np.zeros((B, self.w_rec.shape[0]), dtype=np.float32)
        drive = x @ self.w_in.T
        for _ in range(steps):
            h = np.tanh(drive + h @ self.w_rec.T)
        return np.concatenate([h, np.ones((B, 1), dtype=np.float32)], axis=1)

    def fit(self, x: np.ndarray, y: np.ndarray, num_classes: int, ridge: float = 1.0) -> None:
        H = self.states(x)
        Y = np.eye(num_classes, dtype=np.float32)[y]
        A = H.T @ H + ridge * np.eye(H.shape[1], dtype=np.float32)
        self.w_out = np.linalg.solve(A, H.T @ Y).astype(np.float32)

    def predict(self, x: np.ndarray) -> np.ndarray:
        assert self.w_out is not None
        logits = self.states(x) @ self.w_out
        return np.argmax(logits, axis=-1)


def counterfactual_credit_loss(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    margin: float = 0.75,
) -> torch.Tensor:
    """Section 8.3: Counterfactual Neural Credit Assignment loss.

    When minimal-change counterfactual inputs `(a, b)` flip the causal outcome (`y_a != y_b`),
    concentrates representation shift onto a sparse subset of causal latent units (`L1/L2`
    ratio) and enforces logit separation across the causal flip while discouraging
    spurious representation drift when `y_a == y_b`.
    """
    sup = 0.5 * (F.cross_entropy(logits_a, y_a) + F.cross_entropy(logits_b, y_b))
    dz = z_a - z_b
    dist = torch.norm(dz, p=2, dim=-1)
    flipped = (y_a != y_b).float()
    same = 1.0 - flipped

    # Margin separation on flipped counterfactuals; invariance on non-flipped pairs
    sep_loss = (flipped * F.relu(margin - dist) + same * dist.pow(2)).mean()
    # Sparse causal factor concentration: L1 / (L2 + eps) encourages localized causal axes
    l1 = dz.abs().mean(dim=-1)
    sparsity = (flipped * (l1 / (dist + 1e-5))).mean()
    return sup + 0.35 * sep_loss + 0.05 * sparsity


class ContinualProtectionController:
    """Section 7.5: SONAPSE importance-weighted parameter anchoring + prioritized
    experience replay + transactional rollback on harmful regression.
    """

    def __init__(self, max_replay_per_task: int = 96) -> None:
        self.max_replay_per_task = max_replay_per_task
        self.importance: dict[str, torch.Tensor] = {}
        self.anchor_params: dict[str, torch.Tensor] = {}
        self.replay_buffers: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._rollback_snapshot: dict[str, torch.Tensor] | None = None

    def snapshot_for_rollback(self, model: nn.Module) -> None:
        self._rollback_snapshot = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def rollback(self, model: nn.Module) -> bool:
        if self._rollback_snapshot is None:
            return False
        model.load_state_dict(copy.deepcopy(self._rollback_snapshot))
        return True

    def consolidate_task(
        self,
        model: nn.Module,
        task_name: str,
        x_train: np.ndarray,
        y_train: np.ndarray,
        forward_fn: Any,
    ) -> None:
        """Estimate Fisher/gradient-squared parameter importance and store prioritized replay."""
        model.eval()
        xb = torch.from_numpy(x_train[: min(128, len(x_train))]).float()
        yb = torch.from_numpy(y_train[: min(128, len(y_train))]).long()
        model.zero_grad()
        logits = forward_fn(xb)
        loss = F.cross_entropy(logits, yb)
        loss.backward()

        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    imp = p.grad.detach().pow(2)
                    if name in self.importance:
                        self.importance[name] = 0.5 * self.importance[name] + 0.5 * imp
                    else:
                        self.importance[name] = imp.clone()
                    self.anchor_params[name] = p.detach().clone()

            # Prioritized replay selection by per-sample prediction loss (NEUROGRAFT Campaign III Rank #6)
            all_x = torch.from_numpy(x_train).float()
            all_y = torch.from_numpy(y_train).long()
            per_loss = F.cross_entropy(forward_fn(all_x), all_y, reduction="none").cpu().numpy()
            k = min(self.max_replay_per_task, len(x_train))
            top_idx = np.argsort(-per_loss)[:k]
            self.replay_buffers[task_name] = (
                x_train[top_idx].copy(),
                y_train[top_idx].copy(),
                per_loss[top_idx].copy(),
            )

    def penalty(self, model: nn.Module, strength: float = 25.0) -> torch.Tensor:
        if not self.importance:
            return torch.tensor(0.0)
        reg = torch.tensor(0.0)
        for name, p in model.named_parameters():
            if name in self.importance:
                reg = reg + (self.importance[name].to(p.device) * (p - self.anchor_params[name].to(p.device)).pow(2)).sum()
        return 0.5 * strength * reg

    def sample_replay(self, batch_per_task: int, rng: np.random.Generator) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        batches: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for tname, (rx, ry, rprio) in self.replay_buffers.items():
            probs = (rprio + 0.05) / float(np.sum(rprio + 0.05))
            k = min(batch_per_task, len(rx))
            idx = rng.choice(len(rx), size=k, replace=False, p=probs)
            batches[tname] = (torch.from_numpy(rx[idx]).float(), torch.from_numpy(ry[idx]).long())
        return batches
