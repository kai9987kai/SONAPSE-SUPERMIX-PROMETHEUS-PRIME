"""Extreme Model Distillation, Causal Unit Pruning & QAT Suite (Sections 3.2 & 9).

Implements and compares:
- Behavioral cloning (hard action / target labels)
- Logit distillation (temperature-scaled KL divergence)
- Hidden-state distillation (Procrustes-aligned MSE)
- Trajectory / DAgger distillation (clean teacher targets on student-visited states)
- Causal hidden-unit importance pruning + ridge readout warm-start
- Quantisation-aware training (straight-through estimator for row-scaled INT8/INT4/INT2)
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from environments.gridworld import GridWorld
from prometheus.runtime import export_pico_v1, export_pico_v2


class StraightThroughRowQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, w: torch.Tensor, bits: int, per_matrix: bool) -> torch.Tensor:
        qmax = (1 << (bits - 1)) - 1
        if per_matrix:
            peak = w.detach().abs().max().clamp_min(2.0**-24)
            sc = peak.half().float() / float(qmax)
            q = torch.clamp(torch.round(w / sc), -qmax, qmax)
            return q * sc
        peaks = w.detach().abs().amax(dim=-1, keepdim=True).clamp_min(2.0**-24)
        sc = (peaks / float(qmax)).half().float()
        q = torch.clamp(torch.round(w / sc), -qmax, qmax)
        return q * sc

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        return grad_output, None, None


class CompactGRUPolicy(nn.Module):
    """Exact .pico v1 / PIC2 v2 compatible recurrent GRU student supporting QAT."""

    def __init__(
        self,
        in_dim: int = 55,
        hidden_dim: int = 28,
        out_dim: int = 4,
        qat_bits: int | None = None,
        per_matrix_scale: bool = False,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.qat_bits = qat_bits
        self.per_matrix_scale = per_matrix_scale

        scale_ih = 1.0 / (in_dim**0.5)
        scale_hh = 1.0 / (hidden_dim**0.5)
        self.w_ih = nn.Parameter(torch.empty(3 * hidden_dim, in_dim).uniform_(-scale_ih, scale_ih))
        self.w_hh = nn.Parameter(torch.empty(3 * hidden_dim, hidden_dim).uniform_(-scale_hh, scale_hh))
        self.b_ih = nn.Parameter(torch.zeros(3 * hidden_dim))
        self.b_hh = nn.Parameter(torch.zeros(3 * hidden_dim))
        self.head_w = nn.Parameter(torch.empty(out_dim, hidden_dim).uniform_(-scale_hh, scale_hh))
        self.head_b = nn.Parameter(torch.zeros(out_dim))

    def _qw(self, w: torch.Tensor) -> torch.Tensor:
        if self.qat_bits is None:
            return w
        return StraightThroughRowQuant.apply(w, self.qat_bits, self.per_matrix_scale)

    def forward_step(self, x: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        H = self.hidden_dim
        w_ih = self._qw(self.w_ih)
        w_hh = self._qw(self.w_hh)
        hw = self._qw(self.head_w)
        gi = x @ w_ih.t() + self.b_ih
        gh = h @ w_hh.t() + self.b_hh
        r = torch.sigmoid(gi[:, :H] + gh[:, :H])
        z = torch.sigmoid(gi[:, H : 2 * H] + gh[:, H : 2 * H])
        n = torch.tanh(gi[:, 2 * H :] + r * gh[:, 2 * H :])
        h_next = (1.0 - z) * n + z * h
        logits = h_next @ hw.t() + self.head_b
        return logits, h_next

    def forward_sequence(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run unrolled BPTT over `x_seq` [B, T, D] -> `(logits [B, T, O], h_seq [B, T, H])`."""
        B, T, _ = x_seq.shape
        h = torch.zeros(B, self.hidden_dim, device=x_seq.device, dtype=x_seq.dtype)
        logits_all = []
        states_all = []
        for t in range(T):
            lg, h = self.forward_step(x_seq[:, t, :], h)
            logits_all.append(lg)
            states_all.append(h)
        return torch.stack(logits_all, dim=1), torch.stack(states_all, dim=1)

    def to_numpy_tensors(self) -> dict[str, np.ndarray]:
        return {
            "w_ih": self.w_ih.detach().cpu().numpy().astype(np.float32),
            "w_hh": self.w_hh.detach().cpu().numpy().astype(np.float32),
            "b_ih": self.b_ih.detach().cpu().numpy().astype(np.float32)[None, :],
            "b_hh": self.b_hh.detach().cpu().numpy().astype(np.float32)[None, :],
            "head_w": self.head_w.detach().cpu().numpy().astype(np.float32),
            "head_b": self.head_b.detach().cpu().numpy().astype(np.float32)[None, :],
        }

    def export_v1(
        self,
        path: str | None = None,
        weight_dtype: str = "i4",
        bias_dtype: str = "f16",
        per_matrix_scale: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> bytes:
        cfg = {"kind": "gru", "in_dim": self.in_dim, "hidden": self.hidden_dim}
        dtypes = {
            "w_ih": weight_dtype,
            "w_hh": weight_dtype,
            "b_ih": bias_dtype,
            "b_hh": bias_dtype,
            "head_w": weight_dtype,
            "head_b": bias_dtype,
        }
        return export_pico_v1(path, cfg, self.to_numpy_tensors(), dtypes=dtypes, per_matrix_scale=per_matrix_scale, meta=meta)

    def export_v2(self, path: str | None = None, weight_bits: int = 4, bias_bits: int = 16) -> bytes:
        return export_pico_v2(path, self.in_dim, self.hidden_dim, self.out_dim, self.to_numpy_tensors(), weight_bits=weight_bits, bias_bits=bias_bits)


def collect_teacher_trajectories(
    teacher_agent: Any,
    seeds: list[int] | range,
    seq_len: int = 40,
    student_rollout_agent: Any | None = None,
    noise_p: float = 0.0,
) -> dict[str, np.ndarray]:
    """Collect trajectory rollouts `[N, T, 55]` labelled by the clean teacher (supporting DAgger)."""
    envs = [GridWorld(int(s), noise=noise_p) for s in seeds]
    clean_shadows = [GridWorld(int(s), noise=0.0) for s in seeds]
    B = len(envs)
    teacher_agent.reset(B)
    if student_rollout_agent is not None:
        student_rollout_agent.reset(B)

    obs_buf = np.zeros((B, seq_len, 55), dtype=np.float32)
    t_logits_buf = np.zeros((B, seq_len, 4), dtype=np.float32)
    t_h_buf = np.zeros((B, seq_len, teacher_agent.h.shape[1]), dtype=np.float32)
    t_act_buf = np.zeros((B, seq_len), dtype=np.int64)

    for t in range(seq_len):
        noisy_obs = np.stack([e.obs() for e in envs])
        clean_obs = np.stack([ce.obs() for ce in clean_shadows])
        t_acts, t_logits = teacher_agent.step(clean_obs, return_logits=True)
        obs_buf[:, t, :] = noisy_obs
        t_logits_buf[:, t, :] = t_logits
        t_h_buf[:, t, :] = teacher_agent.h.copy()
        t_act_buf[:, t] = t_acts

        exec_acts = student_rollout_agent.step(noisy_obs) if student_rollout_agent is not None else t_acts
        for e, ce, a in zip(envs, clean_shadows, exec_acts):
            if not e.done:
                e.step(int(a))
                ce.step(int(a))

    return {
        "obs": obs_buf,
        "teacher_logits": t_logits_buf,
        "teacher_hidden": t_h_buf,
        "teacher_actions": t_act_buf,
    }


def causal_prune_teacher_to_student(
    teacher_tensors: dict[str, np.ndarray],
    target_hidden: int,
    calib_hidden: np.ndarray,
    calib_logits: np.ndarray,
) -> CompactGRUPolicy:
    """Rank teacher GRU hidden units by readout causal salience `||head_w[:, j]||_2 * std(h_j)`
    and initialise a pruned `CompactGRUPolicy` with ridge-refitted readout weights.
    """
    H_full = teacher_tensors["head_w"].shape[1]
    hw = teacher_tensors["head_w"]
    h_flat = calib_hidden.reshape(-1, H_full)
    l_flat = calib_logits.reshape(-1, hw.shape[0])
    salience = np.linalg.norm(hw, axis=0) * np.maximum(np.std(h_flat, axis=0), 1e-6)
    keep = np.sort(np.argsort(-salience)[:target_hidden])

    def _slice_3gate(mat: np.ndarray) -> np.ndarray:
        r = mat[:H_full][keep]
        z = mat[H_full : 2 * H_full][keep]
        n = mat[2 * H_full :][keep]
        return np.concatenate([r, z, n], axis=0)

    student = CompactGRUPolicy(
        in_dim=teacher_tensors["w_ih"].shape[1],
        hidden_dim=target_hidden,
        out_dim=hw.shape[0],
    )
    with torch.no_grad():
        student.w_ih.copy_(torch.from_numpy(_slice_3gate(teacher_tensors["w_ih"])))
        student.w_hh.copy_(torch.from_numpy(_slice_3gate(teacher_tensors["w_hh"])[:, keep]))
        student.b_ih.copy_(torch.from_numpy(_slice_3gate(teacher_tensors["b_ih"][0])))
        student.b_hh.copy_(torch.from_numpy(_slice_3gate(teacher_tensors["b_hh"][0])))

        # Ridge refit readout on kept hidden units
        hk = np.concatenate([h_flat[:, keep], np.ones((h_flat.shape[0], 1), dtype=np.float32)], axis=1)
        reg = 1e-2 * np.eye(target_hidden + 1, dtype=np.float32)
        w_ridge = np.linalg.solve(hk.T @ hk + reg, hk.T @ l_flat)  # [K+1, O]
        student.head_w.copy_(torch.from_numpy(w_ridge[:-1].T))
        student.head_b.copy_(torch.from_numpy(w_ridge[-1]))
    return student


def distillation_step_loss(
    student_logits: torch.Tensor,
    student_hidden: torch.Tensor,
    teacher_logits: torch.Tensor,
    teacher_hidden_proj: torch.Tensor | None,
    teacher_actions: torch.Tensor,
    mode: str = "logit_plus_hidden",
    temperature: float = 2.0,
) -> torch.Tensor:
    """Unified distillation objective supporting BC, logit KD, hidden KD, and hybrid KD."""
    C = student_logits.shape[-1]
    s_flat = student_logits.reshape(-1, C)
    t_flat = teacher_logits.reshape(-1, C)
    a_flat = teacher_actions.reshape(-1)

    bc_loss = F.cross_entropy(s_flat, a_flat)
    if mode == "behavioral_cloning":
        return bc_loss

    log_ps = F.log_softmax(s_flat / temperature, dim=-1)
    pt = F.softmax(t_flat / temperature, dim=-1)
    kd_loss = F.kl_div(log_ps, pt, reduction="batchmean") * (temperature**2)
    if mode == "logit_kd":
        return 0.8 * kd_loss + 0.2 * bc_loss

    if teacher_hidden_proj is not None:
        h_loss = F.mse_loss(
            F.normalize(student_hidden, dim=-1),
            F.normalize(teacher_hidden_proj, dim=-1),
        )
    else:
        h_loss = torch.tensor(0.0, device=student_logits.device)

    if mode == "hidden_kd":
        return 0.5 * kd_loss + 0.3 * h_loss + 0.2 * bc_loss
    return 0.75 * kd_loss + 0.15 * h_loss + 0.10 * bc_loss
