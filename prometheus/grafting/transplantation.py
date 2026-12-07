"""Model Consolidation, Function-Preserving Neural Grafting & Lineage Registry (Section 6).

Supports:
- Frozen donor recurrent & specialist feature grafts (e.g., ASCENT Core28 .pico
  recurrent policy & Supermix Math Equation Micro V1 checkpoint) projected via
  Orthogonal Procrustes or zero-initialised function-preserving residual adapters.
- Never averages unrelated tensors merely because dimensions match.
- Matched `no_graft` and `shuffled_graft` ablation modes.
- Machine-readable checkpoint lineage graph tracking donor SHA-256 and contribution.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from prometheus.modalities import fit_orthogonal_procrustes
from prometheus.runtime import load_pico_any


class FunctionPreservingRecurrentGraft(nn.Module):
    """Transplants a verified upstream .pico GRU donor (e.g., ASCENT Core28, 7,256 params)
    into the PROMETHEUS shared workspace via an adapter whose output projection is
    zero-initialised (function-preserving at t=0) or Procrustes-aligned.
    """

    def __init__(
        self,
        pico_path: str | Path,
        host_hidden_dim: int = 64,
        ablation_mode: str = "intact",  # "intact" | "no_graft" | "shuffled_graft"
        freeze_donor: bool = True,
        seed: int = 7,
    ) -> None:
        super().__init__()
        self.pico_path = Path(pico_path)
        raw_bytes = self.pico_path.read_bytes()
        self.donor_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        self.donor_bytes = len(raw_bytes)
        hdr, tensors = load_pico_any(raw_bytes, verify=True)
        cfg = hdr["model"]
        self.donor_in_dim = int(cfg["in_dim"])
        self.donor_hidden_dim = int(cfg["hidden"])
        self.donor_out_dim = int(tensors["head_w"].shape[0])
        self.ablation_mode = ablation_mode

        if ablation_mode == "shuffled_graft":
            rng = np.random.default_rng(seed)
            tensors = {
                k: rng.permutation(v.ravel()).reshape(v.shape).astype(np.float32)
                for k, v in tensors.items()
            }

        self.w_ih = nn.Parameter(torch.from_numpy(tensors["w_ih"]), requires_grad=not freeze_donor)
        self.w_hh = nn.Parameter(torch.from_numpy(tensors["w_hh"]), requires_grad=not freeze_donor)
        self.b_ih = nn.Parameter(torch.from_numpy(tensors["b_ih"][0]), requires_grad=not freeze_donor)
        self.b_hh = nn.Parameter(torch.from_numpy(tensors["b_hh"][0]), requires_grad=not freeze_donor)
        self.donor_head_w = nn.Parameter(torch.from_numpy(tensors["head_w"]), requires_grad=not freeze_donor)
        self.donor_head_b = nn.Parameter(torch.from_numpy(tensors["head_b"][0]), requires_grad=not freeze_donor)

        # Adapter into host latent space: zero-initialised residual gate guarantees function preservation at graft point
        self.to_host = nn.Linear(self.donor_hidden_dim, host_hidden_dim)
        self.graft_gate = nn.Parameter(torch.tensor(0.0))

    def align_with_procrustes(self, donor_states: np.ndarray, host_states: np.ndarray) -> None:
        R, _mu_a, _mu_b = fit_orthogonal_procrustes(donor_states, host_states)
        with torch.no_grad():
            self.to_host.weight.copy_(torch.from_numpy(R.T))
            self.to_host.bias.zero_()
            self.graft_gate.fill_(0.5)

    def init_state(self, batch_size: int, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.zeros(batch_size, self.donor_hidden_dim, dtype=torch.float32, device=device)

    def forward(
        self,
        obs_55: torch.Tensor,
        h_donor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.ablation_mode == "no_graft":
            zero_host = torch.zeros(obs_55.shape[0], self.to_host.out_features, device=obs_55.device)
            zero_logits = torch.zeros(obs_55.shape[0], self.donor_out_dim, device=obs_55.device)
            return zero_host, zero_logits, h_donor

        H = self.donor_hidden_dim
        x = obs_55[..., : self.donor_in_dim]
        if x.shape[-1] < self.donor_in_dim:
            x = torch.nn.functional.pad(x, (0, self.donor_in_dim - x.shape[-1]))
        gi = x @ self.w_ih.t() + self.b_ih
        gh = h_donor @ self.w_hh.t() + self.b_hh
        r = torch.sigmoid(gi[:, :H] + gh[:, :H])
        z = torch.sigmoid(gi[:, H : 2 * H] + gh[:, H : 2 * H])
        n = torch.tanh(gi[:, 2 * H :] + r * gh[:, 2 * H :])
        h_next = (1.0 - z) * n + z * h_donor
        donor_logits = h_next @ self.donor_head_w.t() + self.donor_head_b
        host_delta = torch.tanh(self.graft_gate) * self.to_host(h_next)
        return host_delta, donor_logits, h_next


def inspect_supermix_torch_checkpoint(pth_path: str | Path) -> dict[str, Any]:
    """Safely inspect an upstream PyTorch checkpoint (`weights_only=True`) for tensor compatibility."""
    p = Path(pth_path)
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    obj = torch.load(p, map_location="cpu", weights_only=True)
    state = obj.get("state_dict", obj.get("model_state_dict", obj)) if isinstance(obj, dict) else {}
    tensors_info = []
    total_params = 0
    if isinstance(state, dict):
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                tensors_info.append({"name": k, "shape": list(v.shape), "dtype": str(v.dtype)})
                total_params += int(v.numel())
    return {
        "path": str(p),
        "bytes": len(raw),
        "sha256": sha,
        "total_parameters": total_params,
        "num_tensors": len(tensors_info),
        "tensors": tensors_info,
    }


def record_lineage_graph(
    out_path: str | Path,
    donors: list[dict[str, Any]],
    produced_checkpoints: list[dict[str, Any]],
) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "donors": donors,
                "produced_checkpoints": produced_checkpoints,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return p
