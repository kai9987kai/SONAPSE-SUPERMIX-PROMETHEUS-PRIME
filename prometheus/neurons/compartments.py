"""Multi-compartment dendritic & homeostatic computational neurons (Section 5.2).

Implements basal (sensory/recurrent) + apical (episodic/top-down context) dendritic
integration with neuromodulatory gain control, E/I signed synaptic pathways,
eligibility traces, and homeostatic firing-rate regulation.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MultiCompartmentNeuronLayer(nn.Module):
    """Experimental multi-compartment recurrent neuron population.

    Compartments:
    - Basal dendrite: receives feedforward latent input `z_t` and signed recurrent drive.
    - Apical dendrite: receives episodic/working memory context `m_t` multiplicative modulation.
    - Neuromodulator `mod_t`: gates plasticity eligibility and integration time constant.
    - Homeostatic threshold `theta`: tracks target firing rate via slow EMA without unbounded drift.
    """

    def __init__(
        self,
        input_dim: int,
        num_neurons: int,
        context_dim: int,
        adjacency_mask: torch.Tensor | None = None,
        ei_signs: torch.Tensor | None = None,
        target_activity: float = 0.25,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_neurons = num_neurons
        self.context_dim = context_dim
        self.target_activity = target_activity

        self.basal_in = nn.Linear(input_dim, num_neurons)
        self.apical_ctx = nn.Linear(context_dim, num_neurons)
        self.leak_gate = nn.Linear(input_dim + context_dim, num_neurons)
        self.rec_raw = nn.Parameter(torch.randn(num_neurons, num_neurons) * (0.8 / max(1.0, num_neurons**0.5)))

        if adjacency_mask is None:
            mask = torch.ones(num_neurons, num_neurons, dtype=torch.float32)
        else:
            mask = adjacency_mask.float().clone()
        self.register_buffer("adj_mask", mask)

        if ei_signs is None:
            # 80% excitatory (+1), 20% inhibitory (-1) Dale's law columns
            signs = torch.ones(num_neurons, dtype=torch.float32)
            n_inh = max(1, num_neurons // 5)
            signs[-n_inh:] = -1.0
        else:
            signs = ei_signs.float().clone()
        self.register_buffer("ei_signs", signs)
        self.register_buffer("homeostatic_bias", torch.zeros(num_neurons, dtype=torch.float32))
        self.register_buffer("running_rate", torch.full((num_neurons,), target_activity, dtype=torch.float32))
        self.register_buffer("eligibility_trace", torch.zeros(num_neurons, num_neurons, dtype=torch.float32))

    def effective_recurrent_weights(self) -> torch.Tensor:
        """Apply structural sparsity mask and Dale's-law excitatory/inhibitory column signs."""
        mag = torch.abs(self.rec_raw) * self.adj_mask
        return mag * self.ei_signs.unsqueeze(0)

    def forward(
        self,
        h_prev: torch.Tensor,
        z_t: torch.Tensor,
        memory_ctx: torch.Tensor,
        neuromod: torch.Tensor | None = None,
        update_homeostasis: bool = True,
        precomputed_w_rec: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        w_rec = precomputed_w_rec if precomputed_w_rec is not None else self.effective_recurrent_weights()
        basal = self.basal_in(z_t) + h_prev @ w_rec.t()
        apical_gain = 1.0 + 0.5 * torch.tanh(self.apical_ctx(memory_ctx))
        mod_scale = 1.0 if neuromod is None else (0.5 + torch.sigmoid(neuromod))

        pre_soma = basal * apical_gain - self.homeostatic_bias.unsqueeze(0)
        soma_drive = torch.tanh(pre_soma * mod_scale)
        alpha = torch.sigmoid(self.leak_gate(torch.cat([z_t, memory_ctx], dim=-1)))
        h_next = (1.0 - alpha) * h_prev + alpha * soma_drive

        if update_homeostasis and self.training:
            with torch.no_grad():
                act_mag = h_next.detach().abs().mean(dim=0)
                self.running_rate.mul_(0.95).add_(0.05 * act_mag)
                self.homeostatic_bias.add_(0.02 * (self.running_rate - self.target_activity)).clamp_(-1.5, 1.5)
                pre_mean = h_prev.detach().mean(dim=0)
                post_mean = h_next.detach().mean(dim=0)
                self.eligibility_trace.mul_(0.90).add_(0.10 * torch.outer(post_mean, pre_mean) * self.adj_mask)

        telemetry = {
            "local_prediction_error": (soma_drive.detach() - h_prev.detach()).pow(2).mean(),
            "mean_firing_rate": h_next.detach().abs().mean(),
            "active_synapses": self.adj_mask.sum(),
            "ei_balance": (self.ei_signs > 0).float().mean(),
        }
        return h_next, telemetry
