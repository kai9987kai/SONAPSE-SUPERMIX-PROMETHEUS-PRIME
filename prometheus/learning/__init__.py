"""Experimental learning mechanisms, Q-Labs Dust, counterfactual credit, and continual protection."""
from .mechanisms import (
    ContinualProtectionController,
    EchoStateReservoirClassifier,
    ForwardOnlyMLP,
    counterfactual_credit_loss,
    feedback_alignment_step,
    forward_forward_step,
    parameter_es_step,
    qlabs_dust_step,
    three_factor_oja_hebbian_step,
)

__all__ = [
    "ForwardOnlyMLP",
    "qlabs_dust_step",
    "feedback_alignment_step",
    "forward_forward_step",
    "three_factor_oja_hebbian_step",
    "parameter_es_step",
    "EchoStateReservoirClassifier",
    "counterfactual_credit_loss",
    "ContinualProtectionController",
]
