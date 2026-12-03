"""Shared optimizer construction and metadata helpers for byte-level trainers."""

import torch

from .anvil2 import DECAY_REFERENCE_LR, Anvil2


def optimizer_details(optimizer_name):
    if optimizer_name == "anvil2-only":
        return {
            "rule": "portable strict matrix-only ANVIL II",
            "upstream": "https://github.com/KellerJordan/modded-nanogpt/blob/4f5270e5753b432a10d012bef3b2c4ca2d933707/train_gpt.py",
            "warmup_steps": 240,
            "engage_step_zero_based": 514,
            "cooldown_steps_before_local_end": 50,
            "flat_lr": 3e-4,
            "fast_beta_when_engaged": 0.85,
            "fast_blend_when_engaged": 0.4385,
            "slow_rail_lerp": 0.02,
            "lane_energy_lerp": 0.1,
            "neural_update_scale": "0.2*sqrt(max(shape))",
            "weight_decay": 0.01,
            "weight_decay_rule": "eta_squared",
            "weight_decay_reference_lr": DECAY_REFERENCE_LR,
            "weight_decay_formula": "shrink = lr * weight_decay * (lr / 3e-4)",
            "weight_decay_gate": "slow rail sign",
            "precision": "fp32 weights/state; bf16 spectral maps",
            "shape_batching": "same-shaped matrices",
            "excluded": "CUDA graph/sharding recipe, per-bank multipliers, weight EMA",
        }
    if optimizer_name == "muon-only":
        return {"adjust_lr_fn": "match_rms_adamw", "weight_decay": 0.01}
    return {}


def optimizer_group_counts(model, optimizer_name):
    parameters = list(model.parameters())
    if optimizer_name == "adamw":
        trainable = parameters
        frozen = []
    elif optimizer_name in ("muon-only", "anvil2-only"):
        trainable = [parameter for parameter in parameters if parameter.ndim == 2]
        frozen = [parameter for parameter in parameters if parameter.ndim != 2]
    else:
        raise ValueError(f"unknown optimizer: {optimizer_name}")
    return {
        "trainable_parameter_tensors": len(trainable),
        "frozen_parameter_tensors": len(frozen),
        "trainable_parameters": sum(parameter.numel() for parameter in trainable),
        "frozen_parameters": sum(parameter.numel() for parameter in frozen),
    }


def matrix_parameters_and_freeze(model):
    matrices = []
    for parameter in model.parameters():
        if parameter.ndim == 2:
            matrices.append(parameter)
        else:
            parameter.requires_grad_(False)
    if not matrices:
        raise ValueError("matrix-only optimizer requires at least one matrix parameter")
    return matrices


def make_optimizer(model, name, *, total_steps=None):
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=3e-4)
    if name == "muon-only":
        return torch.optim.Muon(
            matrix_parameters_and_freeze(model),
            lr=3e-4,
            adjust_lr_fn="match_rms_adamw",
            weight_decay=0.01,
        )
    if name == "anvil2-only":
        if total_steps is None:
            raise ValueError("total_steps is required for anvil2-only")
        return Anvil2(
            matrix_parameters_and_freeze(model),
            total_steps=total_steps,
            lr=3e-4,
            weight_decay=0.01,
        )
    raise ValueError(f"unknown optimizer: {name}")

