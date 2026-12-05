"""L40S (SM89) persistent CUDA megakernel for the 3.23M looped RoPE byte Transformer."""

from .wrapper import (
    APP_BLOCK_ORDER,
    LoopedRoPEL40SFunction,
    LoopedRoPEL40SModule,
    choose_wave_size,
    enable_l40s_megakernel,
    extract_model_tensors,
    load_extension,
    megakernel_loss_and_grads,
    reference_wave_forward_backward,
    validate_model,
)

__all__ = [
    "APP_BLOCK_ORDER",
    "LoopedRoPEL40SFunction",
    "LoopedRoPEL40SModule",
    "choose_wave_size",
    "enable_l40s_megakernel",
    "extract_model_tensors",
    "load_extension",
    "megakernel_loss_and_grads",
    "reference_wave_forward_backward",
    "validate_model",
]
