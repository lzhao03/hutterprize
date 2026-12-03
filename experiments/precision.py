from contextlib import nullcontext

import torch


def train_autocast(device, precision):
    if precision == "fp32":
        return nullcontext()
    if precision != "bf16":
        raise ValueError("precision must be 'fp32' or 'bf16'")
    if device.type != "cuda" or not torch.cuda.is_bf16_supported(
        including_emulation=False
    ):
        raise RuntimeError(
            "bf16 training requires a CUDA GPU with native BF16 support"
        )
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
