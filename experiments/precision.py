from contextlib import nullcontext

import torch


def train_autocast(device, precision):
    if precision == "fp32":
        return nullcontext()
    if precision == "fp16":
        if device.type != "cuda":
            raise RuntimeError("fp16 training requires a CUDA GPU")
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    if precision != "bf16":
        raise ValueError("precision must be 'fp32', 'fp16', or 'bf16'")
    if device.type != "cuda" or not torch.cuda.is_bf16_supported(
        including_emulation=False
    ):
        raise RuntimeError(
            "bf16 training requires a CUDA GPU with native BF16 support"
        )
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
