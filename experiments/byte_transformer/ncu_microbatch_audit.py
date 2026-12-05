"""Forward/backward one byte-transformer batch a few sequences at a time."""

from collections.abc import Callable

import torch
import torch.nn.functional as F


def micro_forward_backward(
    forward: Callable[[torch.Tensor], torch.Tensor],
    xb: torch.Tensor,
    yb: torch.Tensor,
    microbatch_size: int,
    *,
    zero_grad: Callable[[], None],
    collect_logits: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    valid_targets = (yb != -100).sum()
    logits_cpu = []
    losses = []
    chunks = zip(xb.split(microbatch_size), yb.split(microbatch_size), strict=True)
    for index, (inputs, targets) in enumerate(chunks):
        with torch.autocast(xb.device.type, dtype=torch.bfloat16):
            logits = forward(inputs)
            summed_loss = F.cross_entropy(
                logits.float().flatten(0, 1), targets.flatten(), ignore_index=-100, reduction="sum"
            )
            # Use the full batch's denominator even when a piece contains padding.
            loss = summed_loss / valid_targets
        if index == 0:
            zero_grad()
        loss.backward()
        losses.append(loss.detach())
        if collect_logits:
            logits_cpu.append(logits.detach().cpu())
        del logits, summed_loss, loss
    return torch.cat(logits_cpu) if collect_logits else None, torch.stack(losses).sum()
