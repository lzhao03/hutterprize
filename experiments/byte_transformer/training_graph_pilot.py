"""Capture and check the full forward/loss/backward of the fixed-size training batch."""

import math
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from .model import ByteTransformer
from .ncu_traffic_audit import restore, snapshot, tensor_error

Batch = tuple[Tensor, Tensor]
Replay = Callable[[Tensor, Tensor], tuple[Tensor, Tensor]]


def checked_training_graph(
    model: ByteTransformer, optimizer: torch.optim.Optimizer, forward: Callable[[Tensor], Tensor],
    batch_data: Callable[[int], Batch], checkpoint: dict[str, Any],
) -> tuple[Replay, list[dict[str, Any]]]:
    def forward_backward(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward(x)
            loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), ignore_index=-100)
        loss.backward()
        return logits.detach(), loss.detach()

    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if len(parameters) != 17:
        raise ValueError("Expected all 17 trainable matrices")
    references = []
    states = [checkpoint]
    restore(model, optimizer, checkpoint)
    # Step 522 uses the weights actually produced by the uncaptured step 521.
    for update in (521, 522):
        x, y = batch_data(update)
        optimizer.zero_grad(set_to_none=True)
        logits, loss = forward_backward(x, y)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        references.append((logits.cpu(), loss.item(), norm.item(),
                           {name: p.grad.detach().cpu() for name, p in parameters.items()}))
        if update == 521:
            optimizer.step()
            states.append(snapshot(model, optimizer))

    restore(model, optimizer, checkpoint)
    x, y = batch_data(521)
    static_x, static_y = x.clone(), y.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            forward_backward(static_x, static_y)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    optimizer.zero_grad(set_to_none=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        static_logits, static_loss = forward_backward(static_x, static_y)

    def replay(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        static_x.copy_(x)
        static_y.copy_(y)
        graph.replay()
        return static_logits, static_loss

    results = []
    grad_addresses = {name: p.grad.data_ptr() for name, p in parameters.items()}
    for update, state, reference in zip((521, 522), states, references, strict=True):
        restore(model, optimizer, state)
        x, y = batch_data(update)
        # Every output gradient must be overwritten, including after clipping
        # mutated the gradient buffers on a prior replay.
        for name, p in parameters.items():
            if p.grad.data_ptr() != grad_addresses[name]:
                raise RuntimeError(f"Graph gradient buffer for {name} moved")
            p.grad.fill_(float("nan"))
        logits, loss = replay(x, y)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.).item()
        ref_logits, ref_loss, ref_norm, ref_grads = reference
        grads = {name: tensor_error(p.grad, ref_grads[name]) for name, p in parameters.items()}
        logits_error = tensor_error(logits, ref_logits)
        loss_value = loss.item()
        norm_error = abs(norm - ref_norm) / max(ref_norm, 1e-12)
        valid = (math.isfinite(norm) and norm_error < 0.02 and abs(loss_value - ref_loss) < 1e-5
                 and logits_error["relative_l2"] is not None and logits_error["relative_l2"] < 1e-4
                 and all(e["relative_l2"] is not None and e["relative_l2"] < 0.03 for e in grads.values()))
        results.append({
            "update": update, "reference_loss_nats": ref_loss, "replay_loss_nats": loss_value,
            "reference_unclipped_norm": ref_norm, "replay_unclipped_norm": norm, "logits": logits_error,
            "clipped_gradients": grads, "poisoned_buffers_overwritten": all(math.isfinite(e["max_abs"]) for e in grads.values()),
            "passed": valid,
        })
    restore(model, optimizer, checkpoint)
    return replay, results
