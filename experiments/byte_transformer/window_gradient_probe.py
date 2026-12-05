"""Track individual training windows at frozen model snapshots."""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn


class WindowGradientProbe:
    """Write FP32 loss and unclipped gradient metrics for a fixed window panel."""

    def __init__(
        self,
        path: Path,
        model: nn.Module,
        x: Tensor,
        y: Tensor,
        *,
        window_count: int,
        corpus_offset: int,
        seed: int = 123,
    ) -> None:
        if x.ndim != 2 or x.shape != y.shape or x.device != y.device or not x.shape[1]:
            raise ValueError("expected aligned input and target windows on one device")
        complete = y.ne(-100).all(dim=1).nonzero(as_tuple=True)[0].cpu().numpy()
        if not 1 <= window_count <= len(complete):
            raise ValueError(f"window_count must be between 1 and {len(complete)}")
        self.window_ids: list[int] = np.sort(
            np.random.default_rng(seed).choice(complete, size=window_count, replace=False)
        ).tolist()

        named = [(name, parameter) for name, parameter in model.named_parameters()
                 if parameter.requires_grad]
        if not named or any(p.dtype != torch.float32 or p.device != x.device for _, p in named):
            raise ValueError("expected FP32 trainable parameters on the window device")
        self._params = tuple(parameter for _, parameter in named)
        self._groups: dict[str, list[slice]] = {}
        offset = 0
        for name, parameter in named:
            group = "embedding" if name == "emb.weight" else ".".join(name.split(".")[:2])
            end = offset + parameter.numel()
            self._groups.setdefault(group, []).append(slice(offset, end))
            offset = end
        self._gradient_size = offset

        self._model = model
        self._x, self._y = x[self.window_ids], y[self.window_ids]
        self._path = path
        self._path.touch(exist_ok=False)
        self._corpus_offset = corpus_offset
        self._initial: Tensor | None = None
        self._previous: Tensor | None = None

    def measure(self, *, epoch: int, step: int) -> None:
        """Differentiate one window at a time and retain two direction snapshots."""
        initial, previous = self._initial, self._previous
        current = previous
        if current is None or current is initial:
            current = torch.empty((len(self.window_ids), self._gradient_size),
                                  dtype=torch.float32, device=self._x.device)

        values = []
        modes = [(module, module.training) for module in self._model.modules()]
        self._model.eval()
        try:
            with torch.enable_grad(), torch.autocast(self._x.device.type, enabled=False):
                for index, (x, y) in enumerate(zip(self._x, self._y, strict=True)):
                    loss = F.cross_entropy(self._model(x.unsqueeze(0)).flatten(0, 1), y)
                    gradients = torch.autograd.grad(loss, self._params)
                    flat = torch.cat([gradient.reshape(-1) for gradient in gradients])
                    norm = flat.norm()
                    direction = flat / torch.where(norm.isfinite() & (norm > 0), norm, math.nan)
                    initial_cos = torch.dot(direction, initial[index]).clamp(-1, 1) if initial is not None else norm
                    previous_cos = torch.dot(direction, previous[index]).clamp(-1, 1) if previous is not None else norm
                    group_norms = [torch.stack([flat[span].norm() for span in spans]).norm()
                                   for spans in self._groups.values()]
                    values.append(torch.stack((loss.detach() / math.log(2), norm,
                                               initial_cos, previous_cos, *group_norms)))
                    current[index].copy_(direction)
        finally:
            for module, training in modes:
                module.training = training

        byte_count = self._y.shape[1]
        rows = []
        for index, metrics in zip(self.window_ids, torch.stack(values).cpu().tolist(), strict=True):
            bpb, grad_l2, initial_cos, previous_cos, *group_norms = [
                value if math.isfinite(value) else None for value in metrics
            ]
            rows.append(json.dumps(dict(
                epoch=epoch, step=step, window_index=index,
                byte_offset=self._corpus_offset + index * byte_count, byte_count=byte_count,
                bpb=bpb, grad_l2=grad_l2,
                grad_l2_by_group=dict(zip(self._groups, group_norms, strict=True)),
                cosine_to_initial=(1.0 if grad_l2 else None) if initial is None else initial_cos,
                cosine_to_previous=None if previous is None else previous_cos,
            ), allow_nan=False, separators=(",", ":")))
        with self._path.open("a", encoding="utf-8") as output:
            output.write("\n".join(rows) + "\n")
        if initial is None:
            self._initial = current
        self._previous = current
