"""Sample tensor distributions and optimizer updates outside the compiled model."""

import json
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn


_STAT_FIELDS = ("nonzero_count", "finite_count", "mean", "std", "l2", "mean_abs", "max_abs")
_TRANSFER_ROWS = 16
_Stat = int | float | None


@dataclass(frozen=True)
class _ParameterGroup:
    names: tuple[str, ...]
    parameters: tuple[nn.Parameter, ...]
    size: int

    def weights(self) -> Tensor:
        return torch.stack([parameter.detach().reshape(-1) for parameter in self.parameters])


@dataclass(frozen=True)
class _GroupSnapshot:
    weights: Tensor
    gradients: Tensor
    has_gradient: tuple[bool, ...]


_Snapshot = tuple[_GroupSnapshot, ...]


@dataclass(frozen=True)
class _Sample:
    step: int
    epoch: int
    batch_rows: int
    lr: float
    values: Tensor
    has_gradient: tuple[bool, ...]


def _measure(rows: Tensor) -> Tensor:
    if rows.dtype in (torch.float16, torch.bfloat16):
        rows = rows.float()
    std, mean = torch.std_mean(rows, dim=1, correction=0)
    magnitude = rows.abs()
    return torch.stack(
        (
            rows.count_nonzero(dim=1),
            rows.isfinite().sum(dim=1),
            mean.double(),
            std,
            torch.linalg.vector_norm(rows, dim=1),
            magnitude.mean(dim=1),
            magnitude.amax(dim=1),
        ),
        dim=1,
    )


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _read_stats(values: Iterator[float], size: int) -> dict[str, _Stat]:
    stats: dict[str, _Stat] = {
        "count": size,
        "nonzero_count": int(next(values)),
        "finite_count": int(next(values)),
    }
    stats.update((field, _finite(next(values))) for field in _STAT_FIELDS[2:])
    l2 = stats["l2"]
    stats["rms"] = l2 / math.sqrt(size) if l2 is not None else None
    return stats


class TrainingTensorStats:
    """Write JSONL diagnostics for the trainable tensors on one device."""

    def __init__(
        self,
        path: Path,
        named_parameters: Iterable[tuple[str, nn.Parameter]],
        *,
        max_grad_norm: float = 1.0,
    ) -> None:
        groups: dict[tuple[int, torch.dtype], list[tuple[str, nn.Parameter]]] = {}
        for name, parameter in named_parameters:
            if parameter.requires_grad and parameter.numel():
                groups.setdefault((parameter.numel(), parameter.dtype), []).append((name, parameter))
        self._groups = tuple(
            _ParameterGroup(tuple(name for name, _ in members),
                            tuple(parameter for _, parameter in members), size)
            for (size, _), members in groups.items()
        )
        self._path = path
        self._path.touch(exist_ok=False)
        self._max_grad_norm = max_grad_norm
        self._pending: list[_Sample] = []
        self.samples = 0

    @torch.no_grad()
    def capture(self) -> _Snapshot:
        """Copy weights and reduce raw gradients before the optimizer mutates them."""
        snapshots = []
        for group in self._groups:
            weights = group.weights()
            gradients = tuple(parameter.grad for parameter in group.parameters)
            rows = torch.stack([
                gradient.reshape(-1) if gradient is not None else torch.zeros_like(weight)
                for gradient, weight in zip(gradients, weights, strict=True)
            ])
            snapshots.append(_GroupSnapshot(
                weights, _measure(rows), tuple(gradient is not None for gradient in gradients)
            ))
        return tuple(snapshots)

    @torch.no_grad()
    def record(
        self,
        snapshot: _Snapshot,
        *,
        step: int,
        epoch: int,
        batch_rows: int,
        lr: float,
        loss: Tensor,
        grad_norm: Tensor,
    ) -> None:
        """Collect post-step deltas and queue packed scalars for host transfer."""
        grad_norm = grad_norm.detach().to(loss.device)
        clip_scale = (self._max_grad_norm / (grad_norm + 1e-6)).clamp(max=1)
        packed = [torch.stack((loss.detach() / math.log(2), grad_norm, clip_scale))]
        has_gradient = []
        for group, previous in zip(self._groups, snapshot, strict=True):
            weights = previous.weights
            current = group.weights()
            if current.dtype in (torch.float16, torch.bfloat16):
                weights, current = weights.float(), current.float()
            weight_stats, update_stats = _measure(
                torch.cat((weights, current - weights))
            ).chunk(2)
            packed.append(torch.stack((weight_stats, previous.gradients, update_stats), dim=1).flatten())
            has_gradient.extend(previous.has_gradient)
        self._pending.append(_Sample(
            step, epoch, batch_rows, lr, torch.cat(packed), tuple(has_gradient)
        ))
        self.samples += 1
        if len(self._pending) == _TRANSFER_ROWS:
            self.flush()

    def flush(self) -> None:
        """Transfer buffered samples once and append them to the run artifact."""
        if not self._pending:
            return
        rows = torch.stack([sample.values for sample in self._pending]).cpu().tolist()
        with self._path.open("a", encoding="utf-8") as output:
            for sample, row in zip(self._pending, rows, strict=True):
                values = iter(row)
                batch_bpb, grad_norm, clip_scale = (_finite(next(values)) for _ in range(3))
                has_gradient = iter(sample.has_gradient)
                parameters: dict[str, dict[str, _Stat | dict[str, _Stat]]] = {}
                for group in self._groups:
                    for name in group.names:
                        weight = _read_stats(values, group.size)
                        gradient = _read_stats(values, group.size)
                        update = _read_stats(values, group.size)
                        weight_l2, update_l2 = weight["l2"], update["l2"]
                        relative_update = (
                            _finite(update_l2 / weight_l2) if weight_l2 and update_l2 is not None else None
                        )
                        parameters[name] = {
                            "weight_before": weight,
                            "grad_before_clip": gradient if next(has_gradient) else None,
                            "update": update,
                            "relative_update_l2": relative_update,
                        }
                record = dict(
                    step=sample.step, epoch=sample.epoch, batch_rows=sample.batch_rows,
                    lr=_finite(sample.lr), batch_bpb=batch_bpb, grad_norm_before_clip=grad_norm,
                    clip_scale=clip_scale, parameters=parameters,
                )
                output.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
        self._pending.clear()
