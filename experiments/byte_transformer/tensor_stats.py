"""Sample tensor distributions and optimizer updates outside the compiled model."""

import json
import math
import os
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn


_COUNT_FIELDS = ("nonzero_count", "finite_count", "positive_count", "negative_count")
_MOMENT_FIELDS = ("mean", "std", "l2", "mean_abs", "min", "max")
_DECAY_FIELDS = ("gated_count", "changed_count", "l2", "gradient_step_l2")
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
    decay_shrink: float | None
    overflow_retries: int | None
    next_loss_scale: float | None


class AnvilUpdateStats:
    """Read the directions and masks passed to the optimizer's weight update."""

    def __init__(self) -> None:
        self.shrink: float | None = None
        self.values: dict[Tensor, Tensor] = {}

    @torch.no_grad()
    def observe(self, parameter: Tensor, direction: Tensor, mask: Tensor, lr: float, shrink: float) -> None:
        if parameter in self.values or (self.shrink is not None and self.shrink != shrink):
            raise RuntimeError("Expected one ANVIL update per tensor and a shared decay coefficient")
        self.shrink = shrink
        weight = parameter.detach()
        decayed = torch.addcmul(weight, weight, mask.to(weight.dtype), value=-shrink)
        self.values[parameter] = torch.stack((
            mask.count_nonzero().double(),
            (decayed != weight).count_nonzero(),
            torch.linalg.vector_norm(decayed - weight),
            torch.linalg.vector_norm(direction) * (lr * 0.2 * math.sqrt(max(parameter.shape))),
        ))


def _measure(rows: Tensor) -> Tensor:
    if rows.dtype in (torch.float16, torch.bfloat16):
        rows = rows.float()
    std, mean = torch.std_mean(rows, dim=1, correction=0)
    magnitude = rows.abs()
    return torch.stack(
        (
            rows.count_nonzero(dim=1),
            rows.isfinite().sum(dim=1),
            (rows > 0).sum(dim=1),
            (rows < 0).sum(dim=1),
            mean.double(),
            std,
            torch.linalg.vector_norm(rows, dim=1),
            magnitude.mean(dim=1),
            rows.amin(dim=1),
            rows.amax(dim=1),
        ),
        dim=1,
    )


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _read_stats(values: Iterator[float], size: int) -> dict[str, _Stat]:
    stats: dict[str, _Stat] = {"count": size}
    counts = {field: int(next(values)) for field in _COUNT_FIELDS}
    stats.update(counts, zero_count=size - counts["nonzero_count"])
    stats.update((field, _finite(next(values))) for field in _MOMENT_FIELDS)
    l2 = stats["l2"]
    stats["rms"] = l2 / math.sqrt(size) if l2 is not None else None
    lo, hi = stats["min"], stats["max"]
    stats["max_abs"] = max(abs(lo), abs(hi)) if lo is not None and hi is not None else None
    return stats


class TrainingTensorStats:
    """Write JSONL diagnostics for the trainable tensors on one device."""

    def __init__(
        self,
        path: Path,
        named_parameters: Iterable[tuple[str, nn.Parameter]],
        *,
        max_grad_norm: float = 1.0,
        resume_step: int | None = None,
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
        self._max_grad_norm = max_grad_norm
        self._pending: list[_Sample] = []
        self.samples = 0
        if resume_step is None:
            self._path.touch(exist_ok=False)
        else:
            self._rewind(resume_step)

    def _rewind(self, checkpoint_step: int) -> None:
        with self._path.open("rb+") as stream:
            last_good_offset = previous_step = 0
            while line := stream.readline():
                try:
                    step = json.loads(line)["step"]
                except json.JSONDecodeError:
                    if stream.read(1):
                        raise
                    break
                if step > checkpoint_step:
                    break
                if step <= previous_step:
                    raise ValueError("Tensor stats steps must increase")
                previous_step, last_good_offset = step, stream.tell()
                self.samples += 1
            stream.truncate(last_good_offset)

    @contextmanager
    def observe_anvil(self, optimizer) -> Iterator[AnvilUpdateStats]:
        """Capture statistics from the same masks used by the real optimizer step."""
        if getattr(optimizer, "_direction_observer", None) is not None:
            raise RuntimeError("ANVIL already has a direction observer")
        update = AnvilUpdateStats()
        optimizer._direction_observer = update.observe
        try:
            yield update
        finally:
            del optimizer._direction_observer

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
        anvil_update: AnvilUpdateStats | None = None,
        overflow_retries: int | None = None,
        next_loss_scale: float | None = None,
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
            values = torch.cat((weight_stats, previous.gradients, update_stats), dim=1)
            if anvil_update is not None and anvil_update.shrink is not None:
                anvil_stats = torch.stack([
                    anvil_update.values[p] if active else values.new_zeros(len(_DECAY_FIELDS))
                    for p, active in zip(group.parameters, previous.has_gradient, strict=True)
                ])
                values = torch.cat((values, anvil_stats), dim=1)
            packed.append(values.flatten())
            has_gradient.extend(previous.has_gradient)
        self._pending.append(_Sample(
            step, epoch, batch_rows, lr, torch.cat(packed), tuple(has_gradient),
            anvil_update.shrink if anvil_update is not None else None, overflow_retries, next_loss_scale,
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
                        active = next(has_gradient)
                        parameter = parameters[name] = {
                            "weight_before": weight,
                            "grad_before_clip": gradient if active else None,
                            "update": update,
                            "relative_update_l2": relative_update,
                        }
                        if sample.decay_shrink is not None:
                            gated, changed = int(next(values)), int(next(values))
                            decay_l2, step_l2 = _finite(next(values)), _finite(next(values))
                            parameter["anvil_decay"] = {
                                "gated_count": gated,
                                "changed_count": changed,
                                "l2": decay_l2,
                            } if active else None
                            parameter["anvil_gradient_step_l2"] = step_l2 if active else None
                record = dict(
                    step=sample.step, epoch=sample.epoch, batch_rows=sample.batch_rows,
                    lr=_finite(sample.lr), batch_bpb=batch_bpb, grad_norm_before_clip=grad_norm,
                    clip_scale=clip_scale, parameters=parameters,
                )
                if sample.decay_shrink is not None:
                    record["decay_shrink"] = sample.decay_shrink
                if sample.overflow_retries is not None:
                    record["overflow_retries"] = sample.overflow_retries
                    record["next_loss_scale"] = sample.next_loss_scale
                output.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
        self._pending.clear()

    def sync(self) -> None:
        """Make records through the latest optimizer step durable before saving its checkpoint."""
        self.flush()
        with self._path.open("rb") as stream:
            os.fsync(stream.fileno())
