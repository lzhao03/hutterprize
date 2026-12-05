"""Measure one real ANVIL step in the convention W' = W - s*(W*mask) - eta*U."""

import math
from collections import defaultdict
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import torch

from .anvil2 import Anvil2


class AnvilRadialSample:
    """Construct after backward, before gradient clipping; observe exactly one optimizer step."""

    @torch.no_grad()
    def __init__(self, named_parameters: Iterable[tuple[str, torch.Tensor]]) -> None:
        self._weights: dict[torch.Tensor, tuple[str, torch.Tensor, torch.Tensor]] = {}
        self._rows: dict[str, tuple[torch.Tensor, float, float]] = {}
        for name, parameter in named_parameters:
            if parameter.grad is None:
                continue
            # Retain the actual pre-step weights even for in-place fused applies.
            w = parameter.detach().to(torch.float64, copy=True)
            g = parameter.grad.detach().double()
            raw = torch.stack((w.square().sum(), g.square().sum(), (w * g).sum()))
            self._weights[parameter] = (name, w, raw)

    @torch.no_grad()
    def _record(
        self, parameter: torch.Tensor, direction: torch.Tensor, mask: torch.Tensor,
        lr: float, shrink: float,
    ) -> None:
        name, w, raw = self._weights[parameter]
        if name in self._rows:
            raise RuntimeError(f"Observed multiple updates for {name}")
        # The optimizer applies -lr * 0.2 * sqrt(max(shape)) * direction.
        u = direction.double() * (0.2 * math.sqrt(max(parameter.shape)))
        wu = w * u
        effective = torch.stack((
            u.square().sum(), wu.sum(), (wu * mask).sum(), (w.square() * mask).sum(),
        ))
        self._rows[name] = (torch.cat((raw, effective)), lr, shrink)

    @contextmanager
    def observe(self, optimizer: Anvil2) -> Iterator[None]:
        """Tap the spectral directions and decay masks used by the regular optimizer."""
        if getattr(optimizer, "_direction_observer", None) is not None:
            raise RuntimeError("ANVIL already has a direction observer")
        optimizer._direction_observer = self._record
        try:
            yield
        finally:
            del optimizer._direction_observer

    def finish(self) -> dict[str, dict[str, float | None]]:
        """Return one scalar record per matrix, synchronizing once per device."""
        if len(self._weights) != len(self._rows):
            raise RuntimeError("Missing ANVIL directions for parameters with gradients")
        by_device: dict[torch.device, list[str]] = defaultdict(list)
        for name, (data, _, _) in self._rows.items():
            by_device[data.device].append(name)
        records = {}
        for names in by_device.values():
            values = torch.stack([self._rows[n][0] for n in names]).cpu().tolist()
            for name, (ww, gg, wg, uu, wu, masked_wu, masked_ww) in zip(names, values):
                _, eta, shrink = self._rows[name]
                w_norm, grad_norm, u_norm = map(math.sqrt, (ww, gg, uu))
                x, e = 2 * eta * wu, eta**2 * uu
                records[name] = {
                    "eta": eta, "shrink": shrink, "w_norm": w_norm, "grad_norm": grad_norm,
                    "w_dot_grad": wg, "grad_cosine": wg / (w_norm * grad_norm) if ww and gg else None,
                    "u_norm": u_norm, "w_dot_u": wu, "u_cosine": wu / (w_norm * u_norm) if ww and uu else None,
                    "x": x, "abs_x": abs(x), "e": e, "r": abs(x) / e if e else None,
                    "decay_cross": 2 * eta * shrink * masked_wu,
                    "decay_norm_change": (-2 * shrink + shrink**2) * masked_ww,
                }
        return records
