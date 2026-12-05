"""Numerical checks for Shampoo's damped inverse fourth roots and grafted updates."""

import torch


@torch.no_grad()
def reference_roots(
    factors: torch.Tensor, epsilon: float = 1e-8, root_epsilon: float = 1e-6,
) -> torch.Tensor:
    """Use CPU LAPACK in FP64 to factor the same symmetric input as the optimizer."""
    # Preserve the input rounding used by the production symmetrization before promoting.
    symmetric = ((factors + factors.mT) * 0.5).to(device="cpu", dtype=torch.float64)
    values, vectors = torch.linalg.eigh(symmetric)
    clipped = values.clamp_min(0)
    ridge = (root_epsilon * clipped[:, -1:]).clamp_min(epsilon**2)
    roots = (vectors * (clipped + ridge).pow(-0.25).unsqueeze(-2)) @ vectors.mT
    return roots.to(device=factors.device)


def _norm(tensor: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(tensor, dim=(-2, -1))


@torch.no_grad()
def root_accuracy(
    candidate_roots: torch.Tensor, reference_roots: torch.Tensor, first_moment: torch.Tensor,
) -> dict[str, float | int]:
    """Report block errors. Roots contain all left factors followed by all right factors.

    Each active block has the same Adam graft norm for both solvers. The distance
    between unit directions is therefore the relative error after norm grafting.
    """
    if (first_moment.ndim != 3 or first_moment.shape[-2] != first_moment.shape[-1]
            or candidate_roots.shape != reference_roots.shape
            or tuple(candidate_roots.shape) != (2 * len(first_moment), *first_moment.shape[-2:])):
        raise ValueError("expected two square roots for each first-moment tile")
    if reference_roots.dtype != torch.float64:
        raise ValueError("the reference must use FP64 roots")
    candidate_left, candidate_right = candidate_roots.chunk(2)
    exact_left, exact_right = reference_roots.chunk(2)
    with torch.autocast(device_type=first_moment.device.type, enabled=False):
        # Measure the deployed multiply precision as well as the root approximation.
        actual = candidate_left @ first_moment.to(candidate_roots.dtype) @ candidate_right
        exact = exact_left @ first_moment.double() @ exact_right
    if not (torch.isfinite(actual).all() and torch.isfinite(exact).all()):
        raise FloatingPointError("nonfinite Shampoo direction in root comparison")
    root_error = _norm(candidate_roots.double() - reference_roots) / _norm(reference_roots)
    ref_norm = _norm(exact)
    active = ref_norm > 0
    zero_mismatches = (~active & (_norm(actual) > 0)).sum().item()
    actual = actual[active]
    actual_norm = _norm(actual)
    # A candidate with a zero direction on an active tile has unit-direction error 1.
    unit_actual = (actual / actual_norm.clamp_min(torch.finfo(actual.dtype).tiny)[:, None, None]).double()
    exact = exact[active]
    ref_norm = ref_norm[active]
    unit_exact = exact / ref_norm[:, None, None]
    direction_error = _norm(actual.double() - exact) / ref_norm
    graft_error = _norm(unit_actual - unit_exact)
    cosine = (unit_actual * unit_exact).sum(dim=(-2, -1)) / _norm(unit_actual).clamp_min(1e-300)

    stats: dict[str, float | int] = {
        "factor_count": len(root_error), "active_tiles": len(graft_error),
        "zero_reference_nonzero_candidate_tiles": int(zero_mismatches),
        "min_update_cosine": cosine.min().clamp(-1, 1).item() if cosine.numel() else 1.0,
    }
    for key, errors in (("root_rel", root_error), ("pre_graft_update_rel", direction_error),
                        ("grafted_update_rel", graft_error)):
        stats[f"{key}_max"] = errors.max().item() if errors.numel() else 0.0
        stats[f"{key}_p99"] = torch.quantile(errors, 0.99).item() if errors.numel() else 0.0
    return stats
