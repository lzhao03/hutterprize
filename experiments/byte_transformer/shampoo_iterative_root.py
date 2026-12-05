"""Experimental batched inverse fourth root with a spectral fallback."""

import torch


def _spectral(a: torch.Tensor, epsilon: float, root_epsilon: float) -> torch.Tensor:
    values, vectors = torch.linalg.eigh(a)
    values.clamp_min_(0)
    ridge = (root_epsilon * values[:, -1:]).clamp_min_(epsilon**2)
    return (vectors * (values + ridge).pow(-0.25).unsqueeze(1)) @ vectors.mT


def _spectral_radius_bound(a: torch.Tensor) -> torch.Tensor:
    # ||A^p||_F^(1/p) bounds max |eigenvalue| within n^(1/(2p)).
    # At n=128 and p=65536, the relative gap is at most 3.71e-5.
    bound = torch.linalg.vector_norm(a, dim=(-2, -1), keepdim=True)
    power = a / bound.clamp_min(torch.finfo(a.dtype).tiny)
    for k in range(1, 17):
        power = power @ power
        norm = torch.linalg.vector_norm(power, dim=(-2, -1), keepdim=True)
        bound = bound * norm.pow(2.0**-k)
        power = power / norm.clamp_min(torch.finfo(a.dtype).tiny)
    return bound


@torch.inference_mode()
def iterative_inverse_fourth_root(factors: torch.Tensor, epsilon: float, root_epsilon: float) -> torch.Tensor:
    """Use FP64 iteration for certified nearly PSD factors and spectral clamping otherwise."""
    a = ((factors + factors.mT) * 0.5).double()
    if not torch.isfinite(a).all():
        raise FloatingPointError("nonfinite Shampoo second-moment matrix")
    eye = torch.eye(a.size(-1), dtype=a.dtype, device=a.device)
    bound = _spectral_radius_bound(a)
    ridge = (root_epsilon * bound).clamp_min_(epsilon**2)
    # A successful factorization bounds the effect of skipping spectral clamping.
    # Indefinite or badly rounded tiles take the spectral path.
    _, info = torch.linalg.cholesky_ex(a + (1e-5 * ridge) * eye)
    good = torch.nonzero(info == 0, as_tuple=True)[0]
    use_spectral = info != 0
    out = torch.empty_like(a)
    if good.numel():
        scale = (bound + ridge)[good]
        system = (a[good] + ridge[good] * eye) / scale
        residue = system
        root = eye.expand_as(system)
        # The coupled recurrence avoids raising the increasingly ill-scaled
        # inverse root to the fourth power during the iteration.
        for _ in range(22):
            correction = (5 * eye - residue) * 0.25
            root = root @ correction
            square = correction @ correction
            residue = square @ residue @ square
        root = (root + root.mT) * 0.5
        square = root @ root
        residual_norm = torch.linalg.vector_norm(square @ system @ square - eye, dim=(-2, -1))
        use_spectral[good] = ~(residual_norm < 1e-7)
        out[good] = root * scale.pow(-0.25)
    fallback = torch.nonzero(use_spectral, as_tuple=True)[0]
    if fallback.numel():
        out[fallback] = _spectral(a[fallback], epsilon, root_epsilon)
    if not torch.isfinite(out).all():
        raise FloatingPointError("nonfinite Shampoo inverse fourth root")
    return out.to(factors.dtype)
