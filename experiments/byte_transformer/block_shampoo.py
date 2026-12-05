"""Dense, two-sided blocked Shampoo for the matrix-only Transformer pilot."""

from collections.abc import Callable, Iterable

import torch

from .anvil2 import DECAY_REFERENCE_LR

RootSolver = Callable[[torch.Tensor, float, float], torch.Tensor]


def _tiles(matrix: torch.Tensor, block: int) -> torch.Tensor:
    rows, cols = matrix.shape
    return matrix.reshape(rows // block, block, cols // block, block).transpose(1, 2).reshape(-1, block, block)


def _matrix(tiles: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    rows, cols = shape
    block = tiles.shape[-1]
    return tiles.reshape(rows // block, cols // block, block, block).transpose(1, 2).reshape(rows, cols)


def _inverse_fourth_root(factors: torch.Tensor, epsilon: float, root_epsilon: float) -> torch.Tensor:
    symmetric = (factors + factors.mT) * 0.5
    if not torch.isfinite(symmetric).all():
        raise FloatingPointError("nonfinite Shampoo second-moment matrix")
    eigenvalues, basis = torch.linalg.eigh(symmetric)
    eigenvalues.clamp_min_(0)
    ridge = (root_epsilon * eigenvalues[:, -1:]).clamp_min_(epsilon**2)
    scales = (eigenvalues + ridge).pow_(-0.25)
    roots = (basis * scales.unsqueeze(1)) @ basis.mT
    if not torch.isfinite(roots).all():
        raise FloatingPointError("nonfinite Shampoo inverse fourth root")
    return roots


class BlockShampoo(torch.optim.Optimizer):
    """Tile-wise Adam norm grafting on Shampoo applied to the first moment.

    The pilot uses dense FP32 parameters and synchronous gradients. Each group
    stores all its square tiles together to batch matrix products and solves.
    Root refreshes run on completed update numbers 1, 1 + frequency, etc.
    """

    def __init__(
        self, params: Iterable[torch.Tensor], *, lr: float = 1e-3, block_size: int = 128,
        precondition_frequency: int = 100, betas: tuple[float, float] = (0.9, 0.999),
        epsilon: float = 1e-8, root_epsilon: float = 1e-6, weight_decay: float = 0.01,
        cautious_decay: bool = True, root_solver: RootSolver = _inverse_fourth_root,
    ) -> None:
        if block_size < 1 or precondition_frequency < 1:
            raise ValueError("block size and precondition frequency must be positive")
        if not all(0 <= beta < 1 for beta in betas) or len(betas) != 2:
            raise ValueError("Shampoo needs two betas in [0, 1)")
        if not (lr >= 0 and weight_decay >= 0 and epsilon > 0 and root_epsilon > 0):
            raise ValueError("invalid Shampoo learning rate, weight decay, or damping")
        super().__init__(params, dict(
            lr=lr, block_size=block_size, precondition_frequency=precondition_frequency,
            betas=betas, epsilon=epsilon, root_epsilon=root_epsilon, weight_decay=weight_decay,
            cautious_decay=cautious_decay, step=0, decay_reference_lr=DECAY_REFERENCE_LR,
        ))
        self.root_solver = root_solver
        for group in self.param_groups:
            for p in group["params"]:
                if p.dtype != torch.float32 or p.ndim != 2 or any(n == 0 or n % group["block_size"] for n in p.shape):
                    raise ValueError("Shampoo requires FP32 matrices with dimensions divisible by block_size")
                if p.device != group["params"][0].device:
                    raise ValueError("Shampoo group parameters must share a device")

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params = group["params"]
            gradients = [p.grad for p in params]
            if all(g is None for g in gradients):
                continue
            if any(g is None or g.layout != torch.strided for g in gradients):
                raise ValueError("Shampoo needs a dense gradient for every matrix in the group")
            block = group["block_size"]
            grad = torch.cat([_tiles(g, block) for g in gradients])
            state = self.state[params[0]]
            if not state:
                for key in ("first_moment", "second_moment", "left", "right"):
                    state[key] = torch.zeros_like(grad)
            beta1, beta2 = group["betas"]
            step = group["step"] + 1
            bias2 = 1 - beta2**step
            epsilon = group["epsilon"]
            left, right = state["left"], state["right"]
            left.baddbmm_(grad, grad.mT, beta=beta2, alpha=1-beta2)
            right.baddbmm_(grad.mT, grad, beta=beta2, alpha=1-beta2)
            if (step - 1) % group["precondition_frequency"] == 0:
                factors = torch.cat((left, right)).div_(bias2)
                roots = self.root_solver(factors, epsilon, group["root_epsilon"])
                state["left_root"], state["right_root"] = roots.chunk(2)

            m = state["first_moment"].lerp_(grad, 1-beta1)
            v = state["second_moment"].mul_(beta2).addcmul_(grad, grad, value=1-beta2)
            moment = m / (1 - beta1**step)
            graft = moment / (v.div(bias2).sqrt_().add_(epsilon))
            direction = state["left_root"] @ moment @ state["right_root"]
            graft_norm = torch.linalg.vector_norm(graft, dim=(1, 2), keepdim=True)
            direction_norm = torch.linalg.vector_norm(direction, dim=(1, 2), keepdim=True)
            direction.mul_(graft_norm / direction_norm.clamp_min_(torch.finfo(direction.dtype).tiny))

            weights = torch.cat([_tiles(p, block) for p in params])
            lr = group["lr"]
            shrink = group["weight_decay"] * lr**2 / group["decay_reference_lr"]
            if group["cautious_decay"]:
                weights.addcmul_(weights, (weights * direction > 0).to(weights.dtype), value=-shrink)
            else:
                weights.mul_(1 - shrink)
            weights.add_(direction, alpha=-lr)
            chunks = weights.split([p.numel() // (block**2) for p in params])
            torch._foreach_copy_(params, [_matrix(part, p.shape) for part, p in zip(chunks, params, strict=True)])
            group["step"] = step
        return loss
