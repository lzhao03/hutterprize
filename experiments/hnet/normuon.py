import math

import torch


class NorMuon(torch.optim.Optimizer):
    """Single-device NorMuon optimizer.

    Adapted from https://github.com/zichongli5/NorMuon. PyTorch's
    match_rms_adamw shape scaling is retained for comparison with torch.optim.Muon.
    """

    def __init__(self, params, lr=3e-4, weight_decay=0.01):
        if lr < 0:
            raise ValueError(f"learning rate must be nonnegative, got {lr}")
        if weight_decay < 0:
            raise ValueError(f"weight decay must be nonnegative, got {weight_decay}")
        super().__init__(params, {"lr": lr, "weight_decay": weight_decay})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim != 2:
                    raise ValueError("NorMuon only supports 2D parameters")
                if p.grad.is_sparse:
                    raise ValueError("NorMuon does not support sparse gradients")

                state = self.state[p]
                if "m" not in state:
                    state["m"] = torch.zeros_like(p)
                    state["v"] = p.new_zeros((p.shape[0], 1), dtype=torch.float32)
                m = state["m"]
                v = state["v"]

                m.lerp_(p.grad, 0.05)
                g = p.grad.lerp(m, 0.95)
                tall = g.shape[0] > g.shape[1]
                x = (g.T if tall else g).to(torch.bfloat16)
                x = x / x.norm().clamp_min(1e-7)
                for _ in range(5):
                    a = x @ x.T
                    b = torch.addmm(a, a, a, beta=-4.775, alpha=2.0315)
                    x = torch.addmm(x, b, x, beta=3.4445)
                u = (x.T if tall else x).float()
                v.lerp_(u.square().mean(dim=1, keepdim=True), 0.05)
                h = u / (v.sqrt() + 1e-10)
                h.mul_(u.norm() / (h.norm() + 1e-10))
                lr = group["lr"]
                p.mul_(1 - lr * group["weight_decay"])
                p.add_(h, alpha=-lr * 0.2 * math.sqrt(max(p.shape)))
        return loss
