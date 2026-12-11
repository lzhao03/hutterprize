import json
from pathlib import Path

import numpy as np
import torch


class Monitor:
    def __init__(self, arm, output, order, metadata, total):
        self.params = [(n, p) for n, p in arm.model.named_parameters() if p.requires_grad]
        self.m = [torch.zeros_like(p, dtype=torch.float32) for _, p in self.params]
        self.v = [torch.zeros_like(x) for x in self.m]
        self.path = Path(output) / "histogram.json"
        self.sample = {total}

    def before(self, step, norm):
        pass

    @torch.no_grad()
    def after(self, step, nats):
        # The trainer calls this once per successful optimizer update. ANVIL
        # leaves its unscaled, globally clipped gradient buffers intact.
        grads = [p.grad for _, p in self.params]
        torch._foreach_lerp_(self.m, grads, 0.1)
        torch._foreach_mul_(self.v, 0.999)
        torch._foreach_addcmul_(self.v, grads, grads, value=0.001)
        if step not in self.sample:
            return
        edges = np.linspace(-1, 1, 101)
        counts = np.zeros(100, dtype=np.int64)
        below = above = 0
        for m, v in zip(self.m, self.v, strict=True):
            values = ((m / (1 - 0.9**step)) / ((v / (1 - 0.999**step)).sqrt() + 1e-8)).cpu().numpy()
            counts += np.histogram(values, bins=edges)[0]
            below += int((values < -1).sum())
            above += int((values > 1).sum())
        total = sum(p.numel() for _, p in self.params)
        assert counts.sum() + below + above == total
        self.path.write_text(json.dumps(dict(step=step, edges=edges.tolist(), counts=counts.tolist(),
                                             below=below, above=above, total=total)))
