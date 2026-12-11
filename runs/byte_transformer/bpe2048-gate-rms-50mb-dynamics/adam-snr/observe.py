import json
from pathlib import Path

import torch


class Monitor:
    def __init__(self, arm, output, order, metadata, total):
        self.params = [(n, p) for n, p in arm.model.named_parameters() if p.requires_grad]
        self.m = [torch.zeros_like(p, dtype=torch.float32) for _, p in self.params]
        self.v = [torch.zeros_like(x) for x in self.m]
        self.path = Path(output) / "adam-snr.jsonl"
        self.sample = {1, 2, 5, 10, 20, 35, 50, 75, total, *range(100, total, 50)}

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
        names, counts, stats = [], [], []
        for (name, p), m, v in zip(self.params, self.m, self.v, strict=True):
            snr = (m / (1 - 0.9**step)) / ((v / (1 - 0.999**step)).sqrt() + 1e-8)
            names.append(name)
            counts.append(p.numel())
            stats.append(torch.stack([snr.mean(), snr.abs().mean(), snr.square().mean()]))
        rows = torch.stack(stats).cpu().double()
        overall = torch.tensor(counts, dtype=torch.float64) @ rows / sum(counts)
        def metrics(row):
            signed, absolute, square = row.tolist()
            return dict(mean_signed=signed, mean_abs=absolute, rms=square**0.5)
        result = dict(step=step, coordinates=sum(counts), overall=metrics(overall),
                      tensors={n:metrics(row) for n,row in zip(names, rows, strict=True)})
        with self.path.open("a") as f:
            f.write(json.dumps(result, allow_nan=False) + "\n")
