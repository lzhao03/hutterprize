import json
import sys
from pathlib import Path

import torch

def save_weight_counts(state, output):
    records = {}
    for name, weight in state.items():
        if not weight.is_floating_point():
            continue
        records[name] = dict(elements=weight.numel(), nonzero=int(weight.count_nonzero()),
                             positive=int((weight > 0).sum()), rms=float(weight.float().square().mean().sqrt()))
    Path(output).write_text(json.dumps(records, indent=2))

if __name__ == "__main__":
    torch.set_num_threads(2)
    checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    save_weight_counts(checkpoint["model"], sys.argv[2])
