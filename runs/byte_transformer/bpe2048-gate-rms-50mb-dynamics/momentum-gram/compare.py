import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
fig, ax = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
for folder, label in [(root.parent/"fresh/result", "ANVIL baseline"), (root/"result", "Running momentum Gram")]:
    with (folder/"probes.jsonl").open() as f:
        probes = [json.loads(l) for l in f]
    with (folder/"steps.jsonl").open() as f:
        steps = [json.loads(l) for l in f]
    result = json.loads((folder/"progress.json").read_text())
    assert result["status"] == "complete" and len(steps) == 605 and len(probes[-1]["window_bpb"]) == 64
    assert np.isclose(sum(s["bits"] for s in steps) / sum(s["raw_bytes"] for s in steps), result["train_bpb"])
    ax[0].plot([r["step"] for r in probes], [r["bpb"] for r in probes], ".-", label=label)
    ax[1].plot([r["step"] for r in steps], [r["recent20_bpb"] for r in steps], label=label)
    print(label, {r["step"]:r["bpb"] for r in probes if r["step"] in (0,50,100,300,605)})
    print("online, fixed train, training seconds, retries", result["train_bpb"], result["fixed_checkpoint_train"]["bpb"], result["train_seconds"], result["loss_scaling_retries"])
for a,title in zip(ax,["Shared fixed probe", "Online training, trailing 20 updates"]):
    a.set(title=title, xlabel="Optimizer update", ylabel="Raw bits per byte")
    a.legend()
    a.grid(alpha=.2)
fig.savefig(root/"comparison.png",dpi=160)
