import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True, sharey=True)
for arm, ax in zip(["fresh", "continued"], axes):
    folder = root / arm
    rows = [json.loads(line) for line in (folder / "adam-snr.jsonl").read_text().splitlines()]
    result = json.loads((folder / "progress.json").read_text())
    old = json.loads((root.parent / arm / "result/progress.json").read_text())
    assert result["status"] == "complete" and result["updates"] == old["updates"] == rows[-1]["step"]
    old_tensors = json.loads((root.parent / arm / "result/tensors.jsonl").open().readline())["tensors"]
    counts = json.loads((root.parent / arm / "result/initial-weight-counts.json").read_text())
    expected = sum(counts[name]["elements"] for name in old_tensors)
    assert all(row["coordinates"] == expected and row["tensors"].keys() == old_tensors.keys() for row in rows)
    print(arm, "online BPB replay and original",result["train_bpb"],old["train_bpb"])
    selected = {"All weights":None, "Tied embedding":"emb.weight", "Block 1 QKV":"blocks.0.qkv.weight",
                "Block 1 output gate":"blocks.0.attention_output_gate.weight",
                "Block 1 router":"blocks.0.ff.router.weight"}
    for label, name in selected.items():
        vals = [(r["overall"] if name is None else r["tensors"][name])["mean_abs"] for r in rows]
        ax.plot([r["step"] for r in rows], vals, ".-", label=label)
        print(label, [(r["step"],round(v,4)) for r,v in zip(rows,vals) if r["step"] in [1,10,50,100,300,605,607]])
    ax.set(xscale="log", xlabel="Updates observed on this slice",
           title="From scratch" if arm == "fresh" else "From epoch 1")
    ax.grid(alpha=.2)
axes[0].set_ylabel("Mean absolute Adam SNR")
axes[1].legend(fontsize=8)
fig.savefig(root / "adam-snr.png", dpi=160)
