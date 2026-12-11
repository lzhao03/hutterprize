import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
summary = {}
probe_path = root / "probe/data"
lengths = np.array(json.loads((probe_path / "dataset.json").read_text())["token_byte_lengths"])
ids = np.fromfile(probe_path / "train.u16",dtype="<u2")
rows = np.random.default_rng(511).choice(len(ids)//1024,64,replace=False)
byte_counts = lengths[ids[:len(ids)//1024*1024].reshape(-1,1024)[rows]].sum(1)
draws = np.random.default_rng(42).integers(64,size=(10000,64))
for arm in ["fresh", "continued"]:
    path = root / arm / "result"
    def records(name):
        return [json.loads(line) for line in (path / (name + ".jsonl")).read_text().splitlines()]
    steps = records("steps")
    probes = records("probes")
    tensors = records("tensors")
    result = json.loads((path / "progress.json").read_text())
    assert result["status"] == "complete"
    assert len(steps) == steps[-1]["step"] == result["planned_updates"]
    assert sum(s["raw_bytes"] for s in steps) == 50_000_000
    assert np.isclose(sum(s["bits"] for s in steps)/50e6,result["train_bpb"])
    assert all(len(p["window_bpb"]) == 64 for p in probes)
    assert all(t["tensors"] for t in tensors)
    assert [p["step"] for p in probes[1:]] == [t["step"] for t in tensors]
    s = [r["step"] for r in steps]
    p = [r["step"] for r in probes]
    delta = [r["bypass_bpb"] - r["bpb"] for r in probes]
    axes[0,0].plot(p, [r["bpb"] for r in probes], ".-", label=arm)
    axes[0,1].plot(s, [r["recent20_bpb"] for r in steps], label=arm)
    axes[1,0].plot(p, delta, ".-", label=arm)
    axes[1,1].plot(s, [r["grad_norm"] for r in steps], alpha=0.75, label=arm)
    window_delta = np.subtract(probes[-1]["window_bpb"],probes[0]["window_bpb"])
    bootstrap = (window_delta*byte_counts)[draws].sum(1)/byte_counts[draws].sum(1)
    summary[arm] = dict(probe_change_interval=np.quantile(bootstrap,[.025,.975]).tolist(),
        windows_improved=int((window_delta<0).sum()),probe={r["step"]: round(r["bpb"],5) for r in probes},
        online=result["train_bpb"], fixed=result["fixed_checkpoint_train"],
        gate_delta=[delta[0],delta[-1]], clipped=sum(r["clip"] < 1 for r in steps),
        norm_median=np.median([r["grad_norm"] for r in steps]),retries=steps[-1]["retries"],
        tensors=len(tensors[-1]["tensors"]), visits=len(probes[-1]["visits"]))
for ax, title, ylabel in zip(axes.flat,
    ["Shared 64-window probe", "Online training, trailing 20 updates",
     "Shared probe with attention output gate bypassed", "Gradient norm before clipping"],
    ["Raw bits per byte", "Raw bits per byte", "Bypassed − normal (BPB)", "Gradient L2 norm"]):
    ax.set(xlabel="Local optimizer update", ylabel=ylabel, title=title)
    ax.set_xscale("symlog",linthresh=10)
    ax.set_xticks([0, 10, 50, 100, 300, 600], ["0","10","50","100","300","600"])
    ax.grid(alpha=.2)
    ax.legend()
axes[1,0].axhline(0,color="gray",lw=.8)
axes[1,1].axhline(1,color="gray",lw=.8)
fig.savefig(root / "training-dynamics.png", dpi=160)
(root / "comparison.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

series = {"emb.weight":"Tied embedding", "blocks.0.qkv.weight":"Block 1 QKV",
          "blocks.0.attention_output_gate.weight":"Block 1 output gate",
          "blocks.0.ff.router.weight":"Block 1 router", "blocks.0.ff.up.0":"Block 1 expert 1 up"}
fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True,sharey="row")
for col, arm in enumerate(["fresh","continued"]):
    path = root / arm / "result"
    stats = records("tensors")
    for row,(metric,ylabel) in enumerate([("grad_rms_before_clip","Gradient RMS before clipping"),
                                          ("relative_update","Update RMS / weight RMS")]):
        ax = axes[row,col]
        for name,label in series.items():
            values = [s["tensors"][name][metric] for s in stats]
            ax.plot([s["step"] for s in stats],
                    [x if x is not None and x > 0 else np.nan for x in values], ".-",label=label)
        ax.set(xscale="log",yscale="log",xlabel="Local optimizer update",ylabel=ylabel)
        ax.grid(alpha=.2)
        if row == 0: ax.set_title("From scratch" if col == 0 else "From epoch 1")
axes[0,1].legend(fontsize=8)
fig.savefig(root / "optimizer-dynamics.png",dpi=160)
