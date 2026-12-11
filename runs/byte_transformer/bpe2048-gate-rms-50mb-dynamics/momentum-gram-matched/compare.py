import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
fig, axes = plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
for name, folder in [("ANVIL",root.parent/"fresh"),("Running Gram",root.parent/"momentum-gram"),("Norm-matched Gram",root)]:
    result = folder/"result"
    probes = [json.loads(l) for l in (result/"probes.jsonl").open()]
    prog = json.loads((result/"progress.json").read_text())
    assert prog["status"]=="complete" and prog["updates"]==605
    print(name, "probe, online, fixed",probes[-1]["bpb"], prog["train_bpb"], prog["fixed_checkpoint_train"]["bpb"])
    axes[0].plot([p["step"] for p in probes],[p["bpb"] for p in probes],".-",label=name)
axes[0].set(xlabel="Optimizer update", ylabel="Raw bits per byte",title="Shared 64-window probe")
axes[0].legend()
rows=[json.loads(l) for l in (root/"result/norms.jsonl").open()]
assert [r["step"] for r in rows]==list(range(1,606))
max_error = 0
fallbacks = 0
weighted=[]
for row in rows:
    vals=np.array(list(row["matrices"].values()))
    assert vals.shape==(97,5)
    target, nominal, error, cos, fallback=vals.T
    max_error=max(max_error,error.max())
    fallbacks+=int(fallback.sum())
    weighted.append(np.average(cos,weights=target**2))
    if row["step"] in (1,50,100,200,300,605):
        print(row["step"],"natural norm ratio, cosine across all weights, median matrix cosine",
              np.linalg.norm(nominal)/np.linalg.norm(target),weighted[-1],np.median(cos[target>0]))
print("total fallbacks and worst relative error",fallbacks,max_error)
axes[1].plot(range(1,606),weighted)
axes[1].set(xlabel="Optimizer update",ylabel="Cosine",ylim=(0,1),title="Matched update vs. ANVIL at the same weights")
for ax in axes: ax.grid(alpha=.2)
fig.savefig(root/"comparison.png",dpi=160)
