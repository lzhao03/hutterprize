import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
table=[]
fig,ax=plt.subplots(figsize=(7,4), constrained_layout=True)
for k in [0,16,64,128]:
    arm=root/f"k{k}"
    summary=json.loads((arm/"progress.json").read_text())
    metadata=json.loads((arm/"truncation.json").read_text())
    assert summary["status"]=="complete" and summary["updates"]==364 and summary["train_raw_bytes"]==30_000_000
    probes=[json.loads(l) for l in (arm/"probes.jsonl").open()]
    assert probes[0]["step"]==0 and probes[-1]["step"]==364
    frozen=[name for name,shape in metadata["params"] if min(shape)<=k]
    table.append(dict(k=k,updates=summary["updates"],online_bpb=summary["train_bpb"],
                      train_bpb=summary["fixed_checkpoint_train"]["bpb"],probe_bpb=probes[-1]["bpb"],
                      initially=probes[0]["bpb"], retries=summary["loss_scaling_retries"],
                      frozen_matrices=len(frozen), frozen_names=frozen))
    ax.plot([p["step"] for p in probes],[p["bpb"] for p in probes],".-",label=f"K = {k}")
assert max(x['initially'] for x in table)-min(x['initially'] for x in table)<1e-5
ax.set(xlabel="Optimizer update",ylabel="Raw bits per byte",title="Shared probe during 30 MB enwik9 training")
ax.legend()
ax.grid(alpha=.2)
fig.savefig(root/"comparison.png",dpi=160)
(root/"comparison.json").write_text(json.dumps(table,indent=2))
for x in table:
    print({k:v for k,v in x.items() if k!="frozen_names"})
