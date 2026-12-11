import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
fig, ax = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
for name, label, color in [("fresh", "From scratch", "#2067aa"), ("continued", "From epoch 1", "#ca5624")]:
    h = json.loads((root / name / "histogram.json").read_text())
    counts, edges = np.asarray(h["counts"]), np.asarray(h["edges"])
    assert counts.sum() + h["below"] + h["above"] == h["total"] == 13147392
    heights = 100 * counts / h["total"]
    tail = 100 * (h["below"] + h["above"]) / h["total"]
    ax.stairs(heights, edges, color=color, fill=True, alpha=0.13)
    ax.stairs(heights, edges, color=color, linewidth=1.8,
              label=f"{label} · step {h['step']} · {tail:.2f}% outside range")
ax.set(title="Signed Adam SNR at the end of each 50 MB run", xlabel="Signed Adam SNR",
       ylabel="Trainable weights per bin (%)", xlim=(-1, 1), ylim=(0, None))
ax.set_xticks(np.linspace(-1, 1, 9))
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=.2)
fig.savefig(root / "signed-adam-snr.png", dpi=180)
