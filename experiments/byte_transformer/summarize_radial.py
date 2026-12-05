"""Summarize stratified ANVIL radial samples by matrix and by training phase."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
from typing import Any


def summarize(rows: list[dict], start: dict[str, float], end: dict[str, float]) -> dict:
    results = {}
    for name in start:
        samples = [(r["population_steps"], r["matrices"][name]) for r in rows]

        def total(key: str) -> float:
            return math.fsum(n * m[key] for n, m in samples)

        energy = total("e")
        if energy == 0:
            results[name] = {"estimated_energy": 0.0}
            continue
        x, gate, decay = total("x"), total("decay_cross"), total("decay_norm_change")
        abs_x = total("abs_x")
        delta_norm2 = end[name] - start[name]
        inst = [m["r"] for _, m in samples if m["r"] is not None]
        cos = [abs(m["grad_cosine"]) for _, m in samples if m["grad_cosine"] is not None]
        results[name] = {
            "signed_R": x / energy,
            "R": abs(x) / energy,
            "absolute_terms_R": abs_x / energy,
            "median_step_R": median(inst) if inst else None,
            "median_abs_raw_grad_cosine": median(cos) if cos else None,
            "gate_corrected_signed_R": (x - gate) / energy,
            "endpoint_assisted_signed_R": (energy + gate + decay - delta_norm2) / energy,
            "estimated_energy": energy,
            "estimated_decay_norm2_change": decay,
            "observed_norm2_change": delta_norm2,
            "missed_large_update": abs(delta_norm2 - (energy - x + gate + decay))
                                   > 3 * (energy + abs_x + abs(gate) + abs(decay)),
        }
    return results


def plot(output: Path, arms: dict[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    baseline, residuals = arms
    names = list(arms[baseline]["whole_epoch"])
    names.extend(name for name in arms[residuals]["whole_epoch"] if name not in names)
    fig, ax = plt.subplots(figsize=(7.2, 2.2 + .26 * len(names)))
    for arm, label, offset, marker, color in (
        (baseline, "PPMd + match loop", -.15, "o", "#246EAA"),
        (residuals, "+ block attention residuals", .15, "s", "#CB611F"),
    ):
        stats = arms[arm]["whole_epoch"]
        points = [(stats[n]["R"], i + offset) for i, n in enumerate(names)
                  if n in stats and "R" in stats[n] and not stats[n]["missed_large_update"]]
        ax.scatter(*zip(*points), label=label, marker=marker, s=26, color=color, zorder=3)
        for i, n in enumerate(names):
            if stats.get(n, {}).get("missed_large_update"):
                ax.text(.05, i + offset, "large update missed by sampling", fontsize=8, va="center", color=color)
    ax.set_xscale("symlog", linthresh=.09, linscale=.55)
    ax.axvline(1, color="#4A4340", linestyle="--", linewidth=1)
    ax.axvspan(0, .1, color="#DBF2E8", zorder=0)
    ax.set_yticks(range(len(names)), [n.replace("blocks.", "B").removesuffix(".weight").removesuffix(".query")
                                      for n in names])
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ticks = [0, .1, 1, 10, 100, 1000, 10000]
    ticks = [t for t in ticks if t <= ax.get_xlim()[1]]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.grid(axis="x", alpha=.18)
    ax.set_xlabel("Absolute signed radial contribution / update energy")
    ax.tick_params(axis="y", labelsize=8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle("Which matrices have small radial updates?", fontsize=16, weight="bold", y=.992)
    ax.set_title("One 100 MB epoch · signed terms summed before taking the magnitude", fontsize=9, pad=29)
    ax.legend(loc="lower center", bbox_to_anchor=(.45, 1.005), ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, .974))
    fig.savefig(output / "radial-ratios.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


def main(directory: Path) -> None:
    run = json.loads((directory / "radial.json").read_text())
    arms = {}
    for arm, info in run["arms"].items():
        rows = [json.loads(line) for line in (directory / arm / "samples.jsonl").read_text().splitlines()]
        phases = info["phases"]
        if len(phases) != 6 or sum(r["population_steps"] for r in rows) != run["steps"]:
            raise ValueError(f"Incomplete recording for {arm}")
        whole = summarize(rows, phases[0]["start_norm2"], phases[-1]["end_norm2"])
        by_phase = [summarize([r for r in rows if r["phase"] == p["phase"]], p["start_norm2"], p["end_norm2"])
                    for p in phases]
        arms[arm] = dict(sample_count=len(rows), whole_epoch=whole, phases=by_phase)
    result = dict(
        definition="x = 2 eta <W,U>, e = eta^2 ||U||^2. Signed_R = sum(x)/sum(e), positive means inward. "
                   "Each observation is weighted by its stratum size. R takes abs after summing. "
                   "absolute_terms_R takes abs before summing. Endpoint-assisted estimates substitute exact "
                   "measured endpoint norm changes into the squared norm identity using sampled energy and decay. "
                   "missed_large_update flags an endpoint discrepancy exceeding three times the entire sampled "
                   "absolute norm-change budget. In that case neither ratio can reliably describe the full interval.",
        arms=arms,
    )
    (directory / "matrix-ratios.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    plot(directory, arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
