import argparse
import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_loss(csv_paths, output):
    output = Path(output)
    fig, ax = plt.subplots()
    for csv_path in csv_paths:
        with open(csv_path, newline="") as csv_file:
            rows = list(csv.DictReader(csv_file))
        label = (
            f"{rows[0]['optimizer']} {float(rows[0]['lr']):g}"
            if rows[0].get("lr")
            else rows[0]["optimizer"]
        )
        ax.plot(
            [int(r["step"]) for r in rows],
            [float(r["objective"]) for r in rows],
            label=label,
            marker="." if len(rows) < 20 else None,
        )
    ax.set_xlabel("Training step")
    ax.set_ylabel("Training objective (nats; CE + weighted routing loss)")
    ax.set_title("H-Net training loss")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + ".tmp" + output.suffix)
    fig.savefig(temporary)
    os.replace(temporary, output)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Plot H-Net training objectives.")
    parser.add_argument("output", type=Path, help="Output PNG path")
    parser.add_argument("csv_paths", nargs="+", type=Path, help="Input CSV paths")
    return parser.parse_args()


def main():
    args = parse_args()
    plot_loss(args.csv_paths, args.output)


if __name__ == "__main__":
    main()
