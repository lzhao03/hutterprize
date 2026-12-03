import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from corpus import ByteSlice, add_slice_args
from train import resolve_device

from .loss_plot import plot_loss
from .model import HNet
from .normuon import NorMuon


def parse_args():
    parser = argparse.ArgumentParser(description="Train a lightweight H-Net on enwik9.")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--inner-layers", type=int, default=1)
    parser.add_argument("--target-bytes", type=int, default=4)
    parser.add_argument("--ratio-weight", type=float, default=0.03)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--plot-every", type=int, default=25)
    parser.add_argument(
        "--device", choices=("auto", "mps", "cuda", "cpu"), default="auto"
    )
    parser.add_argument(
        "--optimizer", choices=("muon", "normuon", "adamw"), default="muon"
    )
    parser.add_argument("--compare-csv", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    add_slice_args(parser)
    args = parser.parse_args()

    for name in ("steps", "batch_size", "context", "width", "heads", "inner_layers"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not 1 < args.target_bytes <= args.context:
        parser.error("--target-bytes must be greater than 1 and at most --context")
    if args.ratio_weight < 0:
        parser.error("--ratio-weight must be nonnegative")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    if args.log_every <= 0:
        parser.error("--log-every must be positive")
    if args.plot_every < 0:
        parser.error("--plot-every must be nonnegative")
    if args.width % args.heads != 0:
        parser.error("--width must be divisible by --heads")
    if args.output is None:
        default_outputs = {
            "muon": Path("runs/hnet/tiny-muon.pt"),
            "normuon": Path("runs/hnet/tiny-normuon.pt"),
            "adamw": Path("runs/hnet/tiny.pt"),
        }
        args.output = default_outputs[args.optimizer]
    output_csv = args.output.with_suffix(".csv")
    if (
        args.compare_csv is not None
        and args.compare_csv.resolve() == output_csv.resolve()
    ):
        parser.error("--compare-csv must differ from the output metrics CSV")
    return args


def make_optimizers(model, name, lr=3e-4):
    if name == "adamw":
        return [torch.optim.AdamW(model.parameters(), lr=lr)]
    matrices = [
        module.weight
        for module in model.modules()
        if isinstance(module, torch.nn.Linear)
    ]
    ids = {id(parameter) for parameter in matrices}
    rest = [parameter for parameter in model.parameters() if id(parameter) not in ids]
    if name == "muon":
        matrix_optimizer = torch.optim.Muon(
            matrices,
            lr=lr,
            adjust_lr_fn="match_rms_adamw",
            weight_decay=0.01,
        )
    else:
        matrix_optimizer = NorMuon(matrices, lr=lr)
    return [matrix_optimizer, torch.optim.AdamW(rest, lr=3e-4)]


def main():
    args = parse_args()
    device = resolve_device(args.device)
    config = {
        "context": args.context,
        "width": args.width,
        "heads": args.heads,
        "inner_layers": args.inner_layers,
    }
    output = args.output
    csv_output = output.with_suffix(".csv")
    png_output = output.with_suffix(".png")
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"checkpoint output: {output}")
    print(f"metrics csv: {csv_output}")
    print(f"loss plot: {png_output}")
    if args.compare_csv is not None:
        print(f"comparison csv: {args.compare_csv}")

    torch.manual_seed(42)
    try:
        data = ByteSlice(args, args.context)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(str(e)) from e
    train_rng = np.random.default_rng(42)

    model = HNet(**config).to(device)
    optimizers = make_optimizers(model, args.optimizer, lr=args.lr)

    model.train()
    with csv_output.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["step", "optimizer", "objective", "ce", "ratio", "lr"])
        for step in range(1, args.steps + 1):
            x, y = data.batch(
                validation=False,
                rng=train_rng,
                batch_size=args.batch_size,
                device=device,
            )
            logits, p, b = model(x)
            ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
            r = b.float().mean()
            s = p.mean()
            N = args.target_bytes
            ratio = N * r * s + N / (N - 1) * (1 - r) * (1 - s)
            objective = ce + args.ratio_weight * ratio
            log_step = step == 1 or step % args.log_every == 0 or step == args.steps
            if log_step:
                objective_value, ce_value, ratio_value = torch.stack(
                    [objective.detach(), ce.detach(), ratio.detach()]
                ).tolist()
                writer.writerow(
                    [
                        step,
                        args.optimizer,
                        f"{objective_value:.6f}",
                        f"{ce_value:.6f}",
                        f"{ratio_value:.6f}",
                        args.lr,
                    ]
                )
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for optimizer in optimizers:
                optimizer.step()

            checkpoint_step = step == args.steps or (
                args.plot_every > 0 and (step == 1 or step % args.plot_every == 0)
            )
            if checkpoint_step:
                csv_file.flush()
                plot_paths = [csv_output]
                if args.compare_csv is not None:
                    plot_paths.insert(0, args.compare_csv)
                plot_loss(plot_paths, png_output)
                if log_step:
                    print(
                        f"train loss step {step}/{args.steps}: {objective_value:.6f} "
                        f"ce={ce_value:.6f} ratio={ratio_value:.6f}"
                    )

    model.eval()
    rng = np.random.default_rng(123)
    ce_list = []
    total_val_bytes = 0
    total_val_boundaries = 0
    with torch.no_grad():
        for _ in range(8):
            x, y = data.batch(
                validation=True,
                rng=rng,
                batch_size=args.batch_size,
                device=device,
            )
            logits, p, b = model(x)
            ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
            ce_list.append(ce.item())
            total_val_bytes += x.numel()
            total_val_boundaries += int(b.sum().item())

    val_bits_per_byte = sum(ce_list) / len(ce_list) / math.log(2)
    val_bytes_per_chunk = total_val_bytes / total_val_boundaries
    print(f"sampled val bits/byte: {val_bits_per_byte:.6f}")
    print(f"val bytes/chunk: {val_bytes_per_chunk:.6f}")

    torch.save(
        {
            "config": config,
            "model": model.state_dict(),
            "optimizer": args.optimizer,
            "lr": args.lr,
        },
        output,
    )
    param_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"parameters: {param_count}")
    print(f"device: {device}")
    print(f"saved: {output}")


if __name__ == "__main__":
    main()
