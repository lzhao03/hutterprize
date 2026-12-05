"""Compare root kernels on identical training factors, then time the fastest accurate one in training."""

import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

from .bench_qkda_epoch import run
from .block_shampoo import BlockShampoo, RootSolver, _inverse_fourth_root
from .shampoo_batched_eigh import batched_fp64_inverse_fourth_root, batched_inverse_fourth_root
from .shampoo_iterative_root import iterative_inverse_fourth_root
from .shampoo_root_accuracy import reference_roots, root_accuracy


def _cpu_solve(factors: torch.Tensor, epsilon: float, root_epsilon: float) -> torch.Tensor:
    return reference_roots(factors, epsilon, root_epsilon).to(factors.dtype)


def _stress_case() -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(7919)
    u = torch.randn(128, generator=gen)
    q, _ = torch.linalg.qr(torch.randn((128, 128), generator=gen, dtype=torch.float64))
    spectrum = torch.logspace(-12, 1, 128, dtype=torch.float64)
    spectrum[0] = -1e-7
    tail = ((q * spectrum) @ q.T).float()
    left = torch.stack((torch.zeros(128, 128), torch.eye(128), u[:, None] * u, tail))
    moment = torch.randn((4, 128, 128), generator=gen)
    moment[0].zero_()
    return torch.cat((left, left.flip(0))).cuda(), moment.cuda()


def _time_root(
    solver: RootSolver, factors: torch.Tensor, epsilon: float, root_epsilon: float, repeats: int,
) -> tuple[torch.Tensor, list[float]]:
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = perf_counter()
        roots = solver(factors, epsilon, root_epsilon)
        torch.cuda.synchronize()
        times.append((perf_counter() - start) * 1000)
    return roots, times


def _warm_step_ms(summary: dict) -> float:
    marks = summary["train_elapsed_by_step"]
    return (marks[600] - marks[100]) * 1000 / 500


def run_benchmark(out: Path) -> dict[str, object]:
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    captures: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def capture(opt: torch.optim.Optimizer, args: tuple, kwargs: dict) -> None:
        if isinstance(opt, BlockShampoo):
            group, = opt.param_groups
            step = group["step"]
            if (step - 1) % group["precondition_frequency"] == 0:
                state = opt.state[group["params"][0]]
                beta1, beta2 = group["betas"]
                factors = torch.cat((state["left"], state["right"])).div_(1 - beta2**step)
                captures[step] = (factors, state["first_moment"] / (1 - beta1**step))

    settings = dict(arm="loop-quadratic", bf16_compiled=True, epochs=1, cautious_decay=True,
                    match_large_schedule=True, optimizer_name="shampoo-only")
    baseline_dir = out / "baseline"
    baseline_dir.mkdir()
    with register_optimizer_step_post_hook(capture):
        baseline = run(baseline_dir, **settings)
    if sorted(captures) != list(range(1, 612, 100)):
        raise ValueError("incomplete root capture from baseline epoch")
    solvers = dict(torch_fp32=_inverse_fourth_root, batched_fp32=batched_inverse_fourth_root,
                   batched_fp64=batched_fp64_inverse_fourth_root, iterative=iterative_inverse_fourth_root,
                   cpu_fp64=_cpu_solve)
    options = baseline["shampoo"]
    epsilon, ridge = options["epsilon"], options["root_epsilon"]
    tolerance = 1e-4
    measurements = {name: {} for name in solvers}
    failures = {}
    snapshots = {"stress": _stress_case(), **{str(step): sample for step, sample in captures.items()}}
    for which, (factors, moment) in snapshots.items():
        reference = reference_roots(factors, epsilon, ridge)
        for name, solver in solvers.items():
            if name in failures:
                continue
            try:
                roots, times = _time_root(solver, factors, epsilon, ridge, 3 if which in ("101", "601") else 1)
                accuracy = root_accuracy(roots, reference, moment)
                measurements[name][which] = dict(times_ms=times, **accuracy)
            except (RuntimeError, OSError, AttributeError, FloatingPointError) as exc:
                failures[name] = str(exc)
        print(f"Root comparison at {which}, completed methods: "
              f"{[name for name in solvers if which in measurements[name]]}", flush=True)

    scores = {}
    for name, rows in measurements.items():
        if name in failures:
            continue
        timings = [median(row["times_ms"]) for key, row in rows.items() if key not in ("stress", "1")]
        worst = {key: max(row[key] for row in rows.values()) for key in
                 ("root_rel_max", "grafted_update_rel_max", "pre_graft_update_rel_max")}
        passed = all(v <= tolerance for v in worst.values()) and all(
            row["zero_reference_nonzero_candidate_tiles"] == 0 for row in rows.values())
        scores[name] = dict(median_refresh_ms=median(timings), accuracy_passed=passed, **worst)
    eligible = [k for k, v in scores.items() if k != "torch_fp32" and v["accuracy_passed"]
                and v["median_refresh_ms"] < scores["torch_fp32"]["median_refresh_ms"]]
    selected = min(eligible, key=lambda k: scores[k]["median_refresh_ms"], default=None)
    report = dict(scores=scores, failures=failures, selected=selected, max_relative_error_tolerance=tolerance,
                  cases=measurements, source_run=baseline_dir.name, refresh_steps=list(captures), gpu=baseline["gpu"],
                  torch=baseline["torch"], precision=torch.get_float32_matmul_precision(),
                  baseline_warm_step_ms=_warm_step_ms(baseline))
    report_path = out / "root_benchmark.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}), flush=True)
    if selected:
        captures.clear()
        snapshots.clear()
        optimized_dir = out / "optimized"
        optimized_dir.mkdir()
        optimized = run(optimized_dir, **settings, shampoo_root_solver=solvers[selected])
        if baseline["epoch_curve"][0]["order_sha256"] != optimized["epoch_curve"][0]["order_sha256"]:
            raise ValueError("training order mismatch")
        report.update(optimized_warm_step_ms=_warm_step_ms(optimized),
                      baseline_train_bpb=baseline["full_train_block_bpb"], baseline_heldout_bpb=baseline["heldout_bpb"],
                      optimized_train_bpb=optimized["full_train_block_bpb"], optimized_heldout_bpb=optimized["heldout_bpb"],
                      optimized_root_solver=optimized["shampoo"]["root_solver"])
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return {k: v for k, v in report.items() if k != "cases"}
