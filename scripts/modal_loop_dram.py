"""Measure training DRAM traffic with Nsight Compute on a Modal L40S."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import modal
from scripts.modal_experiments import REMOTE, corpus, runs, train_base, validate_run_name, with_training_sources

app = modal.App("hutter-l40s-dram")
package_url = ("https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/"
               "nsight-compute-2025.2.1_2025.2.1.3-1_amd64.deb")
ncu_bin = "/opt/nvidia/nsight-compute/2025.2.1/ncu"
training_image = with_training_sources(train_base.run_commands(
    f"python -c \"from urllib.request import urlretrieve; urlretrieve('{package_url}', '/tmp/nsight.deb')\""
    f" && dpkg-deb -x /tmp/nsight.deb / && rm /tmp/nsight.deb && {ncu_bin} --version"
)).add_local_file(Path(__file__).with_name("modal_experiments.py"), "/root/scripts/modal_experiments.py")


@app.function(image=training_image, gpu="L40S", cpu=1, memory=8192, timeout=1200, retries=0,
              max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def training_dram_l40s(run_name: str) -> None:
    out = Path(REMOTE) / "runs/byte_transformer" / validate_run_name(run_name)
    out.mkdir(parents=True, exist_ok=False)
    target = [sys.executable, "-m", "experiments.byte_transformer.ncu_training_target"]
    metrics = ("dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,"
               "dram__throughput.avg.pct_of_peak_sustained_elapsed")
    common = [ncu_bin, "--cache-control", "none", "--clock-control", "none", "--page", "raw",
              "--csv", "--print-units", "base", "--metrics", metrics]
    env = dict(os.environ, TORCHINDUCTOR_COMPILE_THREADS="1")

    def measure(name: str, args: list[str]) -> bool:
        command = [*common, "--log-file", str(out / f"{name}.csv"), *args, *target] if args else [*target, "--unprofiled"]
        completed = subprocess.run(command, cwd=REMOTE, env=env, text=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=420)
        (out / f"{name}.log").write_text(completed.stdout)
        print(name, completed.returncode, completed.stdout[-1500:], flush=True)
        runs.commit()
        return completed.returncode == 0 and (not args or "dram__bytes_read.sum" in (out / f"{name}.csv").read_text())

    if not measure("unprofiled", []):
        raise RuntimeError("Unprofiled control failed")
    if not measure("whole_step", ["--replay-mode", "app-range"]):
        if not measure("whole_step_range", ["--replay-mode", "range"]):
            if not measure("all_kernels", ["--profile-from-start", "off"]):
                raise RuntimeError("No warm-step counters returned")
    measure("gelu", ["--profile-from-start", "off", "--kernel-name", "regex:triton_poi_fused_gelu_view",
                     "--launch-count", "1"])


AUDIT_METRICS = ("dram__bytes_read.sum", "dram__bytes_write.sum", "gpu__time_duration.sum")
AUDIT_PHASES = ("forward_loss", "backward_zero_grad", "clip", "optimizer")


def _read_audit_rows(csv_path: Path, phases: tuple[str, ...]) -> dict[str, dict[str, int]]:
    with csv_path.open(newline="") as stream:
        rows = csv.reader(stream)
        header = next(row for row in rows if row and row[0] == "ID")
        columns = [header.index(metric) for metric in AUDIT_METRICS]
        samples = [
            dict(zip(AUDIT_METRICS, (int(row[i].replace(",", "")) for i in columns), strict=True))
            for row in rows if row and row[0].isdigit()
        ]
    if len(samples) != len(phases):
        raise ValueError(f"{csv_path.name}: expected {len(phases)} ranges, found {len(samples)}")
    for phase, sample in zip(phases, samples, strict=True):
        read, written, duration = (sample[metric] for metric in AUDIT_METRICS)
        if min(read, written) < 0 or duration <= 0:
            raise ValueError(f"{csv_path.name}: invalid counters for {phase}: {sample}")
    if not any(sample[AUDIT_METRICS[0]] + sample[AUDIT_METRICS[1]] for sample in samples):
        raise ValueError(f"{csv_path.name}: no DRAM traffic measured")
    return dict(zip(phases, samples, strict=True))


@app.function(image=training_image, gpu="L40S", cpu=1, memory=8192, timeout=1800, retries=0,
              max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def training_traffic_audit(run_name: str, mlp: bool = False, structural: bool = False, mlp_tiles: str = "",
                           paired_graph: bool = False, graph_counters: bool = False) -> None:
    if sum(map(bool, (mlp, structural, mlp_tiles))) > 1 or (paired_graph and graph_counters):
        raise ValueError("Choose one comparison for this run")
    out = Path(REMOTE) / "runs/byte_transformer" / validate_run_name(run_name)
    out.mkdir(parents=True, exist_ok=False)
    target = [sys.executable, "-m", "experiments.byte_transformer.ncu_traffic_audit",
              "--state", f"/tmp/{run_name}-audit-state.pt"]
    profiler = [ncu_bin, "--replay-mode", "app-range", "--cache-control", "none",
                "--clock-control", "none", "--page", "raw", "--csv", "--print-units", "base",
                "--metrics", ",".join(AUDIT_METRICS)]
    env = dict(os.environ, TORCHINDUCTOR_COMPILE_THREADS="1")
    measurements = {"prep": (), "phases": AUDIT_PHASES, "fused": AUDIT_PHASES,
                    "whole": ("whole_step",), "whole_fused": ("whole_step",)}
    if mlp:
        measurements = {"prep": (), "whole": ("whole_step",), "whole_mlp": ("whole_step",)}
    if structural:
        measurements = {"prep": (), **dict.fromkeys(
            ("whole", "whole_micro4", "whole_micro1", "whole_bf16"), ("whole_step",))}
    if mlp_tiles:
        candidates = mlp_tiles.split(",")
        if set(candidates) - {"whole_tile4", "whole_tile8", "whole_epilogue", "whole_chain", "whole_chain_both"}:
            raise ValueError(f"Unknown MLP candidate in {mlp_tiles}")
        measurements = {"prep": (), **dict.fromkeys(("whole", *candidates), ("whole_step",))}
        if paired_graph:
            measurements = {"prep": ()}
    elif paired_graph or graph_counters:
        raise ValueError("Select MLP candidates for the graph comparison")
    failures = []
    for mode, phases in measurements.items():
        log_path = out / f"{mode}.log"
        csv_path = out / f"{mode}.csv"
        prefix = [*profiler, "--log-file", str(csv_path)] if phases else []
        try:
            with log_path.open("w") as log:
                flags = ["--graph-counter"] if graph_counters and phases else []
                subprocess.run([*prefix, *target, "--mode", mode, *flags], cwd=REMOTE, env=env,
                               stdout=log, stderr=subprocess.STDOUT, check=True, timeout=550)
            if phases:
                counters = _read_audit_rows(csv_path, phases)
                (out / f"{mode}.json").write_text(json.dumps(counters, indent=2) + "\n")
                print(mode, counters, flush=True)
        except (ValueError, subprocess.SubprocessError) as exc:
            if not mlp_tiles or mode in ("prep", "whole"):
                raise
            failures.append(f"{mode} counters: {exc}")
            continue
        finally:
            runs.commit()
            print(mode, log_path.read_text()[-2000:], flush=True)
        if structural and phases:
            timing_path = out / f"{mode}_timing.log"
            try:
                with timing_path.open("w") as log:
                    subprocess.run([*target, "--mode", mode, "--timing"], cwd=REMOTE, env=env,
                                   stdout=log, stderr=subprocess.STDOUT, check=True, timeout=550)
                timing_line, = (line for line in timing_path.read_text().splitlines()
                                if line.startswith("AUDIT_TIMING "))
                timing = json.loads(timing_line.removeprefix("AUDIT_TIMING "))
                (out / f"{mode}_timing.json").write_text(json.dumps(timing, indent=2) + "\n")
                print(mode, "unprofiled timing", timing, flush=True)
            finally:
                runs.commit()
        if mlp_tiles and not graph_counters and mode not in ("prep", "whole"):
            timing_path = out / f"{mode}_paired.log"
            try:
                with timing_path.open("w") as log:
                    subprocess.run([*target, "--mode", mode, "--paired-timing"], cwd=REMOTE, env=env,
                                   stdout=log, stderr=subprocess.STDOUT, check=True, timeout=550)
                rows = timing_path.read_text().splitlines()
                result = next(json.loads(row.removeprefix("AUDIT_PAIRED_TIMING ")) for row in rows
                              if row.startswith("AUDIT_PAIRED_TIMING "))
                (out / f"{mode}_paired.json").write_text(json.dumps(result, indent=2) + "\n")
                print(mode, "paired time ratio", result["median_paired_time_ratio"], flush=True)
            except (ValueError, StopIteration, subprocess.SubprocessError) as exc:
                failures.append(f"{mode} paired timing: {exc}")
                print(timing_path.read_text()[-2000:], flush=True)
            finally:
                runs.commit()
    if paired_graph:
        for mode in candidates:
            log_path = out / f"{mode}_graph.log"
            try:
                with log_path.open("w") as log:
                    subprocess.run([*target, "--mode", mode, "--paired-timing", "--paired-graph"], cwd=REMOTE,
                                   env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=550)
                line = next(row for row in log_path.read_text().splitlines() if row.startswith("AUDIT_PAIRED"))
                result = json.loads(line.split(" ", 1)[1])
                (out / f"{mode}_graph.json").write_text(json.dumps(result, indent=2) + "\n")
                print(mode, "graph timing complete", flush=True)
            except (ValueError, StopIteration, subprocess.SubprocessError) as exc:
                failures.append(f"{mode} graph comparison: {exc}")
                print(log_path.read_text()[-2000:], flush=True)
            finally:
                runs.commit()
    if failures:
        raise RuntimeError("\n".join(failures))


@app.function(image=training_image, gpu="L40S", cpu=1, memory=8192, timeout=1200, retries=0,
              max_containers=1, scaledown_window=2, volumes={f"{REMOTE}/runs": runs})
def isolated_mlp_tiles(run_name: str) -> None:
    out = Path(REMOTE) / "runs/byte_transformer" / validate_run_name(run_name)
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, TORCHINDUCTOR_COMPILE_THREADS="1")
    log_path = out / "isolated.log"
    try:
        with log_path.open("w") as log:
            subprocess.run([sys.executable, "-m", "experiments.byte_transformer.bench_mlp_candidates",
                            "--out", str(out / "isolated.json")], cwd=REMOTE, env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=1100)
    finally:
        runs.commit()
        print(log_path.read_text()[-2500:], flush=True)
