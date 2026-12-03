import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from .codec import load_weights
from .fast_encode import encode_candidate

VARIANTS = [
    ("prefix", 1),
    ("prefix", 2),
    ("prefix", 4),
    ("onepass", 1),
    ("onepass", 2),
    ("onepass", 4),
]
CHECKPOINTS = ("step0.pt", "trained.pt")
REFERENCES = {
    "step0.pt": "payload-step0.bin",
    "trained.pt": "payload-trained.bin",
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def timed_orders():
    return [
        ("forward", VARIANTS),
        ("reverse", list(reversed(VARIANTS))),
        ("forward_rotated_3", VARIANTS[3:] + VARIANTS[:3]),
    ]


def variant_key(mode, threads):
    return f"{mode}-t{threads}"


def validate_payloads(run_dir, checkpoint_name, payloads, data):
    bundle = (run_dir / "bundle").resolve()
    codec = bundle / "codec.py"
    weights = (run_dir / checkpoint_name).resolve()
    validations = {}
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    with tempfile.TemporaryDirectory() as directory:
        temporary = Path(directory)
        for index, (payload, producers) in enumerate(payloads.items()):
            digest = sha256(payload)
            payload_path = (temporary / f"payload-{index}.bin").resolve()
            recovered_path = (temporary / f"recovered-{index}.bin").resolve()
            payload_path.write_bytes(payload)
            completed = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(codec),
                    "decode",
                    str(weights),
                    str(payload_path),
                    str(recovered_path),
                ],
                cwd=bundle,
                env=environment,
                capture_output=True,
            )
            recovered = recovered_path.read_bytes() if recovered_path.exists() else None
            validations[digest] = {
                "payload_bytes": len(payload),
                "produced_by": producers,
                "returncode": completed.returncode,
                "bytes_match": recovered == data,
                "stdout": completed.stdout.decode(errors="replace"),
                "stderr": completed.stderr.decode(errors="replace"),
            }
    return validations


def benchmark_checkpoint(run_dir, checkpoint_name, data):
    model = load_weights(run_dir / checkpoint_name)
    reference = (run_dir / REFERENCES[checkpoint_name]).read_bytes()

    for mode, threads in VARIANTS:
        encode_candidate(model, data, mode, threads)

    entries = {
        variant_key(mode, threads): {
            "mode": mode,
            "threads": threads,
            "times_s": [],
            "payloads": [],
            "repetitions": [],
        }
        for mode, threads in VARIANTS
    }
    for repetition, (order_name, order) in enumerate(timed_orders(), start=1):
        for mode, threads in order:
            key = variant_key(mode, threads)
            started = perf_counter()
            payload = encode_candidate(model, data, mode, threads)
            elapsed = perf_counter() - started
            entry = entries[key]
            entry["times_s"].append(elapsed)
            entry["payloads"].append(payload)
            entry["repetitions"].append(
                {
                    "repetition": repetition,
                    "order": order_name,
                    "elapsed_s": elapsed,
                    "payload_bytes": len(payload),
                    "sha256": sha256(payload),
                    "reference_equal": payload == reference,
                }
            )

    distinct = {}
    failures = []
    stability_warnings = []
    for key, entry in entries.items():
        payloads = entry.pop("payloads")
        first = payloads[0]
        unique_payloads = list(dict.fromkeys(payloads))
        entry["median_s"] = statistics.median(entry["times_s"])
        entry["output_bytes"] = len(first)
        entry["sha256"] = sha256(first)
        entry["reference_equal"] = first == reference
        entry["repeat_stable"] = len(set(payloads)) == 1
        entry["distinct_payloads"] = [
            {"sha256": sha256(payload), "payload_bytes": len(payload)}
            for payload in unique_payloads
        ]
        entry["reference_equal_by_repetition"] = [
            repetition["reference_equal"] for repetition in entry["repetitions"]
        ]
        for payload in unique_payloads:
            distinct.setdefault(payload, []).append(key)
        if not entry["repeat_stable"]:
            stability_warnings.append(
                f"{checkpoint_name} {key}: repeated payloads differ"
            )

    validations = validate_payloads(run_dir, checkpoint_name, distinct, data)
    for digest, validation in validations.items():
        if validation["returncode"] != 0 or not validation["bytes_match"]:
            failures.append(
                f"{checkpoint_name} payload {digest}: returncode "
                f"{validation['returncode']} bytes_match={validation['bytes_match']}"
            )
    for entry in entries.values():
        digests = [item["sha256"] for item in entry["distinct_payloads"]]
        entry["roundtrip_valid"] = all(
            validations[digest]["returncode"] == 0
            and validations[digest]["bytes_match"]
            for digest in digests
        )

    return {
        "reference": {
            "payload_bytes": len(reference),
            "sha256": sha256(reference),
        },
        "variants": entries,
        "validations": validations,
        "stability_warnings": stability_warnings,
        "failures": failures,
    }


def print_table(results):
    print("checkpoint  variant      median_s   bytes  sha256          ref  roundtrip")
    for checkpoint_name, checkpoint in results["checkpoints"].items():
        for mode, threads in VARIANTS:
            key = variant_key(mode, threads)
            entry = checkpoint["variants"][key]
            print(
                f"{checkpoint_name:11s} {key:12s} {entry['median_s']:.6f} "
                f"{entry['output_bytes']:7d} {entry['sha256'][:16]} "
                f"{str(entry['reference_equal']):5s} {entry['roundtrip_valid']}"
            )


def main():
    parser = argparse.ArgumentParser(description="Benchmark H-Net encoder variants.")
    parser.add_argument(
        "--run-dir", type=Path, default=Path("runs/hnet/memory-4k-cached")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("runs/hnet/encode-benchmark.json")
    )
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"output already exists: {args.output}")

    data = (args.run_dir / "original.bin").read_bytes()
    results = {
        "run_dir": str(args.run_dir),
        "variants": [{"mode": mode, "threads": threads} for mode, threads in VARIANTS],
        "timing_protocol": (
            "one warmup per variant, then three repetitions in forward, reverse, "
            "and forward-rotated-by-3 order; perf_counter brackets only "
            "encode_candidate including thread setup/reset"
        ),
        "checkpoints": {},
    }
    failures = []
    for checkpoint_name in CHECKPOINTS:
        checkpoint_result = benchmark_checkpoint(args.run_dir, checkpoint_name, data)
        results["checkpoints"][checkpoint_name] = checkpoint_result
        failures.extend(checkpoint_result["failures"])
    results["failures"] = failures

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print_table(results)
    print(f"saved: {args.output}")
    if failures:
        raise SystemExit("encoder benchmark failures: " + "; ".join(failures))


if __name__ == "__main__":
    main()
