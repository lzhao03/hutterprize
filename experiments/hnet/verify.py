import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from time import perf_counter

from .codec import load_weights
from .fast_encode import encode_candidate
from .step0_cache import get_step0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Encode saved bytes and verify standalone byte-exact decode."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--encode-mode", choices=("prefix", "onepass"), default="prefix"
    )
    parser.add_argument("--encode-threads", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--compare-step0", action="store_true")
    parser.add_argument(
        "--step0-cache", type=Path, default=Path("runs/hnet/step0-cache")
    )
    parser.add_argument("--seed-step0-from", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.checkpoint is None:
        args.checkpoint = args.run_dir / "trained.pt"
    if args.output_dir is None:
        args.output_dir = args.run_dir / "verification"
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    return args


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _load_inputs(args):
    if not args.run_dir.is_dir():
        raise ValueError(f"run directory does not exist: {args.run_dir}")
    original_path = args.run_dir / "original.bin"
    if not original_path.is_file():
        raise ValueError(f"missing original bytes: {original_path}")
    if not args.checkpoint.is_file():
        raise ValueError(f"missing checkpoint: {args.checkpoint}")
    data = original_path.read_bytes()
    if not data:
        raise ValueError("original.bin is empty")

    summary_path = args.run_dir / "summary.json"
    if summary_path.exists():
        try:
            run_summary = json.loads(summary_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid run summary: {exc}") from exc
        if "bytes" in run_summary and run_summary["bytes"] != len(data):
            raise ValueError(
                f"run summary byte count {run_summary['bytes']} does not match "
                f"original.bin length {len(data)}"
            )
        if "original_sha256" in run_summary and run_summary[
            "original_sha256"
        ] != _sha256(data):
            raise ValueError("run summary original_sha256 does not match original.bin")
    return data


def _decoder_environment():
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return environment


def run(args):
    overall_start = perf_counter()
    data = _load_inputs(args)
    original_sha256 = _sha256(data)
    model = load_weights(args.checkpoint)

    step0_result = None
    if args.compare_step0:
        step0_path = args.run_dir / "step0.pt"
        if not step0_path.is_file():
            raise ValueError(f"--compare-step0 requires {step0_path}")
        step0_checkpoint = torch.load(step0_path, map_location="cpu", weights_only=True)
        cache_start = perf_counter()
        step0_payload, step0_cache_status, step0_cache_key = get_step0(
            data,
            step0_checkpoint["config"],
            step0_checkpoint["model"],
            args.step0_cache,
            seed_run=args.seed_step0_from,
        )
        step0_result = {
            "payload": step0_payload,
            "status": step0_cache_status,
            "key": step0_cache_key,
            "elapsed": perf_counter() - cache_start,
        }

    with tempfile.TemporaryDirectory(dir=args.output_dir.parent) as temporary_name:
        stage = Path(temporary_name)
        bundle = stage / "bundle"
        bundle.mkdir()

        encode_start = perf_counter()
        payload = encode_candidate(model, data, args.encode_mode, args.encode_threads)
        encode_elapsed = perf_counter() - encode_start

        (bundle / "payload.bin").write_bytes(payload)
        shutil.copy2(args.checkpoint, bundle / "weights.pt")
        shutil.copy2(Path(__file__).with_name("codec.py"), bundle / "codec.py")
        shutil.copy2(Path(__file__).with_name("model.py"), bundle / "model.py")
        bundle_entries = sorted(path.name for path in bundle.iterdir())
        if bundle_entries != ["codec.py", "model.py", "payload.bin", "weights.pt"]:
            raise RuntimeError(f"unexpected bundle contents: {bundle_entries}")

        decode_start = perf_counter()
        subprocess.run(
            [
                sys.executable,
                "-B",
                "codec.py",
                "decode",
                "weights.pt",
                "payload.bin",
                "../recovered.bin",
            ],
            cwd=bundle,
            env=_decoder_environment(),
            check=True,
        )
        decode_elapsed = perf_counter() - decode_start
        recovered = (stage / "recovered.bin").read_bytes()
        if recovered != data:
            raise RuntimeError("standalone decode did not reproduce original bytes")

        bundle_entries = sorted(path.name for path in bundle.iterdir())
        if bundle_entries != ["codec.py", "model.py", "payload.bin", "weights.pt"]:
            raise RuntimeError(
                f"unexpected bundle contents after decode: {bundle_entries}"
            )

        if step0_result is not None:
            (stage / "payload-step0.bin").write_bytes(step0_result["payload"])

        bundle_sizes = {
            path.name: path.stat().st_size for path in sorted(bundle.iterdir())
        }
        summary = {
            "workflow": "verification",
            "byte_exact": True,
            "bytes": len(data),
            "checkpoint": str(args.checkpoint),
            "encode_mode": args.encode_mode,
            "encode_threads": args.encode_threads,
            "trained_encode_elapsed_s": encode_elapsed,
            "standalone_decode_elapsed_s": decode_elapsed,
            "overall_elapsed_s": perf_counter() - overall_start,
            "trained_payload_bytes": len(payload),
            "trained_stream_bits_per_byte": 8 * len(payload) / len(data),
            "bundle_bytes": sum(bundle_sizes.values()),
            "bundle_file_bytes": bundle_sizes,
            "gzip_bytes": len(gzip.compress(data, mtime=0)),
            "original_sha256": original_sha256,
            "recovered_sha256": _sha256(recovered),
        }
        if step0_result is not None:
            step0_payload = step0_result["payload"]
            summary.update(
                {
                    "step0_cache_key": step0_result["key"],
                    "step0_cache_status": step0_result["status"],
                    "step0_cache_elapsed_s": step0_result["elapsed"],
                    "step0_payload_bytes": len(step0_payload),
                    "step0_stream_bits_per_byte": 8 * len(step0_payload) / len(data),
                }
            )

        (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        if args.output_dir.exists():
            raise RuntimeError(
                f"output directory appeared during verification: {args.output_dir}"
            )
        stage.rename(args.output_dir)
        stage.mkdir()

    print(f"verification output: {args.output_dir}")
    print(f"encode elapsed: {encode_elapsed:.6f}s")
    print(f"standalone decode elapsed: {decode_elapsed:.6f}s")
    print(f"overall elapsed: {summary['overall_elapsed_s']:.6f}s")
    print(f"payload: {len(payload)} bytes")
    print(
        f"stream cost: {8 * len(payload) / len(data):.6f} bits/byte; "
        f"bundle: {summary['bundle_bytes']} bytes"
    )
    print("byte exact: True")
    return summary


def main(argv=None):
    args = parse_args(argv)
    try:
        return run(args)
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    main()
