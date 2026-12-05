"""Prepare causal float16 PPMd and match inputs for the raw-suffix pilot on Modal."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import modal


REV = "35d1957a5074db802fc134126afc77b76d931761"
BASE = Path("/runs/mahoney_features/cmix-neif-v2-raw100m-v1")
TRAIN_OFFSET = 900_000_000
TRAIN_BYTES = 100_000_000
SPLITS = {
    "train": (TRAIN_OFFSET, TRAIN_BYTES, "e11a1da1dfae17d4567e35dfd3de0ff482e12a27be2d8b766b9a04326831ebc5"),
    "heldout": (890_000_000, 10_000_000, "01a34332af39608174cd4b3c83e8e5dec6f7f0a887a1690d2181ad605efffe5e"),
    "smoke": (TRAIN_OFFSET, 131_073, None),
}
HERE = Path(__file__).resolve().parent
app = modal.App("hutter-mahoney-raw-features")
runs = modal.Volume.from_name("hutter-runs")
corpus = modal.Volume.from_name("hutter-enwik9")
image = modal.Image.debian_slim(python_version="3.12").apt_install("clang").pip_install("numpy")
if modal.is_local() and (checkout := os.getenv("MAHONEY_CMIX_CHECKOUT")):
    rev = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
    if rev != REV:
        raise ValueError(f"expected cmix-neif {REV}, got {rev}")
    image = image.add_local_dir(Path(checkout) / "src", "/opt/cmix/src")
else:
    image = image.run_commands(
        f'python -c "import urllib.request; urllib.request.urlretrieve(\'https://codeload.github.com/marwoelk/cmix-neif-2.0/tar.gz/{REV}\', \'/tmp/cmix.tgz\')"',
        f"mkdir -p /opt/cmix && tar -xzf /tmp/cmix.tgz -C /opt/cmix --strip-components=1 cmix-neif-2.0-{REV}/src",
    )
image = image.add_local_file(HERE / "mahoney_transformer_data.cpp", "/opt/export.cpp")


def prepare_data(
    corpus_path: Path, output_dir: Path, upstream_dir: Path, offset: int = TRAIN_OFFSET,
    n_bytes: int = TRAIN_BYTES, expected_sha256: str | None = None, check_causality: bool = False,
) -> dict:
    import numpy as np

    output_dir.mkdir(parents=True, exist_ok=True)
    with corpus_path.open("rb") as source:
        source.seek(TRAIN_OFFSET)
        train = source.read(TRAIN_BYTES)
        if len(train) != TRAIN_BYTES:
            raise ValueError("incomplete training slice")
        observed = np.flatnonzero(np.bincount(np.frombuffer(train, dtype="u1"), minlength=256)).tolist()
        # Use the train slice alone for the alphabet, including its four padding IDs.
        if len(observed) > 208:
            raise ValueError("raw training vocabulary exceeds 208")
        extras = sorted(set(range(256)) - set(observed), reverse=True)[:208 - len(observed)]
        alphabet = bytes(observed + sorted(extras))
        source.seek(offset)
        raw = source.read(n_bytes)
    digest = hashlib.sha256(raw).hexdigest()
    if len(raw) != n_bytes or expected_sha256 and digest != expected_sha256:
        raise ValueError(f"unexpected slice size or SHA: {len(raw)}, {digest}")

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        src = upstream_dir / "src"
        exporter = work / "export"
        subprocess.run([
            "clang++", "-std=c++17", "-O3", "-march=x86-64-v3", "-ffp-contract=off",
            "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections", "-I", str(src),
            "/opt/export.cpp", str(src / "models/match.cpp"), str(src / "contexts/context-hash.cpp"),
            "-o", str(exporter),
        ], check=True)
        raw_path, abc_path = work / "raw", work / "alphabet"
        raw_path.write_bytes(raw)
        abc_path.write_bytes(alphabet)
        cmd = [str(exporter), str(raw_path), str(abc_path)]
        message = subprocess.check_output([*cmd, str(output_dir)], cwd=work, text=True)
        stats = json.loads(message.splitlines()[-1])
        if stats["rows"] != n_bytes:
            raise AssertionError(stats)
        if check_causality:
            # Change target byte 64, and compare every emitted feature through that row.
            # Comparing the successor too detects a generator ignoring the observed byte.
            alt = work / "altered"
            alt.mkdir()
            raw_path.write_bytes(raw[:64] + bytes([10 if raw[64] != 10 else 32]) + raw[65:67])
            subprocess.check_output([*cmd, str(alt)], cwd=work, text=True)
            for name, stride in (("prior.f16", 416), ("match.u8", 2)):
                changed = (alt / name).read_bytes()
                with (output_dir / name).open("rb") as handle:
                    original = handle.read(67 * stride)
                assert original[:65 * stride] == changed[:65 * stride], f"future target leaked into {name}"
                if name == "prior.f16":
                    assert original[65*stride:66*stride] != changed[65*stride:66*stride]
                    assert np.all(np.frombuffer(original[:stride], dtype="<f2") == np.float16(1 / 208))
            stats["causality_probe_passed"] = True
    for name, stride in (("prior.f16", 416), ("tokens.u8", 1), ("match.u8", 2)):
        if (output_dir / name).stat().st_size != n_bytes * stride:
            raise ValueError(f"incomplete {name}")
    tokens = np.memmap(output_dir / "tokens.u8", dtype="u1", mode="r")
    decoder = np.frombuffer(alphabet, dtype="u1")
    for pos in range(0, n_bytes, 1_000_000):
        if decoder[tokens[pos:pos + 1_000_000]].tobytes() != raw[pos:pos + 1_000_000]:
            raise AssertionError("alphabet round trip failed")
    stats.update(raw_offset=offset, raw_bytes=n_bytes, raw_sha256=digest, alphabet=list(alphabet),
                 observed_training_symbols=len(observed), cmix_revision=REV,
                 alignment="prior[i] and match[i] are emitted before observing token[i]")
    marker = output_dir / "manifest.json"
    marker.with_suffix(".tmp").write_text(json.dumps(stats, indent=2) + "\n")
    marker.with_suffix(".tmp").replace(marker)
    return stats


@app.function(image=image, cpu=2, memory=16_384, timeout=7_200,
              volumes={"/corpus": corpus, "/runs": runs}, max_containers=3)
def prepare(split: str) -> dict:
    offset, size, digest = SPLITS[split]
    directory = BASE / split
    if (directory / "manifest.json").exists():
        return json.loads((directory / "manifest.json").read_text())
    print(f"Starting {split} at {offset} for {size} bytes", flush=True)
    stats = prepare_data(Path("/corpus/enwik9"), directory, Path("/opt/cmix"), offset, size, digest, split == "smoke")
    print(f"{split} produced {stats['rows']} rows, prior {stats['prior_bpb']} bpb, committing", flush=True)
    runs.commit()
    return stats


@app.local_entrypoint()
def main(split: str = "all") -> None:
    names = ["smoke", "heldout", "train"] if split == "all" else [split]
    for stats in prepare.map(names, order_outputs=False):
        print(json.dumps({key: val for key, val in stats.items() if key != "alphabet"}), flush=True)
