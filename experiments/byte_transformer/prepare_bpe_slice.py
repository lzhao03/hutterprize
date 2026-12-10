"""Train a byte-level BPE tokenizer and encode raw enwik9 slices losslessly."""

import argparse
import hashlib
import json
import re
from collections.abc import Iterable
from io import BytesIO, StringIO
from itertools import batched
from pathlib import Path
from time import perf_counter

import numpy as np
from tokenizers import Regex, Tokenizer, __version__, decoders, models, pre_tokenizers, trainers


BOS = "<|hutter_bos|>"
CAP = "<Cap>"
TITLECASE_INITIAL = re.compile(r"( ?)(?<!\w)([A-Z])(?=[a-z])")
CAPITALIZATION_MARKER = re.compile(re.escape(CAP) + r"( ?)([a-z])")


def mark_capitalization(text: str) -> str:
    # Keeping the space with the word preserves space-prefixed BPE merges.
    return TITLECASE_INITIAL.sub(lambda m: CAP + m[1] + m[2].lower(), text)


def restore_capitalization(text: str) -> str:
    # A literal <Cap> becomes <<Cap>cap>, so only substitute once.
    restored, markers = CAPITALIZATION_MARKER.subn(lambda m: m[1] + m[2].upper(), text)
    if markers != text.count(CAP):
        raise ValueError("Capitalization marker must be followed by an ASCII lowercase initial")
    return restored


def capitalization_marker_id(tokenizer: Tokenizer) -> int | None:
    index = tokenizer.token_to_id(CAP)
    added = tokenizer.get_added_tokens_decoder().get(index)
    return index if added is not None and added.special else None


def train_tokenizer(batches: Iterable[tuple[str, ...]], vocab_size: int,
                    *, capitalization_marker: bool = False) -> Tokenizer:
    special = [BOS, CAP] if capitalization_marker else [BOS]
    if not 256 + len(special) <= vocab_size <= 65536:
        raise ValueError("Vocabulary must fit all 256 bytes and reserved tokens in uint16 IDs")
    tokenizer = Tokenizer(models.BPE())
    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.pre_tokenizer = byte_level
    if capitalization_marker:
        # Keep marker boundaries without learning BPE merges on its spelling.
        tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(re.escape(CAP)), behavior="removed"), byte_level,
        ])
        batches = (tuple(mark_capitalization(line) for line in batch) for batch in batches)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=special,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    tokenizer.train_from_iterator(batches, trainer)
    tokenizer.pre_tokenizer = byte_level
    return tokenizer


def fit_full_corpus(data: Path, output: Path, vocab_size: int, *, capitalization_marker: bool = False) -> None:
    expected_bytes = data.stat().st_size
    seen = 0
    digest = hashlib.sha256()
    start = perf_counter()

    def batches():
        nonlocal seen
        interval = 100_000_000
        next_report = interval
        with data.open("rb") as stream:
            for lines in batched(stream, 2048):
                raw = b"".join(lines)
                digest.update(raw)
                seen += len(raw)
                yield tuple(line.decode("utf-8") for line in lines)
                if seen >= next_report:
                    print(f"Processed {seen:,} / {expected_bytes:,} bytes "
                          f"in {perf_counter() - start:.1f} s", flush=True)
                    next_report += interval

    tokenizer = train_tokenizer(batches(), vocab_size, capitalization_marker=capitalization_marker)
    elapsed = perf_counter() - start
    if seen != expected_bytes:
        raise RuntimeError(f"Read {seen:,} of {expected_bytes:,} raw bytes")
    output.mkdir(parents=True, exist_ok=True)
    artifact = output / "tokenizer.json"
    temporary = artifact.with_suffix(".tmp")
    tokenizer.save(str(temporary))
    temporary.replace(artifact)
    record = {
        "source": str(data), "source_sha256": digest.hexdigest(),
        "tokenizers_version": __version__, "vocab_size": tokenizer.get_vocab_size(),
        "bos_id": tokenizer.token_to_id(BOS), "tokenizer_training_offset": 0,
        "tokenizer_training_bytes": seen, "fit_seconds": elapsed,
    }
    if capitalization_marker:
        record.update(text_transform="ascii-titlecase-v1", capitalization_marker=CAP,
                      capitalization_marker_id=capitalization_marker_id(tokenizer))
    (output / "fit.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"Trained {record['vocab_size']:,} tokens on {seen:,} bytes in {elapsed:.1f} s", flush=True)


def read_slice(path: Path, offset: int, size: int) -> bytes:
    with path.open("rb") as stream:
        stream.seek(offset)
        data = stream.read(size)
    if len(data) != size:
        raise ValueError(f"Requested {size:,} bytes at offset {offset:,}, got {len(data):,}")
    return data


def encode_slice(tokenizer: Tokenizer, data: bytes, output: Path, lengths: np.ndarray) -> dict:
    return encode_lines(tokenizer, BytesIO(data), len(data), output, lengths)


def encode_lines(tokenizer: Tokenizer, lines: Iterable[bytes], size: int,
                 output: Path, lengths: np.ndarray) -> dict:
    count = byte_count = 0
    digest = hashlib.sha256()
    cap_id = capitalization_marker_id(tokenizer)
    markers = 0
    partial = output.with_suffix(".tmp")
    with partial.open("wb") as stream:
        for batch in batched(lines, 2048):
            text = [line.decode("utf-8") for line in batch]
            if any(BOS in line for line in text):
                raise ValueError("The reserved BOS marker occurs in the input slice")
            digest.update(b"".join(batch))
            encoded_text = [mark_capitalization(line) for line in text] if cap_id is not None else text
            encodings = tokenizer.encode_batch(encoded_text, add_special_tokens=False)
            ids = [encoding.ids for encoding in encodings]
            decoded = tokenizer.decode_batch(ids, skip_special_tokens=False)
            if cap_id is not None:
                decoded = [restore_capitalization(line) for line in decoded]
            if decoded != text:
                raise ValueError("Byte-level BPE round trip changed the source text")
            tokens = np.fromiter((token for row in ids for token in row), dtype="<u2")
            tokens.tofile(stream)
            count += tokens.size
            byte_count += int(lengths[tokens].sum())
            if cap_id is not None:
                markers += int(np.count_nonzero(tokens == cap_id))
    if byte_count != size:
        raise ValueError(f"Tokens account for {byte_count:,} of {size:,} source bytes")
    partial.replace(output)
    result = {
        "raw_bytes": byte_count,
        "tokens": count,
        "bytes_per_token": byte_count / count,
        "raw_sha256": digest.hexdigest(),
    }
    if cap_id is not None:
        result["capitalization_tokens"] = markers
    return result


def slice_lines(path: Path, offset: int, size: int) -> Iterable[bytes]:
    with path.open("rb") as stream:
        stream.seek(offset)
        remaining = size
        while remaining:
            line = stream.readline(remaining)
            if not line:
                raise ValueError(f"Unexpected end of input with {remaining:,} bytes remaining")
            remaining -= len(line)
            yield line


def prepare(data: Path, output: Path, *, tokenizer_bytes: int | None, train_bytes: int,
            heldout_bytes: int, vocab_size: int, tokenizer_path: Path | None = None,
            capitalization_marker: bool = False) -> None:
    if train_bytes < 1 or heldout_bytes < 0:
        raise ValueError("Use a nonempty training slice and a nonnegative held-out size")
    output.mkdir(parents=True, exist_ok=True)
    if tokenizer_path is None:
        if tokenizer_bytes is None or not 0 < tokenizer_bytes <= train_bytes:
            raise ValueError("Use a tokenizer fitting slice within the training data")
        raw_training = read_slice(data, 0, tokenizer_bytes)
        with StringIO(raw_training.decode("utf-8"), newline="\n") as lines:
            tokenizer = train_tokenizer(batched(lines, 2048), vocab_size,
                                        capitalization_marker=capitalization_marker)
        provenance = {"tokenizer_training_bytes": tokenizer_bytes, "tokenizer_training_offset": 0}
        print(f"Trained {tokenizer.get_vocab_size():,} vocabulary entries "
              f"on {tokenizer_bytes:,} raw bytes", flush=True)
    else:
        saved_tokenizer = tokenizer_path.read_bytes()
        tokenizer = Tokenizer.from_str(saved_tokenizer.decode("utf-8"))
        provenance = {"tokenizer_source": str(tokenizer_path),
                      "tokenizer_source_sha256": hashlib.sha256(saved_tokenizer).hexdigest()}
        print(f"Loaded {tokenizer.get_vocab_size():,} vocabulary entries from {tokenizer_path}", flush=True)
    actual_vocab = tokenizer.get_vocab_size()
    bos = tokenizer.token_to_id(BOS)
    cap_id = capitalization_marker_id(tokenizer)
    if capitalization_marker and cap_id is None:
        raise ValueError("The selected tokenizer does not contain a reserved capitalization marker")
    if bos is None or not 257 + (cap_id is not None) <= actual_vocab <= 65536:
        raise ValueError("Expected a byte-level vocabulary with reserved tokens and uint16 token IDs")
    if cap_id is not None:
        provenance.update(text_transform="ascii-titlecase-v1", capitalization_marker=CAP,
                          capitalization_marker_id=cap_id)
    tokenizer.save(str(output / "tokenizer.json"))
    # Ordinary ByteLevel pieces represent one raw byte per vocabulary character.
    lengths = np.array([0 if i in (bos, cap_id) else len(tokenizer.id_to_token(i))
                        for i in range(actual_vocab)], dtype=np.int32)
    splits = {}
    for name, offset, size in (("train", 0, train_bytes), ("heldout", train_bytes, heldout_bytes)):
        if not size:
            continue
        path = output / f"{name}.u16"
        splits[name] = encode_lines(tokenizer, slice_lines(data, offset, size), size, path, lengths)
        splits[name].update(offset=offset, filename=path.name)
        print(name, splits[name], flush=True)
    record = {
        "source": str(data), "tokenizers_version": __version__, "vocab_size": actual_vocab,
        "bos_id": bos, **provenance,
        "token_byte_lengths": lengths.tolist(), "splits": splits,
    }
    (output / "dataset.json").write_text(json.dumps(record, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--tokenizer-bytes", type=int)
    parser.add_argument("--train-bytes", type=int, default=100_000_000)
    parser.add_argument("--heldout-bytes", type=int, default=1_000_000, help="Use zero to train on the full slice")
    parser.add_argument("--capitalization-marker", action="store_true",
                        help="Reserve <Cap> and share ASCII title-case initials with lowercase BPE pieces")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tokenizer-only", action="store_true",
                      help="Fit on the entire input file and save the tokenizer and timing")
    mode.add_argument("--tokenizer", type=Path, help="Encode both slices with an existing tokenizer JSON")
    args = parser.parse_args()
    if args.tokenizer_bytes is not None and (args.tokenizer_only or args.tokenizer is not None):
        parser.error("--tokenizer-bytes applies only when fitting on a slice")
    if args.tokenizer_only:
        fit_full_corpus(args.data, args.out, args.vocab_size, capitalization_marker=args.capitalization_marker)
        return
    tokenizer_bytes = 20_000_000 if args.tokenizer_bytes is None else args.tokenizer_bytes
    prepare(args.data, args.out, tokenizer_bytes=tokenizer_bytes, train_bytes=args.train_bytes,
            heldout_bytes=args.heldout_bytes, vocab_size=args.vocab_size, tokenizer_path=args.tokenizer,
            capitalization_marker=args.capitalization_marker)


if __name__ == "__main__":
    main()
