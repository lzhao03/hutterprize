"""Read target-aligned cmix-neif PPMd and match inputs for a raw-byte Transformer."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .mahoney_transformer_train import VOCAB, Features


@dataclass
class LoopClassicalFeatures:
    prior: np.ndarray
    match: np.ndarray
    byte_lookup: torch.Tensor

    @classmethod
    def open(cls, directory: Path, raw: bytes, *, raw_offset: int) -> LoopClassicalFeatures:
        """Verify the cache against the exact raw targets, including for a sub-slice.

        For sub-slices, the classical predictors retain the history from the start
        of this cache. Use independently generated caches for independent splits.
        """
        cache = Features.open(directory)
        manifest = cache.manifest
        alphabet = bytes(manifest["alphabet"])
        if len(alphabet) != VOCAB or len(set(alphabet)) != VOCAB:
            raise ValueError("Expected 208 distinct raw byte values in the cached alphabet")
        if manifest["raw_bytes"] != len(cache.tokens):
            raise ValueError("Manifest and cached token counts disagree")
        start = raw_offset - manifest["raw_offset"]
        stop = start + len(raw)
        if not raw or start < 0 or stop > len(cache.tokens):
            raise ValueError("Requested raw slice lies outside the cached features")
        if len(raw) == len(cache.tokens) and hashlib.sha256(raw).hexdigest() != manifest["raw_sha256"]:
            raise ValueError("Raw slice SHA-256 differs from the feature manifest")
        decoder = np.frombuffer(alphabet, dtype=np.uint8)
        target = np.frombuffer(raw, dtype=np.uint8)
        for pos in range(0, len(raw), 1_000_000):
            end = min(pos + 1_000_000, len(raw))
            ids = cache.tokens[start + pos:start + end]
            if ids.max() >= VOCAB or not np.array_equal(decoder[ids], target[pos:end]):
                raise ValueError("Cached token IDs do not decode to the supplied raw targets")
        # Match ID 208 denotes no suggestion. Raw byte zero is a legitimate suggestion.
        byte_lookup = torch.tensor([*alphabet, 256], dtype=torch.long)
        return cls(cache.prior[start:stop], cache.match[start:stop], byte_lookup)

    def batch(self, rows: np.ndarray, context: int, device: torch.device) -> dict[str, torch.Tensor]:
        """Read features for the supplied build_xy row IDs in their given order."""
        rows = np.asarray(rows)
        if context <= 0 or rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer) or not rows.size:
            raise ValueError("Expected a positive context and a nonempty array of integer row IDs")
        if rows.min() < 0 or rows.max() >= math.ceil(len(self.prior) / context):
            raise ValueError("Window outside the cached raw slice")
        positions = rows[:, None].astype(np.int64, copy=False) * context + np.arange(context)
        has_padding = positions.max() >= len(self.prior)
        valid_positions = positions.clip(max=len(self.prior) - 1) if has_padding else positions
        compact = torch.from_numpy(self.prior[valid_positions]).to(device, non_blocking=True)
        matches = torch.from_numpy(self.match[valid_positions]).to(device, non_blocking=True)
        padding = torch.from_numpy(positions >= len(self.prior)).to(device) if has_padding else None
        return self.decode(compact, matches, padding)

    def decode(self, compact: torch.Tensor, matches: torch.Tensor,
               padding: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Expand a compact batch on its current device using the cache's byte alphabet."""
        matches = matches.long()
        self.byte_lookup = self.byte_lookup.to(compact.device)
        probs = torch.full((*compact.shape[:2], 256), 1e-9, dtype=torch.float32, device=compact.device)
        probs.index_copy_(-1, self.byte_lookup[:VOCAB], compact.float().clamp_min_(1e-9))
        log_probs = probs.div_(probs.sum(-1, keepdim=True)).log_()
        match_byte = self.byte_lookup[matches[..., 0]]
        match_length = matches[..., 1]
        if padding is not None:
            log_probs.masked_fill_(padding.unsqueeze(-1), -math.log(256))
            match_byte.masked_fill_(padding, 256)
            match_length.masked_fill_(padding, 0)
        return {"ppmd_log_probs": log_probs, "match_byte": match_byte, "match_length": match_length}
