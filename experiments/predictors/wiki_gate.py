"""Native reversible wiki byte transform and confidence-gated neural objective."""

import re

import torch
import torch.nn.functional as F


# Fixed format, not a dictionary fitted on the measured slice. Longest match wins.
PHRASES = (b"<page>", b"</page>", b"<title>", b"</title>", b"<revision>",
           b"</revision>", b"<timestamp>", b"</timestamp>", b"<contributor>",
           b"</contributor>", b"<username>", b"</username>", b"<id>", b"</id>",
           b"<text xml:space=\"preserve\">", b"</text>", b"<comment>", b"</comment>",
           b"&quot;", b"&amp;", b"&lt;", b"&gt;", b"[[", b"]]", b"{{", b"}}",
           b" the ", b" of ")
CODES = [bytes([i]) for i in range(1, 32) if i not in (9, 10, 13)]
ENCODE = dict(zip(PHRASES, CODES, strict=True))
DECODE = dict(zip(CODES, PHRASES, strict=True))
RESERVED = b"\0" + b"".join(CODES)
MATCH = re.compile(b"|".join(map(re.escape, sorted(PHRASES, key=len, reverse=True)))
                   + b"|[" + re.escape(RESERVED) + b"]")
UNMATCH = re.compile(b"\0[\\s\\S]?|[" + re.escape(b"".join(CODES)) + b"]")


def transform(data):
    return MATCH.sub(lambda m: ENCODE.get(m[0], b"\0" + m[0]), data)


def inverse(data):
    def expand(m):
        token = m[0]
        if token.startswith(b"\0"):
            if len(token) != 2 or token[1] not in RESERVED:
                raise ValueError("invalid literal escape")
            return token[1:]
        return DECODE[token]
    return UNMATCH.sub(expand, data)


def gated_nll(logits, targets, guess, confidence, threshold):
    """Return (head NLL, fixed NLL) in nats per nonpadding target; -100 is padding."""
    valid = targets != -100
    high = valid & (confidence >= threshold)
    hit = high & (targets == guess)
    miss = high & ~hit
    active = valid & ~hit
    selected = logits[active]
    excluded = F.one_hot(guess[active], num_classes=logits.size(-1)).bool() & miss[active].unsqueeze(-1)
    scores = selected.masked_fill(excluded, -torch.inf)
    n = valid.sum().clamp_min(1)
    head = F.cross_entropy(scores, targets[active], reduction="sum") / n
    fixed = (-confidence[hit].log().sum() - torch.log1p(-confidence[miss]).sum()) / n
    return head, fixed
