"""Train uniform and learning-progress window samplers under equal wall-clock budgets."""

import argparse
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from .conditional_trial import BASE, BASE_SHA, digest, write_json
from .endpoint_trial import Arm, BATCH, SECONDS, SEED, WINDOW, as_long, synchronize
from .fast_train_panel import read_inputs, score
from .training_windows import dense_window_batch


@torch.inference_mode()
def window_costs(arm, ends):
    costs = []
    for start in range(0, len(ends), BATCH):
        x, y, g, _ = dense_window_batch(arm.data, arm.tags, ends[start:start+BATCH], WINDOW)
        target, tag = as_long(y, arm.device), as_long(g, arm.device)
        logits = arm.model(as_long(x, arm.device))
        index = tag.clamp_min(0).unsqueeze(-1)
        miss = (tag >= 0) & (target != tag) & (target != -100)
        fixed = logits.gather(-1, index).masked_fill(miss.unsqueeze(-1), -torch.inf)
        routed = logits.scatter(-1, index, fixed)
        labels = target.masked_fill(target == tag, -100)
        nll = F.cross_entropy(routed.transpose(1, 2), labels, reduction="none", ignore_index=-100)
        costs.extend((nll.sum(1) / ((target != -100).sum(1)*math.log(2))).cpu().tolist())
    return np.asarray(costs)


def run(out):
    _, data, tags = read_inputs()
    assert digest(BASE.read_bytes()) == BASE_SHA
    out.mkdir(exist_ok=False)
    init = torch.load(BASE, map_location="cpu", weights_only=True)
    cfg = dict(init["config"], context=WINDOW)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    names = ("uniform", "progress")
    states = {k: Arm(k, data, tags, np.flatnonzero(tags != data), init["model"], cfg, device, "window")
              for k in names}
    pool = np.sort(np.random.default_rng(7201).choice(len(data), size=256, replace=False))
    rng = np.random.default_rng(SEED+1)
    report = dict(raw_training_bytes=1_000_000, base_sha256=BASE_SHA, budget_seconds=SECONDS,
                  batch=BATCH, context=WINDOW, device=str(device), schedule="3 rounds, sampler rescores included",
                  candidate_windows=len(pool), candidate_seed=7201, candidate_sha256=digest(pool.astype("<i8")),
                  uniform_share=.5, priority="positive decrease of neural bits per all valid transformed tokens",
                  rescore_seconds=0., draws_from_priority=0, refresh=[], arms={})
    for arm in states.values():
        arm.step()
        arm.rewind(init["model"])
        synchronize(device)
    last = None
    for rnd in range(3):
        for key in (names if rnd % 2 == 0 else names[::-1]):
            arm = states[key]
            start = perf_counter()
            weights = None
            if key == "progress":
                now = window_costs(arm, pool)
                if last is not None:
                    gain = np.maximum(last-now, 0)
                    if gain.sum() > 0:
                        weights = gain/gain.sum()
                    report["refresh"].append(dict(round=rnd+1, improving=int((gain>0).sum()),
                        mean_signed_gain=float((last-now).mean()), max_gain=float(gain.max())))
                last = now
                report["rescore_seconds"] += perf_counter()-start
            while arm.seconds + perf_counter()-start < (rnd+1)*SECONDS/3:
                ends = None
                if weights is not None:
                    ends = arm.rng.integers(len(data), size=BATCH)
                    use = rng.random(BATCH) < .5
                    ends[use] = rng.choice(pool, size=int(use.sum()), p=weights)
                    report["draws_from_priority"] += int(use.sum())
                loss = arm.step(ends)
            arm.seconds += perf_counter()-start
            assert torch.isfinite(loss).item()
            print(key, rnd+1, arm.steps, round(arm.seconds,2), flush=True)
    for name, arm in states.items():
        directory = out/name
        directory.mkdir()
        path = directory/"model.pt"
        torch.save(dict(config=cfg, model=arm.model.cpu().state_dict()), path)
        report["arms"][name] = dict(seconds=arm.seconds, updates=arm.steps, windows=arm.num_windows,
                  supervised=arm.active, distinct_supervised=int(np.count_nonzero(arm.seen & (tags!=data))),
                  checkpoint_sha256=digest(path.read_bytes()))
    write_json(out/"training.json", report)
    score(out/"summary.json", run=out, arms=names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
