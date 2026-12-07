"""Summarize per-CTA clock brackets from the B200 shared-LayerNorm QKV probe."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import product
from math import ceil, floor
from statistics import fmean
from struct import Struct
from typing import Any


def _distribution(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)

    def percentile(q: float) -> float:
        idx = q * (len(ordered) - 1)
        left, right = floor(idx), ceil(idx)
        return ordered[left] + (idx - left) * (ordered[right] - ordered[left])

    return {"mean": fmean(ordered), "min": ordered[0], "p10": percentile(.1),
            "p50": percentile(.5), "p90": percentile(.9), "max": ordered[-1]}


@dataclass
class _Samples:
    cycles: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    ns: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    flags: dict[str, list[bool]] = field(default_factory=lambda: defaultdict(list))

    def add(self, metrics: dict[str, int], flags: dict[str, bool], ns_per_cycle: float) -> None:
        for name, cycles in metrics.items():
            self.cycles[name].append(cycles)
            self.ns[name].append(cycles * ns_per_cycle)
        for name, flag in flags.items():
            self.flags[name].append(flag)

    def summarize(self) -> dict[str, Any]:
        return {
            "cycles": {name: _distribution(v) for name, v in self.cycles.items()},
            "ns": {name: _distribution(v) for name, v in self.ns.items()},
            "frequency": {k: {"true": sum(v), "count": len(v), "fraction": fmean(v)} for k, v in self.flags.items()},
        }


class _Panel:
    def __init__(self, values: tuple[int, ...], *, terminal: bool) -> None:
        (self.weight_lower, self.weight_upper, self.mma_lower, self.mma_upper, self.enter, self.weight_seen,
         self.issue_before, self.issue_after, self.last_commit, self.done_seen, self.release) = values[:11]
        self.reads = values[11:19]
        self.finishes = values[19:27]
        if not (0 < self.enter <= self.weight_seen <= self.issue_before <= self.issue_after
                <= self.last_commit <= self.done_seen <= self.release):
            raise ValueError(f"Invalid issuer event order: {values[:11]}")
        if (not all(0 < read <= finish for read, finish in zip(self.reads, self.finishes, strict=True))
                or self.finishes[0] > self.release or (not terminal and max(self.finishes) > self.release)):
            raise ValueError(f"Invalid consumer events: {self.reads} {self.finishes} {self.release}")


def _gate_bounds(prior: _Panel, current: _Panel, offset: tuple[int, int] = (0, 0)) -> tuple[int, int]:
    # An issuer's successful original wait can give an earlier upper bound than the
    # independent observer's poll. An absent failed poll contributes no lower bound.
    if not prior.mma_upper or not current.weight_upper:
        raise ValueError("Missing independent ready observation")
    low = max(prior.issue_before, prior.mma_lower + offset[0], current.weight_lower + offset[0])
    high = max(min(prior.mma_upper + offset[1], prior.done_seen), min(current.weight_upper + offset[1], current.weight_seen))
    if low > high:
        raise ValueError(f"Inverted operand-ready bounds {low}..{high}")
    return low, high


def _transition(prior: _Panel, current: _Panel, reused: _Panel | None, observing: bool,
                samples: _Samples, ns_per_cycle: float, worker_hi: list[int], observer_offset: tuple[int, int]) -> None:
    last_finish = max(prior.finishes)
    metrics = {
        "prior_done_seen_to_issue": current.issue_before - prior.done_seen,
        "first_weight_wait_on_issuer": current.weight_seen - current.enter,
        "weight_seen_to_first_mma": current.issue_before - current.weight_seen,
        "first_mma_clock_bracket": current.issue_after - current.issue_before,
        "prior_panel_last_consumer_finish_minus_issue": last_finish - current.issue_after,
    }
    flags = {"issued_before_prior_panel_all_consumers_finished": current.issue_after < last_finish}
    if reused is not None:
        last_read, finish = max(reused.reads), max(reused.finishes)
        read_upper = max(reused.reads[0], *(t + shift for t, shift in zip(reused.reads[1:], worker_hi, strict=True)))
        finish_upper = max(reused.finishes[0], *(t + shift for t, shift in zip(reused.finishes[1:], worker_hi, strict=True)))
        metrics.update({
            "last_read_to_first_issue_before_raw": current.issue_before - last_read,
            "last_read_to_first_issue_after_raw": current.issue_after - last_read,
            "last_read_to_first_issue_lower_aligned": current.issue_before - read_upper,
            "last_read_to_first_issue_upper_aligned": current.issue_after - reused.reads[0],
            "issuer_read_minus_last_other_read_raw": reused.reads[0] - max(reused.reads[1:]),
            "issuer_read_to_issuer_finish": reused.finishes[0] - reused.reads[0],
            "issuer_finish_to_first_issue_before": current.issue_before - reused.finishes[0],
            "issuer_finish_to_first_issue_after": current.issue_after - reused.finishes[0],
            "other_consumer_wait_upper_aligned": finish_upper - reused.finishes[0],
            "reused_slot_last_read_to_last_consumer_finish": finish - last_read,
            "issuer_warp_finish_to_last_consumer_finish": finish - reused.finishes[0],
            "reused_slot_last_consumer_finish_to_barrier_release": reused.release - finish,
            "reused_slot_barrier_release_to_next_issue": current.issue_before - reused.release,
            "reused_slot_barrier_release_to_prior_done_seen": prior.done_seen - reused.release,
        })
        flags["issuer_warp_last_to_read_reused_slot"] = reused.reads[0] == last_read
        flags["issuer_warp_definitely_last_to_read_aligned"] = reused.reads[0] == read_upper
        flags["issuer_warp_last_to_finish_reused_slot"] = reused.finishes[0] == finish
    if observing:
        low, high = _gate_bounds(prior, current)
        aligned_low, aligned_high = _gate_bounds(prior, current, observer_offset)
        mma_high = min(prior.mma_upper, prior.done_seen)
        weight_high = min(current.weight_upper, current.weight_seen)
        metrics.update({
            "ready_to_issue_lower_aligned": current.issue_before - aligned_high,
            "ready_to_issue_upper_aligned": current.issue_after - aligned_low,
            "ready_uncertainty": high - low,
            "ready_to_issue_lower": max(0, current.issue_before - high),
            "ready_to_issue_upper": max(0, current.issue_after - low),
        })
        flags["first_weight_definitely_ready_before_prior_mma"] = weight_high < prior.mma_lower
        flags["prior_mma_definitely_ready_before_first_weight"] = mma_high < current.weight_lower
        flags["definitely_ready_before_first_mma"] = high < current.issue_before
        if reused is not None:
            last_read, finish = max(reused.reads), max(reused.finishes)
            after_read = max(high, last_read)
            before_read = max(low, last_read)
            # Compare with the measured completion of the *last TMEM read* in the slot,
            # not the completion of that panel's later stores. All durations are CTA-local.
            metrics.update({
                "post_read_ready_to_issue_lower": max(0, current.issue_before - after_read),
                "post_read_ready_to_issue_upper": max(0, current.issue_after - before_read),
                "post_read_ready_to_issue_lower_aligned": current.issue_before - max(aligned_high, read_upper),
                "post_read_ready_to_issue_upper_aligned": current.issue_after - max(aligned_low, reused.reads[0]),
                "operands_ready_before_issuer_last_read_lower_aligned": reused.reads[0] - aligned_high,
                "post_read_ready_to_last_finish_lower": max(0, finish - after_read),
                "post_read_ready_to_last_finish_upper": max(0, finish - before_read),
                "post_read_ready_to_issuer_warp_finish_lower": max(0, reused.finishes[0] - after_read),
                "post_read_ready_to_issuer_warp_finish_upper": max(0, reused.finishes[0] - before_read),
                "issuer_finished_waiting_for_other_consumers_lower": max(0, finish - max(after_read, reused.finishes[0])),
                "issuer_finished_waiting_for_other_consumers_upper": max(0, finish - max(before_read, reused.finishes[0])),
                "post_read_ready_to_barrier_release_lower": max(0, reused.release - after_read),
                "post_read_ready_to_barrier_release_upper": max(0, reused.release - before_read),
                "after_finish_and_ready_to_issue_lower": max(0, current.issue_before - max(high, finish)),
                "after_finish_and_ready_to_issue_upper": max(0, current.issue_after - max(low, finish)),
            })
            for name, event in (("last_read", last_read), ("last_finish", finish), ("barrier_release", reused.release)):
                flags[f"operands_definitely_ready_before_reused_slot_{name}"] = high < event
                flags[f"operands_possibly_ready_before_reused_slot_{name}"] = low < event
            flags["operands_definitely_ready_before_reused_slot_last_read"] = high < reused.reads[0]
            flags["operands_definitely_ready_before_reused_slot_last_read_aligned"] = aligned_high < reused.reads[0]
            flags["positive_post_read_ready_to_issue_lower"] = after_read < current.issue_before
    samples.add(metrics, flags, ns_per_cycle)


def summarize_panel_intervals(raw: bytes, trace: dict[str, Any]) -> dict[str, Any]:
    """Return cycle and calibrated ns distributions and conservative readiness counts."""
    modes = trace["modes"]
    header = "entry ns_begin norm_begin local_norm_end dsm_issued peer_seen norm_ready exit ns_end clock_pair".split()
    panel = ("weight_lower weight_upper mma_lower mma_upper weight_enter weight_seen first_issue_before "
             "first_issue_after last_commit done_seen barrier_release").split()
    panel += [f"{kind}{warp}" for kind in ("read_done", "finish") for warp in range(8)]
    names = header + [f"{stage}_{stamp}" for stage in "qkv" for stamp in panel]
    if (trace["dtype"] != "uint64_le" or trace["layout"] != "round,mode,input,CTA,word"
            or modes != ["light", "observer"] or trace["words"] != len(names) or trace["names"] != names):
        raise ValueError("Unknown B200 issue trace layout")
    if min(trace[k] for k in ("rounds", "inputs", "ctas")) <= 0:
        raise ValueError("Empty B200 issue trace dimension")
    record = Struct(f"<{trace['words']}Q")
    count = trace["rounds"] * len(modes) * trace["inputs"] * trace["ctas"]
    if len(raw) != record.size * count:
        raise ValueError(f"Expected {count * record.size} trace bytes, received {len(raw)}")
    result: dict[str, dict[str, _Samples]] = {mode: defaultdict(_Samples) for mode in modes}
    clocks: dict[str, list[float]] = defaultdict(list)
    coordinates = product(range(trace["rounds"]), modes, range(trace["inputs"]), range(trace["ctas"]))
    for (_, mode, _, _), values in zip(coordinates, record.iter_unpack(raw), strict=True):
        (entry, ns_begin, norm_begin, local_norm_end, dsm_issued, peer_seen, norm_ready,
         exit_clock, ns_end, clock_pair) = values[:10]
        if not (0 < entry <= norm_begin <= local_norm_end <= dsm_issued <= peer_seen <= norm_ready
                < exit_clock <= clock_pair and 0 < ns_begin < ns_end):
            raise ValueError(f"Inconsistent handoff or clock stamps: {values[:10]}")
        ns_per_cycle = (ns_end - ns_begin) / (exit_clock - entry)
        clocks[mode].append(1 / ns_per_cycle)
        q, k, v = (_Panel(values[start:start + 27], terminal=start == 64) for start in (10, 37, 64))
        if not (norm_ready <= q.issue_before and q.release <= k.done_seen and k.release <= v.done_seen and v.release <= exit_clock):
            raise ValueError("Timestamps contradict the issuing warp's inter-panel order")
        groups = result[mode]
        # Express each sibling warp's stamps on the issuer's clock. Only Q/K
        # rendezvous constrain the upper offsets here; the terminal V handoff
        # has apparent inversions across warps, which we retain and report.
        worker_hi = [min(panel.release - panel.finishes[warp] for panel in (q, k)) for warp in range(1, 8)]
        offset = (0, 0)
        if mode == "observer":
            # Physical completions follow first issue/fetch and precede the
            # issuer's successful wait. These causal bounds do not rely on
            # agreement between the observer's clock and the issuer's clock.
            panels = (q, k, v)
            obs_low = max(max(x.issue_before - x.mma_upper for x in panels),
                          max(t - x.weight_upper for t, x in zip((entry, q.issue_before, k.issue_before), panels, strict=True)))
            late_bounds = ([x.done_seen - x.mma_lower for x in panels if x.mma_lower]
                           + [x.weight_seen - x.weight_lower for x in panels if x.weight_lower])
            if not late_bounds:
                raise ValueError("Missing failed independent polls for clock offset sensitivity")
            obs_high = min(late_bounds)
            if obs_low > obs_high:
                raise ValueError("Inverted observer clock offset bounds")
            offset = obs_low, obs_high
        signed_v_gap = v.release - max(v.finishes)
        groups["clock_checks"].add({
            "terminal_release_minus_last_finish_raw": signed_v_gap,
            "terminal_release_minus_issuer_finish": v.release - v.finishes[0],
            "q_release_minus_last_finish_raw": q.release - max(q.finishes),
            "k_release_minus_last_finish_raw": k.release - max(k.finishes),
        }, {"terminal_cross_warp_inversion": signed_v_gap < 0}, ns_per_cycle)
        groups["startup"].add({
            "entry_to_norm_begin": norm_begin - entry, "local_norm": local_norm_end - norm_begin,
            "local_norm_end_to_dsm_issued": dsm_issued - local_norm_end,
            "dsm_issued_to_peer_seen": peer_seen - dsm_issued,
            "peer_seen_to_norm_ready": norm_ready - peer_seen,
            "entry_to_norm_ready": norm_ready - entry, "norm_ready_to_first_issue": q.issue_before - norm_ready,
            "entry_to_first_issue": q.issue_before - entry, "first_issue_to_exit": exit_clock - q.issue_before,
            "total_cta": exit_clock - entry, "clock_pair": clock_pair - exit_clock,
        }, {}, ns_per_cycle)
        _transition(q, k, None, mode == "observer", groups["Q_to_K"], ns_per_cycle, worker_hi, offset)
        _transition(k, v, q, mode == "observer", groups["K_to_V"], ns_per_cycle, worker_hi, offset)
    return {
        mode: {"record_count": len(clocks[mode]), "clock_GHz": _distribution(clocks[mode]),
               "clock_interpretation": ("Direct clock64 values use per-SM cycles. Metrics ending in aligned "
                                        "are an optional fixed inter-warp clock-offset sensitivity analysis "
                                        "constrained by Q/K rendezvous and issuer/observer readiness witnesses. "
                                        "The terminal V handoff is excluded from those constraints."),
               **{name: samples.summarize() for name, samples in groups.items()}}
        for mode, groups in result.items()
    }
