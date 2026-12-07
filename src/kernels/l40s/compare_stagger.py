"""Attribute a whole-step graph trace to the paired loop visits and projections."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

SEPARATE = "staged_loop_stagger_separate"
SHARED = "staged_loop_stagger_shared"
SAME_VISIT = "staged_loop_same_visit_shared"
ALL_VISITS = "staged_loop_all_visits_shared"
VISIT = ("Ln1QkvReuse", "BalancedAttention", "OutResidual", "Ln2Forward", "MlpUpGelu", "MlpDownResidual")
PROJECTIONS = ("OutResidual", "MlpUpGelu", "MlpDownResidual")
Row = tuple[str, float, float, Any, str]


def read_regions(rows: list[Row], sequence: list[str],
                 compare: Callable[[dict[str, list[float]]], dict[str, Any]]) -> dict[str, Any]:
    arms = tuple(dict.fromkeys(sequence))
    starts = [i for i, row in enumerate(rows) if row[0] == "Init"] + [len(rows)]
    if len(starts) != len(sequence) + 1:
        raise ValueError(f"Found {len(starts) - 1} graph starts for {len(sequence)} replays")
    measures: dict[str, dict[str, list[float]]] = {}
    per_op: dict[str, dict[str, list[float]]] = {arm: {} for arm in arms}
    records = []
    for arm, begin, end in zip(sequence, starts[:-1], starts[1:], strict=True):
        step = rows[begin:end]
        head = next(i for i, row in enumerate(step) if row[0] == "Head")
        embed = next(i for i, row in enumerate(step) if row[0] == "Embed")
        last = next(row for row in reversed(step) if row[0] == "MeanLoss")
        forward = [r for r in step[embed + 1:head] if r[4] == "kernel"]
        visits = [forward[i:i + len(VISIT)] for i in range(0, len(forward), len(VISIT))]
        stagger = arm in (SEPARATE, SHARED)
        paired_indices = (3, 4) if stagger else (1, 2)
        if len(visits) != (8 if stagger else 6):
            raise ValueError(f"{arm}: unexpected forward launches {[r[0] for r in forward]}")
        paired = [r for i in paired_indices for r in visits[i]]
        for i, visit in enumerate(visits):
            expected = []
            for op in VISIT:
                prefix = ""
                shared = arm == ALL_VISITS or (i in paired_indices and arm in (SHARED, SAME_VISIT))
                if shared and op in PROJECTIONS:
                    prefix = "shared/"
                elif stagger and 0 < i < len(visits) - 1:
                    prefix = "group/"
                expected.append(prefix + op)
            actual = [r[0] for r in visit]
            if actual != expected:
                raise ValueError(f"{arm} visit {i}: expected {expected}, got {actual}")

        def end_us(row: Row) -> float:
            return row[1] + row[2]

        paired_us = {op: sum(r[2] for r in paired if r[0].split("/")[-1] == op) for op in PROJECTIONS}
        durations = dict(forward_span=end_us(step[head]) - step[0][1],
                         full_backward_span=end_us(last) - end_us(step[head]),
                         middle_forward_span=end_us(visits[-2][-1]) - visits[1][0][1],
                         paired_region_span=end_us(paired[-1]) - paired[0][1],
                         paired_projection_kernel_sum=sum(paired_us.values()))
        durations.update({f"paired_{op}_kernel_sum": value for op, value in paired_us.items()})
        if ALL_VISITS in arms:
            projection_totals = Counter()
            for i, visit in enumerate(visits):
                visit_projections = {op: row[2] for op, row in zip(VISIT, visit, strict=True) if op in PROJECTIONS}
                durations[f"visit_{i}_projection_kernel_sum"] = sum(visit_projections.values())
                durations.update({f"visit_{i}_{op}": value for op, value in visit_projections.items()})
                projection_totals.update(visit_projections)
            durations.update({f"all_visits_{op}_kernel_sum": value for op, value in projection_totals.items()})
            durations["all_visits_projection_kernel_sum"] = sum(projection_totals.values())
        for name, value in durations.items():
            measures.setdefault(name, {a: [] for a in arms})[arm].append(value / 1000)
        totals: Counter[str] = Counter()
        for name, _, dur, _, _ in step:
            if name:
                totals[name] += dur
        for name, total in totals.items():
            per_op[arm].setdefault(name, []).append(total / 1000)
        records.append(dict(arm=arm, paired_launches=[dict(op=r[0], offset_us=r[1]-paired[0][1],
                                                           duration_us=r[2]) for r in paired],
                            forward_launch_count=len(forward)))
    return dict(comparison={k: dict(samples_ms=v, **compare(v)) for k, v in measures.items()},
                per_op_samples_ms=per_op, records=records, trace_replays=len(sequence),
                boundary=("Forward spans Init start through Head completion. Backward spans Head completion "
                          "through MeanLoss completion. Middle spans all four middle applications. Paired "
                          "spans A3+B1 through A4+B2 on staggered arms, and full-batch visits 1 and 2 on "
                          "the controls, representing two full-batch visits' work in each case. Projection "
                          "sums cover the six attention-output, MLP-up and MLP-down launches there."))
