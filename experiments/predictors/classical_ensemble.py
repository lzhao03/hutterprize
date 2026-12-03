"""Five causal experts with fixed-share posterior weights. No learned checkpoint."""

import numpy as np

from .compare import CopyTable, PPMPredictor


class Ensemble:
    def __init__(self):
        self.ppm = PPMPredictor()
        self.copies = [CopyTable(width=k) for k in (4, 8)]
        self.skip = np.ones((256, 256), dtype=np.float64)
        self.totals = np.full(256, 256.0)
        self.weights = np.full(5, .2)

    def _experts(self, h, target=None):
        if target is None:
            ppm = np.full(256, 1 / 256)
            for order in range(min(4, len(h)) + 1):
                entry = self.ppm.tables[order].get(self.ppm._suffix(h, order))
                if entry and entry[0]:
                    n, counts = entry
                    d = len(counts)
                    ppm *= d / (n + d)
                    for s, count in counts.items():
                        ppm[s] += count / (n + d)
            uniform = np.full(256, 1 / 256)
        else:
            ppm = self.ppm.probability(h, target)
            uniform = 1 / 256
        arms = [ppm]
        for copy in self.copies:
            candidate = copy.get(h)
            if candidate is None:
                arms.append(ppm)
            elif target is None:
                p = .1 * ppm
                p[candidate] += .9
                arms.append(p)
            else:
                arms.append(.1 * ppm + .9 * (candidate == target))
        key = h[-2] if len(h) >= 2 else None
        lag = uniform if key is None else (
            self.skip[key] if target is None else self.skip[key, target]) / self.totals[key]
        arms.append(lag)
        # Local repetition with one unit of uniform prior mass.
        counts = np.bincount(np.frombuffer(h, dtype="u1"), minlength=256) if target is None else h.count(target)
        arms.append((uniform + counts) / (1 + len(h)))
        return np.asarray(arms)

    def distribution(self, history):
        return self.weights @ self._experts(history)

    def observe(self, history, symbol):
        joint = self.weights * self._experts(history, symbol)
        probability = joint.sum()
        self.weights = .99 * joint / probability + .01 / 5
        self.ppm.update(history, symbol)
        for copy in self.copies:
            copy.update(history, symbol)
        if len(history) >= 2:
            self.skip[history[-2], symbol] += 1
            self.totals[history[-2]] += 1
        return probability


def training_probabilities(data, context=256, group=32):
    """Record only C(actual) in original row order, using the codec's traversal."""
    state = Ensemble()
    result = np.empty(len(data), dtype=np.float32)
    for start in range(0, len(data), context * group):
        for t in range(context):
            for row in range(start, min(start + group*context, len(data)-t), context):
                i = row+t
                h = data[max(row, i-8):i]
                result[i] = state.observe(h, data[i])
    return result
