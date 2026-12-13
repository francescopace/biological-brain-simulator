"""Count and timing readouts fitted only on calibration spikes.

No simulator parameters, neuron assignments or test images are tuned here.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

from examples import lif_timing, mnist_vote as vote
from examples.mnist_replication_summary import paired_effect


# All frozen power-law checkpoints in this study use 350 ms / 0.0625 ms.
TICKS = 5600
TIMING = ("first", "latency", "early_rank", "late_rank", "early_time", "late_time", "halves")
SMOOTHING = 0.1
SHUFFLE_SEED = 20261226


class Timeline:
    """One event per row of the sparse tape, retaining ties at substep resolution."""

    def __init__(self, events, width, *, shuffle=None):
        self.counts = lif_timing.counts(events, width)
        self.width = width
        self.t = events["ticks"]
        if (self.t >= TICKS).any():
            raise ValueError("Spikes outside presentation")
        self.cells = events["cells"].copy()
        ptr = events["indptr"]
        self.row = np.repeat(np.arange(len(ptr)-1), np.diff(ptr))
        if shuffle is not None:
            rng = np.random.default_rng(shuffle)
            for a, b in zip(ptr[:-1], ptr[1:], strict=True):
                rng.shuffle(self.cells[a:b])
        # Average zero-based positions for ties, then scale each image to [0,1].
        first = np.r_[True, (np.diff(self.row) != 0) | (np.diff(self.t) != 0)]
        starts = np.flatnonzero(first)
        ends = np.r_[starts[1:], len(self.t)]
        mid = np.repeat((starts + ends - 1) / 2, ends - starts)
        self.rank = (mid - ptr[self.row]) / np.maximum(np.diff(ptr)[self.row]-1, 1)
        self.first = self.t == self.t[ptr[:-1]][self.row]

    def features(self, rule):
        """Assign spike evidence by latency, sequence position or time window."""
        n = self.width
        if rule == "count":
            return self.counts
        if rule == "halves":
            # Distinct cells for each half in the statistical readout only.
            k = self.cells + n * (self.t >= TICKS // 2)
            return np.bincount(self.row*2*n + k, minlength=len(self.counts)*2*n).reshape(-1, 2*n)
        if rule == "first":
            weight = self.first.astype(float)
        elif rule == "latency":
            first = np.full(self.counts.shape, TICKS)
            np.minimum.at(first, (self.row, self.cells), self.t)
            return np.where(first < TICKS, np.exp(-(first + 1) / 1600.), 0.)
        elif rule in ("early_rank", "late_rank", "early_time", "late_time"):
            position = self.rank if rule.endswith("rank") else (self.t + 1) / TICKS
            weight = np.exp((-2 if rule.startswith("early") else 2) * position)
            # Preserve total evidence per image. Only redistribute it in time.
            weight *= (self.counts.sum(1) / np.bincount(self.row, weight))[self.row]
        else:
            raise ValueError("Unknown timing rule")
        return np.bincount(self.row*n + self.cells, weight,
                           minlength=len(self.counts)*n).reshape(-1, n)


def log_frequencies(features, labels, smoothing=SMOOTHING):
    """Estimate per-digit frequencies over excitatory cells with additive smoothing."""
    labels = np.asarray(labels)
    if (features.ndim != 2 or not features.shape[1] or labels.shape != (len(features),)
            or not np.isfinite(features).all() or (features < 0).any()
            or labels.dtype.kind not in "iu" or not np.array_equal(np.unique(labels), np.arange(10))
            or not np.isfinite(smoothing) or smoothing <= 0):
        raise ValueError("Invalid features, labels or smoothing")
    totals = np.eye(10)[labels].T @ features + smoothing
    return np.log(totals / totals.sum(axis=1, keepdims=True)).T


def decode(train, labels, test, smoothing=SMOOTHING):
    if (test.ndim != 2 or test.shape[1] != train.shape[1]
            or not np.isfinite(test).all() or (test < 0).any()):
        raise ValueError("Invalid prediction features")
    scores = test @ log_frequencies(train, labels, smoothing)
    return np.where(test.sum(axis=1) > 0, scores.argmax(axis=1), -1)


def predictions(train, labels, test, width, seed, *, chosen=None):
    """Compare every rule on development data, only the locked rules on new rows."""
    a, b = Timeline(train, width), Timeline(test, width)
    preferred, gains = vote.weights(a.counts, labels)
    results = dict(purity=vote.predict(b.counts, preferred, gains["purity"]),
                   count=decode(a.counts, labels, b.counts))
    probe = LogisticRegression(C=1., max_iter=500)
    probe.fit(np.sqrt(a.counts), labels)
    if probe.n_iter_.max() >= probe.max_iter:
        raise ValueError("Diagnostic classifier did not converge")
    results["logistic"] = probe.predict(np.sqrt(b.counts))
    if chosen is None:
        results["binary"] = decode(a.counts > 0, labels, b.counts > 0)
    for rule in TIMING if chosen is None else (chosen,):
        if rule not in TIMING:
            raise ValueError("Timing candidate outside the search")
        results[rule] = decode(a.features(rule), labels, b.features(rule))
    if chosen is not None:
        perm_a = Timeline(train, width, shuffle=[SHUFFLE_SEED, seed, 0])
        perm_b = Timeline(test, width, shuffle=[SHUFFLE_SEED, seed, 1])
        results["shuffled"] = decode(perm_a.features(chosen), labels, perm_b.features(chosen))
    return results


def select(reports):
    """One timing rule for all seeds and both populations. Break ties in listed order."""
    means = {k: float(np.mean([r[k]["mean"] for r in reports.values()])) for k in TIMING}
    return max(means, key=means.get), means


def missing_support(train, labels, test, truth, pred):
    """Describe errors where the original vote had no active cell for the true class."""
    preferred, _ = vote.weights(train, labels)
    silent = ~np.any((test > 0) & (preferred == truth[:, None]), axis=1)
    if np.any(silent & (pred["purity"] == truth)):
        raise ValueError("An unsupported class won the original vote")
    return dict(unsupported=int(silent.sum()),
                recovered=int((silent & (pred["count"] == truth)).sum()))


def summarize(rows, truth, chosen=None):
    """Use the same images across networks for paired differences and intervals."""
    truth = np.asarray(truth)
    if (not rows or any(set(row) != set(rows[0]) for row in rows)
            or truth.ndim != 1 or not np.isin(truth, range(10)).all()):
        raise ValueError("Incompatible predictions")
    report, hits = {}, {}
    for method in rows[0]:
        pred = np.stack([r[method] for r in rows])
        if (pred.shape != (len(rows), len(truth)) or pred.dtype.kind not in "iu"
                or not np.isin(pred, range(-1, 10)).all()):
            raise ValueError("Invalid digit decisions")
        correct = pred == truth
        hits[method] = correct.astype(int)
        swaps = ((pred == 4) & (truth == 9)) | ((pred == 9) & (truth == 4))
        report[method] = dict(mean=float(correct.mean()), per_seed=correct.mean(1).tolist(),
                              correct=correct.sum(1).tolist(), swaps_49=int(swaps.sum()),
                              predictions=pred.tolist())
    if chosen is None:
        return report
    for name in ("purity", "count", chosen, "logistic"):
        report[name]["interval_pct"] = paired_effect(hits[name], truth)["conditional_image_bootstrap_95_pp"]
    for a, b in (("count", "purity"), (chosen, "count"), (chosen, "shuffled"),
                 ("logistic", "count"), (chosen, "purity")):
        report[a]["minus_"+b] = paired_effect(hits[a]-hits[b], truth)
    report["timing_confirmed"] = all(report[chosen]["minus_"+k]["registered_positive_criterion_met"]
                                      for k in ("count", "shuffled"))
    return report
