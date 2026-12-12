"""Recruit new LIF cells for recurring input spike patterns with weak coverage.

Thresholds are pilot hypotheses. Only the first presentation of each image
contributes. Counts are normalized to reduce sensitivity to stroke intensity.
"""

import numpy as np


class Window:
    """Keep low-coverage patterns for one bounded observation interval."""

    def __init__(self):
        self.candidates = []

    def observe(self, tape, exc, weights):
        counts = tape.sum(axis=0, dtype=np.float64)
        norm = np.linalg.norm(counts)
        if not norm:
            return
        pattern = counts / norm
        # A silent response provides no coverage. Otherwise give credit to
        # the best matching cell among those that actually fired.
        active = weights[:, exc > 0]
        if active.size:
            similarity = (pattern @ active) / np.maximum(np.linalg.norm(active, axis=0), 1e-12)
            if similarity.max() >= .60:
                return
        self.candidates.append(pattern)

    def select(self, limit):
        """Greedily cover disjoint groups of at least three similar inputs."""
        if not self.candidates or limit <= 0:
            return []
        x = np.stack(self.candidates)
        nearby = x @ x.T >= .65
        selected = []
        for _ in range(limit):
            support = nearby.sum(axis=1)
            center = support.argmax()
            if support[center] < 3:
                break
            members = nearby[center].copy()
            selected.append(x[members].mean(axis=0))
            nearby[members, :] = False
            nearby[:, members] = False
        return selected

    @staticmethod
    def imprint(weights, patterns, weight_max):
        """Bias fresh random columns toward spike centroids before STDP."""
        x = np.stack(patterns, axis=1)
        x *= weights.sum(axis=0) / x.sum(axis=0)
        return np.minimum(.65 * weights + .35 * x, weight_max)
