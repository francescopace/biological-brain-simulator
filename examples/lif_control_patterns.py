"""Label-free controls for the input patterns used at a guided birth event."""

import numpy as np

from examples.lif_recruitment import Window
from examples.mnist_paper_reference import poisson_tape


def patterns(arm, images, seed, start, event, config):
    """Draw a common pool from one ordered training window without coverage tests.

    Record global positions in draw order. Group selection breaks ties in
    training order. If groups run out, take distinct individual features in
    draw order using the same representation as the corresponding groups.
    """
    if arm not in ("single", "groups", "pixels"):
        raise ValueError("Unknown pattern control")
    if (not isinstance(images, np.ndarray) or images.ndim != 2 or not len(images)
            or images.shape[1] != config.n_input or images.dtype.kind not in "iuf"
            or not np.isfinite(images).all() or np.any(images < 0) or np.any(images > 255)
            or not images.any(axis=1).all()):
        raise ValueError("Expected nonzero training images with finite pixels in [0,255]")
    if not isinstance(event, dict):
        raise ValueError("Expected a guided birth event")
    values = (seed, start, event.get("position"), event.get("candidates"), event.get("added"))
    if any(not isinstance(x, (int, np.integer)) or isinstance(x, bool) or x < 0 for x in values):
        raise ValueError("Expected nonnegative integer seed, positions and counts")
    seed, start, end, count, k = map(int, values)
    if end != start + len(images) or not k <= count <= len(images):
        raise ValueError("Birth event does not match the training window")

    indices = np.random.default_rng([seed, start, 912]).permutation(len(images))[:count].tolist()
    stats = {"positions": [start + i for i in indices], "pool": count, "fallbacks": 0}
    if not k or arm == "single":
        return [images[i].astype(np.float64) for i in indices[:k]], stats

    features = {}
    for i in sorted(indices):
        if arm == "groups":
            # Match the first attempt in mnist_growth.present exactly.
            key = np.random.SeedSequence([seed, 0, start + i, 0])
            vector = poisson_tape(images[i], config, seed=key).sum(axis=0, dtype=np.float64)
        else:
            vector = images[i].astype(np.float64)
        norm = np.linalg.norm(vector)
        if norm:
            features[i] = vector / norm

    window = Window()
    window.candidates = list(features.values())
    selected = window.select(k)
    missing = k - len(selected)
    if missing:
        singles = [features[i] for i in indices if i in features]
        if len(singles) < missing:
            raise ValueError("Too few nonzero patterns in the sampled pool")
        selected.extend(singles[:missing])
        stats["fallbacks"] = missing
    return selected, stats
