"""Diagnose equal and purity votes on the shared, repeated 5k MNIST validation set."""

import argparse
from pathlib import Path

import numpy as np

from examples import mnist_power_law as pilot, mnist_vote as vote
from examples.mnist_paper_reference import class_average_predictions


def responses(train, labels, valid):
    """Reconstruct the digit scores and check the winners against both original votes."""
    plain, assigned, equal = class_average_predictions(train, labels, valid)
    preferred, gains = vote.weights(train, labels)
    if not np.array_equal(preferred, assigned):
        raise ValueError("Calibration changed the digit assignments")
    purity = np.zeros_like(equal)
    for digit in range(10):
        cells = assigned == digit
        if cells.any():
            purity[:, digit] = np.average(valid[:, cells], axis=1, weights=gains["purity"][cells])
    weighted = vote.predict(valid, assigned, gains["purity"])
    for scores, original in ((equal, plain), (purity, weighted)):
        if not np.array_equal(np.where(scores.max(1) > 0, scores.argmax(1), -1), original):
            raise ValueError("Inconsistent vote reconstruction")
    # One row per neuron. Calibration has the same number of images per digit.
    counts = np.stack([train[labels == k].sum(axis=0) for k in range(10)], axis=1)
    return {"equal": equal, "purity": purity}, counts


def selectivity(counts):
    """Pool neurons, giving each responsive cell equal weight regardless of spike count."""
    active = counts[counts.sum(1) > 0]
    shares = active / active.sum(1, keepdims=True)
    assigned = active.argmax(1)
    groups = []
    for digit in range(10):
        part = shares[assigned == digit]
        groups.append(dict(cells=len(part), mean_share=part.mean(0).tolist() if len(part) else None))
    return dict(by_assignment=groups, unassigned=len(counts) - len(active),
                mean_purity=float(shares.max(1).mean()) if len(shares) else None)


def diagnose(scores, truth):
    """Count only positive scores as candidates. Resolve ties by ascending digit."""
    scores, truth = np.asarray(scores, float), np.asarray(truth)
    if (truth.ndim != 1 or not truth.size or scores.shape != (len(truth), 10)
            or truth.dtype.kind not in "iu" or not np.isin(truth, range(10)).all()
            or not np.isfinite(scores).all() or (scores < 0).any()):
        raise ValueError("Invalid digit scores or labels")
    row = np.arange(len(truth))
    first, second = np.argsort(-scores, axis=1, kind="stable")[:, :2].T
    a, b = scores[row, first], scores[row, second]
    first = np.where(a > 0, first, -1)
    second = np.where(b > 0, second, -1)
    hit, runner = first == truth, second == truth
    missing = scores[row, truth] == 0
    pair = ((first == 4) & (truth == 9)) | ((first == 9) & (truth == 4))
    two = ((first == 4) & (second == 9)) | ((first == 9) & (second == 4))
    confusion = np.zeros((10, 11), int)
    np.add.at(confusion, (truth, first), 1)  # Final column contains abstentions.
    margin = np.divide(a - b, a + b, out=np.zeros_like(a), where=a > 0)
    # Include exact 1/10 margins even when averaging over digit groups rounds up.
    close = (a > 0) & (margin <= .10 + np.finfo(float).eps)
    return dict(n=len(truth), correct=int(hit.sum()), abstained=int((first == -1).sum()),
                confusion=confusion.tolist(), second=int(runner.sum()), missing=int(missing.sum()),
                lower=int((~(hit | runner | missing)).sum()), ties=int(((a == b) & (a > 0)).sum()),
                close=int(close.sum()), close_errors=int((close & ~hit).sum()),
                errors_49=int(pair.sum()), second_49=int((runner & pair).sum()),
                missing_49=int((missing & pair).sum()), candidates_49=int(two.sum()),
                correct_49=int((hit & two).sum()))


def run(compact, reference, output):
    models, data, source = vote.checkpoints(compact, 200)
    large, other, control = vote.checkpoints(reference, 400)
    if (pilot.read(compact / "plan.json")["parents"][-1] != control["plan_sha256"]
            or any(not np.array_equal(data[key], other[key]) for key in
                   ("train_ids", "train_y", "train_X", "validation_ids", "validation_y", "validation_X"))):
        raise ValueError("Expected matched calibration, validation and training history")
    truth = data["validation_y"]
    if not np.array_equal(np.bincount(truth), np.full(10, 500)):
        raise ValueError("Expected 500 validation images per digit")
    summary = dict(script=pilot.sha(Path(__file__)), vote=pilot.sha(Path(vote.__file__)),
                   seeds=list(vote.SEEDS), populations={})
    for width, networks, origin in ((200, models, source), (400, large, control)):
        runs, cells, scores = {}, [], {"equal": [], "purity": []}
        for seed in vote.SEEDS:
            _, train, valid = networks[seed]
            row, counts = responses(train, data["train_y"], valid)
            cells.append(counts)
            runs[str(seed)] = {method: diagnose(s, truth) for method, s in row.items()}
            for method in scores:
                scores[method].append(row[method])
        labels = np.tile(truth, len(vote.SEEDS))
        pooled = {method: diagnose(np.vstack(items), labels) for method, items in scores.items()}
        summary["populations"][str(width)] = dict(source=origin, runs=runs,
                                                 selectivity=selectivity(np.vstack(cells)), **pooled)
    vote.publish(output / "summary.json", summary)
    for width, result in summary["populations"].items():
        for method in ("equal", "purity"):
            print(width, method, {k: v for k, v in result[method].items() if k != "confusion"})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("compact", "reference", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
