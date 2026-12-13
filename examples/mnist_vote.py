"""Fit two spike-only voting rules on cached MNIST responses and confirm one.

The candidate weights use only the 5,000 labelled calibration examples.
Selection uses repeated validation. Confirmation uses new training-set rows.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from examples import lif_frozen, mnist_power_curve as curve, mnist_power_law as pilot
from examples.mnist_paper_reference import class_average_predictions, frozen_responses
from examples.mnist_power_confirmation import cohort
from examples.mnist_power_curve_report import score_checkpoint
from examples.mnist_power_fast import _fingerprint, _verify
from examples.mnist_power_readout import _digest
from examples.mnist_replication_summary import paired_effect
from examples.training_checkpoint import atomic_json


SEEDS = (301, 302, 303)
CHECKPOINT = 30_000
SPLIT_SEED = 20261222
CANDIDATES = ("purity", "fisher")


def weights(spikes, labels):
    """Return one nonnegative vote per neuron for its existing preferred digit."""
    spikes, labels = np.asarray(spikes, float), np.asarray(labels)
    if (spikes.ndim != 2 or labels.shape != (len(spikes),) or not np.isfinite(spikes).all()
            or (spikes < 0).any() or not np.array_equal(np.unique(labels), np.arange(10))):
        raise ValueError("Expected finite nonnegative spike counts for every digit")
    groups = [spikes[labels == k] for k in range(10)]
    if len({len(g) for g in groups}) != 1:
        raise ValueError("Expected a balanced calibration set")
    means = np.array([g.mean(axis=0) for g in groups])
    preferred = means.argmax(axis=0)
    preferred[means.max(axis=0) == 0] = -1
    purity = means.max(axis=0) / np.maximum(means.sum(axis=0), 1e-12)
    between = means.var(axis=0)
    within = np.mean([g.var(axis=0) for g in groups], axis=0)
    return preferred, {"purity": purity, "fisher": between / np.maximum(within, 1e-12)}


def predict(spikes, preferred, gain):
    """Normalize within each digit. Use equal votes if all its gains vanish."""
    spikes, preferred, gain = np.asarray(spikes), np.asarray(preferred), np.asarray(gain)
    if (spikes.ndim != 2 or preferred.shape != (spikes.shape[1],) or gain.shape != preferred.shape
            or not np.isin(preferred, range(-1, 10)).all() or not np.isfinite(gain).all()
            or (gain < 0).any() or not np.isfinite(spikes).all() or (spikes < 0).any()):
        raise ValueError("Invalid spikes, assignments or gains")
    scores = np.zeros((len(spikes), 10))
    for digit in range(10):
        mask = preferred == digit
        if mask.any():
            w = gain[mask]
            scores[:, digit] = np.average(spikes[:, mask], axis=1, weights=w if w.any() else None)
    return np.where(scores.max(axis=1) > 0, scores.argmax(axis=1), -1)


def ballots(train, labels, spikes, methods):
    plain, original, _ = class_average_predictions(train, labels, spikes)
    preferred, gains = weights(train, labels)
    if not np.array_equal(preferred, original):
        raise ValueError("Digit assignments changed")
    return {"equal": plain, **{k: predict(spikes, preferred, gains[k]) for k in methods}}


def compare(rows, truth):
    """Pair every image across readouts and seeds."""
    truth = np.asarray(truth)
    if not rows or truth.ndim != 1 or any(set(row) != set(rows[0]) for row in rows):
        raise ValueError("Inconsistent predictions")
    report = {}
    baseline = np.stack([r["equal"] for r in rows]) == truth
    for method in rows[0]:
        pred = np.stack([r[method] for r in rows])
        if (pred.shape != (len(rows), len(truth)) or pred.dtype.kind not in "iu"
                or not np.isin(pred, range(-1, 10)).all()):
            raise ValueError("Invalid predicted digits")
        hit = pred == truth
        confusion = np.zeros((10, 11), int)
        np.add.at(confusion, (np.broadcast_to(truth, pred.shape), pred), 1)
        record = dict(mean=float(hit.mean()), per_seed=hit.mean(axis=1).tolist(),
                      confusion=confusion.tolist(), predictions=pred.tolist())
        if method != "equal":
            record["minus_equal"] = paired_effect(hit.astype(int) - baseline, truth)
        report[method] = record
    return report


def checkpoints(source, size):
    """Verify the 30k checkpoints, calibration identity and archived reference scores."""
    plan, data, digest = curve.load_plan(source)
    if (tuple(plan["seeds"]) != SEEDS or plan["milestones"][-1] != CHECKPOINT
            or len(data["train_ids"]) != 5000 or len(data["validation_ids"]) != 5000):
        raise ValueError("Expected the three 30k models and their 5k calibration/validation sets")
    models, records = {}, {}
    for seed in SEEDS:
        score = score_checkpoint(source, plan, data, digest, seed, CHECKPOINT, verify=True)
        model, _ = curve.restore(source, plan, digest, seed, CHECKPOINT)
        if model.config.n_exc != size or model.state_digest() != score["state"]:
            raise ValueError("Unexpected checkpoint")
        path = curve.sample_path(source, seed, CHECKPOINT) / "responses.npz"
        with np.load(path) as cache:
            for key, part in (("readout", "train"), ("validation", "validation")):
                for field in ("ids", "y"):
                    if not np.array_equal(cache[key + "_" + field], data[part + "_" + field]):
                        raise ValueError("Cached IDs or labels differ from the study")
            models[seed] = model, cache["readout_spikes"], cache["validation_spikes"]
        records[str(seed)] = dict(state=score["state"], cache_sha256=score["results"]["cache_sha256"])
    return models, data, dict(plan_sha256=digest, records=records)


def publish(path, record):
    """Allow an exact replay but never replace a different study."""
    if path.exists():
        if pilot.read(path) != record:
            raise ValueError(f"Existing record differs at {path}")
    else:
        atomic_json(path, record)
    return pilot.sha(path)


def responses(path, model, images, ids, seed, plan_hash, expected=None):
    """Cache one frozen response per image and verify a sample against the reference."""
    identity = dict(state=model.state_digest(), seed=100000 + seed, plan=plan_hash)
    if expected is not None and (not path.exists() or pilot.sha(path) != expected):
        raise ValueError("Response file changed after scoring")
    if not path.exists():
        result = lif_frozen.frozen_responses(model, images, ids, seed=identity["seed"])
        spikes, _, attempts = result
        sample = np.unique([0, attempts.argmax(), len(ids) - 1])
        ref = frozen_responses(model, images[sample], ids[sample], seed=identity["seed"])
        _verify(ref, [a[sample] for a in result])
        if model.state_digest() != identity["state"]:
            raise ValueError("Inference changed a frozen network")
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / path.name
            np.savez_compressed(staged, identity=json.dumps(identity), spikes=spikes, attempts=attempts,
                                digest=_digest(ids, spikes, attempts))
            os.link(staged, path)
    with np.load(path) as cache:
        spikes, attempts = cache["spikes"], cache["attempts"]
        if (json.loads(str(cache["identity"])) != identity or spikes.shape != (len(ids), model.config.n_exc)
                or str(cache["digest"]) != _digest(ids, spikes, attempts)):
            raise ValueError("Mismatched frozen response file")
    return spikes


def selection(models, data, source_id):
    rows = [ballots(train, data["train_y"], valid, CANDIDATES) for _, train, valid in models.values()]
    scores = compare(rows, data["validation_y"])
    chosen = max(CANDIDATES, key=lambda k: scores[k]["mean"])
    return dict(source=source_id, seeds=list(SEEDS), scores=scores, candidate=chosen,
                script=pilot.sha(Path(__file__)), backend=_fingerprint(), split_seed=SPLIT_SEED,
                criterion="Each seed gains and the paired 95% lower bound exceeds zero")


def run(source, output, workers):
    if workers < 1:
        raise ValueError("Choose positive workers")
    models, data, source_id = checkpoints(source, 400)
    selected = selection(models, data, source_id)
    chosen = selected["candidate"]
    locked = publish(output / "selection.json", selected)
    print("Repeated validation", {k: v["mean"] for k, v in selected["scores"].items()},
          "selected", chosen, flush=True)
    images, truth, ids = cohort(data, per_class=500, split_seed=SPLIT_SEED)
    manifest = dict(selection_sha256=locked, ids=ids.tolist(), data_sha256=_digest(images, truth, ids))
    digest = publish(output / "plan.json", manifest)
    summary = output / "summary.json"
    previous = pilot.read(summary) if summary.exists() else None

    def evaluate(seed):
        model, train, _ = models[seed]
        path = output / f"seed_{seed}.npz"
        expected = previous["cache_sha256"][str(seed)] if previous else None
        spikes = responses(path, model, images, ids, seed, digest, expected)
        print("Verified confirmation responses", seed, flush=True)
        return ballots(train, data["train_y"], spikes, [chosen])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        scores = compare(list(pool.map(evaluate, SEEDS)), truth)
    gain = scores[chosen]["minus_equal"]
    adopted = chosen if gain["registered_positive_criterion_met"] else "equal"
    if locked != pilot.sha(output / "selection.json") or digest != pilot.sha(output / "plan.json"):
        raise ValueError("Selection or confirmation plan changed")
    report = dict(plan_sha256=digest, scores=scores, adopted=adopted,
                  cache_sha256={str(s): pilot.sha(output / f"seed_{s}.npz") for s in SEEDS})
    publish(summary, report)
    print("Confirmation", {k: v["mean"] for k, v in scores.items()}, gain, "adopted", adopted)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    run(**vars(parser.parse_args()))
