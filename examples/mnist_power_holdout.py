"""Verify both saved calibration budgets on a new, disjoint MNIST cohort."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from examples import lif_frozen, mnist_power_curve as curve, mnist_power_law as pilot
from examples.mnist_paper_fresh_evaluation import class_predictions
from examples.mnist_paper_reference import frozen_responses
from examples.mnist_power_confirmation import cohort
from examples.mnist_power_fast import _fingerprint, _verify
from examples.mnist_power_labels import _comparison
from examples.mnist_power_readout import _digest
from examples.mnist_replication_summary import paired_effect
from examples.training_checkpoint import atomic_json


def run(current, labels, output, *, per_class=500, split_seed=20261220, workers=1):
    plan, data, digest = curve.load_plan(current)
    calibration = pilot.read(labels / "plan.json")
    saved = pilot.read(labels / "summary.json")
    seeds, n = plan["seeds"], plan["milestones"][-1]
    if (calibration["current_sha256"] != digest or calibration["checkpoint"] != n
            or saved["plan_sha256"] != pilot.sha(labels / "plan.json")
            or saved["seeds"] != seeds or saved["budgets"] != calibration["budgets"]
            or calibration["frozen"] != _fingerprint()):
        raise ValueError("Mismatched calibration study")
    images, truth, ids = cohort(data, per_class=per_class, split_seed=split_seed)
    manifest = dict(current_sha256=digest, calibration_sha256=pilot.sha(labels / "summary.json"),
                    script_sha256=pilot.sha(Path(__file__)), per_class=per_class, split_seed=split_seed,
                    seeds=seeds, budgets=saved["budgets"], checkpoint=n, ids=ids.tolist(),
                    cohort_sha256=_digest(images, truth, ids))
    path = output / "plan.json"
    if path.exists():
        if pilot.read(path) != manifest:
            raise ValueError("Held-out evaluation plan changed")
    else:
        atomic_json(path, manifest)
    study = pilot.sha(path)
    summary = output / "summary.json"
    previous = pilot.read(summary) if summary.exists() else None

    def evaluate(item):
        i, seed = item
        model, _ = curve.restore(current, plan, digest, seed, n)
        state = model.state_digest()
        source = labels / f"seed_{seed}.npz"
        if pilot.sha(source) != saved["cache_sha256"][str(seed)]:
            raise ValueError("Calibration cache changed")
        with np.load(source) as rows:
            if json.loads(str(rows["identity"])) != dict(plan_sha256=saved["plan_sha256"],
                                                        state_sha256=state, seed=100000 + seed):
                raise ValueError("Calibration used another model")
        cache = output / f"seed_{seed}.npz"
        identity = dict(state_sha256=state, seed=100000 + seed, plan_sha256=study)
        if previous and (not cache.exists() or pilot.sha(cache) != previous["cache_sha256"][str(seed)]):
            raise ValueError("Held-out responses changed")
        if not cache.exists():
            result = lif_frozen.frozen_responses(model, images, ids, seed=identity["seed"])
            spikes, _, attempts = result
            probe = np.unique([0, attempts.argmax()])
            reference = frozen_responses(model, images[probe], ids[probe], seed=identity["seed"])
            _verify(reference, [value[probe] for value in result])
            if model.state_digest() != state:
                raise ValueError("Evaluation changed the model")
            with tempfile.TemporaryDirectory(dir=output) as temp:
                stage = Path(temp) / cache.name
                np.savez_compressed(stage, identity=json.dumps(identity), spikes=spikes, attempts=attempts,
                                    arrays_sha256=_digest(spikes, attempts))
                os.link(stage, cache)
        with np.load(cache) as rows:
            spikes = rows["spikes"]
            if (json.loads(str(rows["identity"])) != identity
                    or str(rows["arrays_sha256"]) != _digest(spikes, rows["attempts"])):
                raise ValueError("Invalid held-out cache")
        return [class_predictions(spikes, a) for a in saved["assignments"][i]]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        predictions = list(pool.map(evaluate, enumerate(seeds)))
    result = _comparison(predictions, truth)
    expanded = np.asarray(result["predictions"][1]) == truth
    result.update(plan_sha256=study, seeds=seeds, budgets=saved["budgets"],
                  cache_sha256={str(s): pilot.sha(output / f"seed_{s}.npz") for s in seeds},
                  expanded_accuracy_95_pct=paired_effect(expanded, truth)["conditional_image_bootstrap_95_pp"])
    if previous is None:
        atomic_json(summary, result)
    elif previous != result:
        raise ValueError("Stored held-out evaluation changed")
    print(result["mean_accuracy"], result["per_seed"], result["gain"], result["expanded_accuracy_95_pct"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("current", "labels", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--split-seed", type=int, default=20261220)
    parser.add_argument("--per-class", type=int, default=500)
    run(**vars(parser.parse_args()))
