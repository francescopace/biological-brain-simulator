"""Resume training after a label-budget study, keeping both larger cohorts fixed.

The expanded calibration images belong to the original training history.
The former holdout becomes repeated validation. All previous rows, including
the former validation sets, stay out of the next training block.
"""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from examples import mnist_power_curve as curve, mnist_power_law as pilot
from examples.mnist_paper_fresh_evaluation import fresh_ids, pixel_hashes
from examples.mnist_paper_reference import class_average_predictions
from examples.mnist_power_curve_report import score_checkpoint
from examples.mnist_power_readout import _digest
from examples.training_checkpoint import atomic_json


def _study(folder, parent, start, seeds, budgets):
    plan = pilot.read(folder / "plan.json")
    report = pilot.read(folder / "summary.json")
    if (plan["current_sha256"] != parent or plan["checkpoint"] != start
            or report["plan_sha256"] != pilot.sha(folder / "plan.json")
            or any(r["seeds"] != seeds or r["budgets"] != budgets for r in (plan, report))):
        raise ValueError(f"Unrelated or changed study in {folder}")
    return plan, report


def _data(original, current, held, extra_per_class, split_seed):
    raw = pilot.fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff",
                             data_home=str(pilot.ROOT / ".sklearn_data"))
    x, y = raw.data[:60000], np.asarray(raw.target[:60000], dtype=np.int64)
    train = np.r_[original["train_ids"], original["extra_ids"]]
    valid = np.asarray(held["ids"])
    prior = np.concatenate([current[k + "_ids"] for k in ("train", "extra", "validation", "excluded")])
    if (valid.dtype.kind not in "iu" or valid.shape != (10 * held["per_class"],)
            or not len(valid) or not np.array_equal(original["train_ids"], current["train_ids"])
            or not np.isin(original["extra_ids"], current["excluded_ids"]).all()
            or len(np.unique(train)) != len(train)):
        raise ValueError("Invalid calibration or validation IDs")
    blocked = np.r_[prior, valid]
    if (np.unique(blocked).size != blocked.size or blocked.min() < 0 or blocked.max() >= len(y)
            or len(set(pixel_hashes(x[blocked]))) != len(blocked)):
        raise ValueError("Overlapping, duplicate or invalid previous MNIST rows")
    for data in (original, current):
        for part in ("train", "extra", "validation"):
            ids = data[part + "_ids"]
            if not np.array_equal(data[part + "_X"], x[ids]) or not np.array_equal(data[part + "_y"], y[ids]):
                raise ValueError("Original MNIST data changed")
    if _digest(x[valid].astype(float), y[valid], valid) != held["cohort_sha256"]:
        raise ValueError("Held-out MNIST rows changed")
    extra, _ = fresh_ids(x, y, blocked.tolist(), per_class=extra_per_class, seed=split_seed)
    rows = {"excluded_ids": prior[~np.isin(prior, train)]}
    for name, ids in (("train", train), ("validation", valid), ("extra", np.asarray(extra))):
        if not np.array_equal(np.bincount(y[ids], minlength=10), np.full(10, len(ids) // 10)):
            raise ValueError(f"Unbalanced {name} rows")
        rows[name + "_ids"], rows[name + "_X"], rows[name + "_y"] = ids, x[ids], y[ids]
    return rows


def _cached(folder, report, seed, state):
    path = folder / f"seed_{seed}.npz"
    if pilot.sha(path) != report["cache_sha256"][str(seed)]:
        raise ValueError(f"Changed response cache in {folder}")
    with np.load(path) as cache:
        if json.loads(str(cache["identity"])) != dict(state_sha256=state, seed=seed + 100000,
                                                     plan_sha256=report["plan_sha256"]):
            raise ValueError("Wrong model or study in response cache")
        return dict(cache)


def make_plan(first, source, labels, holdout, output, *, extra_per_class=1000, split_seed=20261221,
              save_every=1000, score_every=5000):
    if output.exists():
        raise FileExistsError(output)
    if min(extra_per_class, save_every, score_every) < 1 or split_seed < 0 or score_every % save_every:
        raise ValueError("Use positive sizes and score at a multiple of the save interval")
    early, original, first_hash = curve.load_plan(first)
    parent, current, digest = curve.load_plan(source)
    start, seeds = parent["milestones"][-1], parent["seeds"]
    budgets = [len(current["train_ids"]), early["milestones"][-1]]
    calibration, saved = _study(labels, digest, start, seeds, budgets)
    held, report = _study(holdout, digest, start, seeds, budgets)
    if (start != parent["start"] + len(current["extra_ids"]) or early["seeds"] != seeds
            or calibration["first_sha256"] != first_hash
            or calibration["extra_sha256"] != _digest(*(original["extra_" + k] for k in ("X", "y", "ids")))
            or held["calibration_sha256"] != pilot.sha(labels / "summary.json")
            or budgets[1] != budgets[0] + len(original["extra_ids"])):
        raise ValueError("Mismatched training, calibration or holdout history")
    data = _data(original, current, held, extra_per_class, split_seed)
    baseline, models = {}, {}
    for i, seed in enumerate(seeds):
        row = score_checkpoint(source, parent, current, digest, seed, start, verify=True)
        state = row["state"]
        added = _cached(labels, saved, seed, state)
        valid = _cached(holdout, report, seed, state)
        if any(not np.array_equal(added[k], original["extra_" + k]) for k in ("ids", "y")):
            raise ValueError("Calibration cache rows changed")
        with np.load(curve.sample_path(source, seed, start) / "responses.npz") as cached:
            spikes = np.vstack((cached["readout_spikes"], added["spikes"]))
        pred, assigned, _ = class_average_predictions(spikes, data["train_y"], valid["spikes"])
        if (not np.array_equal(assigned, saved["assignments"][i][1])
                or not np.array_equal(pred, report["predictions"][1][i])
                or np.mean(pred == data["validation_y"]) != report["per_seed"][1][i]):
            raise ValueError("Expanded baseline predictions or assignments changed")
        baseline[str(seed)] = dict(state=state, predictions=pred.tolist())
        models[seed] = curve.restore(source, parent, digest, seed, start)
        print(seed, start, "verified baseline", report["per_seed"][1][i], flush=True)

    total = start + len(data["extra_ids"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "curve"
        stage.mkdir()
        np.savez_compressed(stage / "data.npz", **data)
        sources = dict(parent["sources"])
        sources[Path(__file__).name] = pilot.sha(Path(__file__))
        plan = dict(parent, parent_sha256=digest, data_sha256=pilot.sha(stage / "data.npz"),
                    calibration_sha256=saved["plan_sha256"], holdout_sha256=report["plan_sha256"],
                    holdout_summary_sha256=pilot.sha(holdout / "summary.json"), sources=sources,
                    start=start, split_seed=split_seed, baseline=baseline,
                    checkpoints=[*range(start + save_every, total, save_every), total],
                    milestones=[*range(start + score_every, total, score_every), total])
        atomic_json(stage / "plan.json", plan)
        child = pilot.sha(stage / "plan.json")
        for seed, (model, progress) in models.items():
            model.save(curve.sample_path(stage, seed, start), dict(progress, plan_sha256=child))
        stage.rename(output)
    print(f"Planned {start} to {total} with {budgets[1]} labels and {len(data['validation_ids'])} validation rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "source", "labels", "holdout", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--extra-per-class", type=int, default=1000)
    parser.add_argument("--split-seed", type=int, default=20261221)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--score-every", type=int, default=5000)
    make_plan(**vars(parser.parse_args()))
