"""Plan another disjoint block of training from a completed power-law curve.

Verify the last model and its cached spike readout for each seed. The new
plan is self-contained and keeps all previous validation and training IDs
out of the next training block. Train and score with the usual curve tools.
"""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from examples import mnist_power_curve as curve, mnist_power_law as pilot
from examples.mnist_paper_fresh_evaluation import fresh_ids
from examples.mnist_power_curve_report import score_checkpoint
from examples.training_checkpoint import atomic_json


def _next_block(data, extra_per_class, split_seed):
    raw = pilot.fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff",
                             data_home=str(pilot.ROOT / ".sklearn_data"))
    x, y = raw.data[:60000], np.asarray(raw.target[:60000], dtype=np.int64)
    excluded = np.concatenate((data["excluded_ids"], data["extra_ids"]))
    blocked = np.concatenate((excluded, data["train_ids"], data["validation_ids"]))
    if len(np.unique(blocked)) != len(blocked) or blocked.min() < 0 or blocked.max() >= len(y):
        raise ValueError("Invalid or overlapping source rows")
    for part in ("train", "validation", "extra"):
        ids = data[part + "_ids"]
        if not np.array_equal(x[ids], data[part + "_X"]) or not np.array_equal(y[ids], data[part + "_y"]):
            raise ValueError("Source MNIST rows changed")
    extra, _ = fresh_ids(x, y, blocked.tolist(), per_class=extra_per_class, seed=split_seed)
    return dict(data, excluded_ids=excluded, extra_ids=np.asarray(extra), extra_X=x[extra], extra_y=y[extra])


def make_plan(source, output, *, extra_per_class=500, split_seed=20261217, interval=1000):
    if output.exists():
        raise FileExistsError(output)
    if min(extra_per_class, interval) < 1 or split_seed < 0:
        raise ValueError("Expected positive block and interval sizes and a nonnegative seed")
    parent, data, digest = curve.load_plan(source)
    start = parent["milestones"][-1]
    if parent["start"] + len(data["extra_ids"]) != start:
        raise ValueError("Source training length mismatch")
    budget = str(len(data["train_ids"]))
    models, baseline = {}, {}
    for seed in parent["seeds"]:
        row = score_checkpoint(source, parent, data, digest, seed, start, verify=True)
        models[seed] = curve.restore(source, parent, digest, seed, start)
        baseline[str(seed)] = {"state": row["state"], "predictions": row["results"]["budgets"][budget]["predictions"]}
    extended = _next_block(data, extra_per_class, split_seed)
    total = start + len(extended["extra_ids"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "curve"
        stage.mkdir()
        np.savez_compressed(stage / "data.npz", **extended)
        scripts = dict(parent["sources"])
        for path in (Path(__file__), Path(__file__).with_name("mnist_power_curve_report.py")):
            scripts[path.name] = pilot.sha(path)
        plan = dict(parent, parent_sha256=digest, data_sha256=pilot.sha(stage / "data.npz"),
                    sources=scripts, start=start, split_seed=split_seed, baseline=baseline,
                    milestones=[*range(start + interval, total, interval), total])
        atomic_json(stage / "plan.json", plan)
        child_digest = pilot.sha(stage / "plan.json")
        for seed, (model, progress) in models.items():
            model.save(curve.sample_path(stage, seed, start), dict(progress, plan_sha256=child_digest))
        stage.rename(output)
    print(f"Planned {start} to {total} images with {budget} fixed calibration labels, seeds {plan['seeds']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extra-per-class", type=int, default=500)
    parser.add_argument("--split-seed", type=int, default=20261217)
    parser.add_argument("--interval", type=int, default=1000)
    make_plan(**vars(parser.parse_args()))
