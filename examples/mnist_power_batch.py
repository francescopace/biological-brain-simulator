"""Extend a curve, reserving a separate confirmation cohort and scoring sparsely.

The model and scoring routines retain their historical source bindings. The
new plan records every save boundary separately from the scoring milestones.
"""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from examples import mnist_power_curve as curve, mnist_power_law as pilot
from examples.mnist_power_curve_report import score_checkpoint
from examples.mnist_power_extend import _next_block
from examples.training_checkpoint import atomic_json


def _reserve(confirmation, digest, data):
    path = confirmation / "plan.json"
    reserved = pilot.read(path)
    ids = reserved["ids"]
    if (reserved["extension"] != digest or pilot.read(confirmation / "summary.json")["plan_sha256"] != pilot.sha(path)
            or len(ids) != 10 * reserved["per_class"] or not ids or any(type(i) is not int or not 0 <= i < 60000 for i in ids)):
        raise ValueError("Invalid confirmation cohort or unrelated study")
    # _next_block checks unique IDs and also excludes pixel-level duplicates.
    return dict(data, excluded_ids=np.concatenate((data["excluded_ids"], ids)))


def make_plan(source, confirmation, output, *, extra_per_class=1000, split_seed=20261219,
              save_every=1000, score_every=5000):
    if output.exists():
        raise FileExistsError(output)
    if min(extra_per_class, save_every, score_every) < 1 or split_seed < 0 or score_every % save_every:
        raise ValueError("Use positive sizes and score at a multiple of the save interval")
    parent, data, digest = curve.load_plan(source)
    start = parent["milestones"][-1]
    if start != parent["start"] + len(data["extra_ids"]):
        raise ValueError("Invalid source length")
    budget = str(len(data["train_ids"]))
    reserved = _reserve(confirmation, digest, data)
    baseline, models = {}, {}
    for seed in parent["seeds"]:
        row = score_checkpoint(source, parent, data, digest, seed, start, verify=True)
        models[seed] = curve.restore(source, parent, digest, seed, start)
        baseline[str(seed)] = {"state": row["state"], "predictions": row["results"]["budgets"][budget]["predictions"]}
    extended = _next_block(reserved, extra_per_class, split_seed)
    total = start + len(extended["extra_ids"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "curve"
        stage.mkdir()
        np.savez_compressed(stage / "data.npz", **extended)
        scripts = dict(parent["sources"])
        scripts[Path(__file__).name] = pilot.sha(Path(__file__))
        plan = dict(parent, parent_sha256=digest, data_sha256=pilot.sha(stage / "data.npz"),
                    confirmation_sha256=pilot.sha(confirmation / "plan.json"), sources=scripts,
                    start=start, split_seed=split_seed, baseline=baseline,
                    checkpoints=[*range(start + save_every, total, save_every), total],
                    milestones=[*range(start + score_every, total, score_every), total])
        atomic_json(stage / "plan.json", plan)
        child_digest = pilot.sha(stage / "plan.json")
        for seed, (model, progress) in models.items():
            model.save(curve.sample_path(stage, seed, start), dict(progress, plan_sha256=child_digest))
        stage.rename(output)
    print(f"Training from {start} to {total} with {budget} calibration labels, scoring at {plan['milestones']}")


def train(output, seed, *, resume=False):
    plan, _, digest = curve.load_plan(output)
    if seed not in plan["seeds"]:
        raise ValueError("Unplanned seed")
    folder = curve.sample_path(output, seed, plan["start"]).parent
    saved = sorted(int(p.name[7:]) for p in folder.glob("sample_*"))
    expected = [plan["start"], *plan["checkpoints"]]
    if not saved or saved != expected[:len(saved)]:
        raise ValueError("Missing or unexpected checkpoint")
    if len(saved) > 1 and not resume:
        raise FileExistsError("Use --resume to continue a previous run")
    if saved == expected:
        return curve.restore(output, plan, digest, seed, saved[-1])
    for stop in expected[len(saved):]:
        # An explicit stop saves the full state even between scoring milestones.
        model, progress = curve.train(output, seed, resume=True, stop_after=stop)
        if progress["plan_sha256"] != digest:
            raise ValueError("Plan changed during training")
    return model, progress


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    create = modes.add_parser("plan")
    for name in ("source", "confirmation", "output"):
        create.add_argument("--" + name, type=Path, required=True)
    create.add_argument("--extra-per-class", type=int, default=1000)
    create.add_argument("--split-seed", type=int, default=20261219)
    create.add_argument("--save-every", type=int, default=1000)
    create.add_argument("--score-every", type=int, default=5000)
    worker = modes.add_parser("train")
    worker.add_argument("--output", type=Path, required=True)
    worker.add_argument("--seed", type=int, required=True)
    worker.add_argument("--resume", action="store_true")
    args = vars(parser.parse_args())
    (make_plan if args.pop("mode") == "plan" else train)(**args)
