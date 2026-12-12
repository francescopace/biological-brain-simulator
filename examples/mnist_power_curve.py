"""Extend a frozen-validation pilot from its lower-rate power-law checkpoints.

Only the original training rows are labelled for readout. Additional images
are disjoint from both validation sets. Continue the simulator clock, traces,
weights and thresholds. The continued model now controls its own retries.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from examples import mnist_power_law as pilot
from examples.mnist_paper_fresh_evaluation import fresh_ids
from examples.mnist_paper_reference import PowerLawConfig, ReferenceNetwork, class_average_predictions
from examples.training_checkpoint import array_digest, atomic_json


def sample_path(output, seed, completed):
    return output / f"seed_{seed}" / f"sample_{completed:09d}"


def _initial(rates, validation, anchor, plan, data, digest, seed):
    folder = rates / f"seed_{seed}"
    record = pilot.read(folder / "summary.json")
    meta = record["metadata"]
    model = ReferenceNetwork.load(folder / "checkpoint", meta)
    config = replace(PowerLawConfig(**plan["config"]), power_eta=anchor["eta"])
    stored = [m for m in anchor["models"] if m["arm"] == "lower_rate" and m["seed"] == seed]
    if (meta["plan_sha256"] != digest or meta["seed"] != seed or model.config != config
            or len(stored) != 1 or stored[0]["state"] != model.state_digest()
            or pilot.sha(folder / "responses.npz") != record["results"]["cache_sha256"]):
        raise ValueError("Unexpected lower-rate checkpoint or calibration data")
    with np.load(folder / "responses.npz") as calibration, np.load(validation / f"{seed}-lower_rate.npz") as previous:
        for key in ("ids", "y"):
            if not np.array_equal(calibration["readout_" + key], data["train_" + key]):
                raise ValueError("Expected calibration on the entire original training set")
        pred, assigned, _ = class_average_predictions(
            calibration["readout_spikes"], data["train_y"], previous["spikes"])
        if assigned.tolist() != stored[0]["assignments"] or not np.array_equal(pred, previous["predictions"]):
            raise ValueError("Previous validation predictions do not replay")
    return model, pred


def make_plan(source, rates, validation, output, *, extra_per_class=400, split_seed=20261216, interval=1000):
    plan, data, digest = pilot.load_plan(source, training=True)
    anchor = pilot.read(validation / "plan.json")
    start = len(data["train_ids"])
    if (anchor["plan_sha256"] != digest or anchor["budget"] != start or plan["epochs"] != 1
            or plan["normalize_power"] or min(extra_per_class, interval) < 1):
        raise ValueError("Expected a single-pass source with all original labels and positive sizes")
    if output.exists():
        raise FileExistsError(output)
    with np.load(validation / "cohort.npz") as cohort:
        images, labels, ids = (cohort[k] for k in ("images", "labels", "ids"))
    if array_digest(images, labels, ids) != anchor["cohort_sha256"]:
        raise ValueError("Changed validation cohort")
    raw = pilot.fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff",
                             data_home=str(pilot.ROOT / ".sklearn_data"))
    x, y = raw.data[:60000], np.asarray(raw.target[:60000], dtype=np.int64)
    blocked = np.concatenate([data["train_ids"], data["validation_ids"], ids])
    if (len(np.unique(blocked)) != len(blocked) or blocked.min() < 0 or blocked.max() >= len(y)
            or not np.array_equal(images, x[ids]) or not np.array_equal(labels, y[ids])
            or any(not np.array_equal(data[k + "_X"], x[data[k + "_ids"]])
                   or not np.array_equal(data[k + "_y"], y[data[k + "_ids"]]) for k in ("train", "validation"))):
        raise ValueError("Overlapping or changed MNIST rows")
    extra, _ = fresh_ids(x, y, blocked.tolist(), per_class=extra_per_class, seed=split_seed)
    total = start + len(extra)
    models, baseline = {}, {}
    for seed in plan["seeds"]:
        model, predictions = _initial(rates, validation, anchor, plan, data, digest, seed)
        models[seed] = model
        baseline[str(seed)] = {"state": model.state_digest(), "predictions": predictions.tolist()}
    output.mkdir(parents=True)
    np.savez_compressed(output / "data.npz", train_X=data["train_X"], train_y=data["train_y"],
                        train_ids=data["train_ids"], validation_X=images, validation_y=labels, validation_ids=ids,
                        excluded_ids=data["validation_ids"], extra_X=x[extra], extra_ids=extra, extra_y=y[extra])
    scripts = {k: pilot.sha(Path(__file__).with_name(k)) for k in
               (*pilot.SOURCES, "mnist_paper_fresh_evaluation.py", Path(__file__).name)}
    atomic_json(output / "plan.json", {
        "source_sha256": digest, "validation_sha256": pilot.sha(validation / "plan.json"),
        "data_sha256": pilot.sha(output / "data.npz"), "sources": scripts,
        "backend": plan["backend"], "numpy": plan["numpy"], "split_seed": split_seed,
        "seeds": plan["seeds"], "baseline": baseline, "eta": anchor["eta"], "start": start,
        "milestones": [*range(start + interval, total, interval), total],
        "primary": "Final minus initial accuracy on the same validation rows with the same labelled training IDs",
    })
    for seed, model in models.items():
        steps = _steps(model)
        attempts, remainder = divmod(model.step_count, steps)
        if remainder or attempts < start:
            raise ValueError("Unexpected starting clock")
        model.save(sample_path(output, seed, start), {"plan_sha256": pilot.sha(output / "plan.json"),
                   "seed": seed, "completed": start, "attempts": attempts})
        print(seed, start, "baseline", float((np.asarray(baseline[str(seed)]["predictions"]) == labels).mean()))


def _steps(model):
    c = model.config
    return round(c.presentation_ms / c.dt) + round(c.rest_ms / c.dt)


def load_plan(output):
    plan = pilot.read(output / "plan.json")
    if plan["backend"] != pilot.backend() or plan["numpy"] != np.__version__:
        raise ValueError("Restore the planned backend and NumPy version")
    for name, digest in plan["sources"].items():
        if pilot.sha(Path(__file__).with_name(name)) != digest:
            raise ValueError(f"Changed source {name}")
    if pilot.sha(output / "data.npz") != plan["data_sha256"]:
        raise ValueError("Changed curve data")
    with np.load(output / "data.npz") as data:
        return plan, dict(data), pilot.sha(output / "plan.json")


def restore(output, plan, digest, seed, completed):
    folder = sample_path(output, seed, completed)
    progress = pilot.read(folder / "metadata.json")["metadata"]
    model = ReferenceNetwork.load(folder, progress)
    if (progress["seed"] != seed or progress["plan_sha256"] != digest or progress["completed"] != completed
            or model.step_count != progress["attempts"] * _steps(model) or model.config.power_eta != plan["eta"]
            or (completed == plan["start"] and model.state_digest() != plan["baseline"][str(seed)]["state"])):
        raise ValueError("Checkpoint does not match the plan or simulator clock")
    return model, progress


def train(output, seed, *, resume=False, stop_after=None):
    plan, data, digest = load_plan(output)
    if seed not in plan["seeds"]:
        raise ValueError("Unplanned seed")
    start = plan["start"]
    folder = sample_path(output, seed, start).parent
    latest = max(int(p.name[7:]) for p in folder.glob("sample_*"))
    if latest != start and not resume:
        raise FileExistsError("Use --resume to continue an existing training run")
    stop = plan["milestones"][-1] if stop_after is None else stop_after
    if not latest <= stop <= plan["milestones"][-1]:
        raise ValueError("Invalid stop position")
    model, progress = restore(output, plan, digest, seed, latest)
    order = np.random.default_rng([seed, start]).permutation(len(data["extra_ids"]))
    for pos in range(latest, stop):
        image = data["extra_X"][order[pos - start]]
        attempts, _ = pilot.present({"power_law": model}, image, seed, pos, False)
        progress["attempts"] += attempts
        progress["completed"] = pos + 1
        if pos + 1 in plan["milestones"] or pos + 1 == stop:
            model.save(sample_path(output, seed, pos + 1), progress)
        if (pos + 1) % 250 == 0 or pos + 1 == stop:
            print(seed, pos + 1, "attempts", progress["attempts"], flush=True)
    return model, progress


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    create = modes.add_parser("plan")
    for name in ("source", "rates", "validation", "output"):
        create.add_argument("--" + name, type=Path, required=True)
    create.add_argument("--extra-per-class", type=int, default=400)
    create.add_argument("--interval", type=int, default=1000)
    create.add_argument("--split-seed", type=int, default=20261216)
    worker = modes.add_parser("train")
    worker.add_argument("--output", type=Path, required=True)
    worker.add_argument("--seed", type=int, required=True)
    worker.add_argument("--resume", action="store_true")
    args = vars(parser.parse_args())
    (make_plan if args.pop("mode") == "plan" else train)(**args)
