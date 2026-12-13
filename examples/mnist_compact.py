"""Extend the fixed 200-pair MNIST pilot in the 400-pair curve's image order.

The original curve shuffled each extension separately. Use this module for
training and the ordinary power-curve functions to restore and score models.
"""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from examples import mnist_growth as growth, mnist_power_curve as curve, mnist_power_law as pilot
from examples.mnist_paper_fresh_evaluation import pixel_hashes
from examples.mnist_paper_reference import PowerLawConfig
from examples.mnist_power_curve_report import score_checkpoint
from examples.training_checkpoint import atomic_json


START, END = 5000, 30000
BLOCKS = (START, 10000, 20000, END)


def block_order(seed, boundaries):
    """Recreate curve.train's separate permutation for each continuation."""
    for start, end in zip(boundaries, boundaries[1:]):
        order = np.random.default_rng([seed, start]).permutation(end - start)
        yield from (order + start - boundaries[0])


def dataset(first, blocks):
    last = blocks[-1]
    data = {}
    for key in ("X", "ids", "y"):
        initial = np.concatenate((first["train_" + key], first["extra_" + key]))
        if not np.array_equal(initial, last["train_" + key]):
            raise ValueError("The calibration rows must be the same initial training sample")
        for prefix in ("train_", "validation_"):
            data[prefix + key] = last[prefix + key]
        data["extra_" + key] = np.concatenate([d["extra_" + key] for d in blocks])
    ids = np.concatenate([data[part + "_ids"] for part in ("train", "extra", "validation")])
    if (len(ids) != END + START or len(np.unique(ids)) != len(ids)
            or ids.min() < 0 or ids.max() >= 60000):
        raise ValueError("Expected distinct canonical training rows")
    hashes = [h for part in ("train", "extra", "validation") for h in pixel_hashes(data[part + "_X"])]
    if len(set(hashes)) != len(ids):
        raise ValueError("Duplicate images in the training or validation set")
    data["excluded_ids"] = np.setdiff1d(last["excluded_ids"], data["extra_ids"])
    return data


def make_plan(first, growth_root, ten, twenty, reference, output):
    if output.exists():
        raise FileExistsError(output)
    original, initial, digest = curve.load_plan(first)
    if original["milestones"][-1] != START or original["eta"] != .001:
        raise ValueError("Expected the 5,000-image power-law curve")
    seeds = original["seeds"]
    models, baseline = {}, {}
    for seed in seeds:
        model, progress = growth.restore(growth_root, original, digest, seed, "fixed200", START)
        row = pilot.read(growth_root / "fixed200" / f"seed_{seed}" / "score.json")
        if (row["state"] != model.state_digest() or row["progress"] != progress
                or model.config != PowerLawConfig(power_eta=original["eta"], n_exc=200)):
            raise ValueError("Wrong 200-pair growth checkpoint")
        models[seed] = model, progress["attempts"]
        baseline[str(seed)] = dict(state=row["state"])

    blocks, parents = [], [digest]
    for path, start, end in zip((ten, twenty, reference), BLOCKS[:-1], BLOCKS[1:], strict=True):
        parent, data, digest = curve.load_plan(path)
        if (parent["parent_sha256"] != parents[-1] or parent["start"] != start
                or parent["milestones"][-1] != end or len(data["extra_ids"]) != end - start
                or parent["seeds"] != seeds or parent["eta"] != original["eta"]):
            raise ValueError("Unexpected parent or MNIST extension schedule")
        parents.append(digest)
        blocks.append(data)
    for seed in seeds:
        score_checkpoint(reference, parent, data, digest, seed, END, verify=True)

    rows = dataset(initial, blocks)
    sources = dict(parent["sources"])
    for path in (Path(__file__), Path(growth.__file__)):
        sources[path.name] = pilot.sha(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "study"
        folder.mkdir()
        np.savez_compressed(folder / "data.npz", **rows)
        plan = dict(sources=sources, backend=parent["backend"], numpy=np.__version__,
                    data_sha256=pilot.sha(folder / "data.npz"), parents=parents,
                    start=START, blocks=list(BLOCKS), checkpoints=list(range(6000, END+1, 1000)),
                    milestones=[END], eta=original["eta"], seeds=seeds, baseline=baseline,
                    primary="200 minus 400 pairs on the same 5,000 validation images at 30,000")
        atomic_json(folder / "plan.json", plan)
        digest = pilot.sha(folder / "plan.json")
        for seed, (network, attempts) in models.items():
            network.save(curve.sample_path(folder, seed, START),
                         dict(plan_sha256=digest, seed=seed, attempts=attempts, completed=START))
        folder.rename(output)


def train(output, seed, *, resume=False, stop_after=END):
    plan, data, digest = curve.load_plan(output)
    if (seed not in plan["seeds"] or stop_after not in plan["checkpoints"]
            or plan["blocks"] != list(BLOCKS)):
        raise ValueError("Unplanned seed, checkpoint or block order")
    folder = curve.sample_path(output, seed, START).parent
    saved = sorted(int(p.name[7:]) for p in folder.glob("sample_*"))
    if not saved or saved != [START, *plan["checkpoints"]][:len(saved)] or saved[-1] > stop_after:
        raise ValueError("Missing or unexpected checkpoint")
    if len(saved) > 1 and not resume:
        raise FileExistsError("Use --resume for a previous run")
    model, progress = curve.restore(output, plan, digest, seed, saved[-1])
    if model.config != PowerLawConfig(power_eta=plan["eta"], n_exc=200):
        raise ValueError("Expected a fixed 200-pair network")
    order = list(block_order(seed, plan["blocks"]))
    for pos in range(saved[-1], stop_after):
        image = data["extra_X"][order[pos - START]]
        attempts, _ = pilot.present({"power_law": model}, image, seed, pos, False)
        progress["attempts"] += attempts
        progress["completed"] = pos + 1
        if pos + 1 in plan["checkpoints"]:
            model.save(curve.sample_path(output, seed, pos + 1), progress)
        if (pos + 1) % 250 == 0:
            print(seed, pos + 1, "attempts", progress["attempts"], flush=True)
    return model, progress


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    create = modes.add_parser("plan")
    for name in ("first", "growth-root", "ten", "twenty", "reference", "output"):
        create.add_argument("--" + name, type=Path, required=True)
    worker = modes.add_parser("train")
    worker.add_argument("--output", type=Path, required=True)
    worker.add_argument("--seed", type=int, required=True)
    worker.add_argument("--resume", action="store_true")
    args = vars(parser.parse_args())
    (make_plan if args.pop("mode") == "plan" else train)(**args)
