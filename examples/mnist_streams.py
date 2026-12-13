"""Paired 2 x 2 MNIST study of presentation order and training Poisson draws.

Use the saved initialization replica for the original/original corner. Hold
initial weights, input delays, inference and all readout choices fixed.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from examples import mnist_growth as growth, mnist_power_law as pilot
from examples import mnist_reinitialize as base, mnist_reinitialize_score as previous
from examples.mnist_paper_reference import PowerLawConfig
from examples.training_checkpoint import atomic_json


ARMS = ("both", "order", "spikes")


def keys():
    return {str(seed): dict(original=s, order=s+100, spikes=s+200)
            for seed, s in base.STREAMS.items()}


def schedule(streams, arm):
    """Keep the original draw key attached to each image when it moves."""
    if arm not in (*ARMS, "original"):
        raise ValueError("Unexpected arm")
    original = base.order(streams["original"])
    order = base.order(streams["order"]) if arm in ("order", "both") else original
    positions = np.empty_like(original)
    positions[original] = np.arange(len(original))
    noise = streams["spikes"] if arm in ("spikes", "both") else streams["original"]
    return order, positions[order], noise


def arm_digest(digest, arm):
    if arm not in ARMS:
        raise ValueError("Unexpected training arm")
    return sha256((digest + "/" + arm).encode()).hexdigest()


def initial(width, seed):
    return growth.initial(PowerLawConfig(power_eta=.001), seed, width)


def reference(source, plan, digest):
    summary = pilot.read(source / "summary.json")
    if (summary["plan_sha256"] != digest or summary["initializations"] != plan["seeds"]
            or summary["streams"] != plan["streams"] or plan["timing"] != "halves"
            or plan["smoothing"] != .1 or summary["scorer_sha256"] != pilot.sha(Path(previous.__file__))):
        raise ValueError("Expected the completed initialization study")
    for width in base.WIDTHS:
        for i, seed in enumerate(base.STREAMS):
            trained, meta = base.restore(source, plan, digest, width, seed)
            row = summary["runs"][str(width)][i]
            if (row["training"] != meta or row["final"] != trained.state_digest()
                    or row["initial"] != initial(width, seed).state_digest()):
                raise ValueError("Unmatched original weights, delays or checkpoint")
    return summary


def make_plan(source, output):
    if output.exists():
        raise FileExistsError(output)
    plan, _, digest = base.load(source)
    summary = reference(source, plan, digest)
    sources = dict(plan["sources"])
    for f in (Path(__file__), Path(previous.__file__)):
        sources[f.name] = pilot.sha(f)
    initials = {w: [r["initial"] for r in rows] for w, rows in summary["runs"].items()}
    lock = dict(plan, sources=sources, parent_sha256=digest, parent_summary=pilot.sha(source / "summary.json"),
                banks=initials, arms=list(ARMS), keys=keys(),
                primary="Both changed vs original with the all-digit count rule at each width",
                criterion="Replicate count over purity on all three seeds with paired 95% lower bound > 0",
                controls=["Order only", "Training spikes only", "Interaction on count accuracy",
                          "Two windows vs counts and shuffled", "Logistic vs counts"],
                protocol="Use original per-image positions for random keys and the first block's "
                         "400-pair attempts. Keep evaluation streams fixed. No method selection.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "study"
        folder.mkdir()
        shutil.copyfile(source / "data.npz", folder / "data.npz")
        if pilot.sha(folder / "data.npz") != plan["data_sha256"]:
            raise ValueError("Changed inputs")
        atomic_json(folder / "plan.json", lock)
        folder.rename(output)
    print("Locked comparison", pilot.sha(output / "plan.json"))


def load(output):
    plan, data, digest = base.load(output)
    if plan["arms"] != list(ARMS) or plan["keys"] != keys():
        raise ValueError("Unexpected training conditions")
    return plan, data, digest


def train_one(output, plan, data, digest, arm, width, seed, resume, stop):
    root, identity = output / arm, arm_digest(digest, arm)
    stream = base.STREAMS[seed]
    counts = plan["fixed_attempts_400"][str(stream)]
    folder = base.path(root, width, seed, 0).parent
    saved = sorted(int(p.name[7:]) for p in folder.glob("sample_*"))
    if saved:
        if not resume:
            raise FileExistsError("Use --resume for a previous run")
        if saved != list(range(base.INTERVAL, saved[-1]+1, base.INTERVAL)) or saved[-1] > stop:
            raise ValueError("Missing or unexpected checkpoint")
        model, progress = base.restore(root, plan, identity, width, seed, saved[-1])
    else:
        model = initial(width, seed)
        if model.state_digest() != plan["banks"][str(width)][plan["seeds"].index(seed)]:
            raise ValueError("Initialization differs from the original run")
        # 'stream' is the unchanged evaluation stream expected by the recording code.
        progress = dict(seed=seed, stream=stream, width=width, plan_sha256=identity, completed=0, attempts=0)
    order, positions, noise = schedule(plan["keys"][str(seed)], arm)
    t0 = time.monotonic()
    for pos in range(progress["completed"], stop):
        idx = order[pos]
        image = data["train_X"][idx] if idx < base.BLOCKS[1] else data["extra_X"][idx - base.BLOCKS[1]]
        progress["attempts"] += base.present(model, image, noise, int(positions[pos]), counts)
        progress["completed"] = pos + 1
        if (pos+1) % base.INTERVAL == 0:
            model.save(base.path(root, width, seed, pos+1), progress)
        if (pos+1) % 250 == 0:
            print(arm, width, seed, pos+1, "attempts", progress["attempts"],
                  "elapsed", round(time.monotonic()-t0, 1), flush=True)


def train(output, workers=6, resume=False, stop_after=base.END, arm=None):
    if not 0 < stop_after <= base.END or stop_after % base.INTERVAL:
        raise ValueError("Stop at a planned checkpoint")
    plan, data, digest = load(output)
    # Start the main comparison first, then schedule the larger controls.
    groups = [(a, w) for a in ARMS for w in base.WIDTHS if arm in (None, a)]
    groups.sort(key=lambda pair: (pair[0] != "both", -pair[1]))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(train_one, output, plan, data, digest, a, w, seed, resume, stop_after)
                for a, w in groups for seed in base.STREAMS]
        for job in as_completed(jobs):
            job.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    create = modes.add_parser("plan")
    create.add_argument("--source", type=Path, required=True)
    create.add_argument("--output", type=Path, required=True)
    worker = modes.add_parser("train")
    worker.add_argument("--output", type=Path, required=True)
    worker.add_argument("--workers", type=int, default=6)
    worker.add_argument("--resume", action="store_true")
    worker.add_argument("--stop-after", type=int, default=base.END)
    worker.add_argument("--arm", choices=ARMS)
    args = vars(parser.parse_args())
    (make_plan if args.pop("mode") == "plan" else train)(**args)
