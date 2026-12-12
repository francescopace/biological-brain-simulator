"""Train-only LIF v2 comparison of Diehl–Cook equation (3), triplet and fixed weights.

Run plan once, run --seed N for each planned seed, then summarize. A resumed
worker loads all arms at the same completed-image boundary. No voltages,
ridge classifiers or canonical test images enter the accuracy measurement.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from sklearn.datasets import fetch_openml

from examples.mnist_learning_check import LearningConfig, prepare_dataset
from examples.mnist_paper_check import weight_diagnostics
from examples.mnist_paper_reference import PowerLawConfig, ReferenceConfig, ReferenceNetwork, poisson_tape
from examples.mnist_power_readout import evaluate
from examples.mnist_replication_summary import paired_effect
from examples.training_checkpoint import atomic_json


ROOT = Path(__file__).resolve().parents[1]
ARMS = ("power_law", "triplet", "no_stdp")
SOURCES = ("mnist_power_law.py", "mnist_paper_reference.py", "mnist_power_readout.py",
           "mnist_learning_check.py", "mnist_benchmark.py", "mnist_paper_check.py",
           "mnist_replication_summary.py", "training_checkpoint.py", "lif_native.c",
           "lif_native.py", "build_lif.py")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def backend():
    if os.environ.get("BRAIN_NATIVE_LIF") == "1":
        from examples.lif_native import library_path
        if not library_path().is_file():
            raise RuntimeError("Run python -m examples.build_lif before using BRAIN_NATIVE_LIF=1")
        return {"name": "native", "binary_sha256": sha(library_path())}
    return {"name": "numpy"}


def split(raw, train, valid, split_seed):
    # Reuse the canonical split algorithm, but use raw pixel rates for LIF.
    cfg = LearningConfig(train_per_class=train, readout_per_class=1,
                         validation_per_class=valid, split_seed=split_seed)
    manifest = prepare_dataset(raw.data, raw.target, cfg).manifest
    arrays = {}
    for part in ("train", "validation"):
        ids = np.asarray(manifest[part + "_ids"], dtype=np.int64)
        arrays[part + "_ids"] = ids
        arrays[part + "_X"] = np.asarray(raw.data[ids], dtype=np.float64)
        arrays[part + "_y"] = np.asarray(raw.target[ids], dtype=np.int64)
    return arrays


def make_plan(output, config, seeds, train, valid, budgets, split_seed, epochs, interval, normalize_power):
    config.validate()
    if (not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0 or split_seed < 0
            or min(train, valid, epochs, interval) < 1 or not budgets
            or budgets != sorted(set(budgets)) or budgets[0] < 1 or budgets[-1] > train):
        raise ValueError("Check seed IDs, positive sizes and increasing label budgets within training")
    if output.exists():
        raise FileExistsError(output)
    plan = {"seeds": seeds, "config": asdict(config), "backend": backend(), "numpy": np.__version__,
            "per_class": budgets, "train_per_class": train, "validation_per_class": valid,
            "split_seed": split_seed, "epochs": epochs, "checkpoint_every": interval,
            "normalize_power": normalize_power, "arms": list(ARMS), "source_sha256": {},
            "primary": "Power-law minus no-STDP, class-average spikes at the largest label budget",
            "protocol": "Same normalized initialization, theta adaptation, tapes and retries driven by "
                        "power-law. Triplet normalizes before each attempt. Frozen inference retries "
                        "per network. Only canonical training rows. No canonical test score."}
    raw = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff",
                       data_home=str(ROOT / ".sklearn_data"))
    data = split(raw, train, valid, split_seed)
    output.mkdir(parents=True)
    np.savez_compressed(output / "data.npz", **data)
    plan["data_sha256"] = sha(output / "data.npz")
    for name in SOURCES:
        target = output / "source_snapshot" / "examples" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / "examples" / name).read_bytes())
        plan["source_sha256"][name] = sha(target)
    atomic_json(output / "plan.json", plan)
    print(f"Planned {10*train*epochs} presentations per arm, {10*valid} validation images, seeds {seeds}")


def load_plan(output, *, training):
    plan = read(output / "plan.json")
    if training and (plan["backend"] != backend() or plan["numpy"] != np.__version__):
        raise ValueError("Restore the planned LIF backend and NumPy version")
    for name in SOURCES:
        for folder in (ROOT, output / "source_snapshot"):
            if sha(folder / "examples" / name) != plan["source_sha256"][name]:
                raise ValueError(f"Source mismatch: {name}")
    if sha(output / "data.npz") != plan["data_sha256"]:
        raise ValueError("Changed image data")
    with np.load(output / "data.npz", allow_pickle=False) as data:
        return plan, dict(data), sha(output / "plan.json")


def models(config, seed):
    shared = {k: getattr(config, k) for k in asdict(ReferenceConfig())}
    triplet = ReferenceConfig(**shared)
    nets = {arm: ReferenceNetwork(config if arm == "power_law" else triplet, seed=seed)
            for arm in ARMS}
    for model in nets.values():
        model.normalize()
    return nets


def present(nets, image, seed, position, normalize_power):
    """Match input exposure, including retries, across the three conditions."""
    c = nets["power_law"].config
    for attempt in range(c.max_attempts):
        tape = poisson_tape(image, c, seed=np.random.SeedSequence([seed, 0, position, attempt]),
                            attempt=attempt)
        response = {}
        for arm, model in nets.items():
            learn = arm != "no_stdp"
            if arm == "triplet" or (arm == "power_law" and normalize_power):
                model.normalize()
            exc, inh, _ = model.advance(tape, learn=learn, adapt=True)
            model.rest(learn=learn, adapt=True)
            response[arm] = (int(exc.sum()), int(inh.sum()))
        if response["power_law"][0] >= c.min_spikes:
            return attempt + 1, response
    raise RuntimeError(f"Image at position {position} exhausted the power-law retry budget")


def save_group(folder, nets, progress):
    """Publish the three states and their common cursor together or none at all."""
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp) / "states"
        for arm, network in nets.items():
            network.save(stage / arm, dict(progress, arm=arm))
        atomic_json(stage / "progress.json", progress)
        os.rename(stage, folder / f"sample_{progress['completed']:09d}")


def restore(group, plan_sha, seed):
    progress = read(group / "progress.json")
    if (progress["seed"] != seed or progress["plan_sha256"] != plan_sha
            or group.name != f"sample_{progress['completed']:09d}"):
        raise ValueError("Checkpoint cursor or study mismatch")
    nets = {arm: ReferenceNetwork.load(group / arm, dict(progress, arm=arm)) for arm in ARMS}
    c = nets["power_law"].config
    steps = round(c.presentation_ms/c.dt) + round(c.rest_ms/c.dt)
    if any(n.step_count != progress["attempts"] * steps for n in nets.values()):
        raise ValueError("Checkpoint image count and simulator times disagree")
    return nets, progress


def train(folder, plan, plan_sha, seed, images, *, resume=False, stop_after=None):
    total = len(images) * plan["epochs"]
    stop = total if stop_after is None else stop_after
    config = PowerLawConfig(**plan["config"])
    groups = sorted(folder.glob("sample_*"))
    if groups and not resume:
        raise FileExistsError("Use --resume for an existing run")
    if groups:
        nets, progress = restore(groups[-1], plan_sha, seed)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        nets = models(config, seed)
        progress = {"plan_sha256": plan_sha, "seed": seed, "completed": 0, "attempts": 0,
                    "accepted": {k: {"exc": 0, "inh": 0, "below_min": 0} for k in ARMS}}
    if not progress["completed"] <= stop <= total:
        raise ValueError("Invalid training stop position")
    epoch = None
    for position in range(progress["completed"], stop):
        current, offset = divmod(position, len(images))
        if current != epoch:
            epoch = current
            order = np.random.default_rng(seed + epoch).permutation(len(images))
        attempts, responses = present(nets, images[order[offset]], seed, position, plan["normalize_power"])
        progress["attempts"] += attempts
        progress["completed"] += 1
        for arm, (e, i) in responses.items():
            activity = progress["accepted"][arm]
            activity["exc"] += e
            activity["inh"] += i
            activity["below_min"] += int(e < config.min_spikes)
        if (position + 1) % plan["checkpoint_every"] == 0 or position + 1 == stop:
            save_group(folder, nets, progress)
            print(f"seed={seed} trained {position+1}/{total}, {progress['attempts']} attempts", flush=True)
    return nets, progress


def score(nets, progress, data, plan, folder):
    seed = progress["seed"]
    initial = ReferenceNetwork(nets["no_stdp"].config, seed=seed)
    initial.normalize()
    if not np.array_equal(nets["no_stdp"].weights, initial.weights):
        raise RuntimeError("Control weights changed")
    results = {}
    for arm, model in nets.items():
        state = model.state_digest()
        row = evaluate(model, data, plan["per_class"], seed=seed, cache=folder / f"{arm}.npz")
        if state != model.state_digest():
            raise RuntimeError("Evaluation changed the source network")
        row["state_sha256"] = state
        row["weights"] = weight_diagnostics(model, initial)
        row["weights"]["mean_incoming_sum"] = float(model.weights.sum(0).mean())
        results[arm] = row
        print(f"seed={seed} {arm}", {k: v["accuracy"] for k, v in row["budgets"].items()}, flush=True)
    return results


def run(output, seed, resume):
    plan, data, digest = load_plan(output, training=True)
    if seed not in plan["seeds"]:
        raise ValueError("Unplanned seed")
    folder = output / f"seed_{seed}"
    if (folder / "summary.json").exists() or (folder.exists() and not resume):
        raise FileExistsError("Choose a new run or --resume an incomplete seed")
    start = time.monotonic()
    nets, progress = train(folder, plan, digest, seed, data["train_X"], resume=resume)
    training_s = time.monotonic() - start
    results = score(nets, progress, data, plan, folder)
    if load_plan(output, training=True)[2] != digest:
        raise ValueError("Plan changed during training")
    atomic_json(folder / "summary.json", {"complete": True, "training": progress, "results": results,
                 "training_this_invocation_s": training_s, "wall_this_invocation_s": time.monotonic()-start})


def summarize(output):
    plan, data, digest = load_plan(output, training=False)
    rows = []
    for seed in plan["seeds"]:
        folder = output / f"seed_{seed}"
        result = read(folder / "summary.json")
        total = len(data["train_X"]) * plan["epochs"]
        nets, progress = restore(folder / f"sample_{total:09d}", digest, seed)
        if not result["complete"] or result["training"] != progress:
            raise ValueError("Incomplete or inconsistent training record")
        for arm in ARMS:
            if sha(folder / f"{arm}.npz") != result["results"][arm]["cache_sha256"]:
                raise ValueError("Response file changed")
        if score(nets, progress, data, plan, folder) != result["results"]:
            raise ValueError("Stored predictions or weights do not replay")
        rows.append(result["results"])
    report = {}
    for k in plan["per_class"]:
        key = str(10 * k)
        correct = {a: np.asarray([r[a]["budgets"][key]["predictions"] for r in rows]) ==
                   data["validation_y"] for a in ARMS}
        report[key] = {"mean_accuracy": {a: float(v.mean()) for a, v in correct.items()},
                       "power_minus": {a: paired_effect(correct["power_law"].astype(int) - correct[a],
                                                       data["validation_y"]) for a in ARMS[1:]}}
        print(key, report[key]["mean_accuracy"])
    atomic_json(output / "summary.json", {"complete": True, "plan_sha256": digest, "seeds": plan["seeds"],
                "primary": plan["primary"], "protocol": plan["protocol"], "budgets": report})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    create = modes.add_parser("plan")
    worker = modes.add_parser("run")
    summary = modes.add_parser("summarize")
    for mode in (create, worker, summary):
        mode.add_argument("--output", type=Path, required=True)
    create.add_argument("--seeds", type=int, nargs="+", default=[301,302,303])
    create.add_argument("--train-per-class", type=int, default=100)
    create.add_argument("--validation-per-class", type=int, default=80)
    create.add_argument("--readout-per-class", type=int, nargs="+", default=[10,50,100])
    create.add_argument("--split-seed", type=int, default=20261214)
    create.add_argument("--epochs", type=int, default=1)
    create.add_argument("--checkpoint-every", type=int, default=250)
    create.add_argument("--normalize-power", action="store_true", help="Also normalize power-law each attempt")
    for field in ("power_eta", "power_target", "power_mu", "trace_pre_tau"):
        create.add_argument("--"+field.replace("_","-"), type=float, default=getattr(PowerLawConfig(),field))
    worker.add_argument("--seed", required=True, type=int)
    worker.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.mode == "plan":
        config = PowerLawConfig(power_eta=args.power_eta, power_target=args.power_target,
                                power_mu=args.power_mu, trace_pre_tau=args.trace_pre_tau)
        make_plan(args.output, config, args.seeds, args.train_per_class, args.validation_per_class,
                  args.readout_per_class, args.split_seed, args.epochs, args.checkpoint_every, args.normalize_power)
    elif args.mode == "run":
        run(args.output, args.seed, args.resume)
    else:
        summarize(args.output)


if __name__ == "__main__":
    main()
