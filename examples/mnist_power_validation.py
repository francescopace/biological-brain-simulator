"""Score the fixed lower-rate replay and its two controls on additional training rows."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from examples import mnist_power_law as pilot
from examples.mnist_paper_fresh_evaluation import class_predictions, fresh_ids
from examples.mnist_paper_reference import ReferenceNetwork, frozen_responses
from examples.mnist_power_readout import evaluate
from examples.mnist_replication_summary import paired_effect
from examples.training_checkpoint import array_digest, atomic_json


ARMS = ("lower_rate", "no_stdp", "triplet")


def cohort(raw, data, per_class, split_seed):
    images = raw.data[:60000]
    labels = np.asarray(raw.target[:60000], dtype=np.int64)
    excluded = []
    for part in ("train", "validation"):
        ids = data[part + "_ids"]
        if (not np.array_equal(images[ids], data[part + "_X"])
                or not np.array_equal(labels[ids], data[part + "_y"])):
            raise ValueError("MNIST rows differ from the original split")
        excluded.extend(ids.tolist())
    ids, _ = fresh_ids(images, labels, excluded, per_class=per_class, seed=split_seed)
    return np.asarray(images[ids], dtype=np.float64), labels[ids], np.asarray(ids)


def run(source, rates, output, *, per_class=100, split_seed=20261215, workers=1):
    plan, data, digest = pilot.load_plan(source, training=True)
    total = len(data["train_X"]) * plan["epochs"]
    budget = str(10 * max(plan["per_class"]))
    raw = pilot.fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff",
                             data_home=str(pilot.ROOT / ".sklearn_data"))
    images, labels, ids = cohort(raw, data, per_class, split_seed)
    del raw
    inputs = []
    eta = None
    for seed in plan["seeds"]:
        base, replay = (path / f"seed_{seed}" for path in (source, rates))
        nets, progress = pilot.restore(base / f"sample_{total:09d}", digest, seed)
        original = pilot.read(base / "summary.json")
        lower = pilot.read(replay / "summary.json")
        meta = lower["metadata"]
        eta = meta["eta"] if eta is None else eta
        nets["lower_rate"] = ReferenceNetwork.load(replay / "checkpoint", meta)
        model = nets["lower_rate"]
        if (original["training"] != progress or meta["plan_sha256"] != digest or meta["seed"] != seed
                or meta["eta"] != eta or model.config != replace(nets["power_law"].config, power_eta=eta)
                or model.step_count != nets["power_law"].step_count):
            raise ValueError("Replay does not match the source pilot")
        for arm in ARMS:
            low = arm == "lower_rate"
            cache = replay / "responses.npz" if low else base / f"{arm}.npz"
            record = lower["results"] if low else original["results"][arm]
            if pilot.sha(cache) != record["cache_sha256"]:
                raise ValueError("Calibration cache changed")
            verified = evaluate(nets[arm], data, plan["per_class"], seed=seed, cache=cache)
            if verified["budgets"] != record["budgets"]:
                raise ValueError("Original assignments or predictions changed")
            inputs.append((seed, arm, nets[arm], record["budgets"][budget]["assignments"]))

    output.mkdir(parents=True)
    np.savez_compressed(output / "cohort.npz", ids=ids, labels=labels, images=images)
    atomic_json(output / "plan.json", {
        "plan_sha256": digest, "script_sha256": pilot.sha(Path(__file__)), "eta": eta,
        "budget": int(budget), "split_seed": split_seed, "cohort_sha256": array_digest(images, labels, ids),
        "primary": "Lower rate minus fixed weights with frozen assignments",
        "models": [{"seed": s, "arm": a, "state": n.state_digest(), "assignments": y}
                   for s, a, n, y in inputs],
    })

    def score(item):
        seed, arm, net, assignments = item
        spikes, _, attempts = frozen_responses(net, images, ids, seed=seed + 100000)
        pred = class_predictions(spikes, assignments)
        np.savez_compressed(output / f"{seed}-{arm}.npz", spikes=spikes, attempts=attempts, predictions=pred)
        print(seed, arm, float((pred == labels).mean()), flush=True)
        return arm, pred == labels

    correct = {arm: [] for arm in ARMS}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for arm, hits in pool.map(score, inputs):
            correct[arm].append(hits)
    report = {
        "mean_accuracy": {arm: float(np.mean(hits)) for arm, hits in correct.items()},
        "per_seed": {arm: np.mean(hits, axis=1).tolist() for arm, hits in correct.items()},
        "seeds": plan["seeds"],
        "lower_rate_minus": {arm: paired_effect(np.asarray(correct["lower_rate"], dtype=int)
                                                - correct[arm], labels) for arm in ARMS[1:]},
    }
    atomic_json(output / "summary.json", report)
    print(report["mean_accuracy"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "rates", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    run(**vars(parser.parse_args()))
