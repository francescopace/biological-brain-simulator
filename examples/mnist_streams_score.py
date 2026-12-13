"""Evaluate the fixed MNIST readouts on paired order and spike-stream changes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from examples import mnist_power_law as pilot, mnist_reinitialize as base
from examples import mnist_reinitialize_score as previous, mnist_streams as study
from examples import mnist_temporal as readout, mnist_vote as vote
from examples.mnist_replication_summary import paired_effect


def factorial(models, truth):
    """Average each factor over both levels of the other, pairing by seed and row."""
    hits = {}
    for arm in ("original", *study.ARMS):
        item = models[arm]["count"]
        pred = np.asarray(item["predictions"])
        if (pred.shape != (len(base.STREAMS), len(truth)) or pred.dtype.kind not in "iu"
                or not np.isin(pred, range(-1, 10)).all()
                or (pred == truth).sum(axis=1).tolist() != item["correct"]):
            raise ValueError("Invalid paired predictions")
        hits[arm] = (pred == truth).astype(int)
    a, b, c, d = (hits[arm] for arm in ("original", "order", "spikes", "both"))
    changes = {"order": ((b-a) + (d-c))/2, "spikes": ((c-a) + (d-b))/2,
               "interaction": (d-c) - (b-a)}
    results = {}
    for name, delta in changes.items():
        effect = paired_effect(delta, truth)
        results[name] = {k: effect[k] for k in ("mean_gain_pp", "seed_gains_pp",
                                                 "conditional_image_bootstrap_95_pp")}
    return results


def group(output, plan, data, digest, old, arm, width, workers, verify):
    root, identity = output / arm, study.arm_digest(digest, arm)
    path = root / str(width) / "summary.json"
    if verify and not path.exists():
        raise FileNotFoundError(path)
    if not all(base.path(root, width, s, base.END).is_dir() for s in base.STREAMS):
        raise ValueError(f"Incomplete training for {arm} with {width} pairs")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(previous.record, root, plan, data, identity, width, seed,
                            verify or path.exists()) for seed in base.STREAMS]
    truth, labels = data["validation_y"], data["train_y"]
    rows, runs = [], []
    for i, (job, stream) in enumerate(zip(jobs, base.STREAMS.values(), strict=True)):
        events, counts, info = job.result()
        if info["initial"] != old["runs"][str(width)][i]["initial"]:
            raise ValueError("Mismatched initial weights or delays")
        pred = readout.predictions(events["train"], labels, events["validation"], width, stream,
                                   chosen=plan["timing"])
        support = readout.missing_support(counts["train"], labels, counts["validation"], truth, pred)
        runs.append(dict(info, missing_support=support))
        rows.append(pred)
    model = readout.summarize(rows, truth, plan["timing"])
    comparison = previous.compare(model, old["models"][str(width)], truth)
    report = dict(arm=arm, width=width, plan_sha256=digest, scorer_sha256=pilot.sha(Path(__file__)),
                  runs=runs, model=model, comparison=comparison)
    vote.publish(path, report)
    print(arm, width, {k: round(v["mean"] * 100, 3) for k, v in model.items() if isinstance(v, dict)},
          "count gain confirmed", comparison["count_gain_confirmed"], flush=True)
    return report


def run(source, output, workers=3, verify=False, arm=None, width=None):
    if (arm is None) != (width is None) or (arm and (arm not in study.ARMS or width not in base.WIDTHS)):
        raise ValueError("Specify a matched arm and width, or omit both for the complete comparison")
    plan, data, digest = study.load(output)
    reference = source / "summary.json"
    if (pilot.sha(reference) != plan["parent_summary"] or pilot.sha(source / "plan.json") != plan["parent_sha256"]
            or pilot.sha(source / "data.npz") != plan["data_sha256"] or plan["timing"] != "halves"
            or plan["smoothing"] != readout.SMOOTHING):
        raise ValueError("Changed baseline or readouts")
    old = pilot.read(reference)
    if arm is not None:
        return group(output, plan, data, digest, old, arm, width, workers, verify)
    summary = output / "summary.json"
    if verify and not summary.exists():
        raise FileNotFoundError(summary)
    report = dict(plan_sha256=digest, parent_summary=plan["parent_summary"], seeds=plan["seeds"],
                  keys=plan["keys"], groups={}, effects={})
    for w in base.WIDTHS:
        key = str(w)
        models = {"original": old["models"][key]}
        records = {}
        for name in study.ARMS:
            records[name] = group(output, plan, data, digest, old, name, w, workers, verify or summary.exists())
            models[name] = records[name]["model"]
        report["groups"][key] = records
        report["effects"][key] = factorial(models, data["validation_y"])
    if digest != pilot.sha(output / "plan.json") or pilot.sha(reference) != plan["parent_summary"]:
        raise ValueError("Inputs changed during scoring")
    vote.publish(summary, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--arm", choices=study.ARMS, help="Score one completed group with --width")
    parser.add_argument("--width", type=int, choices=base.WIDTHS)
    parser.add_argument("--verify", action="store_true")
    run(**vars(parser.parse_args()))
