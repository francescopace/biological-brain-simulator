"""Evaluate the locked MNIST readouts on three new initializations per width."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from examples import mnist_growth as growth, mnist_power_law as pilot, mnist_reinitialize as study
from examples import mnist_temporal as readout, mnist_timing_cache as cache, mnist_vote as vote
from examples import mnist_temporal_study as previous_study
from examples.mnist_paper_reference import PowerLawConfig
from examples.mnist_replication_summary import paired_effect


def record(output, plan, data, digest, width, seed, verify):
    model, meta = study.restore(output, plan, digest, width, seed)
    stream = meta["stream"]
    original = growth.initial(PowerLawConfig(power_eta=plan["eta"]), seed, width)
    if not np.array_equal(model.delays, original.delays):
        raise ValueError("Wrong network initialization")
    folder = study.path(output, width, seed, study.END)
    manifest = folder / "recording.json"
    previous = pilot.read(manifest) if verify or manifest.exists() else None
    info = dict(initial=original.state_digest(), final=model.state_digest(), training=meta)
    events, counts = {}, {}
    for part in ("train", "validation"):
        path = folder / (part + ".npz")
        if previous is not None and pilot.sha(path) != previous[part]["sha256"]:
            raise ValueError("Changed recording")
        events[part], counts[part] = cache.event_cache(
            path, model, data[part+"_X"], data[part+"_ids"], stream, digest, verify=previous is not None)
        info[part] = dict(sha256=pilot.sha(path), spikes=len(events[part]["ticks"]),
                          attempts=int(events[part]["attempts"].sum()))
        print("Verified", width, seed, part, info[part]["spikes"], "spikes", flush=True)
    vote.publish(manifest, info)
    return events, counts, info


def compare(current, previous, truth):
    """Match the two initializations on stream and image. Keep the primary gate separate."""
    changes = {}
    for method in ("purity", "count", "logistic"):
        new, old = [np.asarray(r[method]["predictions"]) for r in (current, previous)]
        if (new.shape != old.shape or new.shape != (len(study.STREAMS), len(truth))
                or not np.isin(old, range(-1, 10)).all()
                or (old == truth).sum(axis=1).tolist() != previous[method]["correct"]):
            raise ValueError("Reference predictions do not match validation")
        effect = paired_effect((new == truth).astype(int) - (old == truth), truth)
        changes[method] = dict(original_mean=float((old == truth).mean()),
                               original_per_seed=(old == truth).mean(1).tolist(),
                               changed_predictions=(new != old).sum(1).tolist(),
                               mean_gain_pp=effect["mean_gain_pp"], seed_gains_pp=effect["seed_gains_pp"],
                               interval_pp=effect["conditional_image_bootstrap_95_pp"])
    passed = current["count"]["minus_purity"]["registered_positive_criterion_met"]
    return dict(count_gain_confirmed=passed, new_minus_original=changes)


def run(output, timing, workers=6, verify=False, record_width=None):
    if record_width is not None and (verify or record_width not in study.WIDTHS):
        raise ValueError("Verification requires both populations")
    plan, data, digest = study.load(output)
    reference = timing / "fresh" / "summary.json"
    if (pilot.sha(reference) != plan["original_sha256"]
            or pilot.sha(timing / "plan.json") != plan["original_plan"]
            or plan["timing"] != "halves" or plan["smoothing"] != readout.SMOOTHING):
        raise ValueError("Original report or locked readout changed")
    old = pilot.read(reference)
    summary = output / "summary.json"
    if verify and not summary.exists():
        raise FileNotFoundError(summary)
    widths = (record_width,) if record_width else study.WIDTHS
    jobs = [(w, s) for w in widths for s in study.STREAMS]
    if not all(study.path(output, w, s, study.END).is_dir() for w, s in jobs):
        raise ValueError("Training is incomplete")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = {k: pool.submit(record, output, plan, data, digest, *k, verify or summary.exists())
                   for k in jobs}
        recordings = {k: job.result() for k, job in results.items()}
    if record_width:
        return

    report = dict(plan_sha256=digest, scorer_sha256=pilot.sha(Path(__file__)),
                  initializations=plan["seeds"], streams=plan["streams"], models={}, runs={}, comparison={})
    labels, truth = data["train_y"], data["validation_y"]
    for width in widths:
        key = str(width)
        rows, runs = [], []
        for seed, stream in study.STREAMS.items():
            events, counts, info = recordings[width, seed]
            pred = readout.predictions(events["train"], labels, events["validation"], width, stream,
                                       chosen=plan["timing"])
            support = readout.missing_support(counts["train"], labels, counts["validation"], truth, pred)
            runs.append(dict(info, missing_support=support))
            rows.append(pred)
        report["runs"][key] = runs
        model = readout.summarize(rows, truth, plan["timing"])
        report["models"][key] = model
        report["comparison"][key] = compare(model, old["models"][key], truth)
        print(width, {k: round(v["mean"] * 100, 3) for k, v in model.items() if isinstance(v, dict)},
              "count gain confirmed", report["comparison"][key]["count_gain_confirmed"])
    if (digest != pilot.sha(output / "plan.json") or plan["readout"] != previous_study.sources()
            or pilot.sha(reference) != plan["original_sha256"]):
        raise ValueError("Protocol changed during scoring")
    vote.publish(summary, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timing", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--record-width", type=int, choices=study.WIDTHS,
                        help="Cache responses for one completed population without scoring")
    run(**vars(parser.parse_args()))
