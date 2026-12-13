"""Audit and compare specialization, adaptive plasticity and two controls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from examples import mnist_refine as study, mnist_vote as vote, mnist_power_law as pilot
from examples.mnist_power_fast import _fill_cache
from examples.mnist_power_readout import evaluate
from examples.mnist_replication_summary import paired_effect


def audit(folder, parent, calibration):
    """Check training exposure and replay both intervention schedules from counts."""
    record = pilot.read(folder / "run.json")
    path = folder / "train.npz"
    if (record["initial"] != parent.state_digest() or record["initial_steps"] != parent.step_count
            or record["counts_sha256"] != pilot.sha(path)):
        raise ValueError("Unexpected parent or training counts")
    with np.load(path) as arrays:
        counts = {name: arrays[name] for name in study.ARMS}
        attempts = arrays["attempts"]
    if (attempts.shape != (study.REPEATS,) or attempts.dtype.kind not in "iu"
            or attempts.min() < 1 or attempts.max() > parent.config.max_attempts
            or attempts.sum() != record["attempts"]
            or any(v.shape != (study.REPEATS, study.WIDTH) or v.dtype.kind not in "iu"
                   or v.min() < 0 for v in counts.values())
            or counts["standard"].sum(1).min() < parent.config.min_spikes):
        raise ValueError("Unexpected training responses")
    targets, repelled, amplified = set(), 0, 0
    for start, row in zip(range(0, study.REPEATS, study.BLOCK), record["blocks"], strict=True):
        recent = calibration if start == 0 else counts["adaptive"][start-study.BLOCK:start]
        target = np.argsort(study.sparsity(recent), kind="stable")[:study.WIDTH // 4]
        nearest = np.asarray(row["nearest"])
        if (row["start"] != start or row["target"] != target.tolist()
                or nearest.shape != (study.WIDTH,) or nearest.dtype.kind not in "iu"
                or nearest.min() < 0 or nearest.max() >= study.WIDTH
                or np.any(nearest == np.arange(study.WIDTH))
                or (start == 0 and not np.array_equal(nearest, study.neighbors(parent.weights)[0]))):
            raise ValueError("Unexpected intervention targets")
        active = counts["specialization"][start:start + study.BLOCK] > 0
        if row["repelled"] != int((active & active[:, nearest]).sum()):
            raise ValueError("Coactivity count mismatch")
        targets.update(row["target"])
        repelled += row["repelled"]
        amplified += row["amplified"]
    if min(repelled, amplified) <= 0:
        raise ValueError("No intervention events")
    return dict(attempts=record["attempts"], repelled=repelled, amplified=amplified,
                targeted=len(targets), run_sha256=pilot.sha(folder / "run.json"),
                below_min={k: int((a.sum(1) < parent.config.min_spikes).sum()) for k, a in counts.items()})


def frozen(output, digest, seed, arm, data, verify):
    model = study.restore(output, digest, seed, arm)
    folder = output / f"seed_{seed}" / arm
    path = folder / "responses.npz"
    if not path.exists():
        if verify:
            raise FileNotFoundError(path)
        _fill_cache(model, data, seed, folder)
    info = pilot.read(folder / "frozen.json")
    if info["backend"] != vote._fingerprint() or info["cache_sha256"] != pilot.sha(path):
        raise ValueError("Changed frozen responses")
    evaluate(model, data, [500], seed=seed, cache=path)
    with np.load(path) as saved:
        return model, saved["readout_spikes"], saved["validation_spikes"]


def measure(model, train, valid, data, baseline):
    assigned, weights = vote.weights(train, data["train_y"])
    pred = vote.predict(valid, assigned, weights["purity"])
    return dict(predictions=pred.tolist(), state=model.state_digest(),
                similarity=float(study.neighbors(model.weights)[1].mean()),
                sparsity=float(study.sparsity(train).mean()), purity=float(weights["purity"].mean()),
                active=int((assigned >= 0).sum()), mean_spikes=float(valid.sum(1).mean()),
                weight_delta=float(np.abs(model.weights - baseline.weights).mean()))


def compare(rows, truth):
    hits, reports = {}, {}
    for arm in ("original", *study.ARMS):
        items = [r[arm] for r in rows]
        pred = np.stack([r["predictions"] for r in items])
        if pred.shape != (len(rows), len(truth)) or not np.isin(pred, range(-1, 10)).all():
            raise ValueError("Invalid validation predictions")
        hit = hits[arm] = pred == truth
        diagnostics = ("similarity", "sparsity", "purity", "active", "mean_spikes", "weight_delta")
        reports[arm] = dict(accuracy=float(hit.mean()), per_seed=hit.mean(1).tolist(),
                            confusions_49=int(((pred == 4) & (truth == 9)).sum()
                                              + ((pred == 9) & (truth == 4)).sum()),
                            **{k: float(np.mean([r[k] for r in items])) for k in diagnostics})
    eligible = []
    for arm in study.ARMS:
        controls = ["original"] if arm == "standard" else ["original", "standard"]
        differences = {k: paired_effect(hits[arm].astype(int) - hits[k], truth) for k in controls}
        reports[arm]["minus"] = differences
        if arm != "standard" and all(v["registered_positive_criterion_met"] for v in differences.values()):
            eligible.append(arm)
    selected = max(eligible, key=lambda a: reports[a]["accuracy"], default=None)
    return dict(models=reports, selected=selected)


def run(source, output, workers=1, verify=False):
    if workers < 1:
        raise ValueError("Use positive workers")
    plan, old, data, _ = study.prepare(source)
    if pilot.read(output / "plan.json") != plan:
        raise ValueError("Plan mismatch")
    digest = pilot.sha(output / "plan.json")
    summary = output / "summary.json"
    if summary.exists() != verify:
        raise ValueError("Use --verify only for an existing report")

    def score_seed(seed):
        folder = output / f"seed_{seed}"
        original, calibration, validation = old[seed]
        row = dict(seed=seed, events=audit(folder, original, calibration))
        row["original"] = measure(original, calibration, validation, data, original)
        for arm in study.ARMS:
            model, train, valid = frozen(output, digest, seed, arm, data, verify)
            row[arm] = measure(model, train, valid, data, original)
            row[arm]["cache_sha256"] = pilot.sha(folder / arm / "responses.npz")
            print("Checked", seed, arm, flush=True)
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(score_seed, vote.SEEDS))
    report = compare(rows, data["validation_y"])
    report.update(plan_sha256=digest, script_sha256=pilot.sha(Path(__file__)), runs=rows)
    if pilot.sha(output / "plan.json") != digest:
        raise ValueError("Changed continuation plan")
    vote.publish(summary, report)
    print("Selected", report["selected"], {k: v["accuracy"] for k, v in report["models"].items()})
    return report


def candidate(source, output):
    """Return verified (model, calibration spikes) by seed only for an eligible arm."""
    report = run(source, output, verify=True)
    arm = report["selected"]
    if arm is None:
        raise ValueError("Neither intervention met the screening criterion")
    result = {}
    for seed in vote.SEEDS:
        model = study.restore(output, report["plan_sha256"], seed, arm)
        with np.load(output / f"seed_{seed}" / arm / "responses.npz") as saved:
            result[seed] = model, saved["readout_spikes"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify", action="store_true")
    run(**vars(parser.parse_args()))
