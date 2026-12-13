"""Verify the locked stream and score adaptation and retention from frozen LIF states."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from examples import mnist_continual as study, mnist_power_law as pilot
from examples.mnist_paper_fresh_evaluation import class_predictions
from examples.mnist_paper_reference import PowerLawConfig, ReferenceNetwork, class_average_predictions
from examples.mnist_power_curve import _steps
from examples.mnist_power_fast import _fill_cache
from examples.mnist_power_readout import evaluate
from examples.mnist_replication_summary import paired_effect
from examples.training_checkpoint import atomic_json


def audit_events(events, arm, shift):
    """Reconstruct the only eligible birth from the recorded block statistics."""
    if [r["end"] for r in events] != list(range(study.BLOCK, study.TOTAL + 1, study.BLOCK)):
        raise ValueError("Missing or repeated block")
    n = study.CAP if arm == "fixed120" else study.WIDTH
    means = []
    birth = None
    windows = false_windows = 0
    for row in events:
        end, obs = row["end"], row["observation"]
        if row["n"] != n or not study.BLOCK <= row["attempts"] <= 10 * study.BLOCK:
            raise ValueError("Inconsistent width or retries")
        expected = "preset" if arm == "preset" and end == study.PRESET else None
        observing = arm in ("adaptive", "no_change") and birth is None
        if observing != (obs is not None):
            raise ValueError("Invalid observation schedule")
        if observing:
            if not (0 <= obs["coverage"] <= 1.00000001
                    and 0 <= obs["support"] <= obs["weak"] <= study.BLOCK):
                raise ValueError("Invalid coverage statistics")
            drop = None if len(means) < 2 else sum(means[-2:]) / 2 - obs["coverage"]
            if obs["drop"] != drop:
                raise ValueError("Coverage change does not replay")
            means.append(obs["coverage"])
            if end >= study.FIRST:
                windows += 1
                false_windows += int(arm == "no_change" or end <= shift)
                expected = study.decision(end, obs)
        if expected != row["birth"]:
            raise ValueError("Incorrect event timing")
        if expected:
            birth = end
            n = study.CAP
    cause = next((r["birth"] for r in events if r["birth"]), None)
    false = cause == "trigger" and (arm == "no_change" or birth <= shift)
    return dict(birth=birth, cause=cause, windows=windows, false_windows=false_windows,
                false_trigger=false, delay=birth-shift if cause == "trigger" and not false else None,
                attempts=sum(r["attempts"] for r in events),
                work=sum(r["n"] * r["attempts"] for r in events))


def _checkpoint(folder, protocol, events, end):
    model = ReferenceNetwork.load(folder / str(end), dict(protocol, end=end))
    blocks = [r for r in events if r["end"] <= end]
    if (model.config != PowerLawConfig(n_exc=blocks[-1]["n"], power_eta=.001)
            or model.step_count != _steps(model) * sum(r["attempts"] for r in blocks)):
        raise ValueError("Checkpoint population or clock mismatch")
    return model


def _responses(folder, model, data, seed, verify):
    """Share identical pre-growth responses only when the complete state matches."""
    cache = folder / model.state_digest()
    path = cache / "responses.npz"
    if not path.exists():
        if verify:
            raise FileNotFoundError(path)
        cache.mkdir(parents=True, exist_ok=True)
        _fill_cache(model, data, seed, cache)
    if pilot.sha(path) != pilot.read(cache / "frozen.json")["cache_sha256"]:
        raise ValueError("Changed frozen responses")
    result = evaluate(model, data, [20], seed=seed, cache=path)
    with np.load(path) as arrays:
        return arrays["readout_spikes"], arrays["validation_spikes"], result["budgets"]["200"]


def measure(train, valid, data, joint, assignment):
    """Keep the original cells' assignments for retention, recalibrate all for adaptation."""
    labels, targets = data["train_y"], data["validation_y"]
    old = targets < 5
    if assignment is None:
        _, assignment, _ = class_average_predictions(train[labels < 5], labels[labels < 5],
                                                    valid[old], classes=tuple(range(5)))
    frozen = class_predictions(valid[old, :len(assignment)], assignment)
    predictions = np.asarray(joint["predictions"])
    row = dict(familiar=float(np.mean(frozen == targets[old])),
               familiar_joint=float(np.mean(predictions[old] == targets[old])),
               novel=float(np.mean(predictions[~old] == targets[~old])),
               retained_votes=frozen.tolist(), joint_votes=predictions.tolist())
    return row, assignment


def score_seed(output, seed, verify):
    data, digest = study.load_plan(output)
    readout = {k.replace("calibration_", "train_"): v for k, v in data.items() if not k.startswith("pool_")}
    shift = study.SHIFTS[seed]
    runs, states, prefix = {}, {}, None
    base = output / f"seed_{seed}"
    for arm in study.ARMS:
        folder = base / arm
        record = pilot.read(folder / "run.json")
        protocol = dict(seed=seed, arm=arm, plan_sha256=digest)
        _, ids = study.stream(data, seed, change=arm != "no_change")
        if record["protocol"] != protocol or ids.tolist() != record["ids"]:
            raise ValueError("Run identity or training order mismatch")
        events = record["events"]
        if arm == "no_change" and events[:shift // study.BLOCK] != prefix:
            raise ValueError("Control stream diverged before the change")
        if arm == "adaptive":
            prefix = events[:shift // study.BLOCK]
        run = audit_events(events, arm, shift)
        runs[arm] = run
        run.update({k: record[k] for k in ("cpu_s", "wall_s", "peak_mib")})
        run["run_sha256"] = pilot.sha(folder / "run.json")
        run["checks"] = {}
        assignment = None
        points = {} if arm == "no_change" else {shift + 2*k: k for k in study.CHECKS}
        for end in sorted(set(points) | {study.TOTAL}):
            model = _checkpoint(folder, protocol, events, end)
            state = model.state_digest()
            births = tuple(r["end"] for r in events if r["birth"] and r["end"] < end)
            history = (end, events[0]["n"], births, arm == "no_change")
            if states.setdefault(history, state) != state:
                raise ValueError("Equal training histories yielded different states")
            if end in points:
                train, valid, joint = _responses(base / "responses", model, readout, seed, verify)
                row, assignment = measure(train, valid, readout, joint, assignment)
                run["checks"][str(points[end])] = dict(row, state=state, pairs=model.config.n_exc)
        if points:
            run["pre_assignments"] = assignment.tolist()
            run["adaptation"] = (run["checks"]["100"]["novel"] + run["checks"]["300"]["novel"]) / 2
            run["retention"] = run["checks"]["300"]["familiar"] - run["checks"]["0"]["familiar"]
        print(seed, arm, run["birth"], run["cause"], run.get("adaptation"), flush=True)
    return runs


def _paired(runs, targets, metric):
    """Keep both time points and all three networks together for each validation row."""
    def outcomes(run):
        checks = run["checks"]
        if metric == "adaptation":
            return np.mean([np.asarray(checks[k]["joint_votes"])[targets >= 5] == targets[targets >= 5]
                            for k in ("100", "300")], axis=0)
        hits = [np.asarray(checks[k]["retained_votes"]) == targets[targets < 5] for k in ("0", "300")]
        return hits[1].astype(float) - hits[0]

    diffs = np.stack([outcomes(r["adaptive"]) - outcomes(r["preset"]) for r in runs])
    paired = paired_effect(diffs, targets[targets >= 5] if metric == "adaptation" else targets[targets < 5])
    return {k: paired[k] for k in ("mean_gain_pp", "seed_gains_pp", "conditional_image_bootstrap_95_pp")}


def summarize(runs, targets):
    means = {}
    for arm in study.ARMS:
        rows = [r[arm] for r in runs]
        fields = ["cpu_s", "wall_s", "peak_mib", "work", "attempts"]
        if arm != "no_change":
            fields += ["adaptation", "retention"]
        means[arm] = {k: float(np.mean([r[k] for r in rows])) for k in fields}
        if arm != "no_change":
            for k in ("novel", "familiar", "familiar_joint"):
                means[arm][k] = {n: float(np.mean([r["checks"][n][k] for r in rows]))
                                 for n in ("0", "100", "300")}
    adaptation = _paired(runs, targets, "adaptation")
    retention = _paired(runs, targets, "retention")
    # Each no-change stream includes its paired pre-shift observations verbatim.
    # Report the prefixes separately so a false alarm only counts once.
    false_count = sum(r["no_change"]["false_trigger"] for r in runs)
    opportunities = sum(r["no_change"]["false_windows"] for r in runs)
    early_count = sum(r["adaptive"]["false_trigger"] for r in runs)
    early_windows = sum(r["adaptive"]["false_windows"] for r in runs)
    work = means["adaptive"]["work"] / means["preset"]["work"] - 1
    limits = study.GATES
    gates = dict(adaptation=adaptation["mean_gain_pp"] >= limits["gain_pp"],
                 consistency=min(adaptation["seed_gains_pp"]) > 0,
                 retention=retention["mean_gain_pp"] >= -limits["max_extra_loss_pp"],
                 specificity=max(false_count, early_count) <= limits["max_false_triggers"],
                 work=abs(work) <= limits["max_work_difference"])
    return dict(means=means, adaptation=adaptation, retention=retention, work_difference=work,
                false_triggers=false_count, opportunities=opportunities,
                pre_shift_triggers=early_count, pre_shift_windows=early_windows, gates=gates,
                criteria_met=all(gates.values()))


def main(output, workers, verify):
    summary = output / "summary.json"
    if summary.exists() != verify or workers < 1:
        raise ValueError("Use positive workers and --verify only for an existing report")
    data, digest = study.load_plan(output)
    sources = {f: pilot.sha(Path(__file__).with_name(f))
               for f in (Path(__file__).name, "mnist_power_fast.py")}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(score_seed, output, seed, verify) for seed in study.SHIFTS]
        runs = [t.result() for t in tasks]
    report = summarize(runs, data["validation_y"])
    report.update(plan_sha256=digest, sources=sources, seeds=list(study.SHIFTS), runs=runs)
    if verify:
        if report != pilot.read(summary):
            raise ValueError("Stored results did not replay")
    else:
        atomic_json(summary, report)
    print(report["adaptation"], report["retention"], report["gates"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify", action="store_true")
    main(**vars(parser.parse_args()))
