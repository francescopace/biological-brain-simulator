"""Measure subthreshold Iris responses and calibrate existing cortical outputs."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from examples import iris_batch as batch, iris_benchmark as iris
from examples import iris_paths as paths, iris_paths_score as saved
from examples.iris_specialization_summary import _contrast, _metrics
from examples.training_checkpoint import array_digest, atomic_json, directory_digest


ARMS = ("cortical", "plastic")
MODES = ("trained", "gain", "original", "common", "aligned")
TOTALS = (35, 40, 45, 50)
DELAYS = np.arange(3, 16)
CENTER, SIGMA, FLOOR = 24, 1.5, .01


def record(model, X):
    """Trace independent CPU copies at 1 ms resolution with no teacher or motor bias."""
    if iris.DEVICE.type != "cpu" or model.dt != 1 or not len(X):
        raise ValueError("Expected nonempty 1 ms CPU replay")
    direct = model.get_projection("input", "motor")
    if direct.syn_weight[:direct.n_synapses].any():
        raise ValueError("The direct sensory pathway must stay off")
    frozen = batch._copies(model, len(X))
    motor = frozen.regions["motor"]
    cortex = frozen.regions["cortex"]
    stimulus = torch.as_tensor(np.asarray(X).flatten(), dtype=torch.float32)
    records = []
    for _ in range(iris.TEST_PRESENT_STEPS):
        step = frozen.step_count + 1
        if any(batch._needs_scalar_step(r, step) for r in frozen.regions.values()):
            raise ValueError("Independent copies require the same integration step")
        # At baseline all motor cells are silent, so the pending buffer contains
        # only cortical input. After intervention it also includes lateral inhibition.
        drive = motor.spike_buffer[step % len(motor.spike_buffer)].clone()
        frozen.stimulate("input", stimulus)
        frozen.step()
        records.append([a.numpy().copy().reshape(len(X), -1)
                        for a in (cortex.fired, drive, motor.v, motor.fired)])
    return tuple(np.stack(field, axis=1) for field in zip(*records, strict=True))


def diagnose(trace):
    """Keep per-trial measurements to pool across folds without averaging medians."""
    cortical, current, voltage, fired = trace
    if fired.any() or (current < 0).any():
        raise ValueError("Expected a silent baseline with excitatory cortical drive")
    positive = current.max(axis=2) > 0
    return dict(cortical_spikes=cortical.sum(axis=(1, 2)).tolist(),
                peak_voltage=voltage.max(axis=(1, 2)).tolist(),
                peak_current=current.max(axis=(1, 2)).tolist(),
                first_ms=np.where(positive.any(axis=1), positive.argmax(axis=1) + 1, -1).tolist(),
                active_steps=positive.sum(axis=1).tolist())


def fit(cortical, y, pre, post):
    """Optimize first-spike coincidences using only the 96 training presentations."""
    if (cortical.dtype != bool or cortical.ndim != 3 or len(cortical) != len(y)
            or not np.array_equal(np.unique(y), np.arange(iris.N_MOTOR))
            or not np.array_equal(np.unique(post), np.arange(iris.N_MOTOR))):
        raise ValueError("Expected cortical events and a sample and an output for each class")
    spikes = cortical[:, :, pre]
    first = spikes.argmax(axis=1) + 1
    distance = (first[:, :, None] + DELAYS - CENTER) / SIGMA
    scores = np.exp(-.5 * distance ** 2) * spikes.any(axis=1)[:, :, None]
    means = np.stack([scores[y == cls].mean(axis=0) for cls in range(iris.N_MOTOR)])
    target = means[post, np.arange(len(post))]
    contrast = target - (means.sum(axis=0) - target) / (iris.N_MOTOR - 1)
    delays = DELAYS[contrast.argmax(axis=1)]
    weights = np.maximum(contrast.max(axis=1), FLOOR)
    weights /= np.bincount(post, weights=weights)[post]
    return dict(delays=delays.tolist(), weights=weights.tolist())


def intervene(model, mode, fit_result, total):
    """Calibrate only cortex → motor on a copy, keeping the trained model intact."""
    if mode not in MODES or total not in TOTALS:
        raise ValueError("Unplanned calibration")
    copy_model = copy.deepcopy(model)
    path = copy_model.get_projection("cortex", "motor")
    n = path.n_synapses
    w, d = path.syn_weight[:n], path.syn_delay[:n]
    if mode == "gain":
        w.mul_(4)
    elif mode != "trained":
        w.copy_(torch.tensor(fit_result["weights"]) * total)
        if mode == "common":
            d.fill_(9)
        elif mode == "aligned":
            d.copy_(torch.tensor(fit_result["delays"]))
    w.clamp_(min=path.syn_min_weight[:n], max=path.syn_max_weight[:n])
    return copy_model


def decisions(counts):
    counts = np.asarray(counts)
    if (counts.ndim != 2 or counts.shape[1] != iris.N_MOTOR or counts.dtype.kind not in "iu"
            or (counts < 0).any() or (counts > iris.TEST_PRESENT_STEPS).any()):
        raise ValueError("Invalid motor spike counts")
    peak = counts.max(axis=1)
    ties = (peak > 0) & ((counts == peak[:, None]).sum(axis=1) > 1)
    return np.where(peak > 0, counts.argmax(axis=1), -1), int(ties.sum())


def choose(candidates):
    if [r["total"] for r in candidates] != list(TOTALS):
        raise ValueError("Incomplete validation grid")
    return max(candidates, key=lambda r: (r["correct"], -r["silent"], -r["total"]))["total"]


def restore(root, entry):
    arm, fold, epoch = entry["arm"], entry["fold"], entry["epoch"]
    folder = saved._folder(root, fold, arm)
    history = folder / "training.json"
    if (saved._sha(history) != entry["history_sha256"]
            or directory_digest(folder / str(epoch)) != entry["checkpoints"][str(epoch)]):
        raise ValueError("Training record or checkpoint changed")
    protocol, X, y, V, v, _ = paths.protocol_and_data(fold)
    log = json.loads(history.read_bytes())
    if log["protocol"] != protocol or not log["complete"] or epoch != protocol["start_selection"]:
        raise ValueError("Unexpected baseline checkpoint or training environment")
    row = log["epochs"][epoch - 1]
    model = saved._load(folder, protocol, arm, row)
    return model, protocol["dataset"], X, y, V, v, row["validation"]


def select(root, entry):
    model, _, X, y, V, v, validation = restore(root, entry)
    if iris.evaluation_payload(batch.evaluate_batch(model, V, v)) != validation:
        raise ValueError("Baseline validation mismatch")
    trace = record(model, X)
    measurements = diagnose(trace)
    path = model.get_projection("cortex", "motor")
    n = path.n_synapses
    fitted = fit(trace[0], y, path.syn_pre[:n].numpy(), path.syn_post[:n].numpy())
    candidates = []
    for total in TOTALS:
        variant = intervene(model, "aligned", fitted, total)
        result = batch.evaluate_batch(variant, V, v)
        pred = result.spike_predictions
        candidates.append(dict(total=total, correct=int((pred == v).sum()), silent=int((pred < 0).sum()),
                               counts=result.counts.tolist()))
    return dict(source=entry, training=measurements, trace_sha256=array_digest(*trace),
                fitted=fitted, candidates=candidates, total=choose(candidates))


def prepare(root):
    path = root / "evaluation" / "selection.json"
    entries = json.loads(path.read_bytes())["plans"]
    entries = [e for e in entries if e["arm"] in ARMS]
    if [(e["arm"], e["fold"]) for e in entries] != [(a, f) for a in ARMS for f in range(paths.spec.FOLDS)]:
        raise ValueError("Missing or repeated source fold")
    sources = {p.name: saved._sha(p) for p in (Path(__file__), Path(saved.__file__),
                                              Path(__file__).with_name("iris_specialization_summary.py"))}
    return dict(selection_sha256=saved._sha(path), sources=sources, modes=list(MODES),
                choices=[select(root, e) for e in entries])


def score(root, choice):
    entry = choice["source"]
    model, dataset, _, _, _, _, _ = restore(root, entry)
    ids = dataset["test_ids"]
    features = iris.load_iris().data[ids]
    X = iris.place_field_encode(iris.normalize_features(
        features, np.array(dataset["normalization_lo"]), np.array(dataset["normalization_hi"])))
    counts = {}
    for mode in MODES:
        variant = intervene(model, mode, choice["fitted"], choice["total"])
        cortical, _, _, fired = record(variant, X)
        if mode == "trained":
            reference = cortical
        elif not np.array_equal(reference, cortical):
            raise ValueError("Cortical activity changed")
        counts[mode] = fired.sum(axis=1).tolist()
    return dict(arm=entry["arm"], fold=entry["fold"], ids=ids, counts=counts)


def summarize(plan, results):
    labels = iris.load_iris().target
    report = {}
    for arm in ARMS:
        folds = [r for r in results if r["arm"] == arm]
        if len(folds) != paths.spec.FOLDS or sorted(i for r in folds for i in r["ids"]) != list(range(len(labels))):
            raise ValueError("Incomplete test coverage")
        counts = {mode: np.zeros((len(labels), iris.N_MOTOR), int) for mode in MODES}
        for row in folds:
            if row["ids"] != paths.spec.split(row["fold"])[2].tolist():
                raise ValueError("Wrong test fold")
            for mode in MODES:
                values = np.asarray(row["counts"][mode])
                decisions(values)
                if len(values) != len(row["ids"]):
                    raise ValueError("Missing predictions")
                counts[mode][row["ids"]] = values
        metrics = {}
        predictions = {}
        for mode, values in counts.items():
            pred, ties = decisions(values)
            predictions[mode] = pred
            metrics[mode] = dict(predictions=pred.tolist(), ties=ties, **_metrics(labels, pred))
        effects = {k: _contrast(labels, predictions["aligned"], predictions[k]) for k in MODES[:-1]}
        rows = [r for r in plan["choices"] if r["source"]["arm"] == arm]
        training = {k: np.concatenate([r["training"][k] for r in rows]) for k in rows[0]["training"]}
        first = training["first_ms"]
        stats = {k: np.quantile(v, [0, .5, 1]).tolist() for k, v in training.items()}
        stats.update(no_current=int((first < 0).sum()), late=int((first > iris.TEACHER_DELAY).sum()))
        report[arm] = dict(metrics=metrics, training=stats, aligned_minus=effects)
    return report


def run(stage, root, output):
    path = output / "plan.json"
    if stage == "plan":
        output.mkdir(parents=True, exist_ok=False)
        plan = prepare(root)
        atomic_json(path, plan)
        print("Saved validation choices", [c["total"] for c in plan["choices"]])
        return plan
    if stage != "test" or not path.is_file():
        raise ValueError("Run plan before test")
    digest = saved._sha(path)
    plan = prepare(root)
    if json.loads(path.read_bytes()) != plan:
        raise ValueError("Calibration changed after selection")
    results = [score(root, choice) for choice in plan["choices"]]
    report = dict(plan_sha256=digest, folds=results, arms=summarize(plan, results))
    if saved._sha(path) != digest:
        raise ValueError("Plan changed during evaluation")
    summary = output / "summary.json"
    if summary.exists():
        if json.loads(summary.read_bytes()) != report:
            raise ValueError("Saved scores did not replay")
    else:
        atomic_json(summary, report)
    for arm, data in report["arms"].items():
        print(arm, {k: (v["test_correct"], v["silent_samples"]) for k, v in data["metrics"].items()})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "test"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
