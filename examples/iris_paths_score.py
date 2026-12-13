"""Lock Iris pathway selections and evaluate motor spikes and cortical information."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from examples import iris_benchmark as iris
from examples import iris_paths as paths
from examples.iris_growth_summary import _correct
from examples.iris_specialization_summary import _contrast, _metrics
from examples.training_checkpoint import atomic_json, directory_digest, load_training_checkpoint


OUTCOMES = ("motor", "probe", "terminal_probe", "terminal_projecting_probe")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _folder(root, fold, arm):
    return root / f"fold-{fold}" / arm


def _load(folder, protocol, arm, row):
    epoch = row["epoch"]
    model, cursor = load_training_checkpoint(folder / str(epoch), protocol)
    if (cursor != dict(protocol=protocol, arm=arm, epoch=epoch, inference_only=True)
            or model.step_count != row["steps"]):
        raise ValueError("Mismatched checkpoint")
    initial = paths.weights(paths.build(protocol["seed"], arm))
    if paths.weight_check(model, initial, arm) != row["weights"]:
        raise ValueError("Unexpected projection weights")
    return model


def select(root, fold, arm):
    """Audit the training record, then replay selection and terminal validation."""
    protocol, _, _, V, v, _ = paths.protocol_and_data(fold)
    folder = _folder(root, fold, arm)
    history = folder / "training.json"
    log = json.loads(history.read_bytes())
    rows = log["epochs"]
    if (not log["complete"] or log["protocol"] != protocol or log["arm"] != arm
            or [r["epoch"] for r in rows] != list(range(1, protocol["epochs"] + 1))):
        raise ValueError("Incomplete or mismatched pathway run")
    if arm == "plastic" and not rows[-1]["weights"]["input-cortex"]["changed"]:
        raise ValueError("Sensory plasticity had no effect")
    choices = rows[protocol["start_selection"] - 1:]
    best = max(choices, key=lambda row: int(_correct(row["validation"], v).sum()))
    checkpoints = {}
    for epoch in sorted({best["epoch"], protocol["epochs"]}):
        row = rows[epoch - 1]
        model = _load(folder, protocol, arm, row)
        if iris.evaluation_payload(iris.evaluate(model, V, v)) != row["validation"]:
            raise ValueError("Validation replay failed")
        checkpoints[str(epoch)] = directory_digest(folder / str(epoch))
    print(f"Verified fold {fold} {arm}, selected epoch {best['epoch']}", flush=True)
    return dict(fold=fold, arm=arm, epoch=best["epoch"], checkpoints=checkpoints,
                history_sha256=_sha(history))


def record(model, X):
    """Record both populations and active outgoing contacts without the teacher."""
    frozen = iris.inference_brain(model)
    cortex = frozen.regions["cortex"]
    initial = [p.syn_total_tx[:p.n_synapses].clone() for p in frozen.projections]
    features, outputs = [], []
    for x in X:
        iris.reset_independent_state(frozen)
        before = cortex.total_spikes[:cortex.n_neurons].clone()
        motor, _ = iris.present(frozen, x)
        features.append((cortex.total_spikes[:cortex.n_neurons] - before).cpu().numpy())
        outputs.append(motor)
    contacts = {}
    for path, before in zip(frozen.projections, initial, strict=True):
        n = path.n_synapses
        used = ((path.syn_total_tx[:n] > before) & path.syn_alive[:n]
                & (path.syn_weight[:n] != 0) & (path.syn_modulation[:n] != 0))
        contacts[f"{path.source_name}-{path.target_name}"] = int(used.sum())
    return np.stack(features), np.stack(outputs), contacts


def score(root, choice):
    fold, arm = choice["fold"], choice["arm"]
    protocol, X, y, _, _, _ = paths.protocol_and_data(fold)
    folder = _folder(root, fold, arm)
    history = folder / "training.json"
    if _sha(history) != choice["history_sha256"]:
        raise ValueError("Training record changed after selection")
    rows = json.loads(history.read_bytes())["epochs"]
    dataset = protocol["dataset"]
    ids = dataset["test_ids"]
    features = iris.load_iris().data[ids]
    T = iris.place_field_encode(iris.normalize_features(
        features, np.array(dataset["normalization_lo"]), np.array(dataset["normalization_hi"])))
    result = dict(fold=fold, arm=arm, epoch=choice["epoch"], ids=ids, diagnostics={})
    for key, digest in choice["checkpoints"].items():
        if directory_digest(folder / key) != digest:
            raise ValueError("Checkpoint changed after selection")
        epoch = int(key)
        row = rows[epoch - 1]
        model = _load(folder, protocol, arm, row)
        counts, _, contacts = record(model, X)
        decoder = iris.LogisticRegression(max_iter=1000, random_state=protocol["seed"]).fit(counts, y)
        test, motor, _ = record(model, T)
        pred = decoder.predict(test).tolist()
        result["diagnostics"][key] = dict(train_counts=counts.tolist(), test_counts=test.tolist(),
                                          weights=row["weights"], active_train_contacts=contacts)
        if epoch == choice["epoch"]:
            result["motor_counts"] = motor.tolist()
            result["motor"] = np.where(motor.max(axis=1) > 0, motor.argmax(axis=1), -1).tolist()
            result["probe"] = pred
        if epoch == protocol["epochs"]:
            result["terminal_probe"] = pred
            # Exploratory check specified after initial validation, before test.
            # Use the shared anatomical wiring even in the direct-only control.
            path = model.get_projection("cortex", "motor")
            cells = np.unique(path.syn_pre[:path.n_synapses].cpu().numpy())
            result["projecting_cells"] = cells.tolist()
            restricted = iris.LogisticRegression(max_iter=1000, random_state=protocol["seed"])
            restricted.fit(counts[:, cells], y)
            result["terminal_projecting_probe"] = restricted.predict(test[:, cells]).tolist()
    print(f"Scored fold {fold} {arm}", flush=True)
    return result


def summarize(plans, results):
    """Pool each flower once per arm, keeping probe accuracy separate."""
    labels = iris.load_iris().target
    pooled = {arm: {k: np.full(len(labels), -2) for k in OUTCOMES} for arm in paths.ARMS}
    for plan, result in zip(plans, results, strict=True):
        arm, fold = plan["arm"], plan["fold"]
        ids = paths.spec.split(fold)[2]
        if (arm != result["arm"] or fold != result["fold"] or plan["epoch"] != result["epoch"]
                or result["ids"] != ids.tolist() or (pooled[arm]["motor"][ids] != -2).any()):
            raise ValueError("Duplicate or mismatched fold")
        counts = np.asarray(result["motor_counts"])
        if (counts.shape != (len(ids), iris.N_MOTOR) or counts.dtype.kind not in "iu"
                or np.any(counts < 0) or np.any(counts > iris.TEST_PRESENT_STEPS)
                or np.where(counts.max(axis=1) > 0, counts.argmax(axis=1), -1).tolist() != result["motor"]):
            raise ValueError("Invalid motor counts")
        for key in OUTCOMES:
            pred = np.asarray(result[key])
            if (pred.shape != ids.shape or pred.dtype.kind not in "iu"
                    or not np.isin(pred, [-1, 0, 1, 2] if key == "motor" else [0, 1, 2]).all()):
                raise ValueError("Invalid prediction")
            pooled[arm][key][ids] = pred
    if any((p == -2).any() for arm in pooled.values() for p in arm.values()):
        raise ValueError("Incomplete test coverage")
    arms = {arm: {k: dict(predictions=p.tolist(), **_metrics(labels, p)) for k, p in preds.items()}
            for arm, preds in pooled.items()}
    comparisons = {}
    for a, b in (("both", "direct"), ("cortical", "both"), ("plastic", "cortical")):
        comparisons[f"{a}_minus_{b}"] = {k: _contrast(labels, pooled[a][k], pooled[b][k])
                                         for k in OUTCOMES}
    return dict(arms=arms, comparisons=comparisons)


def run(root, workers):
    folder = root / "evaluation"
    if folder.exists():
        raise FileExistsError(folder)
    sources = {p.name: _sha(p) for p in (Path(__file__), Path(__file__).with_name("iris_growth_summary.py"),
                                         Path(__file__).with_name("iris_specialization_summary.py"))}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(select, root, fold, arm)
                for arm in paths.ARMS for fold in range(paths.spec.FOLDS)]
        plans = [job.result() for job in jobs]
        folder.mkdir()
        locked = folder / "selection.json"
        atomic_json(locked, dict(plans=plans, source_sha256=sources,
                                 exploratory_after_initial_validation=["terminal_projecting_probe"]))
        digest = _sha(locked)
        jobs = [pool.submit(score, root, choice) for choice in plans]
        results = [job.result() for job in jobs]
    if _sha(locked) != digest or any(_sha(Path(__file__).with_name(k)) != v for k, v in sources.items()):
        raise ValueError("Selection or scoring sources changed during evaluation")
    report = summarize(plans, results)
    atomic_json(folder / "summary.json", dict(complete=True, selection_sha256=digest,
                                              scores=results, **report))
    for arm, outcomes in report["arms"].items():
        print(arm, {k: (v["test_correct"], v["silent_samples"]) for k, v in outcomes.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(args.root, args.workers)
