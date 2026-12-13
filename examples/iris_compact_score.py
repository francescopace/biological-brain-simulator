"""Lock the compact Iris checkpoints on validation before scoring any test fold."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from examples import iris_benchmark as iris
from examples import iris_compact as compact
from examples import iris_specialization as spec
from examples.iris_batch import evaluate_batch
from examples.iris_compact_audit import audit, cost
from examples.iris_growth_summary import _correct
from examples.iris_specialization_summary import _contrast, _metrics
from examples.training_checkpoint import atomic_json, load_training_checkpoint


READOUTS = ("plain", "weighted")


def feature_gains(X, y):
    """Fisher ratios for the four training measurements, with mean gain one."""
    groups = [X[y == c] for c in np.unique(y)]
    mean = X.mean(axis=0)
    between = sum(len(g) * (g.mean(axis=0) - mean) ** 2 for g in groups)
    within = sum(((g - g.mean(axis=0)) ** 2).sum(axis=0) for g in groups)
    ratio = between / np.maximum(within, 1e-12)
    return ratio / ratio.mean() if ratio.any() else np.ones_like(ratio)


def weight_readout(model, gains):
    """Scale only the direct sensory-to-motor synapses of a loaded copy."""
    path = model.get_projection("input", "motor")
    n = path.n_synapses
    w = path.syn_weight[:n]
    feature = path.syn_pre[:n].long() // iris.N_BINS_PER_FEATURE
    scale = torch.as_tensor(gains, dtype=w.dtype, device=w.device)
    w.mul_(scale[feature]).clamp_(path.syn_min_weight[:n], path.syn_max_weight[:n])


def _load(folder, protocol, arm, epoch, size):
    model, cursor = load_training_checkpoint(folder / arm / str(epoch), protocol)
    if (cursor["arm"] != arm or cursor["epoch"] != epoch
            or model.regions["cortex"].n_neurons != size):
        raise ValueError("Wrong compact checkpoint")
    return model


def select(root, fold, start):
    """Reconstruct the training decisions and independently select each readout."""
    folder = root / f"fold-{fold}" / str(start)
    record = audit(folder, fold, start)
    protocol = record["protocol"]
    _, _, y, V, v = compact.training_data(fold)
    gains = feature_gains(iris.load_iris().data[protocol["dataset"]["train_ids"]], y)
    plan = dict(protocol=protocol, gains=gains.tolist(), arms={})
    for arm, run in record["arms"].items():
        rows = []
        for r in run["epochs"]:
            model = _load(folder, protocol, arm, r["epoch"], run["size"])
            weight_readout(model, gains)
            weighted = iris.evaluation_payload(evaluate_batch(model, V, v))
            rows.append(dict(epoch=r["epoch"], plain=r["validation"], weighted=weighted))
        chosen = {key: max(rows, key=lambda row: row[key]["spike_accuracy"])["epoch"]
                  for key in READOUTS}
        plan["arms"][arm] = dict(size=run["size"], cost=cost(record, arm),
                                  epochs=rows, selected=chosen)
    print(f"Selected fold {fold}, initial size {start}", flush=True)
    return plan


def _ablation(model, V, v, replay, source, start=0):
    """Temporarily silence a motor input on the frozen validation model."""
    path = model.get_projection(source, "motor")
    n = path.n_synapses
    weights = path.syn_weight[:n]
    saved = weights.clone()
    try:
        weights[path.syn_pre[:n] >= start] = 0
        muted = evaluate_batch(model, V, v)
    finally:
        weights.copy_(saved)
    pred = muted.spike_predictions
    return dict(correct=int(np.sum(pred == v)), silent=int(np.sum(pred < 0)),
                changed=int(np.sum(pred != replay["spike_predictions"])))


def score(root, plan):
    """Replay validation and use the scalar simulator for every held-out prediction."""
    protocol = plan["protocol"]
    fold, start = protocol["fold"], protocol["start"]
    folder = root / f"fold-{fold}" / str(start)
    dataset, _, _, V, v = compact.training_data(fold)
    raw = iris.load_iris()
    ids = dataset["test_ids"]
    X = iris.place_field_encode(iris.normalize_features(raw.data[ids],
                                np.array(dataset["normalization_lo"]), np.array(dataset["normalization_hi"])))
    results = dict(fold=fold, start=start)
    for arm, run in plan["arms"].items():
        results[arm] = {}
        for key, epoch in run["selected"].items():
            model = _load(folder, protocol, arm, epoch, run["size"])
            if key == "weighted":
                weight_readout(model, plan["gains"])
            replay = iris.evaluation_payload(iris.evaluate(model, V, v))
            if replay != run["epochs"][epoch - spec.BIRTH - 1][key]:
                raise ValueError("Selected validation responses did not reproduce")
            muted = {src: _ablation(model, V, v, replay, src) for src in ("cortex", "input")}
            if run["size"] > start:
                muted["added"] = _ablation(model, V, v, replay, "cortex", start)
            test = iris.evaluation_payload(iris.evaluate(model, X, raw.target[ids]))
            test["muted_validation"] = muted
            results[arm][key] = test
    if start == 10:
        _, T, t, _, _ = compact.training_data(fold)
        lr = iris.LogisticRegression(max_iter=1000, random_state=protocol["seed"]).fit(T, t)
        results["logistic"] = lr.predict(X).tolist()
    print(f"Scored fold {fold}, initial size {start}", flush=True)
    return results


def summarize(plans, results):
    raw = iris.load_iris()
    y = raw.target
    pooled, runs = {}, {}
    for plan, scores in zip(plans, results, strict=True):
        protocol = plan["protocol"]
        if (scores["fold"], scores["start"]) != (protocol["fold"], protocol["start"]):
            raise ValueError("Scores belong to a different fold or initial size")
        ids = protocol["dataset"]["test_ids"]
        if protocol["start"] == 10:
            linear = np.asarray(scores["logistic"])
            if (linear.shape != (len(ids),) or linear.dtype.kind not in "iu"
                    or not np.isin(linear, [0, 1, 2]).all()):
                raise ValueError("Invalid logistic predictions")
            pooled.setdefault("logistic", np.full(len(y), -2))[ids] = linear
            runs.setdefault("logistic", []).append(dict(fold=protocol["fold"], **_metrics(y[ids], linear)))
        for name, run in plan["arms"].items():
            for key, epoch in run["selected"].items():
                arm = f"{name}_{key}"
                _correct(scores[name][key], y[ids])
                pred = np.asarray(scores[name][key]["spike_predictions"])
                all_pred = pooled.setdefault(arm, np.full(len(y), -2))
                if (all_pred[ids] != -2).any():
                    raise ValueError("Repeated test rows")
                all_pred[ids] = pred
                runs.setdefault(arm, []).append(dict(fold=protocol["fold"], size=run["size"],
                      cost=run["cost"], epoch=epoch, **_metrics(y[ids], pred)))
    expected = {f"{arm}_{key}" for names in compact.STARTS.values() for arm in names for key in READOUTS}
    if set(pooled) != expected | {"logistic"} or any((p == -2).any() for p in pooled.values()):
        raise ValueError("Incomplete test coverage")
    arms = {}
    for arm, pred in pooled.items():
        rows = runs[arm]
        costs = {k: sum(row["cost"][k] for row in rows) for k in rows[0].get("cost", {})}
        arms[arm] = dict(runs=rows, cost=costs, predictions=pred.tolist(), **_metrics(y, pred))
    primary = pooled["adaptive_weighted"]
    return dict(arms=arms, adaptive_weighted_minus={k: _contrast(y, primary, p) for k, p in pooled.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    root = args.root
    folder = root / "evaluation"
    if args.workers < 1 or folder.exists():
        parser.error("Use positive workers and a fresh evaluation directory")
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
               (Path(__file__), *(Path(__file__).parent / name for name in
               ("iris_batch.py", "iris_compact_audit.py", "iris_growth_summary.py",
                "iris_specialization_summary.py")))}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(select, root, fold, start)
                for fold in range(spec.FOLDS) for start in compact.STARTS]
        plans = [job.result() for job in jobs]
        folder.mkdir()
        locked = folder / "selection.json"
        atomic_json(locked, dict(plans=plans, source_sha256=sources))
        digest = hashlib.sha256(locked.read_bytes()).hexdigest()
        jobs = [pool.submit(score, root, plan) for plan in plans]
        results = [job.result() for job in jobs]
    if hashlib.sha256(locked.read_bytes()).hexdigest() != digest:
        raise ValueError("Selection changed during scoring")
    report = summarize(plans, results)
    report.update(complete=True, selection_sha256=digest, scores=results)
    atomic_json(folder / "summary.json", report)
    for name, row in report["arms"].items():
        print(f"{name} {row['test_correct']}/150 ({row['test_accuracy']:.2%})")


if __name__ == "__main__":
    main()
