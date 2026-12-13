"""Train paired compact Iris models. No test predictions are made here."""

import argparse
import copy
import hashlib
from pathlib import Path

import numpy as np
import sklearn
import torch

from examples import iris_benchmark as iris
from examples import iris_specialization as spec
from examples.iris_growth import CortexGrowth
from examples.training_checkpoint import atomic_json, save_training_checkpoint


STARTS = {10: ("fixed10", "preset", "adaptive"), 20: ("fixed20", "reference")}
PROBE_PER_CLASS = 10
CAP = 20


def hashes():
    return {**spec.source_hashes(),
            "examples/iris_compact.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def training_data(fold):
    train, val, test = spec.split(fold)
    raw = iris.load_iris()
    lo, hi = raw.data[train].min(axis=0), raw.data[train].max(axis=0)
    dataset = dict(train_ids=train.tolist(), validation_ids=val.tolist(), test_ids=test.tolist(),
                   normalization_lo=lo.tolist(), normalization_hi=hi.tolist())
    X = iris.place_field_encode(iris.normalize_features(raw.data[train], lo, hi))
    V = iris.place_field_encode(iris.normalize_features(raw.data[val], lo, hi))
    return dataset, X, raw.target[train], V, raw.target[val]


def growth_size(outputs, labels):
    """Reserve two cells per ambiguous flower in a recurring species pair."""
    pairs = np.zeros((3, 3), dtype=int)
    for row, label in zip(outputs, labels):
        if not row.any():
            continue
        rival = max((i for i in range(3) if i != label), key=lambda i: row[i])
        if row[rival] >= row[label]:
            pairs[min(label, rival), max(label, rival)] += 1
    recurring = int(pairs[pairs >= 2].sum())
    return min(CAP, 10 + 2 * recurring), pairs.tolist()


def train_cost(model, steps):
    """Count work for simulated steps, excluding storage and wall time."""
    regions = list(model.regions.values())
    return dict(steps=steps, cortical_updates=steps * model.regions["cortex"].n_neurons,
                neuron_updates=steps * sum(r.n_neurons for r in regions),
                synapse_steps=steps * sum(p.n_synapses for p in regions + model.projections))


def run(fold, start, root):
    folder = root / f"fold-{fold}" / str(start)
    dataset, X, y, V, v = training_data(fold)
    seed = spec.SPLIT_SEED + 1 + fold
    protocol = dict(fold=fold, start=start, seed=seed, dataset=dataset, source_sha256=hashes(),
                    numpy=np.__version__, torch=torch.__version__, sklearn=sklearn.__version__)
    report = dict(complete=False, protocol=protocol, arms={})
    folder.mkdir(parents=True, exist_ok=False)
    output = folder / "training.json"
    atomic_json(output, report)
    model = iris.build_brain(seed)
    growth = CortexGrowth(model, "small", initial_weight=iris.READOUT_INIT_WEIGHT,
                          stdp_scale=iris.STDP_SCALE, initial_size=start)
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(len(y)) for _ in range(iris.EPOCHS)]
    for epoch in range(1, spec.BIRTH + 1):
        iris.train_epoch(model, X, y, orders[epoch - 1], epoch)
        print(f"Shared epoch {epoch}", flush=True)
    report["prefix_cost"] = train_cost(model, model.step_count)

    # Draw once, before branching. The reference reproduces the earlier 96-row probe.
    ids = np.arange(len(y)) if start == 20 else np.concatenate(
        [np.flatnonzero(y == c)[:PROBE_PER_CLASS] for c in range(3)])
    inputs, outputs = spec.probe(model, X[ids])
    adaptive, evidence = growth_size(outputs, y[ids])
    report["probe"] = dict(ids=ids.tolist(), inputs=inputs.tolist(), outputs=outputs.tolist(),
                           cost=train_cost(model, len(ids) * iris.TEST_PRESENT_STEPS))
    if start == 10:
        report["evidence"] = evidence
    targets = {"fixed10": 10, "fixed20": 20, "preset": CAP, "adaptive": adaptive, "reference": 40}
    for arm in STARTS[start]:
        branch, controller = copy.deepcopy((model, growth))
        size = targets[arm]
        pairs = []
        if size > start:
            controller.next_size = size
            controller.begin_epoch()
            pairs = spec.assignments(branch, inputs, outputs, y[ids], seed + 1000, start=start)
            spec.specialize(branch, inputs, pairs, "uniform", start=start)
        run = dict(size=size, pairs=pairs, epochs=[])
        report["arms"][arm] = run
        for epoch in range(spec.BIRTH + 1, iris.EPOCHS + 1):
            before = branch.step_count
            iris.train_epoch(branch, X, y, orders[epoch - 1], epoch)
            cost = train_cost(branch, branch.step_count - before)
            val = iris.evaluate(branch, V, v)
            row = dict(epoch=epoch, cost=cost, validation=iris.evaluation_payload(val))
            run["epochs"].append(row)
            save_training_checkpoint(branch, folder / arm / str(epoch),
                                     dict(protocol=protocol, arm=arm, epoch=epoch))
            print(f"{arm} n={size} epoch {epoch} validation {val.spike_accuracy:.2%}", flush=True)
            atomic_json(output, report)
    if protocol["source_sha256"] != hashes():
        raise RuntimeError("Compact training sources changed")
    report["complete"] = True
    atomic_json(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, required=True, choices=range(spec.FOLDS))
    parser.add_argument("--start", type=int, choices=STARTS, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    run(args.fold, args.start, args.root)
