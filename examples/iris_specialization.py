"""Compare matched newborn sensory synapses on five held-out Iris folds."""

import argparse
import copy
import hashlib
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

from examples import iris_benchmark as iris
from examples._utils import inference_brain, reset_independent_state
from examples.iris_growth import BLOCK, CortexGrowth
from examples.training_checkpoint import atomic_json, load_training_checkpoint, save_training_checkpoint


ARMS = ("fixed", "random", "uniform", "focused")
FOLDS = 5
SPLIT_SEED = 501
BIRTH = 7


def split(fold):
    """Keep both copies of the repeated measurement in the same partition."""
    if fold not in range(FOLDS):
        raise ValueError("Invalid Iris fold")
    raw = iris.load_iris()
    cv = StratifiedKFold(FOLDS, shuffle=True, random_state=SPLIT_SEED)
    pool, test = list(cv.split(raw.data, raw.target))[fold]
    train, val = train_test_split(pool, test_size=.2, stratify=raw.target[pool],
                                  random_state=SPLIT_SEED + 1 + fold)
    seen = set()
    for ids in (train, val, test):
        rows = set(map(tuple, raw.data[ids]))
        if seen & rows:
            raise ValueError("Identical Iris measurements cross partitions")
        seen.update(rows)
    return train, val, test


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    paths = [root / "examples" / name for name in
             ("iris_specialization.py", "iris_benchmark.py", "iris_growth.py",
              "_utils.py", "training_checkpoint.py")]
    paths.extend(sorted((root / "src").glob("*.py")))
    paths.append(root / "src/heun_native.c")
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def probe(brain, X):
    """One teacher-free response per training flower on an independent copy."""
    model = inference_brain(brain)
    sensory = model.regions["input"]
    inputs, outputs = [], []
    for x in X:
        reset_independent_state(model)
        before = sensory.total_spikes.clone()
        counts, _ = iris.present(model, x)
        inputs.append((sensory.total_spikes - before).cpu().numpy())
        outputs.append(counts)
    return np.stack(inputs), np.stack(outputs)


def nearest_rival(inputs, labels, anchor, classes):
    candidates = np.flatnonzero(np.isin(labels, classes))
    distance = np.sum((inputs[candidates] - inputs[anchor]) ** 2, axis=1)
    return int(candidates[distance.argmin()])


def assignments(brain, inputs, outputs, labels, seed, *, start=BLOCK):
    """Pair a low-margin anchor with a uniform anchor of the same class."""
    rng = np.random.default_rng(seed)
    rivals = outputs.copy()
    rivals[np.arange(len(labels)), labels] = -1
    margin = outputs[np.arange(len(labels)), labels] - rivals.max(axis=1)
    silent = outputs.max(axis=1) == 0
    priority = np.lexsort((rng.permutation(len(labels)), margin, silent))
    motor = brain.get_projection("cortex", "motor")
    pre = motor.syn_pre[:motor.n_synapses].cpu().numpy()
    post = motor.syn_post[:motor.n_synapses].cpu().numpy()
    used = set()
    pools = {c: list(rng.permutation(np.flatnonzero(labels == c))) for c in np.unique(labels)}
    pairs = []
    for cell in range(start, brain.regions["cortex"].n_neurons):
        targets = post[pre == cell]
        if not len(targets):
            continue
        anchor = next(int(i) for i in priority if i not in used and labels[i] in targets)
        used.add(anchor)
        control = int(pools[labels[anchor]].pop())
        # If several rival outputs tie, use the closest sensory spike pattern.
        competitors = np.flatnonzero(rivals[anchor] == rivals[anchor].max())
        rival = nearest_rival(inputs, labels, anchor, competitors)
        other = nearest_rival(inputs, labels, control, [labels[rival]])
        pairs.append(dict(cell=cell, margin=int(margin[anchor]), silent=bool(silent[anchor]),
                          focused=[anchor, rival], uniform=[control, other]))
    return pairs


def specialize(brain, inputs, pairs, arm, *, start=BLOCK):
    """Reorder each new cell's own input weights, keeping delays and total drive budget."""
    if arm not in ("focused", "uniform"):
        raise ValueError("Expected an anchor selection rule")
    path = brain.get_projection("input", "cortex")
    n = path.n_synapses
    for pair in pairs:
        cell = pair["cell"]
        if not start <= cell < brain.regions["cortex"].n_neurons:
            raise ValueError("Only newly recruited cells can be specialized")
        anchor, rival = pair[arm]
        edges = torch.where(path.syn_post[:n] == cell)[0]
        bins = path.syn_pre[edges].cpu().numpy()
        contrast = inputs[anchor, bins] - inputs[rival, bins]
        weights = path.syn_weight[edges]
        # Preserve the old ranking on bins with identical spike contrasts.
        order = np.lexsort((weights.cpu().numpy(), contrast))
        idx = torch.as_tensor(order, device=edges.device)
        path.syn_weight[edges[idx]] = weights.sort().values


def train_arm(brain, X, y, X_val, y_val, orders, folder, protocol, arm):
    epochs = []
    best = None
    for epoch in range(BIRTH + 1, iris.EPOCHS + 1):
        iris.train_epoch(brain, X, y, orders[epoch - 1], epoch)
        val = iris.evaluate(brain, X_val, y_val)
        epochs.append(dict(epoch=epoch, validation=iris.evaluation_payload(val)))
        if best is None or val.spike_accuracy > best_score:
            best, best_score, selected = copy.deepcopy(brain), val.spike_accuracy, epoch
        print(f"{arm} epoch {epoch} validation {val.spike_accuracy:.2%}", flush=True)
    best.reset_traces()
    save_training_checkpoint(best, folder / arm, dict(protocol=protocol, arm=arm,
                             completed_epochs=selected, selected_by="validation"))
    return dict(epochs=epochs, best_epoch=selected)


def run_fold(fold, folder):
    train, val, test = split(fold)
    seed = SPLIT_SEED + 1 + fold
    raw = iris.load_iris()
    lo, hi = raw.data[train].min(axis=0), raw.data[train].max(axis=0)

    def encoded(ids):
        return iris.place_field_encode(iris.normalize_features(raw.data[ids], lo, hi))

    X, y = encoded(train), raw.target[train]
    X_val, y_val = encoded(val), raw.target[val]
    protocol = dict(fold=fold, seed=seed, train_ids=train.tolist(), validation_ids=val.tolist(),
                    test_ids=test.tolist(), normalization_lo=lo.tolist(), normalization_hi=hi.tolist(),
                    source_sha256=source_hashes(), numpy=np.__version__, torch=torch.__version__,
                    sklearn=sklearn.__version__)
    folder.mkdir(parents=True, exist_ok=False)
    report = dict(complete=False, protocol=protocol, arms={})
    output = folder / "summary.json"
    atomic_json(output, report)
    brain = iris.build_brain(seed)
    growth = CortexGrowth(brain, "small", initial_weight=iris.READOUT_INIT_WEIGHT,
                          stdp_scale=iris.STDP_SCALE)
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(len(y)) for _ in range(iris.EPOCHS)]
    for epoch in range(1, BIRTH + 1):
        iris.train_epoch(brain, X, y, orders[epoch - 1], epoch)
        print(f"Shared epoch {epoch}", flush=True)
    inputs, outputs = probe(brain, X)
    fixed = copy.deepcopy(brain)
    growth.next_size = 2 * BLOCK
    growth.begin_epoch()
    pairs = assignments(brain, inputs, outputs, y, seed + 1000)
    report["probe"] = dict(input_counts=inputs.tolist(), motor_counts=outputs.tolist(), pairs=pairs)
    atomic_json(output, report)
    for arm in ARMS:
        model = fixed if arm == "fixed" else copy.deepcopy(brain)
        if arm in ("uniform", "focused"):
            specialize(model, inputs, pairs, arm)
        report["arms"][arm] = train_arm(model, X, y, X_val, y_val, orders, folder, protocol, arm)
        atomic_json(output, report)

    # All four choices are locked before any test response is computed.
    X_test = encoded(test)
    for arm, result in report["arms"].items():
        model, cursor = load_training_checkpoint(folder / arm, protocol)
        if cursor["arm"] != arm or cursor["completed_epochs"] != result["best_epoch"]:
            raise ValueError("Inconsistent selected checkpoint")
        score = iris.evaluate(model, X_test, raw.target[test])
        result["test"] = iris.evaluation_payload(score)
    baseline = iris.LogisticRegression(max_iter=1000, random_state=seed).fit(X, y)
    report["baseline_predictions"] = baseline.predict(X_test).tolist()
    if protocol["source_sha256"] != source_hashes():
        raise RuntimeError("Experiment sources changed during training")
    report["complete"] = True
    atomic_json(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(FOLDS), required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    run_fold(args.fold, args.root / f"fold-{args.fold}")
