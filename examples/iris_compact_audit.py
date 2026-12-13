"""Verify compact Iris training records without loading held-out predictions."""

import json
from pathlib import Path

import numpy as np
import sklearn
import torch

from examples import iris_benchmark as iris
from examples import iris_compact as compact
from examples import iris_specialization as spec
from examples.iris_growth import CortexGrowth
from examples.iris_growth_summary import _correct


def cost(record, arm):
    """Charge each branch for its full training history, excluding validation."""
    parts = [record["prefix_cost"], *(r["cost"] for r in record["arms"][arm]["epochs"])]
    if arm not in ("fixed10", "fixed20"):
        parts.append(record["probe"]["cost"])
    return {key: sum(part[key] for part in parts) for key in parts[0]}


def _training_cost(part, model, flowers):
    # Each flower incurs one 10-step reward pulse. A wrong non-silent
    # response adds a second presentation and a 10-step punishment pulse.
    pulse = iris.TRAIN_PRESENT_STEPS + 10
    extra = part["steps"] - flowers * (pulse + iris.REST_STEPS)
    if (type(part["steps"]) is not int or not 0 <= extra <= flowers * pulse or extra % pulse
            or part != compact.train_cost(model, part["steps"])):
        raise ValueError("Invalid training cost")


def _adaptive_size(outputs, labels, evidence):
    # Independently tabulate non-silent ties and mistakes by unordered class pair.
    rival = outputs.copy()
    row = np.arange(len(labels))
    rival[row, labels] = -1
    ambiguous = (outputs.max(axis=1) > 0) & (rival.max(axis=1) >= outputs[row, labels])
    a, b = labels[ambiguous], rival.argmax(axis=1)[ambiguous]
    pairs = np.zeros((3, 3), dtype=int)
    np.add.at(pairs, (np.minimum(a, b), np.maximum(a, b)), 1)
    if pairs.tolist() != evidence:
        raise ValueError("Probe evidence disagrees with motor counts")
    return min(compact.CAP, 10 + 2 * int(pairs[pairs >= 2].sum()))


def audit(path, fold, start):
    """Return one verified training record, reconstructing wiring without stepping."""
    record = json.loads((Path(path) / "training.json").read_text())
    if (start not in compact.STARTS or not record["complete"]
            or set(record["arms"]) != set(compact.STARTS[start])):
        raise ValueError("Incomplete compact training study")
    dataset, _, y, _, val_y = compact.training_data(fold)
    seed = spec.SPLIT_SEED + 1 + fold
    expected = dict(fold=fold, start=start, seed=seed, dataset=dataset, source_sha256=compact.hashes(),
                    numpy=np.__version__, torch=torch.__version__, sklearn=sklearn.__version__)
    if record["protocol"] != expected:
        raise ValueError("Compact protocol, source or dataset mismatch")

    model = iris.build_brain(seed)
    growth = CortexGrowth(model, "small", initial_weight=iris.READOUT_INIT_WEIGHT,
                          stdp_scale=iris.STDP_SCALE, initial_size=start)
    _training_cost(record["prefix_cost"], model, len(y) * spec.BIRTH)
    probe = record["probe"]
    ids = np.arange(len(y)) if start == 20 else np.concatenate(
        [np.flatnonzero(y == c)[:compact.PROBE_PER_CLASS] for c in range(3)])
    if probe["ids"] != ids.tolist() or probe["cost"] != compact.train_cost(model, len(ids) * iris.TEST_PRESENT_STEPS):
        raise ValueError("Unexpected training probe or probe cost")
    inputs, outputs = np.asarray(probe["inputs"]), np.asarray(probe["outputs"])
    for data, width in ((inputs, iris.N_INPUT), (outputs, iris.N_MOTOR)):
        if (data.shape != (len(ids), width) or data.dtype.kind not in "iu"
                or (data < 0).any() or (data > iris.TEST_PRESENT_STEPS).any()):
            raise ValueError("Invalid probe spike counts")
    sizes = {"fixed10": 10, "fixed20": 20, "preset": compact.CAP, "reference": 40}
    if start == 10:
        sizes["adaptive"] = _adaptive_size(outputs, y[ids], record["evidence"])

    # Visit expected sizes in ascending order to reuse the same nested template.
    seen = {}
    for arm in sorted(record["arms"], key=sizes.get):
        run = record["arms"][arm]
        size = sizes[arm]
        growth.next_size = size
        growth.begin_epoch()
        pairs = spec.assignments(model, inputs, outputs, y[ids], seed + 1000, start=start) if size > start else []
        if run["size"] != size or run["pairs"] != pairs:
            raise ValueError(f"Incorrect cortical size or assignments for {arm}")
        if [r["epoch"] for r in run["epochs"]] != list(range(spec.BIRTH + 1, iris.EPOCHS + 1)):
            raise ValueError(f"Incomplete training history for {arm}")
        for row in run["epochs"]:
            _training_cost(row["cost"], model, len(y))
            _correct(row["validation"], val_y)
        if size in seen and run != seen[size]:
            raise ValueError("Equal-size branches from a shared prefix must agree")
        seen[size] = run
    return record
