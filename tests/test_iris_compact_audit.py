"""Audit synthetic compact records using seeded wiring, without simulation."""

import json

import numpy as np
import pytest

from examples import iris_compact as compact
from examples.iris_compact_audit import audit, cost


def _record(start, errors=2):
    iris = compact.iris
    dataset, _, y, _, val = compact.training_data(0)
    protocol = dict(fold=0, start=start, seed=502, dataset=dataset, source_sha256=compact.hashes(),
                    numpy=np.__version__, torch=compact.torch.__version__, sklearn=compact.sklearn.__version__)
    model = iris.build_brain(502)
    growth = compact.CortexGrowth(model, "small", initial_weight=.01, stdp_scale=1., initial_size=start)
    ids = np.arange(96) if start == 20 else np.concatenate([np.flatnonzero(y == c)[:10] for c in range(3)])
    inputs = np.zeros((len(ids), 80), dtype=int)
    outputs = np.zeros((len(ids), 3), dtype=int)
    if start == 10:
        # A tie, errors in the opposite direction and one non-recurring pair.
        outputs[0] = [1, 1, 1]
        outputs[10:9 + errors, 0] = 2
        outputs[20, 0] = 1
    size, evidence = compact.growth_size(outputs, y[ids])
    probe = dict(ids=ids.tolist(), inputs=inputs.tolist(), outputs=outputs.tolist(),
                 cost=compact.train_cost(model, len(ids) * 80))
    record = dict(complete=True, protocol=protocol, arms={}, probe=probe,
                  prefix_cost=compact.train_cost(model, 96 * 70 * 7))
    if start == 10:
        record["evidence"] = evidence
    validation = dict(spike_accuracy=1., spike_predictions=val.tolist(), silent_samples=0,
                      counts=np.eye(3, dtype=int)[val].tolist())
    targets = {"fixed10": 10, "adaptive": size, "preset": 20, "fixed20": 20, "reference": 40}
    for arm in sorted(compact.STARTS[start], key=targets.get):
        growth.next_size = targets[arm]
        growth.begin_epoch()
        pairs = compact.spec.assignments(model, inputs, outputs, y[ids], 1502, start=start)
        epochs = [dict(epoch=i, cost=compact.train_cost(model, 96 * 70 + 40), validation=validation)
                  for i in range(8, 16)]
        record["arms"][arm] = dict(size=targets[arm], pairs=pairs, epochs=epochs)
    return record


@pytest.mark.parametrize("start, errors, expected", [
    (10, 1, 10), (10, 2, 14), (10, 6, 20), (20, 2, 40),
])
def test_full_training_and_probe_accounting(tmp_path, start, errors, expected):
    record = _record(start, errors)
    (tmp_path / "training.json").write_text(json.dumps(record))
    assert audit(tmp_path, 0, start) == record
    assert record["arms"]["adaptive" if start == 10 else "reference"]["size"] == expected
    for arm, run in record["arms"].items():
        totals = cost(record, arm)
        prefix = 96 * 70 * 7
        if not arm.startswith("fixed"):
            prefix += (30 if start == 10 else 96) * 80
        tail = (96 * 70 + 40) * 8
        assert totals["steps"] == prefix + tail
        assert totals["cortical_updates"] == start * prefix + run["size"] * tail
        assert totals["neuron_updates"] == totals["cortical_updates"] + 83 * totals["steps"]
        assert totals["synapse_steps"] == (prefix * record["prefix_cost"]["synapse_steps"] // (96 * 70 * 7)
                                           + 8 * run["epochs"][0]["cost"]["synapse_steps"])


@pytest.mark.parametrize("key, value", [
    ("complete", False), ("protocol.source_sha256", {}), ("protocol.dataset.train_ids", []),
    ("protocol.dataset.normalization_lo", [0] * 4), ("prefix_cost.steps", 47041),
    ("probe.cost.steps", 2410), ("probe.ids", []), ("probe.outputs.0", [-1, 1, 0]),
    ("evidence", [[0] * 3] * 3), ("arms.adaptive.size", 16), ("arms.preset.pairs", []),
    ("arms.adaptive.epochs.1.epoch", 10), ("arms.fixed10.epochs.2.cost.synapse_steps", 0),
    ("arms.preset.epochs.0.validation.spike_accuracy", 0.),
])
def test_reject_inconsistent_training(tmp_path, key, value):
    record = _record(10)
    row = record
    for token in key.split(".")[:-1]:
        row = row[int(token) if token.isdigit() else token]
    token = key.split(".")[-1]
    row[int(token) if token.isdigit() else token] = value
    (tmp_path / "training.json").write_text(json.dumps(record))
    with pytest.raises(ValueError):
        audit(tmp_path, 0, 10)


def test_identical_growth_requires_identical_history(tmp_path):
    record = _record(10, errors=6)
    row = record["arms"]["adaptive"]["epochs"][0]
    steps = row["cost"]["steps"]
    row["cost"] = {k: v // steps * (steps + 40) for k, v in row["cost"].items()}
    (tmp_path / "training.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Equal-size"):
        audit(tmp_path, 0, 10)
