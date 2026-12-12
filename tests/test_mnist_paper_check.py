import copy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from examples import mnist_paper_check as pilot
from examples.mnist_paper_check import decoders, train_pair, weight_diagnostics
from examples.mnist_paper_reference import ReferenceConfig, ReferenceNetwork


def test_zero_learning_rate_paired_training_replays_exactly():
    config = replace(ReferenceConfig(), n_input=8, n_exc=2, incoming_sum=4.,
                     min_spikes=1, eta_pre=0., eta_post=0.)
    left = ReferenceNetwork(config)
    right = copy.deepcopy(left)
    images = np.array([[255.] * 8, [230.] * 8])
    checkpoints = []
    records = train_pair(left, right, images, seed=42,
                        callback=lambda n, rows: checkpoints.append((n, len(rows))))
    assert left.state_digest() == right.state_digest()
    assert checkpoints == [(1, 1), (2, 2)]
    assert sorted(r['training_index'] for r in records) == [0, 1]
    attempts = sum(r['attempts'] for r in records)
    assert left.step_count == attempts * round((config.presentation_ms + config.rest_ms) / config.dt)


def test_paired_training_rejects_different_initial_states():
    a, b = ReferenceNetwork(), ReferenceNetwork(seed=42)
    with pytest.raises(ValueError, match='identical'):
        train_pair(a, b, np.ones((1, 784)), seed=42)


def test_common_decoders_do_not_fit_validation_labels():
    rng = np.random.default_rng(3)
    train, valid = rng.poisson(2, (100, 12)), rng.poisson(2, (20, 12))
    tv, vv = rng.normal(size=(100, 12)), rng.normal(size=(20, 12))
    first = decoders(train, tv, np.arange(100) % 10, valid, vv, np.zeros(20, dtype=int))
    second = decoders(train, tv, np.arange(100) % 10, valid, vv, np.ones(20, dtype=int))
    for decoder in first:
        assert first[decoder]['predictions'] == second[decoder]['predictions']
    assert first['class_average']['assignments'] == second['class_average']['assignments']


def test_weight_diagnostics_are_read_only_and_report_identity():
    model = ReferenceNetwork()
    before = model.state_digest()
    diagnostics = weight_diagnostics(model, model)
    assert diagnostics['relative_l1_from_initial'] == 0
    assert 0 < diagnostics['mean_off_diagonal_weight_cosine'] < 1
    assert 0 < diagnostics['mean_normalized_weight_entropy'] < 1
    assert model.state_digest() == before


@pytest.mark.parametrize("shared", [True, False])
def test_pilot_from_fresh_learning_studies_without_historical_preflight(tmp_path, monkeypatch, shared):
    repo = tmp_path / "clean-repo"
    monkeypatch.setattr(pilot, "REPO", repo)
    (repo / "examples").mkdir(parents=True)
    for filename in ("iris_benchmark.py", "mnist_paper_reference.py", "mnist_paper_check.py",
                     "mnist_paper_paths.py", "mnist_learning_check.py"):
        (repo / "examples" / filename).write_text("current")
    root = tmp_path / "runs"
    training = root / "learning"
    seeds = [201, 202]
    manifest = dict(train_ids=list(range(1000)), validation_ids=list(range(1000, 1800)))
    data = SimpleNamespace(manifest=manifest, readout_indices=np.arange(100),
                           train_y=np.arange(1000) % 10, validation_y=np.arange(800) % 10)
    monkeypatch.setattr(pilot, "dataset", lambda study: (np.zeros((1000, 8)), np.zeros((800, 8)), data))
    for group in ([seeds] if shared else [[seed] for seed in seeds]):
        folder = training if shared else training / f"seed_{group[0]}"
        name = "examples/mnist_learning_check.py"
        snapshot = folder / "source_snapshot" / name
        snapshot.parent.mkdir(parents=True)
        snapshot.write_text("training snapshot")
        study = dict(complete=True, dataset=manifest, signature=dict(seeds=group, config={},
            source_sha256={name: pilot.sha256(snapshot)}),
            results=[dict(seed=s, condition=c) for s in group for c in ("emission_normalized", *pilot.CONDITIONS)])
        pilot.atomic_json(folder / "summary.json", study)
    output = root / "pilot"
    pilot.make_plan(training, output, seeds)
    moved = root.rename(tmp_path / "new-location") / "pilot"
    plan = pilot.checked_plan(moved)
    assert "preflight" not in plan
    for seed in seeds:
        path = Path(plan["studies"][str(seed)]["path"])
        assert not path.is_absolute()
        study = json.loads((moved / path).read_text())
        rows = pilot.study_rows(study, seed)
        assert set(rows) == set(pilot.CONDITIONS)
        assert all(row["seed"] == seed for row in rows.values())
    with pytest.raises(ValueError, match="including seed"):
        pilot.study_rows(study, 999)
    study["results"].append(study["results"][-1])
    with pytest.raises(ValueError, match="duplicate"):
        pilot.study_rows(study, seeds[-1])
