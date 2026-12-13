"""Matched continuations of a compact LIF network on already seen MNIST images."""

import argparse
import copy
from pathlib import Path

import numpy as np

from examples import mnist_power_law as pilot, mnist_vote as vote
from examples.mnist_paper_reference import PowerLawConfig, ReferenceNetwork, poisson_tape
from examples.mnist_power_curve import _steps
from examples.training_checkpoint import atomic_json


ARMS = ("standard", "specialization", "adaptive")
REPEATS, BLOCK = 1500, 500
REPULSION, GAIN = 0.008, 2.
WIDTH = 200
SAMPLING_SEED = 20261225


def sparsity(spikes):
    """Hoyer sparsity across images per cell, treating inactive cells as unselective."""
    x = np.asarray(spikes, float)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Expected finite nonnegative counts on at least two images")
    norm = np.linalg.norm(x, axis=0)
    active = norm > 0
    score = np.zeros_like(norm)
    root = np.sqrt(len(x))
    score[active] = (root - x[:, active].sum(0) / norm[active]) / (root - 1)
    return score.clip(0, 1)


def neighbors(weights):
    """Take the largest off-diagonal cosine, breaking ties by cell index."""
    norms = np.linalg.norm(weights, axis=0)
    if len(norms) < 2 or not np.all(norms > 0) or not np.isfinite(norms).all():
        raise ValueError("Expected at least two nonempty input columns")
    u = weights / norms
    similarity = u.T @ u
    np.fill_diagonal(similarity, -np.inf)
    return similarity.argmax(0), similarity.max(0)


def repel(weights, nearest, spikes, cap):
    """Repel coactive neighbors simultaneously, limiting changes to firing cells."""
    cells = np.flatnonzero((spikes > 0) & (spikes[nearest] > 0))
    if cells.size:
        a, b = weights[:, cells], weights[:, nearest[cells]]
        norm = np.linalg.norm(a, axis=0)
        u, v = a / norm, b / np.linalg.norm(b, axis=0)
        direction = np.maximum(0., u - REPULSION * (v - (u * v).sum(0) * u))
        weights[:, cells] = np.minimum(cap, direction * (norm / np.linalg.norm(direction, axis=0)))
    return cells.size


def amplify(weights, indices, before, cap):
    """Amplify only the completed image's net STDP drift on selected cells."""
    weights[:, indices] = np.clip(before + GAIN * (weights[:, indices] - before), 0., cap)


def present(models, image, seed, position):
    """Match pilot.present, retaining accepted per-cell counts for interventions."""
    c = models["standard"].config
    for attempt in range(c.max_attempts):
        key = np.random.SeedSequence([seed, 0, position, attempt])
        tape = poisson_tape(image, c, seed=key, attempt=attempt)
        counts = {}
        for arm, model in models.items():
            counts[arm], _, _ = model.advance(tape, learn=True, adapt=True)
            model.rest(learn=True, adapt=True)
        if counts["standard"].sum() >= c.min_spikes:
            return attempt + 1, counts
    raise RuntimeError("Standard continuation exhausted retries")


def draw(data):
    ids = data["extra_ids"]
    joint = np.concatenate((ids, data["train_ids"], data["validation_ids"]))
    if (len(ids) != 25000 or len(np.unique(joint)) != len(joint)
            or joint.min() < 0 or joint.max() >= 60000):
        raise ValueError("Expected disjoint canonical training rows")
    return np.random.default_rng(SAMPLING_SEED).permutation(len(ids))[:REPEATS]


def prepare(source):
    old, data, identity = vote.checkpoints(source, WIDTH)
    if any(n.config != PowerLawConfig(n_exc=WIDTH, power_eta=.001) for n, _, _ in old.values()):
        raise ValueError("Unexpected baseline configuration")
    selected = draw(data)
    plan = dict(source=identity, seeds=list(vote.SEEDS), arms=list(ARMS), width=WIDTH,
                start=vote.CHECKPOINT, repeats=REPEATS, block=BLOCK, sampling_seed=SAMPLING_SEED,
                ids=data["extra_ids"][selected].tolist(), repulsion=REPULSION, gain=GAIN,
                backend=pilot.backend(), numpy=np.__version__, frozen=vote._fingerprint(),
                sources={p.name: pilot.sha(p) for p in (Path(__file__), Path(vote.__file__))},
                readout="purity", controls=["original", "standard"],
                decision="Positive in every seed and paired 95% lower bound > 0 against both controls. "
                         "Choose highest mean among passes, then specialization on a tie.")
    return plan, old, data, selected


def restore(output, digest, seed, arm):
    folder = output / f"seed_{seed}"
    log = pilot.read(folder / "run.json")
    if seed not in vote.SEEDS or arm not in ARMS or log["plan_sha256"] != digest or log["seed"] != seed:
        raise ValueError("Unexpected continuation")
    metadata = dict(plan_sha256=digest, seed=seed, arm=arm, attempts=log["attempts"])
    model = ReferenceNetwork.load(folder / arm, metadata)
    if (model.state_digest() != log["states"][arm]
            or model.step_count != log["initial_steps"] + log["attempts"] * _steps(model)):
        raise ValueError("Training state or clock mismatch")
    return model


def train(output, digest, seed, parent, calibration, images):
    if seed not in vote.SEEDS or len(images) != REPEATS:
        raise ValueError("Unexpected seed or training sequence")
    folder = output / f"seed_{seed}"
    folder.mkdir(exist_ok=False)
    initial = parent.state_digest()
    models = {k: copy.deepcopy(parent) for k in ARMS}
    adaptive, special = models["adaptive"], models["specialization"]
    cap = parent.config.weight_max
    counts = {k: np.zeros((REPEATS, WIDTH), dtype=np.int32) for k in ARMS}
    attempts, blocks = [], []
    for start in range(0, REPEATS, BLOCK):
        recent = calibration if start == 0 else counts["adaptive"][start-BLOCK:start]
        target = np.argsort(sparsity(recent), kind="stable")[:WIDTH // 4]
        nearest, similarity = neighbors(special.weights)
        repelled = amplified = 0
        for i in range(start, start + BLOCK):
            before = adaptive.weights[:, target]
            n, responses = present(models, images[i], seed, vote.CHECKPOINT + i)
            attempts.append(n)
            for name in ARMS:
                counts[name][i] = responses[name]
            repelled += repel(special.weights, nearest, responses["specialization"], cap)
            amplified += int(np.any(adaptive.weights[:, target] != before, axis=0).sum())
            amplify(adaptive.weights, target, before, cap)
        blocks.append(dict(start=start, target=target.tolist(), nearest=nearest.tolist(),
                           mean_similarity=float(similarity.mean()), repelled=int(repelled),
                           amplified=amplified))
        print(seed, start + BLOCK, sum(attempts), repelled, amplified, flush=True)

    if parent.state_digest() != initial or pilot.sha(output / "plan.json") != digest:
        raise ValueError("Parent or plan changed during continuation")
    states = {}
    for arm, network in models.items():
        if network.step_count != parent.step_count + sum(attempts) * _steps(network):
            raise ValueError("Incorrect training clock")
        network.save(folder / arm, dict(plan_sha256=digest, seed=seed, arm=arm, attempts=sum(attempts)))
        states[arm] = network.state_digest()
    if len(set(states.values())) != len(ARMS):
        raise ValueError("Intervention failed to separate states")
    np.savez_compressed(folder / "train.npz", **counts, attempts=attempts)
    atomic_json(folder / "run.json", dict(seed=seed, plan_sha256=digest, initial=initial,
                initial_steps=parent.step_count, blocks=blocks, attempts=sum(attempts), states=states,
                counts_sha256=pilot.sha(folder / "train.npz")))


def run(mode, source, output, seed=None):
    plan, old, data, selected = prepare(source)
    if mode == "plan":
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(output / "plan.json", plan)
    elif mode == "train" and seed in old:
        digest = pilot.sha(output / "plan.json")
        if pilot.read(output / "plan.json") != plan:
            raise ValueError("Mismatched continuation plan")
        parent, calibration, _ = old[seed]
        order = np.random.default_rng([seed, vote.CHECKPOINT]).permutation(REPEATS)
        train(output, digest, seed, parent, calibration, data["extra_X"][selected[order]])
    else:
        raise ValueError("Choose plan or train with a planned seed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "train"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=vote.SEEDS)
    run(**vars(parser.parse_args()))
