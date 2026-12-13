"""Fit the four fixed-size Iris pathway controls without scoring any test rows."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import sklearn
import torch

from examples import iris_benchmark as iris
from examples import iris_compact as compact
from examples import iris_specialization as spec
from examples.iris_batch import evaluate_batch
from examples.iris_growth import BLOCK, CortexGrowth
from examples.training_checkpoint import array_digest, atomic_json, save_training_checkpoint
from src import integration
from src.plasticity import RewardModulatedSTDP


ARMS = ("both", "direct", "cortical", "plastic")
LOCAL = iris.Brain.projection_target("input", "cortex")


class LocalInputs(RewardModulatedSTDP):
    """Use event STDP at input → cortex and retain R-STDP at cortex → motor.

    Brain.step provides the spike events and current weights for each enabled
    projection. The local rule writes bounded updates immediately, without
    accumulating eligibility or using a class label or a dopamine pulse.
    """

    def apply_target(self, *, target, eligibility, dt, **event):
        if target != LOCAL:
            return super().apply_target(target=target, eligibility=eligibility, dt=dt, **event)
        if self.enabled:
            return self._stdp.apply_event(**event)
        return 0


def build(seed, arm):
    if arm not in ARMS:
        raise ValueError(f"Unknown pathway control {arm}")
    model = iris.build_brain(seed)
    CortexGrowth(model, "small", initial_weight=iris.READOUT_INIT_WEIGHT,
                 stdp_scale=iris.STDP_SCALE)
    if arm != "both":
        source = "cortex" if arm == "direct" else "input"
        path = model.get_projection(source, "motor")
        path.plasticity_enabled = False
        path.syn_weight[:path.n_synapses].zero_()
    if arm == "plastic":
        control = model.reward_stdp
        model.reward_stdp = LocalInputs(tau_eligibility=control.tau_eligibility,
                                        dopamine_decay=control.dopamine_decay,
                                        baseline_dopamine=control.baseline_dopamine)
        model.enable_projection_plasticity("input", "cortex", A_plus=.01, A_minus=.012)
    return model


def hashes():
    paths = (Path(__file__), Path(__file__).with_name("iris_batch.py"))
    return {**compact.hashes(),
            **{f"examples/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}


def protocol_and_data(fold):
    dataset, X, y, V, v = compact.training_data(fold)
    seed = spec.SPLIT_SEED + 1 + fold
    rng = np.random.default_rng(seed)
    orders = np.stack([rng.permutation(len(y)) for _ in range(iris.EPOCHS)])
    protocol = dict(fold=fold, seed=seed, dataset=dataset, cortex=BLOCK, epochs=iris.EPOCHS,
                    start_selection=spec.BIRTH + 1, orders_sha256=array_digest(orders),
                    train_validation_sha256=array_digest(X, y, V, v), source_sha256=hashes(),
                    native_heun=integration._NATIVE_HEUN is not None, device=str(iris.DEVICE),
                    numpy=np.__version__, torch=torch.__version__, sklearn=sklearn.__version__)
    return protocol, X, y, V, v, orders


def weights(model):
    return {f"{p.source_name}-{p.target_name}": p.syn_weight[:p.n_synapses].clone()
            for p in model.projections}


def weight_check(model, initial, arm):
    """Check that the intended pathways stayed silent or fixed throughout."""
    if model.regions["cortex"].n_neurons != BLOCK:
        raise ValueError("Unexpected cortical population")
    stats = {}
    for path in model.projections:
        key = f"{path.source_name}-{path.target_name}"
        n = path.n_synapses
        w = path.syn_weight[:n]
        if not ((path.syn_min_weight[:n] <= w) & (w <= path.syn_max_weight[:n])).all():
            raise ValueError(f"Invalid weights on {key}")
        delta = (w - initial[key]).abs()
        stats[key] = dict(n=n, changed=int((delta != 0).sum()), mean_change=float(delta.mean()),
                          mean_weight=float(w.mean()))
        if path.target_name == "motor":
            active = (arm in ("both", "direct") if path.source_name == "input" else arm != "direct")
            if not active and w.any():
                raise ValueError("Nonzero disabled pathway")
        else:
            active = arm == "plastic"
        if active != path.plasticity_enabled or (not active and delta.any()):
            raise ValueError(f"Unexpected plasticity on {key}")
    return stats


def train(root, fold, arm):
    folder = root / f"fold-{fold}" / arm
    folder.mkdir(parents=True, exist_ok=False)
    protocol, X, y, V, v, orders = protocol_and_data(fold)
    model = build(protocol["seed"], arm)
    initial = weights(model)
    log = dict(protocol=protocol, arm=arm, epochs=[], complete=False)
    history = folder / "training.json"
    atomic_json(history, log)
    for epoch, order in enumerate(orders, start=1):
        iris.train_epoch(model, X, y, order, epoch)
        row = dict(epoch=epoch, steps=model.step_count, weights=weight_check(model, initial, arm))
        if epoch >= protocol["start_selection"]:
            row["validation"] = iris.evaluation_payload(evaluate_batch(model, V, v))
            # Only frozen replay is supported. A saved brain does not restore LocalInputs.
            save_training_checkpoint(model, folder / str(epoch),
                                     dict(protocol=protocol, arm=arm, epoch=epoch, inference_only=True))
        log["epochs"].append(row)
        print(f"fold {fold} {arm} epoch {epoch}", flush=True)
        atomic_json(history, log)
    if arm == "plastic" and not row["weights"]["input-cortex"]["changed"]:
        raise ValueError("No learning at sensory inputs")
    if protocol["source_sha256"] != hashes():
        raise ValueError("Training sources changed")
    log["complete"] = True
    atomic_json(history, log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use positive workers")
    args.root.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(train, args.root, fold, arm)
                for arm in ARMS for fold in range(spec.FOLDS)]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
