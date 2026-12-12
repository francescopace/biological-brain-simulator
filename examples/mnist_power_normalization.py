"""Isolate divisive normalization under the exact exposure of a power-law study.

The original network drives retries. Verify its final state against the
published checkpoint before scoring the normalized copy. No changes are
made to the source experiment. Run once per seed, then summarize.
"""

import argparse
from pathlib import Path

import numpy as np

from examples import mnist_power_law as pilot
from examples.mnist_paper_reference import PowerLawConfig, ReferenceNetwork, poisson_tape
from examples.mnist_power_readout import evaluate
from examples.mnist_replication_summary import paired_effect
from examples.training_checkpoint import atomic_json


def replay(config, images, seed, epochs):
    original = ReferenceNetwork(config, seed=seed)
    normalized = ReferenceNetwork(config, seed=seed)
    original.normalize()
    normalized.normalize()
    attempts = []
    for epoch in range(epochs):
        for row in np.random.default_rng(seed + epoch).permutation(len(images)):
            for attempt in range(config.max_attempts):
                key = np.random.SeedSequence([seed, 0, len(attempts), attempt])
                tape = poisson_tape(images[row], config, seed=key, attempt=attempt)
                # Same schedule as triplet, including the first attempt.
                normalized.normalize()
                spikes, _, _ = original.advance(tape, learn=True, adapt=True)
                normalized.advance(tape, learn=True, adapt=True)
                original.rest(learn=True, adapt=True)
                normalized.rest(learn=True, adapt=True)
                if spikes.sum() >= config.min_spikes:
                    attempts.append(attempt + 1)
                    break
            else:
                raise RuntimeError("Original power-law presentation failed")
            if len(attempts) % 250 == 0:
                print(f"seed={seed} replayed {len(attempts)} training images", flush=True)
    return original, normalized, attempts


def run(source, output, seed):
    plan, data, digest = pilot.load_plan(source, training=True)
    if plan["normalize_power"] or seed not in plan["seeds"]:
        raise ValueError("Select an original power-law study and a planned seed")
    folder = output / f"seed_{seed}"
    folder.mkdir(parents=True)
    cfg = PowerLawConfig(**plan["config"])
    original, network, attempts = replay(cfg, data["train_X"], seed, plan["epochs"])
    checkpoint = source / f"seed_{seed}" / f"sample_{len(attempts):09d}"
    saved, progress = pilot.restore(checkpoint, digest, seed)
    if (original.state_digest() != saved["power_law"].state_digest()
            or sum(attempts) != progress["attempts"] or original.step_count != network.step_count):
        raise ValueError("Original training replay diverged")
    meta = {"plan_sha256": digest, "seed": seed, "source_state_sha256": original.state_digest(),
            "script_sha256": pilot.sha(Path(__file__)), "attempts": attempts}
    network.save(folder / "checkpoint", meta)
    result = evaluate(network, data, plan["per_class"], seed=seed, cache=folder / "responses.npz")
    initial = ReferenceNetwork(cfg, seed=seed)
    initial.normalize()
    atomic_json(folder / "summary.json", {"metadata": meta, "results": result,
                "weights": pilot.weight_diagnostics(network, initial)})
    print(f"seed={seed} normalized", {k: v["accuracy"] for k, v in result["budgets"].items()})


def summarize(source, output):
    plan, data, digest = pilot.load_plan(source, training=False)
    comparisons = []
    for seed in plan["seeds"]:
        path = f"seed_{seed}"
        folder = output / path
        baseline = pilot.read(source / path / "summary.json")
        result = pilot.read(folder / "summary.json")
        meta = result["metadata"]
        if (meta["plan_sha256"] != digest or baseline["training"]["plan_sha256"] != digest
                or meta["script_sha256"] != pilot.sha(Path(__file__)) or meta["seed"] != seed
                or meta["source_state_sha256"] != baseline["results"]["power_law"]["state_sha256"]
                or pilot.sha(folder / "responses.npz") != result["results"]["cache_sha256"]):
            raise ValueError("Study or response mismatch")
        net = ReferenceNetwork.load(folder / "checkpoint", meta)
        if evaluate(net, data, plan["per_class"], seed=seed, cache=folder/"responses.npz") != result["results"]:
            raise ValueError("Normalized scores do not replay")
        comparisons.append(dict(baseline["results"], normalized=result["results"]))
    report = {}
    for k in plan["per_class"]:
        key = str(10 * k)
        correct = {a: np.asarray([r[a]["budgets"][key]["predictions"] for r in comparisons]) ==
                   data["validation_y"] for a in comparisons[0]}
        report[key] = {"mean_accuracy": {a: float(v.mean()) for a, v in correct.items()},
                       "normalized_minus": {a: paired_effect(correct["normalized"].astype(int)-correct[a],
                                                           data["validation_y"]) for a in pilot.ARMS}}
        print(key, report[key]["mean_accuracy"])
    atomic_json(output / "summary.json", {"plan_sha256": digest, "seeds": plan["seeds"], "budgets": report,
                "interpretation": "Exploratory normalization comparison on the same training tapes and validation rows."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "summarize"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.mode == "run":
        if args.seed is None:
            parser.error("run requires --seed")
        run(args.source, args.output, args.seed)
    else:
        summarize(args.source, args.output)


if __name__ == "__main__":
    main()
