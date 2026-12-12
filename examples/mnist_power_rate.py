"""Replay a lower power-law rate with the original pilot's inputs and retry counts.

Use the attempts recorded by mnist_power_normalization after it exactly
reproduced the reference network. Screen on training activity only. Score
one chosen learning rate using spike counts, with no further normalization.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from examples import mnist_power_law as pilot
from examples.mnist_paper_reference import PowerLawConfig, ReferenceNetwork, poisson_tape
from examples.mnist_power_readout import evaluate
from examples.training_checkpoint import atomic_json


def replay(config, images, seed, attempts):
    """The length of attempts determines where the replay stops."""
    net = ReferenceNetwork(config, seed=seed)
    net.normalize()
    epoch = None
    for pos, count in enumerate(attempts):
        if type(count) is not int or not 1 <= count <= config.max_attempts:
            raise ValueError("Invalid training retry count")
        current, offset = divmod(pos, len(images))
        if current != epoch:
            epoch = current
            order = np.random.default_rng(seed + epoch).permutation(len(images))
        for attempt in range(count):
            key = np.random.SeedSequence([seed, 0, pos, attempt])
            tape = poisson_tape(images[order[offset]], config, seed=key, attempt=attempt)
            net.advance(tape, learn=True, adapt=True)
            net.rest(learn=True, adapt=True)
    return net


def active(net):
    return int(np.count_nonzero(net.last_post > 0))


def screen(config, images, seed, attempts, triplet_active):
    """Choose the largest candidate retaining 90% of triplet recruitment."""
    counts = {}
    for rate in (.002, .001, .0005, .00025):
        model = replay(replace(config, power_eta=rate), images, seed, attempts)
        counts[rate] = active(model)
    eligible = [r for r, n in counts.items() if n >= .9 * triplet_active]
    return {"seed": seed, "presentations": len(attempts), "triplet_active": triplet_active,
            "active_by_eta": counts, "selected": max(eligible, default=None)}


def run(source, normalized, output, seed, *, screen_only=False, eta=.001):
    plan, data, digest = pilot.load_plan(source, training=True)
    if plan["normalize_power"] or seed not in plan["seeds"]:
        raise ValueError("Expected the original pilot and a planned seed")
    base = source / f"seed_{seed}"
    other = normalized / f"seed_{seed}"
    paired = pilot.read(other / "summary.json")["metadata"]
    # Verifies that the retry sequence still matches the replay checkpoint.
    ReferenceNetwork.load(other / "checkpoint", paired)
    attempts = paired["attempts"]
    total = len(data["train_X"]) * plan["epochs"]
    nets, progress = pilot.restore(base / f"sample_{total:09d}", digest, seed)
    if (paired["plan_sha256"] != digest or paired["seed"] != seed
            or paired["source_state_sha256"] != nets["power_law"].state_digest()
            or len(attempts) != total or sum(attempts) != progress["attempts"]):
        raise ValueError("Retry schedule and original training study differ")
    config = PowerLawConfig(**plan["config"])
    if screen_only:
        count = min(plan["checkpoint_every"], total)
        first, _ = pilot.restore(base / f"sample_{count:09d}", digest, seed)
        result = screen(config, data["train_X"], seed, attempts[:count], active(first["triplet"]))
        print(result)
        return result

    folder = output / f"seed_{seed}"
    folder.mkdir(parents=True)
    net = replay(replace(config, power_eta=eta), data["train_X"], seed, attempts)
    meta = {"plan_sha256": digest, "seed": seed, "eta": eta, "script_sha256": pilot.sha(Path(__file__)),
            "normalized_checkpoint_sha256": pilot.sha(other / "checkpoint" / "metadata.json")}
    net.save(folder / "checkpoint", meta)
    result = evaluate(net, data, plan["per_class"], seed=seed, cache=folder / "responses.npz")
    summary = {"metadata": meta, "training_active": active(net), "results": result}
    atomic_json(folder / "summary.json", summary)
    print(seed, {k: v["accuracy"] for k, v in result["budgets"].items()})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--normalized", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--screen", action="store_true", help="Report activity at the first saved checkpoint")
    modes.add_argument("--eta", type=float, help="Replay a fixed rate over all training presentations")
    args = parser.parse_args()
    if args.eta is not None and (args.output is None or not np.isfinite(args.eta) or args.eta <= 0):
        parser.error("Use --output and a finite positive --eta for a full replay")
    run(args.source, args.normalized, args.output, args.seed, screen_only=args.screen, eta=args.eta)


if __name__ == "__main__":
    main()
