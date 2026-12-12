"""Label-free recruitment on the MNIST power-law learning curve.

Train each arm from scratch. Run guided before random for each seed so the
control can replay the birth sizes and thresholds without copying weights.
Only the partitions and learning rate come from the earlier learning curve.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from examples import mnist_power_curve as curve
from examples import mnist_power_law as pilot
from examples.lif_growth import append_pairs
from examples.mnist_paper_reference import PowerLawConfig, ReferenceNetwork, poisson_tape

FIXED = {"fixed100": 100, "fixed200": 200, "fixed400": 400}
ARMS = (*FIXED, "guided", "random")


def initial(config, seed, n):
    """Use identical input columns and delays wherever cells are shared."""
    bank = ReferenceNetwork(config, seed=seed)
    bank.normalize()
    if not 0 < n <= config.n_exc:
        raise ValueError("Invalid initial width")
    if n == config.n_exc:
        return bank
    model = ReferenceNetwork(replace(config, n_exc=n), seed=seed)
    model.weights[:] = bank.weights[:, :n]
    model.delays[:] = bank.delays[:, :n]
    return model


def present(model, image, seed, position, window=None):
    """Use this network's own retry count. Observe only the first stimulus."""
    c = model.config
    e = i = 0
    for attempt in range(c.max_attempts):
        tape = poisson_tape(image, c, seed=np.random.SeedSequence([seed, 0, position, attempt]),
                            attempt=attempt)
        exc, inh, _ = model.advance(tape, learn=True, adapt=True)
        if window is not None and not attempt:
            window.observe(tape, exc, model.weights)
        model.rest(learn=True, adapt=True)
        count = int(exc.sum())
        e += count
        i += int(inh.sum())
        if count >= c.min_spikes:
            return attempt + 1, e, i
    raise RuntimeError(f"Image at position {position} exhausted the power-law retry budget")


def _identity(digest, seed, arm):
    names = [Path(__file__).name]
    if arm not in FIXED:
        names.extend(["lif_growth.py", "lif_recruitment.py"])
    return {"plan_sha256": digest, "seed": seed, "arm": arm,
            "sources": {name: pilot.sha(Path(__file__).with_name(name)) for name in names}}


def restore(output, plan, digest, seed, arm, completed):
    folder = curve.sample_path(output / arm, seed, completed)
    progress = pilot.read(folder / "metadata.json")["metadata"]
    model = ReferenceNetwork.load(folder, progress)
    identity = _identity(digest, seed, arm)
    n = FIXED.get(arm, 100) + sum(event["added"] for event in progress["events"])
    if (any(progress[k] != v for k, v in identity.items()) or progress["completed"] != completed
            or progress["attempts"] < completed or model.step_count != progress["attempts"] * curve._steps(model)
            or model.config != PowerLawConfig(n_exc=n, power_eta=plan["eta"])):
        raise ValueError("Growth checkpoint does not match the protocol or simulator clock")
    return model, progress


def _expand(model, window, output, plan, digest, progress):
    seed, arm, pos = (progress[k] for k in ("seed", "arm", "completed"))
    n = model.config.n_exc
    if arm == "guided":
        patterns = window.select(min(25, 200 - n))
        event = {"position": pos, "added": len(patterns), "theta": float(np.median(model.theta)),
                 "candidates": len(window.candidates)}
    else:
        _, guided = restore(output, plan, digest, seed, "guided", pos)
        event = guided["events"][-1]
    progress["events"].append(event)
    k = event["added"]
    if not k:
        return model
    bank = initial(PowerLawConfig(power_eta=plan["eta"]), seed, 400)
    weights = bank.weights[:, n:n+k]
    if arm == "guided":
        weights = window.imprint(weights, patterns, model.config.weight_max)
    return append_pairs(model, weights, bank.delays[:, n:n+k], np.full(k, event["theta"]))


def train(source, output, seed, arm, *, resume=False, stop_after=None):
    plan, data, digest = curve.load_plan(source)
    points = [plan["start"], *plan["milestones"]]
    if seed not in plan["seeds"] or arm not in ARMS:
        raise ValueError("Unexpected seed or arm")
    stop = points[-1] if stop_after is None else stop_after
    if stop not in points:
        raise ValueError("Stop after a complete observation window")
    ids = np.concatenate([data[part + "_ids"] for part in ("train", "extra", "validation")])
    if (np.unique(ids).size != ids.size or ids.min() < 0 or ids.max() >= 60000
            or len(data["train_X"]) != points[0] or len(data["extra_X"]) != points[-1] - points[0]):
        raise ValueError("Expected disjoint canonical training rows matching the schedule")
    folder = output / arm / f"seed_{seed}"
    groups = sorted(folder.glob("sample_*"))
    if groups:
        if not resume:
            raise FileExistsError("Use --resume for an existing run")
        latest = int(groups[-1].name[7:])
        if latest not in points or latest > stop:
            raise ValueError("Invalid resume position")
        model, progress = restore(output, plan, digest, seed, arm, latest)
    else:
        model = initial(PowerLawConfig(power_eta=plan["eta"]), seed, FIXED.get(arm, 100))
        progress = dict(_identity(digest, seed, arm), completed=0, attempts=0,
                        pair_attempts=0, pair_examples=0, exc=0, inh=0, events=[])
    first = np.random.default_rng(seed).permutation(points[0])
    extra = np.random.default_rng([seed, points[0]]).permutation(len(data["extra_X"]))
    images = np.concatenate((data["train_X"][first], data["extra_X"][extra]))
    for end in points:
        if not progress["completed"] < end <= stop:
            continue
        window = None
        if arm == "guided" and end < points[-1]:
            from examples.lif_recruitment import Window
            window = Window()
        n = model.config.n_exc
        for pos in range(progress["completed"], end):
            attempts, e, i = present(model, images[pos], seed, pos, window)
            progress["attempts"] += attempts
            progress["pair_attempts"] += n * attempts
            progress["pair_examples"] += n
            progress["exc"] += e
            progress["inh"] += i
        progress["completed"] = end
        if arm not in FIXED and end < points[-1]:
            model = _expand(model, window, output, plan, digest, progress)
        model.save(curve.sample_path(output / arm, seed, end), progress)
        print(seed, arm, end, "pairs", model.config.n_exc, "attempts", progress["attempts"], flush=True)
    return model, progress


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int)
    train(**vars(parser.parse_args()))
