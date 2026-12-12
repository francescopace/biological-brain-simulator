"""Test example selection and population size against a frozen growth pilot.

All growing arms branch from the pilot's 100-pair state before its first
birth. They replay the same schedule with different unlabelled patterns.
Fixed arms start from the same random bank at their full width.
"""

import argparse
from pathlib import Path

import numpy as np

from examples import lif_control_patterns, mnist_growth as growth
from examples import mnist_power_curve as curve, mnist_power_law as power
from examples.lif_growth import append_pairs
from examples.lif_recruitment import Window
from examples.mnist_paper_reference import ReferenceNetwork


FIXED = ("fixed134", "matched")
ARMS = ("single", "groups", "pixels", *FIXED)
COUNTERS = ("attempts", "pair_attempts", "pair_examples", "exc", "inh")


def _identity(digest, seed, arm):
    names = (Path(__file__).name, "mnist_growth.py", "lif_growth.py",
             "lif_recruitment.py", "lif_control_patterns.py")
    return dict(plan_sha256=digest, seed=seed, arm=arm,
                sources={name: power.sha(Path(__file__).with_name(name)) for name in names})


def restore(output, plan, digest, seed, arm, completed):
    points = [plan["start"], *plan["milestones"]]
    if arm not in ARMS or seed not in plan["seeds"] or completed not in points:
        raise ValueError("Unplanned control checkpoint")
    path = curve.sample_path(output / arm, seed, completed)
    stats = power.read(path / "metadata.json")["metadata"]
    model = ReferenceNetwork.load(path, stats)
    identity = _identity(digest, seed, arm)
    events = stats["events"]
    expected = [] if arm in FIXED else [p for p in points[:-1] if p <= completed]
    n = stats["target"] if arm in FIXED else 100 + sum(e["added"] for e in events)
    if (any(stats[key] != value for key, value in identity.items()) or stats["completed"] != completed
            or [e["position"] for e in events] != expected or len(stats["selection"]) != len(expected)
            or (arm == "fixed134" and n != 134) or (completed == points[-1] and n != stats["target"])
            or model.config != growth.PowerLawConfig(n_exc=n, power_eta=plan["eta"])
            or stats["attempts"] < completed or model.step_count != stats["attempts"] * curve._steps(model)):
        raise ValueError("Control checkpoint does not match the protocol or simulator clock")
    return model, stats


def _ordered_inputs(plan, data, seed):
    start, end = plan["start"], plan["milestones"][-1]
    ids = np.concatenate([data[name + "_ids"] for name in ("train", "extra", "validation")])
    if (ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= 60000
            or len(np.unique(ids)) != len(ids) or len(data["train_ids"]) != start
            or len(data["train_X"]) != start or len(data["extra_ids"]) != end - start
            or len(data["extra_X"]) != end - start):
        raise ValueError("Expected disjoint canonical training rows matching the pilot")
    first = np.random.default_rng(seed).permutation(start)
    extra = np.random.default_rng([seed, start]).permutation(end - start)
    return np.concatenate((data["train_X"][first], data["extra_X"][extra]))


def _birth(model, images, start, event, stats):
    seed = stats["seed"]
    selected, info = lif_control_patterns.patterns(stats["arm"], images, seed, start, event, model.config)
    if len(selected) != event["added"]:
        raise ValueError("Selection changed the birth schedule")
    stats["events"].append(event)
    stats["selection"].append(info)
    if not selected:
        return model
    bank = growth.initial(growth.PowerLawConfig(power_eta=model.config.power_eta), seed, 400)
    n = model.config.n_exc
    cols = slice(n, n + len(selected))
    weights = Window.imprint(bank.weights[:, cols], selected, model.config.weight_max)
    return append_pairs(model, weights, bank.delays[:, cols], np.full(len(selected), event["theta"]))


def train(source, pilot, output, seed, arm, *, resume=False, stop_after=None):
    plan, data, digest = curve.load_plan(source)
    points = [plan["start"], *plan["milestones"]]
    stop = points[-1] if stop_after is None else stop_after
    if seed not in plan["seeds"] or arm not in ARMS or stop not in points:
        raise ValueError("Unplanned seed, control or stop position")
    images = _ordered_inputs(plan, data, seed)
    guided, prior = growth.restore(pilot, plan, digest, seed, "guided", points[-1])
    schedule = prior["events"]
    if ([e["position"] for e in schedule] != points[:-1]
            or any(not 0 <= e["added"] <= 25 for e in schedule)
            or 100 + sum(e["added"] for e in schedule) != guided.config.n_exc):
        raise ValueError("Invalid pilot schedule")
    target = 134 if arm == "fixed134" else guided.config.n_exc
    anchor = guided.state_digest()
    groups = sorted((output / arm / f"seed_{seed}").glob("sample_*"))
    if groups:
        if not resume:
            raise FileExistsError("Use --resume for an existing control")
        latest = int(groups[-1].name[7:])
        model, stats = restore(output, plan, digest, seed, arm, latest)
        if (latest > stop or stats["guided_state"] != anchor or stats["target"] != target
                or stats["events"] != ([] if arm in FIXED else [e for e in schedule if e["position"] <= latest])):
            raise ValueError("Resume point or pilot mismatch")
    else:
        stats = dict(_identity(digest, seed, arm), guided_state=anchor, target=target,
                     completed=0, events=[], selection=[], **dict.fromkeys(COUNTERS, 0))
        model = None
        if arm in FIXED:
            model = growth.initial(growth.PowerLawConfig(power_eta=plan["eta"]), seed, target)

    for index, end in enumerate(points):
        if not stats["completed"] < end <= stop:
            continue
        start = stats["completed"]
        # The interventions are identical up to the first birth. When the
        # exact matched width is 134, the entire fixed run is identical.
        shared = None
        if model is None:
            model, shared = growth.restore(pilot, plan, digest, seed, "fixed100", end)
        elif (arm == "matched" and target == 134
              and curve.sample_path(output / "fixed134", seed, end).is_dir()):
            model, shared = restore(output, plan, digest, seed, "fixed134", end)
            if shared["guided_state"] != anchor:
                raise ValueError("Fixed control belongs to another pilot")
        if shared is not None:
            stats.update({key: shared[key] for key in COUNTERS})
        else:
            n = model.config.n_exc
            for pos in range(start, end):
                attempts, e, i = growth.present(model, images[pos], seed, pos)
                stats["attempts"] += attempts
                stats["pair_attempts"] += n * attempts
                stats["pair_examples"] += n
                stats["exc"] += e
                stats["inh"] += i
        if arm not in FIXED and end < points[-1]:
            model = _birth(model, images[start:end], start, schedule[index], stats)
        stats["completed"] = end
        model.save(curve.sample_path(output / arm, seed, end), stats)
        print(seed, arm, end, "pairs", model.config.n_exc, "attempts", stats["attempts"], flush=True)
    return model, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "pilot", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int)
    train(**vars(parser.parse_args()))
