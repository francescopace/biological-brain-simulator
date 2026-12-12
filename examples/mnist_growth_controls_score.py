"""Replay the guided pilot and score its frozen recruitment and capacity controls."""

import argparse
from pathlib import Path

from examples import mnist_growth_controls as controls
from examples import mnist_growth_score as original
from examples import mnist_power_curve as curve, mnist_power_law as law
from examples.mnist_replication_summary import paired_effect
from examples.training_checkpoint import atomic_json


def _check_alignment(arm, model, progress, guided):
    fixed = arm in controls.FIXED
    expected = [] if fixed else guided["progress"]["events"]
    width = 134 if arm == "fixed134" else guided["metrics"]["capacity"]
    pairs = width * progress["completed"] if fixed else guided["progress"]["pair_examples"]
    if (progress["guided_state"] != guided["state"] or progress["events"] != expected
            or model.config.n_exc != width or progress["pair_examples"] != pairs):
        raise ValueError(f"{arm} does not match the guided model, capacity or growth schedule")


def _score(output, plan, data, digest, arm, seed, guided, *, verify=False):
    model, progress = controls.restore(output, plan, digest, seed, arm, plan["milestones"][-1])
    _check_alignment(arm, model, progress, guided)
    return original.score_frozen(output, data, plan["start"], model, progress,
                                 growing=arm not in controls.FIXED, verify=verify)


def score(source, pilot, output, arm, seed):
    plan, data, digest = curve.load_plan(source)
    if arm not in controls.ARMS or seed not in plan["seeds"]:
        raise ValueError("Unexpected control arm or seed")
    guided = original._score(pilot, plan, data, digest, "guided", seed, verify=True)
    row = _score(output, plan, data, digest, arm, seed, guided)
    print(arm, seed, row["results"]["budgets"][str(plan["start"])]["accuracy"], row["metrics"], flush=True)
    return row


def _decision(effect):
    """Screen for a consistent, practically relevant gain on this pilot."""
    threshold = 1.0
    gap = effect["mean_gain_pp"]
    passes = (gap >= threshold - 1e-12 and effect["positive_each_seed"]
              and effect["conditional_image_bootstrap_95_pp"][0] > 0)
    return dict(contrast="guided_minus_groups", minimum_gain_pp=threshold, passed=bool(passes))


def summarize(source, pilot, output):
    """Reconstruct paired predictions without running any additional inference."""
    plan, data, digest = curve.load_plan(source)
    seeds, labels, budget = plan["seeds"], data["validation_y"], str(plan["start"])
    old = ["guided", "random", *(arm for arm in ("fixed100", "fixed200") if (pilot / arm).exists())]
    scores = {arm: [original._score(pilot, plan, data, digest, arm, seed, verify=True)
                    for seed in seeds] for arm in old}
    for guided, random in zip(scores["guided"], scores["random"]):
        if guided["progress"]["events"] != random["progress"]["events"]:
            raise ValueError("Pilot random control has a different growth schedule")
    for arm in controls.ARMS:
        scores[arm] = [_score(output, plan, data, digest, arm, seed, guided, verify=True)
                       for seed, guided in zip(seeds, scores["guided"])]
    for i, seed in enumerate(seeds):
        pools = [[event["positions"] for event in scores[arm][i]["progress"]["selection"]]
                 for arm in ("single", "groups", "pixels")]
        if not pools[0] == pools[1] == pools[2]:
            raise ValueError(f"Uniform controls sampled different positions for seed {seed}")
        matched, fixed = scores["matched"][i], scores["fixed134"][i]
        if matched["metrics"]["capacity"] == fixed["metrics"]["capacity"]:
            if (matched["state"] != fixed["state"]
                    or matched["results"]["budgets"][budget]["predictions"]
                    != fixed["results"]["budgets"][budget]["predictions"]):
                raise ValueError(f"Identical-width fixed controls disagree for seed {seed}")
    arms, correct = {}, {}
    for arm, rows in scores.items():
        arms[arm], correct[arm] = original.arm_results(rows, labels, budget)
        print(arm, arms[arm]["mean_accuracy"], arms[arm]["per_seed"])
    result = dict(plan_sha256=digest, seeds=seeds, completed=plan["milestones"][-1],
                  calibration=plan["start"], validation=len(labels), arms=arms,
                  guided_minus={k: paired_effect(correct["guided"] - hits, labels)
                                for k, hits in correct.items() if k != "guided"},
                  minus_random_weights={k: paired_effect(correct[k] - correct["random"], labels)
                                        for k in ("single", "pixels", "groups")},
                  groups_minus_pixels=paired_effect(correct["groups"] - correct["pixels"], labels),
                  pixels_minus_single=paired_effect(correct["pixels"] - correct["single"], labels))
    effect = result["guided_minus"]["groups"]
    result["primary"] = _decision(effect)
    print("Guided minus uniform spike groups", effect, result["primary"])
    path = output / "summary.json"
    if not path.exists():
        atomic_json(path, result)
    elif law.read(path) != result:
        raise ValueError("Stored growth control comparison changed")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "pilot", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arm", choices=controls.ARMS)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if (args.arm is None) != (args.seed is None):
        parser.error("Use --arm and --seed together to score one control")
    if args.arm is None:
        summarize(args.source, args.pilot, args.output)
    else:
        score(args.source, args.pilot, args.output, args.arm, args.seed)
