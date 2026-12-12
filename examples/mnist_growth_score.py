"""Score one frozen growth checkpoint, or replay all scores for a paired comparison."""

import argparse
from pathlib import Path

import numpy as np

from examples import mnist_growth as growth
from examples import mnist_power_curve as curve, mnist_power_law as pilot
from examples.mnist_paper_reference import class_average_predictions
from examples.mnist_power_fast import _fill_cache
from examples.mnist_power_readout import evaluate
from examples.mnist_replication_summary import paired_effect
from examples.training_checkpoint import atomic_json


def _recruited_activity(cache, initial_width):
    """Mask newborn votes in the readout only. The circuit still includes them."""
    with np.load(cache) as saved:
        train, valid = saved["readout_spikes"], saved["validation_spikes"]
        pred, _, _ = class_average_predictions(train[:, :initial_width], saved["readout_y"],
                                               valid[:, :initial_width])
        newborn = valid[:, initial_width:]
        return dict(original_votes_accuracy=float(np.mean(pred == saved["validation_y"])),
                    recruited_spike_fraction=float(newborn.sum() / max(1, valid.sum())),
                    recruited_responsive=int(np.count_nonzero(newborn.sum(axis=0))))


def _score(output, plan, data, digest, arm, seed, *, verify=False):
    if arm not in growth.ARMS or seed not in plan["seeds"]:
        raise ValueError("Unplanned growth arm or seed")
    model, progress = growth.restore(output, plan, digest, seed, arm, plan["milestones"][-1])
    return score_frozen(output, data, plan["start"], model, progress,
                        growing=arm not in growth.FIXED, verify=verify)


def score_frozen(output, data, budget, model, progress, *, growing, verify=False):
    """Apply the same calibration, cache checks and metrics to every growth study."""
    arm, seed, end = (progress[k] for k in ("arm", "seed", "completed"))
    if budget != len(data["train_ids"]) or budget % 10 or not budget:
        raise ValueError("Expected the original balanced calibration block")
    folder = output / arm / f"seed_{seed}"
    cache, path = folder / "responses.npz", folder / "score.json"
    previous = pilot.read(path) if path.exists() else None
    if verify and previous is None:
        raise ValueError(f"Missing score for {arm} seed {seed}")
    state = model.state_digest()
    if previous is not None and (not cache.exists() or pilot.sha(cache) != previous["results"]["cache_sha256"]):
        raise ValueError(f"Missing or changed spike cache for {arm} seed {seed}")
    if not cache.exists():
        _fill_cache(model, data, seed, folder)
    results = evaluate(model, data, [budget // 10], seed=seed, cache=cache)
    if model.state_digest() != state:
        raise ValueError("Frozen evaluation changed the training checkpoint")
    readout = results["budgets"][str(budget)]
    metrics = {k: progress[k] for k in ("attempts", "pair_attempts", "pair_examples", "exc", "inh")}
    metrics.update(capacity=model.config.n_exc, mean_capacity=progress["pair_examples"] / end,
                   added=sum(event["added"] for event in progress["events"]),
                   input_synapses=model.weights.size, nonzero_input_synapses=int(np.count_nonzero(model.weights)),
                   active=int(np.count_nonzero(model.last_post > 0)), unassigned=readout["unassigned"],
                   validation_attempts=len(data["validation_y"]) + results["validation_extra_attempts"],
                   validation_mean_spikes=results["validation_mean_spikes"])
    if growing:
        metrics.update(_recruited_activity(cache, model.config.n_exc - metrics["added"]))
    row = dict(progress=progress, state=state, results=results, metrics=metrics)
    if previous is None:
        atomic_json(path, row)
    elif previous != row:
        raise ValueError(f"Stored score or checkpoint changed for {arm} seed {seed}")
    return row


def score(source, output, arm, seed):
    plan, data, digest = curve.load_plan(source)
    row = _score(output, plan, data, digest, arm, seed)
    print(arm, seed, row["results"]["budgets"][str(plan["start"])]["accuracy"], row["metrics"], flush=True)
    return row


def arm_results(rows, labels, budget):
    predictions = np.asarray([row["results"]["budgets"][budget]["predictions"] for row in rows])
    hits = (predictions == labels).astype(int)
    metrics = {key: [row["metrics"][key] for row in rows] for key in rows[0]["metrics"]}
    stats = dict(mean_accuracy=float(hits.mean()), per_seed=hits.mean(axis=1).tolist(),
                 metrics=metrics, means={key: float(np.mean(values)) for key, values in metrics.items()})
    return stats, hits


def summarize(source, output):
    """Reconstruct every prediction using each arm's own saved validation spikes."""
    plan, data, digest = curve.load_plan(source)
    seeds, labels, budget = plan["seeds"], data["validation_y"], str(plan["start"])
    arms, correct, events = {}, {}, {}
    for arm in growth.ARMS:
        rows = [_score(output, plan, data, digest, arm, seed, verify=True) for seed in seeds]
        events[arm] = [row["progress"]["events"] for row in rows]
        arms[arm], correct[arm] = arm_results(rows, labels, budget)
        print(arm, arms[arm]["mean_accuracy"], arms[arm]["per_seed"])
    if events["guided"] != events["random"]:
        raise ValueError("Random control did not match the guided growth schedule")
    guided = {arm: paired_effect(correct["guided"] - correct[arm], labels)
              for arm in growth.ARMS if arm != "guided"}
    fixed = paired_effect(correct["fixed200"] - correct["fixed400"], labels)
    result = dict(plan_sha256=digest, seeds=seeds, completed=plan["milestones"][-1],
                  calibration=plan["start"], validation=len(labels), arms=arms,
                  guided_minus=guided, fixed200_minus_fixed400=fixed)
    path = output / "summary.json"
    if not path.exists():
        atomic_json(path, result)
    elif pilot.read(path) != result:
        raise ValueError("Stored growth comparison changed")
    print("guided minus controls", guided)
    print("fixed200 minus fixed400", fixed)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=growth.ARMS)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if (args.arm is None) != (args.seed is None):
        parser.error("Use --arm and --seed together to score one network")
    if args.arm is None:
        summarize(args.source, args.output)
    else:
        score(args.source, args.output, args.arm, args.seed)
