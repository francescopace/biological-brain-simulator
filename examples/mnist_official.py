"""Lock the fixed 200/400 LIF comparison, then score the official MNIST test set.

The plan stage replays validation and pins the checkpoints, readouts, and
protocol. Only the test stage evaluates the 10,000 canonical test images.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from examples import mnist_power_law as pilot, mnist_vote as vote
from examples.mnist_compact_summary import summarize as compact_summary
from examples.mnist_paper_fresh_evaluation import pixel_hashes
from examples.mnist_power_readout import _digest
from examples.mnist_replication_summary import paired_effect


WIDTHS = (200, 400)
TEST_START, TEST_STOP = 60_000, 70_000


def prepare(reference, compact, votes):
    """Derive the final rules from the verified new-image confirmation only."""
    for path in (votes / "summary.json", compact / "summary.json"):
        if not path.is_file():
            raise ValueError(f"Missing completed validation comparison at {path}")
    if compact_summary(compact, reference) != pilot.read(compact / "summary.json"):
        raise ValueError("Compact validation comparison changed")
    confirmed = vote.run(reference, votes, workers=1)
    chosen = confirmed["adopted"]
    models, sources = {}, {}
    for width, path in zip(WIDTHS, (compact, reference), strict=True):
        models[width], data, sources[str(width)] = vote.checkpoints(path, width)
        if width == 200:
            training = data
    methods = ["equal"] if chosen == "equal" else ["equal", chosen]
    lock = dict(checkpoint=vote.CHECKPOINT, seeds=list(vote.SEEDS), methods=methods, primary=chosen,
                comparison="200 minus 400 pairs on the same official images and seeds",
                rows=[TEST_START, TEST_STOP], sources=sources, frozen=vote._fingerprint(),
                calibration_sha256=_digest(training["train_ids"], training["train_y"]),
                compact_sha256=pilot.sha(compact / "summary.json"), votes_sha256=pilot.sha(votes / "summary.json"),
                code_sha256={p.name: pilot.sha(p) for p in (Path(__file__), Path(vote.__file__))})
    return lock, models, training


def canonical_test(training):
    raw = pilot.fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff",
                             data_home=str(pilot.ROOT / ".sklearn_data"))
    if raw.data.shape != (TEST_STOP, 784) or len(raw.target) != TEST_STOP:
        raise ValueError("Expected the canonical MNIST dataset")
    for part in ("train", "extra", "validation"):
        ids = training[part + "_ids"]
        if (ids.min() < 0 or ids.max() >= TEST_START
                or not np.array_equal(raw.data[ids], training[part + "_X"])
                or not np.array_equal(raw.target[ids].astype(np.int64), training[part + "_y"])):
            raise ValueError("Unexpected MNIST training partition")
    ids = np.arange(TEST_START, TEST_STOP)
    images = np.array(raw.data[ids], dtype=np.float64)
    truth = raw.target[ids].astype(np.int64)
    if not np.array_equal(np.bincount(truth), [980, 1135, 1032, 1010, 982, 892, 958, 1028, 974, 1009]):
        raise ValueError("Unexpected official test digit distribution")
    # Keep every official row, including any exact pixel duplicates.
    seen = set(pixel_hashes(training["train_X"])) | set(pixel_hashes(training["extra_X"]))
    overlaps = sum(h in seen for h in pixel_hashes(images))
    return images, truth, ids, overlaps


def summarize(rows, truth, primary):
    """Record both populations without selecting a winner on test data."""
    reports = {str(w): vote.compare([rows[w, seed] for seed in vote.SEEDS], truth) for w in WIDTHS}
    differences = {}
    for method in reports["200"]:
        hits = []
        for width in WIDTHS:
            result = reports[str(width)][method]
            correct = np.asarray(result["predictions"]) == truth
            result["correct"] = correct.sum(axis=1).tolist()
            result["conditional_95_pct"] = paired_effect(correct, truth)["conditional_image_bootstrap_95_pp"]
            hits.append(correct)
        differences[method] = paired_effect(hits[0].astype(int) - hits[1], truth)
    if primary not in differences:
        raise ValueError("Missing the locked primary readout")
    return dict(models=reports, primary=primary, smaller_minus_larger=differences)


def run(mode, reference, compact, votes, output, workers):
    if mode not in ("plan", "test"):
        raise ValueError("Choose plan or test")
    path = output / "plan.json"
    if mode == "test" and not path.is_file():
        raise ValueError("Run plan before accessing the test set")
    if workers < 1:
        raise ValueError("Expected positive workers")
    lock, models, training = prepare(reference, compact, votes)
    digest = vote.publish(path, lock)
    if mode == "plan":
        print("Locked comparison", digest, lock["primary"], lock["methods"])
        return lock

    images, truth, ids, overlaps = canonical_test(training)
    dataset = dict(plan_sha256=digest, data_sha256=_digest(images, truth, ids), rows=len(ids),
                   exact_training_matches=overlaps)
    bound = vote.publish(output / "cohort.json", dataset)
    summary = output / "summary.json"
    previous = pilot.read(summary) if summary.exists() else None
    jobs = [(w, seed) for w in WIDTHS for seed in vote.SEEDS]

    def evaluate(job):
        width, seed = job
        model, train, _ = models[width][seed]
        name = f"pairs_{width}_seed_{seed}.npz"
        expected = previous["cache_sha256"][name] if previous else None
        spikes = vote.responses(output / name, model, images, ids, seed, bound, expected)
        results = vote.ballots(train, training["train_y"], spikes, lock["methods"][1:])
        print("Verified official responses", width, seed, flush=True)
        return results

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = dict(zip(jobs, pool.map(evaluate, jobs), strict=True))
    report = summarize(rows, truth, lock["primary"])
    if pilot.sha(path) != digest or pilot.sha(output / "cohort.json") != bound:
        raise ValueError("Official plan or cohort changed")
    files = [output / f"pairs_{w}_seed_{s}.npz" for w, s in jobs]
    report.update(plan_sha256=digest, cohort_sha256=bound, cache_sha256={p.name: pilot.sha(p) for p in files})
    vote.publish(summary, report)
    for width, scores in report["models"].items():
        for name, result in scores.items():
            print(width, name, result["mean"], result["per_seed"], result["conditional_95_pct"])
    print("Paired difference (pp)", report["smaller_minus_larger"][lock["primary"]])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "test"))
    for name in ("reference", "compact", "votes", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    run(**vars(parser.parse_args()))
