"""Use the optional frozen CPU kernel for curve scoring without changing training.

The response files use the standard readout cache format. The existing curve
scorer verifies them and computes the assignments and predictions. Run check
on a completed milestone before using score on a new training block.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from examples import lif_frozen
from examples import mnist_power_curve as curve, mnist_power_law as pilot
from examples.mnist_paper_reference import frozen_responses
from examples.mnist_power_curve_report import score_checkpoint
from examples.mnist_power_readout import _digest
from examples.training_checkpoint import atomic_json


def _fingerprint():
    return {"script": pilot.sha(Path(__file__)), "library": pilot.sha(lif_frozen.library_path()),
            "kernel": pilot.sha(Path(__file__).with_name("lif_frozen.c")),
            "interface": pilot.sha(Path(lif_frozen.__file__))}


def _verify(reference, actual):
    for name, old, new in zip(("spikes", "voltages", "attempts"), reference, actual):
        if not np.array_equal(old, new):
            raise ValueError(f"Frozen {name} differ from the reference")


def check(output, seed, *, rows=24):
    """Time A/B/B/A on the same images, comparing all returned values."""
    plan, data, digest = curve.load_plan(output)
    if seed not in plan["seeds"] or not 1 <= rows <= len(data["validation_y"]):
        raise ValueError("Invalid seed or check size")
    end = plan["milestones"][-1]
    model, _ = curve.restore(output, plan, digest, seed, end)
    state = model.state_digest()
    path = curve.sample_path(output, seed, end)
    score_checkpoint(output, plan, data, digest, seed, end, verify=True)
    with np.load(path / "responses.npz") as cached:
        # Put a natural retry first, if any, to cover the less common branch.
        selected = np.argsort(-cached["validation_attempts"].astype(np.int64), kind="stable")[:rows]
        spikes, attempts = cached["validation_spikes"][selected], cached["validation_attempts"][selected]
    images, ids = data["validation_X"][selected], data["validation_ids"][selected]
    methods = {"general": frozen_responses, "frozen": lif_frozen.frozen_responses}
    times = {key: [] for key in methods}
    cpu = {key: [] for key in methods}
    for run in methods.values():
        run(model, images[:1], ids[:1], seed=seed+100000)
    first = None
    for key in ("general", "frozen", "frozen", "general"):
        t0, c0 = time.perf_counter(), time.thread_time()
        result = methods[key](model, images, ids, seed=seed+100000)
        cpu[key].append(time.thread_time() - c0)
        times[key].append(time.perf_counter() - t0)
        if first is None:
            first = result
            np.testing.assert_array_equal(result[0], spikes)
            np.testing.assert_array_equal(result[2], attempts)
        _verify(first, result)
        if state != model.state_digest():
            raise ValueError("Scoring changed the model")
    stats = {"seed": seed, "plan_sha256": digest, "model": state, "row_ids": ids.tolist(),
             "backend": plan["backend"], "frozen": _fingerprint(), "extra_attempts": int(sum(attempts) - rows),
             "elapsed_s": times, "thread_cpu_s": cpu}
    for name, values in (("wall", times), ("cpu", cpu)):
        stats[name + "_speedup"] = float(np.median(values["general"]) / np.median(values["frozen"]))
    print(json.dumps(stats))
    return stats


def _fill_cache(model, data, seed, folder):
    cache = folder / "responses.npz"
    state = model.state_digest()
    train, valid = [tuple(data[p + "_" + k] for k in ("X", "y", "ids")) for p in ("train", "validation")]
    per_class = len(train[1]) // 10
    if not np.array_equal(np.bincount(train[1], minlength=10), np.full(10, per_class)):
        raise ValueError("Expected equal calibration counts for each digit")
    identity = {"state_sha256": state, "seed": seed+100000,
                "data_sha256": _digest(*train, *valid), "per_class": per_class}
    arrays = {}
    start = time.monotonic()
    for part, (images, labels, ids) in (("readout", train), ("validation", valid)):
        result = lif_frozen.frozen_responses(model, images, ids, seed=identity["seed"])
        spikes, _, attempts = result
        # Check the first row and the highest-retry row on each new network.
        indices = np.unique([0, attempts.argmax()])
        original = frozen_responses(model, images[indices], ids[indices], seed=identity["seed"])
        _verify(original, [value[indices] for value in result])
        arrays.update({part + "_spikes": spikes, part + "_attempts": attempts,
                       part + "_ids": ids, part + "_y": labels})
    if model.state_digest() != state:
        raise ValueError("Scoring changed the model")
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        path = Path(temp) / "responses.npz"
        np.savez_compressed(path, identity=json.dumps(identity), **arrays, arrays_sha256=_digest(*arrays.values()))
        os.link(path, cache)
    atomic_json(folder / "frozen.json", {"backend": _fingerprint(), "cache_sha256": pilot.sha(cache),
                "elapsed_s": time.monotonic() - start})


def score(output, *, workers=1, completed=None):
    plan, data, digest = curve.load_plan(output)
    if completed is not None and completed not in plan["milestones"]:
        raise ValueError("Unplanned scoring point")
    points = plan["milestones"] if completed is None else [completed]

    def process(job):
        n, seed = job
        folder = curve.sample_path(output, seed, n)
        if not (folder / "responses.npz").exists() and not (folder / "score.json").exists():
            model, _ = curve.restore(output, plan, digest, seed, n)
            _fill_cache(model, data, seed, folder)
        return score_checkpoint(output, plan, data, digest, seed, n)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(process, [(n, s) for n in points for s in plan["seeds"]]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    verify = modes.add_parser("check")
    verify.add_argument("--seed", type=int, required=True)
    verify.add_argument("--rows", type=int, default=24)
    worker = modes.add_parser("score")
    worker.add_argument("--workers", type=int, default=1)
    worker.add_argument("--completed", type=int)
    for mode in (verify, worker):
        mode.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    (check if args.pop("mode") == "check" else score)(**args)
