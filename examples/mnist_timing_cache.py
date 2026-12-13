"""Replay the MNIST calibration and validation split, retaining exact spike times."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from examples import lif_timing, mnist_vote as vote, mnist_power_law as pilot, mnist_power_curve as curve
from examples.mnist_paper_reference import frozen_responses
from examples.mnist_power_readout import _digest


WIDTHS = (200, 400)
KEYS = ("indptr", "cells", "ticks", "attempts")


def fingerprint():
    return dict(kernel=vote._fingerprint(), recorder=pilot.sha(Path(lif_timing.__file__)),
                cache=pilot.sha(Path(__file__)), numpy=np.__version__)


def event_cache(path, model, images, ids, seed, plan, *, verify=False):
    """One file per model and cohort, checking event integrity on each replay."""
    state = model.state_digest()
    key = 100000 + seed
    identity = dict(state=state, plan=plan, seed=key, data=_digest(images, ids))
    if not path.exists():
        if verify:
            raise FileNotFoundError(path)
        events = lif_timing.trace(model, images, ids, seed=key)
        if model.state_digest() != state:
            raise ValueError("Recording changed the model")
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / path.name
            np.savez_compressed(staged, identity=json.dumps(identity), **events,
                                digest=_digest(*(events[k] for k in KEYS)))
            os.link(staged, path)
    with np.load(path) as arrays:
        events = {k: arrays[k] for k in KEYS}
        if (json.loads(str(arrays["identity"])) != identity
                or str(arrays["digest"]) != _digest(*events.values())
                or events["attempts"].shape != (len(ids),)):
            raise ValueError("Incompatible event cache")
    spikes = lif_timing.counts(events, model.config.n_exc)
    sample = np.unique([0, events["attempts"].argmax(), len(ids)-1])
    ref, _, attempts = frozen_responses(model, images[sample], ids[sample], seed=key)
    if not np.array_equal(spikes[sample], ref) or not np.array_equal(events["attempts"][sample], attempts):
        raise ValueError("Frozen response check failed")
    return events, spikes


def load_study(source, width, seed):
    plan, data, digest = curve.load_plan(source)
    model, _ = curve.restore(source, plan, digest, seed, vote.CHECKPOINT)
    if (model.config.n_exc != width or tuple(plan["seeds"]) != vote.SEEDS
            or plan["milestones"][-1] != vote.CHECKPOINT
            or any(len(data[p + "_ids"]) != 5000 for p in ("train", "validation"))):
        raise ValueError("Expected the original 30k study")
    return model, data, digest


def replay(source, output, width, seed):
    model, data, parent = load_study(source, width, seed)
    folder = curve.sample_path(source, seed, vote.CHECKPOINT)
    raw = folder / "responses.npz"
    plan = dict(backend=fingerprint(), state=model.state_digest(), parent=parent, seed=seed,
                width=width, original=pilot.sha(raw))
    label = f"{width}_{seed}"
    locked = vote.publish(output / f"{label}.json", plan)
    result = {}
    with np.load(raw) as previous:
        for part, old in (("train", "readout"), ("validation", "validation")):
            ids = data[part + "_ids"]
            path = output / f"{label}_{part}.npz"
            events, spikes = event_cache(path, model, data[part + "_X"], ids, seed, locked)
            for k, value in (("spikes", spikes), ("attempts", events["attempts"]), ("ids", ids),
                             ("y", data[part + "_y"])):
                if not np.array_equal(previous[f"{old}_{k}"], value):
                    raise ValueError(f"{label} {part} {k} differ from archive")
            result[part] = dict(sha256=pilot.sha(path), events=len(events["ticks"]), rows=len(ids))
            print(label, part, result[part], flush=True)
    if plan["backend"] != fingerprint() or plan["original"] != pilot.sha(raw):
        raise ValueError("Replay inputs changed")
    vote.publish(output / f"{label}_verified.json", dict(plan=locked, files=result))


def read(output, width, seed, part, model, data, parent):
    label = f"{width}_{seed}"
    report = pilot.read(output / f"{label}_verified.json")
    path = output / f"{label}.json"
    plan = pilot.read(path)
    cache = output / f"{label}_{part}.npz"
    if (pilot.sha(path) != report["plan"] or pilot.sha(cache) != report["files"][part]["sha256"]
            or plan["state"] != model.state_digest() or plan["parent"] != parent
            or plan["backend"] != fingerprint() or plan["seed"] != seed or plan["width"] != width):
        raise ValueError("Unverified timing recording")
    return event_cache(cache, model, data[part + "_X"], data[part + "_ids"], seed,
                       report["plan"], verify=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("compact", "reference", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(replay, src, args.output, w, seed)
                for src, w in zip((args.compact, args.reference), WIDTHS, strict=True)
                for seed in vote.SEEDS]
        for job in jobs:
            job.result()
