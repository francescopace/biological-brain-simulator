"""Repeat the 30k MNIST experiment changing only initial weights and delays."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import time

import numpy as np

from examples import mnist_compact as compact_study, mnist_growth as growth
from examples import mnist_power_curve as curve, mnist_power_law as pilot
from examples import mnist_temporal_study as study, mnist_vote as vote
from examples.mnist_paper_reference import PowerLawConfig, ReferenceNetwork, poisson_tape
from examples.mnist_power_readout import _digest
from examples.training_checkpoint import atomic_json


# Key = initialization, value = matched original image order and Poisson stream.
STREAMS = {304: 301, 305: 302, 306: 303}
WIDTHS = (400, 200)
BLOCKS = (1000, *compact_study.BLOCKS)
END = BLOCKS[-1]
INTERVAL = 1000


def order(stream):
    first = np.random.default_rng(stream).permutation(BLOCKS[0])
    rest = np.fromiter(compact_study.block_order(stream, BLOCKS), dtype=np.int64)
    return np.concatenate((first, BLOCKS[0] + rest))


def schedule(normalized, first, early, digest, stream):
    """The original 400-pair pilot used the higher-rate arm's attempts."""
    folder = normalized / f"seed_{stream}"
    meta = pilot.read(folder / "summary.json")["metadata"]
    source = ReferenceNetwork.load(folder / "checkpoint", meta)
    _, progress = curve.restore(first, early, digest, stream, BLOCKS[0])
    counts = meta["attempts"]
    if (meta["plan_sha256"] != early["source_sha256"] or meta["seed"] != stream
            or len(counts) != BLOCKS[0] or sum(counts) != progress["attempts"]
            or source.step_count != sum(counts) * curve._steps(source)
            or any(type(n) is not int or not 1 <= n <= source.config.max_attempts for n in counts)):
        raise ValueError("Invalid 400-pair retry schedule")
    return counts


def inputs(timing, data):
    """Reuse the previous confirmation images without screening readouts again."""
    previous = pilot.read(timing / "plan.json")
    cohort = timing / "fresh" / "cohort.json"
    baseline = pilot.read(timing / "fresh" / "summary.json")
    x, y, ids, excluded = study.fresh(data)
    if (previous["sources"] != study.sources() or previous["timing"] != "halves"
            or previous["smoothing"] != .1 or previous["refinement"] is not None
            or previous["seeds"] != list(STREAMS.values()) or previous["split"] != study.SPLIT
            or baseline["cohort_sha256"] != pilot.sha(cohort)
            or pilot.read(cohort) != dict(plan=pilot.sha(timing / "plan.json"), ids=ids.tolist(),
                                          data=_digest(x, y, ids), exclusions_sha256=_digest(excluded))):
        raise ValueError("Expected the locked timing study and its original validation images")
    arrays = {k: data[k] for k in ("train_X", "train_y", "train_ids", "extra_X", "extra_ids")}
    return dict(arrays, validation_X=x, validation_y=y, validation_ids=ids)


def make_plan(compact, first, normalized, timing, output):
    if output.exists():
        raise FileExistsError(output)
    plan, data, compact_sha = curve.load_plan(compact)
    early, initial, first_sha = curve.load_plan(first)
    if (plan["parents"][0] != first_sha or plan["eta"] != .001
            or plan["blocks"] != list(BLOCKS[1:]) or plan["seeds"] != list(STREAMS.values())
            or early["start"] != BLOCKS[0] or early["milestones"][-1] != BLOCKS[1]
            or len(data["extra_ids"]) != END - BLOCKS[1]
            or any(not np.array_equal(data["train_"+k], np.concatenate(
                [initial["train_"+k], initial["extra_"+k]])) for k in ("X", "ids", "y"))):
        raise ValueError("Wrong training cohort or protocol")
    attempts = {str(s): schedule(normalized, first, early, first_sha, s) for s in STREAMS.values()}
    arrays = inputs(timing, data)
    sources = dict(plan["sources"])
    sources[Path(__file__).name] = pilot.sha(Path(__file__))
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "study"
        folder.mkdir()
        np.savez_compressed(folder / "data.npz", **arrays)
        record = dict(seeds=list(STREAMS), streams=list(STREAMS.values()), widths=list(WIDTHS),
                      blocks=list(BLOCKS), eta=.001, fixed_attempts_400=attempts,
                      sources=sources, backend=pilot.backend(), numpy=np.__version__,
                      compact_sha256=compact_sha, data_sha256=pilot.sha(folder / "data.npz"),
                      original_sha256=pilot.sha(timing / "fresh" / "summary.json"),
                      original_plan=pilot.sha(timing / "plan.json"), readout=study.sources(),
                      primary="Count minus purity, separately at each width",
                      criterion="Positive on every new initialization and lower paired 95% image bound > 0",
                      targets_pct={"200": 87, "400": 90}, timing="halves", smoothing=.1,
                      controls=["halves vs count and shuffled", "logistic vs count"])
        atomic_json(folder / "plan.json", record)
        folder.rename(output)
    print("Locked replication", pilot.sha(output / "plan.json"))


def load(output):
    plan, data, digest = curve.load_plan(output)
    if (plan["seeds"] != list(STREAMS) or plan["streams"] != list(STREAMS.values())
            or plan["widths"] != list(WIDTHS) or plan["blocks"] != list(BLOCKS)
            or plan["eta"] != .001 or plan["readout"] != study.sources()):
        raise ValueError("Replication protocol changed")
    return plan, data, digest


def present(model, image, stream, pos, counts):
    if model.config.n_exc != 400 or pos >= BLOCKS[0]:
        return pilot.present({"power_law": model}, image, stream, pos, False)[0]
    for attempt in range(counts[pos]):
        tape = poisson_tape(image, model.config, seed=np.random.SeedSequence([stream, 0, pos, attempt]),
                            attempt=attempt)
        model.advance(tape, learn=True, adapt=True)
        model.rest(learn=True, adapt=True)
    return counts[pos]


def path(output, width, seed, completed):
    return curve.sample_path(output / str(width), seed, completed)


def restore(output, plan, digest, width, seed, completed=END):
    folder = path(output, width, seed, completed)
    progress = pilot.read(folder / "metadata.json")["metadata"]
    model = ReferenceNetwork.load(folder, progress)
    attempts = progress["attempts"]
    if (progress != dict(seed=seed, stream=STREAMS[seed], width=width, plan_sha256=digest,
                         completed=completed, attempts=attempts)
            or model.config != PowerLawConfig(n_exc=width, power_eta=plan["eta"])
            or not completed <= attempts <= model.config.max_attempts * completed
            or model.step_count != attempts * curve._steps(model)):
        raise ValueError("Unrelated checkpoint or inconsistent clock")
    return model, progress


def train_one(output, plan, data, digest, width, seed, resume, stop):
    stream = STREAMS[seed]
    counts = plan["fixed_attempts_400"][str(stream)]
    saved = sorted(int(p.name[7:]) for p in path(output, width, seed, 0).parent.glob("sample_*"))
    if saved:
        if not resume:
            raise FileExistsError("Use --resume to continue a previous run")
        if saved != list(range(INTERVAL, saved[-1]+1, INTERVAL)) or saved[-1] > stop:
            raise ValueError("Missing or unexpected checkpoint")
        model, progress = restore(output, plan, digest, width, seed, saved[-1])
    else:
        model = growth.initial(PowerLawConfig(power_eta=plan["eta"]), seed, width)
        progress = dict(seed=seed, stream=stream, width=width, plan_sha256=digest, completed=0, attempts=0)
    indices = order(stream)
    start, t0 = progress["completed"], time.monotonic()
    for pos in range(start, stop):
        idx = indices[pos]
        image = data["train_X"][idx] if idx < BLOCKS[1] else data["extra_X"][idx - BLOCKS[1]]
        progress["attempts"] += present(model, image, stream, pos, counts)
        progress["completed"] = pos + 1
        if (pos + 1) % INTERVAL == 0:
            model.save(path(output, width, seed, pos+1), progress)
        if (pos+1) % 250 == 0:
            print(width, seed, pos+1, "attempts", progress["attempts"],
                  "elapsed", round(time.monotonic()-t0, 1), flush=True)


def train(output, workers=6, resume=False, stop_after=END):
    if not 0 < stop_after <= END or stop_after % INTERVAL:
        raise ValueError("Stop at a planned checkpoint")
    plan, data, digest = load(output)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(train_one, output, plan, data, digest, w, seed, resume, stop_after)
                for w in WIDTHS for seed in STREAMS]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    create = modes.add_parser("plan")
    for name in ("compact", "first", "normalized", "timing", "output"):
        create.add_argument("--"+name, type=Path, required=True)
    worker = modes.add_parser("train")
    worker.add_argument("--output", type=Path, required=True)
    worker.add_argument("--workers", type=int, default=6)
    worker.add_argument("--resume", action="store_true")
    worker.add_argument("--stop-after", type=int, default=END)
    args = vars(parser.parse_args())
    (make_plan if args.pop("mode") == "plan" else train)(**args)
