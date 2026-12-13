"""Vary only the timing of a single growth event on a mixed MNIST stream.

The stream builder knows the labels and transition. Only spike counts,
weights and the number of inputs seen reach the growth controller.
"""

import argparse
from pathlib import Path
import resource
import sys
import time

import numpy as np

from examples import lif_frozen, mnist_growth, mnist_power_curve as curve, mnist_power_law as pilot
from examples.lif_growth import append_pairs
from examples.mnist_paper_fresh_evaluation import fresh_ids, pixel_hashes
from examples.mnist_paper_reference import PowerLawConfig
from examples.training_checkpoint import atomic_json


SHIFTS = {701: 600, 702: 800, 703: 1000}
ARMS = ("adaptive", "preset", "fixed100", "fixed120", "no_change")
WIDTH, CAP = 100, 120
TOTAL, BLOCK = 1600, 100
FIRST, PRESET, DEADLINE = 500, 900, 1300
DROP, WEAK, MATCH = .02, .60, .65
CHECKS = (0, 100, 300)   # New examples since transition. Every other row is new on average.
GATES = dict(gain_pp=2., max_extra_loss_pp=2., max_work_difference=.10,
             max_false_triggers=0, require_each_seed_positive=True)


def _environment():
    files = [*pilot.SOURCES, "mnist_growth.py", "lif_growth.py", "lif_frozen.c", "lif_frozen.py",
             "mnist_power_curve.py", "mnist_paper_fresh_evaluation.py", Path(__file__).name]
    return dict(numpy=np.__version__, backend=pilot.backend(), frozen=pilot.sha(lif_frozen.library_path()),
                sources={name: pilot.sha(Path(__file__).with_name(name)) for name in files})


def plan(source, output):
    """Reserve fresh calibration and validation rows beyond the 30k study and confirmation."""
    if output.exists():
        raise FileExistsError(output)
    _, data, digest = curve.load_plan(source)
    raw = pilot.fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff",
                             data_home=str(pilot.ROOT / ".sklearn_data"))
    x, y = raw.data[:60000], np.asarray(raw.target[:60000], dtype=np.int64)
    prior = np.concatenate([data[p + "_ids"] for p in ("train", "validation", "extra", "excluded")])
    if (len(prior) != 37800 or len(np.unique(prior)) != len(prior)
            or prior.min() < 0 or prior.max() >= len(y)
            or not np.array_equal(data["train_X"], x[data["train_ids"]])
            or not np.array_equal(data["train_y"], y[data["train_ids"]])):
        raise ValueError("Expected the original MNIST 30k training history")
    reserved, _ = fresh_ids(x, y, prior.tolist(), per_class=500, seed=20261222)
    excluded = prior.tolist() + reserved
    labels, _ = fresh_ids(x, y, excluded, per_class=20, seed=20261223)
    valid, _ = fresh_ids(x, y, excluded + labels, per_class=30, seed=20261224)
    if len(set(pixel_hashes(x[excluded + labels + valid]))) != 43300:
        raise ValueError("Unexpected overlap between MNIST cohorts")
    env = _environment()
    output.mkdir(parents=True)
    arrays = {}
    for name, ids in (("pool", data["train_ids"]), ("calibration", labels), ("validation", valid)):
        arrays.update({name + "_X": x[ids].astype(np.uint8), name + "_y": y[ids],
                       name + "_ids": np.asarray(ids)})
    np.savez_compressed(output / "data.npz", **arrays)
    atomic_json(output / "plan.json", dict(
        source_sha256=digest, data_sha256=pilot.sha(output / "data.npz"), environment=env,
        arms=ARMS, shift_after={str(k): v for k, v in SHIFTS.items()},
        initial=WIDTH, final=CAP, total=TOTAL, block=BLOCK, first=FIRST, preset=PRESET,
        deadline=DEADLINE, coverage_drop=DROP, weak=WEAK, match=MATCH,
        check_after_new=CHECKS, gates=GATES, calibration_ids=labels, validation_ids=valid,
        primary="Mean adaptive minus preset accuracy on new classes at 100 and 300 new examples",
        retention="Change at 300 new examples on familiar digits using pre-shift assignments",
        false_trigger="Any activity-triggered birth before the first new digit or on no_change"))


def load_plan(output):
    manifest = pilot.read(output / "plan.json")
    if manifest["environment"] != _environment() or manifest["data_sha256"] != pilot.sha(output / "data.npz"):
        raise ValueError("Changed source, backend or data")
    with np.load(output / "data.npz") as arrays:
        return dict(arrays), pilot.sha(output / "plan.json")


def stream(data, seed, *, change):
    """Replace 50 familiar rows per block after the shift. Preserve distractors and the rest."""
    rng = np.random.default_rng(seed)
    y = data["pool_y"]
    old = rng.permutation(np.flatnonzero(y < 5))[:TOTAL].copy()
    new = rng.permutation(np.flatnonzero(y >= 5))
    for b in range(TOTAL // BLOCK):
        slots = rng.permutation([i for i in range(BLOCK) if i not in (24, 74)])[:50]
        if change and b * BLOCK >= SHIFTS[seed]:
            old[b * BLOCK + slots] = new[b * 50:(b + 1) * 50]
    images = data["pool_X"][old].copy()
    for pos in range(24, TOTAL, 50):
        rng.shuffle(images[pos])
    return images, data["pool_ids"][old]


class Coverage:
    """One window of input counts and a history of mean first-attempt coverage."""

    def __init__(self):
        self.weak = []
        self.scores = []
        self.history = []

    def observe(self, tape, exc, weights):
        counts = tape.sum(axis=0, dtype=np.float64)
        pattern = counts / max(np.linalg.norm(counts), 1e-12)
        active = weights[:, exc > 0]
        cosine = (pattern @ active) / np.maximum(np.linalg.norm(active, axis=0), 1e-12)
        score = float(cosine.max(initial=0.))
        self.scores.append(score)
        if score < WEAK:
            self.weak.append(pattern)

    def finish(self):
        if len(self.scores) != BLOCK:
            raise ValueError("Missing or repeated first presentations")
        previous = self.history[-2:]
        average = float(np.mean(self.scores))
        drop = float(np.mean(previous)) - average if len(previous) == 2 else None
        self.history.append(average)
        support = 0
        if self.weak:
            patterns = np.stack(self.weak)
            support = int((patterns @ patterns.T >= MATCH).sum(axis=1).max())
        event = dict(coverage=average, drop=drop, weak=len(self.weak), support=support)
        self.weak.clear()
        self.scores.clear()
        return event


def decision(position, observation):
    """The first eligible recurring drop spends the entire 20-pair quota."""
    if position < FIRST:
        return None
    if observation["drop"] >= DROP and observation["support"] >= 3:
        return "trigger"
    return "forced" if position == DEADLINE else None


def run(output, seed, arm):
    if seed not in SHIFTS or arm not in ARMS:
        raise ValueError("Unknown stream or condition")
    data, digest = load_plan(output)
    folder = output / f"seed_{seed}" / arm
    folder.mkdir(parents=True, exist_ok=False)
    images, ids = stream(data, seed, change=arm != "no_change")
    protocol = dict(seed=seed, arm=arm, plan_sha256=digest)
    config = PowerLawConfig(n_exc=CAP, power_eta=.001)
    bank = mnist_growth.initial(config, seed, CAP)
    model = mnist_growth.initial(config, seed, CAP if arm == "fixed120" else WIDTH)
    observer = Coverage() if arm in ("adaptive", "no_change") else None
    events = []
    milestones = {SHIFTS[seed] + 2 * k for k in CHECKS} if arm != "no_change" else set()
    wall = cpu = 0.
    for end in range(BLOCK, TOTAL + 1, BLOCK):
        w, c = time.perf_counter(), time.process_time()
        attempts = 0
        n = model.config.n_exc
        for pos in range(end - BLOCK, end):
            retries, _, _ = mnist_growth.present(model, images[pos], seed, pos, observer)
            attempts += retries
        observed = observer.finish() if observer is not None else None
        birth = decision(end, observed) if observed else None
        if arm == "preset" and end == PRESET:
            birth = "preset"
        events.append(dict(end=end, n=n, attempts=attempts, observation=observed, birth=birth))
        wall += time.perf_counter() - w
        cpu += time.process_time() - c
        # A birth at this boundary first affects the *next* training block.
        if end in milestones or end == TOTAL:
            model.save(folder / str(end), dict(protocol, end=end))
        if birth:
            w, c = time.perf_counter(), time.process_time()
            model = append_pairs(model, bank.weights[:, n:], bank.delays[:, n:],
                                 np.full(CAP - n, config.theta_initial))
            observer = None
            wall += time.perf_counter() - w
            cpu += time.process_time() - c
        print(seed, arm, end, n, attempts, birth or "-", flush=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    atomic_json(folder / "run.json", dict(protocol=protocol, ids=ids.tolist(), events=events,
                wall_s=wall, cpu_s=cpu, peak_mib=rss / (2**20 if sys.platform == "darwin" else 1024)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prepare = modes.add_parser("plan")
    prepare.add_argument("--source", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    worker = modes.add_parser("run")
    worker.add_argument("--output", type=Path, required=True)
    worker.add_argument("--seed", type=int, required=True, choices=SHIFTS)
    worker.add_argument("--arm", choices=ARMS, required=True)
    args = vars(parser.parse_args())
    (plan if args.pop("mode") == "plan" else run)(**args)
