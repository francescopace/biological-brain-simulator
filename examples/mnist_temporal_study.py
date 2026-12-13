"""Screen on old validation, lock the protocols, then evaluate new training rows."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import sklearn

from examples import mnist_temporal as readout, mnist_timing_cache as cache
from examples import mnist_power_law as pilot, mnist_vote as vote
from examples import mnist_refine as refine, mnist_refine_score as scoring
from examples.mnist_paper_fresh_evaluation import fresh_ids, pixel_hashes
from examples.mnist_paper_reference import PowerLawConfig
from examples.mnist_power_readout import _digest
from examples.mnist_replication_summary import paired_effect


SPLIT = 20261227
PER_CLASS = 500


def sources():
    files = (Path(__file__), Path(readout.__file__), Path(vote.__file__),
             Path(refine.__file__), Path(scoring.__file__))
    return dict(code={f.name: pilot.sha(f) for f in files}, replay=cache.fingerprint(),
                sklearn=sklearn.__version__)


def screening(compact, reference, output):
    reports, archives, networks = {}, {}, {}
    for width, src in zip(cache.WIDTHS, (compact, reference), strict=True):
        models, data, identity = vote.checkpoints(src, width)
        if width == 200:
            original = data
            reference_hash = pilot.read(compact / "plan.json")["parents"][-1]
        elif (reference_hash != identity["plan_sha256"]
              or set(blocked_rows(data)) != set(blocked_rows(original))
              or any(not np.array_equal(data[f"{p}_{k}"], original[f"{p}_{k}"])
                     for p in ("train", "validation") for k in ("X", "ids", "y"))):
            raise ValueError("Unrelated studies or mismatched MNIST cohorts")
        rows = []
        archives[str(width)] = identity
        for seed in vote.SEEDS:
            model, train, valid = models[seed]
            if model.config != PowerLawConfig(n_exc=width, power_eta=.001):
                raise ValueError("Unexpected LIF dynamics")
            a, b = [cache.read(output, width, seed, p, model, data, identity["plan_sha256"])
                    for p in ("train", "validation")]
            if not np.array_equal(a[1], train) or not np.array_equal(b[1], valid):
                raise ValueError("Spike recording differs from the original counts")
            rows.append(readout.predictions(a[0], data["train_y"], b[0], width, seed))
            networks[width, seed] = (model, a[0])
        reports[str(width)] = readout.summarize(rows, data["validation_y"])
        print("Repeated validation", width, {k: round(v["mean"]*100, 3)
                                             for k, v in reports[str(width)].items()}, flush=True)
    chosen, candidates = readout.select(reports)
    files = [output / f"{w}_{s}_verified.json" for w, s in networks]
    manifests = {p.name: pilot.sha(p) for p in files}
    selection = dict(models=reports, chosen=chosen, pooled_timing=candidates,
                     sources=sources(), archives=archives, manifests=manifests)
    return selection, networks, original


def blocked_rows(data):
    ids = np.concatenate([data[p+"_ids"] for p in ("train", "validation", "extra", "excluded")])
    if (len(ids) != 37800 or len(np.unique(ids)) != len(ids) or ids.dtype.kind not in "iu"
            or ids.min() < 0 or ids.max() >= 60000):
        raise ValueError("Expected 37,800 distinct training-partition rows")
    return ids.tolist()


def fresh(data):
    """Reconstruct the confirmation and continual-learning exclusions in order."""
    blocked = blocked_rows(data)
    raw = pilot.fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff",
                             data_home=str(pilot.ROOT / ".sklearn_data"))
    x, y = raw.data[:60000], np.asarray(raw.target[:60000], dtype=np.int64)
    for part in ("train", "validation", "extra"):
        idx = data[part+"_ids"]
        if not np.array_equal(x[idx], data[part+"_X"]) or not np.array_equal(y[idx], data[part+"_y"]):
            raise ValueError("Changed source rows")
    for seed, n in ((vote.SPLIT_SEED, 500), (20261223, 20), (20261224, 30)):
        blocked.extend(fresh_ids(x, y, blocked, per_class=n, seed=seed)[0])
    rows, _ = fresh_ids(x, y, blocked, per_class=PER_CLASS, seed=SPLIT)
    combined = blocked + rows
    if (len(blocked) != 43300 or len(set(combined)) != len(combined)
            or len(set(pixel_hashes(x[combined]))) != len(combined)):
        raise ValueError("Duplicate or overlapping pixels or IDs")
    ids = np.asarray(rows)
    return x[ids].astype(float), y[ids], ids, np.asarray(blocked)


def refinement(compact, folder):
    """Require the completed intervention screen even if no intervention qualifies."""
    report = scoring.run(compact, folder, verify=True)
    selected = report["selected"]
    models = {}
    if selected:
        # The standard continuation controls for the additional training examples.
        for arm in ("standard", selected):
            for seed in vote.SEEDS:
                model = refine.restore(folder, report["plan_sha256"], seed, arm)
                with np.load(folder / f"seed_{seed}" / arm / "responses.npz") as f:
                    models[arm, seed] = model, f["readout_spikes"]
    return selected, models


def evaluate(output, lock, models, extra, labels, cohort, workers):
    images, truth, ids, excluded = cohort
    folder = output / "fresh"
    manifest = dict(plan=pilot.sha(output / "plan.json"), ids=ids.tolist(),
                    exclusions_sha256=_digest(excluded), data=_digest(images, truth, ids))
    digest = vote.publish(folder / "cohort.json", manifest)
    summary = folder / "summary.json"
    previous = pilot.read(summary) if summary.exists() else None
    chosen = lock["timing"]

    def score(key):
        name, seed = key
        support = None
        path = folder / f"{name}_{seed}.npz"
        if previous and (not path.exists() or pilot.sha(path) != previous["cache_sha256"][path.name]):
            raise ValueError("Fresh cache changed")
        if key in models:
            model, train = models[key]
            test, counts = cache.event_cache(path, model, images, ids, seed, digest, verify=bool(previous))
            values = readout.predictions(train, labels, test, name, seed, chosen=chosen)
            support = readout.missing_support(cache.lif_timing.counts(train, name), labels, counts, truth, values)
        else:
            model, train = extra[key]
            spikes = vote.responses(path, model, images, ids, seed, digest)
            pred = vote.ballots(train, labels, spikes, ["purity"])
            values = {"purity": pred["purity"]}
        print("Verified new rows", name, seed, flush=True)
        return values, support

    jobs = [*models, *extra]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        outputs = dict(zip(jobs, pool.map(score, jobs), strict=True))
    rows = {k: v[0] for k, v in outputs.items()}
    support = {str(w): [outputs[w, seed][1] for seed in vote.SEEDS] for w in cache.WIDTHS}
    reports = {str(w): readout.summarize([rows[w, seed] for seed in vote.SEEDS], truth, chosen)
               for w in cache.WIDTHS}
    interventions = {}
    for arm in dict.fromkeys(k[0] for k in extra):
        preds = [rows[arm, seed] for seed in vote.SEEDS]
        result = readout.summarize(preds, truth)["purity"]
        hits = (np.array(result["predictions"]) == truth).astype(int)
        for k, other in [("original", reports["200"]["purity"]), *interventions.items()]:
            result["minus_"+k] = paired_effect(hits-(np.array(other["predictions"]) == truth), truth)
        interventions[arm] = result
    if (lock != pilot.read(output / "plan.json") or manifest["plan"] != pilot.sha(output / "plan.json")
            or digest != pilot.sha(folder / "cohort.json") or lock["sources"] != sources()):
        raise ValueError("Protocol changed during confirmation")
    files = [folder / f"{w}_{s}.npz" for w, s in jobs]
    hashes = {p.name: pilot.sha(p) for p in files}
    report = dict(models=reports, interventions=interventions, missing_support=support, primary="count", timing=chosen,
                  cohort_sha256=digest, cache_sha256=hashes)
    vote.publish(summary, report)
    for w, row in reports.items():
        print(w, {k: r["mean"] for k, r in row.items() if isinstance(r, dict)}, row["timing_confirmed"])
    return report


def run(mode, compact, reference, output, refinement_root=None, workers=3):
    if mode not in ("screen", "lock", "confirm") or workers < 1:
        raise ValueError("Invalid mode or worker count")
    plan = output / "plan.json"
    selection = output / "selection.json"
    if mode != "screen" and (not refinement_root or not selection.is_file()):
        raise ValueError("Screen first and provide the refinement study")
    if mode == "confirm" and not plan.is_file():
        raise ValueError("Lock before confirmation")
    development, models, data = screening(compact, reference, output)
    screen_digest = vote.publish(selection, development)
    if mode == "screen":
        print("Selected temporal rule", development["chosen"])
        return development
    selected, extra = refinement(compact, refinement_root)
    lock = dict(screen_sha256=screen_digest, sources=development["sources"],
                refinement_sha256=pilot.sha(refinement_root / "summary.json"),
                refinement=selected, timing=development["chosen"], smoothing=readout.SMOOTHING,
                split=SPLIT, per_class=PER_CLASS, seeds=list(vote.SEEDS),
                comparisons=["count vs purity", "timing vs count and shuffled",
                             "if eligible, refinement vs original and standard"],
                criterion="Every paired seed gain positive and lower 95% image bound positive")
    digest = vote.publish(plan, lock)
    if mode == "lock":
        print("Locked comparison", digest, lock["timing"], selected)
        return lock
    return evaluate(output, lock, models, extra, data["train_y"], fresh(data), workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("screen", "lock", "confirm"))
    for name in ("compact", "reference", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--refinement-root", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
