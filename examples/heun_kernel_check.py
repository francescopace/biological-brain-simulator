"""Compare NumPy Heun with PyTorch, or the optional C kernel with NumPy.

Training uses new compact excitatory-only MNIST models in ABBA order.
Inference compares complete responses of all labelled readout/validation rows.
No canonical test rows are used, and neither arm changes the integration rule.
"""

import argparse
from contextlib import contextmanager
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import numpy as np
import torch

import examples.mnist_benchmark as mn
from examples.mnist_learning_check import LearningConfig, cached_responses, prepare_dataset, probe_decoders
from examples.mnist_optimization_check import simulation_digest
from examples.training_checkpoint import atomic_json
import src.integration as integration


@contextmanager
def backend(enabled, kernel):
    with patch.object(integration, "CPU_HEUN_ENABLED", kernel is not None or enabled), \
            patch.object(integration, "_NATIVE_HEUN", kernel if enabled else None):
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--training-samples", type=int, default=20)
    parser.add_argument("--native", action="store_true",
                        help="Compare the prebuilt float32 C kernel against NumPy")
    args = parser.parse_args()
    if args.output.exists() or args.training_samples < 1:
        parser.error("Use a new output directory and a positive training sample count")
    kernel = None
    if args.native:
        from src.heun_native import load_kernel
        kernel = load_kernel()
        if kernel is None:
            parser.error("Build the native kernel with python -m examples.build_heun first")
    study = json.loads((args.study / "summary.json").read_text())
    config = LearningConfig.from_study(study["signature"]["config"])
    if config.normalization_policy != "population_mean" or config.trace_tau != 20. or config.trace_target != .2:
        parser.error("This timing check uses the main benchmark's normalization and trace parameters")
    root = Path(__file__).resolve().parent.parent
    sources = [Path(__file__), root / "examples/mnist_benchmark.py", root / "examples/mnist_learning_check.py",
               root / "examples/mnist_optimization_check.py", root / "examples/training_checkpoint.py",
               root / "examples/mnist_arrival_stdp.py", root / "examples/mnist_trace_stdp.py",
               root / "examples/build_heun.py", *sorted((root / "src").glob("*.py")),
               *sorted((root / "src").glob("*.c"))]
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    raw = mn.fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff",
                         data_home=str(root / ".sklearn_data"))
    data = prepare_dataset(raw.data, np.asarray(raw.target, dtype=np.int64), config,
                           excluded_ids=study["signature"].get("excluded_ids", []))
    del raw
    assert data.manifest == study["dataset"]
    brain = mn.build_brain(seed=args.seed, exc_to_inh_weight=config.exc_to_inh_weight,
                           input_density=config.input_density, input_weight_boost=config.input_weight_boost,
                           stdp_scale=config.stdp_scale)
    assert all(r.v.device.type == "cpu" for r in brain.regions.values())
    initial_hash = simulation_digest(brain)
    args.output.mkdir(parents=True)
    payload = {"complete": False, "seed": args.seed, "source_sha256": hashes,
               "config": asdict(config), "dataset": data.manifest,
               "torch": torch.__version__, "numpy": np.__version__, "threads": torch.get_num_threads(),
               "reference": "numpy" if args.native else "torch",
               "candidate": "native" if args.native else "numpy",
               "interpretation": "CPU kernel equivalence. Timings share host load. "
               "Training uses ABBA order. Native mode also uses ABBA for inference.",
               "training": [], "inference": []}
    for enabled in (False, True, True, False):
        model = copy.deepcopy(brain)
        start = time.perf_counter()
        with backend(enabled, kernel), patch.object(mn, "REST_STEPS", config.rest_steps):
            mn.train_unsupervised(model, data.train_X[:args.training_samples], epochs=1,
                                  train_present_steps=config.train_steps, seed=args.seed, log_every=0,
                                  learning_rule=config.learning_rule)
        row = {"cpu_kernel": enabled, "wall_s": time.perf_counter() - start,
               "samples": min(len(data.train_X), args.training_samples),
               "simulation_sha256": simulation_digest(model)}
        payload["training"].append(row)
        atomic_json(args.output / "summary.json", payload)
        print("TRAIN " + json.dumps(row), flush=True)
    assert len({r["simulation_sha256"] for r in payload["training"]}) == 1
    outputs = []
    order = (False, True, True, False) if args.native else (False, True)
    for i, enabled in enumerate(order):
        start = time.perf_counter()
        # A distinct cache forces a real simulation on every repetition.
        name = f"responses_{i}_{enabled}.npz" if args.native else f"responses_{enabled}.npz"
        with backend(enabled, kernel):
            readout, validation = cached_responses(brain, data, config, args.output / name)
        row = {"cpu_kernel": enabled, "wall_s": time.perf_counter() - start,
               "decoders": probe_decoders(readout, data.train_y[data.readout_indices], validation,
                                          data.validation_y, config, mn.CLASSES,
                                          center=study["signature"].get("center_template_voltage", False))}
        outputs.append((readout, validation))
        payload["inference"].append(row)
        atomic_json(args.output / "summary.json", payload)
        print("INFERENCE " + json.dumps({"cpu_kernel": enabled, "wall_s": row["wall_s"]}), flush=True)
    for i in range(1, len(outputs)):
        for left, right in zip(outputs[0], outputs[i]):
            for attr in ("exc_indices", "spikes", "voltages"):
                assert getattr(left, attr).tobytes() == getattr(right, attr).tobytes(), attr
        assert payload["inference"][0]["decoders"] == payload["inference"][i]["decoders"]
    assert simulation_digest(brain) == initial_hash
    assert hashes == {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    def speedup(stage):
        times = {enabled: statistics.median(r["wall_s"] for r in payload[stage] if r["cpu_kernel"] == enabled)
                 for enabled in (False, True)}
        return times[False] / times[True]

    payload.update(complete=True, training_speedup=speedup("training"),
                   inference_speedup=speedup("inference"),
                   training_state_and_rng_equal=True, inference_responses_and_predictions_equal=True)
    atomic_json(args.output / "summary.json", payload)
    print("COMPLETE " + json.dumps({k: payload[k] for k in ("training_speedup", "inference_speedup")}), flush=True)


if __name__ == "__main__":
    main()
