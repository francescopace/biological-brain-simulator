"""Optional CPU inference for independent Iris samples in disjoint circuits."""

import numpy as np
import torch

from examples import iris_benchmark as iris
from examples._utils import inference_brain, reset_independent_state
from src.region import _SYN_SPECS
from src.stimulus import EncodingStrategy


def _repeat_path(path, offsets, source_size, target_size):
    """Preserve edge order within each copy and offset both endpoint arrays."""
    n = path.n_synapses
    for field, _, _ in _SYN_SPECS:
        setattr(path, field, getattr(path, field)[:n].repeat(len(offsets)))
    path.syn_pre.view(len(offsets), n).add_(offsets * source_size)
    path.syn_post.view(len(offsets), n).add_(offsets * target_size)
    path.n_synapses = path._syn_capacity = len(offsets) * n


def _copies(brain, batch):
    model = inference_brain(brain)
    reset_independent_state(model)
    sizes = {name: r.n_neurons for name, r in model.regions.items()}
    offsets = torch.arange(batch, dtype=torch.int32)[:, None]
    for region in model.regions.values():
        # Ignore the unused cortical reserve, including dormant synapses.
        n = region.n_neurons
        for field in ("a", "b", "c", "d", "v", "u", "theta", "current", "activity",
                      "neuron_alive", "neuron_type", "neuron_age", "last_spike_time",
                      "total_spikes", "fired"):
            setattr(region, field, getattr(region, field)[:n].repeat(batch))
        region.spike_buffer = region.spike_buffer[:, :n].repeat(1, batch)
        region.max_neurons = region.n_neurons = n * batch
        _repeat_path(region, offsets, n, n)
    for path in model.projections:
        _repeat_path(path, offsets, sizes[path.source_name], sizes[path.target_name])
    return model


def _needs_scalar_step(region, step):
    """Avoid coupling samples through the region-wide Heun stability bound."""
    if region.integration_method != "heun" or not region.n_neurons:
        return False
    # For steps <= 0.1 ms, rates below 9 never change the substep count.
    # The conservative limits below bound both voltage terms in integrate()
    # by 8.6. Frozen rate encoding adds only nonnegative external current.
    pending = region.spike_buffer[step % len(region.spike_buffer)]
    upper_u = torch.maximum(region.u, 30 * region.b)
    return (region.integration_max_step > .1 or region.a.max() >= 9
            or region.v.min() < -170 or (upper_u + region.theta - pending).max() > 440)


def evaluate_batch(brain, X, y) -> iris.IrisEvaluation:
    """Evaluate encoded flowers like iris.evaluate, sharing one clock on CPU."""
    if len(X) != len(y) or not len(y):
        raise ValueError("Evaluation needs matching, nonempty samples and labels")
    steps, repeats = iris.TEST_PRESENT_STEPS, iris.TEST_REPEATS
    if steps < 1 or repeats < 1:
        raise ValueError("Presentation steps and test repeats must be positive")
    batch = len(y)
    if (iris.DEVICE.type != "cpu" or brain.encoder.strategy != EncodingStrategy.RATE
            or brain.regions["motor"].n_neurons != iris.N_MOTOR
            or np.shape(X) != (batch, brain.regions["input"].n_neurons)):
        return iris.evaluate(brain, X, y)

    model = _copies(brain, batch)
    motor = model.regions["motor"]
    before = motor.total_spikes.clone()
    voltage = torch.zeros_like(motor.v)
    stimulus = torch.as_tensor(np.ascontiguousarray(X), dtype=torch.float32).flatten()
    for _ in range(steps):
        if any(_needs_scalar_step(r, model.step_count + 1) for r in model.regions.values()):
            return iris.evaluate(brain, X, y)
        model.stimulate("input", stimulus)
        model.step()
        voltage += motor.v

    counts = (motor.total_spikes - before).numpy().reshape(batch, iris.N_MOTOR).astype(int) * repeats
    spike = np.where(counts.max(axis=1) > 0, counts.argmax(axis=1), -1)
    mean_voltage = (voltage / steps).numpy().reshape(batch, iris.N_MOTOR)
    fallback = np.where(spike < 0, mean_voltage.argmax(axis=1), spike)
    return iris.IrisEvaluation(float(np.mean(spike == y)), float(np.mean(fallback == y)),
                               spike, fallback, counts)
