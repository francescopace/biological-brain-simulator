"""Grow a power-law LIF v2 network at an outer-step boundary."""

from dataclasses import replace

import numpy as np

from examples.mnist_paper_reference import PowerLawConfig, ReferenceNetwork


def append_pairs(network, weights, delays, theta):
    """Return an independent network with one new E/I pair per input column.

    Supply float64 weights and int32 delays (in outer ticks) with shape
    (n_input, k), and k float64 thresholds. The new cells start at rest.
    All previous cells and pending events retain their state. The caller
    controls the new columns' scale, with no renormalization on expansion.
    """
    c = network.config
    if not isinstance(c, PowerLawConfig) or c.dynamics_version != 2:
        raise ValueError("Growth requires a power-law LIF v2 network")
    if (not isinstance(weights, np.ndarray) or weights.dtype != np.float64
            or weights.ndim != 2 or weights.shape[0] != c.n_input or not weights.shape[1]
            or not np.isfinite(weights).all() or np.any(weights < 0.) or np.any(weights > c.weight_max)):
        raise ValueError("Expected bounded float64 weights of shape (n_input, k) with k positive")
    if (not isinstance(delays, np.ndarray) or delays.dtype != np.int32
            or delays.shape != weights.shape or np.any(delays < 0)):
        raise ValueError("Expected nonnegative int32 delays matching the weights")
    k = weights.shape[1]
    if (not isinstance(theta, np.ndarray) or theta.dtype != np.float64
            or theta.shape != (k,) or not np.isfinite(theta).all()):
        raise ValueError("Expected finite float64 theta of shape (k,)")
    ids = network.pending_synapses
    times = network.pending_times
    if (ids.ndim != 1 or times.shape != ids.shape or times.dtype != np.int64 or ids.dtype != np.int64
            or np.any(times < network.step_count) or np.any(ids < 0) or np.any(ids >= c.n_input * c.n_exc)):
        raise ValueError("Invalid pending input events")

    n = c.n_exc
    grown = ReferenceNetwork(replace(c, n_exc=n + k))
    grown.step_count = network.step_count
    # The standard constructor initializes voltages below rest. New cells
    # at an ongoing simulation boundary instead have resting voltage.
    grown.v_e[n:] = c.rest_e
    grown.v_i[n:] = c.rest_i
    for name in ("weights", "delays", "last_pre", "pre_trace"):
        getattr(grown, name)[:, :n] = getattr(network, name)
    for name in ("v_e", "v_i", "ge_e", "gi_e", "ge_i", "gi_i", "last_post",
                 "last_inh", "pending_e", "pending_i", "release_e", "release_i"):
        getattr(grown, name)[:n] = getattr(network, name)
    grown.weights[:, n:] = weights
    grown.delays[:, n:] = delays
    grown.theta = np.concatenate((network.theta, theta))

    # A flattened ID encodes input * stride + target. Only the stride
    # changes. Old emissions cannot have targeted a newly added neuron.
    inputs, targets = np.divmod(ids, n)
    grown.pending_synapses = inputs * (n + k) + targets
    grown.pending_times = times.copy()
    return grown
