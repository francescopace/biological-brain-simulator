"""Record excitatory event times from the existing frozen v2 kernel.

The kernel stores the first tick at which a cell may fire again. Reading that
deadline once per refractory period recovers every spike with substep precision,
including simultaneous spikes, without changing the model or the native ABI.
"""

import ctypes as ct

import numpy as np

from examples import lif_frozen as frozen
from examples.mnist_paper_reference import poisson_tape


def unpack_deadlines(deadlines, substeps, length, refractory, start=0):
    """Convert sampled release deadlines to sorted (cell, tick) events.

    The first bin includes the last deadline from the previous rest, so only
    a deadline originating in the current presentation can count as a spike.
    """
    t = deadlines - refractory - 1 - start * substeps
    cells_by_window = t >= np.arange(len(t))[:, None] * length * substeps
    window, cell = np.nonzero(cells_by_window)
    tick = t[window, cell]
    if (tick >= (window + 1) * length * substeps).any():
        raise ValueError("Future release in recorded events")
    order = np.argsort(tick, kind="stable")
    return cell[order], tick[order]


def trace(model, images, ids, *, seed):
    """Return sparse events relative to the accepted presentation of each image."""
    c = model.config
    c.validate()
    if c.dynamics_version != 2 or not len(ids) or len(images) != len(ids):
        raise ValueError("Expected aligned nonempty v2 data")
    n, sub = c.n_exc, c.integration_substeps
    h = c.dt / sub
    re, ri = round(c.refractory_e / h), round(c.refractory_i / h)
    steps, rest = round(c.presentation_ms / c.dt), round(c.rest_ms / c.dt)
    horizon = steps * c.max_attempts + rest * (c.max_attempts - 1)
    if re < sub or steps < 1 or max(steps, rest) * sub >= 2**31 or horizon * sub + max(re, ri) >= 2**63:
        raise ValueError("Unsupported refractory period or simulation length")
    period = re // sub
    weights = frozen._copy(model.weights, "weights", np.float64, (c.n_input, n))
    delays = frozen._copy(model.delays, "delays", np.int32, (c.n_input, n))
    theta = frozen._copy(model.theta, "theta", np.float64, (n,))
    if (delays < 0).any():
        raise ValueError("Negative delay")
    thresholds = c.threshold_e + theta - c.theta_offset
    slots = min(int(delays.max()) + 1, horizon)
    cfg = frozen._Config(c.n_input, n, sub, re, ri, slots, h,
                         *(getattr(c, name) for name in frozen._PARAMETERS))
    queue = np.empty((slots, n))
    state, history = np.empty((5, n)), np.empty((5, n), np.int64)
    counts, volts = np.empty(n, np.int32), np.empty(n)
    deadlines = np.empty(((steps + period - 1) // period, n), np.int64)
    fn = frozen._load()
    inputs = (ct.byref(cfg), weights.ctypes.data, delays.ctypes.data, thresholds.ctypes.data)
    outputs = tuple(a.ctypes.data for a in (queue, state, history, counts, volts))
    index, units, times, attempts = [0], [], [], []
    for image, row in zip(images, ids, strict=True):
        queue.fill(0.)
        state.fill(0.)
        state[0].fill(c.rest_e)
        state[3].fill(c.rest_i)
        history.fill(0)
        for attempt in range(c.max_attempts):
            key = np.random.SeedSequence([seed, int(row), attempt])
            tape = np.ascontiguousarray(poisson_tape(image, c, seed=key, attempt=attempt))
            if tape.dtype != np.bool_ or tape.shape != (steps, c.n_input):
                raise ValueError("Unexpected Poisson tape")
            start = attempt * (steps + rest)
            counts.fill(0)
            volts.fill(0)
            base = tape.ctypes.data
            for b, t in enumerate(range(0, steps, period)):
                fn(*inputs, base + t * tape.strides[0], start+t, min(period, steps-t), *outputs)
                deadlines[b] = history[0]
            if not np.isfinite(state).all():
                raise FloatingPointError("Nonfinite state")
            if counts.sum() >= c.min_spikes:
                cell, tick = unpack_deadlines(deadlines, sub, period, re, start)
                if (tick >= steps * sub).any() or not np.array_equal(np.bincount(cell, minlength=n), counts):
                    raise ValueError("Event times disagree with frozen counts")
                index.append(index[-1] + len(cell))
                units.append(cell)
                times.append(tick)
                attempts.append(attempt + 1)
                break
            if rest and attempt + 1 < c.max_attempts:
                fn(*inputs, None, start+steps, rest, *outputs)
        else:
            raise RuntimeError(f"Exhausted retry budget for row {row}")
    return dict(indptr=np.array(index), cells=np.concatenate(units), ticks=np.concatenate(times),
                attempts=np.array(attempts))


def counts(events, n):
    """Check the sparse representation and recover ordinary spike counts."""
    index, cells, ticks = (events[k] for k in ("indptr", "cells", "ticks"))
    size = len(events["attempts"])
    if (any(a.dtype.kind != "i" or a.ndim != 1 for a in (index, cells, ticks))
            or len(index) != size + 1 or index[0] != 0 or index[-1] != len(cells)
            or ticks.shape != cells.shape or (np.diff(index) <= 0).any()
            or (cells < 0).any() or (cells >= n).any() or (ticks < 0).any()):
        raise ValueError("Invalid event arrays")
    rows = np.repeat(np.arange(size), np.diff(index))
    if ((np.diff(rows) == 0) & (np.diff(ticks) < 0)).any():
        raise ValueError("Events out of order")
    out = np.zeros((size, n), dtype=np.int32)
    np.add.at(out, (rows, cells), 1)
    return out
