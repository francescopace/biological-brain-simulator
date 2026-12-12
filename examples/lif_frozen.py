"""Build via python -m examples.lif_frozen. Exact frozen LIF v2 inference only."""

import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np

from examples import mnist_paper_reference as reference


SOURCE = Path(__file__).with_suffix(".c")


def library_path():
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:20]
    return SOURCE.parent / "__pycache__" / f"lif-frozen-{sys.platform}-{platform.machine()}-{digest}.so"


def build():
    if sys.platform not in ("darwin", "linux"):
        raise RuntimeError("The optional frozen LIF build supports macOS and Linux")
    target = library_path()
    target.parent.mkdir(exist_ok=True)
    shared = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        subprocess.run(["cc", "-std=c11", "-O3", "-fPIC", shared,
                        "-fno-fast-math", "-ffp-contract=off", str(SOURCE),
                        "-lm", "-o", str(staged)], check=True)
        os.replace(staged, target)
    return target


# Layout matches Config in lif_frozen.c. The v2 integration step h differs
# from the outer time unit used for Poisson draws and input delays.
_PARAMETERS = (
    "tau_e tau_i tau_ge tau_gi rest_e rest_i reset_e reset_i threshold_i "
    "reversal_e reversal_ie exc_to_inh inh_to_exc"
).split()


class _Config(ct.Structure):
    _fields_ = ([(k, ct.c_int64) for k in ("n_input", "n_exc", "substeps", "refractory_e",
                                         "refractory_i", "slots")]
                + [(k, ct.c_double) for k in ("h", *_PARAMETERS)])


@lru_cache(maxsize=1)
def _load():
    try:
        fn = ct.CDLL(str(library_path())).lif_frozen
    except (OSError, AttributeError) as exc:
        raise RuntimeError("Cannot load frozen LIF kernel. Run python -m examples.lif_frozen first.") from exc
    fn.argtypes = [ct.POINTER(_Config), *([ct.c_void_p] * 4), ct.c_int64, ct.c_int64,
                   *([ct.c_void_p] * 5)]
    fn.restype = None
    return fn


def _copy(value, name, dtype, shape):
    if not isinstance(value, np.ndarray) or value.dtype != dtype or value.shape != shape:
        raise ValueError(f"Expected {name} with dtype {dtype} and shape {shape}")
    array = np.array(value, copy=True, order="C")
    if not np.isfinite(array).all():
        raise ValueError(f"Nonfinite {name} in frozen LIF model")
    return array


def frozen_responses(network, images, row_ids, *, seed):
    """Match reference.frozen_responses with local electrical state and no traces."""
    if len(images) != len(row_ids):
        raise ValueError("Image and row-ID counts differ")
    c = network.config
    c.validate()
    if c.dynamics_version != 2:
        raise ValueError("Frozen LIF acceleration requires v2 dynamics")
    n = c.n_exc
    weights = _copy(network.weights, "weights", np.float64, (c.n_input, n))
    delays = _copy(network.delays, "delays", np.int32, (c.n_input, n))
    theta = _copy(network.theta, "theta", np.float64, (n,))
    if np.any(delays < 0):
        raise ValueError("Expected nonnegative delays")
    thresholds = c.threshold_e + theta - c.theta_offset
    steps, rest = round(c.presentation_ms / c.dt), round(c.rest_ms / c.dt)
    horizon = steps * c.max_attempts + rest * (c.max_attempts - 1)
    h = c.dt / c.integration_substeps
    refractory = round(c.refractory_e / h), round(c.refractory_i / h)
    if (steps < 1 or max(steps, rest) * c.integration_substeps >= 2**31
            or horizon * c.integration_substeps + max(refractory) >= 2**63):
        raise ValueError("Frozen LIF timing out of range")
    slots = min(int(delays.max()) + 1, horizon)
    cfg = _Config(c.n_input, n, c.integration_substeps, *refractory, slots, h,
                  *(getattr(c, name) for name in _PARAMETERS))
    fn = _load()
    queue = np.empty((slots, n))
    # v_e, ge_e, gi_e, v_i, ge_i and the two release ticks, pending I,
    # seen I and active I indices. One allocation for the entire batch.
    state, history = np.empty((5, n)), np.empty((5, n), np.int64)
    counts, voltage = np.empty(n, np.int32), np.empty(n)

    def advance(tape, start, length):
        counts.fill(0)
        voltage.fill(0.)
        fn(ct.byref(cfg), weights.ctypes.data, delays.ctypes.data, thresholds.ctypes.data,
           tape.ctypes.data if tape is not None else None, start, length, queue.ctypes.data,
           state.ctypes.data, history.ctypes.data, counts.ctypes.data, voltage.ctypes.data)
        if not np.isfinite(state).all():
            raise FloatingPointError("Nonfinite frozen LIF state")

    spikes, volts, attempts = [], [], []
    for image, row in zip(images, row_ids):
        queue.fill(0.)
        state.fill(0.)
        state[0].fill(c.rest_e)
        state[3].fill(c.rest_i)
        history.fill(0)
        for attempt in range(c.max_attempts):
            key = np.random.SeedSequence([seed, int(row), attempt])
            tape = reference.poisson_tape(image, c, seed=key, attempt=attempt)
            if tape.dtype != np.bool_ or tape.shape != (steps, c.n_input):
                raise ValueError("Invalid frozen LIF spike tape")
            start = attempt * (steps + rest)
            advance(np.ascontiguousarray(tape), start, steps)
            if counts.sum() >= c.min_spikes:
                spikes.append(counts.copy())
                volts.append(voltage / (steps * c.integration_substeps))
                attempts.append(attempt + 1)
                break
            if rest and attempt + 1 < c.max_attempts:
                advance(None, start + steps, rest)
        else:
            raise RuntimeError(f"Input row {row} exhausted the frozen retry budget")
    return np.asarray(spikes), np.asarray(volts), np.asarray(attempts)


if __name__ == "__main__":
    print(f"Built {build()}")
