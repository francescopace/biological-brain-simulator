"""Checked ctypes interface to the explicitly built float64 LIF v2 kernel."""

import ctypes as ct
from functools import lru_cache
import hashlib
from pathlib import Path
import platform
import sys

import numpy as np


SOURCE = Path(__file__).with_suffix(".c")


def library_path():
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:20]
    return SOURCE.parent / "__pycache__" / f"lif-{sys.platform}-{platform.machine()}-{digest}.so"


# Field order follows Config and State in lif_native.c.
_PARAMETERS = (
    "tau_e tau_i tau_ge tau_gi rest_e rest_i reset_e reset_i threshold_e threshold_i "
    "reversal_e reversal_ie reversal_ii theta_offset theta_plus theta_tau exc_to_inh "
    "inh_to_exc weight_max trace_pre_tau trace_post1_tau trace_post2_tau eta_pre eta_post"
).split()
_POWER = ("power_eta", "power_target", "power_mu")
_SYNAPSES = ("weights", "last_pre", "pre_trace")
_NEURONS = "theta v_e v_i ge_e gi_e ge_i gi_i last_post last_inh".split()


class _Config(ct.Structure):
    _fields_ = ([(k, ct.c_int64) for k in ("n_input", "n_exc", "substeps", "refractory_e", "refractory_i")]
                + [(k, ct.c_double) for k in ("dt", *_PARAMETERS, *_POWER)])


class _State(ct.Structure):
    _fields_ = [(k, ct.c_void_p) for k in (*_SYNAPSES, *_NEURONS, "release_e", "release_i",
                                          "pending_e", "pending_i")]


@lru_cache(maxsize=1)
def _load():
    try:
        lib = ct.CDLL(str(library_path()))
    except OSError as exc:
        raise RuntimeError("Cannot load LIF kernel. Run python -m examples.build_lif first.") from exc
    arg = ct.c_void_p
    lib.lif_schedule.argtypes = [ct.POINTER(_Config), ct.c_int64, ct.c_int64, arg, arg, ct.c_int64,
                                 arg, arg, arg, arg, arg, arg]
    lib.lif_schedule.restype = ct.c_int64
    lib.lif_advance.argtypes = [ct.POINTER(_Config), ct.POINTER(_State), ct.c_int64, ct.c_int64,
                                arg, arg, ct.c_int, ct.c_int, arg, arg, arg, arg]
    lib.lif_advance.restype = None
    return lib


def _check(array, name, dtype, shape, *, mutable=False):
    if (not isinstance(array, np.ndarray) or array.dtype != dtype or array.shape != shape
            or not array.flags.c_contiguous or not array.flags.aligned
            or (mutable and not array.flags.writeable)):
        raise ValueError(f"Native LIF requires a contiguous aligned {dtype} {name} with shape {shape}")


def _parameters(network, length):
    c = network.config
    c.validate()
    if c.dynamics_version != 2 or c.learning_rule not in ("triplet", "power_law"):
        raise ValueError("Native LIF requires v2 triplet or power-law dynamics")
    step = network.step_count
    dt = c.dt / c.integration_substeps
    refractory = round(c.refractory_e / dt), round(c.refractory_i / dt)
    if (type(step) is not int or step < 0 or length * c.integration_substeps >= 2**31 or
            (step + length) * c.integration_substeps + max(*refractory, 2**31) >= 2**63):
        raise ValueError("Native LIF step count out of range")
    power = c.learning_rule == "power_law"
    config = _Config(c.n_input, c.n_exc, c.integration_substeps, *refractory, dt,
                     *(getattr(c, name) for name in _PARAMETERS),
                     *(getattr(c, name) if power else 0. for name in _POWER))
    state = _State()
    spans = []
    for name, _ in _State._fields_:
        if name == "pre_trace" and not power:
            continue
        a = getattr(network, name)
        dtype = np.int64 if name.startswith("release") else np.bool_ if name.startswith("pending") else np.float64
        shape = (c.n_input, c.n_exc) if name in _SYNAPSES else (c.n_exc,)
        _check(a, name, dtype, shape, mutable=True)
        setattr(state, name, a.ctypes.data)
        spans.append((a.ctypes.data, a.ctypes.data + a.nbytes))
    spans.sort()
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        raise ValueError("Native LIF requires independent state arrays")
    return config, state


def _schedule(lib, config, network, tape):
    times, ids, delays = network.pending_times, network.pending_synapses, network.delays
    _check(times, "pending_times", np.int64, (times.size,))
    _check(ids, "pending_synapses", np.int64, (times.size,))
    _check(delays, "delays", np.int32, (config.n_input, config.n_exc))
    if (np.any(delays < 0) or np.any(times < network.step_count) or
            np.any(ids < 0) or np.any(ids >= delays.size)):
        raise ValueError("Invalid delay or pending arrival in native LIF")
    size = times.size + np.count_nonzero(tape) * config.n_exc
    bounds = np.zeros(len(tape) + 1, np.int64)
    events, future, future_ids = (np.empty(size, np.int64) for _ in range(3))
    count = lib.lif_schedule(ct.byref(config), network.step_count, len(tape), tape.ctypes.data,
                             delays.ctypes.data, times.size, times.ctypes.data, ids.ctypes.data,
                             bounds.ctypes.data, events.ctypes.data, future.ctypes.data, future_ids.ctypes.data)
    network.pending_times = future[:count].copy()
    network.pending_synapses = future_ids[:count].copy()
    return events, bounds


def advance(network, tape, *, learn=False, adapt=False):
    """Advance the same v2 grid in native code. No compiler or implicit fallback."""
    # Keep the allocation count identical to the data in both sorting passes
    # even if the caller reuses the input buffer while the GIL is released.
    tape = np.array(tape, copy=True, order="C")
    c = network.config
    if tape.ndim != 2 or tape.shape[1] != c.n_input or tape.dtype != bool or not len(tape):
        raise ValueError("Expected nonempty boolean timestep-by-input spike tape")
    config, state = _parameters(network, len(tape))
    lib = _load()
    counts_e, counts_i = np.zeros(c.n_exc, np.int32), np.zeros(c.n_exc, np.int32)
    voltages, inputs = np.zeros(c.n_exc), np.zeros(c.n_exc)
    events, bounds = _schedule(lib, config, network, tape)
    lib.lif_advance(ct.byref(config), ct.byref(state), network.step_count, len(tape),
                    bounds.ctypes.data, events.ctypes.data, int(learn), int(adapt),
                    counts_e.ctypes.data, counts_i.ctypes.data, voltages.ctypes.data, inputs.ctypes.data)
    network.step_count += len(tape)
    if not np.isfinite(network.v_e).all() or not np.isfinite(network.weights).all():
        raise FloatingPointError("Nonfinite reference state")
    return counts_e, counts_i, voltages / (len(tape) * c.integration_substeps)
