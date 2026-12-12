"""Load the optional prebuilt CPU Heun kernel. Never invoke a compiler on import."""

import ctypes
import hashlib
import platform
from pathlib import Path
import sys
import warnings

import numpy as np


SOURCE = Path(__file__).with_suffix(".c")


def library_path():
    # A previous build must not survive a change in kernel code or ABI.
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:20]
    return SOURCE.parent / "__pycache__" / f"heun-{sys.platform}-{platform.machine()}-{digest}.so"


def load_kernel(path=None):
    try:
        library = ctypes.CDLL(str(library_path() if path is None else path))
        kernel = library.brain_heun_f32
    except (OSError, AttributeError) as error:
        warnings.warn(f"Native Heun unavailable ({error}). Using NumPy. "
                      "Build with python -m examples.build_heun.", RuntimeWarning, stacklevel=2)
        return None
    kernel.argtypes = [ctypes.c_void_p] * 8 + [
        ctypes.c_size_t, ctypes.c_int, ctypes.c_float, ctypes.c_float,
    ]
    kernel.restype = None
    return kernel


def native_step(kernel, arrays, steps, h):
    """Return None for unsupported layouts, preserving the existing CPU fallback."""
    v, u, current, a, b = arrays
    # NumPy scalar timesteps can promote intermediate results to float64.
    if type(h) is not float or not all(
        x.dtype == np.float32 and x.shape == v.shape and x.flags.c_contiguous
        and x.flags.aligned for x in arrays
    ):
        return None
    outputs = np.empty_like(v), np.empty_like(u), np.empty_like(v, dtype=np.bool_)
    # Inputs and outputs stay alive for the entire call. Cast h/2 independently,
    # just as in the two NumPy scalar multiplications.
    kernel(*(x.ctypes.data for x in (*arrays, *outputs)), v.size, steps, h, 0.5 * h)
    return outputs
