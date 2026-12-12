"""Optional CPU kernel. Build once via python -m examples.build_heun for parity tests."""

from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from src import heun_native, integration


@pytest.fixture(scope="module")
def kernel():
    if not heun_native.library_path().is_file():
        pytest.skip("Optional native kernel not built")
    implementation = heun_native.load_kernel()
    assert implementation is not None
    return implementation


def _compare(kernel, inputs, dt=1., max_step=.1):
    before = [x.numpy().tobytes() for x in inputs]
    with patch.object(integration, "CPU_HEUN_ENABLED", False):
        torch_result = integration.integrate(*inputs, dt, max_step=max_step)
    with patch.object(integration, "_NATIVE_HEUN", None):
        numpy_result = integration.integrate(*inputs, dt, max_step=max_step)
    tracked = Mock(wraps=kernel)
    with patch.object(integration, "_NATIVE_HEUN", tracked):
        result = integration.integrate(*inputs, dt, max_step=max_step)
    tracked.assert_called_once()
    for actual, expected, reference in zip(result, numpy_result, torch_result):
        assert actual.dtype == expected.dtype == reference.dtype
        assert actual.shape == expected.shape == reference.shape
        assert actual.numpy().tobytes() == expected.numpy().tobytes() == reference.numpy().tobytes()
        assert all(actual.data_ptr() != x.data_ptr() for x in inputs)
    assert before == [x.numpy().tobytes() for x in inputs]


@pytest.mark.parametrize("shape", [(1,), (17,), (784,), (20, 40)])
@pytest.mark.parametrize("dt, cap", [(.031, .1), (.75, .1), (1., .05), (2.3, .1)])
def test_native_matches_numpy_and_torch(kernel, shape, dt, cap):
    rng = torch.Generator().manual_seed(587)
    def draw(scale, offset):
        return torch.rand(shape, generator=rng) * scale + offset
    inputs = (draw(280, -240), draw(50, -30), draw(20000, -10000),
              draw(.12, 0), draw(.3, 0))
    _compare(kernel, inputs, dt, cap)


@pytest.mark.parametrize("voltage,current", [(30., -1000.), (35., 1e6), (-65., 1e6),
                                             (-65., -10000.), (-65., 0.)])
def test_initial_and_interpolated_crossings_and_inhibition(kernel, voltage, current):
    inputs = tuple(torch.full((17,), value) for value in (voltage, -13., current, .02, .2))
    _compare(kernel, inputs)


def test_native_handles_shared_input_storage(kernel):
    v = torch.linspace(-100., 31., steps=135)
    zeros = torch.zeros_like(v)
    _compare(kernel, (v, v, zeros, zeros, zeros))


def test_optional_kernel_falls_back_without_loading_or_building(tmp_path):
    with pytest.warns(RuntimeWarning, match="Using NumPy"):
        assert heun_native.load_kernel(tmp_path / "missing.so") is None
    assert not list(tmp_path.iterdir())


def test_unsupported_layouts_and_types_do_not_call_native():
    inputs = tuple(torch.full((6,), x) for x in (-65., -13., 10., .02, .2))
    unaligned = np.ndarray((6,), dtype=np.float32, buffer=bytearray(25), offset=1)
    forbidden = Mock(side_effect=AssertionError("unsupported native call"))
    with patch.object(integration, "_NATIVE_HEUN", forbidden):
        for tensors in (tuple(x.double() for x in inputs), tuple(x[::2] for x in inputs),
                        tuple(x[0] for x in inputs), tuple(x[:0] for x in inputs),
                        (torch.from_numpy(unaligned), *inputs[1:]),
                        (inputs[0].clone().requires_grad_(), *inputs[1:]),
                        (inputs[0].double(), *inputs[1:])):
            integration.integrate(*tensors, 1.)
        integration.integrate(*inputs, np.float64(1.))
        integration.integrate(*inputs, 1., method="legacy_euler")
        with pytest.raises(ValueError, match="Non-finite"):
            integration.integrate(torch.full_like(inputs[0], float("nan")), *inputs[1:], 1.)
    forbidden.assert_not_called()
