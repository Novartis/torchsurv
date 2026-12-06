import numpy as np
import pytest
import torch
from scipy.stats import weibull_min

from torchsurv.loss.weibull import survival_function_weibull


@pytest.fixture(autouse=True)
def distribution_validation():
    previous = torch.distributions.Distribution._validate_args
    torch.distributions.Distribution.set_default_validate_args(True)
    yield
    torch.distributions.Distribution.set_default_validate_args(previous)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("time_shape", ["scalar", "grid"])
def test_survival_and_gradients_at_fixed_time(dtype, shape, time_shape):
    scale, t = 2.0, 14.0
    params = torch.tensor([[np.log(scale), np.log(shape)]], dtype=dtype, requires_grad=True)
    time = torch.tensor(t if time_shape == "scalar" else [t], dtype=dtype, requires_grad=True)
    actual = survival_function_weibull(params, time)
    expected = weibull_min.sf(t, c=shape, scale=scale)
    expected_shape = (1,) if time_shape == "scalar" else (1, 1)
    torch.testing.assert_close(actual, torch.full(expected_shape, expected, dtype=dtype), rtol=2e-5, atol=0)

    # Differentiate S=exp(-z) with z=(t/scale)**shape at the same fixed t.
    z = (t / scale) ** shape
    grad_params, grad_time = torch.autograd.grad(actual.sum(), (params, time))
    torch.testing.assert_close(
        grad_params,
        torch.tensor([[expected * z * shape, -expected * z * shape * np.log(t / scale)]], dtype=dtype),
        rtol=3e-5,
        atol=0,
    )
    torch.testing.assert_close(grad_time, torch.full_like(time, -shape * z * expected / t), rtol=3e-5, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_conditional_tail_survival_remains_finite(dtype):
    # S(t2)/S(t1) is the probability of reaching t2 given survival to t1.
    # Both probabilities round to zero with 1 - CDF, even in float64.
    params = torch.zeros((1, 2), dtype=dtype)
    times = torch.tensor([40.0, 42.0], dtype=dtype)
    log_survival = survival_function_weibull(params, times)[0].log()
    torch.testing.assert_close(log_survival[1] - log_survival[0], torch.tensor(-2.0, dtype=dtype))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_exponential_missing_shape_and_grid(dtype):
    params = torch.tensor([[0.0], [np.log(2)]], dtype=dtype)
    times = torch.tensor([0.01, 1, 10, 20, 40], dtype=dtype)
    expected = torch.tensor(weibull_min.sf(times.numpy()[None, :], c=1, scale=[[1], [2]]), dtype=dtype)
    torch.testing.assert_close(survival_function_weibull(params, times), expected, rtol=1e-5, atol=0)


@pytest.mark.parametrize("time", [-1.0, float("nan")])
def test_survival_preserves_invalid_time_validation(time):
    with pytest.raises(ValueError):
        survival_function_weibull(torch.zeros((1, 2)), torch.tensor([time]))


@pytest.mark.parametrize("params", [[[float("-inf"), 0.0]], [[0.0, float("-inf")]], [[float("nan"), 0.0]]])
def test_survival_preserves_invalid_parameter_validation(params):
    with pytest.raises(ValueError):
        survival_function_weibull(torch.tensor(params), torch.tensor([1.0]))


def test_survival_gradcheck():
    params = torch.tensor([[0.2, -0.3], [-0.4, 0.1]], dtype=torch.float64, requires_grad=True)
    times = torch.tensor([0.2, 1.0, 3.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(survival_function_weibull, (params, times))
    assert torch.autograd.gradgradcheck(survival_function_weibull, (params, times))


def test_survival_zero_and_infinity():
    params = torch.zeros((1, 2))
    times = torch.tensor([0.0, float("inf")])
    torch.testing.assert_close(survival_function_weibull(params, times), torch.tensor([[1.0, 0.0]]))


# The legacy CDF is used below only to preserve behaviour for degenerate inputs,
# not as a numerical reference for valid tail probabilities.
@pytest.mark.parametrize("dtype, log_shape", [(torch.float32, 100.0), (torch.float64, 1000.0)])
@pytest.mark.parametrize("validate", [True, False])
def test_survival_preserves_overflowed_shape(dtype, log_shape, validate):
    old_validate = torch.distributions.Distribution._validate_args
    try:
        torch.distributions.Distribution.set_default_validate_args(validate)
        params = torch.tensor([[0.0, log_shape], [1.0, log_shape]], dtype=dtype)
        times = torch.tensor(1.0, dtype=dtype)
        expected = 1 - torch.distributions.Weibull(params[:, 0].exp(), params[:, 1].exp()).cdf(times)
        torch.testing.assert_close(survival_function_weibull(params, times), expected)
    finally:
        torch.distributions.Distribution.set_default_validate_args(old_validate)


def test_survival_preserves_nan_shape_without_validation():
    torch.distributions.Distribution.set_default_validate_args(False)
    params = torch.tensor([[0.0, float("nan")]], dtype=torch.float64)
    times = torch.tensor(1.0, dtype=torch.float64)
    expected = 1 - torch.distributions.Weibull(params[:, 0].exp(), params[:, 1].exp()).cdf(times)
    torch.testing.assert_close(survival_function_weibull(params, times), expected)


def test_survival_preserves_zero_scale_without_validation():
    torch.distributions.Distribution.set_default_validate_args(False)
    params = torch.tensor([[float("-inf"), 0.0]], dtype=torch.float64)
    times = torch.tensor(1.0, dtype=torch.float64)
    expected = 1 - torch.distributions.Weibull(params[:, 0].exp(), params[:, 1].exp()).cdf(times)
    torch.testing.assert_close(survival_function_weibull(params, times), expected)
