"""Integer evaluation times (e.g. days) must give the same AUC and inference as float ones."""

import pytest
import torch

from torchsurv.metrics.auc import Auc
from torchsurv.stats.ipcw import get_ipcw

INTEGER_DTYPES = [torch.uint8, torch.int32, torch.int64]


@pytest.fixture
def data():
    generator = torch.Generator().manual_seed(0)
    n = 40
    time = torch.randint(1, 30, (n,), generator=generator)
    event = torch.rand(n, generator=generator) < 0.7
    noise = torch.randn((2, n), generator=generator)
    return noise[0] - time / 15, noise[1] - time / 30, event, time


def _two_aucs(data, dtype, grid, auc_type="cumulative", ipcw=False):
    """Two fitted metrics, with the integer times of one kind of grid stored in ``dtype``."""
    estimate1, estimate2, event, time = data
    kwargs = {"auc_type": auc_type}
    # a new_time at which an event occurs, so that the incident AUC is defined
    new_time = torch.unique(time[event])[[2, 5, 9]]
    if ipcw:
        kwargs["weight"] = get_ipcw(event, time.float())
    if grid == "new_time":
        time = time.float()
        kwargs["new_time"] = new_time.to(dtype)
        if ipcw:
            kwargs["weight_new_time"] = get_ipcw(event, time, new_time.float())
    else:
        time = time.to(dtype)
    auc1, auc2 = Auc(), Auc()
    auc1(estimate1, event, time, **kwargs)
    auc2(estimate2, event, time, **kwargs)
    return auc1, auc2


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
@pytest.mark.parametrize("auc_type", ["cumulative", "incident"])
def test_uninformative_estimate_has_auc_one_half(auc_type, dtype):
    estimate, event, time = torch.zeros(4), torch.ones(4, dtype=torch.bool), torch.arange(1, 5)
    half = torch.tensor([0.5, 0.5, 0.5])

    inferred = Auc()(estimate, event, time.to(dtype), auc_type=auc_type)
    torch.testing.assert_close(inferred, half)

    explicit = Auc()(estimate, event, time.float(), auc_type=auc_type, new_time=time[:3].to(dtype))
    torch.testing.assert_close(explicit, half)

    scalar = Auc()(estimate, event, time.float(), auc_type=auc_type, new_time=torch.tensor(2, dtype=dtype))
    torch.testing.assert_close(scalar, half[:1])


def test_auc_counted_by_hand():
    """At time 1 the case outranks 1 of 3 controls; at time 2 the two cases win 2 of 4 pairs."""
    estimate, event, time = torch.tensor([2.0, 3.0, 1.0, 4.0]), torch.ones(4, dtype=torch.bool), torch.arange(1, 5)
    result = Auc()(estimate, event, time, new_time=torch.tensor([1, 2]))
    torch.testing.assert_close(result, torch.tensor([1 / 3, 1 / 2]))


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
@pytest.mark.parametrize("ipcw", [False, True])
@pytest.mark.parametrize("auc_type", ["cumulative", "incident"])
@pytest.mark.parametrize("grid", ["new_time", "inferred"])
def test_integer_and_float_times_agree(data, grid, auc_type, ipcw, dtype):
    auc1, auc2 = _two_aucs(data, dtype, grid, auc_type, ipcw)
    expected1, expected2 = _two_aucs(data, torch.float32, grid, auc_type, ipcw)

    assert torch.any(expected1._auc_se() > 0)
    torch.testing.assert_close(auc1.auc, expected1.auc)
    torch.testing.assert_close(auc1._auc_se(), expected1._auc_se())
    torch.testing.assert_close(auc1.confidence_interval(), expected1.confidence_interval())
    torch.testing.assert_close(auc1.p_value(), expected1.p_value())
    # incident AUC at the last inferred time: the only case ranks below every control in both metrics, so the
    # statistic is 0 / 0
    torch.testing.assert_close(auc1.compare(auc2), expected1.compare(expected2), equal_nan=True)
    torch.testing.assert_close(auc1.integral(), expected1.integral())


@pytest.mark.parametrize("grid", ["new_time", "inferred"])
def test_integer_and_float_times_agree_in_bootstrap(data, grid):
    results = []
    for dtype in (torch.int64, torch.float32):
        auc1, auc2 = _two_aucs(data, dtype, grid)
        torch.manual_seed(0)
        results.append(
            (
                auc1.confidence_interval(method="bootstrap", n_bootstraps=20),
                auc1.p_value(method="bootstrap", n_bootstraps=20),
                auc1.compare(auc2, method="bootstrap", n_bootstraps=20),
            )
        )
    for result, expected in zip(*results):
        torch.testing.assert_close(result, expected)


def test_integer_new_time_is_not_rounded():
    """2**24 + 1 is not a float32 number: the cutoff of the integral must still tell it from 2**24."""
    k = 2**24
    estimate, event = torch.tensor([3.0, 4.0, 2.0, 1.0]), torch.ones(4, dtype=torch.bool)
    auc = Auc()
    # at time k + 1 the only case outranks 2 of 3 controls
    auc(estimate, event, torch.tensor([k, k + 2, k + 4, k + 6]), new_time=torch.tensor([k + 1, k + 4]))

    assert auc.new_time.tolist() == [k + 1, k + 4]
    assert auc.integral(tmax=k) == 0
    torch.testing.assert_close(auc.integral(tmax=k + 1), torch.tensor(2 / 3))


@pytest.mark.parametrize("grid", ["new_time", "inferred"])
def test_default_weights_are_floating_point(data, grid):
    auc1, _ = _two_aucs(data, torch.int64, grid)
    assert auc1.weight.dtype == auc1.weight_new_time.dtype == torch.float32


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_floating_point_new_time_keeps_its_dtype(data, dtype):
    auc1, _ = _two_aucs(data, dtype, "new_time")
    assert auc1.auc.dtype == auc1._auc_se().dtype == auc1.new_time.dtype == dtype
