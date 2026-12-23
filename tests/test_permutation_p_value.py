"""One-sample permutation p-values, ``p_value(method="bootstrap")``."""

from itertools import permutations
from unittest import mock

import pytest
import torch

from torchsurv.metrics._permutation import _permutation_p_value
from torchsurv.metrics.auc import Auc
from torchsurv.metrics.brier_score import BrierScore
from torchsurv.metrics.cindex import ConcordanceIndex

METRICS = [Auc, ConcordanceIndex, BrierScore]
ALTERNATIVES = ["less", "greater", "two_sided"]
DTYPES = [torch.bfloat16, torch.float16, torch.float32, torch.float64]


def _evaluate(metric, risk, weight=None):
    """Evaluate a metric on events at times 1, 2, ... in the dtype of the risk, at time 2 if time-dependent."""
    time = torch.arange(1, len(risk) + 1).to(risk.dtype)
    event = torch.ones(len(risk), dtype=torch.bool)
    if isinstance(metric, ConcordanceIndex):
        return metric(risk, event, time, weight=weight)
    kwargs = {"new_time": time[1:2], "weight": weight, "weight_new_time": None if weight is None else weight[:1]}
    if isinstance(metric, BrierScore):
        return metric(1 - risk.unsqueeze(1), event, time, **kwargs)
    return metric(risk, event, time, **kwargs)


def _exact(metric_type, risk, scale):
    """Integer that orders the draws like the unweighted metric does if the risk is ``risk / scale``."""
    if metric_type is Auc:
        return (risk[:2, None] > risk[2:]).sum()
    if metric_type is ConcordanceIndex:
        return (risk[:, None] > risk).triu().sum()
    return ((scale - risk[:2]) ** 2).sum() + (risk[2:] ** 2).sum()


def _p_value(metric, orders, alternative):
    """p-value for given draws."""
    with mock.patch("torch.randperm", side_effect=orders):
        return metric.p_value(method="bootstrap", alternative=alternative, n_bootstraps=len(orders))


def _p_value_over_all_orders(metric, n, alternative):
    """Exact p-value: draw each order of the n subjects once, except the observed one."""
    _, *others = [torch.tensor(order) for order in permutations(range(n))]
    return _p_value(metric, others, alternative)


@pytest.mark.parametrize("metric_type", METRICS)
@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_constant_prediction_has_p_value_one(metric_type, alternative):
    """Every permutation ties with the observed statistic."""
    metric = metric_type()
    observed = _evaluate(metric, torch.full((4,), 0.5))
    p_value = metric.p_value(method="bootstrap", alternative=alternative, n_bootstraps=9)
    torch.testing.assert_close(p_value, torch.ones_like(observed))


@pytest.mark.parametrize("metric_type", METRICS)
@pytest.mark.parametrize("perfect", [True, False])
@pytest.mark.parametrize("dtype", DTYPES)
def test_exact_p_value_over_all_permutations(metric_type, perfect, dtype):
    """Drawing each of the 23 other orders of four subjects once gives the exact p-value.

    The two subjects with the higher risk fail first (or last). 4 of the 24 orders keep
    them in place, so the p-value is 1/6 in that tail and 1 in the other.
    """
    risk = torch.tensor([0.75, 0.75, 0.25, 0.25], dtype=dtype)
    metric = metric_type()
    observed = _evaluate(metric, risk if perfect else risk.flip(0))
    out_dtype = torch.promote_types(dtype, torch.float32)

    # a good prediction has a high AUC and concordance index, but a low Brier score
    upper = perfect != (metric_type is BrierScore)
    expected = {"less": 1.0 if upper else 1 / 6, "greater": 1 / 6 if upper else 1.0, "two_sided": 1 / 3}

    for alternative in ALTERNATIVES:
        p_value = _p_value_over_all_orders(metric, 4, alternative)
        torch.testing.assert_close(p_value, torch.full_like(observed, expected[alternative], dtype=out_dtype))


@pytest.mark.parametrize(
    "alternative, expected",
    [
        ("less", [1.0, 0.5, 0.25]),
        ("greater", [0.375, 0.75, 1.0]),
        ("two_sided", [0.75, 1.0, 0.5]),
    ],
)
def test_two_sided_doubles_the_smaller_tail(alternative, expected):
    """The smaller tail is found from the draws, not from the side of 0.5 of the statistic."""
    observed = torch.tensor([0.4, 0.5, 0.6])
    null = torch.tensor(
        [
            [0.4, 0.1, 0.6],
            [0.4, 0.4, 0.7],
            [0.3, 0.5, 0.7],
            [0.2, 0.6, 0.8],
            [0.1, 0.7, 0.8],
            [0.1, 0.8, 0.9],
            [0.1, 0.9, 0.9],
        ]
    )
    torch.testing.assert_close(_permutation_p_value(observed, null, alternative, tol=0.0), torch.tensor(expected))


@pytest.mark.parametrize("metric_type", METRICS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("order, weight", [((3, 1, 4, 2, 0), None), ((3, 1, 4, 2, 0), 2.9), ((4, 1, 2, 3, 0), None)])
def test_rounding_does_not_break_ties(metric_type, dtype, order, weight):
    """Orders with the same exact statistic tie, although the computed values can differ by rounding.

    With float64 times, the AUC is a float64 number, but it is computed in float32.
    """
    draws = torch.stack([_exact(metric_type, torch.tensor(risk), 8) for risk in permutations(order)])

    metric = metric_type()
    weight = None if weight is None else torch.full((5,), weight, dtype=dtype)
    _evaluate(metric, torch.tensor(order, dtype=dtype) / 8, weight)
    expected = {"less": (draws <= draws[0]).double().mean(), "greater": (draws >= draws[0]).double().mean()}
    for alternative, p_value in expected.items():
        result = _p_value_over_all_orders(metric, 5, alternative).double().squeeze()
        torch.testing.assert_close(result, p_value, rtol=1e-6, atol=0.0)


@pytest.mark.parametrize(
    "metric_type, risk, weight, expected",
    [
        # the second case has almost no weight: the best 1/10 of the orders is just better than the next
        (Auc, [0.5, 0.4, 0.3, 0.2, 0.1], [1.0, 1e-5, 1.0, 1.0, 1.0], 1 / 10),
        (ConcordanceIndex, [0.5, 0.4, 0.3, 0.2, 0.1], [1.0, 5e-3, 1.0, 1.0, 1.0], 1 / 120),
        (BrierScore, [0.500005, 0.500005, 0.5, 0.5, 0.5], None, 1 / 10),
    ],
)
def test_distinct_draws_are_not_ties(metric_type, risk, weight, expected):
    """Draws that are less extreme by a small amount, but by more than rounding, are not counted."""
    metric = metric_type()
    _evaluate(metric, torch.tensor(risk), None if weight is None else torch.tensor(weight))
    p_value = _p_value_over_all_orders(metric, 5, "less" if metric_type is BrierScore else "greater")
    torch.testing.assert_close(p_value.squeeze(), torch.tensor(expected))


def test_one_pair_is_not_a_tie():
    """Without weights the concordance index comes from exact numbers of pairs, also with many subjects."""
    cindex = ConcordanceIndex()
    _evaluate(cindex, torch.arange(600.0, 0.0, -1.0))
    swap = torch.arange(600)
    swap[:2] = torch.tensor([1, 0])
    torch.testing.assert_close(_p_value(cindex, [swap], "greater"), torch.tensor(0.5))


@pytest.mark.parametrize("n", [16, 50])
def test_rounding_error_covers_large_numbers_of_pairs(n):
    """The dtype holds the numbers of pairs of 4096 subjects in float32, but of 16 in bfloat16, used here to save time."""
    risk = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    cindex = ConcordanceIndex()
    computed = _evaluate(cindex, risk.to(torch.bfloat16)).double()
    exact = _exact(ConcordanceIndex, risk, 1) / (n * (n - 1) / 2)
    assert abs(computed / exact - 1) <= cindex._rounding_error()


@pytest.mark.parametrize("metric_type", METRICS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_random_draws_are_counted_exactly(metric_type, dtype):
    """Half precision cannot tell many of these draws apart: they are evaluated in single precision."""
    generator = torch.Generator().manual_seed(0)
    risk, *orders = [torch.randperm(60, generator=generator) for _ in range(100)]
    metric = metric_type()
    _evaluate(metric, risk.to(dtype) / 64)
    observed = _exact(metric_type, risk, 64)
    draws = torch.stack([_exact(metric_type, risk[order], 64) for order in orders])
    for alternative, count in {"less": (draws <= observed).sum(), "greater": (draws >= observed).sum()}.items():
        p_value = _p_value(metric, orders, alternative).double().squeeze()
        torch.testing.assert_close(p_value, (1 + count).double() / 100, rtol=1e-6, atol=0.0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_many_draws_in_half_precision(dtype, alternative):
    """65537 is larger than the largest float16."""
    observed = torch.tensor(0.5, dtype=dtype)
    p_value = _permutation_p_value(observed, observed.expand(65536), alternative, tol=0.0)
    torch.testing.assert_close(p_value, torch.tensor(1.0))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_p_value_is_not_rounded_to_half_precision(dtype):
    """The nearest bfloat16 number to 0.802 is 0.80078125."""
    null = torch.tensor([0.75] * 801 + [0.25] * 198, dtype=dtype)
    p_value = _permutation_p_value(torch.tensor(0.5, dtype=dtype), null, "greater", tol=0.0)
    torch.testing.assert_close(p_value, torch.tensor(0.802))


@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_integer_evaluation_time(alternative):
    """The AUC takes the dtype of ``new_time``, the p-value stays a floating-point number."""
    auc = Auc()
    event = torch.ones(4, dtype=torch.bool)
    auc(torch.zeros(4), event, torch.tensor([1.0, 2.0, 3.0, 4.0]), new_time=torch.tensor([1]))
    p_value = auc.p_value(method="bootstrap", alternative=alternative, n_bootstraps=9)
    torch.testing.assert_close(p_value, torch.ones(1))


@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_undefined_statistic_has_no_p_value(alternative):
    """No pair is comparable when ``tmax`` precedes all events."""
    cindex = ConcordanceIndex()
    event = torch.tensor([False, True, True, True])
    time = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert torch.isnan(cindex(torch.rand(4), event, time, tmax=torch.tensor(1.0)))
    assert torch.isnan(cindex.p_value(method="bootstrap", alternative=alternative, n_bootstraps=9))


@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_undefined_draw_has_no_p_value(alternative):
    """An undefined draw is not counted as less extreme."""
    observed = torch.tensor([0.5, 0.5])
    null = torch.tensor([[float("nan"), 0.5], [0.5, 0.5]])
    p_value = _permutation_p_value(observed, null, alternative, tol=0.0)
    assert torch.isnan(p_value[0])
    assert p_value[1] == 1.0
