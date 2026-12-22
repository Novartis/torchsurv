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


def _evaluate(metric, risk):
    """Evaluate a metric on four events at times 1 to 4, at time 2 if time-dependent."""
    time = torch.tensor([1.0, 2.0, 3.0, 4.0])
    event = torch.ones(4, dtype=torch.bool)
    if isinstance(metric, ConcordanceIndex):
        return metric(risk, event, time)
    if isinstance(metric, BrierScore):
        return metric(1 - risk.unsqueeze(1), event, time, new_time=torch.tensor([2.0]))
    return metric(risk, event, time, new_time=torch.tensor([2.0]))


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
def test_exact_p_value_over_all_permutations(metric_type, perfect):
    """Drawing each of the 23 other orders of four subjects once gives the exact p-value.

    The two subjects with the higher risk fail first (or last). 4 of the 24 orders keep
    them in place, so the p-value is 1/6 in that tail and 1 in the other.
    """
    risk = torch.tensor([0.75, 0.75, 0.25, 0.25])
    metric = metric_type()
    observed = _evaluate(metric, risk if perfect else risk.flip(0))

    # a good prediction has a high AUC and concordance index, but a low Brier score
    upper = perfect != (metric_type is BrierScore)
    expected = {"less": 1.0 if upper else 1 / 6, "greater": 1 / 6 if upper else 1.0, "two_sided": 1 / 3}

    _, *others = [torch.tensor(order) for order in permutations(range(4))]
    for alternative in ALTERNATIVES:
        with mock.patch("torch.randperm", side_effect=others):
            p_value = metric.p_value(method="bootstrap", alternative=alternative, n_bootstraps=len(others))
        torch.testing.assert_close(p_value, torch.full_like(observed, expected[alternative]))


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
    torch.testing.assert_close(_permutation_p_value(observed, null, alternative), torch.tensor(expected))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_rounding_does_not_break_ties(dtype, alternative):
    """Draws one rounding step away from the observed statistic are ties."""
    observed = torch.tensor(0.7, dtype=dtype)
    null = torch.stack([torch.nextafter(observed, torch.tensor(end, dtype=dtype)) for end in (0.0, 1.0)])
    assert null[0] < observed < null[1]
    torch.testing.assert_close(_permutation_p_value(observed, null, alternative), torch.ones_like(observed))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
def test_distinct_draws_are_not_ties(dtype):
    """The tolerance for rounding stays small in low precision."""
    observed = torch.tensor(0.5, dtype=dtype)
    null = torch.full((3,), 0.45, dtype=dtype)
    torch.testing.assert_close(_permutation_p_value(observed, null, "greater"), torch.tensor(0.25, dtype=dtype))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_many_draws_in_half_precision(dtype, alternative):
    """65537 is larger than the largest float16."""
    observed = torch.tensor(0.5, dtype=dtype)
    p_value = _permutation_p_value(observed, observed.expand(65536), alternative)
    torch.testing.assert_close(p_value, torch.ones_like(observed))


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
    p_value = _permutation_p_value(observed, null, alternative)
    assert torch.isnan(p_value[0])
    assert p_value[1] == 1.0
