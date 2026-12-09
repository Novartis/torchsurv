import numpy as np
import pytest
import torch

from torchsurv.metrics.cindex import ConcordanceIndex

KINDS = ["plain", "estimate_ties", "all_events", "one_time", "lone_event_at_max", "constant"]


def _data(seed, kind):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 200))
    event = rng.random(n) < 0.4
    time = np.round(rng.exponential(5, n), seed % 3)
    estimate = rng.normal(size=n)
    if kind == "estimate_ties":
        estimate = np.round(estimate)
    elif kind == "all_events":
        event[:] = True
    elif kind == "one_time":
        time[:] = 3.0
    elif kind == "lone_event_at_max":
        event[:] = False
        event[np.argmax(time)] = True
        time[np.argmax(time)] += 100
    elif kind == "constant":
        estimate[:] = 0.5
    return (
        torch.tensor(estimate, dtype=torch.float),
        torch.tensor(event),
        torch.tensor(time, dtype=torch.float),
    )


def _brute_force(estimate, event, time, weight, tol=1e-8):
    """Pair counts per event from the definition: a pair is comparable when the event has the
    shorter time, or the same time and the other sample is censored."""
    estimate, event, time = estimate.numpy(), event.numpy(), time.numpy()
    rows = []
    for i in np.flatnonzero(event):
        j = np.flatnonzero((time > time[i]) | ((time == time[i]) & ~event))
        tied = np.abs(estimate[j] - estimate[i]) <= tol
        rows.append((len(j), (~tied & (estimate[j] < estimate[i])).sum(), tied.sum(), i))
    return [r for r in rows if r[0] > 0], weight


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("weighted", [False, True])
# 1 processes one event per block.
@pytest.mark.parametrize("max_block_elements", [None, 1])
def test_pair_counts_match_definition(kind, seed, weighted, max_block_elements):
    estimate, event, time = _data(seed, kind)
    weight = torch.rand(len(time)) + 0.5 if weighted else None
    expected_rows, _ = _brute_force(estimate, event, time, weight)
    cindex = ConcordanceIndex()
    if max_block_elements:
        cindex._MAX_BLOCK_ELEMENTS = max_block_elements
    if not expected_rows:
        with pytest.raises(ValueError, match="No comparable pairs"):
            cindex(estimate, event, time, weight=weight)
        return
    value = cindex(estimate, event, time, weight=weight)

    w2 = np.ones(len(time)) if weight is None else weight.numpy().astype(float) ** 2
    comparable = np.array([r[0] for r in expected_rows])
    concordant = np.array([r[1] for r in expected_rows])
    tied = np.array([r[2] for r in expected_rows])
    w = w2[[r[3] for r in expected_rows]]
    # The events are stored in time order, ties in time in the order argsort returns them
    order = np.argsort(time.numpy(), kind="stable")
    rank = np.empty(len(order), dtype=int)
    rank[order] = np.arange(len(order))
    sort = np.argsort([rank[r[3]] for r in expected_rows])
    w, comparable, concordant, tied = w[sort], comparable[sort], concordant[sort], tied[sort]

    expected = (w * (concordant + 0.5 * tied)).sum() / (w * comparable).sum()
    assert float(value) == pytest.approx(expected, rel=1e-5)
    np.testing.assert_allclose(np.sort(cindex.concordant.numpy()), np.sort(w * concordant), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.sort(cindex.tied_risk.numpy()), np.sort(w * tied), rtol=1e-5)
    np.testing.assert_allclose(
        np.sort(cindex.discordant.numpy()),
        np.sort(w * (comparable - concordant - tied)),
        rtol=1e-5,
        atol=1e-4,
    )


def test_cindex_is_exact_beyond_float32_running_sums():
    # About 50M comparable pairs, beyond the 2**24 integers float32 sums represent exactly.
    rng = np.random.default_rng(0)
    n = 30000
    event = rng.random(n) < 0.2
    time = np.minimum(rng.exponential(8, n), 15).round(3)
    estimate = rng.normal(size=n) + 0.5 * event
    result = ConcordanceIndex()(
        torch.tensor(estimate, dtype=torch.float),
        torch.tensor(event),
        torch.tensor(time, dtype=torch.double),
    )

    # Pair counts per event from the definition
    order = np.argsort(time, kind="stable")
    e, x, t = event[order], estimate[order].astype(np.float32).astype(np.float64), time[order]
    num = den = 0.0
    for i in np.flatnonzero(e):
        j = np.flatnonzero((t > t[i]) | ((t == t[i]) & ~e))
        tied = np.abs(x[j] - x[i]) <= 1e-8
        num += (~tied & (x[j] < x[i])).sum() + 0.5 * tied.sum()
        den += len(j)
    assert float(result) == pytest.approx(num / den, abs=1e-6)
