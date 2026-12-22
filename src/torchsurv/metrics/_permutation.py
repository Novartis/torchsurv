"""Monte Carlo p-value shared by the one-sample permutation tests of the metrics."""

from __future__ import annotations

import torch


def _permutation_p_value(observed: torch.Tensor, null: torch.Tensor, alternative: str) -> torch.Tensor:
    """p-value of an observed statistic given draws from its permutation distribution.

    Each tail counts the draws at least as extreme as the observed statistic, plus the
    observed statistic itself, so that a p-value is never zero. The two-sided p-value is
    twice the smaller tail, capped at one.

    Args:
        observed (torch.Tensor): Observed statistic, of any shape.
        null (torch.Tensor): Statistics of the permuted samples, with the draws along the first dimension.
        alternative (str): One of "two_sided", "greater", "less".

    Returns:
        torch.Tensor: p-value, with the shape and dtype of ``observed``.
    """
    # Permutations with the same exact statistic can differ by rounding: count them as ties
    tol = 100 * torch.finfo(observed.dtype).eps * observed.abs()
    n_less = 1 + torch.sum(null <= observed + tol, dim=0)
    n_greater = 1 + torch.sum(null >= observed - tol, dim=0)

    n_total = null.shape[0] + 1
    if alternative == "less":
        count = n_less
    elif alternative == "greater":
        count = n_greater
    else:
        count = torch.clamp(2 * torch.minimum(n_less, n_greater), max=n_total)

    p_value = count.to(observed.dtype) / n_total

    # An undefined statistic has no p-value. Comparisons with NaN are false, so an undefined draw
    # would silently count as less extreme.
    undefined = torch.isnan(observed) | torch.isnan(null).any(dim=0)
    return p_value.masked_fill(undefined, float("nan"))
