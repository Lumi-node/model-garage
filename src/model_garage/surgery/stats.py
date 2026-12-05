"""
Paired statistics for surgery experiments, with no dependency beyond torch.

Every arm of an experiment scores the same items, so the tests here are paired: they
work on the per-item difference between two arms.
"""

from __future__ import annotations

import itertools
import math

import torch

_EXACT_LIMIT = 16


def _as_vector(values) -> torch.Tensor:
    return torch.as_tensor(values, dtype=torch.float64).reshape(-1)


def mean_difference(treated, baseline) -> float:
    """Mean of the per-item differences ``treated - baseline``."""
    return (_as_vector(treated) - _as_vector(baseline)).mean().item()


def paired_permutation_p(differences, *, n_resamples: int = 10000, seed: int = 0) -> float:
    """
    Two-sided sign-flip test of "the mean paired difference is zero".

    Exact (all sign patterns) for up to 16 items, Monte Carlo above that. With no
    non-zero difference the p-value is 1.0.
    """
    d = _as_vector(differences)
    n = d.numel()
    if n == 0 or not bool((d != 0).any()):
        return 1.0
    observed = abs(d.sum().item())
    tolerance = 1e-12 * max(d.abs().sum().item(), 1.0)
    if n <= _EXACT_LIMIT:
        signs = torch.tensor(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=torch.float64)
        sums = (signs * d).sum(dim=1).abs()
        return (sums >= observed - tolerance).double().mean().item()
    generator = torch.Generator().manual_seed(seed)
    hits = 0
    done = 0
    while done < n_resamples:
        batch = min(2048, n_resamples - done)
        signs = torch.randint(0, 2, (batch, n), generator=generator, dtype=torch.int8)
        signs = signs.to(torch.float64) * 2.0 - 1.0
        hits += int(((signs * d).sum(dim=1).abs() >= observed - tolerance).sum().item())
        done += batch
    return (hits + 1) / (n_resamples + 1)


def bootstrap_ci(
    differences, *, level: float = 0.95, n_resamples: int = 10000, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean paired difference."""
    d = _as_vector(differences)
    n = d.numel()
    if n == 0 or n_resamples < 1:
        return (float("nan"), float("nan"))
    generator = torch.Generator().manual_seed(seed)
    means = []
    done = 0
    while done < n_resamples:
        batch = min(1024, n_resamples - done)
        index = torch.randint(0, n, (batch, n), generator=generator)
        means.append(d[index].mean(dim=1))
        done += batch
    ordered = torch.cat(means).sort().values
    tail = (1.0 - level) / 2.0
    lo = ordered[int(math.floor(tail * (n_resamples - 1)))].item()
    hi = ordered[int(math.ceil((1.0 - tail) * (n_resamples - 1)))].item()
    return (lo, hi)


def mcnemar_exact(baseline, treated) -> dict:
    """
    Exact McNemar test for two arms of right/wrong scores on the same items.

    ``gained`` counts items wrong at baseline and right after the edit, ``lost`` the
    reverse. The p-value is the two-sided binomial probability of a split at least
    this uneven.
    """
    b = _as_vector(baseline) > 0.5
    t = _as_vector(treated) > 0.5
    gained = int((~b & t).sum().item())
    lost = int((b & ~t).sum().item())
    n = gained + lost
    if n == 0:
        return {"gained": 0, "lost": 0, "p": 1.0}
    k = min(gained, lost)
    # Whole-number arithmetic: 2.0**n overflows a float from n = 1024.
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (1 << n)
    return {"gained": gained, "lost": lost, "p": min(1.0, 2.0 * tail)}


def empirical_p(effect: float, null_effects, *, two_sided: bool = True) -> float:
    """
    Where an effect falls among the effects of the sham edits.

    The fraction of shams at least as extreme as the effect, with the usual +1 so the
    answer is never zero: with ``k`` shams the smallest possible value is ``1/(k+1)``.
    """
    null = _as_vector(null_effects)
    k = null.numel()
    if k == 0:
        return float("nan")
    if two_sided:
        extreme = int((null.abs() >= abs(effect) - 1e-15).sum().item())
    else:
        extreme = int((null >= effect - 1e-15).sum().item())
    return (extreme + 1) / (k + 1)


def describe(values) -> dict:
    """Mean, standard deviation, minimum and maximum of a set of numbers."""
    v = _as_vector(values)
    if v.numel() == 0:
        return {"n": 0}
    return {
        "n": v.numel(),
        "mean": v.mean().item(),
        "sd": v.std(unbiased=True).item() if v.numel() > 1 else 0.0,
        "min": v.min().item(),
        "max": v.max().item(),
    }
