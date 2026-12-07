"""One-sample t-test and Benjamini-Hochberg correction of the 18 comparisons of Table 1."""

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

# the comparisons of Table 1
FAMILY_SIZE = 18


def correct_benjamini_hochberg(p_values: Sequence[float]) -> NDArray[np.float64]:
    p = np.asarray(p_values, float)
    n_tests = len(p)
    order = np.argsort(p)
    q_values = np.empty(n_tests)
    running_min = 1.0
    for k in range(n_tests - 1, -1, -1):
        test_index = order[k]
        running_min = min(running_min, p[test_index] * n_tests / (k + 1))
        q_values[test_index] = running_min
    return q_values


def _compute_t_survival(t_value: float, degrees_of_freedom: int) -> float:
    t_value = abs(float(t_value))
    normalising_constant = math.exp(
        math.lgamma((degrees_of_freedom + 1) / 2.0) - math.lgamma(degrees_of_freedom / 2.0)
    ) / math.sqrt(degrees_of_freedom * math.pi)
    n_steps = 40000
    upper_limit = t_value + 300.0
    step = (upper_limit - t_value) / n_steps
    total: float = 0.5 * (
        (1 + t_value * t_value / degrees_of_freedom) ** (-(degrees_of_freedom + 1) / 2.0)
        + (1 + upper_limit * upper_limit / degrees_of_freedom) ** (-(degrees_of_freedom + 1) / 2.0)
    )
    for i in range(1, n_steps):
        point = t_value + i * step
        total += (1 + point * point / degrees_of_freedom) ** (-(degrees_of_freedom + 1) / 2.0)
    return normalising_constant * total * step


def run_one_sample_ttest(values: Sequence[float]) -> dict[str, float]:
    n = len(values)
    mean = sum(values) / n
    std = (sum((value - mean) ** 2 for value in values) / (n - 1)) ** 0.5
    t_value = mean / (std / math.sqrt(n))
    return {
        "mean": mean,
        "std": std,
        "t": t_value,
        "p": min(1.0, max(2.0 * _compute_t_survival(t_value, n - 1), 1e-9)),
    }
