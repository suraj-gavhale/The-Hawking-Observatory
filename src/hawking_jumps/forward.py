from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy import sparse, special
from scipy.integrate import solve_ivp

from .model import Model
from .observables import energy_spectrum_tail_bound


@dataclass(frozen=True)
class ForwardResult:
    time: np.ndarray
    grid: np.ndarray
    probability: np.ndarray
    energy: np.ndarray
    memory: np.ndarray
    count: np.ndarray
    spectrum: np.ndarray
    energy_spectrum: np.ndarray


def _times(values):
    times = np.asarray(values, dtype=float)
    if (times.ndim != 1 or times.size == 0 or not np.all(np.isfinite(times))
            or times[0] < 0 or np.any(np.diff(times) <= 0)):
        raise ValueError("times must be finite, nonnegative and strictly increasing")
    return times


def _integer(value, minimum, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _edges(values):
    if values is None:
        return np.empty(0)
    edges = np.asarray(values, dtype=float)
    if (edges.ndim != 1 or edges.size < 2 or not np.all(np.isfinite(edges))
            or edges[0] < 0 or edges[-1] > 1 or np.any(np.diff(edges) <= 0)):
        raise ValueError("spectrum_edges must increase strictly within [0, 1]")
    return edges


def _beta_intervals(a, b, edges):
    cdf = special.betainc(a, b, edges)
    sf = special.betaincc(a, b, edges)
    return np.maximum(0, np.where(cdf[:-1] < 0.5, np.diff(cdf), -np.diff(sf)))


def _components(model, grid, channels, edges):
    size = len(grid)
    generator = np.zeros((2 * size, 2 * size))
    bins = max(0, len(edges) - 1)
    rewards = np.zeros((1 + 2*bins, 2 * size))
    index = np.arange(size)
    switches = (model.alpha, model.beta)
    for z in (0, 1):
        source = z * size + index
        generator[(1 - z) * size + index, source] += switches[z]
        generator[source, source] -= switches[z]
    for n in range(channels):
        weights = np.asarray([(1 - q) * q ** n * m for q, m in zip(model.q, model.m)])
        if not weights.any():
            continue
        a, b = 1.5, 2.0 + n
        for j, e in enumerate(grid[1:], start=1):
            scaled = grid[:j+1] / e
            mass = _beta_intervals(a, b, scaled)
            moment = (a / (a + b)) * _beta_intervals(a + 1, b, scaled)
            right = np.clip((moment - scaled[:-1] * mass) / np.diff(scaled), 0, mass)
            landing = np.zeros(j + 1)
            landing[:-1] += mass - right
            landing[1:] += right
            landing /= landing.sum()
            if len(edges):
                x = np.minimum(edges / e, 1.0)
                emitted_bins = _beta_intervals(b, a, x)
                energy_bins = e * (b / (a + b)) * _beta_intervals(b + 1, a, x)
            for z in (0, 1):
                rate = weights[z] * e ** 2.5
                src = z * size + j
                dst = (z ^ (n % 2)) * size
                generator[dst:dst+j+1, src] += rate * landing
                generator[src, src] -= rate
                rewards[0, src] += rate
                if len(edges):
                    rewards[1:1+bins, src] += rate * emitted_bins
                    rewards[1+bins:, src] += rate * energy_bins
    return sparse.csc_matrix(generator), sparse.csc_matrix(rewards)


def solve_forward(model: Model, times, *, channels=16, cells=96, spectrum_edges=None,
                  rtol=1e-8, atol=1e-11) -> ForwardResult:
    times = _times(times)
    channels = _integer(channels, 1, "channels")
    cells = _integer(cells, 3, "cells")
    edges = _edges(spectrum_edges)
    if not all(np.isfinite(x) and x > 0 for x in (rtol, atol)):
        raise ValueError("solver tolerances must be positive and finite")
    grid = np.linspace(0, 1, cells) ** 2
    generator, rewards = _components(model, grid, channels, edges)
    extra = rewards.shape[0]
    matrix = sparse.bmat([[generator, None],
                          [rewards, sparse.csc_matrix((extra, extra))]], format="csc")
    initial = np.zeros(matrix.shape[0])
    initial[cells-1] = 1.0
    if times[-1] == 0:
        samples = initial[None, :]
    else:
        solution = solve_ivp(lambda t, x: matrix @ x, (0.0, times[-1]), initial,
                             method="Radau", jac=matrix, t_eval=times, rtol=rtol, atol=atol)
        if not solution.success:
            raise RuntimeError(f"Radau integration failed: {solution.message}")
        samples = solution.y.T
    law = samples[:, :2*cells].reshape(-1, 2, cells)
    first = 2*cells + 1
    split = first + max(0, len(edges) - 1)
    return ForwardResult(times, grid, law, law.sum(axis=1) @ grid, law[:, 1].sum(axis=1),
                         samples[:, 2*cells], samples[:, first:split], samples[:, split:])


def path_tail_bound(model: Model, horizon, channels):
    channels = _integer(channels, 1, "channels")
    if not np.isfinite(horizon) or horizon < 0:
        raise ValueError("horizon must be finite and nonnegative")
    tail = max(m * q ** channels for m, q in zip(model.m, model.q))
    return float(-np.expm1(-horizon * tail))


@dataclass(frozen=True)
class Refinement:
    channels: int
    cells: int
    channel_delta: float
    grid_delta: float
    tail_bound: float
    spectral_tail_bound: float


@dataclass(frozen=True)
class ConvergenceResult:
    converged: bool
    history: tuple
    result: ForwardResult
    window: tuple


def check_convergence(model: Model, times, *, spectrum_edges, channels=4, cells=24,
                      tolerance=1e-3, tail_tolerance=1e-4, max_channels=128,
                      max_cells=384, window_start=None, weighting="count") -> ConvergenceResult:
    times = _times(times)
    edges = _edges(spectrum_edges)
    if not len(edges):
        raise ValueError("convergence requires at least one emitted-energy bin")
    if weighting not in ("count", "energy"):
        raise ValueError("weighting must be count or energy")
    for val, name in ((tolerance, "tolerance"), (tail_tolerance, "tail_tolerance")):
        if not np.isfinite(val) or val <= 0:
            raise ValueError(f"{name} must be positive and finite")
    k = 2 * _integer(channels, 1, "channels")
    n = 2 * _integer(cells, 3, "cells")
    max_channels = _integer(max_channels, k, "max_channels")
    max_cells = _integer(max_cells, n, "max_cells")
    end = float(times[-1])
    if window_start is None:
        start = float(times[-2]) if len(times) >= 2 else 0.0
    else:
        start = float(window_start)
    if not (0 <= start < end):
        raise ValueError("window_start must be nonnegative and less than the final time")
    times = np.unique(np.append(times, start))
    start_index = np.searchsorted(times, start)

    def solve(k_now, n_now):
        return solve_forward(model, times, channels=k_now, cells=n_now, spectrum_edges=edges)

    def window_counts(result):
        bins = result.energy_spectrum if weighting == "energy" else result.spectrum
        return bins[-1] - bins[start_index]

    history = []
    while True:
        best = solve(k, n)
        target = window_counts(best)
        change_k = np.abs(target - window_counts(solve(k // 2, n))).sum()
        change_n = np.abs(target - window_counts(solve(k, n // 2))).sum()
        bound = path_tail_bound(model, end, k)
        energy_bound = energy_spectrum_tail_bound(model, k)
        if weighting == "energy":
            spectral_bound = min(energy_bound, 2 * bound)
        else:
            spectral_bound = bound * (1 + 2 * max(model.m) * (end - start))
            if edges[0] > 0:
                spectral_bound = min(spectral_bound, energy_bound / edges[0])
        history.append(Refinement(k, n, float(change_k), float(change_n), bound, spectral_bound))
        refine_k = change_k > tolerance or spectral_bound > tail_tolerance
        refine_n = change_n > tolerance
        if not (refine_k or refine_n):
            return ConvergenceResult(True, tuple(history), best, (start, end))
        k_next = min(max_channels, 2*k) if refine_k else k
        n_next = min(max_cells, 2*n) if refine_n else n
        if (k_next, n_next) == (k, n):
            return ConvergenceResult(False, tuple(history), best, (start, end))
        k, n = k_next, n_next


def scalar_mean_energy(times):
    t = _times(times)
    power, a = 2 / 5, 3 / 5
    integral = np.empty_like(t)
    small = t < 1
    integral[small] = (t[small] / (1 + power)
                       * special.hyp1f1(1 + power, 2 + power, -t[small]))
    integral[~small] = (special.gamma(1 + power) * special.gammainc(1 + power, t[~small])
                        / t[~small]**power)
    return np.exp(-t) + (a / (a + power)) * integral


def scalar_mean_count(times):
    t = _times(times)
    ein = np.empty_like(t)
    small = t < 0.25
    x = t[small]
    term = x.copy()
    value = term.copy()
    for j in range(2, 16):
        term *= -x / j
        value += term / j
    ein[small] = value
    ein[~small] = np.euler_gamma + np.log(t[~small]) + special.exp1(t[~small])
    return (5/8) * (-np.expm1(-t)) + (3/8) * ein
