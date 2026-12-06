from dataclasses import dataclass
from math import expm1, isfinite, log, log1p

import numpy as np

from .model import Model, positive_integer

try:
    from numba import njit
    from numba.extending import register_jitable
except ImportError:
    njit = None

    def register_jitable(function):
        return function


@dataclass
class Trajectory:
    time: np.ndarray
    energy: np.ndarray
    memory: np.ndarray
    channel: np.ndarray
    emitted_energy: np.ndarray


@dataclass
class Ensemble:
    time: np.ndarray
    energy: np.ndarray
    count: np.ndarray
    memory: np.ndarray
    spectrum: np.ndarray | None
    spectrum_edges: np.ndarray | None
    energy_spectrum: np.ndarray | None
    spectrum_start: float


@register_jitable
def _sample_channel(rng, q, mass, cutoff):
    if q == 0.0 or cutoff == 1:
        return 0
    n = int(log1p(-rng.random() * mass) / log(q))
    return min(n, cutoff - 1) if cutoff > 0 else n


@register_jitable
def _evolve_switches(rng, z, dt, alpha, beta):
    total = alpha + beta
    leaving = beta if z else alpha
    if leaving == 0.0 or dt == 0.0:
        return z
    flip_probability = (leaving / total) * (-expm1(-total * dt))
    return 1 - z if rng.random() < flip_probability else z


def simulate_path(model: Model, horizon, *, seed=42, channels=None):
    horizon = float(horizon)
    if horizon < 0 or not isfinite(horizon):
        raise ValueError("horizon must be nonnegative and finite")
    mass = model.retained_mass(channels)
    cutoff = -1 if channels is None else positive_integer(channels, "channels")
    rng = np.random.default_rng(seed)
    t, energy, z = 0.0, 1.0, 0
    times, energies, states, marks, quanta = [t], [energy], [z], [-2], [0.0]
    while t < horizon:
        emission = energy**2.5 * model.m[z] * mass[z]
        switch = model.beta if z else model.alpha
        total = emission + switch
        if total == 0.0:
            break
        dt = rng.standard_exponential() / total
        if dt > horizon - t:
            break
        if t + dt <= t:
            raise ArithmeticError("event interval is below clock precision. Rescale the rates or times.")
        t += dt
        quantum = 0.0
        if rng.random() * total < emission:
            n = _sample_channel(rng, model.q[z], mass[z], cutoff)
            new_energy = energy * rng.beta(1.5, 2.0 + n)
            quantum, energy = energy - new_energy, new_energy
            z ^= n % 2
        else:
            n, z = -1, 1 - z
        times.append(t)
        energies.append(energy)
        states.append(z)
        marks.append(n)
        quanta.append(quantum)
    return Trajectory(np.asarray(times), np.asarray(energies), np.asarray(states, dtype=np.int8),
                      np.asarray(marks, dtype=np.int64), np.asarray(quanta))


def _run(rng, times, paths, q, m, mass, cutoff, alpha, beta, edges, spectrum_start):
    energy_out = np.empty((paths, len(times)))
    count_out = np.empty((paths, len(times)), dtype=np.int64)
    memory_out = np.empty((paths, len(times)), dtype=np.int8)
    spectrum = np.zeros((paths, max(0, len(edges) - 1)), dtype=np.int64)
    energy_spectrum = np.zeros_like(spectrum, dtype=np.float64)
    multipliers = m * mass
    maximum = max(multipliers[0], multipliers[1])
    bounds = (maximum if alpha > 0 else multipliers[0],
              maximum if beta > 0 else multipliers[1])
    for i in range(paths):
        t, energy, z, n_emit = 0.0, 1.0, 0, 0
        for j, stop in enumerate(times):
            while t < stop:
                dominating_multiplier = bounds[z]
                rate = energy**2.5 * dominating_multiplier
                dt = rng.standard_exponential() / rate if rate > 0.0 else np.inf
                if dt > stop - t:
                    z = _evolve_switches(rng, z, stop - t, alpha, beta)
                    t = stop
                    break
                if t + dt <= t:
                    raise ArithmeticError("event interval is below clock precision. Rescale the rates or times.")
                z = _evolve_switches(rng, z, dt, alpha, beta)
                t += dt
                if rng.random() * dominating_multiplier >= multipliers[z]:
                    continue
                n = _sample_channel(rng, q[z], mass[z], cutoff)
                next_energy = energy * rng.beta(1.5, 2.0 + n)
                if len(edges) and t > spectrum_start:
                    quantum = energy - next_energy
                    b = np.searchsorted(edges, quantum, side="right") - 1
                    if quantum == edges[-1]:
                        b -= 1
                    if 0 <= b < spectrum.shape[1]:
                        spectrum[i, b] += 1
                        energy_spectrum[i, b] += quantum
                energy = next_energy
                z ^= n % 2
                n_emit += 1
            energy_out[i, j], count_out[i, j], memory_out[i, j] = energy, n_emit, z
    return energy_out, count_out, memory_out, spectrum, energy_spectrum


_run_numba = None if njit is None else njit(_run)


def simulate(model: Model, times, paths, *, seed=42, channels=None,
             backend="numpy", spectrum_edges=None, spectrum_start=0.0):
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size == 0 or not np.all(np.isfinite(times)):
        raise ValueError("times must be a nonempty one-dimensional finite array")
    if times[0] < 0 or np.any(np.diff(times) <= 0):
        raise ValueError("times must be nonnegative and strictly increasing")
    paths = positive_integer(paths, "paths")
    spectrum_start = float(spectrum_start)
    if not 0.0 <= spectrum_start <= times[-1]:
        raise ValueError("spectrum_start must lie between zero and the last observation")
    mass = model.retained_mass(channels)
    cutoff = -1 if channels is None else positive_integer(channels, "channels")
    edges = np.empty(0) if spectrum_edges is None else np.asarray(spectrum_edges, dtype=float)
    if spectrum_edges is not None:
        if edges.ndim != 1 or len(edges) < 2 or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0):
            raise ValueError("spectrum_edges must be finite and strictly increasing")
    if backend not in ("numpy", "numba"):
        raise ValueError("backend must be 'numpy' or 'numba'")
    if backend == "numba" and _run_numba is None:
        raise ImportError("Numba backend requires the optional numba package")
    run = _run_numba if backend == "numba" else _run
    energy, count, memory, spectrum, energy_spectrum = run(np.random.default_rng(seed), times, paths,
                                         np.asarray(model.q), np.asarray(model.m), mass,
                                         cutoff, model.alpha, model.beta, edges, spectrum_start)
    return Ensemble(times.copy(), energy, count, memory,
                    None if spectrum_edges is None else spectrum,
                    None if spectrum_edges is None else edges.copy(),
                    None if spectrum_edges is None else energy_spectrum, spectrum_start)
