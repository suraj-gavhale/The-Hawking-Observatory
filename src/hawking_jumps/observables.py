import numpy as np
from scipy.linalg import expm
from scipy.special import hyp2f1

from .model import Model, positive_integer


def _ages(tau):
    values = np.asarray(tau, dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("ages must be finite and nonnegative")
    return values


def scalar_continuous_drift(tau):
    return (1.0 + (10.0 / 7.0) * _ages(tau)) ** (-0.4)


def semiclassical_scalar_energy(tau, e0_over_break):
    if not np.isfinite(e0_over_break) or e0_over_break <= 0:
        raise ValueError("E0/B must be positive and finite")
    eta = np.pi / (8 * np.sqrt(2)) * e0_over_break ** (-1.5)
    return 1.0 / (1.0 + eta * _ages(tau))


def energy_spectrum_tail_bound(model: Model, channels, *, single_bin=False):
    k = positive_integer(channels, "channels")
    credit = min(1.0, (7.0 / 4.0) * max(model.q)**k)
    return credit if single_bin else 2.0 * credit


def _silent_propagation(prior, model, energy, duration):
    if duration == 0 or (model.alpha == 0 and prior[1] == 0) or (model.beta == 0 and prior[0] == 0):
        return prior
    switch = np.array([[-model.alpha, model.alpha], [model.beta, -model.beta]])
    killed = switch - np.diag(np.asarray(model.m) * energy**2.5)
    leading = 0.5 * (np.trace(killed) + np.hypot(killed[0, 0] - killed[1, 1],
                                                   2*np.sqrt(model.alpha)*np.sqrt(model.beta)))
    return prior @ expm((killed - leading * np.eye(2)) * duration)


def posterior_after_one_emission(model: Model, event_time, observation_time, retained):
    if not np.isfinite([event_time, observation_time, retained]).all() or not (
        0 <= event_time <= observation_time and 0 < retained < 1
    ):
        raise ValueError("require 0 <= event_time <= observation_time and 0 < retained < 1")
    j = np.zeros((2, 2))
    for z, (q, m) in enumerate(zip(model.q, model.m)):
        x = q * (1 - retained)
        plus, minus = hyp2f1(3.5, 1, 2, x), hyp2f1(3.5, 1, 2, -x)
        j[z, z] = m * (1 - q) * (plus + minus) / 2
        j[z, 1-z] = m * (1 - q) * (plus - minus) / 2
    initial = np.array([1.0, 0.0])
    posterior = _silent_propagation(initial, model, 1.0, event_time) @ j
    posterior = _silent_propagation(posterior, model, retained, observation_time - event_time)
    if not np.isfinite(posterior).all() or posterior.sum() <= 0:
        raise ValueError("record has zero or numerically unresolved likelihood")
    return posterior / posterior.sum()


def paper_four_bin_negativity():
    high, low = np.array([0.61, 0.51]), np.array([0.44, 0.34])
    remaining = 1.0 - high[:, None] - low
    weights = (high[:, None] * low)**3 * np.sqrt(np.maximum(remaining, 0.0))
    weights /= weights.sum()
    coherence = np.sqrt(weights[0, 1] * weights[1, 0])
    return (np.hypot(weights[1, 1], 2 * coherence) - weights[1, 1]) / 2


def scalar_window_silence(age, ratio):
    from scipy.integrate import quad
    if not np.isfinite(ratio) or ratio < 0 or np.isnan(age) or age < 0:
        raise ValueError("require a nonnegative age and finite nonnegative ratio")
    a = 3/5
    if np.isinf(age):
        return float(hyp2f1(1., a, 1+a, -ratio))

    def integrand(x):
        rate = 1 + ratio * x**(1/a)
        return -np.expm1(-rate * age)/rate

    return float(np.exp(-(1 + ratio)*age) + quad(integrand, 0, 1)[0])


def scalar_aged_click_covariance():
    from scipy.integrate import quad
    def silence(r):
        return scalar_window_silence(np.inf, r)
    first_silence = silence(1.)
    def integrand(x):
        y = x**(5/3)
        return (first_silence - silence(2. + y))/(1. + y)
    joint_silence = silence(3.) + quad(integrand, 0, 1)[0]
    return joint_silence - first_silence * silence(1/3)
