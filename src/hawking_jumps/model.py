from dataclasses import dataclass
from math import expm1, isfinite, log
from operator import index

import numpy as np
from scipy.special import betaln, xlogy, xlog1py


def positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    try:
        value = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class Model:
    q: tuple[float, float] = (0.35, 0.65)
    m: tuple[float, float] = (1.0, 1.8)
    alpha: float = 0.25
    beta: float = 0.40

    def __post_init__(self):
        for name in ("q", "m"):
            pair = tuple(float(x) for x in getattr(self, name))
            if len(pair) != 2 or not all(isfinite(x) for x in pair):
                raise ValueError(f"{name} must consist of two finite numbers")
            if name == "q" and not all(0 <= x < 1 for x in pair):
                raise ValueError("both channel parameters q must lie in [0,1)")
            if name == "m" and min(pair) < 0:
                raise ValueError("emission multipliers must be nonnegative")
            object.__setattr__(self, name, pair)
        for name in ("alpha", "beta"):
            x = float(getattr(self, name))
            if not isfinite(x) or x < 0:
                raise ValueError(f"{name} must be nonnegative and finite")
            object.__setattr__(self, name, x)
        if not isfinite(self.alpha + self.beta + max(self.m)):
            raise ValueError("the combined rates must be representable")

    @classmethod
    def scalar(cls):
        return cls(q=(0.0, 0.0), m=(1.0, 1.0), alpha=0.0, beta=0.0)

    def retained_mass(self, channels=None):
        if channels is None:
            return np.ones(2)
        k = positive_integer(channels, "channels")
        return np.array([1.0 if q == 0 else -expm1(k * log(q)) for q in self.q])

    def channel_kernel(self, energy, final_energy, memory, n):
        energy = float(energy)
        if not isfinite(energy) or not 0 < energy <= 1:
            raise ValueError("energy must be in (0,1]")
        if memory not in (0, 1):
            raise ValueError("memory must be 0 or 1")
        if isinstance(n, (bool, np.bool_)) or index(n) < 0:
            raise ValueError("n must be a nonnegative integer")
        n = index(n)
        u = np.asarray(final_energy, dtype=float) / energy
        inside = (u > 0.0) & (u < 1.0)
        x = np.clip(u, 0.0, 1.0)
        log_density = xlogy(0.5, x) + xlog1py(1.0 + n, -x) - betaln(1.5, 2.0 + n)
        weight = (1.0 - self.q[memory]) * self.q[memory]**n
        rate_density = energy**1.5 * self.m[memory] * weight * np.exp(log_density)
        return np.where(inside, rate_density, 0.0)
