from functools import lru_cache

import sympy as sp


def check(name, actual, expected):
    difference = sp.simplify(actual - expected)
    zero = sp.zeros(*difference.shape) if isinstance(difference, sp.MatrixBase) else 0
    if difference != zero:
        raise AssertionError(f"{name}: residual {difference}")
    print(f"PASS {name}")


def check_emission():
    e, c1 = sp.symbols("e c1", positive=True)
    ep, u, k, s, t = sp.symbols("ep u k s t", nonnegative=True)
    half = sp.Rational(1, 2)
    intensity = c1 * (e - ep) * sp.sqrt(ep)
    rate = sp.integrate(intensity, (ep, 0, e))
    check("scalar integrated rate", rate, sp.Rational(4, 15) * c1 * e ** (5 * half))

    density = sp.simplify(intensity.subs(ep, u * e) * e / rate)
    check("scalar retained fraction density", density, sp.Rational(15, 4) * sp.sqrt(u) * (1 - u))
    moment = sp.integrate(u**k * density, (u, 0, 1))
    check("scalar power moment", moment, 15 / ((2*k + 3) * (2*k + 5)))
    a = sp.Rational(3, 5)
    check("scalar self-similar rate-fraction moment", moment.subs(k, 5*s/2), a / ((s + a) * (s + 1)))
    drift = e ** (5*half) * e * (moment.subs(k, 1) - 1)
    check("scalar instantaneous drift in scaled units", drift, -sp.Rational(4, 7) * e ** (7*half))
    closure = (1 + sp.Rational(10, 7) * t) ** -sp.Rational(2, 5)
    check("deterministic scalar drift closure", closure.diff(t), drift.subs(e, closure))

    n = sp.symbols("n", integer=True, nonnegative=True)
    a_mark = 3 * half
    b_mark = n + 2
    beta_moment = sp.beta(a_mark + k, b_mark) / sp.beta(a_mark, b_mark)
    check("marked beta normalization", beta_moment.subs(k, 0), 1)
    check("marked mean retained fraction", sp.expand_func(beta_moment.subs(k, 1).rewrite(sp.gamma)), 3/(2*n+7))
    for channel in (0, 1, 5):
        normalization = sp.beta(a_mark, channel + 2).rewrite(sp.gamma)
        normalized = sp.sqrt(u) * (1-u)**(channel + 1) / normalization
        check(f"direct marked integral for n={channel}", sp.integrate(normalized, (u, 0, 1)), 1)

    q = sp.symbols("q", nonnegative=True)
    cutoff = sp.symbols("K", integer=True, positive=True)
    finite_sum = sp.summation((1-q)*q**n, (n, 0, cutoff-1))
    check("channel mass below K", sp.refine(finite_sum, sp.Q.positive(1-q)), 1-q**cutoff)


def check_waiting_law():
    alpha, beta, r0, r1 = sp.symbols("alpha beta r0 r1", nonnegative=True)
    killed = sp.Matrix([[-alpha-r0, alpha], [beta, -beta-r1]])
    initial = sp.Matrix([[1, 0]])
    one = sp.ones(2, 1)
    first = (initial * killed * one)[0]
    second = (initial * killed**2 * one)[0]
    check("first waiting time survival slope", first, -r0)
    check("nonexponential silent interval test", second-first**2, alpha*(r0-r1))


def check_geometry():
    t, r, theta, phi = sp.symbols("t r theta phi", real=True)
    mass, charge = sp.symbols("M Q", positive=True)
    coord = (t, r, theta, phi)
    f = 1-2*mass/r+charge**2/r**2
    metric = sp.diag(-f, 1/f, r**2, r**2*sp.sin(theta)**2)
    inverse = metric.inv()

    @lru_cache(None)
    def connection(a, b, c):
        return sp.factor(sum(
            inverse[a, d] * (metric[d, c].diff(coord[b]) + metric[d, b].diff(coord[c])
                             - metric[b, c].diff(coord[d])) / 2
            for d in range(4)
        ))

    def ricci(i, j):
        terms = []
        for k in range(4):
            terms.append(connection(k, i, j).diff(coord[k]) - connection(k, i, k).diff(coord[j]))
            terms.extend(
                connection(k, i, j)*connection(l, k, l) - connection(l, i, k)*connection(k, j, l)
                for l in range(4)
            )
        return sp.simplify(sp.trigsimp(sum(terms)))

    mixed = inverse * sp.Matrix(4, 4, ricci)
    scalar = mixed.trace()
    check("RN Ricci scalar", scalar, 0)
    check("RN mixed Einstein tensor", mixed-sp.eye(4)*scalar/2, charge**2/r**4*sp.diag(-1,-1,1,1))

    x = sp.symbols("x", positive=True)
    mass_ratio = 1+x**2/2
    horizon = mass_ratio+sp.sqrt(mass_ratio**2-1)
    surface = sp.sqrt(mass_ratio**2-1)/horizon**2
    check("RN fixed-charge outer-horizon series", horizon.series(x, 0, 4).removeO(),
          1+x+x**2/2+x**3/8)
    check("RN fixed-charge surface-gravity series", surface.series(x, 0, 4).removeO(),
          x-2*x**2+17*x**3/8)


if __name__ == "__main__":
    check_emission()
    check_waiting_law()
    check_geometry()
