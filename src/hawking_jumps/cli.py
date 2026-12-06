import argparse
import json
from dataclasses import asdict

import numpy as np

from .forward import check_convergence, solve_forward
from .model import Model
from .observables import energy_spectrum_tail_bound
from .simulate import simulate


def _numbers(value):
    try:
        values = [float(x) for x in value.split(",")]
    except ValueError as err:
        raise argparse.ArgumentTypeError("expected comma-separated numbers") from err
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description="Hawking Observatory: simulate emissions, solve the forward equation or check convergence.")
    subs = parser.add_subparsers(dest="action", required=True)
    for name in ("simulate", "forward", "converge"):
        p = subs.add_parser(name)
        p.add_argument("--scalar", action="store_true", help="use the unmodified scalar benchmark")
        p.add_argument("--q", type=_numbers, default=[.35, .65], help="channel parameters q0,q1")
        p.add_argument("--m", type=_numbers, default=[1., 1.8], help="intensity multipliers m0,m1")
        p.add_argument("--alpha", type=float, default=.25)
        p.add_argument("--beta", type=float, default=.4)
        p.add_argument("--times", type=_numbers, default=[0., 1., 4., 12.])
        p.add_argument("--edges", type=_numbers, default=[0., .1, .2, .4, .7, 1.])
        p.add_argument("--channels", type=int, default={"simulate": None, "forward": 24, "converge": 4}[name],
                       help="number of retained modes (simulation uses all modes by default)")
        if name == "simulate":
            p.add_argument("--paths", type=int, default=10000)
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--backend", choices=["numpy", "numba"], default="numpy")
            p.add_argument("--window-start", type=float, default=0.)
        else:
            p.add_argument("--cells", type=int, default=96 if name == "forward" else 24)
        if name == "converge":
            p.add_argument("--tol", type=float, default=1e-3)
            p.add_argument("--tail-tol", type=float, default=1e-4)
            p.add_argument("--weighting", choices=["count", "energy"], default="count")
            p.add_argument("--window-start", type=float)
            p.add_argument("--max-cells", type=int, default=384)
            p.add_argument("--max-channels", type=int, default=128)
    args = parser.parse_args(argv)
    info = {"operation": args.action, "times": args.times, "edges": args.edges}
    passed = True
    try:
        model = Model.scalar() if args.scalar else Model(args.q, args.m, args.alpha, args.beta)
        info.update(model=asdict(model), channels=args.channels)
        if args.action == "simulate":
            s = simulate(model, args.times, args.paths, seed=args.seed, channels=args.channels,
                         backend=args.backend, spectrum_edges=args.edges, spectrum_start=args.window_start)
            info.update(backend=args.backend, seed=args.seed, paths=args.paths, window_start=args.window_start)
            for attr in ("energy", "count", "memory", "spectrum", "energy_spectrum"):
                arr = getattr(s, attr)
                info[attr] = arr.mean(axis=0).tolist()
                info[attr + "_se"] = None if args.paths == 1 else (
                    arr.std(axis=0, ddof=1)/np.sqrt(args.paths)).tolist()
        elif args.action == "forward":
            f = solve_forward(model, args.times, channels=args.channels, cells=args.cells,
                              spectrum_edges=args.edges)
            info.update(cells=args.cells, spectrum_convention="cumulative")
            for attr in ("energy", "count", "memory", "spectrum", "energy_spectrum"):
                info[attr] = getattr(f, attr).tolist()
        else:
            diag = check_convergence(model, args.times, spectrum_edges=args.edges, channels=args.channels,
                                     cells=args.cells, max_channels=args.max_channels, max_cells=args.max_cells,
                                     window_start=args.window_start, tolerance=args.tol,
                                     tail_tolerance=args.tail_tol, weighting=args.weighting)
            passed = diag.converged
            info.update(converged=passed, window=diag.window, weighting=args.weighting,
                        history=[asdict(row) for row in diag.history],
                        all_age_energy_spectrum_l1_bound=energy_spectrum_tail_bound(
                            model, diag.history[-1].channels))
    except (ValueError, ImportError) as err:
        parser.error(str(err))
    print(json.dumps(info, indent=2, allow_nan=False))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
