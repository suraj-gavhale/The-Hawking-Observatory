from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hawking_jumps.forward import path_tail_bound, solve_forward
from hawking_jumps.model import Model
from hawking_jumps.simulate import simulate

TIMES = np.array([0.0, 0.25, 1.0, 4.0, 12.0])
EDGES = np.array([0, 0.03125, 0.0625, 0.125, 0.25, 0.5, 0.75, 1.0])
CUTOFFS = (4, 8, 16, 32)


def scalar_series(t: float, initial_power: float, *, integrate: bool = False) -> float:
    with localcontext() as ctx:
        ctx.prec = 60
        t = Decimal(str(t))
        r = Decimal(str(initial_power))
        step = Decimal("2.5")
        term = Decimal(1)
        total = t if integrate else term
        for j in range(1, 2000):
            moment = Decimal("3.75") / ((r + Decimal("1.5")) * (r + step))
            term *= -t * (1 - moment) / j
            total += term * t / (j + 1) if integrate else term
            if j > 2*t and abs(term) < Decimal("1e-40"):
                return float(total)
            r += step
    raise ArithmeticError("Scalar moment series did not converge")


def means_se(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    avg = np.mean(samples, axis=0)
    sd = np.std(samples, axis=0, ddof=1)
    return avg, sd / math.sqrt(samples.shape[0])


def mc_summary(samples: np.ndarray, reference: np.ndarray) -> dict:
    avg, se = means_se(samples)
    return {"mean": avg.tolist(), "se": se.tolist(), "reference": reference.tolist(),
            "difference": (avg-reference).tolist()}


def vectors_close(summary: dict, resolution=0) -> bool:
    delta, se = np.array(summary["difference"]), np.array(summary["se"])
    return bool(np.all(abs(delta) <= 5*se + np.asarray(resolution) + 1e-12))


def native_sample(executable: Path, model: Model, paths: int, seed: int) -> tuple[dict, str]:
    args = [str(executable), "--paths", str(paths), "--times", ",".join(map(str, TIMES)),
            "--seed", str(seed), "--alpha", str(model.alpha), "--beta", str(model.beta),
            "--m0", str(model.m[0]), "--m1", str(model.m[1]), "--q0", str(model.q[0]),
            "--q1", str(model.q[1]), "--channels", "inf"]
    data = {key: np.empty((paths, len(TIMES))) for key in ("energy", "count", "memory")}
    times = {t: i for i, t in enumerate(TIMES)}
    seen = np.zeros((paths, len(TIMES)), dtype=bool)
    with subprocess.Popen(args, stdout=subprocess.PIPE, text=True) as proc:
        for row in csv.DictReader(proc.stdout):
            idx = int(row["path"]), times[float(row["t"])]
            if not (0 <= idx[0] < paths) or seen[idx]:
                raise ValueError(f"Unexpected native CSV record {idx}")
            data["energy"][idx] = float(row["energy"])
            data["count"][idx] = int(row["count"])
            data["memory"][idx] = int(row["z"])
            seen[idx] = True
        status = proc.wait()
    if status or not seen.all():
        raise RuntimeError("Native backend failed to produce the requested ensemble.")
    return data, " ".join(["<binary>", *args[1:]])


def survival(model: Model) -> np.ndarray:
    a, b = model.alpha, model.beta
    subgenerator = np.array([[-a-model.m[0], a], [b, -b-model.m[1]]])
    return np.array([expm(t*subgenerator)[0].sum() for t in TIMES])


def run(args: argparse.Namespace) -> dict:
    model = Model()
    params = {"q": list(model.q), "m": list(model.m), "alpha": model.alpha, "beta": model.beta}
    configured = {"q": [0.35, 0.65], "m": [1.0, 1.8], "alpha": 0.25, "beta": 0.4}
    if params != configured:
        raise ValueError(f"Use the benchmark preset {configured}, got {params}")
    timer = time.perf_counter()
    seed = args.seed
    scalar = Model.scalar()
    sample = simulate(scalar, TIMES, args.paths, seed=seed, backend=args.backend)
    scalar_data = {"energy": mc_summary(sample.energy, np.array([scalar_series(t, 1) for t in TIMES])),
                   "count": mc_summary(sample.count, np.array([scalar_series(t, 2.5, integrate=True)
                                                               for t in TIMES])),
                   "same_kernel_continuous_drift": (1 + 10*TIMES/7)**(-0.4)}
    scalar_data["same_kernel_continuous_drift"] = scalar_data["same_kernel_continuous_drift"].tolist()
    initial_to_break = 0.1
    eta = math.pi/(8*math.sqrt(2)) * initial_to_break**(-1.5)
    scalar_data["semiclassical_extrapolation"] = {
        "E0_over_B": initial_to_break, "eta": eta, "energy": (1/(1+eta*TIMES)).tolist()}
    checks = {"scalar_energy": vectors_close(scalar_data["energy"]),
              "scalar_count": vectors_close(scalar_data["count"])}
    timing = {"scalar_mc_s": time.perf_counter()-timer}
    timer = time.perf_counter()
    deterministic = {}
    for k in CUTOFFS:
        deterministic[k] = solve_forward(model, TIMES, channels=k, cells=args.cells,
                                          spectrum_edges=EDGES)
    ref = deterministic[CUTOFFS[-1]]
    coarse = solve_forward(model, TIMES, channels=CUTOFFS[-1], cells=args.cells//2,
                           spectrum_edges=EDGES)
    timing["master_equations_s"] = time.perf_counter() - timer
    def spectrum(x):
        return x.spectrum[-1] - x.spectrum[-2]
    def energy_spectrum(x):
        return x.energy_spectrum[-1] - x.energy_spectrum[-2]
    ref_spectrum, coarse_spectrum = spectrum(ref), spectrum(coarse)
    ref_energy_spectrum, coarse_energy_spectrum = energy_spectrum(ref), energy_spectrum(coarse)
    def distance(x, y):
        return float(np.abs(x-y).sum())
    cutoff = {k: {"spectrum": spectrum(v).tolist(), "count": float(spectrum(v).sum()),
                  "bin_l1_vs_K32": distance(spectrum(v), ref_spectrum),
                  "released_energy_by_bin": energy_spectrum(v).tolist(),
                  "released_energy": float(energy_spectrum(v).sum()),
                  "energy_bin_l1_vs_K32": distance(energy_spectrum(v), ref_energy_spectrum),
                  "energy_bin_l1_bound_vs_infinite": min(2., 3.5*max(model.q)**k),
                  "path_bound_by_t12": path_tail_bound(model, float(TIMES[-1]), k)}
              for k, v in deterministic.items()}
    grid = {"fine_cells": args.cells, "coarse_cells": args.cells//2,
            "energy_difference": (ref.energy-coarse.energy).tolist(),
            "count_difference": (ref.count-coarse.count).tolist(),
            "memory_difference": (ref.memory-coarse.memory).tolist(),
            "late_spectrum_difference": (ref_spectrum-coarse_spectrum).tolist(),
            "late_spectrum_bin_l1": distance(ref_spectrum, coarse_spectrum),
            "late_energy_spectrum_bin_l1": distance(ref_energy_spectrum, coarse_energy_spectrum),
            "max_mass_error": float(abs(ref.probability.sum(axis=(1, 2))-1).max())}
    checks["master_probability_mass"] = grid["max_mass_error"] < 1e-7
    checks["spectrum_counts_sum"] = bool(np.max(abs(ref.spectrum.sum(axis=1)-ref.count)) < 1e-7)
    checks["master_energy_budget"] = bool(np.max(abs(ref.energy_spectrum.sum(axis=1)+ref.energy-1))
                                          < 1e-7)
    timer = time.perf_counter()
    sim = simulate(model, TIMES, args.paths, seed=seed+1, backend=args.backend,
                   spectrum_edges=EDGES, spectrum_start=TIMES[-2])
    late = mc_summary(sim.spectrum, ref_spectrum)
    noemit_index = np.where((TIMES > 0) & (TIMES <= 4))[0]
    exact_none = survival(model)[noemit_index]
    def fields(data, key):
        data = {name: mc_summary(data[name], getattr(ref, name))
                for name in ("energy", "count", "memory")} | {
            "no_emission": mc_summary(data["count"][:, noemit_index] == 0, exact_none)}
        for name in ("energy", "count", "memory"):
            checks[key + "_" + name] = vectors_close(data[name], abs(getattr(ref, name)-getattr(coarse, name)))
        checks[key + "_no_emission"] = vectors_close(data["no_emission"])
        return data
    py = fields({name: getattr(sim, name) for name in ("energy", "count", "memory")}, "python")
    py["late_spectrum"] = late
    late_energy = mc_summary(sim.energy_spectrum, ref_energy_spectrum)
    py["late_energy_spectrum"] = late_energy
    checks["python_late_energy_spectrum"] = vectors_close(
        late_energy, abs(ref_energy_spectrum-coarse_energy_spectrum))
    checks["pathwise_energy_budget"] = bool(np.max(abs(sim.energy_spectrum.sum(axis=1)
                                                        + sim.energy[:, -1] - sim.energy[:, -2])) < 1e-12)
    checks["python_late_spectrum"] = vectors_close(late, abs(ref_spectrum-coarse_spectrum))
    timing["coupled_mc_s"] = time.perf_counter()-timer
    native = None
    if not args.no_native:
        timer = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="hawking-bench-") as build:
            executable = args.native
            if executable is None:
                executable = Path(build) / "hawking_sim"
                subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17",
                                str(ROOT/"cpp"/"hawking_sim.cpp"), "-o", str(executable)], check=True)
            native_arrays, command = native_sample(executable.resolve(), model, args.paths, seed+3)
            native = fields(native_arrays, "native")
            native["command"] = command
        timing["native_build_and_mc_s"] = time.perf_counter()-timer
    return {"model": params, "paths_per_ensemble": args.paths, "times": TIMES.tolist(),
            "no_emission_times": TIMES[noemit_index].tolist(),
            "seeds": {"scalar": seed, "coupled": seed+1, "cpp": seed+3},
            "energy_edges": EDGES.tolist(), "spectrum_window": TIMES[-2:].tolist(),
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "scipy": scipy.__version__, "python_mc_backend": args.backend},
            "scalar": scalar_data, "python": py, "native": native, "channel_cutoff": cutoff,
            "grid_refinement": grid, "checks": checks, "timing": timing}


def plot(result: dict, filename: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 3.55), layout="constrained")
    colors = ["#355777", "#A95838", "#268076", "#725C85"]
    tt = np.linspace(0, TIMES[-1], 150)
    ax.plot(tt, [scalar_series(t, 1) for t in tt], color=colors[0], label="Jump-process mean")
    ax.plot(tt, (1+10*tt/7)**(-0.4), "--", color=colors[1], label="Same-kernel continuous drift")
    eta = result["scalar"]["semiclassical_extrapolation"]["eta"]
    ax.plot(tt, 1/(1+eta*tt), "-.", color=colors[3], label=r"Semiclassical, $E_0/B=0.1$")
    sample = result["scalar"]["energy"]
    ax.errorbar(TIMES, sample["mean"], yerr=2*np.array(sample["se"]), fmt="o",
                color="black", ms=3, capsize=2, label="Monte Carlo ±2 SE")
    ax.set(xlabel=r"Time $\tau$", ylabel=r"Remaining energy $\langle E/E_0\rangle$",
           title="Single scalar channel")
    for (k, entry), color in zip(result["channel_cutoff"].items(), colors):
        bx.stairs(entry["spectrum"], EDGES, baseline=None, color=color, label=f"K = {k}",
                  linestyle={4:":", 8:"--", 16:"-.", 32:"-"}[int(k)])
    bx.set(xlabel=r"Emitted energy $\omega/E_0$", ylabel="Expected count per bin",
           title=r"Coupled model, $4 < \tau \leq 12$")
    for axis in (ax, bx):
        axis.spines[["top","right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=8)
    fig.savefig(filename)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare simulations with the master equation and analytic predictions.")
    parser.add_argument("--paths", type=int, default=30000)
    parser.add_argument("--cells", type=int, default=192)
    parser.add_argument("--seed", type=int, default=11803)
    parser.add_argument("--backend", choices=("numpy","numba"), default="numpy")
    parser.add_argument("--native", type=Path, help="Existing C++ executable (default: compile in tempdir)")
    parser.add_argument("--no-native", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT/"validation"/"results.json")
    parser.add_argument("--plot", type=Path, help="Write a figure in the format given by the extension")
    args = parser.parse_args()
    if args.paths < 2 or args.cells < 8:
        parser.error("Use at least two paths and eight energy cells.")
    result = run(args)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.plot:
        plot(result, args.plot)
    print(json.dumps(result["checks"]))
    if not all(result["checks"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
