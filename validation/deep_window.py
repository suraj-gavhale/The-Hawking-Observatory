from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from benchmark import ROOT, mc_summary
from hawking_jumps.forward import path_tail_bound, solve_forward
from hawking_jumps.model import Model
from hawking_jumps.simulate import simulate


def run(paths: int, cells: int, seed: int) -> dict:
    model = Model()
    times = np.array([100., 1000.])
    edges = np.array([0., 1/64, 1/32, 1/16, 1/8, 1.])
    def forward(k, nodes):
        return solve_forward(model, times, channels=k, cells=nodes, spectrum_edges=edges)
    fits = {k: forward(k, cells) for k in (4, 8, 16, 32)}
    ref = fits[32]
    coarse = forward(32, cells//2)
    def window(fit, name):
        s = getattr(fit, name)
        return s[-1] - s[0]
    summaries = {}
    for k, solution in fits.items():
        energy = window(solution, "energy_spectrum")
        count = window(solution, "spectrum")
        summaries[k] = {"counts": count.tolist(), "energy": energy.tolist(),
                        "sum_count": float(count.sum()), "sum_energy": float(energy.sum()),
                        "energy_l1_vs_K32": float(abs(energy-window(ref,"energy_spectrum")).sum()),
                        "count_l1_vs_K32": float(abs(count-window(ref,"spectrum")).sum()),
                        "energy_l1_bound_vs_infinite": min(2., 3.5*max(model.q)**k),
                        "path_tv_bound_vs_infinite": path_tail_bound(model, times[-1], k)}
    sim = simulate(model, times, paths, seed=seed, spectrum_edges=edges, spectrum_start=times[0])
    def delta_grid(name):
        return float(abs(window(ref, name)-window(coarse, name)).sum())
    def aggregate(name):
        values = getattr(sim, name).sum(axis=1)
        target = window(ref, name).sum()
        return {"mean": float(values.mean()), "se": float(values.std(ddof=1)/np.sqrt(paths)),
                "reference": float(target),
                "pass_5se_plus_grid_shift": bool(abs(values.mean()-target)
                                                 <= 5*values.std(ddof=1)/np.sqrt(paths)+delta_grid(name))}
    return {"times": times.tolist(), "energy_edges": edges.tolist(), "cells": cells,
            "coarse_cells": cells//2, "seed": seed, "paths": paths,
            "full_energy_ensemble": mc_summary(sim.energy,ref.energy),
            "full_count_ensemble": mc_summary(sim.count,ref.count),
            "late_spectrum": summaries, "grid_l1_energy": delta_grid("energy_spectrum"),
            "grid_l1_count": delta_grid("spectrum"),
            "mc_count_window": aggregate("spectrum"), "mc_energy_window": aggregate("energy_spectrum"),
            "mc_by_bin_count": mc_summary(sim.spectrum, window(ref,"spectrum")),
            "mc_by_bin_energy": mc_summary(sim.energy_spectrum,window(ref,"energy_spectrum"))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure the emitted spectrum in a late observation window.")
    parser.add_argument("--paths", type=int, default=30000)
    parser.add_argument("--cells", type=int, default=192)
    parser.add_argument("--seed", type=int, default=11903)
    parser.add_argument("--out", type=Path, default=ROOT/"validation"/"deep_window.json")
    args = parser.parse_args()
    if args.paths < 2 or args.cells < 8:
        parser.error("Use at least two paths and eight energy cells.")
    result = run(args.paths, args.cells, args.seed)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(result["mc_count_window"], result["mc_energy_window"])
    if not all(result[key]["pass_5se_plus_grid_shift"]
               for key in ("mc_count_window","mc_energy_window")):
        raise SystemExit(1)
