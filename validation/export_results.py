import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scalar_data(report):
    from hawking_jumps import Model, simulate_path
    from hawking_jumps.forward import scalar_mean_energy
    from hawking_jumps.observables import scalar_continuous_drift, semiclassical_scalar_energy

    horizon = max(report["times"])
    ages = np.linspace(0, horizon, 241)
    ratio = report["scalar"]["semiclassical_extrapolation"]["E0_over_B"]
    exact = scalar_mean_energy(ages)
    drift = scalar_continuous_drift(ages)
    semiclassical = semiclassical_scalar_energy(ages, ratio)
    curves = [
        {"tau": t, "exact": e, "drift": d, "semiclassical": s}
        for t, e, d, s in zip(ages, exact, drift, semiclassical, strict=True)
    ]
    traces = []
    for seed in range(12300, 12312):
        path = simulate_path(Model.scalar(), horizon, seed=seed)
        steps = [{"tau": t, "energy": e} for t, e in zip(path.time, path.energy, strict=True)]
        if steps[-1]["tau"] < horizon:
            steps.append({"tau": horizon, "energy": steps[-1]["energy"]})
        traces.append({"seed": seed, "steps": steps})
    scalar = report["scalar"]["energy"]
    samples = [{"tau": t, "energy": e, "se": se}
               for t, e, se in zip(report["times"], scalar["mean"], scalar["se"], strict=True)]
    np.testing.assert_allclose(scalar_mean_energy(report["times"]), scalar["reference"])
    return {"curve": curves, "traces": traces, "mc": samples, "E0_over_B": ratio}


def tower_data(report):
    rows = []
    for i, age in enumerate(report["times"]):
        reference = {}
        python, cpp = {}, {}
        for key in ("energy", "count", "memory"):
            reference[key] = report["python"][key]["reference"][i]
            for target, backend in ((python, "python"), (cpp, "native")):
                target[key] = report[backend][key]["mean"][i]
                target[key + "_se"] = report[backend][key]["se"][i]
        rows.append({"tau": age, "reference": reference, "python": python, "cpp": cpp})
    return {"rows": rows, "paths": report["paths_per_ensemble"], "model": report["model"],
            "reference_K": 32, "reference_grid_nodes": report["grid_refinement"]["fine_cells"]}


def window_data(report, deep):
    from hawking_jumps import Model, simulate

    params = report["model"]
    model = Model(**params)
    early_draws = simulate(model, report["times"], report["paths_per_ensemble"],
                               seed=report["seeds"]["coupled"], backend="numpy",
                               spectrum_edges=report["energy_edges"],
                               spectrum_start=report["spectrum_window"][0])
    windows = []
    for name in ("early", "deep"):
        if name == "early":
            source = report["channel_cutoff"]
            edges = report["energy_edges"]
            start, end = report["spectrum_window"]
            nodes = report["grid_refinement"]["fine_cells"]
            grid_count = report["grid_refinement"]["late_spectrum_bin_l1"]
            grid_energy = report["grid_refinement"]["late_energy_spectrum_bin_l1"]
            bin_counts = report["python"]["late_spectrum"]
            bin_energy = report["python"]["late_energy_spectrum"]
            energy_field, count_field = "released_energy_by_bin", "spectrum"
            energy_l1_field, count_l1_field = "energy_bin_l1_vs_K32", "bin_l1_vs_K32"
            e_bound, p_bound = "energy_bin_l1_bound_vs_infinite", "path_bound_by_t12"
            totals = {}
            for key, draws, validated in (("energy", early_draws.energy_spectrum, bin_energy),
                                          ("count", early_draws.spectrum, bin_counts)):
                np.testing.assert_allclose(draws.mean(axis=0), validated["mean"], rtol=0, atol=1e-13)
                values = draws.sum(axis=1)
                totals[key] = values.mean()
                totals[key + "_se"] = values.std(ddof=1) / np.sqrt(values.size)
        else:
            source = deep["late_spectrum"]
            edges = deep["energy_edges"]
            start, end = deep["times"]
            nodes = deep["cells"]
            grid_energy, grid_count = deep["grid_l1_energy"], deep["grid_l1_count"]
            bin_counts, bin_energy = deep["mc_by_bin_count"], deep["mc_by_bin_energy"]
            energy_field, count_field = "energy", "counts"
            energy_l1_field, count_l1_field = "energy_l1_vs_K32", "count_l1_vs_K32"
            e_bound, p_bound = "energy_l1_bound_vs_infinite", "path_tv_bound_vs_infinite"
            totals = {}
            for key in ("count", "energy"):
                totals[key] = deep[f"mc_{key}_window"]["mean"]
                totals[key + "_se"] = deep[f"mc_{key}_window"]["se"]
        ref_energy = sum(source["32"][energy_field])
        rows = []
        for k, raw in sorted(source.items(), key=lambda item: int(item[0])):
            energy_bins, count_bins = raw[energy_field], raw[count_field]
            energy = sum(energy_bins)
            rows.append({"K": int(k), "energy_bins": energy_bins, "count_bins": count_bins,
                         "energy": energy, "count": sum(count_bins),
                         "relative_energy_difference": (energy-ref_energy)/ref_energy,
                         "energy_l1_vs_K32": raw[energy_l1_field],
                         "count_l1_vs_K32": raw[count_l1_field],
                         "energy_l1_bound_vs_infinite": raw[e_bound],
                         "path_tv_bound_vs_infinite": raw[p_bound]})
        full_mc = {"energy_bins": bin_energy["mean"], "energy_bin_se": bin_energy["se"],
                   "count_bins": bin_counts["mean"], "count_bin_se": bin_counts["se"], **totals}
        windows.append({"id": name, "start": start, "end": end, "edges": edges,
                        "grid_nodes": nodes, "reference_K": 32, "grid_l1_energy": grid_energy,
                        "grid_l1_count": grid_count, "rows": rows, "full_mc": full_mc})
    return windows


def main():
    parser = argparse.ArgumentParser(description="Export scalar trajectories, benchmark results and spectra as JSON.")
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, required=True, help="destination JSON file")
    args = parser.parse_args()
    project = args.project.resolve()
    sys.path.insert(0, str(project / "src"))
    validation = project / "validation"
    report = load(validation / "results.json")
    deep = load(validation / "deep_window.json")
    data = {"schema_version": 1, "scalar": scalar_data(report), "tower": tower_data(report),
            "windows": window_data(report, deep)}
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    args.out.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
