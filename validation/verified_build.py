from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Verify symbolic identities and build both numerical kernels.")
    parser.add_argument("--engine", choices=("wolfram", "sympy"), default="wolfram")
    parser.add_argument("--output", type=Path, default=ROOT / "build" / (
        "hawking_sim.exe" if os.name == "nt" else "hawking_sim"))
    args = parser.parse_args()
    if args.engine == "wolfram":
        wolfram = shutil.which("wolframscript")
        if wolfram is None:
            parser.error("wolframscript is unavailable. Use --engine sympy for the independent checks.")
        command = [wolfram, "-file", str(ROOT / "symbolic" / "verify.wls")]
    else:
        command = [sys.executable, str(ROOT / "symbolic" / "verify.py")]
    subprocess.run(command, check=True)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        candidate = Path(temporary) / output.name
        subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17",
                        str(ROOT / "cpp" / "hawking_sim.cpp"), "-o", str(candidate)], check=True)
        subprocess.run([str(candidate), "--paths", "1", "--times", "0,1"], check=True,
                       stdout=subprocess.DEVNULL)
        sys.path.insert(0, str(ROOT / "src"))
        import numpy as np
        from hawking_jumps import Model, simulate
        sample = simulate(Model(), [0., 1.], 32, backend="numba", seed=582,
                          spectrum_edges=[0., 1.])
        np.testing.assert_allclose(sample.energy[:, -1] + sample.energy_spectrum[:, 0], 1.)
        candidate.replace(output)
    print(f"{args.engine} and Numba checks passed. Built {output}.")


if __name__ == "__main__":
    main()
