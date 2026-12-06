# The Hawking Observatory

## First run

From this directory, using Python 3.10 or later, install the package and sample the leading Schwarzian scalar model. The command prints JSON with ensemble means and standard errors.

```sh
python -m pip install .
hawking-jumps simulate --scalar --paths 10000 --times 0,4,12 --seed 42
```

The exact model prediction for the mean remaining energy at time 12 is **0.197032** in units of the initial excess energy. Each simulated path cools in discrete jumps. Time is measured in units of the initial scalar mean waiting time.

## The models

In the scalar model, the emission rate scales as the remaining excess energy to the power 5/2. Each emission retains a fraction drawn from a beta distribution with parameters 3/2 and 2. The model uses the leading neutral, massless spherical scalar emission law at fixed charge deep in the Schwarzian regime. The emission rates and scalar energy evolution are described by [Brown et al.](https://arxiv.org/abs/2411.03447) and [Biggs](https://arxiv.org/abs/2503.02051).

The default model extends the scalar baseline with two internal states and countably many emission channels. All channels draw from the same energy. An odd channel index flips the internal state and affects subsequent emissions. The joint dynamics are Markovian. Because the hidden state affects the rates, two histories ending at the same energy can have different probabilities for the next emission. The channel couplings and switching rules are phenomenological.

## Reproduce the coupled model benchmark

Install the optional Numba, plotting and symbolic dependencies. The native benchmarks also require a C++17 compiler.

```sh
python -m pip install ".\\\\\\\[fast,research]"
hawking-jumps simulate --backend numba --times 0,4,12 --window-start 4 --paths 30000 --seed 11805
hawking-jumps forward --channels 32 --cells 192 --times 0,4,12
hawking-jumps converge --weighting energy --times 0,4,12
```

|***Observable at time 12***|***Forward equation, 32 channels and 192 nodes***|***Numba, 30,000 trajectories***|
|-|-:|-:|
|Mean remaining energy / initial excess energy|0.158877|0.158469 ± 0.000644|
|Mean emission count|1.689981|1.68873 ± 0.00397|

Uncertainties are one Monte Carlo standard error. Event times are sampled directly with competing exponential clocks or by thinning. The forward solver discretises the energy axis and uses SciPy’s adaptive Radau integrator. The convergence diagnostic varies the grid and channel cutoff separately. The analytical channel bound holds at every time. At very late times, two finite grids can both lose resolution as the energy approaches zero and can report spurious convergence.

The following commands regenerate the cross language comparison and the late window benchmark. Between times 100 and 1000, the full-channel Monte Carlo emits **0.0403212 ± 0.0002767** of the initial excess energy. The 32 channel forward solver gives **0.0402802**.

```sh
python validation/benchmark.py --paths 30000 --cells 192 --plot validation/benchmark.pdf
python validation/deep\\\\\\\_window.py
```

## Verification and outputs

```sh
python -m unittest discover -s tests
python cpp/test\\\\\\\_native.py
python validation/export\\\\\\\_results.py --out observations.json
```

The JSON export contains scalar trajectories, ensemble comparisons and spectra for two observation windows. The C++17 simulator writes trajectory snapshots and individual emissions as CSV. To verify the symbolic identities before building the C++ and Numba kernels, use either of these commands. The first requires WolframScript and the second uses SymPy.

```sh
python validation/verified\\\\\\\_build.py --engine wolfram
python validation/verified\\\\\\\_build.py --engine sympy
```

## Citation and licence

Suraj Gavhale, *The Hawking Observatory*, version 1.2.7. The project is released under the MIT licence.

