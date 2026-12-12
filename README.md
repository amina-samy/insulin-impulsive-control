# Code for "Impulsive Optimal Control of Type 1 Diabetes: Extending the Bergman Model with Meal Absorption Dynamics"

Python code that reproduces the numerical results of Section VII of the article (Tables 1 to 17, Figures 1 to 6) and the
numerical checks quoted in the text. Authors: A. Essamy, S. Salwahan, A. Tridane, H. Ferjouchia. Licence: MIT.

## Files

| File | Role |
|---|---|
| `bergman_impulsive.py` | Library: model (G, X, I, m) with impulsive injections, cost, exact adjoint gradient, gradient by forward sensitivities, optimisation, periodic orbit and periodic gradient, monodromy matrix (Floquet), clinical indices, virtual population, and the extensions of Section VII (subcutaneous depot, glucose-triggered rescue rule, basal-insulin mismatch, discretised infusion) |
| `run_all.py` | Reproduces the numbers of Sections VII-A to VII-P except the independent simulator, prints them, writes `results.txt`, and draws Figures 1 to 5 |
| `make_figures.py` | Plotting code called by `run_all.py` |
| `validate_uva_padova.py` | Independent validation on the ten adult patients of simglucose (Section VII-J, Table 10, Figure 6); writes `results_uva_padova.txt` |
| `results.txt`, `results_uva_padova.txt` | Logs of the reference runs |
| `requirements.txt`, `requirements_uva_padova.txt` | Pinned versions |
| `CITATION.cff`, `LICENSE` | Citation and licence |

## Installation

```
python -m pip install -r requirements.txt           # numpy 2.5.3, scipy 1.18.1, matplotlib 3.11.2, pandas 3.0.5
```
Tested with Python 3.13 on Linux. Only `validate_uva_padova.py` needs simglucose:
```
python -m pip install --no-deps simglucose==0.2.11
python -m pip install -r requirements_uva_padova.txt   # setuptools < 81, which provides pkg_resources
```
`--no-deps` is needed because the metadata of simglucose pins `gym==0.9.4`, which does not build on recent Python
versions. Only the patient model of simglucose is used and it does not import gym: the script replaces the missing
module by an empty stub. Version used in the article: simglucose 0.2.11.

## Running

```
python run_all.py                  # everything except Table 10 (about 35 min on two cores); figures in ./figures
python run_all.py --list           # list the 13 sections
python run_all.py --section 5 8    # only some sections
python run_all.py --no-figures     # numbers only
python run_all.py --show           # also open the figure windows
python run_all.py --outdir DIR     # folder for the figures
python validate_uva_padova.py      # Table 10 and Figure 6 (about 10 min after the first simulation; results cached in ./uva_cache)
```
Section runs write `results_sections_<numbers>.txt`; only a full run writes `results.txt`.
All random numbers are seeded (`population(..., seed=0)` unless stated; seeds 0 to 5 for the stability check; `numpy.random.default_rng(0)` for the 60 random starts).

## Where each number of the article is computed

| Article | Content | Script and section |
|---|---|---|
| VII-A, Table 1 | Parameters, schedule, weights | `PHYS`, `WEIGHTS`, `NOMINAL` in `bergman_impulsive.py` |
| VII-A | Bedtime slot: κ4* = 0, and κ4* = 1.6 with a 45 g snack at 23:10 | `run_all.py --section 13` |
| VII-B, Table 2, Remark VII.3 | Optimal doses, KKT residual, finite-difference check, Hessian eigenvalues, six starts, 60 random starts, other solvers, smoothing, forward-backward sweep | `--section 1` |
| VII-C, Tables 3 and 17, Fig. 1 | Nominal day, doses per gram, clinical indices | `--section 2` |
| VII-D, Table 4 | Floquet multipliers, closed form against numerical monodromy | `--section 4` |
| V-E, V-F, VI-C | Periodic orbit, periodic cost, exact periodic gradient (checked against finite differences) | `--section 4` |
| VII-E, Table 5, Fig. 2 | Subcutaneous absorption delay | `--section 5` |
| VII-F, Fig. 3 | Convergence to the periodic orbit, constant C | `--section 4` |
| VII-G, Table 6, Fig. 4 | 300 virtual patients, seeds 0 to 5 | `--section 6` |
| VII-H, Tables 7 and 8, Fig. 5 | Dosing errors, skipped and delayed meals, p3 multiplied, w_hypo = 0 | `--section 3` |
| VII-I, Table 9 | Four pulses against discretised infusion (Δ = 30 and 10 min) | `--section 7` |
| VII-J, Table 10, Fig. 6 | Independent simulator, ten adult patients | `validate_uva_padova.py` |
| VII-K, Tables 11 and 12 | Lead time, meal shifts, population with ±60 min jitter | `--section 8` |
| VII-L, Table 13 | Glucose-based rescue rule, thresholds 90 and 70, population | `--section 9` |
| VII-M, Table 14 | Basal-insulin mismatch | `--section 10` |
| VII-N, Table 15 | Design target below 180 mg/dL, 300 patients | `--section 11` |
| VII-O, Table 16 | Insulin-independent clearance divided by 2, 4, 8; conversion to units | `--section 12` |

The figures are redrawn from the same numbers; their layout and styling are not claimed to be those of the printed figures.

## Using the library

```python
from bergman_impulsive import *
r = optimise([7, 10, 5, 0], method="SLSQP", maxiter=300)   # optimal doses
kappa = r.x                                                # [7.1074, 10.718, 5.2903, 0.]
print(cost(kappa), day_indices(kappa))                     # J and TIR/TAR/TBR/peak/nadir
g, _ = gradient_adjoint(kappa)                             # rho * kappa_j + lambda_3(t_j)
sc = NOMINAL.with_phys(p3=4 * PHYS["p3"])                  # patient with p3 multiplied by 4
print(day_indices(kappa, sc))
print(day_indices(kappa, Scenario(ka=0.02)))               # first-order subcutaneous depot
```
A meal, an injection time or a cost weight is changed with `Scenario(carbs=(...), meal_t=(...), inj_t=(...), w={...})`.
Units: G mg/dL, X 1/min, I mU/L, time in minutes; doses κ in mU/L (plasma jump). `doses_in_units` converts to insulin units as in Table 16.

## Reproducibility notes

- The numbers of Tables 1 to 8 and 11 to 17 printed by `run_all.py` can be compared with the article one by one. Table 9 (discretised infusion) has a flat
  optimum: the script finds costs J = 171.69 (Delta = 30 min) and 170.5 (Delta = 10 min), equal to or slightly below the tabulated values, and the
  total dose, number of active slots and lowest glucose of these near-equivalent solutions differ by a few per cent.
- Table 16, last column (clearance divided by 8): the script gives D = (4.9, 6.2, 4.3) U and TIR = 99.5 %.
- Table 10: the two reference rows (no insulin; carbohydrate rule) and the day-1 median of the rule are reproduced exactly by `validate_uva_padova.py`.
  For the model-based row the script gives median TIR 96.0 %, one patient with TBR above zero out of ten, and a design better than the rule in two
  patients out of ten, as in the article; its interquartile range, the lowest glucose, the ratio of daily doses to the rule's, the identification error
  and the day-1 median differ somewhat from the article, because the numerical details of the identification step (starting values, solver settings) are
  those of this script. The exact values it produces are in `results_uva_padova.txt`.
- Iteration counts of the solvers (Table 2, Remark VII.3) depend on the starting vector, the tolerances and the scipy version; the doses do not.
  L-BFGS-B with scipy's defaults from (20, 20, 20, 20) takes 33 iterations, as in Table 2.
- Wall-clock times printed in the logs depend on the machine.
