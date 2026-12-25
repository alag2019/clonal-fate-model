# Clonal fate model of stem cells

Estimate from clone sizes how often stem cells divide and whether they renew more often than they are lost.

![Output of the example](example.png)

## Background

In lineage tracing, single cells are labelled and the size of their clones is counted later. The model lets a stem cell divide into two stem cells, one of each kind, or two committed cells, which later move up and are shed. The exact distribution of clone sizes follows from generating functions and a Fourier transform, so parameters can be fitted by maximum likelihood without long simulations.

## Requirements

Python 3.9 or newer with NumPy (tested with Python 3.12.10, NumPy 2.5.5 and SciPy 1.18.1). Matplotlib is needed only for the figure.

SciPy is needed as well.

## How to run

1. Download this repository and open a terminal in it.
2. Type:

```
pip install numpy scipy matplotlib
python test_tool.py      # checks the installation, prints PASS
python run_example.py    # runs the example and draws the figure
```

## Files

| File | Content |
|---|---|
| `clonal_fate.py` | Stochastic stem-cell fate model: exact clone-size distributions, simulation and fitting. |
| `run_example.py` | Example that draws the figure above |
| `test_tool.py` | Checks; prints PASS |

## Functions: inputs and outputs

```text
generating_function(p, t, zS, zB, zC, dt=0.05)
    E[zS^S zB^B zC^C] at time t for clones that start from one S cell and from one B cell.

clone_distribution(p, t, nb=40, nc=40, rho=1.0)
    Probability P[basal, suprabasal] at time t, sizes 0..nb-1 and 0..nc-1.

    rho is the chance that the labelled founder was a stem cell (otherwise a B cell). P[0, 0]
    is the chance that the clone has died out. nb and nc must exceed the largest clones.

simulate(p, t, clones, seed=0, rho=1.0)
    Direct stochastic simulation; returns S, B, C (one row per clone) at time t.

log_likelihood(p, groups, rho=1.0)
    Log-likelihood of surviving clones; groups = list of (time, basal, suprabasal) arrays.

fit(groups, start, balanced=False, rho=1.0)
    Maximum-likelihood parameters (order NAMES).

    balanced=True forces pR = pX, i.e. a stem-cell number that is constant on average.
    Returns parameters, log-likelihood and number of free parameters.
```

## Checks

`test_tool.py` checks: Exact extinction probabilities of birth-death processes, exact mean cell numbers, the full distribution against 40 000 simulated clones, and recovery of the net renewal from simulated data.

## Limits

All cells act independently with constant rates. The example uses simulated clones only; no measurements are included. The example takes about a minute.

## Origin

- Author: G. Alagappan
- Original codes: 2026-10-04 to 2026-10-15
- Rewritten, documented and tested as a stand-alone tool in December 2026.

## Authors and dates

Author: G. Alagappan. Original codes 2026-10-04 to 2026-10-15; rewritten or packaged in December 2026.

## Please cite

No publication of the author on this topic was found. If you use this code, please cite this repository: G. Alagappan, "Clonal fate model of stem cells", with the year and the web address of the repository.

## Licence

No licence has been chosen yet. Please ask the author before you reuse or redistribute this code.
