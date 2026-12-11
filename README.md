# Bindfit: A binding constant fitting library for Python

Bindfit fits binding constants to NMR and UV titrations. It also fits aggregation constants
to dilution data and IC50 values to dose response data.

## Installing

```bash
pip install bindfit
```

## Fitting a titration

`fit_titration()` takes a DataFrame indexed by host and guest concentrations in M, with one
column for each signal:

```python
import pandas as pd
from bindfit import fit_titration

data = pd.read_csv("titration.csv").set_index(["Host", "Guest"])
result = fit_titration(data, "nmr1to1", {"k": {"init": 100.0}})

print(result["fit"]["params"]["k"]["value"])
```

The result holds the fitted constants and coefficients, the quality of fit and a smooth
curve for plotting.

| Model | Constants |
| --- | --- |
| `nmr1to1`, `uv1to1` | `k` |
| `nmr1to2`, `uv1to2` | `k11`, `k12` |
| `nmr2to1`, `uv2to1` | `k11`, `k21` |
| `nmr1to3`, `uv1to3` | `k11`, `k12`, `k13` |
| `nmr3to1`, `uv3to1` | `k11`, `k21`, `k31` |

The `stat` and `noncoop` flavours take only `k11`. `fit_aggregation()` and `fit_ic50()` work
in the same way - their docstrings list the models and constants.

### Bounds and log space

Each constant takes optional bounds, e.g. `{"k": {"init": 100.0, "bounds": {"min": 0.0, "max":
1e6}}}`. The default is a lower bound of 0 and no upper bound. CoEK's `rho` defaults to 0 to 1,
and IC50 constants have no bounds.

Binding and aggregation constants are fitted as their natural log, so they stay above 0. A lower
bound of 0 or less has no effect. A constant with an initial value of 0 or less is fitted
linearly - Nelder-Mead moves it above 0, but L-BFGS-B cannot and raises `ValueError`. IC50 constants are always linear. Fitted values and errors are linear in all cases. Pass
`log_space=False` to fit all constants linearly.

### Convergence

`result["fit"]["success"]` and `result["fit"]["message"]` hold the optimiser's own report.
Nelder-Mead runs to a tolerance of 1e-18, so it often stops at its limit of 200 evaluations for
each constant and reports `success` as `False`, with the message "Maximum number of function
evaluations has been exceeded".

L-BFGS-B stops when an iteration lowers the SSR by at most 1e-10 of its value, or when its slope
is at most 1e-6 of its value per unit of each parameter. For a constant fitted as its log, that is a
1% change that changes the SSR by at most 1e-8 of its value. The SSR is scaled to its value
at the start, and a second run from the end of the first makes both tests relative to the SSR at
the optimum. So the result does not depend on the scale of the data. Below 1e-8 of the sum of
squares of the data, the tests are relative to that amount. A `False` from L-BFGS-B, e.g. with an
"ABNORMAL" message, means the fit stopped early, usually where the data do not fix a constant.

The model or the linear solve can fail for extreme constants, e.g. when KE overflows. The fit
then treats the SSR as infinite and moves away. If no constants give a finite SSR, the fit raises
`ValueError`. Data and concentrations must be finite.

Errors are `None` when they cannot be found, e.g. when a constant has no effect on the fit.

## Development environment setup with venv

```
# Create and activate venv
python -m venv .venv
source .venv/bin/activate

# Install requirements
./install_dev_requirements.sh

# Set up pre-commit pipeline
pre-commit install
pre-commit run
```

## Development environment setup with Flake

```
direnv allow
```

### Testing

```bash
pytest
```

Warnings count as errors in the tests.

### Deploying to PyPI

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade build twine
python -m build  # Generate distribution archives
python -m twine upload --repository pypi dist/*  # Upload distribution archives
```
