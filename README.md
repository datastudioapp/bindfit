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
