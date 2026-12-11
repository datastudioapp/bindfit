"""Check the optimiser near bounds, at zero and with saturated constants."""

import numpy as np
import pandas as pd
import pytest

import bindfit
import bindfit.fitter
import bindfit.functions as fc
from test_fit import TRUE_CONSTANTS, aggregation_nmr, titration


@pytest.mark.parametrize(
    "model, params",
    [
        ("nmr1to1", [0.0]),
        ("uv1to1", [-1.0]),
        ("nmr1to2", [1e3, 0.0]),
        ("uv2to1", [0.0, 1e2]),
        ("nmr1to3", [1e3, 1e2, -1.0]),
        ("uv3to1", [1e3, 1e2, 0.0]),
        ("nmrdimer", [0.0]),
        ("uvcoek", [1e3, -0.5]),
        ("nmr1to1", [np.nan]),
        ("nmr1to1", [np.inf]),
    ],
)
def test_objective_is_infinite_for_constant_of_zero_or_less(model, params):
    data = titration("nmr1to1", "none", TRUE_CONSTANTS["1to1"])
    x = np.transpose(np.asarray(list(data.index.to_numpy())))
    y = np.transpose(data.to_numpy())

    ssr = fc.construct(model).objective(np.array(params), x, y, scalar=True)

    assert ssr == np.inf
