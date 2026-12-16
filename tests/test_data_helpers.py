"""Check data helpers and Monte Carlo errors."""

import numpy as np
import pandas as pd

import bindfit.fitter
import bindfit.functions as fc
import bindfit.helpers as helpers

DATA = np.array([[1.0, 2.0, 4.0], [10.0, 7.0, 5.0]])


def test_normalise_subtracts_first_value():
    np.testing.assert_array_equal(
        helpers.normalise(DATA), [[0.0, 1.0, 3.0], [0.0, -3.0, -5.0]]
    )


def test_denormalise_adds_first_value_back():
    norm = helpers.normalise(DATA)
    np.testing.assert_array_equal(helpers.denormalise(DATA, norm), DATA)


def test_scaled_normalisation():
    """Check normalisation when concentration scales"""
    scale = np.array([1.0, 0.5, 0.25])
    norm = helpers.normalise(DATA, scale)

    np.testing.assert_array_equal(norm, [[0.0, 1.5, 3.75], [0.0, 2.0, 2.5]])
    np.testing.assert_array_equal(helpers.denormalise(DATA, norm, scale), DATA)


def test_dilute_scales_by_host_ratio():
    h0 = np.array([2.0, 1.0, 0.5])
    np.testing.assert_array_equal(
        helpers.dilute(h0, DATA), [[1.0, 1.0, 1.0], [10.0, 3.5, 1.25]]
    )


def test_monte_carlo_gives_error_for_each_constant():
    data = pd.read_csv("tests/nmr1to1/NMR1to1.csv").set_index(
        ["Host", "Guest"]
    )
    params = {"k": {"init": 300.0, "bounds": {"min": 0.0, "max": None}}}
    function = fc.construct("nmr1to1")
    fitter = bindfit.fitter.Fitter(data, function, params=params)
    fitter.run_scipy(params, method="L-BFGS-B")

    np.random.seed(0)
    result = fitter.calc_monte_carlo(3, [0.01, 0.01], 0.005, method="L-BFGS-B")

    lower, upper = result["k"]["mc"]
    assert np.isfinite([lower, upper]).all()
    assert lower <= upper
