"""Tests for resampling, confidence intervals and the bootstrap API."""

import numpy as np
import pandas as pd
import pytest

from bindfit import functions
from bindfit.bootstrap import Bootstrapper
from bindfit.fitter import Fitter
from test_fit import titration


METHODS = ["pairs", "residual", "wild", "gaussian"]


def nmr_data():
    return pd.read_csv("tests/nmr1to2/NMR1to2.csv").set_index(
        ["Host", "Guest"]
    )


def test_parallel_bootstrap():
    """Seed gives the same results with one or two workers"""
    data = nmr_data()
    params = {
        name: {"init": value, "bounds": {"min": 0.0, "max": None}}
        for name, value in [("k11", 1000), ("k12", 200)]
    }
    fitter = Fitter(data, functions.construct("nmr1to2"))
    fitter.run_scipy(params, method="L-BFGS-B", fit_options={"ridge": True})
    serial = Bootstrapper(fitter).run(method="pairs", n_samples=6, seed=42)
    parallel = Bootstrapper(fitter).run(
        method="pairs", n_samples=6, seed=42, n_jobs=2
    )

    assert serial.n_successful == parallel.n_successful == 6
    pd.testing.assert_frame_equal(serial.diagnostics, parallel.diagnostics)
    np.testing.assert_array_equal(serial.draws, parallel.draws)
    np.testing.assert_array_equal(serial.coeff_draws, parallel.coeff_draws)
    pd.testing.assert_frame_equal(serial.intervals, parallel.intervals)


@pytest.mark.parametrize("dilute", [False, True])
def test_resampling_keeps_concentrations(dilute):
    """Resampling preserves concentrations and raw signal shape."""
    data = titration(
        "nmr1to1", "none", {"k": 1000}, h0=np.linspace(1e-3, 8e-4, 20)
    )
    params = {"k": {"init": 1000, "bounds": {"min": 0.0, "max": None}}}
    fitter = Fitter(
        data, functions.construct("nmr1to1"), dilution_correction=dilute
    )
    fitter.run_scipy(params)
    original_data = data.copy()
    boot = Bootstrapper(fitter)
    sample = boot._sample_residual_columns(np.random.default_rng(42))
    assert sample.index.equals(data.index)
    assert sample.columns.equals(data.columns)
    pd.testing.assert_frame_equal(fitter.data, original_data)


def test_bootstrap_requires_fit():
    """An unfitted Fitter cannot be bootstrappd."""
    fitter = Fitter(nmr_data(), functions.construct("nmr1to2"))
    with pytest.raises(ValueError, match="Run the fitter"):
        Bootstrapper(fitter)
