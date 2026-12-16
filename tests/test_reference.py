"""Check 1:3 and 3:1 models against an independent equilibrium solve."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq

import bindfit.fitter
import bindfit.functions as fc

# Each species as (host count, guest count). Overall constants are cumulative
# products of the stepwise constants.
SPECIES = {
    "1to3": [(1, 1), (1, 2), (1, 3)],
    "3to1": [(1, 1), (2, 1), (3, 1)],
}


def solve_species(species, k, h0, g0):
    """Return free host, free guest and complex concentrations.

    Solves the host and guest mass balances with nested root searches in log
    space, independent of the polynomials in bindfit.functions.
    """
    beta = np.cumprod(k)

    def bound(g, h):
        return [b * h**n * g**m for (n, m), b in zip(species, beta)]

    if g0 == 0:
        return h0, 0.0, [0.0] * len(species)

    def free_host(g):
        def balance(log_h):
            h = np.exp(log_h)
            c = bound(g, h)
            return (
                h + sum(n * ci for (n, _), ci in zip(species, c)) - h0
            ) / h0

        log_h = brentq(balance, np.log(h0) - 80, np.log(h0) + 1e-9, xtol=1e-15)
        return np.exp(log_h)

    def guest_balance(log_g):
        g = np.exp(log_g)
        c = bound(g, free_host(g))
        return (g + sum(m * ci for (_, m), ci in zip(species, c)) - g0) / g0

    g = np.exp(
        brentq(guest_balance, np.log(g0) - 80, np.log(g0) + 1e-9, xtol=1e-15)
    )
    h = free_host(g)
    return h, g, bound(g, h)


def reference_rows(model, k, h0, g0):
    """Return free host and host bound in each species, one row each."""
    species = SPECIES[model]
    rows = []
    for a, b in zip(h0, g0):
        h, _, c = solve_species(species, k, a, b)
        rows.append([h] + [n * ci for (n, _), ci in zip(species, c)])
    return np.array(rows).T


def random_cases(seed, n):
    rng = np.random.default_rng(seed)
    cases = []
    for i in range(n):
        k = 10 ** rng.uniform([1, 0, 0], [6, 5, 5])
        if i % 2:
            # Constant host
            h0 = 10 ** rng.uniform(-5, -2) * np.ones(12)
            g0 = h0 * np.concatenate([[0], np.geomspace(0.05, 50, 11)])
        else:
            # Host diluted by guest titrant
            h0 = np.linspace(1e-3, 4e-4, 12)
            g0 = np.linspace(0, 5e-3, 12)
        cases.append((k, h0, g0))
    return cases


@pytest.mark.parametrize("model", ["1to3", "3to1"])
@pytest.mark.parametrize("k, h0, g0", random_cases(seed=1, n=20))
def test_species_match_reference(model, k, h0, g0):
    expect = reference_rows(model, k, h0, g0)

    uv, uv_molefrac = getattr(fc, f"uv_{model}")(list(k), (h0, g0))
    nmr, nmr_molefrac = getattr(fc, f"nmr_{model}")(list(k), (h0, g0))

    np.testing.assert_allclose(uv / h0, expect / h0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(uv_molefrac, expect / h0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(nmr, expect / h0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(nmr_molefrac, expect / h0, rtol=0, atol=1e-10)


@pytest.mark.parametrize("k, h0, g0", random_cases(seed=2, n=10))
def test_3to1_mirrors_1to3(k, h0, g0):
    # Swap host and guest. Skip the point with no guest, as 1:3 divides by it.
    h0, g0 = h0[1:], g0[1:]
    three_to_one, _ = fc.uv_3to1(list(k), (h0, g0))
    one_to_three, _ = fc.uv_1to3(list(k), (g0, h0))

    # 3:1 rows hold host bound in each species. Divide by host count to get
    # complex concentrations.
    complexes = three_to_one[1:] / np.array([[1], [2], [3]])
    np.testing.assert_allclose(
        complexes / h0, one_to_three[1:] / h0, rtol=0, atol=1e-10
    )


def make_titration(model, experiment, k, h0, g0, coefficients):
    """Make noise-free signals from the reference solve."""
    rows = reference_rows(model, k, h0, g0)
    counts = np.array([1] + [n for n, _ in SPECIES[model]])[:, np.newaxis]

    if experiment == "nmr":
        # Shift weighted by the fraction of host in each species
        signals = coefficients.T @ (rows / h0)
    else:
        # Absorbance from the concentration of each species
        signals = coefficients.T @ (rows / counts)

    data = pd.DataFrame(
        signals.T, columns=[f"y{i}" for i in range(signals.shape[0])]
    )
    data["Host"] = h0
    data["Guest"] = g0
    return data.set_index(["Host", "Guest"])


RECOVERY = {
    "1to3": {
        "k": np.array([1e4, 2e3, 5e2]),
        "h0": np.full(25, 1e-3),
        "g0": np.concatenate([[0], np.geomspace(1e-5, 5e-2, 24)]),
    },
    "3to1": {
        "k": np.array([1e5, 2e4, 5e3]),
        "h0": np.full(25, 1e-3),
        "g0": np.concatenate([[0], np.geomspace(1e-6, 5e-3, 24)]),
    },
}

COEFFICIENTS = {
    # Rows: free host, then each complex. Columns: signals.
    "nmr": np.array(
        [[7.0, 3.0, 1.0], [7.4, 2.5, 1.2], [8.0, 2.2, 1.6], [8.3, 2.6, 2.4]]
    ),
    "uv": np.array(
        [
            [200.0, 50.0, 10.0],
            [900.0, 400.0, 30.0],
            [400.0, 1500.0, 80.0],
            [1200.0, 700.0, 900.0],
        ]
    ),
}


@pytest.mark.parametrize("experiment", ["nmr", "uv"])
@pytest.mark.parametrize("model", ["1to3", "3to1"])
@pytest.mark.parametrize("normalise", [True, False])
def test_fit_recovers_constants(model, experiment, normalise):
    case = RECOVERY[model]
    data = make_titration(
        model,
        experiment,
        case["k"],
        case["h0"],
        case["g0"],
        COEFFICIENTS[experiment],
    )

    names = ["k11", "k12", "k13"]
    params = {
        name: {"init": float(value) * 1.5, "bounds": {"min": 0.0, "max": None}}
        for name, value in zip(names, case["k"])
    }

    function = fc.construct(f"{experiment}{model}", normalise=normalise)
    fitter = bindfit.fitter.Fitter(
        data, function, params=params, normalise=normalise
    )
    fitter.run_scipy(params, method="Nelder-Mead")

    assert fitter.params is not None
    found = [fitter.params[name]["value"] for name in names]
    np.testing.assert_allclose(found, case["k"], rtol=1e-3)
    np.testing.assert_allclose(
        fitter.fit, data.to_numpy().T, rtol=0, atol=1e-6
    )


@pytest.mark.parametrize("model", ["1to3", "3to1"])
@pytest.mark.parametrize("experiment", ["nmr", "uv"])
def test_normalisation_with_initial_complex(model, experiment):
    """Check normalised fits when first obs isn't just H"""
    case = RECOVERY[model]

    # Nonzero initial [G]
    h0 = np.linspace(1e-3, 5e-4, 25)
    g0 = np.linspace(1.5e-4, case["g0"][-1], 25)

    coefficients = COEFFICIENTS[experiment]
    data = make_titration(model, experiment, case["k"], h0, g0, coefficients)

    names = ["k11", "k12", "k13"] if model == "1to3" else ["k11", "k21", "k31"]

    params = {
        name: {"init": float(value) * 1.5}
        for name, value in zip(names, case["k"])
    }

    result = bindfit.fit_titration(
        data,
        experiment + model,
        params,
        normalise=True,
        method="L-BFGS-B",
    )

    assert isinstance(result, dict)

    # Check that inding constants and fits are recovered
    found = [result["fit"]["params"][name]["value"] for name in names]
    np.testing.assert_allclose(found, case["k"], rtol=1e-3)
    np.testing.assert_allclose(
        result["fit"]["y"], data.to_numpy().T, atol=1e-6
    )

    # UV-Vis models have concs in [H] equiv.
    # Convert reference to same basis
    if experiment == "uv":
        counts = np.array([1] + [n for n, _ in SPECIES[model]])[:, None]
        coefficients = coefficients / counts

    np.testing.assert_allclose(
        result["fit"]["coeffs"], coefficients, rtol=1e-3
    )
