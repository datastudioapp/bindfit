"""Check the fit_titration, fit_aggregation and fit_ic50 entry points."""

import copy

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import curve_fit

import bindfit
import bindfit.functions as fc

TRUE_CONSTANTS = {
    "1to1": {"k": 1e3},
    "1to2": {"k11": 1e3, "k12": 2e2},
    "2to1": {"k11": 1e3, "k21": 2e2},
    "1to3": {"k11": 1e4, "k12": 2e3, "k13": 5e2},
    "3to1": {"k11": 1e5, "k21": 2e4, "k31": 5e3},
}


def titration(model, flavour, constants, h0=None, normalised=False):
    """Make noise-free signals from the model function itself.

    With normalised, make signals as the first reading plus the change from
    each complex. This is the form that normalised fits use.
    """
    if h0 is None:
        h0 = np.full(20, 1e-3)
    g0 = np.concatenate([[0], np.geomspace(1e-5, 5e-2, len(h0) - 1)])
    f = getattr(fc, f"{model[:-4]}_{model[-4:]}")
    rows, _ = f([constants[n] for n in sorted(constants)], (h0, g0), flavour=flavour)

    rng = np.random.default_rng(0)
    if model.startswith("nmr"):
        coeffs = rng.uniform(1, 9, (rows.shape[0], 3))
    else:
        coeffs = rng.uniform(100, 2000, (rows.shape[0], 3))
    if normalised:
        signals = coeffs[:1].T + coeffs[1:].T @ rows[1:]
    else:
        signals = coeffs.T @ rows

    data = pd.DataFrame(signals.T, columns=["a", "b", "c"])
    data.index = pd.MultiIndex.from_arrays([h0, g0], names=["Host", "Guest"])
    return data


def initial(constants, scale=1.5):
    return {name: {"init": value * scale} for name, value in constants.items()}


def assert_plain(value, path="result"):
    """Check a result holds only plain values and float arrays."""
    if isinstance(value, dict):
        for key, item in value.items():
            assert isinstance(key, str), path
            assert_plain(item, f"{path}[{key!r}]")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            assert_plain(item, f"{path}[{i}]")
    elif isinstance(value, np.ndarray):
        assert value.dtype == float, path
    else:
        assert value is None or type(value) in (bool, int, float, str), path


def assert_curve_meets_fit(result):
    # The curve runs from the data point with the lowest x to the highest
    if "equivalents" in result["curve"]:
        x = result["guest"] / result["host"]
    elif "host" in result["curve"]:
        x = result["host"]
    else:
        x = result["log_concentrations"]
    y = result["fit"]["y"]
    values = result["curve"]["values"]
    np.testing.assert_allclose(values[:, 0], y[:, np.argmin(x)], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(values[:, -1], y[:, np.argmax(x)], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("normalise", [True, False])
@pytest.mark.parametrize("experiment", ["nmr", "uv"])
@pytest.mark.parametrize("stoichiometry", list(TRUE_CONSTANTS))
def test_titration_recovers_constants(stoichiometry, experiment, normalise):
    model = f"{experiment}{stoichiometry}"
    true = TRUE_CONSTANTS[stoichiometry]
    data = titration(model, "none", true)

    result = bindfit.fit_titration(data, model, initial(true), normalise=normalise)

    for name, value in true.items():
        assert result["fit"]["params"][name]["value"] == pytest.approx(value, rel=1e-3)
    assert_curve_meets_fit(result)
    assert_plain(result)
    assert result["curve"]["molefracs"].shape == (len(true) + 1, 500)
    assert len(result["curve"]["species"]) == len(true) + 1


FLAVOUR_CASES = [
    ("1to2", "add", {"k11": 1e3, "k12": 2e2}),
    ("2to1", "add", {"k11": 1e3, "k21": 2e2}),
    ("1to2", "stat", {"k11": 1e3}),
    ("2to1", "stat", {"k11": 1e3}),
    ("1to2", "noncoop", {"k11": 1e3}),
    ("2to1", "noncoop", {"k11": 1e3}),
    ("1to3", "noncoop", {"k11": 1e4}),
    ("3to1", "noncoop", {"k11": 1e5}),
]


@pytest.mark.parametrize("normalise", [True, False])
@pytest.mark.parametrize("experiment", ["nmr", "uv"])
@pytest.mark.parametrize("stoichiometry, flavour, true", FLAVOUR_CASES)
def test_titration_flavours(stoichiometry, flavour, true, experiment, normalise):
    model = f"{experiment}{stoichiometry}"
    data = titration(model, flavour, true, normalised=normalise)

    result = bindfit.fit_titration(
        data, model, initial(true), flavour=flavour, normalise=normalise
    )

    for name, value in true.items():
        assert result["fit"]["params"][name]["value"] == pytest.approx(value, rel=1e-3)
    assert_curve_meets_fit(result)
    assert result["options"]["flavour"] == flavour


def additive_titration(model, flavour, constants):
    """Make signals where HG2 or H2G changes twice as much as HG from H."""
    h0 = np.full(20, 1e-3)
    g0 = np.concatenate([[0], np.geomspace(1e-5, 5e-2, 19)])
    f = getattr(fc, f"{model[:-4]}_{model[-4:]}")
    _, species = f([constants[n] for n in sorted(constants)], (h0, g0), flavour=flavour)
    if model.startswith("uv"):
        species = species * h0

    rng = np.random.default_rng(0)
    scale = 1 if model.startswith("nmr") else 500
    free = rng.uniform(1, 9, 3) * scale
    change = rng.uniform(-2, 2, 3) * scale
    coeffs = np.array([free, free + change, free + 2 * change])

    data = pd.DataFrame((coeffs.T @ species).T, columns=["a", "b", "c"])
    data.index = pd.MultiIndex.from_arrays([h0, g0], names=["Host", "Guest"])
    return data, coeffs


@pytest.mark.parametrize("normalise", [True, False])
@pytest.mark.parametrize("experiment", ["nmr", "uv"])
@pytest.mark.parametrize("stoichiometry, flavour, true", FLAVOUR_CASES[:4])
def test_additive_flavours_recover_constants_and_coefficients(
    stoichiometry, flavour, true, experiment, normalise
):
    model = f"{experiment}{stoichiometry}"
    data, coeffs = additive_titration(model, flavour, true)

    result = bindfit.fit_titration(
        data, model, initial(true), flavour=flavour, normalise=normalise
    )

    for name, value in true.items():
        assert result["fit"]["params"][name]["value"] == pytest.approx(value, rel=1e-6)
    np.testing.assert_allclose(result["fit"]["coeffs"], coeffs, rtol=1e-6)


@pytest.mark.parametrize("experiment", ["nmr", "uv"])
def test_titration_with_dilution(experiment):
    model = f"{experiment}1to2"
    true = TRUE_CONSTANTS["1to2"]
    data = titration(model, "none", true, h0=np.linspace(1e-3, 5e-4, 20))

    result = bindfit.fit_titration(data, model, initial(true), dilute=True)

    assert result["options"]["dilute"] is True
    assert_curve_meets_fit(result)
    np.testing.assert_allclose(result["host"], np.linspace(1e-3, 5e-4, 20))


def test_titration_keeps_input_constants():
    true = TRUE_CONSTANTS["1to1"]
    constants = initial(true)
    before = copy.deepcopy(constants)

    bindfit.fit_titration(titration("nmr1to1", "none", true), "nmr1to1", constants)

    assert constants == before


def test_titration_uses_given_bounds():
    true = TRUE_CONSTANTS["1to1"]
    constants = {"k": {"init": 100.0, "bounds": {"min": 10.0, "max": 500.0}}}

    result = bindfit.fit_titration(titration("nmr1to1", "none", true), "nmr1to1", constants)

    assert result["fit"]["params"]["k"]["value"] == pytest.approx(500.0, rel=1e-6)


@pytest.mark.parametrize(
    "model, flavour, constants, message",
    [
        ("nmr1to3", "add", TRUE_CONSTANTS["1to3"], "flavours"),
        ("uv3to1", "stat", {"k11": 1e3}, "flavours"),
        ("nmr1to1", "noncoop", {"k11": 1e3}, "flavours"),
        ("nmr2to1", "none", {"k11": 1e3, "k12": 1e2}, "constants"),
        ("nmr1to2", "stat", {"k11": 1e3, "k12": 1e2}, "constants"),
        ("ir1to1", "none", {"k": 1e3}, "Model"),
        ("nmrdimer", "none", {"ke": 1e3}, "Model"),
    ],
)
def test_titration_refuses_unknown_options(model, flavour, constants, message):
    data = titration("nmr1to1", "none", TRUE_CONSTANTS["1to1"])
    with pytest.raises(ValueError, match=message):
        bindfit.fit_titration(data, model, initial(constants), flavour=flavour)


def test_titration_needs_host_and_guest_index():
    data = titration("nmr1to1", "none", TRUE_CONSTANTS["1to1"]).reset_index("Guest")
    with pytest.raises(ValueError, match="level"):
        bindfit.fit_titration(data, "nmr1to1", initial(TRUE_CONSTANTS["1to1"]))


def test_titration_matches_known_nmr1to1_result():
    data = pd.read_csv("tests/nmr1to1/NMR1to1.csv").set_index(["Host", "Guest"])
    result = bindfit.fit_titration(data, "nmr1to1", {"k": {"init": 100.0}})
    assert result["fit"]["params"]["k"]["value"] == pytest.approx(334, abs=2.5)


def aggregation_nmr():
    return pd.read_csv("tests/nmrdimer/aggNMR.csv").set_index("htot")


def test_dimer_matches_matlab():
    # MATLAB fitbindingaggNMR1 result for the same file
    result = bindfit.fit_aggregation(
        aggregation_nmr(), "nmrdimer", {"ke": {"init": 100.0}}, normalise=False
    )

    # The SSR is flat to round-off within about 1e-4 of ke
    params = result["fit"]["params"]
    assert params["ke"]["value"] == pytest.approx(10.340729, rel=1e-4)
    assert params["kd"]["value"] == pytest.approx(5.170365, rel=1e-4)
    assert params["kd"]["stderr"] == params["ke"]["stderr"]
    np.testing.assert_allclose(result["fit"]["coeffs"][0], [7.965636, 7.73192], rtol=1e-6)
    assert result["qof"]["rms_total"] == pytest.approx(0.005187, rel=1e-3)
    assert result["fit"]["coeffs_names"] == ["monomer", "aggregate"]
    assert_plain(result)


@pytest.mark.parametrize(
    "model, constants",
    [("nmrdimer", {"ke": {"init": 100.0}}), ("nmrcoek", {"ke": {"init": 100.0}, "rho": {"init": 0.5}})],
)
def test_aggregation_normalise_gives_same_fit(model, constants):
    off = bindfit.fit_aggregation(aggregation_nmr(), model, constants, normalise=False)
    on = bindfit.fit_aggregation(aggregation_nmr(), model, constants, normalise=True)

    for name in constants:
        assert on["fit"]["params"][name]["value"] == pytest.approx(
            off["fit"]["params"][name]["value"], rel=1e-4
        )
    assert on["qof"]["ssr"] == pytest.approx(off["qof"]["ssr"], rel=1e-6)
    np.testing.assert_allclose(on["fit"]["coeffs"], off["fit"]["coeffs"], rtol=1e-4)
    assert_curve_meets_fit(on)
    assert_curve_meets_fit(off)


def aggregation_uv(model, constants):
    """Make noise-free UV signals with dilution, from the model itself."""
    h0 = np.geomspace(1e-2, 1e-4, 15)
    params = [constants[n] for n in sorted(constants)]
    rows, _ = getattr(fc, model.replace("uv", "uv_"))(params, (h0, np.ones(15)))
    h, hs, he = rows
    basis = np.array([h + he / 2, hs + he / 2])
    signals = np.array([[500.0, 900.0], [1200.0, 300.0]]).T @ basis
    return pd.DataFrame(signals.T, index=pd.Index(h0, name="htot"), columns=["a", "b"])


@pytest.mark.parametrize(
    "model, true", [("uvdimer", {"ke": 300.0}), ("uvcoek", {"ke": 300.0, "rho": 0.3})]
)
def test_uv_aggregation_recovers_constants(model, true):
    data = aggregation_uv(model, true)

    result = bindfit.fit_aggregation(data, model, initial(true, 1.3), normalise=False)

    for name, value in true.items():
        assert result["fit"]["params"][name]["value"] == pytest.approx(value, rel=1e-3)
    assert_curve_meets_fit(result)
    assert result["curve"]["molefracs"].shape == (3, 500)


def test_aggregation_with_dilution_and_normalise():
    data = aggregation_uv("uvdimer", {"ke": 300.0})

    result = bindfit.fit_aggregation(
        data, "uvdimer", {"ke": {"init": 100.0}}, normalise=True, dilute=True
    )

    assert result["options"] == {
        "dilute": True,
        "normalise": True,
        "method": "Nelder-Mead",
        "flavour": "none",
        "log_space": True,
    }
    assert np.isfinite(result["fit"]["params"]["ke"]["value"])
    assert_curve_meets_fit(result)


def test_aggregation_dilution_correction_recovers_constants():
    true = {"ke": 300.0, "rho": 0.3}
    data = aggregation_uv("uvcoek", true)
    # Dilution correction scales each reading by its concentration over the first
    h0 = data.index.to_numpy()
    measured = data.div(h0 / h0[0], axis=0)

    result = bindfit.fit_aggregation(
        measured, "uvcoek", initial(true, 1.3), normalise=False, dilute=True
    )

    for name, value in true.items():
        assert result["fit"]["params"][name]["value"] == pytest.approx(value, rel=1e-3)
    assert_curve_meets_fit(result)


def test_result_has_no_infinite_or_missing_numbers():
    assert bindfit.fit._plain({"a": np.float64("nan"), "b": [float("inf"), 1.0]}) == {
        "a": None,
        "b": [None, 1.0],
    }


def test_aggregation_refuses_wrong_constants():
    with pytest.raises(ValueError, match="constants"):
        bindfit.fit_aggregation(aggregation_nmr(), "nmrcoek", {"ke": {"init": 1.0}})


def response(x, hillslope, logic50):
    return 100 / (1 + 10 ** ((logic50 - x) * hillslope))


def test_ic50_recovers_constants():
    x = np.linspace(-5, 0, 12)
    data = pd.DataFrame({"response": response(x, -1.2, -2.3)}, index=pd.Index(x, name="conc"))

    result = bindfit.fit_ic50(data, {"hillslope": {"init": -1.0}, "logic50": {"init": -2.0}})

    params = result["fit"]["params"]
    assert params["hillslope"]["value"] == pytest.approx(-1.2, rel=1e-4)
    assert params["logic50"]["value"] == pytest.approx(-2.3, rel=1e-4)
    assert params["ic50"]["value"] == pytest.approx(10**-2.3, rel=1e-3)
    for name in ("hillslope", "logic50", "ic50"):
        assert params[name]["stderr"] >= 0
    assert_curve_meets_fit(result)
    assert_plain(result)


def test_ic50_matches_curve_fit():
    data = pd.read_csv("tests/ic50/testic50.csv").drop(columns="none").set_index("conc")
    x = data.index.to_numpy()
    y = data["viability"].to_numpy()
    expect, _ = curve_fit(response, x, y, p0=[-1.0, -2.0])

    result = bindfit.fit_ic50(data, {"hillslope": {"init": -1.0}, "logic50": {"init": -2.0}})

    params = result["fit"]["params"]
    assert params["hillslope"]["value"] == pytest.approx(expect[0], rel=1e-4)
    assert params["logic50"]["value"] == pytest.approx(expect[1], rel=1e-4)
    assert np.isfinite(params["logic50"]["stderr"])


def test_ic50_needs_one_response_column():
    data = pd.DataFrame({"a": [1.0, 2.0], "b": [1.0, 2.0]}, index=[-3.0, -2.0])
    with pytest.raises(ValueError, match="one response"):
        bindfit.fit_ic50(data, {"hillslope": {"init": -1.0}, "logic50": {"init": -2.0}})
