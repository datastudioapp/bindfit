"""Check the optimiser near bounds, at zero and with saturated constants."""

import decimal

import numpy as np
import pandas as pd
import pytest

import bindfit
import bindfit.fitter
import bindfit.functions as fc
from test_fit import TRUE_CONSTANTS, aggregation_nmr, titration


def strong_titration(model, k):
    """Make a 1:1 titration at high concentrations, with 0.01% noise."""
    h0 = np.full(15, 1e-2)
    g0 = np.concatenate([[0], np.geomspace(1e-3, 1.0, 14)])
    f = getattr(fc, f"{model[:-4]}_{model[-4:]}")
    rows, _ = f([k], (h0, g0))

    rng = np.random.default_rng(0)
    signals = rng.uniform(1, 9, (2, 2)).T @ rows
    signals *= 1 + rng.normal(0, 1e-4, signals.shape)
    data = pd.DataFrame(signals.T, columns=["a", "b"])
    data.index = pd.MultiIndex.from_arrays([h0, g0], names=["Host", "Guest"])
    return data


@pytest.mark.parametrize(
    "model, flavour, true, scale",
    [
        ("nmr1to2", "add", {"k11": 1000.0, "k12": 5.0}, 0.2),
        ("uv1to2", "add", {"k11": 50.0, "k12": 1.0}, 0.2),
        ("nmr2to1", "add", {"k11": 5000.0, "k21": 60.0}, 10.0),
    ],
)
def test_constant_near_zero_does_not_stick_at_bound(model, flavour, true, scale):
    data = titration(model, flavour, true, normalised=True)
    constants = {
        name: {"init": value * scale, "bounds": {"min": 0.0, "max": None}}
        for name, value in true.items()
    }

    result = bindfit.fit_titration(data, model, constants, flavour=flavour)

    for name, value in true.items():
        assert result["fit"]["params"][name]["value"] == pytest.approx(value, rel=1e-4)


def test_lbfgsb_moves_from_start_on_uv_data():
    true = TRUE_CONSTANTS["2to1"]
    data = titration("uv2to1", "none", true, normalised=True)
    constants = {name: {"init": value * 1.5} for name, value in true.items()}

    result = bindfit.fit_titration(data, "uv2to1", constants, method="L-BFGS-B")

    assert result["fit"]["success"]
    for name, value in true.items():
        assert result["fit"]["params"][name]["value"] == pytest.approx(value, rel=1e-4)


def test_log_space_keeps_positive_lower_bound():
    true = TRUE_CONSTANTS["1to1"]
    constants = {"k": {"init": 3000.0, "bounds": {"min": 2000.0, "max": None}}}

    result = bindfit.fit_titration(titration("nmr1to1", "none", true), "nmr1to1", constants)

    assert result["fit"]["params"]["k"]["value"] == pytest.approx(2000.0, rel=1e-6)


@pytest.mark.parametrize("log_space", [True, False])
@pytest.mark.parametrize("init", [0.0, -50.0])
def test_start_value_of_zero_or_less_moves_above_zero(init, log_space):
    true = TRUE_CONSTANTS["1to1"]
    constants = {"k": {"init": init, "bounds": {"min": 0.0, "max": None}}}

    result = bindfit.fit_titration(
        titration("nmr1to1", "none", true), "nmr1to1", constants, log_space=log_space
    )

    assert result["fit"]["params"]["k"]["value"] == pytest.approx(1e3, rel=1e-3)


@pytest.mark.parametrize("log_space", [True, False])
def test_lbfgsb_from_zero_raises_value_error(log_space):
    true = TRUE_CONSTANTS["1to1"]
    constants = {"k": {"init": 0.0, "bounds": {"min": 0.0, "max": None}}}

    with pytest.raises(ValueError, match="start each constant above 0"):
        bindfit.fit_titration(
            titration("nmr1to1", "none", true),
            "nmr1to1",
            constants,
            method="L-BFGS-B",
            log_space=log_space,
        )


def test_ic50_constants_stay_linear():
    function = fc.construct("inhibitor")
    fitter = bindfit.fitter.Fitter(
        pd.DataFrame({"r": [0.0, 100.0]}, index=pd.MultiIndex.from_arrays([[1, 1], [-9, -3]])),
        function,
    )

    _, _, logs = fitter._optimiser_space([-1.0, -6.0], [[None, None], [None, None]])

    assert not logs.any()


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


@pytest.mark.parametrize("model", ["nmr1to1", "uv1to1"])
@pytest.mark.parametrize("log_space", [True, False])
def test_1to1_fit_does_not_fail_near_zero(model, log_space):
    data = strong_titration(model, 3.0)

    result = bindfit.fit_titration(data, model, {"k": {"init": 10.0}}, log_space=log_space)

    assert result["fit"]["params"]["k"]["value"] == pytest.approx(3.0, rel=0.01)


def test_constant_with_no_effect_gives_nan_errors():
    # The stat flavour reads only k11, so k12 has no effect on the fit, as a
    # saturated constant has none. The statistics matrix is then singular.
    data = titration("nmr1to2", "stat", {"k11": 1e3}, normalised=True)
    params = {
        "k11": {"init": 1500.0, "bounds": {"min": 0.0, "max": None}},
        "k12": {"init": 100.0, "bounds": {"min": 0.0, "max": None}},
    }
    function = fc.construct("nmr1to2", flavour="stat")
    fitter = bindfit.fitter.Fitter(data, function, params=params)

    fitter.run_scipy(params)

    assert fitter.params["k11"]["value"] == pytest.approx(1e3, rel=1e-6)
    assert np.isnan([p["stderr"] for p in fitter.params.values()]).all()


def test_entry_points_report_convergence():
    true = TRUE_CONSTANTS["1to1"]
    results = [
        bindfit.fit_titration(titration("nmr1to1", "none", true), "nmr1to1", {"k": {"init": 1500.0}}),
        bindfit.fit_aggregation(aggregation_nmr(), "nmrdimer", {"ke": {"init": 100.0}}),
        bindfit.fit_ic50(
            pd.DataFrame(
                {"r": [2.0, 10.0, 50.0, 90.0, 98.0]},
                index=pd.Index([-9.0, -8.0, -7.0, -6.0, -5.0]),
            ),
            {"hillslope": {"init": 1.0}, "logic50": {"init": -7.0}},
        ),
    ]

    for result in results:
        assert isinstance(result["fit"]["success"], bool)
        assert isinstance(result["fit"]["message"], str)
        assert result["fit"]["message"]


def test_fitter_saves_convergence():
    data = titration("nmr1to1", "none", TRUE_CONSTANTS["1to1"])
    params = {"k": {"init": 1500.0, "bounds": {"min": 0.0, "max": None}}}
    fitter = bindfit.fitter.Fitter(data, fc.construct("nmr1to1"), params=params)

    fitter.run_scipy(params, method="L-BFGS-B")

    assert fitter.success is True
    assert "CONVERGENCE" in fitter.message


def aggregation_uv_example():
    return pd.read_csv("tests/uvdimer/uv.csv").set_index("htot")


def objective_data(data):
    x = np.array([data.index.to_numpy(), np.ones(len(data))])
    y = data.to_numpy().T
    return x, y - y[:, :1]


@pytest.mark.parametrize(
    "model, params",
    [
        ("nmrcoek", [1e200, 0.5]),
        ("uvcoek", [1e200, 0.5]),
        ("nmr1to2", [1e200, 1e200]),
        ("uv3to1", [1e200, 1e200, 1e200]),
    ],
)
def test_objective_is_infinite_where_model_cannot_be_solved(model, params):
    # np.roots raises LinAlgError for polynomial coefficients that overflow
    x, y = objective_data(aggregation_uv_example())

    with np.errstate(all="ignore"):
        ssr = fc.construct(model).objective(np.array(params), x, y, scalar=True)

    assert ssr == np.inf


@pytest.mark.parametrize("key", ["nmr1to1", "uvdimer"])
def test_objective_is_infinite_where_model_is_not_finite(key, capfd):
    x, y = objective_data(aggregation_uv_example())

    def not_finite(params, xdata, *args, **kwargs):
        rows = np.full((3, xdata.shape[1]), np.nan)
        return rows, rows

    function = fc.construct(key)
    function.f = not_finite

    assert function.objective(np.array([1.0]), x, y, scalar=True) == np.inf
    with pytest.raises(np.linalg.LinAlgError):
        function.objective(np.array([1.0]), x, y, scalar=False)
    # NaN never reaches LAPACK, which would print an error
    assert capfd.readouterr().err == ""


@pytest.mark.parametrize("scale", [1.0, 1 + 1e-13, 1 - 1e-13])
@pytest.mark.parametrize(
    "experiment, method, normalise, dilute, ke",
    [
        ("uv", "Nelder-Mead", True, False, 1000.0),
        ("uv", "Nelder-Mead", True, False, 100.0),
        ("uv", "L-BFGS-B", True, True, 500.0),
        ("uv", "L-BFGS-B", True, False, 200.0),
        ("uv", "L-BFGS-B", False, True, 100.0),
        ("nmr", "L-BFGS-B", False, True, 200.0),
    ],
)
def test_aggregation_through_overflow_does_not_raise(
    experiment, method, normalise, dilute, ke, scale
):
    # Each case raised "SVD did not converge" in 1.0.1 at one of the scales
    data = aggregation_uv_example() if experiment == "uv" else aggregation_nmr()

    result = bindfit.fit_aggregation(
        data,
        f"{experiment}dimer",
        {"ke": {"init": ke * scale}},
        method=method,
        normalise=normalise,
        dilute=dilute,
    )

    assert result["qof"]["ssr"] is not None
    assert result["fit"]["params"]["ke"]["value"] > 0


@pytest.mark.parametrize("value", [np.inf, np.nan])
def test_data_that_is_not_finite_raises_value_error(value):
    data = aggregation_nmr()
    data.iloc[3, 0] = value

    with pytest.raises(ValueError, match="must be finite"):
        bindfit.fit_aggregation(data, "nmrdimer", {"ke": {"init": 100.0}})


def test_fit_with_no_finite_value_raises_value_error():
    data = aggregation_nmr()
    data.index = pd.MultiIndex.from_arrays([data.index.to_numpy(), np.ones(len(data))])
    data.iloc[3, 0] = np.inf
    params = {"ke": {"init": 100.0, "bounds": {"min": 0.0, "max": None}}}
    fitter = bindfit.fitter.Fitter(data, fc.construct("nmrdimer"), params=params)

    with pytest.raises(ValueError, match="no constants that give a finite fit"):
        fitter.run_scipy(params)


@pytest.mark.parametrize("x", [1e-14, 1e-8, 1e-3, 1.0, 1e3, 1e8, 1e20, 1e30])
def test_dimer_keeps_precision(x):
    # Eq 143, 149 and 150 as written, in 60 digit arithmetic
    decimal.getcontext().prec = 60
    ke = decimal.Decimal(x)
    h = (2 * ke + 1 - (4 * ke + 1).sqrt()) / (2 * ke * ke)
    hs = h * (h * ke) ** 2 / (1 - h * ke) ** 2
    he = 2 * h * h * ke / (1 - h * ke)

    rows, _ = fc.nmr_dimer([x], np.array([[1.0], [1.0]]))

    np.testing.assert_allclose(rows[:, 0], [float(h), float(hs), float(he)], rtol=1e-13)


@pytest.mark.parametrize("scale", [1.0, 1 + 1e-13, 1 - 1e-13])
@pytest.mark.parametrize("signal_scale", [1e-4, 1.0, 1e4])
@pytest.mark.parametrize("normalise", [True, False])
def test_lbfgsb_converges_at_any_data_scale(normalise, signal_scale, scale):
    # Scaling the signals scales the SSR by its square, from 1e-11 to 1e5
    data = aggregation_nmr() * signal_scale

    result = bindfit.fit_aggregation(
        data,
        "nmrdimer",
        {"ke": {"init": 100.0 * scale}},
        method="L-BFGS-B",
        normalise=normalise,
    )

    assert result["fit"]["success"], result["fit"]["message"]
    # MATLAB fitbindingaggNMR1 result
    assert result["fit"]["params"]["ke"]["value"] == pytest.approx(10.340729, rel=1e-6)


@pytest.mark.parametrize("scale", [1.0, 1 + 1e-13, 1 - 1e-13])
def test_lbfgsb_converges_on_ic50_data(scale):
    data = pd.read_csv("tests/ic50/testic50.csv").drop(columns="none").set_index("conc")
    constants = {"hillslope": {"init": -1.0 * scale}, "logic50": {"init": -2.0 * scale}}

    lbfgsb = bindfit.fit_ic50(data, constants, method="L-BFGS-B")
    nelder_mead = bindfit.fit_ic50(data, constants)

    assert lbfgsb["fit"]["success"], lbfgsb["fit"]["message"]
    for name in ("hillslope", "logic50"):
        assert lbfgsb["fit"]["params"][name]["value"] == pytest.approx(
            nelder_mead["fit"]["params"][name]["value"], rel=1e-5
        )
