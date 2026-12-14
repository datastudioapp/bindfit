"""Fit titration, aggregation and IC50 data in one call.

Each entry point returns a dict of plain values and NumPy arrays, with no
tuples, so callers can save the result as it is.
"""

import math

import numpy as np
import pandas as pd

from . import fitter as fitter_module
from . import functions, helpers

TITRATION_CONSTANTS = {
    "1to1": ["k"],
    "1to2": ["k11", "k12"],
    "2to1": ["k11", "k21"],
    "1to3": ["k11", "k12", "k13"],
    "3to1": ["k11", "k21", "k31"],
}

TITRATION_FLAVOURS = {
    "1to1": ["none"],
    "1to2": ["none", "add", "stat", "noncoop"],
    "2to1": ["none", "add", "stat", "noncoop"],
    "1to3": ["none", "noncoop"],
    "3to1": ["none", "noncoop"],
}

AGGREGATION_CONSTANTS = {
    "dimer": ["ke"],
    "coek": ["ke", "rho"],
}

IC50_CONSTANTS = ["hillslope", "logic50"]

DEFAULT_BOUNDS = {
    "rho": {"min": 0.0, "max": 1.0},
    "hillslope": {"min": None, "max": None},
    "logic50": {"min": None, "max": None},
}


def fit_titration(
    data,
    model,
    constants,
    flavour="none",
    method="Nelder-Mead",
    normalise=True,
    dilute=False,
    curve_points=500,
    log_space=True,
    fit_options=None,
):
    """Fit binding constants to an NMR or UV titration.

    Args:
        data: DataFrame indexed by host and guest concentrations in M, in
            that order, with one column for each signal.
        model: Experiment and stoichiometry, e.g. "nmr1to1" or "uv3to1".
        constants: Initial value and optional bounds for each constant, e.g.
            {"k": {"init": 1000.0, "bounds": {"min": 0.0, "max": None}}}.
            Names are "k" for 1:1, "k11", "k12" and "k13" for 1:2 and 1:3,
            and "k11", "k21" and "k31" for 2:1 and 3:1. The "stat" and
            "noncoop" flavours take only "k11".
        flavour: One of "none", "add", "stat" or "noncoop".
        method: Optimisation method for scipy.optimize.minimize.
        normalise: Subtract the first reading of each signal before fitting.
        dilute: Correct signals for dilution of the host.
        curve_points: Number of points in the smooth fitted curve.
        log_space: Fit each constant as its natural log. Constants stay above
            zero, and a lower bound of zero or less becomes no bound.
        fit_options: Ridge settings (ridge, lam), tolerance (tol) and
            additional SciPy options.

    Returns:
        Dict with the fit, quality of fit, data and smooth curve. The fit
        holds "success" and "message" from the optimiser.

    Raises:
        ValueError: If the model, flavour, constants or data do not match.
    """
    experiment, stoichiometry = _split_model(model, TITRATION_CONSTANTS)

    if flavour not in TITRATION_FLAVOURS[stoichiometry]:
        raise ValueError(
            f"{model} takes flavours {TITRATION_FLAVOURS[stoichiometry]}, "
            f"not {flavour!r}"
        )

    names = TITRATION_CONSTANTS[stoichiometry]
    if flavour in ("stat", "noncoop"):
        names = ["k11"]
    params = _params(model, constants, names)

    _check_data(data, levels=2)
    fitter = _run(
        data,
        model,
        params,
        flavour,
        method,
        normalise,
        dilute,
        log_space,
        fit_options=fit_options,
    )

    host, guest = fitter.xdata
    xdata = _titration_curve_concentrations(host, guest, curve_points)
    values, molefracs = _curve(fitter, xdata)

    result = _summary(fitter, model, flavour, method, normalise, dilute)
    result["options"].update(fitter.fit_options, method=fitter.method)
    result["host"] = host
    result["guest"] = guest
    result["curve"] = {
        "equivalents": xdata[1] / xdata[0],
        "host": xdata[0],
        "guest": xdata[1],
        "values": values,
        "molefracs": molefracs,
        "species": list(fitter.MODEL_COEFFS_MAP[fitter.function.f.__name__]),
    }
    return _plain(result)


def fit_aggregation(
    data,
    model,
    constants,
    method="Nelder-Mead",
    normalise=True,
    dilute=False,
    curve_points=500,
    log_space=True,
):
    """Fit an aggregation constant to an NMR or UV dilution.

    Args:
        data: DataFrame indexed by total concentration in M, with one column
            for each signal.
        model: One of "nmrdimer", "uvdimer", "nmrcoek" or "uvcoek".
        constants: Initial value and optional bounds for each constant, as
            for fit_titration. Names are "ke" for dimer, and "ke" and "rho"
            for CoEK.
        method: Optimisation method for scipy.optimize.minimize.
        normalise: Subtract the first reading of each signal before fitting.
        dilute: Correct signals for dilution.
        curve_points: Number of points in the smooth fitted curve.
        log_space: Fit each constant as its natural log, as for
            fit_titration.

    Returns:
        Dict with the fit, quality of fit, data and smooth curve. The fit
        holds "success" and "message" from the optimiser, and its params
        hold "kd", which is half of "ke".

    Raises:
        ValueError: If the model, constants or data do not match.
    """
    _, kind = _split_model(model, AGGREGATION_CONSTANTS)
    params = _params(model, constants, AGGREGATION_CONSTANTS[kind])

    _check_data(data, levels=1)
    if (data.index.to_numpy() <= 0).any():
        raise ValueError("Concentrations must be above zero")

    # Fitter takes two rows of x data, so add a row of ones
    data = _add_index_level(data, position=1)
    fitter = _run(
        data, model, params, "none", method, normalise, dilute, log_space
    )

    host = fitter.xdata[0]
    curve_host = np.linspace(host.min(), host.max(), curve_points)
    xdata = np.array([curve_host, np.ones(curve_points)])
    values, molefracs = _curve(fitter, xdata)

    result = _summary(fitter, model, "none", method, normalise, dilute)

    # Split ke into ke and kd. The percentage error is the same for both.
    ke = result["fit"]["params"]["ke"]
    ke["value"], kd = ke["value"]
    ke["stderr"], _ = ke["stderr"]
    result["fit"]["params"]["kd"] = {"value": kd, "stderr": ke["stderr"]}

    result["host"] = host
    result["curve"] = {
        "host": curve_host,
        "values": values,
        "molefracs": molefracs,
        "species": list(fitter.MODEL_COEFFS_MAP[fitter.function.f.__name__]),
    }
    return _plain(result)


def fit_ic50(data, constants, method="Nelder-Mead", curve_points=500):
    """Fit a dose response curve to find the IC50.

    The response is 100 / (1 + 10 ** ((logic50 - x) * hillslope)) for log10
    inhibitor concentration x.

    Args:
        data: DataFrame indexed by log10 inhibitor concentration, with one
            column of response in %.
        constants: Initial value and optional bounds for "hillslope" and
            "logic50", as for fit_titration.
        method: Optimisation method for scipy.optimize.minimize.
        curve_points: Number of points in the smooth fitted curve.

    Returns:
        Dict with the fit, quality of fit, data and smooth curve. The fit
        holds "success" and "message" from the optimiser, and its params
        hold "ic50", which is 10 ** logic50, with a first order estimate of
        its error.

    Raises:
        ValueError: If the constants or data do not match.
    """
    params = _params("inhibitor", constants, IC50_CONSTANTS)

    _check_data(data, levels=1)
    if data.shape[1] != 1:
        raise ValueError("IC50 data must have one response column")

    # The response function reads x from the second row, so add a row of ones
    data = _add_index_level(data, position=0)
    fitter = _run(
        data, "inhibitor", params, "none", method, False, False, False
    )

    log_concentrations = fitter.xdata[1]
    curve_x = np.linspace(
        log_concentrations.min(), log_concentrations.max(), curve_points
    )
    xdata = np.array([np.ones(curve_points), curve_x])
    values, _ = _curve(fitter, xdata)

    result = _summary(fitter, "inhibitor", "none", method, False, False)

    logic50 = result["fit"]["params"]["logic50"]
    # Error in % of 10 ** x from error in % of x, to first order
    stderr = math.log(10) * abs(logic50["value"] * logic50["stderr"])
    result["fit"]["params"]["ic50"] = {
        "value": 10 ** logic50["value"],
        "stderr": stderr,
    }

    result["log_concentrations"] = log_concentrations
    result["curve"] = {
        "log_concentrations": curve_x,
        "values": values,
    }
    return _plain(result)


def _split_model(model, kinds):
    for experiment in ("nmr", "uv"):
        kind = model[len(experiment) :]
        if model.startswith(experiment) and kind in kinds:
            return experiment, kind

    models = [f"{e}{k}" for e in ("nmr", "uv") for k in kinds]
    raise ValueError(f"Model must be one of {models}, not {model!r}")


def _params(model, constants, names):
    """Check constant names and return a fitter params dict."""
    if sorted(constants) != sorted(names):
        raise ValueError(
            f"{model} takes constants {names}, not {sorted(constants)}"
        )

    params = {}
    for name in names:
        bounds = constants[name].get(
            "bounds", DEFAULT_BOUNDS.get(name, {"min": 0.0, "max": None})
        )
        params[name] = {
            "init": float(constants[name]["init"]),
            "bounds": {"min": bounds["min"], "max": bounds["max"]},
        }
    return params


def _check_data(data, levels):
    if not isinstance(data, pd.DataFrame):
        raise ValueError("Data must be a DataFrame")
    if data.index.nlevels != levels:
        raise ValueError(f"Data index must have {levels} level(s)")
    if data.shape[1] < 1 or len(data) < 2:
        raise ValueError("Data must have a signal column and two rows")
    values = np.concatenate(
        [
            data.to_numpy(dtype=float).ravel(),
            data.index.to_frame().to_numpy(dtype=float).ravel(),
        ]
    )
    if not np.isfinite(values).all():
        raise ValueError("Data and concentrations must be finite numbers")


def _add_index_level(data, position):
    arrays = [data.index.to_numpy(dtype=float)]
    arrays.insert(position, np.ones(len(data)))
    data = data.copy()
    data.index = pd.MultiIndex.from_arrays(arrays)
    return data


def _run(
    data,
    key,
    params,
    flavour,
    method,
    normalise,
    dilute,
    log_space,
    fit_options=None,
):
    function = functions.construct(key, normalise=normalise, flavour=flavour)
    fitter = fitter_module.Fitter(
        data,
        function,
        params=params,
        normalise=normalise,
        dilution_correction=dilute,
        log_space=log_space,
    )
    fitter.run_scipy(params, method=method, fit_options=fit_options)
    return fitter


def _titration_curve_concentrations(host, guest, points):
    """Return host and guest concentrations along the titration."""
    equivalents = guest / host
    x = np.linspace(equivalents.min(), equivalents.max(), points)
    unique, indices = np.unique(equivalents, return_index=True)
    curve_host = np.interp(x, unique, host[indices])
    return np.array([curve_host, x * curve_host])


def _curve(fitter, xdata):
    """Return fitted signals and mole fractions at the given x data."""
    signals = fitter.ydata.shape[0]
    fit, _, _, _, _, molefrac = fitter.function.objective(
        fitter._params_raw,
        xdata,
        np.zeros((signals, xdata.shape[1])),
        scalar=False,
        ydata_init=fitter.ydata[:, 0],
        fit_coeffs=np.copy(fitter.coeffs_raw),
    )

    if fitter.normalise:
        fit = fit + fitter.ydata[:, :1]

    return fit, molefrac


def _summary(fitter, model, flavour, method, normalise, dilute):
    return {
        "fitter": model,
        "fit": {
            "success": fitter.success,
            "message": fitter.message,
            "y": fitter.fit,
            "coeffs_raw": fitter.coeffs_raw,
            "coeffs": fitter.coeffs,
            "coeffs_names": fitter.coefficient_names
            if model != "inhibitor"
            else [],
            "molefrac_raw": fitter.molefrac_raw,
            "molefrac": fitter.molefrac,
            "params": fitter.params,
            "n_y": np.asarray(fitter.fit).size,
            "n_params": len(fitter.params)
            + np.asarray(fitter.coeffs_raw).size,
        },
        "qof": {
            "residuals": fitter.residuals,
            "ssr": helpers.ssr(fitter.residuals),
            "rms": helpers.rms(fitter.residuals),
            "cov": helpers.cov(fitter.ydata, fitter.residuals),
            "rms_total": helpers.rms(fitter.residuals, total=True),
            "cov_total": helpers.cov(
                fitter.ydata, fitter.residuals, total=True
            ),
        },
        "time": fitter.time,
        "options": {
            "dilute": dilute,
            "normalise": normalise,
            "method": method,
            "flavour": flavour,
            "log_space": fitter.log_space and fitter.function.positive,
        },
        "experimental": fitter.ydata,
    }


def _plain(value):
    """Convert NumPy scalars to Python values and tuples to lists.

    A number that is not finite, such as an error that cannot be found,
    becomes None.
    """
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return np.asarray(value, dtype=float)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
