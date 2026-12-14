"""
Post-fit bootstrap uncertainty estimates for titration data.
Implements bootstrapping methods outlined in
N. P. Kazmierczak, J. A. Chew & D. A. Vander Griend
10.1016/j.aca.2022.339834
"""

import warnings
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
import time

from . import helpers
from .fitter import Fitter

RECORD_BASE = {
    "success": False,
    "bound_hit": False,
    "status": None,
    "nfev": None,
    "objective": np.nan,
    "message": "",
}


def _validate(method, samplers, n_samples, n_jobs):
    if method not in samplers:
        raise ValueError(f"method must be one of {list(samplers)}.")
    if not isinstance(n_samples, (int, np.integer)) or n_samples < 1:
        raise ValueError("n_samples must be a positive integer.")
    if not isinstance(n_jobs, (int, np.integer)) or n_jobs < 1:
        raise ValueError("n_jobs must be a positive integer.")


def _refit(data, fitter_options, params, method, fit_options, lower, upper):
    record = RECORD_BASE.copy()
    try:
        refit = Fitter(data, **fitter_options)
        refit.run_scipy(
            deepcopy(params), method=method, fit_options=fit_options
        )
        optima = refit.optimiser_result
        record.update(
            status=optima.status,
            nfev=optima.nfev,
            objective=optima.fun,
            message=str(optima.message),
            bound_hit=(
                np.isclose(optima.x, lower).any()
                or np.isclose(optima.x, upper).any()
            ),
            success=bool(optima.success),
        )
        return optima.x, refit.coeffs, record
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as e:
        record["message"] = str(e)
        return None, None, record


class Bootstrapper:
    """
    Refit resampled titrations using a completed Fitter.

    Parameters come from the original fit. Each bootstrap refit starts
    from the fitted values using the same models/options.
    """

    def __init__(self, fitter):
        if fitter.fit is None or fitter.fit_options is None:
            raise ValueError("Run the fitter before bootstrapping")
        if len(fitter.data) < 2:
            raise ValueError("At least two titration points are required.")

        self.fitter = fitter

    def run(
        self,
        method: str = "residual",
        n_samples: int = 100,
        seed: int | None = None,
        n_jobs: int = 1,
    ):
        """
        Run the bootstrap and return this instance with its results.

        method : {"residual", "pairs", "wild", "gaussian"}
            Resample residuals, data pairs or residual signs.
            Pairs resampling holds the first row fixed for normalised
            or dilution-corrected data.
            `residual`: Add a randomly sampled residual vector.
            `pairs`:  Randomly sample an observation with replacement.
            `gaussian`: Sample gaussian noise with same std as fit.
            `wild`: Randomly flip the sign of each residual vector.
        n_samples : int
            Number of bootstrap refits.
        seed : int or None
            Seed for reproducible resampling.
        n_jobs : int
            Number of worker processes.

        Intervals contain the estimate and 2.5th, 50th and 97.5th
        percentiles of converged draws.
        """
        samplers = {
            "residual": self._sample_residual_columns,
            "pairs": self._sample_pairs,
            "wild": self._sample_sign,
            "gaussian": self._sample_gaussian,
        }
        _validate(method, samplers, n_samples, n_jobs)

        fitter = self.fitter
        sample = samplers[method]
        rng = np.random.default_rng(seed)
        names = sorted(fitter.params)
        estimates = np.asarray(fitter._params_raw)

        if not fitter.success:
            warnings.warn(
                "The original fit did not report convergence.",
                RuntimeWarning,
            )

        fit_options = deepcopy(fitter.fit_options)

        # Start each refit from the fitted parameters.
        params = deepcopy(fitter.params)

        for name, value in zip(names, estimates):
            params[name]["init"] = value

        bounds = np.array(
            [
                [params[name]["bounds"]["min"], params[name]["bounds"]["max"]]
                for name in names
            ],
            dtype=float,
        )

        lower, upper = bounds.T

        draws = np.full((n_samples, len(names)), np.nan)
        coeff_draws = np.full((n_samples, *fitter.coeffs.shape), np.nan)
        records = []

        tic = time.perf_counter()

        refit = partial(
            _refit,
            fitter_options={
                "function": fitter.function,
                "normalise": fitter.normalise,
                "dilution_correction": fitter.dilution_correction,
                "log_space": fitter.log_space,
            },
            params=params,
            method=fitter.method,
            fit_options=fit_options,
            lower=lower,
            upper=upper,
        )
        samples = (sample(rng) for _ in range(n_samples))
        if n_jobs == 1:
            results = map(refit, samples)
        else:
            with ProcessPoolExecutor(
                max_workers=min(n_jobs, n_samples)
            ) as pool:
                results = list(pool.map(refit, samples))

        for i, (constants, coeffs, record) in enumerate(results):
            if constants is not None:
                draws[i] = constants
                coeff_draws[i] = coeffs
            records.append(record)

        toc = time.perf_counter()
        self.time = toc - tic

        self.method = method
        self.n_jobs = n_jobs
        self.fit_options = fit_options
        self.draws = pd.DataFrame(draws, columns=names)
        self.coeff_draws = coeff_draws
        self.diagnostics = pd.DataFrame(records)
        successful = self.diagnostics["success"].to_numpy()
        self.n_successful = int(successful.sum())
        self.n_failed = n_samples - self.n_successful

        limits = np.full((3, len(names)), np.nan)
        coeff_limits = np.full((3, *fitter.coeffs.shape), np.nan)

        if self.n_successful >= 2:
            limits = np.percentile(
                draws[successful], [2.5, 50.0, 97.5], axis=0
            )
            coeff_limits = np.percentile(
                coeff_draws[successful], [2.5, 50.0, 97.5], axis=0
            )

        self.intervals = pd.DataFrame(
            {
                "estimate": estimates,
                "lower": limits[0],
                "median": limits[1],
                "upper": limits[2],
            },
            index=pd.Index(names, name="parameter"),
        )

        self.coeff_intervals = {
            "estimate": fitter.coeffs,
            "lower": coeff_limits[0],
            "median": coeff_limits[1],
            "upper": coeff_limits[2],
        }

        if self.n_failed:
            warnings.warn(
                f"{self.n_failed}/{n_samples} bootstrap fits failed.",
                RuntimeWarning,
            )

        return self

    def _sample_pairs(self, rng):
        """
        Sample concentrations and signal rows together.
        `Data column-wise bootstrapping` in paper.
        Recommended in paper for spectrophotometric data.
        """
        data = self.fitter.data
        n = len(data)

        # Retain the first measurement when it defines the reference
        if self.fitter.normalise or self.fitter.dilution_correction:
            indices = np.r_[0, rng.integers(1, n, size=n - 1)]
        else:
            indices = rng.integers(0, n, size=n)

        return data.iloc[indices].copy()

    def _sample_residual_columns(self, rng):
        """
        Keep concentrations fixed and resample entire residual rows.
        `Residual column-wise bootstrapping` in paper.
        Recommended in paper if K[H_0] > 10**5 or sparse data.
        """
        fitter = self.fitter
        predicted = fitter.fit

        # Undo dilution correction to work on the original signal scale
        if fitter.dilution_correction:
            factors = helpers.dilute(fitter.xdata[0], np.ones_like(predicted))
            predicted = predicted / factors

        predicted = predicted.T
        residuals = fitter.data.to_numpy() - predicted

        # The normalised reference row has a fitted residual of zero
        if fitter.normalise:
            residuals = residuals[1:]
        residuals = residuals - residuals.mean(axis=0)

        indices = rng.integers(len(residuals), size=len(fitter.data))
        return pd.DataFrame(
            predicted + residuals[indices],
            index=fitter.data.index,
            columns=fitter.data.columns,
        )

    def _sample_gaussian(self, rng):
        """Resample observations using Gaussian residual noise."""
        fitter = self.fitter
        predicted = fitter.fit

        # Undo dilution correction to work on the original signal scale
        if fitter.dilution_correction:
            factors = helpers.dilute(fitter.xdata[0], np.ones_like(predicted))
            predicted = predicted / factors

        predicted = predicted.T
        residuals = fitter.data.to_numpy() - predicted

        # The normalised reference row has a fitted residual of zero
        if fitter.normalise:
            residuals = residuals[1:]
        residuals = residuals - residuals.mean(axis=0)

        std = residuals.std(axis=0)
        samples = predicted + rng.normal(0, std, predicted.shape)

        if fitter.normalise:
            samples[0] = fitter.data.iloc[0]

        return pd.DataFrame(
            samples,
            index=fitter.data.index,
            columns=fitter.data.columns,
        )

    def _sample_sign(self, rng):
        """Resample observations using Rademacher weights. Sign of
        residuals are randomly flipped."""
        fitter = self.fitter
        predicted = fitter.fit

        if fitter.dilution_correction:
            predicted = predicted / helpers.dilute(
                fitter.xdata[0], np.ones_like(predicted)
            )

        predicted = predicted.T
        residuals = fitter.data.to_numpy() - predicted

        residuals = residuals * rng.choice([-1, 1], size=(len(residuals), 1))
        sampled = predicted + residuals

        if fitter.normalise:
            sampled[0] = fitter.data.iloc[0]

        return pd.DataFrame(
            sampled,
            index=fitter.data.index,
            columns=fitter.data.columns,
        )
