import time
from itertools import product

import pandas as pd
import numpy as np

import scipy
import scipy.optimize
from scipy import stats

from . import functions, helpers


class Fitter:
    """Fitter class for optimising binding constant functions.

    Parameters
    ----------
    data : pandas.DataFrame, MxN matrix
        Input data matrix with M columns of index variables (e.g. Host, Guest)
        and N columns observed data variables
    function : function
        The fitter function to use for optimisation
    normalise : boolean, optional
        Whether to subtract initial x values before fitting, defaults to True
    log_space : boolean, optional
        Whether to fit constants that must be positive as their natural log,
        defaults to True. See `run_scipy`.
    params : dict
        Dict of initial values for parameters to pass to the fitting func
        Value of parameter keys depends on the fitting function selected
        Example:
        {
            "k": {
                "init": 100.0,
                "bounds": {
                    "min": 0.0,
                    "max": None,
                },
            },
        }

    Attributes
    ----------
    xdata : array_like, 2xN matrix
        Host/Guest data matrix, one variable per row
    ydata : array_like, MxN matrix
        Observed data matrix, one variable per row
    function : function
        The fitter function to use for optimisation
    normalise : boolean, optional
        Whether to normalise the x data before fitting
    dilution_correction: boolean, optional
        Whether to apply dilution correction to the y data before fitting
    params : dict
        Dict of initial values for parameters passed to the fitting func
        See above for example format
    time : string
        Populated after fitting, total time taken to fit
    success : boolean
        Populated after fitting, whether the optimiser reports convergence
    message : string
        Populated after fitting, the optimiser's reason for stopping
    fit : array_like, MxN matrix
        Fit curve matrix, same dimensions as ydata
    residuals : array_like, MxN matrix
        Observed data fit residuals matrix, same dimensions as ydata
    coeffs : array_like, (1:1 - 2|1:2 - 3)xM matrix
        Fit coefficients
    molefrac : array_like, (1:1 - 2|1:2 - 3)xN matrix
        Fit molefractions
    """

    # Dict mapping model function names to coefficient names
    MODEL_COEFFS_MAP = {
        "nmr_1to1": ["h", "hg"],
        "nmr_1to2": ["h", "hg", "hg2"],
        "nmr_1to3": ["h", "hg", "hg2", "hg3"],
        "nmr_2to1": ["h", "hg", "h2g"],
        "nmr_3to1": ["h", "hg", "h2g", "h3g"],
        "nmr_dimer": ["h", "hs", "he"],
        "nmr_coek": ["h", "hs", "he"],
        "uv_1to1": ["h", "hg"],
        "uv_1to2": ["h", "hg", "hg2"],
        "uv_1to3": ["h", "hg", "hg2", "hg3"],
        "uv_2to1": ["h", "hg", "h2g"],
        "uv_3to1": ["h", "hg", "h2g", "h3g"],
        "uv_dimer": ["h", "hs", "he"],
        "uv_coek": ["h", "hs", "he"],
    }

    # L-BFGS-B stops when an iteration lowers the SSR by at most this
    # fraction. The SSR of the example data has rounding noise of 1e-15 to
    # 1e-13 of its value near the optimum, so this is well above the noise
    # and well below any change that moves a constant by 0.01%.
    LBFGSB_FTOL = 1e-10
    # Or when no gradient entry of the scaled SSR is above this, i.e. a 1%
    # change in a log-space constant changes the SSR by at most 1e-8
    LBFGSB_GTOL = 1e-6
    # Lowest SSR scale, as a fraction of the sum of squares of the data S.
    # Rounding noise in the SSR is about 2 * 2.2e-16 * sqrt(SSR * S), which
    # at this floor is 4e-12 of the SSR, still below LBFGSB_FTOL.
    LBFGSB_SCALE_FLOOR = 1e-8

    # Coefficient names where they differ from the species names
    MODEL_COEFFS_NAMES = {
        "nmr_dimer": ["monomer", "aggregate"],
        "nmr_coek": ["monomer", "aggregate"],
        "uv_dimer": ["monomer", "aggregate"],
        "uv_coek": ["monomer", "aggregate"],
    }

    def __init__(
        self,
        data,
        function,
        # Initial parameter guesses for the fit
        params=None,
        # Whether to subtract initial values before fitting
        normalise=True,
        # Whether to apply dilution correction before fitting
        dilution_correction=False,
        # Whether to fit positive constants as their natural log
        log_space=True,
    ):
        # Data in pandas DataFrame format, with x columns set as index
        self.data = data

        # Munge data into old expected format
        # TODO: Ideally should modify other functions to use dataframe format
        # But this is the quickest solution for the moment
        # Bindfit expects each variable as row
        # np.asarray(list()) required to convert index list of tuples to normal
        # numpy matrix
        # xdata : array_like, 2xN matrix
        #     Host/Guest data matrix, one variable per row
        # ydata : array_like, MxN matrix
        #     Observed data matrix, one variable per row
        self.xdata = np.transpose(np.asarray(list(data.index.to_numpy())))
        self.ydata = np.transpose(data.to_numpy())

        self.function = function

        # Fitter options
        self.normalise = normalise
        self.dilution_correction = dilution_correction
        self.log_space = log_space

        # Apply dilution correction
        # TODO: Does this belong here? Or should it only be applied temporarily
        # during the fit?
        if dilution_correction:
            self.ydata = helpers.dilute(self.xdata[0], self.ydata)

        # Populated on Fitter.run
        self._params_raw = None
        self.optimiser_result = None
        self.fit_options = None
        self.method = None
        self.params = params  # Initialise with optimised param results
        # from previous run
        # Used with post-fit Monte Carlo calculation
        self.time = None
        self.success = None
        self.message = None
        self.fit = None
        self.residuals = None
        self.coeffs = None
        self.molefrac = None

    def _preprocess(self, ydata):
        # Preprocess data based on Fitter options
        # Returns modified processed copy of input data
        d = ydata

        if self.normalise:
            d = helpers.normalise(d)

        return d

    def _postprocess(self, ydata, yfit):
        # Postprocess fitted data based on Fitter options
        f = yfit

        if self.normalise:
            f = helpers.denormalise(ydata, yfit)

        return f

    def run_scipy(  # noqa: C901
        self,
        params_init,
        save=True,
        xdata=None,
        ydata=None,
        method="Nelder-Mead",
        fit_options=None,
    ):
        """Fit data given initial parameter guesses.

        Parameters
        ----------
        params_init : `dict`
            Initial parameter guesses for fitter.
        save : `boolean`
            If True, process and save optimisation results.
            If False, return raw optimised params.
        xdata : `ndarray`, optional
            Modified input array.
            (used with save=False for Monte Carlo error calculation)
        ydata : `ndarray`, optional
            Modified input array.
            (used with save=False for Monte Carlo error calculation)
        method : `string`, optional
            The fitting method to use.
        fit_options : dict, optional
            Ridge settings (ridge, lam), tolerance (tol) and SciPy options.
            L-BFGS-B uses scaled ftol and gtol unless overridden.

        Notes
        -----
        With `log_space`, each parameter of a model whose parameters must be
        positive (binding and aggregation models) is fitted as its natural
        log. A lower bound of 0 or less then becomes no bound, so the
        optimiser cannot stick at 0. A parameter with an initial value or
        upper bound of 0 or less is fitted linearly. Results are always
        linear.

        Raises
        ------
        ValueError
            If no constants the optimiser tries give a finite fit, or if a
            constant that must be positive ends at 0 or less. The second
            happens with L-BFGS-B from a start of 0 or less.
        """
        # Set input data
        x = self.xdata if xdata is None else xdata
        y = self._preprocess(self.ydata if ydata is None else ydata)

        # Override with user supplied data
        method = method or "Nelder-Mead"
        fit_options = {
            "ridge": False,
            "lam": 3e-5,
            "tol": 1e-8 if method == "Nelder-Mead" else None,
            "options": {},
            **(fit_options or {}),
        }
        fit_options["options"] = dict(fit_options["options"] or {})
        ridge = fit_options["ridge"]
        lam = fit_options["lam"]
        # Sort parameter dict into ordered array of parameters and bounds
        p = []
        b = []
        for key, value in sorted(params_init.items()):
            p.append(value["init"])
            b.append([value["bounds"]["min"], value["bounds"]["max"]])

        p, b, logs = self._optimiser_space(p, b)

        def to_linear(q):
            q = np.array(q, dtype=float)
            with np.errstate(over="ignore", under="ignore"):
                q[logs] = np.exp(q[logs])
            return q

        def objective(q):
            try:
                with np.errstate(all="ignore"):
                    ssr = self.function.objective(
                        to_linear(q), x, y, True, ridge=ridge, lam=lam
                    )
            except np.linalg.LinAlgError:
                # The model cannot be solved here, so move away
                return np.inf
            # Non-finite SSR sorts wrongly in Nelder-Mead
            return ssr if np.isfinite(ssr) else np.inf

        options = fit_options["options"].copy()
        if method == "Nelder-Mead" and logs.any():
            options.setdefault(
                "initial_simplex", self._initial_simplex(p, logs)
            )

        # Run optimizer
        tic = time.perf_counter()
        bounds = b if any(v is not None for v in np.ravel(b)) else None
        # Finite differences at an infinite SSR give NaN gradients
        with np.errstate(invalid="ignore"):
            if method == "L-BFGS-B":
                result = self._run_lbfgsb(
                    objective,
                    p,
                    bounds,
                    np.sum(np.square(y)),
                    tol=fit_options["tol"],
                    options=options,
                )
            else:
                result = scipy.optimize.minimize(
                    objective,
                    p,
                    bounds=bounds,
                    method=method,
                    tol=fit_options["tol"],
                    options=options,
                )
        toc = time.perf_counter()
        result.x = to_linear(result.x)

        if self.function.positive and not functions.is_positive(result.x):
            raise ValueError(
                f"{method} ended with a constant of 0 or less - start each "
                "constant above 0"
            )

        if not np.isfinite(result.fun):
            raise ValueError(
                f"{method} found no constants that give a finite fit - check "
                "that the data are finite and try other start values"
            )

        # Calculate fitted data with optimised parameters.
        # Force molefraction (not free concentration) calculation for proper
        # fitting in UV models.
        ydata_init = self.ydata[:, 0] if ydata is None else ydata[:, 0]
        (
            fit_norm,
            residuals,
            coeffs_raw,
            molefrac_raw,
            coeffs,
            molefrac,
        ) = self.function.objective(
            result.x,
            x,
            y,
            scalar=False,
            ydata_init=ydata_init,
            ridge=ridge,
            lam=lam,
        )

        # Postprocessing
        # Populate fit results dict
        results = {}

        # Save time taken to fit
        results["time"] = toc - tic

        # Save optimiser convergence status
        results["success"] = bool(result.success)
        results["message"] = str(result.message)

        # Save raw optimised params arra
        results["_params_raw"] = result.x

        # Postprocess (denormalise) and save fitted data
        fit = self._postprocess(
            self.ydata if ydata is None else ydata, fit_norm
        )
        results["fit"] = fit

        results["residuals"] = residuals

        results["coeffs"] = coeffs
        results["coeffs_raw"] = coeffs_raw

        # Calculate final molefrac (including host, function-specific)
        results["molefrac"] = molefrac
        results["molefrac_raw"] = molefrac_raw

        # Calculate fit uncertainty statistics
        err = self.statistics(result.x, fit, coeffs_raw, residuals)

        # Parse final optimised parameters and errors into parameters dict
        results["params"] = self.function.format_params(
            params_init, result.x, err
        )

        if save:
            # Save fit results dict to object instance
            for key, value in results.items():
                setattr(self, key, value)

            self.optimiser_result = result
            self.method = method
            self.fit_options = fit_options

            # self.calc_monte_carlo(5, [0.02, 0.01], 0.005)
        else:
            # Return results dict without saving
            return results

    def _run_lbfgsb(
        self, objective, params, bounds, data_scale, tol=None, options=None
    ):
        """Run L-BFGS-B with tolerances relative to the SSR.

        scipy's L-BFGS-B stops when (f_k - f_k+1) / max(|f_k|, |f_k+1|, 1)
        is at most ftol, or when the largest projected gradient entry is at
        most gtol. For an SSR below 1 both tests are absolute, so one
        tolerance stops a fit early at one data scale and runs it into
        rounding noise at another. Rounding noise ends the fit with an
        "ABNORMAL" line search, and 1e-13 changes in the start values decide
        which way it goes.

        Each run divides the SSR by its value at the start, so both tests
        are relative. A second run starts where the first ends, so its SSR
        is close to 1 near the optimum. Where the model fits the data
        exactly, the SSR is rounding noise, so the scale stays above
        `LBFGSB_SCALE_FLOOR` times the sum of squares of the data.

        Gradients are central differences with a step relative to each
        parameter, cbrt(machine epsilon) * max(1, |x|). They are more
        accurate than scipy's default forward differences with an absolute
        step of 1e-8.

        Parameters
        ----------
        objective : `callable`
            SSR as a function of the parameters in optimiser space.
        params : `ndarray`
            Initial values in optimiser space.
        bounds : `list` or None
            [min, max] bounds in optimiser space.
        data_scale : `float`
            Sum of squares of the data the SSR is found for.

        Returns
        -------
        result : `scipy.optimize.OptimizeResult`
            Result of the second run, with `fun` as the SSR.
        """
        options = {
            "ftol": self.LBFGSB_FTOL if tol is None else tol,
            "gtol": self.LBFGSB_GTOL if tol is None else tol,
            **(options or {}),
        }
        floor = self.LBFGSB_SCALE_FLOOR * data_scale
        start = params
        for _ in range(2):
            ssr = objective(start)
            scale = ssr if np.isfinite(ssr) and ssr > 0 else 1.0
            scale = max(scale, floor)
            result = scipy.optimize.minimize(
                lambda q, scale=scale: objective(q) / scale,
                start,
                method="L-BFGS-B",
                jac="3-point",
                bounds=bounds,
                options=options,
            )
            result.fun = result.fun * scale
            start = result.x
        return result

    def _optimiser_space(self, params, bounds):
        """Return initial values and bounds in the space the optimiser uses.

        Parameters
        ----------
        params : `list`
            Initial parameter values, linear.
        bounds : `list`
            [min, max] bounds for each parameter, linear. None for no bound.

        Returns
        -------
        params : `ndarray`
            Initial values, as natural logs where fitted in log space.
        bounds : `list`
            [min, max] bounds in the same space.
        logs : `ndarray`
            Boolean mask of the parameters fitted in log space.
        """
        params = np.array(params, dtype=float)
        bounds = [list(bound) for bound in bounds]

        # Start inside the bounds, as scipy would, but without its warning
        for i, (lower, upper) in enumerate(bounds):
            if lower is not None:
                params[i] = max(params[i], lower)
            if upper is not None:
                params[i] = min(params[i], upper)

        logs = np.zeros(len(params), dtype=bool)
        if not (self.log_space and self.function.positive):
            return params, bounds, logs

        for i, (lower, upper) in enumerate(bounds):
            if params[i] <= 0 or (upper is not None and upper <= 0):
                # No positive value to start from or fit within
                continue
            logs[i] = True
            params[i] = np.log(params[i])
            bounds[i] = [
                np.log(lower) if lower is not None and lower > 0 else None,
                np.log(upper) if upper is not None else None,
            ]

        return params, bounds, logs

    @staticmethod
    def _initial_simplex(params, logs):
        """Return a Nelder-Mead start simplex.

        Each vertex moves one parameter by 5% of its value, as scipy does for
        linear parameters. For a log parameter this is a step of log(1.05),
        so the simplex has the same vertices in linear units as a linear fit.
        """
        simplex = np.tile(params, (len(params) + 1, 1))
        for i, value in enumerate(params):
            if logs[i]:
                step = np.log(1.05)
            elif value != 0:
                step = 0.05 * value
            else:
                step = 0.00025
            simplex[i + 1, i] += step
        return simplex

    def statistics(self, params, fit, coeffs, residuals):
        """Calculate fit statistics.

        Returns
        -------
        ci : `float`
            Confidence interval.
            Asymptotic error for non-linear parameter estimate.
        # Standard deviation of calculated y
        # Standard deviation of calculated coefficients
        """
        # Calculate deLevie uncertainty
        d = np.float64(1e-6)  # delta

        # 0. Calculate partial differentials for each parameter
        diffs = []
        for i, pi in enumerate(params):
            # Shift the ith parameter's value by delta
            pi_shift = pi * (1 + d)
            params_shift = np.copy(params)
            params_shift[i] = pi_shift

            # Calculate fit with modified parameter set
            x = self.xdata
            y = self._preprocess(self.ydata)
            ydata_init = self.ydata[:, 0]
            fit_shift_norm, _, _, _, _, _ = self.function.objective(
                params_shift,
                x,
                y,
                scalar=False,
                ydata_init=ydata_init,
                fit_coeffs=coeffs,
            )
            fit_shift = self._postprocess(self.ydata, fit_shift_norm)

            # Calculate partial differential
            # Flatten numerator into 1D array (TODO: is this correct?)
            # Add some small error to prevent div by 0
            num = (fit_shift - fit).flatten()
            denom = pi_shift - pi
            with np.errstate(divide="ignore", invalid="ignore"):
                diffs.append(np.divide(num, denom))

        diffs = np.array(diffs)

        # 1. Calculate PxP matrix M and invert
        P = len(params)
        M = np.zeros((P, P))
        for i, j in product(range(P), range(P)):
            M[i, j] = np.sum(diffs[i] * diffs[j])

        try:
            M_inv = np.linalg.inv(M)
        except np.linalg.LinAlgError:
            # A parameter has no effect on the fit, so no error can be found
            return np.full(P, np.nan)
        m_diag = np.diagonal(M_inv)

        # 2. Calculate standard deviations sigma of P parameters pi
        # Sum of squares of residuals
        ssr = np.sum(np.square(residuals))
        # Degrees of freedom:
        # N datapoints - N fitted params - N calculated coefficients
        d_free = self.ydata.size - len(params) - coeffs.size

        # Errors that cannot be found, e.g. from a near singular matrix,
        # become NaN
        with np.errstate(divide="ignore", invalid="ignore"):
            sigma = np.sqrt((m_diag * ssr) / (d_free - 1))

            # 3. Calculate confidence intervals
            # Calculate t-value at 95%
            # Studnt, n=d_free, p<0.05, 2-tail
            t = stats.t.ppf(1 - 0.025, d_free)

            # ci = np.array([params - t * sigma, params + t * sigma])
            ci_percent = (t * sigma) / np.abs(params) * 100

        return ci_percent

    def calc_monte_carlo(self, n_iter, xdata_error, ydata_error, method=None):
        """Calculate fit error using Monte Carlo method.

        Parameters
        ----------
        n_iter : `int`
            Number of Monte Carlo iterations.
        xdata_error : `ndarray`
            N array of N percentage errors corresponding to N rows of xdata.
        ydata_error : `float`
            Float corresponding to N percentage error on each row of ydata.

        Returns
        -------
        Something.
        """
        xdata = self.xdata
        ydata = self.ydata

        # Convert params results to params_init array to use as input
        # to run_scipy
        # TODO: make params_init same format as params result
        # params_init = {}
        # for key, param in self.params.items():
        #     params_init[key] = param["value"]

        # Copy parameter results array and set inital values to optimised
        # parameter results to use as input to run_scipy
        params_init = {}
        for key, param in self.params.items():
            params_init[key] = param
            params_init[key]["init"] = param["value"]

        params_arr = np.zeros((n_iter, len(params_init)))

        for n in range(n_iter):
            # Calculate error multiplier arrays matching ydata, xdata shapes
            xdata_error_arr = (
                np.random.standard_normal(xdata.shape)
                * np.tile(xdata_error, (xdata.shape[1], 1)).T
                + 1
            )
            ydata_error_arr = (
                np.random.standard_normal(ydata.shape) * ydata_error + 1
            )

            # Calculated shifted input data
            xdata_shift = xdata * xdata_error_arr
            ydata_shift = ydata * ydata_error_arr

            results = self.run_scipy(
                params_init=params_init,
                save=False,
                xdata=xdata_shift,
                ydata=ydata_shift,
                method=method,
            )

            # Log resulting params
            params_arr[n] = results["_params_raw"]

        percentile_params = np.percentile(params_arr, [2.5, 97.5], axis=0).T

        # Calculate errors and update input params dict with results
        for i, (key, param) in enumerate(sorted(self.params.items())):
            p = param["value"]  # Actual param result
            per = percentile_params[i]  # Calc'd percentile for this param

            lower = (100 * (per[0] - p)) / p
            upper = (100 * (per[1] - p)) / p

            param["mc"] = [lower, upper]

        return self.params

    @property
    def fit_curve(self):
        """Return fit curve data as pandas DataFrame"""
        fit_curve = self.data.copy(deep=True)
        fit_curve[:] = np.transpose(self.fit)
        return fit_curve

    @property
    def fit_residuals(self):
        """Return fit residuals data as pandas DataFrame"""
        fit_residuals = self.data.copy(deep=True)
        fit_residuals[:] = np.transpose(self.fit - self.ydata)
        return fit_residuals

    @property
    def fit_molefractions(self):
        """Return optimised molefractions table as pandas DataFrame"""
        # Build DataFrame of molefractions with x vars and column names
        return (
            pd.DataFrame(np.transpose(self.molefrac))
            .set_index(self.data.index)
            .set_axis(self.MODEL_COEFFS_MAP[self.function.f.__name__], axis=1)
        )

    @property
    def coefficient_names(self):
        """Return the names of the fitted coefficients"""
        name = self.function.f.__name__
        return self.MODEL_COEFFS_NAMES.get(name, self.MODEL_COEFFS_MAP[name])

    @property
    def fit_coefficients(self):
        """Return optimised coefficients table as pandas DataFrame"""
        return (
            pd.DataFrame(np.transpose(self.coeffs))
            # Set index to fit column names
            .set_index(self.data.columns.rename("name"))
            # Set coefficient column names
            .set_axis(self.coefficient_names, axis=1)
        )

    @property
    def fit_summary(self):
        """Return fit summary data as pandas DataFrame"""
        return pd.DataFrame(
            [
                [
                    self.function.f.__name__,
                    self.time,
                    helpers.ssr(self.residuals),
                    np.array(self.fit).size,
                    len(self.params) + np.array(self.coeffs_raw).size,
                ]
            ],
            columns=[
                "model",
                "time",
                "ssr",
                "n_y",
                "n_params",
            ],
        ).set_index("model")

    @property
    def fit_quality(self):
        """Return fit quality statistics as pandas DataFrame"""
        return (
            pd.DataFrame(
                np.transpose(
                    [
                        helpers.rms(self.residuals),
                        helpers.cov(self.ydata, self.residuals),
                    ]
                ),
                columns=["rms", "cov"],
            )
            # Set index to fit column names
            # Doing it this way instead of setting index in constructor as
            # this allows us to use a custom named index
            .set_index(self.data.columns.rename("fit"))
        )
