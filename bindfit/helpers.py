"""Miscellaneous fitting helper functions.

Mainly statistics calculations and data munging.
"""


import numpy as np


def ssr(residuals):
    """Calculate the sum of squares of given residuals."""
    return np.sum(np.square(residuals))


def cov(data, residuals, total=False):
    """Calculate the covariance of a fit."""
    # TODO: TEMP
    # Add axis to any single y arrays for generalised calcs
    if hasattr(residuals, "shape") and len(residuals.shape) == 1:
        residuals = residuals[np.newaxis]

    data_norm = normalise(data)

    if total:
        return np.var(residuals) / np.var(data_norm)
    else:
        return np.var(residuals, axis=1) / np.var(data_norm, axis=1)


def rms(residuals, total=False):
    """Calculate RMS errors from residuals.

    Parameters
    ----------
    residuals : array_like
        3D array of residuals corresponding to each input y

    Returns
    -------
    rms : array
        1D array of RMS values for each fitted y
    """
    # TODO: TEMP
    # Add axis to single y arrays for generalised calcs
    if hasattr(residuals, "shape") and len(residuals.shape) == 1:
        residuals = residuals[np.newaxis]

    r = np.array(residuals)
    sqr = np.square(r)

    if total:
        return np.sqrt(np.mean(sqr))
    else:
        return np.sqrt(np.mean(sqr, axis=1))


def normalise(data, scale=1):
    """Normalise a 2D array of observations.
    Subtract initial values, optionally scaled by relative concentration.

    Parameters
    ----------
    data : ndarray
        N x M array of N dependent variables, M observations
    scale : ndarray | float, optional
        Relative concentration at each observation. Defaults to 1.

    Returns
    -------
    data_norm : ndarray
        N x M array of normalised input data
    """

    return data - data[:, :1] * scale


def denormalise(data, data_norm, scale=1):
    """Denormalise a dataset given original non-normalised input data.
    Restore the scaled initial values to the normalised data.

    Parameters
    ----------
    data : ndarray
        Original non-normalised N x M array
    data_norm : ndarray
        Normalised N x M array
    scale : ndarray | float, optional
        Use the same scaling factor as for normalisation. Defaults to 1.

    Returns
    -------
    data_denorm : ndarray
        N x M array of denormalised input data_norm
    """
    return data_norm + data[:, :1] * scale


def dilute(h0, data):
    """Apply dilution factor to a dataset.

    Parameters
    ----------
    h0 : ndarray
        1D array of M observations of Host concentrations
    data : ndarray
        (ydata)
        Y x M array of non-normalised observations of dependent variables

    Returns
    -------
    y_dil : ndarray
        Y x M array of input data with dilution factor applied
    """
    y = data
    dilfac = h0 / h0[0]
    dilmat = np.tile(dilfac, (y.shape[0], 1))
    y_dil = y * dilmat
    return y_dil
