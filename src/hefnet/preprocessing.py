"""Splitting the hourly temperature series into windows and computing anomalies.

The operations and their order follow the original analysis exactly
(gap filling -> removal of the mean diurnal cycle -> removal of a linear trend),
so that the networks are reproduced bit for bit.
"""
import numpy as np
from scipy import signal


def split_windows(values, times, skip_hours, window_hours):
    """Cut (time, lat, lon) values into non-overlapping windows after the spin-up.

    Returns arrays of shape (window, hour, lat, lon) and (window, hour).
    An incomplete last window is dropped.
    """
    values, times = values[skip_hours:], times[skip_hours:]
    n_windows = values.shape[0] // window_hours
    n = n_windows * window_hours
    shape = (n_windows, window_hours) + values.shape[1:]
    return values[:n].reshape(shape).copy(), times[:n].reshape(n_windows, window_hours)


def fill_gaps(window):
    """Linearly interpolate missing values along time, grid point by grid point (in place)."""
    t = np.arange(window.shape[0])
    for i, j in zip(*np.nonzero(np.isnan(window).any(axis=0))):
        ts = window[:, i, j]
        ok = ~np.isnan(ts)
        window[:, i, j] = np.interp(t, t[ok], ts[ok])
    return window


def remove_diurnal_cycle(window):
    """Subtract the mean of each hour of the day within the window (in place)."""
    for h in range(24):
        window[h::24] -= window[h::24].mean(axis=0)
    return window


def compute_anomalies(windows):
    """Gap-filled temperatures and anomalies for every window.

    Parameters
    ----------
    windows : array (window, hour, lat, lon)

    Returns
    -------
    filled : array like ``windows`` with gaps filled
    anomalies : array like ``windows``; diurnal cycle and linear trend removed per window
    """
    filled = np.empty_like(windows)
    anomalies = np.empty_like(windows)
    for w in range(windows.shape[0]):
        win = fill_gaps(windows[w].copy())
        filled[w] = win
        remove_diurnal_cycle(win)
        anomalies[w] = signal.detrend(win, axis=0)
    return filled, anomalies
