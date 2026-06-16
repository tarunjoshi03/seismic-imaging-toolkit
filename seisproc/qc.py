"""
Quality-control metrics for seismic processing.

Quality control is a core part of a seismic imager's daily work: every
processing step must be checked to confirm it improved the data rather than
introducing artifacts. This module provides the standard QC measures used to
judge velocity analysis, NMO, stacking, and migration.

References
----------
Yilmaz, O. (2001) "Seismic Data Analysis", 2nd ed., SEG.
"""

from __future__ import annotations

import numpy as np


def trace_snr(trace: np.ndarray, signal_window: tuple, noise_window: tuple,
              dt: float) -> float:
    """
    Estimate signal-to-noise ratio (dB) of a trace from a signal window and a
    noise window.

    Parameters
    ----------
    trace : ndarray
        Seismic trace.
    signal_window : (t_start, t_end) in seconds
        Window containing reflection signal.
    noise_window : (t_start, t_end) in seconds
        Window containing background noise (no reflections).
    dt : float
        Sample interval (s).

    Returns
    -------
    snr_db : float
    """
    trace = np.asarray(trace, dtype=float)
    s0, s1 = int(signal_window[0] / dt), int(signal_window[1] / dt)
    n0, n1 = int(noise_window[0] / dt), int(noise_window[1] / dt)
    sig_power = np.mean(trace[s0:s1] ** 2)
    noise_power = np.mean(trace[n0:n1] ** 2)
    if noise_power <= 0:
        return np.inf
    return 10.0 * np.log10(sig_power / noise_power)


def stack_snr_improvement(
    single_trace: np.ndarray,
    stacked_trace: np.ndarray,
    signal_window: tuple,
    noise_window: tuple,
    dt: float,
) -> dict:
    """
    Compare S/N before and after stacking.

    Returns a dict with single-trace S/N, stacked S/N, the measured improvement
    in dB, and the theoretical sqrt(N) gain for reference.
    """
    snr_single = trace_snr(single_trace, signal_window, noise_window, dt)
    snr_stack = trace_snr(stacked_trace, signal_window, noise_window, dt)
    return {
        "snr_single_db": snr_single,
        "snr_stacked_db": snr_stack,
        "improvement_db": snr_stack - snr_single,
    }


def semblance_quality(spectrum) -> dict:
    """
    Summarize the quality of a velocity spectrum: peak semblance, mean of the
    per-time maxima, and the fraction of times with a confident pick.

    Parameters
    ----------
    spectrum : VelocitySpectrum

    Returns
    -------
    dict
    """
    sem = spectrum.semblance
    peak_per_t = sem.max(axis=1)
    return {
        "max_semblance": float(sem.max()),
        "mean_peak_semblance": float(np.mean(peak_per_t)),
        "fraction_confident": float(np.mean(peak_per_t > 0.3)),
    }


def focusing_metric(section: np.ndarray) -> float:
    """
    A simple focusing measure for migrated images: the kurtosis of the amplitude
    distribution. A well-focused, migrated image (energy concentrated at
    reflectors) has higher kurtosis than a smeared, unmigrated one.

    Parameters
    ----------
    section : ndarray

    Returns
    -------
    kurtosis : float
    """
    x = np.asarray(section, dtype=float).ravel()
    x = x - x.mean()
    var = np.mean(x ** 2)
    if var <= 0:
        return 0.0
    return float(np.mean(x ** 4) / (var ** 2))
