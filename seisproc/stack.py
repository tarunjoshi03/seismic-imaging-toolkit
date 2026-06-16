"""
Stacking.

After NMO correction, the reflections in a CMP gather are flat across offset,
so the traces can be summed to produce a single zero-offset trace. Because the
signal is coherent (in phase) while the random noise is not, summing N traces
boosts the signal-to-noise ratio by roughly sqrt(N). The stack is the basic
data-reduction and noise-suppression step that turns a prestack survey into a
zero-offset section ready for migration.

References
----------
Yilmaz, O. (2001) "Seismic Data Analysis", 2nd ed., SEG, Chapter 1.
"""

from __future__ import annotations

import numpy as np


def stack_gather(corrected: np.ndarray, normalize: bool = True) -> np.ndarray:
    """
    Stack an NMO-corrected CMP gather to a single zero-offset trace.

    Parameters
    ----------
    corrected : ndarray, shape (n_samples, n_offsets)
        NMO-corrected gather.
    normalize : bool
        If True, divide by the number of live (non-zero) samples at each time so
        that muting at far offsets does not artificially reduce amplitudes.

    Returns
    -------
    trace : ndarray, shape (n_samples,)
    """
    corrected = np.asarray(corrected, dtype=float)
    if normalize:
        live = np.sum(corrected != 0.0, axis=1)
        live = np.where(live == 0, 1, live)
        return np.sum(corrected, axis=1) / live
    return np.sum(corrected, axis=1)


def stack_section(
    gathers: list,
    dt: float,
    offsets: np.ndarray,
    velocity_function,
    t0_axis: np.ndarray | None = None,
    stretch_mute: float = 1.5,
) -> np.ndarray:
    """
    NMO-correct and stack a list of CMP gathers into a zero-offset section.

    Parameters
    ----------
    gathers : list of ndarray
        Each entry is a CMP gather of shape (n_samples, n_offsets).
    dt : float
        Time sample interval (s).
    offsets : ndarray
        Source-receiver offsets (m).
    velocity_function : ndarray or callable
        Either a single velocity array applied to all CMPs, or a callable
        index -> velocity array for laterally varying velocity.
    t0_axis : ndarray, optional
        Times at which the velocity function is defined.
    stretch_mute : float
        NMO stretch mute threshold.

    Returns
    -------
    section : ndarray, shape (n_samples, n_cmps)
    """
    from .nmo import nmo_correction

    n_cmps = len(gathers)
    n_samples = gathers[0].shape[0]
    section = np.zeros((n_samples, n_cmps))

    for i, g in enumerate(gathers):
        if callable(velocity_function):
            v = velocity_function(i)
        else:
            v = velocity_function
        corr = nmo_correction(g, dt, offsets, v, t0_axis=t0_axis,
                              stretch_mute=stretch_mute)
        section[:, i] = stack_gather(corr)

    return section


def signal_to_noise_gain(n_traces: int) -> float:
    """Theoretical stacking S/N improvement factor, sqrt(N)."""
    return float(np.sqrt(n_traces))
