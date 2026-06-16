"""
Normal-moveout (NMO) correction.

Once a velocity function v_nmo(t0) is known from velocity analysis, NMO
correction flattens each reflection hyperbola in a CMP gather. For a sample at
offset x whose energy lies on the hyperbola

    t(x) = sqrt( t0^2 + x^2 / v_nmo^2 ),

NMO maps that sample back to its zero-offset time t0 by applying the shift

    dt_nmo = t(x) - t0.

After correction every reflection is horizontal across offset, so the traces
can be summed (stacked) in phase. Large NMO shifts at shallow times and far
offsets stretch the wavelet; samples whose stretch exceeds a threshold are
muted to avoid injecting low-frequency noise into the stack.

References
----------
Yilmaz, O. (2001) "Seismic Data Analysis", 2nd ed., SEG, Chapter 3.
"""

from __future__ import annotations

import numpy as np


def nmo_correction(
    gather: np.ndarray,
    dt: float,
    offsets: np.ndarray,
    v_nmo: np.ndarray,
    t0_axis: np.ndarray | None = None,
    stretch_mute: float = 1.5,
) -> np.ndarray:
    """
    Apply NMO correction to a CMP gather.

    Parameters
    ----------
    gather : ndarray, shape (n_samples, n_offsets)
        Input CMP gather.
    dt : float
        Time sample interval (s).
    offsets : ndarray
        Source-receiver offsets (m).
    v_nmo : ndarray
        NMO velocity at each sample time. Either length n_samples (one value per
        sample) or, together with `t0_axis`, a coarser function to be interpolated.
    t0_axis : ndarray, optional
        Times (s) at which v_nmo is defined. If None, v_nmo is assumed to be
        defined at every sample.
    stretch_mute : float
        Maximum allowed NMO stretch factor before muting. A value of 1.5 means
        samples stretched by more than 50 percent are zeroed.

    Returns
    -------
    corrected : ndarray, shape (n_samples, n_offsets)
    """
    gather = np.asarray(gather, dtype=float)
    n_samples, n_off = gather.shape
    offsets = np.asarray(offsets, dtype=float)
    times = np.arange(n_samples) * dt

    # build a per-sample velocity profile
    if t0_axis is not None:
        v_profile = np.interp(times, t0_axis, v_nmo)
    else:
        v_profile = np.asarray(v_nmo, dtype=float)
        if len(v_profile) != n_samples:
            v_profile = np.interp(
                times, np.linspace(times[0], times[-1], len(v_profile)), v_profile
            )

    corrected = np.zeros_like(gather)

    for j, x in enumerate(offsets):
        for it0 in range(n_samples):
            t0 = times[it0]
            v = v_profile[it0]
            t_x = np.sqrt(t0 * t0 + (x / v) ** 2)
            # stretch factor: d(t_x)/d(t0) = t_x / t0 (for t0 > 0)
            if t0 > 0:
                stretch = t_x / t0
            else:
                stretch = np.inf
            if stretch > stretch_mute:
                continue
            # linear interpolation of the sample at time t_x
            src = t_x / dt
            i0 = int(np.floor(src))
            frac = src - i0
            if 0 <= i0 < n_samples - 1:
                corrected[it0, j] = (
                    (1 - frac) * gather[i0, j] + frac * gather[i0 + 1, j]
                )
            elif i0 == n_samples - 1:
                corrected[it0, j] = gather[i0, j]

    return corrected
