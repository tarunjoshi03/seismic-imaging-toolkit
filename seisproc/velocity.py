"""
Velocity analysis by semblance scanning.

Velocity analysis is the first and most important step a seismic imager runs.
Given a CMP gather, the goal is to find, for each zero-offset time t0, the
normal-moveout velocity v_nmo that best flattens the reflection hyperbola

    t(x) = sqrt( t0^2 + x^2 / v_nmo^2 ).

The standard tool is the SEMBLANCE spectrum (Taner and Koehler, 1969): for a
grid of candidate (t0, v) pairs, the hyperbola is traced through the gather and
a coherence measure - semblance - is computed from the amplitudes lying along
it. Semblance is high where a candidate velocity matches a real reflection, so
the velocity spectrum shows bright spots whose (t0, v) coordinates are the
picks. Connecting those picks in time gives the velocity function used for NMO,
stacking, and migration.

Semblance is the normalized ratio of the energy of the stack to the stacked
energy, evaluated in a short time window of length 2w+1 samples:

                sum_t ( sum_x a(t,x) )^2
    S(t0,v) = ------------------------------
              N_x * sum_t sum_x a(t,x)^2

where the sum over t runs across the window and a(t,x) is the amplitude sampled
along the hyperbola at offset x. S ranges from 0 (incoherent) to 1 (perfectly
coherent).

References
----------
Taner, M.T. and Koehler, F. (1969) "Velocity spectra - digital computer
    derivation and applications of velocity functions." Geophysics 34 (6).
Yilmaz, O. (2001) "Seismic Data Analysis", 2nd ed., SEG.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class VelocitySpectrum:
    """Result of a semblance velocity scan."""
    semblance: np.ndarray       # shape (n_t0, n_v)
    t0_axis: np.ndarray         # zero-offset times (s)
    v_axis: np.ndarray          # candidate velocities (m/s)

    def pick_max(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Auto-pick the velocity function by taking the max-semblance velocity at
        each t0. Returns (t0_axis, v_picked).
        """
        idx = np.argmax(self.semblance, axis=1)
        return self.t0_axis, self.v_axis[idx]


def semblance_scan(
    gather: np.ndarray,
    dt: float,
    offsets: np.ndarray,
    v_min: float = 1400.0,
    v_max: float = 3600.0,
    n_v: int = 120,
    t_window: int = 8,
    t0_step: int = 1,
) -> VelocitySpectrum:
    """
    Compute the semblance velocity spectrum of a CMP gather.

    Parameters
    ----------
    gather : ndarray, shape (n_samples, n_offsets)
        The CMP gather amplitudes.
    dt : float
        Time sample interval (s).
    offsets : ndarray
        Source-receiver offsets (m), length n_offsets.
    v_min, v_max : float
        Velocity scan range (m/s).
    n_v : int
        Number of candidate velocities.
    t_window : int
        Half-length (samples) of the semblance time window.
    t0_step : int
        Step (samples) between scanned zero-offset times.

    Returns
    -------
    VelocitySpectrum
    """
    gather = np.asarray(gather, dtype=float)
    n_samples, n_off = gather.shape
    offsets = np.asarray(offsets, dtype=float)

    v_axis = np.linspace(v_min, v_max, n_v)
    t0_indices = np.arange(0, n_samples, t0_step)
    t0_axis = t0_indices * dt

    semblance = np.zeros((len(t0_indices), n_v))

    x2 = offsets ** 2  # precompute squared offsets

    for iv, v in enumerate(v_axis):
        inv_v2 = 1.0 / (v * v)
        for it, it0 in enumerate(t0_indices):
            t0 = it0 * dt
            # hyperbola traveltimes at each offset
            t_x = np.sqrt(t0 * t0 + x2 * inv_v2)
            # window around the hyperbola
            num = 0.0   # energy of the stack
            den = 0.0   # stacked energy
            count = 0
            for w in range(-t_window, t_window + 1):
                # sample index along the hyperbola for each offset, shifted by w
                idx = np.round((t_x) / dt).astype(int) + w
                valid = (idx >= 0) & (idx < n_samples)
                if not np.any(valid):
                    continue
                amps = np.zeros(n_off)
                amps[valid] = gather[idx[valid], np.arange(n_off)[valid]]
                stack = amps.sum()
                num += stack * stack
                den += np.sum(amps * amps)
                count += 1
            if den > 0 and count > 0:
                semblance[it, iv] = num / (n_off * den)

    return VelocitySpectrum(semblance=semblance, t0_axis=t0_axis, v_axis=v_axis)


def pick_velocity_auto(
    spectrum: VelocitySpectrum,
    smooth: int = 5,
    min_semblance: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Automatically pick a smooth velocity function from a semblance spectrum.

    Takes the maximum-semblance velocity at each time, rejects weak picks below
    `min_semblance`, fills gaps by interpolation, and lightly smooths.

    Parameters
    ----------
    spectrum : VelocitySpectrum
    smooth : int
        Moving-average half-window (samples) applied to the picked function.
    min_semblance : float
        Minimum semblance for a pick to be trusted.

    Returns
    -------
    (t0_axis, v_picked)
    """
    t0 = spectrum.t0_axis
    sem = spectrum.semblance
    v_axis = spectrum.v_axis

    peak_idx = np.argmax(sem, axis=1)
    peak_val = sem[np.arange(len(t0)), peak_idx]
    v_pick = v_axis[peak_idx]

    # reject weak picks, interpolate across them
    good = peak_val >= min_semblance
    if good.sum() >= 2:
        v_pick = np.interp(t0, t0[good], v_pick[good])

    # enforce monotonic non-decreasing velocity with depth (physically common)
    v_pick = np.maximum.accumulate(v_pick)

    # light smoothing
    if smooth and smooth > 0:
        k = 2 * smooth + 1
        kernel = np.ones(k) / k
        v_pick = np.convolve(np.pad(v_pick, smooth, mode="edge"), kernel, mode="valid")

    return t0, v_pick
