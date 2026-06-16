"""
Synthetic seismic data generation for testing and teaching.

Real seismic data (SEG-Y shot gathers, CMP gathers) is large and not always at
hand. This module forward-models synthetic common-midpoint (CMP) gathers and
zero-offset sections with known ground-truth velocities, so the whole imaging
workflow - velocity analysis, NMO, stack, migration - can be exercised and
unit-tested against answers we know in advance.

A CMP gather is a collection of traces that share the same surface midpoint
between source and receiver, recorded at increasing source-receiver offset. A
flat reflector appears in the gather as a hyperbola

    t(x) = sqrt( t0^2 + x^2 / v_nmo^2 )

where t0 is the zero-offset two-way traveltime, x is the offset, and v_nmo is
the normal-moveout (stacking) velocity. Recovering v_nmo from the curvature of
that hyperbola is the central task of velocity analysis.

References
----------
Yilmaz, O. (2001) "Seismic Data Analysis", 2nd ed., SEG.
Sheriff, R.E. and Geldart, L.P. (1995) "Exploration Seismology", 2nd ed.,
    Cambridge University Press.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Reflector:
    """A single flat reflector in a CMP gather."""
    t0: float          # zero-offset two-way time (s)
    v_nmo: float       # NMO velocity (m/s)
    amplitude: float = 1.0


@dataclass
class CMPGather:
    """A synthetic common-midpoint gather with ground-truth reflectors."""
    data: np.ndarray            # shape (n_samples, n_offsets)
    dt: float                   # time sample interval (s)
    offsets: np.ndarray         # source-receiver offsets (m)
    reflectors: list            # ground-truth Reflector list

    @property
    def n_samples(self) -> int:
        return self.data.shape[0]

    @property
    def n_offsets(self) -> int:
        return self.data.shape[1]

    @property
    def times(self) -> np.ndarray:
        return np.arange(self.n_samples) * self.dt


def ricker_wavelet(f_peak: float, dt: float, length: float = 0.1) -> np.ndarray:
    """
    Ricker (Mexican-hat) wavelet, the standard synthetic seismic source pulse.

    Parameters
    ----------
    f_peak : float
        Peak frequency (Hz).
    dt : float
        Time sample interval (s).
    length : float
        Total wavelet length (s).

    Returns
    -------
    w : ndarray
        Symmetric Ricker wavelet.
    """
    n = int(length / dt)
    if n % 2 == 0:
        n += 1
    t = (np.arange(n) - n // 2) * dt
    a = (np.pi * f_peak * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def generate_cmp_gather(
    reflectors: list | None = None,
    n_samples: int = 1000,
    dt: float = 0.002,
    offsets: np.ndarray | None = None,
    f_peak: float = 25.0,
    noise: float = 0.05,
    seed: int | None = 42,
) -> CMPGather:
    """
    Forward-model a synthetic CMP gather from a set of flat reflectors.

    Each reflector is placed along its NMO hyperbola across offsets, convolved
    with a Ricker wavelet, with optional random noise added.

    Parameters
    ----------
    reflectors : list of Reflector, optional
        Ground-truth reflectors. If None, a default three-reflector model with
        velocities increasing with depth is used.
    n_samples : int
        Number of time samples per trace.
    dt : float
        Time sample interval (s).
    offsets : ndarray, optional
        Source-receiver offsets (m). Default: 0 to 2400 m in 48 traces.
    f_peak : float
        Peak frequency of the Ricker wavelet (Hz).
    noise : float
        Standard deviation of additive Gaussian noise (relative to unit amplitude).
    seed : int, optional
        RNG seed.

    Returns
    -------
    CMPGather
    """
    rng = np.random.default_rng(seed)

    if reflectors is None:
        reflectors = [
            Reflector(t0=0.40, v_nmo=1800.0, amplitude=1.0),
            Reflector(t0=0.80, v_nmo=2300.0, amplitude=-0.8),
            Reflector(t0=1.30, v_nmo=2900.0, amplitude=0.9),
        ]

    if offsets is None:
        offsets = np.linspace(0.0, 2400.0, 48)

    n_off = len(offsets)
    data = np.zeros((n_samples, n_off))
    times = np.arange(n_samples) * dt
    wavelet = ricker_wavelet(f_peak, dt)

    for refl in reflectors:
        for j, x in enumerate(offsets):
            # NMO hyperbola: traveltime at this offset
            t_x = np.sqrt(refl.t0 ** 2 + (x / refl.v_nmo) ** 2)
            idx = int(round(t_x / dt))
            if 0 <= idx < n_samples:
                # geometric spreading: amplitude decays with traveltime
                amp = refl.amplitude / (1.0 + t_x)
                data[idx, j] += amp

    # convolve each trace with the wavelet
    for j in range(n_off):
        data[:, j] = np.convolve(data[:, j], wavelet, mode="same")

    if noise > 0:
        data += rng.normal(0.0, noise, size=data.shape)

    return CMPGather(data=data, dt=dt, offsets=offsets, reflectors=reflectors)


def generate_zero_offset_section(
    n_traces: int = 200,
    n_samples: int = 600,
    dt: float = 0.004,
    dx: float = 12.5,
    f_peak: float = 25.0,
    noise: float = 0.02,
    seed: int | None = 7,
):
    """
    Generate a synthetic zero-offset (post-stack) section with a dipping
    reflector and a point diffractor, for testing migration.

    A dipping reflector in the unmigrated section appears at the wrong position
    and angle; a point scatterer appears as a diffraction hyperbola. Migration
    should reposition the dip and collapse the diffraction to a point.

    Returns
    -------
    section : ndarray, shape (n_samples, n_traces)
    dt : float
    dx : float (trace spacing, m)
    truth : dict with the dip and diffractor location
    """
    rng = np.random.default_rng(seed)
    section = np.zeros((n_samples, n_traces))
    wavelet = ricker_wavelet(f_peak, dt)
    v = 2000.0  # constant medium velocity (m/s) for the demo

    # --- dipping reflector ---
    dip_t0 = 0.30                    # intercept time at trace 0 (s)
    dip_slope = 0.0009               # s per trace
    for ix in range(n_traces):
        t = dip_t0 + dip_slope * ix
        idx = int(round(t / dt))
        if 0 <= idx < n_samples:
            section[idx, ix] += 1.0

    # --- point diffractor ---
    diff_ix = n_traces // 2
    diff_t0 = 1.20                   # apex time (s)
    for ix in range(n_traces):
        dx_m = (ix - diff_ix) * dx
        t = np.sqrt(diff_t0 ** 2 + (2.0 * dx_m / v) ** 2)
        idx = int(round(t / dt))
        if 0 <= idx < n_samples:
            section[idx, ix] += 0.8

    for ix in range(n_traces):
        section[:, ix] = np.convolve(section[:, ix], wavelet, mode="same")

    if noise > 0:
        section += rng.normal(0.0, noise, size=section.shape)

    truth = {
        "velocity": v,
        "dip_t0": dip_t0,
        "dip_slope_s_per_trace": dip_slope,
        "diffractor_trace": diff_ix,
        "diffractor_apex_t": diff_t0,
        "dx": dx,
    }
    return section, dt, dx, truth
