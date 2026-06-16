"""
Post-stack time migration.

A stacked zero-offset section is not yet a true image of the subsurface:
dipping reflectors are mispositioned and plotted too shallow with the wrong dip,
and point scatterers appear smeared into diffraction hyperbolas. Migration
repositions dipping energy to its true location and collapses diffractions back
to points, focusing the image.

Two classic constant-velocity post-stack migration methods are provided:

1. STOLT (f-k) migration (Stolt, 1978): the fastest method. The section is
   Fourier-transformed to the frequency-wavenumber (f-k) domain, where migration
   is a remapping of the frequency axis followed by an inverse transform. Exact
   for constant velocity.

2. PHASE-SHIFT (Gazdag, 1978): downward-continues the wavefield in depth by
   applying a phase shift at each step in the f-k domain. Handles vertical
   velocity variation v(z) and is unconditionally stable.

Both assume the exploding-reflector model, so the migration velocity is half the
medium velocity.

References
----------
Stolt, R.H. (1978) "Migration by Fourier transform." Geophysics 43 (1).
Gazdag, J. (1978) "Wave equation migration with the phase-shift method."
    Geophysics 43 (7).
Yilmaz, O. (2001) "Seismic Data Analysis", 2nd ed., SEG, Chapter 4.
"""

from __future__ import annotations

import numpy as np


def stolt_migration(
    section: np.ndarray,
    dt: float,
    dx: float,
    velocity: float,
    stolt_stretch: float = 1.0,
) -> np.ndarray:
    """
    Stolt (f-k) constant-velocity post-stack time migration.

    Parameters
    ----------
    section : ndarray, shape (n_samples, n_traces)
        Zero-offset (stacked) section, time vs lateral position.
    dt : float
        Time sample interval (s).
    dx : float
        Trace spacing (m).
    velocity : float
        Medium velocity (m/s). The exploding-reflector migration velocity
        v_mig = velocity / 2 is used internally.
    stolt_stretch : float
        Stolt stretch factor W (1.0 for constant velocity).

    Returns
    -------
    migrated : ndarray, shape (n_samples, n_traces)
    """
    section = np.asarray(section, dtype=float)
    n_t, n_x = section.shape
    v_mig = velocity / 2.0

    # zero-pad for FFT stability
    nt_pad = 2 ** int(np.ceil(np.log2(n_t * 2)))
    nx_pad = 2 ** int(np.ceil(np.log2(n_x * 2)))

    padded = np.zeros((nt_pad, nx_pad))
    padded[:n_t, :n_x] = section

    # forward 2D FFT to (omega, kx)
    F = np.fft.fft2(padded)

    omega = 2.0 * np.pi * np.fft.fftfreq(nt_pad, d=dt)
    kx = 2.0 * np.pi * np.fft.fftfreq(nx_pad, d=dx)

    OM, KX = np.meshgrid(omega, kx, indexing="ij")

    migrated_F = np.zeros_like(F, dtype=complex)

    # Stolt mapping: for each (kx), map input omega to output kz
    # omega_in = v_mig * sign(omega) * sqrt(kz^2 + kx^2)
    # We invert: build output on a kz grid and interpolate from input omega.
    for ix in range(nx_pad):
        kx_val = kx[ix]
        col = F[:, ix]
        # output vertical wavenumber grid (same size as omega grid)
        kz = omega / v_mig  # provisional mapping axis
        # input omega corresponding to each output kz:
        arg = kz ** 2 + kx_val ** 2
        omega_map = v_mig * np.sign(kz) * np.sqrt(np.abs(arg))
        # interpolate real and imaginary parts from the input spectrum
        re = np.interp(omega_map, omega[np.argsort(omega)],
                       col.real[np.argsort(omega)], left=0, right=0)
        im = np.interp(omega_map, omega[np.argsort(omega)],
                       col.imag[np.argsort(omega)], left=0, right=0)
        # Stolt amplitude/obliquity scaling
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(np.abs(omega_map) > 0,
                             np.abs(kz) / (np.abs(omega_map) / v_mig + 1e-12), 0.0)
        migrated_F[:, ix] = (re + 1j * im) * scale

    migrated = np.real(np.fft.ifft2(migrated_F))
    return migrated[:n_t, :n_x]


def phase_shift_migration(
    section: np.ndarray,
    dt: float,
    dx: float,
    velocity,
    n_z: int | None = None,
) -> np.ndarray:
    """
    Gazdag phase-shift post-stack migration (constant or v(z) velocity).

    Downward-continues the wavefield in depth by applying, at each depth step, a
    phase shift in the frequency-wavenumber domain, then images by summing over
    frequency (the imaging condition at t = 0).

    Parameters
    ----------
    section : ndarray, shape (n_samples, n_traces)
        Zero-offset (stacked) section.
    dt : float
        Time sample interval (s).
    dx : float
        Trace spacing (m).
    velocity : float or ndarray
        Medium velocity (m/s). Scalar for constant velocity, or an array of
        length n_z for a v(z) profile. Migration uses v/2.
    n_z : int, optional
        Number of depth steps. Defaults to the number of time samples.

    Returns
    -------
    migrated : ndarray, shape (n_z, n_traces) in depth-equivalent samples
    """
    section = np.asarray(section, dtype=float)
    n_t, n_x = section.shape
    if n_z is None:
        n_z = n_t

    # FFT over time and space -> (omega, kx)
    nx_pad = 2 ** int(np.ceil(np.log2(n_x * 2)))
    padded = np.zeros((n_t, nx_pad))
    padded[:, :n_x] = section
    P = np.fft.fft(np.fft.fft(padded, axis=0), axis=1)

    omega = 2.0 * np.pi * np.fft.fftfreq(n_t, d=dt)
    kx = 2.0 * np.pi * np.fft.fftfreq(nx_pad, d=dx)

    # velocity profile (exploding reflector: v/2)
    if np.isscalar(velocity):
        v_prof = np.full(n_z, velocity / 2.0)
    else:
        v_prof = np.asarray(velocity, dtype=float) / 2.0
        if len(v_prof) != n_z:
            v_prof = np.interp(
                np.linspace(0, 1, n_z),
                np.linspace(0, 1, len(v_prof)),
                v_prof,
            )

    # average velocity sets the depth step so output is roughly square
    v_avg = float(np.mean(v_prof))
    dz = v_avg * dt

    migrated = np.zeros((n_z, n_x))
    OM, KX = np.meshgrid(omega, kx, indexing="ij")

    P_current = P.copy()
    for iz in range(n_z):
        v = v_prof[iz]
        # vertical wavenumber kz = sqrt((omega/v)^2 - kx^2)
        with np.errstate(invalid="ignore"):
            kz2 = (OM / v) ** 2 - KX ** 2
        kz = np.sqrt(np.abs(kz2))
        evanescent = kz2 < 0
        # phase shift for one depth step
        shift = np.exp(-1j * kz * dz)
        shift[evanescent] = 0.0
        P_current = P_current * shift
        # imaging condition: sum over omega (t=0), then inverse over kx
        image_kx = P_current.sum(axis=0)
        row = np.real(np.fft.ifft(image_kx))
        migrated[iz, :] = row[:n_x]

    # normalize
    if migrated.max() != migrated.min():
        migrated /= np.abs(migrated).max()
    return migrated
