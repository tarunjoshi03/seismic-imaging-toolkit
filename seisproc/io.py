"""
SEG-Y input/output.

SEG-Y is the industry-standard file format for seismic data. Reading it requires
the `segyio` library, which is an optional dependency of this toolkit: the
synthetic-data and processing modules work without it, but to load the Marmousi
dataset or any real survey you need segyio installed:

    pip install segyio

This module wraps segyio with convenience functions and degrades gracefully
with a clear message if it is not installed.

References
----------
SEG Technical Standards Committee (2017) "SEG-Y_r2.0 Data Exchange Format."
"""

from __future__ import annotations

import numpy as np

try:
    import segyio
    _HAS_SEGYIO = True
except ImportError:
    _HAS_SEGYIO = False


def _require_segyio():
    if not _HAS_SEGYIO:
        raise ImportError(
            "segyio is required to read/write SEG-Y files. "
            "Install it with:  pip install segyio"
        )


def read_segy(path: str) -> tuple[np.ndarray, float]:
    """
    Read a 2D SEG-Y file into a (n_samples, n_traces) array.

    Parameters
    ----------
    path : str
        Path to the SEG-Y file.

    Returns
    -------
    data : ndarray, shape (n_samples, n_traces)
    dt : float
        Sample interval (s).
    """
    _require_segyio()
    with segyio.open(path, "r", ignore_geometry=True) as f:
        n_traces = f.tracecount
        n_samples = len(f.samples)
        data = np.zeros((n_samples, n_traces))
        for i in range(n_traces):
            data[:, i] = f.trace[i]
        dt = segyio.tools.dt(f) / 1e6  # microseconds -> seconds
    return data, dt


def read_marmousi_model(path: str) -> tuple[np.ndarray, dict]:
    """
    Read a Marmousi velocity model from SEG-Y into a 2D array.

    The Marmousi model is distributed as a SEG-Y file where each trace is a
    vertical column of velocities. Returns the model as (n_depth, n_x) along with
    basic metadata.

    Parameters
    ----------
    path : str
        Path to the Marmousi SEG-Y model file.

    Returns
    -------
    model : ndarray, shape (n_depth, n_x)
        Velocity model (m/s).
    meta : dict
    """
    _require_segyio()
    with segyio.open(path, "r", ignore_geometry=True) as f:
        n_traces = f.tracecount
        n_samples = len(f.samples)
        model = np.zeros((n_samples, n_traces))
        for i in range(n_traces):
            model[:, i] = f.trace[i]
        meta = {
            "n_depth": n_samples,
            "n_x": n_traces,
            "v_min": float(model.min()),
            "v_max": float(model.max()),
        }
    return model, meta


def write_segy(path: str, data: np.ndarray, dt: float) -> None:
    """
    Write a 2D (n_samples, n_traces) array to a SEG-Y file.

    Parameters
    ----------
    path : str
        Output path.
    data : ndarray, shape (n_samples, n_traces)
    dt : float
        Sample interval (s).
    """
    _require_segyio()
    n_samples, n_traces = data.shape
    spec = segyio.spec()
    spec.sorting = 2
    spec.format = 1
    spec.samples = np.arange(n_samples) * dt * 1000  # ms
    spec.tracecount = n_traces
    with segyio.create(path, spec) as f:
        for i in range(n_traces):
            f.trace[i] = data[:, i].astype(np.float32)


def segyio_available() -> bool:
    """Return True if segyio is installed."""
    return _HAS_SEGYIO
