"""Tests for the seisproc seismic imaging toolkit."""

import numpy as np
import pytest

import seisproc as sp


def test_ricker_wavelet_symmetric():
    w = sp.ricker_wavelet(25.0, 0.002)
    assert len(w) % 2 == 1
    # peak at center
    assert np.argmax(w) == len(w) // 2
    # symmetric
    assert np.allclose(w, w[::-1], atol=1e-10)


def test_generate_cmp_gather_shape():
    g = sp.generate_cmp_gather(n_samples=500, offsets=np.linspace(0, 2000, 40))
    assert g.data.shape == (500, 40)
    assert g.n_offsets == 40
    assert g.n_samples == 500


def test_semblance_recovers_velocity():
    """The core test: semblance must recover the known reflector velocities."""
    g = sp.generate_cmp_gather()
    spec = sp.semblance_scan(g.data, g.dt, g.offsets, t0_step=2)
    for r in g.reflectors:
        it = np.argmin(np.abs(spec.t0_axis - r.t0))
        iv = np.argmax(spec.semblance[it])
        v_picked = spec.v_axis[iv]
        assert abs(v_picked - r.v_nmo) < 150, (
            f"velocity error too large at t0={r.t0}: "
            f"true {r.v_nmo}, picked {v_picked}"
        )


def test_semblance_range():
    """Semblance must lie in [0, 1]."""
    g = sp.generate_cmp_gather()
    spec = sp.semblance_scan(g.data, g.dt, g.offsets, t0_step=4)
    assert spec.semblance.min() >= 0.0
    assert spec.semblance.max() <= 1.0 + 1e-9


def test_nmo_flattens():
    """After NMO the reflection energy should align across offsets."""
    g = sp.generate_cmp_gather(noise=0.0)
    spec = sp.semblance_scan(g.data, g.dt, g.offsets, t0_step=2)
    t0, v = sp.pick_velocity_auto(spec)
    corr = sp.nmo_correction(g.data, g.dt, g.offsets, v, t0_axis=t0)
    assert corr.shape == g.data.shape
    # the stacked trace should have a clear peak near the first reflector
    trace = sp.stack_gather(corr)
    idx = int(g.reflectors[0].t0 / g.dt)
    local_max = np.abs(trace[idx - 15:idx + 15]).max()
    overall = np.abs(trace).max()
    assert local_max > 0.3 * overall


def test_stack_snr_gain():
    assert sp.signal_to_noise_gain(48) == pytest.approx(np.sqrt(48))
    assert sp.signal_to_noise_gain(100) == pytest.approx(10.0)


def test_migration_improves_focusing():
    """Migration must increase the focusing metric."""
    section, dt, dx, truth = sp.generate_zero_offset_section()
    mig = sp.phase_shift_migration(section, dt, dx, truth["velocity"])
    foc_before = sp.focusing_metric(section)
    foc_after = sp.focusing_metric(mig)
    assert foc_after > foc_before


def test_stolt_migration_runs():
    section, dt, dx, truth = sp.generate_zero_offset_section()
    mig = sp.stolt_migration(section, dt, dx, truth["velocity"])
    assert mig.shape == section.shape
    assert np.isfinite(mig).all()


def test_segyio_optional():
    """The toolkit must import and run without segyio installed."""
    # segyio_available returns a bool either way
    assert isinstance(sp.segyio_available(), bool)
    # reading without segyio raises a clear error
    if not sp.segyio_available():
        with pytest.raises(ImportError):
            sp.read_segy("nonexistent.segy")


def test_trace_snr():
    # a clean signal in the signal window, noise elsewhere
    dt = 0.002
    trace = np.zeros(1000)
    trace[200:210] = 1.0
    rng = np.random.default_rng(0)
    trace += rng.normal(0, 0.01, 1000)
    snr = sp.trace_snr(trace, (0.38, 0.44), (1.6, 1.9), dt)
    assert snr > 0  # signal window has more energy than noise window
