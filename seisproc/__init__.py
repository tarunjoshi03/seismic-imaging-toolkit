"""
seisproc: an open-source seismic processing and imaging toolkit.

A compact, documented Python implementation of the core post-acquisition seismic
imaging workflow:

    velocity analysis  ->  NMO correction  ->  stacking  ->  migration  ->  QC

Built around semblance velocity analysis and validated against synthetic data
with known ground truth (and against the Marmousi model with segyio installed).
"""

from .synthetic import (
    Reflector,
    CMPGather,
    ricker_wavelet,
    generate_cmp_gather,
    generate_zero_offset_section,
)
from .velocity import (
    VelocitySpectrum,
    semblance_scan,
    pick_velocity_auto,
)
from .nmo import nmo_correction
from .stack import stack_gather, stack_section, signal_to_noise_gain
from .migration import stolt_migration, phase_shift_migration
from .qc import (
    trace_snr,
    stack_snr_improvement,
    semblance_quality,
    focusing_metric,
)
from .io import (
    read_segy,
    read_marmousi_model,
    write_segy,
    segyio_available,
)

__version__ = "1.0.0"

__all__ = [
    # synthetic
    "Reflector", "CMPGather", "ricker_wavelet",
    "generate_cmp_gather", "generate_zero_offset_section",
    # velocity
    "VelocitySpectrum", "semblance_scan", "pick_velocity_auto",
    # nmo
    "nmo_correction",
    # stack
    "stack_gather", "stack_section", "signal_to_noise_gain",
    # migration
    "stolt_migration", "phase_shift_migration",
    # qc
    "trace_snr", "stack_snr_improvement", "semblance_quality", "focusing_metric",
    # io
    "read_segy", "read_marmousi_model", "write_segy", "segyio_available",
    "__version__",
]
