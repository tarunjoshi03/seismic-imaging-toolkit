# seismic-imaging-toolkit

**An open-source Python toolkit for the core seismic processing and imaging workflow.**

Velocity analysis, normal-moveout correction, stacking, and post-stack migration - the steps a seismic imager runs to turn raw field data into a focused picture of the subsurface - in one documented, tested package, validated against synthetic data with known ground truth and ready to run on the Marmousi model.

---

## Why this exists

Turning recorded seismic data into an image of the earth follows a well-defined chain:

```
velocity analysis  ->  NMO correction  ->  stacking  ->  migration  ->  QC
```

Each step rests on the one before it: velocity analysis produces the velocity function that NMO needs; NMO flattens the reflections so they can be stacked; the stacked section is what migration focuses. This toolkit implements that whole chain in clean, documented Python, with every step validated against synthetic data whose answer is known in advance.

The same workflow, on real survey data, is the daily work of a seismic imaging analyst.

---

## Install

```bash
git clone https://github.com/tarunjoshi03/seismic-imaging-toolkit.git
cd seismic-imaging-toolkit
pip install -e .
```

Requires Python 3.9+, NumPy, SciPy, and Matplotlib. To read real SEG-Y data (e.g. Marmousi), also install the optional dependency `segyio`:

```bash
pip install segyio
```

The toolkit runs fully on synthetic data without segyio.

---

## Quick start

```python
import seisproc as sp

# 1. A synthetic CMP gather with known reflector velocities
g = sp.generate_cmp_gather()

# 2. Velocity analysis by semblance scanning
spectrum = sp.semblance_scan(g.data, g.dt, g.offsets)
t0, v = sp.pick_velocity_auto(spectrum)

# 3. NMO correction + stack
corrected = sp.nmo_correction(g.data, g.dt, g.offsets, v, t0_axis=t0)
trace = sp.stack_gather(corrected)

# 4. Migrate a stacked section
section, dt, dx, truth = sp.generate_zero_offset_section()
image = sp.phase_shift_migration(section, dt, dx, truth["velocity"])
```

On the default synthetic gather the semblance scan recovers the three reflector velocities (1800, 2300, 2900 m/s) to within about 10 m/s.

---

## What's inside

| Module | Purpose |
|---|---|
| `seisproc.synthetic` | Forward-model CMP gathers and zero-offset sections with known ground truth |
| `seisproc.velocity` | Semblance (Taner-Koehler) velocity spectrum and automatic velocity picking |
| `seisproc.nmo` | Normal-moveout correction with stretch muting |
| `seisproc.stack` | NMO-correct-and-stack to a zero-offset section; sqrt(N) S/N gain |
| `seisproc.migration` | Post-stack time migration: Stolt (f-k) and Gazdag phase-shift |
| `seisproc.qc` | Quality-control metrics: S/N improvement, semblance quality, image focusing |
| `seisproc.io` | SEG-Y read/write and Marmousi loader (optional segyio dependency) |

---

## Notebooks

1. `01_velocity_analysis.ipynb` - semblance velocity spectra and picking; recovers known velocities.
2. `02_nmo_and_stack.ipynb` - NMO flattening, stacking, and quantified S/N improvement.
3. `03_migration.ipynb` - phase-shift and Stolt migration; diffraction collapse and dip repositioning.
4. `04_marmousi_workflow.ipynb` - running the full chain on the Marmousi model with segyio.

---

## The imaging workflow, step by step

**Velocity analysis** scans candidate normal-moveout velocities and measures the coherence (semblance) of the reflection along each trial hyperbola. The velocity that maximises semblance at each time is the stacking velocity.

**NMO correction** uses that velocity to flatten every reflection hyperbola, mapping each sample from its offset-dependent traveltime back to zero-offset time. Samples stretched beyond a threshold are muted.

**Stacking** sums the flattened traces. Coherent reflections add in phase while random noise does not, so the signal-to-noise ratio improves by roughly the square root of the number of traces.

**Migration** repositions dipping reflectors to their true subsurface location and collapses diffraction hyperbolas back to points, focusing the image. Two classic constant-velocity methods are provided: Stolt (fast f-k remapping) and Gazdag phase-shift (handles v(z)).

Each step is checked with **QC metrics** - semblance quality, stacking S/N gain in dB, and an image-focusing measure that increases when migration succeeds.

---

## Validation

The synthetic generator and the processing chain form a closed loop: every gather is built from known velocities, then those velocities are recovered by the semblance scan and checked against truth. Migration is validated by confirming the image-focusing metric increases (diffractions collapse). The test suite asserts all of this:

```bash
pytest tests/ -q
```

---

## Marmousi

[Marmousi](https://wiki.seg.org) is the standard synthetic earth model in seismic imaging - a geologically complex 2D section with a known true velocity model, used across the field to benchmark imaging methods. Because the truth is known, every picked velocity and migrated reflector can be checked against it. Download the SEG-Y model and shot gathers from the SEG Wiki or the Madagascar repository, place them in `data/`, and run notebook 04.

---

## Scope and limitations

This is a research and teaching toolkit, not a production imaging system.

- Migration is constant-velocity (Stolt) or v(z) (phase-shift) post-stack time migration; it does not perform prestack depth migration or handle strong lateral velocity variation.
- Velocity analysis assumes hyperbolic moveout (short-spread approximation); it does not model anisotropy or non-hyperbolic moveout.
- The synthetic generator is convolutional - it reproduces moveout and diffraction geometry faithfully but is not a full elastic wave-equation modeller.

---

## References

- Yilmaz, O. (2001) *Seismic Data Analysis*, 2nd ed., Society of Exploration Geophysicists.
- Taner, M.T. and Koehler, F. (1969) "Velocity spectra - digital computer derivation and applications of velocity functions." *Geophysics* 34 (6).
- Stolt, R.H. (1978) "Migration by Fourier transform." *Geophysics* 43 (1).
- Gazdag, J. (1978) "Wave equation migration with the phase-shift method." *Geophysics* 43 (7).

---

## License

MIT - see [LICENSE](LICENSE).

## Citation

```
Joshi, T. (2026). seismic-imaging-toolkit: An open-source Python toolkit for
seismic velocity analysis, NMO, stacking, and migration. GitHub repository.
https://github.com/tarunjoshi03/seismic-imaging-toolkit
```
