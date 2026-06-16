# Methodology

This document summarizes the physics and algorithms behind each module.

## Normal-moveout (NMO) and the CMP gather

In a common-midpoint gather, traces share a surface midpoint and are recorded at
increasing source-receiver offset x. A flat reflector at zero-offset two-way time
t0, above a medium of NMO velocity v, produces energy along the hyperbola

    t(x) = sqrt( t0^2 + x^2 / v^2 ).

The curvature of this hyperbola encodes the velocity: faster media give flatter
hyperbolas. Recovering v from the curvature is velocity analysis.

## Semblance velocity analysis

Semblance (Taner and Koehler, 1969) measures the coherence of amplitudes along a
trial hyperbola. For a candidate (t0, v), in a time window of 2w+1 samples,

                sum_t ( sum_x a(t,x) )^2
    S(t0,v) = ------------------------------
              N_x * sum_t sum_x a(t,x)^2

where a(t,x) is the amplitude sampled along the hyperbola. S = 1 for perfectly
coherent energy, 0 for incoherent. Scanning (t0, v) produces the velocity
spectrum; its bright spots are the picks.

## NMO correction and stretch muting

NMO correction maps each sample from t(x) back to t0, flattening the hyperbola.
The mapping stretches the wavelet, most severely at shallow times and far
offsets; the stretch factor is t(x)/t0. Samples whose stretch exceeds a threshold
(default 1.5) are muted to keep stretched low-frequency energy out of the stack.

## Stacking

Summing the flattened traces adds coherent signal in phase while random noise
partially cancels, improving signal-to-noise by approximately sqrt(N) for N
traces.

## Migration

A stacked (zero-offset) section mispositions dipping reflectors and smears point
scatterers into diffraction hyperbolas. Migration corrects this using the
exploding-reflector model (migration velocity = medium velocity / 2).

- **Stolt (f-k) migration** (1978): a remapping of the frequency axis in the
  frequency-wavenumber domain. Fastest method; exact for constant velocity.
- **Gazdag phase-shift migration** (1978): downward-continues the wavefield in
  depth by a phase shift applied at each depth step in the f-k domain; handles
  vertical velocity variation and is unconditionally stable.

## Quality control

- **Semblance quality** - peak and mean semblance, fraction of confident picks.
- **Stacking S/N gain** - measured improvement in dB between a single trace and
  the stack.
- **Image focusing** - kurtosis of the amplitude distribution, which increases
  when migration concentrates energy at reflectors.
