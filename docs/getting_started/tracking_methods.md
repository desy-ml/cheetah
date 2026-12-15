# Tracking Methods

Cheetah supports multiple physical tracking methods for propagating beams through accelerator elements. Most elements support three primary tracking methods with linear tracking, second order tracking and drift-kick-drift tracking, from which you can choose depending on your needs for speed and fidelity. Some elements (such as diagnostics or custom physical models) use custom tracking routines that do not fall into the three categories above.

## Supported Tracking Methods

The primary tracking methods supported by Cheetah elements are:

1. **`"linear"` (First-Order)**
   - Uses first-order transfer matrix ($R$-matrix) multiplication to propagate the beam.
   - Provides by far the fastest computation speed.
   - Supported by: `Drift`, `Dipole`, `Quadrupole`, `Sextupole`, `Solenoid`, `HorizontalCorrector`, `VerticalCorrector`, `CombinedCorrector`, `TransverseDeflectingCavity`, `Undulator`.

2. **`"second_order"` (Second-Order)**
   - Uses second-order transfer tensor ($T$-tensor) multiplication to capture chromatic and geometric aberrations.
   - Supported by: `Drift`, `Dipole`, `Quadrupole`, `Sextupole`.

3. **`"drift_kick_drift"`**
   - Propagates particles through symplectic drift-kick-drift steps.
   - Supported by: `Drift`, `Dipole`, `Quadrupole`, `TransverseDeflectingCavity`, and traveling-wave `Cavity` (`ParticleBeam` only).

4. **Custom / Element-Specific Methods**
   - Some elements (such as diagnostics or custom physical models) use custom tracking routines that do not fall into the three categories above.
   - For these elements, their `supported_tracking_methods` is usually (but not always) a single-item list containing their own lowercase class name.
   - In the latter case you typically cannot/should not change the tracking method.
   - E.g.: `"cavity"`, `"aperture"`, `"screen"`, `"spacechargekick"`.

## Configuring Tracking Methods

### For a Single Element

You can set the tracking method during element creation:

```python
import torch
import cheetah

# Create a quadrupole using second-order tracking
quadrupole = cheetah.Quadrupole(
    length=torch.tensor(0.1),
    k1=torch.tensor(4.2),
    tracking_method="second_order",
)
```

You can also change the tracking method of an existing element at runtime by modifying its `tracking_method` property:

```python
# Check supported methods
print(
    quadrupole.supported_tracking_methods
)  # ['linear', 'second_order', 'drift_kick_drift']

# Switch to drift-kick-drift
quadrupole.tracking_method = "drift_kick_drift"
```

### For a Whole Segment

To switch the tracking order for an entire `Segment`, iterate over its elements and set the method on those that support it:

```python
# Configure the entire segment to track using second-order maps where possible
segment.set_attrs_on_every_element(tracking_method="second_order")
```

### Nonlinear traveling-wave RF

`Cavity` keeps `"cavity"` as its default for both `ParticleBeam` and
`ParameterBeam`, including the existing low-energy and longitudinal corrections.
Opt into stepped particle transport explicitly:

```python
cavity = cheetah.Cavity(
    length=torch.tensor(3.1, dtype=torch.float64),
    active_length=torch.tensor(3.0, dtype=torch.float64),
    voltage=torch.tensor(58e6, dtype=torch.float64),
    phase=torch.tensor(10.0, dtype=torch.float64),
    frequency=torch.tensor(2.856e9, dtype=torch.float64),
    cavity_type="traveling_wave",
    tracking_method="drift_kick_drift",
    num_steps=256,
)
outgoing = cavity(incoming)  # Incoming must be a `ParticleBeam`
```

The model uses symmetric half energy kicks at the active-body endpoints,
full kicks at the internal grid points, and exact free flight between them.
The reference energy evolves at each kick. Particle energy gain uses
`-species.num_elementary_charges * voltage * cos(phase - k * tau)`,
where `k = 2*pi*frequency/c` and `phase` is converted from degrees.
Entrance/exit RF lenses include the associated transverse-dependent energy
kick required for canonical transport. These are physical RF fringes, not
new lenses at every integration step. The hard-edge traveling-wave convention
follows Bmad's `lcavity` model; it is not a field-map or standing-wave solver.

`active_length` defaults to the full length; a shorter active region leaves equal
inactive drifts at the entrance and exit. With zero voltage the nonlinear mode
remains an exact drift, including time of flight, even inside a `Segment`.
`num_steps` is a positive integer (default 256). Increase it and check convergence
for strong acceleration at low entrance energy. Runtime and autograd memory grow
with the number of steps and particles; the legacy mode remains faster.
The standalone Bmad tests compare the full matrix and finite-amplitude particles
at 6 MeV and 64 MeV entrance energy, with multiple RF phases. These checks do
not certify arbitrary beamlines or eliminate the legacy model's finite-step
longitudinal approximation.

Both element settings and beam tensors support vectorised simulation dimensions.
Gradients propagate through energy, RF settings, geometry and particle coordinates.
The nonlinear `first_order_transfer_map` is the reference-orbit Jacobian of this
same integrator, not the legacy map; computing it also incurs integration cost.
Nonlinear tracking rejects `ParameterBeam`, standing-wave cavities, non-finite RF
settings, invalid active lengths and non-propagating energies/momenta.
Clone and LatticeJSON preserve the tracking mode and resolution.
When changing a whole segment to `"drift_kick_drift"`, leave standing-wave
cavities on `"cavity"` explicitly; a blanket tracking-method assignment now
also opts cavities into nonlinear RF.

#### Slice-preserving transport

Use `track_slice`, rather than constructing shorter cavities, when a partial
transport must retain the original RF grid:

```python
entrance_energy = incoming.energy
middle = cavity.track_slice(incoming, 0.0, 0.37, entrance_energy)
outgoing = cavity.track_slice(middle, 0.37, 1.0, entrance_energy)
```

`start` and `end` are fractions of the **total** length, including inactive ends,
with `0 <= start < end <= 1`. Supply the original cavity entrance reference
energy on every call; the incoming slice energy is checked for consistency.
Intervals are half-open: a kick exactly at an endpoint belongs to the next slice,
except at `end=1`, which includes the final kick. Physical entrance/exit fringes
are applied exactly once across adjacent slices, even if a boundary is inside
an inactive end or lies on an RF grid point.
`rf_fraction(end)` reports the accumulated reference-voltage fraction under this
same convention. It is piecewise constant in geometry; moving a slice boundary
across a kick changes ownership discontinuously. Geometry gradients within a fixed
ownership region remain usable, and composed slices recover whole-element tracking.
The generic `split` method still returns the cavity unchanged; no CSR or wake
physics is included in this API.
