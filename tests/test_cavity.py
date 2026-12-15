import pytest
import torch

import cheetah


def nonlinear_cavity(**kwargs):
    """Build deterministic traveling-wave RF probes with inexpensive resolution."""
    settings = {
        "length": torch.tensor(3.1, dtype=torch.float64),
        "active_length": torch.tensor(3.0, dtype=torch.float64),
        "voltage": torch.tensor(58e6, dtype=torch.float64),
        "phase": torch.tensor(10.0, dtype=torch.float64),
        "frequency": torch.tensor(2.856e9, dtype=torch.float64),
        "cavity_type": "traveling_wave",
        "tracking_method": "drift_kick_drift",
        "num_steps": 16,
        "name": "rf",
    }
    return cheetah.Cavity(**(settings | kwargs))


def rf_beam(coordinates=None, species=None):
    """Create reproducible off-axis, off-energy particles at low reference energy."""
    if coordinates is None:
        coordinates = torch.tensor(
            [
                [1e-4, 2e-4, -1e-4, 1e-4, 1e-3, 0.006],
                [-2e-4, -1e-4, 1e-4, -2e-4, -1e-3, -0.006],
            ],
            dtype=torch.float64,
        )
    return cheetah.ParticleBeam(
        particles=torch.cat((coordinates, torch.ones_like(coordinates[..., :1])), -1),
        energy=coordinates.new_tensor(6e6),
        particle_charges=coordinates.new_full((coordinates.shape[-2],), 1e-12),
        species=species,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_nonlinear_rf_off_is_exact_drift(device, dtype):
    """RF-off transport keeps exact flight times even when grouped in a `Segment`."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    element = nonlinear_cavity(voltage=torch.tensor(0.0)).to(device, dtype)
    beam = rf_beam().to(device, dtype)
    expected = cheetah.Drift(length=element.length, tracking_method="drift_kick_drift")(
        beam
    )
    actual = element(beam)
    torch.testing.assert_close(actual.particles, expected.particles)
    torch.testing.assert_close(
        cheetah.Segment([element])(beam).particles, actual.particles
    )
    assert not element.is_skippable


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_nonlinear_rf_vectorisation_and_charge_sign(device):
    """Independent energy, RF and particle axes agree with scalar tracking."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    element = nonlinear_cavity(
        voltage=torch.tensor([[0.0], [58e6], [-1e6]], dtype=torch.float64),
        phase=torch.tensor([0.0, 10.0], dtype=torch.float64),
    ).to(device)
    element.voltage.requires_grad_()
    beam = rf_beam().to(device)
    beam.energy = beam.energy * torch.tensor([1.0, 2.0], device=device)[:, None, None]
    saved = beam.particles.clone()
    beam.survival_probabilities[0] = 0.5
    actual = element(beam)
    assert actual.particles.shape == (2, 3, 2, 2, 7)
    for energy_index in range(2):
        scalar_beam = beam.clone()
        scalar_beam.energy = beam.energy[energy_index, 0, 0]
        for voltage_index in range(3):
            for phase_index in range(2):
                scalar = nonlinear_cavity(
                    voltage=element.voltage[voltage_index, 0],
                    phase=element.phase[phase_index],
                ).to(device)
                torch.testing.assert_close(
                    actual.particles[energy_index, voltage_index, phase_index],
                    scalar(scalar_beam).particles,
                )
    positrons = beam.clone()
    positrons.species = cheetah.Species("positron", dtype=torch.float64, device=device)
    reversed_charge = element.clone()
    reversed_charge.voltage = -element.voltage
    torch.testing.assert_close(actual.particles, reversed_charge(positrons).particles)
    torch.testing.assert_close(beam.particles, saved)
    torch.testing.assert_close(actual.particle_charges, beam.particle_charges)
    torch.testing.assert_close(
        actual.survival_probabilities, beam.survival_probabilities
    )
    torch.testing.assert_close(actual.s, beam.s + element.length)
    gradient = torch.autograd.grad(actual.particles.square().sum(), element.voltage)[0]
    assert torch.isfinite(gradient).all()


@pytest.mark.parametrize("voltage", [0.0, 58.0, -1.0])
def test_nonlinear_rf_gradients(voltage):
    """Finite differences check smooth gradients, including through RF-off."""
    beam = rf_beam()

    def track(settings):
        """Vary MeV-scaled voltage, phase, geometry, frequency and reference energy."""
        incoming = beam.clone()
        incoming.energy = settings[5] * 1e6
        return nonlinear_cavity(
            voltage=settings[0] * 1e6,
            phase=settings[1],
            active_length=settings[2],
            length=settings[3],
            frequency=settings[4] * 1e9,
        )(incoming).particles

    settings = torch.tensor(
        [voltage, 10.0, 3.0, 3.1, 2.856, 6.0], dtype=torch.float64, requires_grad=True
    )
    assert torch.autograd.gradcheck(track, (settings,), atol=1e-8, rtol=1e-4)


def test_nonlinear_rf_jacobian_and_symplecticity():
    """Check finite-difference maps and canonical normalization of all six axes."""
    element = nonlinear_cavity()
    beam = rf_beam()
    epsilon = 1e-7
    probes = torch.cat((torch.eye(6), -torch.eye(6))).to(torch.float64) * epsilon
    output = element(rf_beam(probes)).particles[:, :6]
    matrix = element.first_order_transfer_map(beam.energy, beam.species)
    torch.testing.assert_close(
        matrix[:6, :6],
        ((output[:6] - output[6:]) / (2.0 * epsilon)).T,
        rtol=1e-6,
        atol=1e-8,
    )

    def track(vector):
        """Track an off-axis particle to test nonlinear canonical phase space."""
        return element(rf_beam(vector[None])).particles[0, :6]

    jacobian = torch.func.jacrev(track)(beam.particles[0, :6])
    symplectic = torch.zeros((6, 6), dtype=torch.float64)
    for index, sign in ((0, 1.0), (2, 1.0), (4, -1.0)):
        symplectic[index, index + 1] = sign
        symplectic[index + 1, index] = -sign
    mass = beam.species.mass_eV
    normalization = (
        (beam.energy.square() - mass.square())
        / (element(beam).energy.square() - mass.square())
    ).sqrt()
    torch.testing.assert_close(
        jacobian.T @ symplectic @ jacobian,
        symplectic * normalization,
        rtol=1e-8,
        atol=1e-8,
    )


def test_nonlinear_rf_map_vectorisation_and_gradients():
    """The first-order map supports independent energy/RF axes and differentiation."""
    voltage = torch.tensor([0.0, 2e6], dtype=torch.float64, requires_grad=True)
    element = nonlinear_cavity(voltage=voltage, num_steps=4)
    energy = torch.tensor([[6e6], [12e6]], dtype=torch.float64)
    species = cheetah.Species("electron", dtype=torch.float64)
    matrix = element.first_order_transfer_map(energy, species)
    assert matrix.shape == (2, 2, 7, 7)
    for row in range(2):
        for column in range(2):
            scalar = nonlinear_cavity(voltage=voltage[column], num_steps=4)
            torch.testing.assert_close(
                matrix[row, column],
                scalar.first_order_transfer_map(energy[row, 0], species),
            )
    gradient = torch.autograd.grad(matrix.square().sum(), voltage)[0]
    assert torch.isfinite(gradient).all() and (gradient != 0.0).all()
    repeated = element.first_order_transfer_map(energy, species)
    torch.testing.assert_close(
        torch.autograd.grad(repeated.square().sum(), voltage)[0], gradient
    )


@pytest.mark.parametrize("method", ["cavity", "drift_kick_drift"])
def test_rf_settings_survive_clone_and_json(tmp_path, method):
    """Preserve both modes even with an element named after its tracking method."""
    element = nonlinear_cavity(tracking_method=method, name=method)
    filename = tmp_path / "rf.json"
    cheetah.Segment([element]).to_lattice_json(filename)
    restored = cheetah.Segment.from_lattice_json(
        filename, dtype=torch.float64
    ).elements[0]
    for other in (element.clone(), restored):
        assert other.tracking_method == method
        assert other.num_steps == element.num_steps
        torch.testing.assert_close(
            other(rf_beam()).particles, element(rf_beam()).particles
        )


@pytest.mark.parametrize("num_steps", [0, -1, 1.5, True])
def test_invalid_rf_resolution(num_steps):
    """Reject invalid integration resolution on creation and mutation."""
    with pytest.raises(ValueError, match="positive integer"):
        nonlinear_cavity(num_steps=num_steps)
    with pytest.raises(ValueError, match="positive integer"):
        nonlinear_cavity().num_steps = num_steps


def test_unsupported_nonlinear_rf_settings():
    """Unsupported modes and unphysical particles fail explicitly."""
    with pytest.raises(TypeError, match="ParticleBeam"):
        nonlinear_cavity()(cheetah.ParameterBeam.from_parameters())
    with pytest.raises(TypeError, match="ParticleBeam"):
        nonlinear_cavity().track_slice(
            cheetah.ParameterBeam.from_parameters(), 0, 1, torch.tensor(6e6)
        )
    with pytest.raises(ValueError, match="traveling_wave"):
        nonlinear_cavity(cavity_type="standing_wave")(rf_beam())
    with pytest.raises(ValueError, match="rest energy"):
        nonlinear_cavity(voltage=torch.tensor(-10e6))(rf_beam())
    with pytest.raises(ValueError, match="finite"):
        nonlinear_cavity(frequency=torch.tensor(float("nan")))(rf_beam())
    with pytest.raises(ValueError, match="longitudinal momentum"):
        nonlinear_cavity()(
            rf_beam(torch.tensor([[0.0, 2.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64))
        )
    with pytest.raises(ValueError, match="drift_kick_drift"):
        nonlinear_cavity(tracking_method="cavity").track_slice(
            rf_beam(), 0, 1, torch.tensor(6e6)
        )


@pytest.mark.parametrize(
    "points",
    [
        [0.1, 0.5, 0.9],
        [0.03, 0.211, 0.722, 0.99],
        [0.125, 0.3125, 0.5, 0.6875, 0.875],
    ],
)
@pytest.mark.parametrize("num_steps", [1, 4, 10])
def test_rf_slices_preserve_transport(points, num_steps):
    """Slices retain original grid/end kicks and apply each physical fringe once."""
    element = nonlinear_cavity(
        length=torch.tensor([[2.0], [1.75]], dtype=torch.float64),
        active_length=torch.tensor([[1.5, 1.0]], dtype=torch.float64),
        num_steps=num_steps,
    )
    beam = rf_beam()
    output = beam
    bounds = [0.0, *points, 1.0]
    for start, end in zip(bounds, bounds[1:]):
        output = element.track_slice(output, start, end, beam.energy)
    expected = element(beam)
    torch.testing.assert_close(
        output.particles, expected.particles, atol=2e-14, rtol=1e-9
    )
    torch.testing.assert_close(output.energy, expected.energy, atol=0.0, rtol=0.0)
    torch.testing.assert_close(output.s, expected.s)


def test_rf_slice_boundary_energy_and_gradients():
    """Inactive ends and exact grid boundaries use half-open kick ownership."""
    voltage = torch.tensor(2e6, dtype=torch.float64, requires_grad=True)
    element = nonlinear_cavity(
        length=torch.tensor(2.0, dtype=torch.float64),
        active_length=torch.tensor(1.0, dtype=torch.float64),
        voltage=voltage,
        phase=torch.tensor(0.0, dtype=torch.float64),
        num_steps=2,
    )
    beam = rf_beam()
    points = [0.0, 0.125, 0.25, 0.5, 0.75, 0.875, 1.0]
    fractions = [0.0, 0.0, 0.0, 0.25, 0.75, 1.0, 1.0]
    output = beam
    for index, (start, end) in enumerate(zip(points, points[1:])):
        output = element.track_slice(output, start, end, beam.energy)
        assert element.rf_fraction(end).item() == fractions[index + 1]
        torch.testing.assert_close(
            output.energy, beam.energy + voltage * fractions[index + 1]
        )
    actual_grad = torch.autograd.grad(output.particles.square().sum(), voltage)[0]
    expected_grad = torch.autograd.grad(
        element(beam).particles.square().sum(), voltage
    )[0]
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-16, rtol=1e-9)
    torch.testing.assert_close(output.particles, element(beam).particles)
    with pytest.raises(ValueError, match="reference energy"):
        element.track_slice(beam, 0.5, 1.0, beam.energy)


@pytest.mark.parametrize("active_length", [None, 2.0, 1.0])
def test_rf_slices_geometry_gradients(active_length):
    """Whole/sliced gradients agree with and without inactive ends."""
    beam = rf_beam()

    def track(settings, sliced=True):
        """Vary geometry and RF without moving a slice boundary across a kick."""
        element = nonlinear_cavity(
            length=settings[0],
            active_length=None if active_length is None else settings[1],
            voltage=settings[2] * 1e6,
            num_steps=4,
        )
        if not sliced:
            return element(beam).particles
        output = beam
        bounds = [0.0, 0.12, 0.38, 0.77, 1.0]
        for start, end in zip(bounds, bounds[1:]):
            output = element.track_slice(output, start, end, beam.energy)
        return output.particles

    settings = torch.tensor(
        [2.0, active_length or 2.0, 2.0], dtype=torch.float64, requires_grad=True
    )
    torch.testing.assert_close(track(settings), track(settings, sliced=False))
    torch.testing.assert_close(
        torch.autograd.functional.jacobian(track, settings),
        torch.autograd.functional.jacobian(
            lambda values: track(values, False), settings
        ),
        atol=1e-12,
        rtol=1e-8,
    )
    if active_length != 2.0:
        assert torch.autograd.gradcheck(track, (settings,), atol=1e-8, rtol=1e-4)


@pytest.mark.parametrize("active_length", [0.0, -0.1, 3.2, float("nan"), float("inf")])
def test_nonlinear_rf_invalid_active_length(active_length):
    """Both nonlinear tracking and grid queries reject invalid geometry."""
    element = nonlinear_cavity(active_length=torch.tensor(active_length))
    with pytest.raises(ValueError, match="active_length"):
        element(rf_beam())
    with pytest.raises(ValueError, match="active_length"):
        element.rf_fraction(0.5)


@pytest.mark.parametrize("fraction", [-0.1, 1.1, float("nan")])
def test_invalid_rf_fraction(fraction):
    """The voltage-fraction API rejects endpoints outside the physical cavity."""
    with pytest.raises(ValueError, match="between zero and one"):
        nonlinear_cavity().rf_fraction(fraction)


@pytest.mark.parametrize("species_name", ["electron", "positron", "proton"])
def test_nonlinear_rf_reference_gain(species_name):
    """Reference particles gain the physical voltage with the correct charge sign."""
    species = cheetah.Species(species_name, dtype=torch.float64)
    beam = rf_beam(torch.zeros((1, 6), dtype=torch.float64), species=species)
    beam.energy = species.mass_eV + 100e6
    element = nonlinear_cavity()
    output = element(beam)
    expected_energy = beam.energy - (
        element.voltage * element.phase.deg2rad().cos() * species.num_elementary_charges
    )
    torch.testing.assert_close(output.energy, expected_energy, atol=0.0, rtol=0.0)
    torch.testing.assert_close(output.particles, beam.particles, atol=0.0, rtol=0.0)


@pytest.mark.parametrize(
    ("start", "end"),
    [(-0.1, 0.5), (0.5, 0.5), (0.8, 0.2), (0.0, 1.1), (0.0, float("nan"))],
)
def test_invalid_rf_slice(start, end):
    """Reject unordered and non-finite RF slice bounds."""
    with pytest.raises(ValueError, match="0 <= start"):
        nonlinear_cavity().track_slice(rf_beam(), start, end, torch.tensor(6e6))


def test_nonlinear_rf_converges_to_analytic_transverse_map():
    """On-crest infinitesimal rays converge quadratically to the exact body/lenses."""
    beam = rf_beam(torch.eye(6, dtype=torch.float64)[:4] * 1e-8)
    element = nonlinear_cavity(phase=torch.tensor(0.0, dtype=torch.float64))
    legacy = element.clone()
    legacy.tracking_method = "cavity"
    # At zero phase and tau, dE/ds is constant and the exact momentum body is analytic
    expected = (
        beam.particles @ legacy.first_order_transfer_map(beam.energy, beam.species).T
    )[:, :4]
    errors = []
    for num_steps in (16, 32, 64):
        element.num_steps = num_steps
        errors.append((element(beam).particles[:, :4] - expected).norm())
    assert errors[1] < errors[0] / 3.5
    assert errors[2] < errors[1] / 3.5


@pytest.mark.parametrize("beam_type", [cheetah.ParticleBeam, cheetah.ParameterBeam])
@pytest.mark.parametrize("cavity_type", ["standing_wave", "traveling_wave"])
def test_active_length_matches_explicit_end_drifts(beam_type, cavity_type):
    """An explicit active length must track like drift-cavity-drift geometry."""
    incoming = beam_type.from_parameters(
        energy=torch.tensor(6e6, dtype=torch.float64),
        dtype=torch.float64,
        **({"num_particles": 32} if beam_type is cheetah.ParticleBeam else {}),
    )
    length = torch.tensor(3.095244, dtype=torch.float64)
    # Bmad's default `L_ACTIVE` for this length at 2.856 GHz: as many whole
    # half-wavelength cells as fit, floor(2 * L / lambda) = 58, so 58 * lambda / 2
    active_length = torch.tensor([3.044111093137255, 3.0], dtype=torch.float64)
    settings = {
        "voltage": torch.tensor(58e6, dtype=torch.float64),
        "frequency": torch.tensor(2.856e9, dtype=torch.float64),
        "phase": torch.tensor(1.1, dtype=torch.float64),
        "cavity_type": cavity_type,
    }
    cavity = cheetah.Cavity(length=length, active_length=active_length, **settings)
    active = cheetah.Cavity(length=active_length, **settings)
    drift = cheetah.Drift(length=(length - active_length) / 2.0)
    expected = drift.track(active.track(drift.track(incoming)))
    actual = cavity.track(incoming)
    if beam_type is cheetah.ParticleBeam:
        torch.testing.assert_close(actual.particles, expected.particles)
    else:
        torch.testing.assert_close(actual.mu, expected.mu)
        torch.testing.assert_close(actual.cov, expected.cov)
    torch.testing.assert_close(actual.energy, expected.energy)
    torch.testing.assert_close(actual.s, expected.s)
    torch.testing.assert_close(actual.s, (incoming.s + length).expand_as(actual.s))
    expected_matrix = (
        drift.first_order_transfer_map(expected.energy, incoming.species)
        @ active.first_order_transfer_map(incoming.energy, incoming.species)
        @ drift.first_order_transfer_map(incoming.energy, incoming.species)
    )
    torch.testing.assert_close(
        cavity.first_order_transfer_map(incoming.energy, incoming.species),
        expected_matrix,
    )


@pytest.mark.parametrize("active_length", [0.0, -0.1, 3.2, float("nan"), float("inf")])
def test_invalid_active_length(active_length):
    """Reject active RF regions that cannot fit inside a finite cavity."""
    cavity = cheetah.Cavity(
        length=torch.tensor(3.095244),
        active_length=torch.tensor(active_length),
    )
    with pytest.raises(ValueError, match="active_length"):
        cavity.track(cheetah.ParameterBeam.from_parameters())


def test_active_length_gradients_and_serialization(tmp_path):
    """Active and total lengths must remain differentiable and survive persistence."""
    species = cheetah.Species("electron", dtype=torch.float64)

    def matrix(lengths):
        """Evaluate a transverse map with independent total and active lengths."""
        cavity = cheetah.Cavity(
            length=lengths[0],
            active_length=lengths[1],
            voltage=torch.tensor(58e6, dtype=torch.float64),
            frequency=torch.tensor(2.856e9, dtype=torch.float64),
            cavity_type="traveling_wave",
        )
        return cavity.first_order_transfer_map(
            torch.tensor(6e6, dtype=torch.float64), species
        )[:4, :4]

    lengths = torch.tensor(
        [3.095244, 3.044111093137255], dtype=torch.float64, requires_grad=True
    )
    assert torch.autograd.gradcheck(matrix, (lengths,))
    cavity = cheetah.Cavity(
        length=lengths[0].detach(), active_length=lengths[1].detach(), name="cavity"
    )
    segment = cheetah.Segment([cavity])
    path = tmp_path / "cavity.json"
    segment.to_lattice_json(path)
    restored = cheetah.Segment.from_lattice_json(path, dtype=torch.float64).cavity
    for other in (cavity.clone(), restored):
        torch.testing.assert_close(other.active_length, cavity.active_length)
        torch.testing.assert_close(other.length, cavity.length)


def test_assert_ei_greater_zero():
    """
    Reproduces

    ```
       1127 Ef = (energy + delta_energy) / particle_mass_eV
       1128 Ep = (Ef - Ei) / self.length  # Derivative of the energy
    -> 1129 assert Ei > 0, "Initial energy must be larger than 0"
       1131 alpha = torch.sqrt(eta / 8) / torch.cos(phi) * torch.log(Ef / Ei)
       1133 r11 = torch.cos(alpha) - torch.sqrt(2 / eta) * torch.cos(phi) * torch.sin(alpha)   # noqa: E501

    RuntimeError: Boolean value of Tensor with more than one value is ambiguous
    ```
    """
    cavity = cheetah.Cavity(
        length=torch.tensor([3.0441, 3.0441, 3.0441]),
        voltage=torch.tensor([48198468.0, 48198468.0, 48198468.0]),
        phase=torch.tensor([48198468.0, 48198468.0, 48198468.0]),
        frequency=torch.tensor([2.8560e09, 2.8560e09, 2.8560e09]),
        name="k26_2a",
    )
    beam = cheetah.ParticleBeam.from_parameters(
        num_particles=100_000, sigma_x=torch.tensor(1e-5)
    )

    _ = cavity.track(beam)


@pytest.mark.parametrize(
    ("voltage", "phase"),
    [
        (torch.tensor(0.0), torch.tensor([-90.0, 90.0])),
        (torch.tensor([0.0, 1e6]), torch.tensor([[-90.0], [0.0], [90.0], [180.0]])),
        (torch.tensor(1e6), torch.tensor([0.0, 180.0])),
    ],
    ids=["off", "mixed", "on"],
)
@pytest.mark.parametrize("cavity_type", ["standing_wave", "traveling_wave"])
def test_vectorized_inactive_cavity(cavity_type, voltage, phase):
    """
    Tests that a vectorised cavity with zero voltage or off-crest phase does not produce
    NaNs and that switched-off cavities can be vectorized with switched-on.

    This was a bug introduced during the vectorisation of Cheetah, when the special
    case of zero was removed and the `_cavity_rmatrix` method was also used in the case
    of zero voltage or off-crest phase. The latter produced NaNs in the transfer matrix.
    """
    cavity = cheetah.Cavity(
        cavity_type=cavity_type,
        length=torch.tensor(3.0441),
        voltage=voltage,
        phase=phase,
        frequency=torch.tensor(2.8560e09),
    ).to(torch.float64)
    incoming = cheetah.ParameterBeam.from_parameters(
        sigma_x=torch.tensor(4.8492e-06),
        sigma_px=torch.tensor(1.5603e-07),
        sigma_y=torch.tensor(4.1209e-07),
        sigma_py=torch.tensor(1.1035e-08),
        sigma_tau=torch.tensor(1.0000e-10),
        sigma_p=torch.tensor(1.0000e-06),
        energy=torch.tensor(8.0000e09),
        total_charge=torch.tensor(0.0),
    ).to(torch.float64)

    outgoing = cavity.track(incoming)

    assert (
        not cavity.first_order_transfer_map(incoming.energy, incoming.species)
        .isnan()
        .any()
    )

    assert not outgoing.sigma_x.isnan().any()
    assert not outgoing.sigma_y.isnan().any()
    assert not outgoing.beta_x.isnan().any()
    assert not outgoing.beta_y.isnan().any()


def test_traveling_wave_conserves_normalized_transverse_emittance():
    """Exact-momentum damping must conserve normalized emittance at low energy."""
    incoming = cheetah.ParameterBeam.from_twiss(
        beta_x=torch.tensor(25.4731864, dtype=torch.float64),
        alpha_x=torch.tensor(-4.2158781, dtype=torch.float64),
        beta_y=torch.tensor(5.5114672, dtype=torch.float64),
        alpha_y=torch.tensor(-3.8090071, dtype=torch.float64),
        emittance_x=torch.tensor(1e-6, dtype=torch.float64),
        emittance_y=torch.tensor(2e-6, dtype=torch.float64),
        energy=torch.tensor(6e6, dtype=torch.float64),
        dtype=torch.float64,
    )
    cavity = cheetah.Cavity(
        length=torch.tensor(3.0441111, dtype=torch.float64),
        voltage=torch.tensor([-2e6, 0.0, 58e6], dtype=torch.float64),
        phase=torch.tensor([[0.0], [20.0]], dtype=torch.float64),
        frequency=torch.tensor(2.856e9, dtype=torch.float64),
        cavity_type="traveling_wave",
    )
    outgoing = cavity.track(incoming)
    for name in ("normalized_emittance_x", "normalized_emittance_y"):
        expected = getattr(incoming, name).expand(2, 3)
        torch.testing.assert_close(
            getattr(outgoing, name), expected, rtol=1e-10, atol=0.0
        )


@pytest.mark.parametrize("voltage_MV", [-2.0, 0.0, 58.0])
@pytest.mark.parametrize("active_length", [None, 3.0])
def test_traveling_wave_transverse_gradients(voltage_MV, active_length):
    """Transverse transport must have correct gradients through zero energy gain."""
    species = cheetah.Species("electron", dtype=torch.float64)

    def transverse_matrix(parameters):
        """Use MeV-scaled parameters for well-conditioned finite-difference checks."""
        length, voltage, energy, phase = parameters.unbind()
        cavity = cheetah.Cavity(
            length=length,
            active_length=(
                length.new_tensor(active_length) if active_length is not None else None
            ),
            voltage=voltage * 1e6,
            phase=phase,
            frequency=torch.tensor(2.856e9, dtype=torch.float64),
            cavity_type="traveling_wave",
        )
        return cavity.first_order_transfer_map(energy * 1e6, species)[:2, :2]

    parameters = torch.tensor(
        [3.0441111, voltage_MV, 6.0, 1.1], dtype=torch.float64, requires_grad=True
    )
    assert torch.autograd.gradcheck(transverse_matrix, (parameters,))
    if voltage_MV == 0.0:
        torch.testing.assert_close(
            transverse_matrix(parameters),
            torch.tensor([[1.0, 3.0441111], [0.0, 1.0]], dtype=torch.float64),
        )


@pytest.mark.parametrize(("energy", "voltage"), [(0.5e6, 1e6), (6e6, -5.5e6)])
def test_traveling_wave_rejects_energies_below_rest_energy(energy, voltage):
    """Entrance and exit momenta must both correspond to propagating particles."""
    cavity = cheetah.Cavity(
        length=torch.tensor(1.0, dtype=torch.float64),
        voltage=torch.tensor(voltage, dtype=torch.float64),
        cavity_type="traveling_wave",
    )
    with pytest.raises(AssertionError, match="must exceed the rest energy"):
        cavity.first_order_transfer_map(
            torch.tensor(energy, dtype=torch.float64),
            cheetah.Species("electron", dtype=torch.float64),
        )


@pytest.mark.parametrize("cavity_type", ["standing_wave", "traveling_wave"])
def test_longitudinal_tracking_matches_bmad(cavity_type):
    """
    Longitudinal tracking of both beam types through both cavity types must reproduce
    Bmad's L0A cavity.
    """
    cavity = cheetah.Cavity(
        length=torch.tensor(3.095244, dtype=torch.float64),
        active_length=torch.tensor(3.044111093137255, dtype=torch.float64),
        voltage=torch.tensor(58010690.667105, dtype=torch.float64),
        phase=torch.tensor(1.1, dtype=torch.float64),
        frequency=torch.tensor(2.856e9, dtype=torch.float64),
        cavity_type=cavity_type,
    )
    # Tao `mat6` of `l0a_cavity.bmad` converted to Cheetah's (tau, delta) coordinates
    bmad = torch.tensor(
        [[0.9989182395, -0.0013201411], [1.0407761945, 0.0921380588]],
        dtype=torch.float64,
    )

    # Slicing converges to Bmad's stepped kicks, with errors below 1e-6 at 200 slices
    drift = cheetah.Drift(length=(cavity.length - cavity.active_length) / 2.0)
    piece = cheetah.Cavity(
        length=cavity.active_length / 200,
        voltage=cavity.voltage / 200,
        phase=cavity.phase,
        frequency=cavity.frequency,
        cavity_type=cavity_type,
    )
    sliced = cheetah.Segment([drift, *[piece] * 200, drift])
    energy = torch.tensor(6e6, dtype=torch.float64)
    species = cheetah.Species("electron", dtype=torch.float64)
    tracks = (
        lambda x: sliced.track(
            cheetah.ParticleBeam(x.unsqueeze(0), energy=energy, species=species)
        ).particles[0],
        lambda x: sliced.track(
            cheetah.ParameterBeam(
                x, torch.zeros(7, 7, dtype=x.dtype), energy=energy, species=species
            )
        ).mu,
    )
    reference = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    for track in tracks:
        jacobian = torch.autograd.functional.jacobian(track, reference)
        torch.testing.assert_close(jacobian[4:6, 4:6], bmad, rtol=1e-6, atol=0.0)

    incoming = cheetah.ParameterBeam.from_parameters(
        sigma_tau=torch.tensor(1e-4, dtype=torch.float64),
        sigma_p=torch.tensor(1e-3, dtype=torch.float64),
        energy=energy,
        dtype=torch.float64,
    )
    cov = incoming.cov[4:6, 4:6]
    torch.testing.assert_close(
        sliced.track(incoming).cov[4:6, 4:6], bmad @ cov @ bmad.T, rtol=1e-6, atol=0.0
    )
