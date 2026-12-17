import pytest
import torch
import torch.autograd.forward_ad as fwAD
from scipy import constants
from scipy.constants import physical_constants
from torch import nn

import cheetah
from cheetah.utils import compute_relativistic_factors


# Run the test below for both the ultra-relativistic case
# (250 MeV) and the non-relativistic case (1 MeV).
@pytest.mark.parametrize(
    "energy",
    [torch.tensor(2.5e8), torch.tensor(1e6)],
    ids=["ultra-relativistic", "non-relativistic"],
)
def test_cold_uniform_beam_expansion(energy):
    """
    Tests that that a cold uniform beam doubles in size in both dimensions when
    travelling through a drift section with space_charge. (cf ImpactX test:
    https://impactx.readthedocs.io/en/latest/usage/examples/expanding_beam/README.html)
    See Free Expansion of a Cold Uniform Bunch in
    https://accelconf.web.cern.ch/hb2023/papers/thbp44.pdf
    """
    # Simulation parameters
    R0 = torch.tensor(0.001)
    rest_energy = torch.tensor(
        constants.electron_mass
        * constants.speed_of_light**2
        / constants.elementary_charge
    )
    elementary_charge = torch.tensor(constants.elementary_charge)
    electron_radius = torch.tensor(physical_constants["classical electron radius"][0])
    gamma = energy / rest_energy
    beta = (1 - gamma.square().reciprocal()).sqrt()

    incoming = cheetah.ParticleBeam.uniform_3d_ellipsoid(
        num_particles=100_000,
        total_charge=torch.tensor(1e-8),
        energy=energy,
        radius_x=R0,
        radius_y=R0,
        radius_tau=R0 / gamma / beta,  # Duration of the beam in in the lab frame
        sigma_px=torch.tensor(1e-15),
        sigma_py=torch.tensor(1e-15),
        sigma_p=torch.tensor(1e-15),
    )

    # Compute section length that results in a doubling of the beam size
    kappa = 1 + (torch.tensor(2).sqrt() / 4) * (3 + 2 * torch.tensor(2).sqrt()).log()
    Nb = incoming.total_charge / elementary_charge
    section_length = beta * gamma * kappa * (R0.pow(3) / (Nb * electron_radius)).sqrt()

    segment = cheetah.Segment(
        elements=[
            cheetah.Drift(section_length / 6),
            cheetah.SpaceChargeKick(section_length / 3),
            cheetah.Drift(section_length / 3),
            cheetah.SpaceChargeKick(section_length / 3),
            cheetah.Drift(section_length / 3),
            cheetah.SpaceChargeKick(section_length / 3),
            cheetah.Drift(section_length / 6),
        ]
    )
    outgoing = segment.track(incoming)

    assert torch.isclose(outgoing.sigma_x, 2 * incoming.sigma_x, rtol=2e-2)
    assert torch.isclose(outgoing.sigma_y, 2 * incoming.sigma_y, rtol=2e-2)
    assert torch.isclose(outgoing.sigma_tau, 2 * incoming.sigma_tau, rtol=2e-2)


def test_vectorized_cold_uniform_beam_expansion():
    """
    Same as `test_cold_uniform_beam_expansion` but testing that all results in a
    vectorised setup are correct.
    """
    # Simulation parameters
    R0 = torch.tensor(0.001)
    energy = torch.tensor(2.5e8)
    rest_energy = torch.tensor(
        constants.electron_mass
        * constants.speed_of_light**2
        / constants.elementary_charge
    )
    elementary_charge = torch.tensor(constants.elementary_charge)
    electron_radius = torch.tensor(physical_constants["classical electron radius"][0])
    gamma = energy / rest_energy
    beta = (1 - gamma.square().reciprocal()).sqrt()

    incoming = cheetah.ParticleBeam.uniform_3d_ellipsoid(
        num_particles=100_000,
        total_charge=torch.tensor(1e-8).repeat(3, 2),
        energy=energy,
        radius_x=R0,
        radius_y=R0,
        radius_tau=R0 / gamma / beta,  # Duration of the beam in in the lab frame
        sigma_px=torch.tensor(1e-15),
        sigma_py=torch.tensor(1e-15),
        sigma_p=torch.tensor(1e-15),
    )

    # Compute section length
    kappa = 1 + (torch.tensor(2).sqrt() / 4) * (3 + 2 * torch.tensor(2).sqrt()).log()
    Nb = incoming.total_charge / elementary_charge
    section_length = beta * gamma * kappa * (R0.pow(3) / (Nb * electron_radius)).sqrt()

    segment = cheetah.Segment(
        elements=[
            cheetah.Drift(section_length / 6),
            cheetah.SpaceChargeKick(section_length / 3),
            cheetah.Drift(section_length / 3),
            cheetah.SpaceChargeKick(section_length / 3),
            cheetah.Drift(section_length / 3),
            cheetah.SpaceChargeKick(section_length / 3),
            cheetah.Drift(section_length / 6),
        ]
    )
    outgoing = segment.track(incoming)

    torch.testing.assert_close(
        outgoing.sigma_x,
        torch.broadcast_to(2.0 * incoming.sigma_x, outgoing.sigma_x.shape),
        rtol=2e-2,
        atol=1e-8,
    )
    torch.testing.assert_close(
        outgoing.sigma_y,
        torch.broadcast_to(2.0 * incoming.sigma_y, outgoing.sigma_y.shape),
        rtol=2e-2,
        atol=1e-8,
    )
    torch.testing.assert_close(
        outgoing.sigma_tau,
        torch.broadcast_to(2.0 * incoming.sigma_tau, outgoing.sigma_tau.shape),
        rtol=2e-2,
        atol=1e-8,
    )


def test_vectorized():
    """Tests that the space charge kick can be applied to a vectorized beam."""
    # Simulation parameters
    section_length = torch.tensor(0.42)
    R0 = torch.tensor(0.001)
    energy = torch.tensor(2.5e8)
    rest_energy = torch.tensor(
        constants.electron_mass
        * constants.speed_of_light**2
        / constants.elementary_charge
    )
    gamma = energy / rest_energy
    beta = (1 - gamma.square().reciprocal()).sqrt()

    incoming = cheetah.ParticleBeam.uniform_3d_ellipsoid(
        num_particles=10_000,
        total_charge=torch.tensor([[1e-9, 2e-9], [3e-9, 4e-9], [5e-9, 6e-9]]),
        energy=energy.expand([3, 2]),
        radius_x=R0.expand([3, 2]),
        radius_y=R0.expand([3, 2]),
        radius_tau=R0.expand([3, 2]) / gamma / beta,
        # Duration of the beam in the lab frame
        sigma_px=torch.tensor(1e-15).expand([3, 2]),
        sigma_py=torch.tensor(1e-15).expand([3, 2]),
        sigma_p=torch.tensor(1e-15).expand([3, 2]),
    )

    segment = cheetah.Segment(
        elements=[
            cheetah.Drift(section_length / 6),
            cheetah.SpaceChargeKick(section_length / 3),
            cheetah.Drift(section_length / 3),
            cheetah.SpaceChargeKick(section_length / 3),
            cheetah.Drift(section_length / 3),
            cheetah.SpaceChargeKick(section_length / 3),
            cheetah.Drift(section_length / 6),
        ]
    )

    outgoing = segment.track(incoming)

    assert outgoing.particles.shape == (3, 2, 10_000, 7)


def test_incoming_beam_not_modified():
    """
    Tests that the incoming beam is not modified when calling the track method.
    """
    incoming_beam = cheetah.ParticleBeam.from_parameters(
        num_particles=10_000, sigma_px=torch.tensor(2e-7), sigma_py=torch.tensor(2e-7)
    )
    # Initial beam properties
    incoming_beam_before = incoming_beam.particles

    section_length = torch.tensor(1.0)
    segment_space_charge = cheetah.Segment(
        elements=[
            cheetah.Drift(section_length / 6),
            cheetah.SpaceChargeKick(section_length / 3),
            cheetah.Drift(section_length / 3),
            cheetah.SpaceChargeKick(section_length / 3),
            cheetah.Drift(section_length / 3),
            cheetah.SpaceChargeKick(section_length / 3),
            cheetah.Drift(section_length / 6),
        ]
    )
    # Calling the track method
    segment_space_charge.track(incoming_beam)

    # Final beam properties
    incoming_beam_after = incoming_beam.particles

    torch.testing.assert_close(incoming_beam_before, incoming_beam_after)


def test_gradient_value_backward_ad():
    """
    Tests that the gradient of the track method is computed accurately. Using PyTorch's
    default backward mode automatic differentiation.
    """
    # Simulation parameters
    R0 = torch.tensor(0.001)
    energy = torch.tensor(2.5e8)
    species = cheetah.Species("electron")
    gamma, _, beta = compute_relativistic_factors(energy, species.mass_eV)

    incoming_beam = cheetah.ParticleBeam.uniform_3d_ellipsoid(
        num_particles=100_000,
        total_charge=torch.tensor(1e-8),
        energy=energy,
        radius_x=R0,
        radius_y=R0,
        radius_tau=R0 / gamma / beta,  # Duration of the beam in the lab frame
        sigma_px=torch.tensor(1e-15),
        sigma_py=torch.tensor(1e-15),
        sigma_p=torch.tensor(1e-15),
        species=species,
    )

    # Compute section length that results in a doubling of the beam size
    electron_radius = torch.tensor(physical_constants["classical electron radius"][0])
    kappa = (
        1 + (torch.tensor(2.0).sqrt() / 4) * (3 + 2 * torch.tensor(2.0).sqrt()).log()
    )
    Nb = incoming_beam.total_charge / constants.elementary_charge
    segment_length = beta * gamma * kappa * (R0.pow(3) / (Nb * electron_radius)).sqrt()

    segment_length = nn.Parameter(segment_length)
    segment = cheetah.Segment(
        elements=[
            cheetah.Drift(segment_length / 6),
            cheetah.SpaceChargeKick(segment_length / 3),
            cheetah.Drift(segment_length / 3),
            cheetah.SpaceChargeKick(segment_length / 3),
            cheetah.Drift(segment_length / 3),
            cheetah.SpaceChargeKick(segment_length / 3),
            cheetah.Drift(segment_length / 6),
        ]
    )

    # Track the beam
    outgoing_beam = segment.track(incoming_beam)

    # Compute the gradient ... would throw an error if in-place operations are used
    outgoing_beam.sigma_x.backward()

    # Check that the gradient is correct by comparing the derivative of the beam radius
    # as a function of the segment length
    dsigma_dlength = segment_length.grad
    # For a sphere, the radius is sqrt(5) bigger than sigma_x
    dradius_dlength = 5**0.5 * dsigma_dlength
    # Theoretical formula obtained by conservation of energy in the beam frame
    expected_dradius_dlength = (Nb * electron_radius / R0).sqrt() / gamma

    torch.testing.assert_close(
        dradius_dlength, expected_dradius_dlength, rtol=0.1, atol=1e-8
    )


def test_gradient_value_forward_ad():
    """
    Tests that the gradient of the track method is computed accurately. Using PyTorch's
    forward mode automatic differentiation.

    See: https://pytorch.org/tutorials/intermediate/forward_ad_usage.html
    """
    # Simulation parameters
    R0 = torch.tensor(0.001)
    energy = torch.tensor(2.5e8)
    species = cheetah.Species("electron")
    gamma, _, beta = compute_relativistic_factors(energy, species.mass_eV)

    incoming_beam = cheetah.ParticleBeam.uniform_3d_ellipsoid(
        num_particles=100_000,
        total_charge=torch.tensor(1e-8),
        energy=energy,
        radius_x=R0,
        radius_y=R0,
        radius_tau=R0 / gamma / beta,  # Duration of the beam in the lab frame
        sigma_px=torch.tensor(1e-15),
        sigma_py=torch.tensor(1e-15),
        sigma_p=torch.tensor(1e-15),
        species=species,
    )

    # Compute section length that results in a doubling of the beam size
    electron_radius = torch.tensor(physical_constants["classical electron radius"][0])
    kappa = (
        1 + (torch.tensor(2.0).sqrt() / 4) * (3 + 2 * torch.tensor(2.0).sqrt()).log()
    )
    Nb = incoming_beam.total_charge / constants.elementary_charge
    segment_length = beta * gamma * kappa * (R0.pow(3) / (Nb * electron_radius)).sqrt()

    tangent = torch.ones_like(segment_length)

    with fwAD.dual_level():
        segment_length = fwAD.make_dual(segment_length, tangent)

        segment = cheetah.Segment(
            elements=[
                cheetah.Drift(segment_length / 6),
                cheetah.SpaceChargeKick(segment_length / 3),
                cheetah.Drift(segment_length / 3),
                cheetah.SpaceChargeKick(segment_length / 3),
                cheetah.Drift(segment_length / 3),
                cheetah.SpaceChargeKick(segment_length / 3),
                cheetah.Drift(segment_length / 6),
            ]
        )

        # Track the beam
        outgoing_beam = segment.track(incoming_beam)
        beam_size = outgoing_beam.sigma_x

        # Check that the gradient is correct by comparing the derivative of the beam
        # radius as a function of the segment length
        dsigma_dlength = fwAD.unpack_dual(beam_size).tangent
        # For a sphere, the radius is sqrt(5) bigger than sigma_x
        dradius_dlength = 5**0.5 * dsigma_dlength
        # Theoretical formula obtained by conservation of energy in the beam frame
        expected_dradius_dlength = ((Nb * electron_radius) / R0).sqrt() / gamma

        torch.testing.assert_close(
            dradius_dlength, expected_dradius_dlength, rtol=0.1, atol=1e-8
        )


def test_does_not_break_segment_length():
    """
    Test that the computation of a `Segment`'s length does not break when
    `SpaceChargeKick` is used.
    """
    section_length = torch.tensor(1.0)
    segment = cheetah.Segment(
        elements=[
            cheetah.Drift(section_length / 6),
            cheetah.SpaceChargeKick(section_length / 3),
            cheetah.Drift(section_length / 3),
            cheetah.SpaceChargeKick(section_length / 3),
            cheetah.Drift(section_length / 3),
            cheetah.SpaceChargeKick(section_length / 3),
            cheetah.Drift(section_length / 6),
        ]
    )

    assert segment.length.shape == torch.Size([])
    torch.testing.assert_close(segment.length, torch.tensor(1.0))


def test_space_charge_with_ares_astra_beam():
    """
    Tests running space charge through a 1m drift with an Astra beam from the ARES
    linac. This test is added because running this code would throw an error:
    `IndexError: index -38 is out of bounds for dimension 3 with size 32`.
    """
    segment = cheetah.Segment(
        [
            cheetah.Drift(length=torch.tensor(1.0)),
            cheetah.SpaceChargeKick(effect_length=torch.tensor(1.0)),
        ]
    )
    beam = cheetah.ParticleBeam.from_astra("tests/resources/ACHIP_EA1_2021.1351.001")

    _ = segment.track(beam)


def test_space_charge_with_aperture_cutoff():
    """
    Tests that the space charge kick is correctly applied only to surviving particles,
    by comparing the results with and without an aperture that results in beam losses.
    """
    segment = cheetah.Segment(
        elements=[
            cheetah.Drift(length=torch.tensor(0.2)),
            cheetah.Aperture(
                x_max=torch.tensor(1e-4),
                y_max=torch.tensor(1e-4),
                shape="rectangular",
                is_active=False,
                name="aperture",
            ),
            cheetah.Drift(length=torch.tensor(0.25)),
            cheetah.SpaceChargeKick(effect_length=torch.tensor(0.5)),
            cheetah.Drift(length=torch.tensor(0.25)),
        ]
    )
    incoming_beam = cheetah.ParticleBeam.from_parameters(
        num_particles=10_000,
        total_charge=torch.tensor(1e-9),
        mu_x=torch.tensor(5e-5),
        sigma_px=torch.tensor(1e-4),
        sigma_py=torch.tensor(1e-4),
    )

    # Track with inactive aperture
    outgoing_beam_without_aperture = segment.track(incoming_beam)

    # Activate the aperture and track the beam
    segment.aperture.is_active = True
    outgoing_beam_with_aperture = segment.track(incoming_beam)

    # Check that with particle loss the space charge kick is different
    assert not torch.allclose(
        outgoing_beam_with_aperture.particles, outgoing_beam_without_aperture.particles
    )
    # Check that the number of surviving particles is less than the initial number
    assert outgoing_beam_with_aperture.survival_probabilities.sum(dim=-1).max() < 10_000


def _alpha_species() -> cheetah.Species:
    """Return a doubly charged alpha-particle `Species` in `float64`."""
    alpha_mass_ev = (
        physical_constants["alpha particle mass energy equivalent in MeV"][0] * 1e6
    )
    return cheetah.Species(
        "alpha",
        num_elementary_charges=torch.tensor(2.0, dtype=torch.float64),
        mass_eV=torch.tensor(alpha_mass_ev, dtype=torch.float64),
    )


def _doubling_ratios(
    species: cheetah.Species,
    kinetic_energy: float,
    total_charge: float = 1e-8,
    offset_sigma: tuple[float, float] = (0.0, 0.0),
) -> list[torch.Tensor]:
    """
    Track a cold uniform 3D ellipsoid over its closed-form doubling length and return
    the `(x, y, tau)` RMS expansion ratios.
    """
    z = species.num_elementary_charges.abs()
    energy = torch.tensor(kinetic_energy, dtype=torch.float64) + species.mass_eV
    gamma = energy / species.mass_eV
    beta = (1.0 - gamma.square().reciprocal()).sqrt()
    r0 = torch.tensor(1e-3, dtype=torch.float64)
    r_c = (
        z.square()
        * constants.elementary_charge
        / (4.0 * torch.pi * constants.epsilon_0 * species.mass_eV)
    )
    torch.manual_seed(1)
    beam = cheetah.ParticleBeam.uniform_3d_ellipsoid(
        num_particles=100_000,
        total_charge=torch.tensor(total_charge, dtype=torch.float64),
        energy=energy,
        radius_x=r0,
        radius_y=r0,
        radius_tau=r0 / gamma / beta,
        sigma_px=torch.tensor(1e-15, dtype=torch.float64),
        sigma_py=torch.tensor(1e-15, dtype=torch.float64),
        sigma_p=torch.tensor(1e-15, dtype=torch.float64),
        species=species,
        dtype=torch.float64,
    )
    particles = beam.particles.clone()
    particles[..., 0] += offset_sigma[0] * beam.sigma_x
    particles[..., 4] += offset_sigma[1] * beam.sigma_tau
    beam = cheetah.ParticleBeam(
        particles,
        beam.energy,
        particle_charges=beam.particle_charges,
        species=species,
        dtype=torch.float64,
    )
    sqrt2 = torch.tensor(2.0, dtype=torch.float64).sqrt()
    kappa = 1.0 + (sqrt2 / 4.0) * (3.0 + 2.0 * sqrt2).log()
    nb = beam.total_charge.abs() / (z * constants.elementary_charge)
    length = beta * gamma * kappa * (r0.pow(3) / (nb * r_c)).sqrt()
    segment = cheetah.Segment(
        elements=[
            cheetah.Drift(length / 6.0, dtype=torch.float64),
            cheetah.SpaceChargeKick(length / 3.0, dtype=torch.float64),
            cheetah.Drift(length / 3.0, dtype=torch.float64),
            cheetah.SpaceChargeKick(length / 3.0, dtype=torch.float64),
            cheetah.Drift(length / 3.0, dtype=torch.float64),
            cheetah.SpaceChargeKick(length / 3.0, dtype=torch.float64),
            cheetah.Drift(length / 6.0, dtype=torch.float64),
        ]
    )
    outgoing = segment.track(beam)
    return [
        getattr(outgoing, f"sigma_{axis}") / getattr(beam, f"sigma_{axis}")
        for axis in ("x", "y", "tau")
    ]


@pytest.mark.parametrize(
    "offset_sigma",
    [(0.0, 0.0), (3.0, 0.0), (0.0, 3.0)],
    ids=["centred", "offset_x", "offset_tau"],
)
def test_cold_uniform_beam_expansion_low_beta(offset_sigma):
    """
    Tests that non-relativistic protons (`beta` ~ 0.046) double in size, including
    when offset from the origin.
    """
    species = cheetah.Species("proton", dtype=torch.float64)
    for ratio in _doubling_ratios(species, 1e6, offset_sigma=offset_sigma):
        torch.testing.assert_close(
            ratio, torch.tensor(2.0, dtype=ratio.dtype), rtol=2e-2, atol=0.0
        )


@pytest.mark.parametrize(
    "kinetic_energy",
    [
        2.0
        * physical_constants["alpha particle mass energy equivalent in MeV"][0]
        * 1e6,
        4e6,
    ],
    ids=["beta_0.94", "beta_0.046"],
)
def test_cold_uniform_beam_expansion_charge_state(kinetic_energy):
    """
    Tests that a `Z = 2` ion beam doubles over its closed-form doubling length at
    both relativistic and non-relativistic velocities.
    """
    for ratio in _doubling_ratios(_alpha_species(), kinetic_energy):
        torch.testing.assert_close(
            ratio, torch.tensor(2.0, dtype=ratio.dtype), rtol=2e-2, atol=0.0
        )


def test_cold_uniform_beam_expansion_negative_charges():
    """
    Tests that electrons with negative `particle_charges` repel rather than attract.
    """
    species = cheetah.Species("electron", dtype=torch.float64)
    for ratio in _doubling_ratios(species, 2.5e8, total_charge=-1e-8):
        torch.testing.assert_close(
            ratio, torch.tensor(2.0, dtype=ratio.dtype), rtol=2e-2, atol=0.0
        )


def test_integrated_green_function_matches_shifted_grids():
    """
    Tests that vertex-based `_integrated_green_function` matches the 8 shifted-grid
    reference evaluation.
    """
    beam = cheetah.ParticleBeam.uniform_3d_ellipsoid(
        num_particles=1000,
        total_charge=torch.tensor(1e-8, dtype=torch.float64),
        energy=torch.tensor(1e9, dtype=torch.float64),
        radius_x=torch.tensor(1e-3, dtype=torch.float64),
        radius_y=torch.tensor(2e-3, dtype=torch.float64),
        radius_tau=torch.tensor(3e-3, dtype=torch.float64),
        dtype=torch.float64,
    )
    shape = (16, 24, 32)
    kick = cheetah.SpaceChargeKick(
        torch.tensor(0.1, dtype=torch.float64),
        grid_shape=shape,
        dtype=torch.float64,
    )
    cell = torch.tensor([[1e-4, 2e-4, 3e-4]], dtype=torch.float64)
    green = kick._integrated_green_function(beam, cell)
    d = cell[0] * torch.stack(
        [
            torch.tensor(1.0, dtype=torch.float64),
            torch.tensor(1.0, dtype=torch.float64),
            beam.relativistic_gamma,
        ]
    )
    grids = torch.meshgrid(
        *[torch.arange(n, dtype=torch.float64) * di for n, di in zip(shape, d)],
        indexing="ij",
    )
    ref = sum(
        (-1) ** (sx + sy + st)
        * kick._integrated_potential(
            grids[0] + (0.5 - sx) * d[0],
            grids[1] + (0.5 - sy) * d[1],
            grids[2] + (0.5 - st) * d[2],
        )
        for sx in (0, 1)
        for sy in (0, 1)
        for st in (0, 1)
    )
    first = green[..., : shape[0], : shape[1], : shape[2]]
    assert ((first - ref).abs().max() / ref.abs().max()) < 1e-11


@pytest.mark.parametrize("kinetic_energy", [1e6, 2.5e8], ids=["beta_0.046", "beta_0.6"])
def test_mirror_symmetric_beam_gets_no_net_kick(kinetic_energy):
    """
    Tests that a beam symmetric under `(x, y, tau) -> -(x, y, tau)` receives no net
    momentum kick.
    """
    species = cheetah.Species("proton", dtype=torch.float64)
    energy = torch.tensor(kinetic_energy, dtype=torch.float64) + species.mass_eV
    gamma = energy / species.mass_eV
    beta = (1.0 - gamma.square().reciprocal()).sqrt()
    torch.manual_seed(1)
    half = torch.randn(10_000, 7, dtype=torch.float64)
    half[:, :6] *= torch.tensor(
        [1e-3, 1e-4, 2e-3, 1e-4, 1e-3 / beta, 1e-4], dtype=torch.float64
    )
    particles = torch.cat([half, -half])
    particles[:, 6] = 1.0
    beam = cheetah.ParticleBeam(
        particles,
        energy,
        particle_charges=torch.full((20_000,), 1e-13, dtype=torch.float64),
        species=species,
        dtype=torch.float64,
    )
    kick = cheetah.SpaceChargeKick(
        torch.tensor(0.01, dtype=torch.float64), dtype=torch.float64
    )
    change = kick.track(beam).to_xyz_pxpypz() - beam.to_xyz_pxpypz()
    for i in (1, 3, 5):
        assert change[:, i].mean().abs() < 1e-9 * change[:, i].std()
