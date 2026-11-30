import pytest
import torch

import cheetah


def make_beam():
    """Create an off-axis reference-energy ray at a nonzero lattice position."""
    return cheetah.ParticleBeam(
        particles=torch.tensor(
            [[1e-3, 2e-4, -2e-3, 3e-4, 0.0, 0.0, 1.0]],
            dtype=torch.float64,
        ),
        energy=torch.tensor(6e6, dtype=torch.float64),
        s=torch.tensor(0.19601, dtype=torch.float64),
        dtype=torch.float64,
    )


@pytest.mark.parametrize("normal,skew", [(0.05, 0.0), (0.0, -0.075), (0.0, 0.0)])
def test_thin_multipole_kick_and_input_preservation(normal, skew):
    """Normal and skew integrated kicks preserve input particles and position."""
    beam = make_beam()
    before = beam.particles.clone()
    element = cheetah.Multipole(
        length=torch.tensor(0.0),
        polynom_a=torch.tensor([0.0, skew], dtype=torch.float64),
        polynom_b=torch.tensor([0.0, normal], dtype=torch.float64),
        dtype=torch.float64,
    )
    outgoing = cheetah.Segment([element]).track(beam)
    expected = before.clone()
    expected[:, 1] += -normal * before[:, 0] + skew * before[:, 2]
    expected[:, 3] += skew * before[:, 0] + normal * before[:, 2]
    torch.testing.assert_close(outgoing.particles, expected, rtol=1e-12, atol=1e-15)
    torch.testing.assert_close(beam.particles, before)
    torch.testing.assert_close(outgoing.s, beam.s)


def test_thin_multipole_tilt_and_gradients():
    """A rotated normal quadrupole equals a skew kick and remains differentiable."""
    beam = make_beam()
    beam.particles.requires_grad_()
    coefficients = torch.nn.Parameter(torch.tensor([0.0, 0.075], dtype=torch.float64))
    element = cheetah.Multipole(
        length=torch.tensor(0.0),
        polynom_b=coefficients,
        tilt=torch.tensor(torch.pi / 4, dtype=torch.float64),
        dtype=torch.float64,
    )
    outgoing = element.track(beam)
    torch.testing.assert_close(outgoing.px, beam.px - coefficients[1] * beam.y)
    torch.testing.assert_close(outgoing.py, beam.py - coefficients[1] * beam.x)
    outgoing.px.sum().backward()
    torch.testing.assert_close(coefficients.grad[1], -beam.y.sum())
    assert torch.isfinite(beam.particles.grad).all()


@pytest.mark.parametrize("method", ["symplectic4", "symplectic4_rad"])
def test_finite_multipole_drift_preserves_input_and_position(method):
    """Both public finite-length methods advance s without mutating the input."""
    beam = make_beam()
    before = beam.particles.clone()
    element = cheetah.Multipole(
        length=torch.tensor(0.2, dtype=torch.float64),
        tracking_method=method,
        dtype=torch.float64,
    )
    outgoing = element.track(beam)
    torch.testing.assert_close(beam.particles, before)
    torch.testing.assert_close(outgoing.x, beam.x + 0.2 * beam.px)
    torch.testing.assert_close(outgoing.y, beam.y + 0.2 * beam.py)
    torch.testing.assert_close(outgoing.s, beam.s + 0.2)


def test_thin_multipole_lattice_json_and_split(tmp_path):
    """The inserted multipoles survive lattice export, reload, and slicing."""
    element = cheetah.Multipole(
        length=torch.tensor(0.0),
        polynom_a=torch.tensor([0.0, -0.075], dtype=torch.float64),
        name="sq01",
        metadata={"alias": "QUAD:IN20:122"},
        num_steps=3,
        dtype=torch.float64,
    )
    path = tmp_path / "multipole.json"
    cheetah.Segment([element]).to_lattice_json(path)
    loaded = cheetah.Segment.from_lattice_json(path, dtype=torch.float64).sq01
    assert loaded.metadata == element.metadata
    assert loaded.num_steps == 3
    slices = loaded.split(torch.tensor(0.01))
    assert len(slices) == 1
    beam = make_beam()
    torch.testing.assert_close(
        slices[0].track(beam).particles, element.track(beam).particles
    )


@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("batched_beam", [False, True])
def test_thin_multipole_batches_match_scalar_tracking(batch_size, batched_beam):
    """Batch coefficients and alignment without mixing polynomial or particle axes."""
    beam = make_beam()
    beam.particles = beam.particles.repeat(4, 1)
    if batched_beam:
        beam.particles = beam.particles.repeat(batch_size, 1, 1)
        beam.particles[..., 0] *= torch.arange(1, batch_size + 1)[:, None]
    normal = torch.tensor([[0.01, 0.05]], dtype=torch.float64).repeat(batch_size, 1)
    normal[:, 1] *= torch.arange(1, batch_size + 1)
    normal.requires_grad_()
    skew = torch.tensor([[0.02, -0.07]], dtype=torch.float64).repeat(batch_size, 1)
    tilt = torch.linspace(0.0, 0.3, batch_size, dtype=torch.float64)
    offset = torch.full((batch_size, 2), 1e-4, dtype=torch.float64)
    element = cheetah.Multipole(
        length=torch.tensor(0.0),
        polynom_b=normal,
        polynom_a=skew,
        tilt=tilt,
        misalignment=offset,
        dtype=torch.float64,
    )
    original = beam.particles.clone()
    actual = element.track(beam).particles
    expected = []
    for index in range(batch_size):
        single_beam = make_beam()
        single_beam.particles = original[index] if batched_beam else original
        single = cheetah.Multipole(
            length=torch.tensor(0.0),
            polynom_b=normal[index],
            polynom_a=skew[index],
            tilt=tilt[index],
            misalignment=offset[index],
            dtype=torch.float64,
        )
        expected.append(single.track(single_beam).particles)
    expected = torch.stack(expected)
    assert actual.shape == (batch_size, 4, 7)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(beam.particles, original)
    torch.testing.assert_close(
        torch.autograd.grad(actual.square().sum(), normal)[0],
        torch.autograd.grad(expected.square().sum(), normal)[0],
    )


@pytest.mark.parametrize("method", ["symplectic4", "symplectic4_rad"])
@pytest.mark.parametrize("batched_particles", [False, True])
def test_finite_multipole_length_and_energy_batches(method, batched_particles):
    """Broadcast length and energy independently without mixing particle axes."""
    beam = make_beam()
    beam.particles = beam.particles.repeat(4, 1)
    beam.energy = torch.tensor([6e6, 14e9], dtype=torch.float64)
    if batched_particles:
        beam.particles = beam.particles.repeat(2, 1, 1)
        beam.particles[1, :, 0] *= 2.0
    before = beam.particles.clone()
    lengths = torch.tensor([[0.1], [0.2], [0.3]], dtype=torch.float64)
    element = cheetah.Multipole(
        length=lengths,
        polynom_a=torch.tensor([0.0, -0.075], dtype=torch.float64),
        polynom_b=torch.tensor([0.0, 0.05], dtype=torch.float64),
        num_steps=4,
        tracking_method=method,
        dtype=torch.float64,
    )
    actual = element.track(beam)
    assert actual.particles.shape == (3, 2, 4, 7)
    for length_index, length in enumerate(lengths[:, 0]):
        for energy_index, energy in enumerate(beam.energy):
            single_beam = make_beam()
            single_beam.particles = (
                before[energy_index] if batched_particles else before
            )
            single_beam.energy = energy
            single_element = element.clone()
            single_element.length = length
            expected = single_element.track(single_beam)
            torch.testing.assert_close(
                actual.particles[length_index, energy_index], expected.particles
            )
    torch.testing.assert_close(beam.particles, before)
    torch.testing.assert_close(actual.energy, beam.energy)
    torch.testing.assert_close(actual.s, beam.s + lengths)
