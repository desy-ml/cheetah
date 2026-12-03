import pytest
import torch

import cheetah


@pytest.mark.parametrize("tracking_method", ["linear", "bmad_standard"])
def test_transverse_deflecting_cavity_off(tracking_method):
    """
    Test that tracking through a TDC with zero voltage is equivalent to tracking
    through a drift of the same length.
    """

    incoming = cheetah.ParticleBeam.from_parameters(energy=torch.tensor(10e6))
    length = torch.tensor(0.5)
    tdc = cheetah.TransverseDeflectingCavity(
        length=length,
        voltage=torch.tensor(0.0),
        frequency=torch.tensor(1.3e9),
        phase=torch.tensor(0.0),
        tracking_method=tracking_method,
        num_steps=1,  # Made explicit to fix the number of drifts needed below.
    )

    # Drift-kick-drift tracking applies two half drifts which are not identical to one
    # full length drift. This behaviour is reproduced here. Irrelevant for linear
    # tracking.
    half_drift = cheetah.Drift(length=length / 2.0, tracking_method=tracking_method)
    full_drift = cheetah.Segment(elements=[half_drift, half_drift])

    outgoing_tdc = tdc.track(incoming)
    outgoing_drift = full_drift.track(incoming)

    torch.testing.assert_close(outgoing_tdc.particles, outgoing_drift.particles)


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64], ids=["float32", "float64"]
)
def test_transverse_deflecting_cavity_drift_kick_drift_tracking(dtype):
    """
    Test that the results of tracking through a TDC with the `"bmad_standard"`
        tracking method match the results from Bmad-X.
    """
    incoming_beam = torch.load(
        "tests/resources/bmadx/incoming.pt", weights_only=False
    ).to(dtype)
    tdc = cheetah.TransverseDeflectingCavity(
        length=torch.tensor(1.0, dtype=dtype),
        voltage=torch.tensor(1e7, dtype=dtype),
        phase=torch.tensor(0.2, dtype=dtype),
        frequency=torch.tensor(1e9, dtype=dtype),
        tracking_method="bmad_standard",
        dtype=dtype,
    )

    # Run tracking
    outgoing_beam = tdc.track(incoming_beam)

    # Load reference result computed with Bmad-X
    outgoing_bmadx = torch.load(
        "tests/resources/bmadx/outgoing_transverse_deflecting_cavity.pt",
        weights_only=False,
    )

    torch.testing.assert_close(
        outgoing_beam.particles,
        outgoing_bmadx.to(dtype),
        atol=1e-14 if dtype == torch.float64 else 0.00001,
        rtol=1e-14 if dtype == torch.float64 else 1e-6,
    )


@pytest.mark.parametrize("tracking_method", ["linear", "bmad_standard"])
def test_transverse_deflecting_cavity_energy_length_vectorization(tracking_method):
    """
    Test that vectorised tracking through a TDC throws now exception and outputs the
    correct shape, when the input beam's energy and the TDC's length are vectorised.
    """
    incoming_beam = cheetah.ParticleBeam.from_parameters(
        num_particles=10_000,
        sigma_px=torch.tensor(2e-7),
        sigma_py=torch.tensor(2e-7),
        energy=torch.tensor([50e6, 60e6]),
    )
    tdc = cheetah.TransverseDeflectingCavity(
        length=torch.tensor(1.0),
        voltage=torch.tensor([[1e7], [2e7], [3e7]]),
        phase=torch.tensor(0.4),
        frequency=torch.tensor(1e9),
        tracking_method=tracking_method,
    )

    outgoing_beam = tdc.track(incoming_beam)

    assert outgoing_beam.particles.shape[:-2] == torch.Size([3, 2])


@pytest.mark.parametrize("tracking_method", ["linear", "bmad_standard"])
def test_transverse_deflecting_cavity_energy_phase_vectorization(tracking_method):
    """
    Test that vectorised tracking through a TDC throws now exception and outputs the
    correct shape, when the input beam's energy and the TDC's phase are vectorised.
    """
    incoming_beam = cheetah.ParticleBeam.from_parameters(
        num_particles=10_000,
        sigma_px=torch.tensor(2e-7),
        sigma_py=torch.tensor(2e-7),
        energy=torch.tensor([50e6, 60e6]),
    )
    tdc = cheetah.TransverseDeflectingCavity(
        length=torch.tensor(1.0),
        voltage=torch.tensor(1e7),
        phase=torch.tensor([[0.6], [0.5], [0.4]]),
        frequency=torch.tensor(1e9),
        tracking_method=tracking_method,
    )

    outgoing_beam = tdc.track(incoming_beam)

    assert outgoing_beam.particles.shape[:-2] == torch.Size([3, 2])


@pytest.mark.parametrize("tracking_method", ["linear", "bmad_standard"])
def test_transverse_deflecting_cavity_energy_frequency_vectorization(tracking_method):
    """
    Test that vectorised tracking through a TDC throws now exception and outputs the
    correct shape, when the input beam's energy and the TDC's frequency are vectorised.
    """
    incoming_beam = cheetah.ParticleBeam.from_parameters(
        num_particles=10_000,
        sigma_px=torch.tensor(2e-7),
        sigma_py=torch.tensor(2e-7),
        energy=torch.tensor([50e6, 60e6]),
    )
    tdc3 = cheetah.TransverseDeflectingCavity(
        length=torch.tensor(1.0),
        voltage=torch.tensor(1e7),
        phase=torch.tensor(0.4),
        frequency=torch.tensor([[1e9], [2e9], [3e9]]),
        tracking_method=tracking_method,
    )

    _ = tdc3.track(incoming_beam)

    assert _.particles.shape[:-2] == torch.Size([3, 2])


@pytest.mark.parametrize("tracking_method", ["linear", "bmad_standard"])
def test_transverse_deflecting_cavity_all_parameters_vectorization(tracking_method):
    """
    Test that vectorised tracking through a TDC throws now exception and outputs the
    correct shape, when all parameters are vectorised.
    """
    incoming_beam = cheetah.ParticleBeam.from_parameters(
        num_particles=10_000,
        sigma_px=torch.tensor(2e-7),
        sigma_py=torch.tensor(2e-7),
        energy=torch.tensor([50e6, 60e6]),
    )
    tdc = cheetah.TransverseDeflectingCavity(
        length=torch.tensor(1.0),
        voltage=torch.ones([4, 1, 1, 1]) * 1e7,
        phase=torch.ones([1, 3, 1, 1]) * 0.4,
        frequency=torch.ones([1, 1, 2, 1]) * 1e9,
        tracking_method=tracking_method,
    )

    outgoing_beam = tdc.track(incoming_beam)

    assert outgoing_beam.particles.shape[:-2] == torch.Size([4, 3, 2, 2])


def test_transverse_deflecting_cavity_num_steps():
    """
    Test that `num_steps` in `TransverseDeflectingCavity` with `"bmad_standard"`
    tracking matches slicing the cavity into `num_steps` sub-cavities.
    """
    incoming = cheetah.ParticleBeam.from_parameters(
        num_particles=100, energy=torch.tensor(1e8, dtype=torch.float64)
    )
    length = torch.tensor(0.5, dtype=torch.float64)
    voltage = torch.tensor(1e6, dtype=torch.float64)
    phase = torch.tensor(0.1, dtype=torch.float64)
    frequency = torch.tensor(3e9, dtype=torch.float64)
    num_steps = 10

    tdc_single = cheetah.TransverseDeflectingCavity(
        length=length,
        voltage=voltage,
        phase=phase,
        frequency=frequency,
        num_steps=1,
        tracking_method="bmad_standard",
        dtype=torch.float64,
    )
    tdc_multi = cheetah.TransverseDeflectingCavity(
        length=length,
        voltage=voltage,
        phase=phase,
        frequency=frequency,
        num_steps=num_steps,
        tracking_method="bmad_standard",
        dtype=torch.float64,
    )
    sliced_segment = cheetah.Segment(
        elements=[
            cheetah.TransverseDeflectingCavity(
                length=length / num_steps,
                voltage=voltage / num_steps,
                phase=phase,
                frequency=frequency,
                num_steps=1,
                tracking_method="bmad_standard",
                dtype=torch.float64,
            )
            for _ in range(num_steps)
        ]
    )

    outgoing_single = tdc_single.track(incoming)
    outgoing_multi = tdc_multi.track(incoming)
    outgoing_sliced = sliced_segment.track(incoming)

    torch.testing.assert_close(
        outgoing_multi.particles, outgoing_sliced.particles, atol=1e-14, rtol=1e-14
    )
    assert not torch.allclose(
        outgoing_multi.particles, outgoing_single.particles, atol=1e-8, rtol=1e-8
    )
