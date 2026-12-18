import pytest
import torch

import cheetah


@pytest.mark.for_every_element("original")
def test_element_end(original):
    """
    Test that at the end of a split element the result is the same as at the end of the
    original element.
    """
    original.to(torch.float64)
    split = cheetah.Segment(
        original.split(resolution=torch.tensor(0.015, dtype=torch.float64))
    )

    incoming_beam = cheetah.ParticleBeam.from_astra(
        "tests/resources/ACHIP_EA1_2021.1351.001", dtype=torch.float64
    )

    outgoing_beam_original = original.track(incoming_beam)
    outgoing_beam_split = split.track(incoming_beam)

    # TDC `drift_kick_drift` with `num_steps=1` integrates more accurately when split
    atol = (
        1e-5
        if original.tracking_method == "second_order"
        else 1e-6 if isinstance(original, cheetah.TransverseDeflectingCavity) else 1e-8
    )
    torch.testing.assert_close(
        outgoing_beam_original.particles,
        outgoing_beam_split.particles,
        rtol=1e-2 if original.tracking_method == "second_order" else 1e-5,
        atol=atol,
    )


@pytest.mark.for_every_element("original")
def test_split_preserves_dtype(original):
    """
    Test that the dtype of an element's splits is the same as the original element's
    dtype.
    """
    original.to(torch.float64)
    splits = original.split(resolution=torch.tensor(0.1))

    for split in splits:
        assert original.length.dtype == split.length.dtype


def test_split_num_splits_and_zero_length():
    """
    Test that `num_splits` produces the exact number of slices, `is_splittable`
    reflects splittability, and zero-length splittable elements are not dropped.
    """
    drift = cheetah.Drift(length=torch.tensor(1.0))
    assert drift.is_splittable
    assert len(drift.split(num_splits=3)) == 3

    zero_drift = cheetah.Drift(length=torch.tensor(0.0))
    assert len(zero_drift.split(resolution=0.1)) == 1

    marker = cheetah.Marker()
    assert not marker.is_splittable
    assert marker.split(resolution=0.1) == [marker]

    with pytest.raises(ValueError):
        drift.split()
    with pytest.raises(ValueError):
        drift.split(resolution=0.0)
    with pytest.raises(ValueError):
        drift.split(num_splits=0)


def test_dipole_split_fringe_fields():
    """Test that splitting a `Dipole` places edge and fringe fields only at ends."""
    dipole = cheetah.Dipole(
        length=torch.tensor(1.0),
        angle=torch.tensor(0.3),
        dipole_e1=torch.tensor(0.1),
        dipole_e2=torch.tensor(0.2),
        fringe_at="both",
    )
    slices = dipole.split(num_splits=3)
    assert len(slices) == 3
    assert slices[0].fringe_at == "entrance"
    assert torch.equal(slices[0].dipole_e1, torch.tensor(0.1))
    assert torch.equal(slices[0].dipole_e2, torch.tensor(0.0))
    assert slices[1].fringe_at == "neither"
    assert torch.equal(slices[1].dipole_e1, torch.tensor(0.0))
    assert torch.equal(slices[1].dipole_e2, torch.tensor(0.0))
    assert slices[2].fringe_at == "exit"
    assert torch.equal(slices[2].dipole_e1, torch.tensor(0.0))
    assert torch.equal(slices[2].dipole_e2, torch.tensor(0.2))
