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
