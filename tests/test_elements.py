import pickle
import warnings
from pathlib import Path

import pytest
import torch

import cheetah
from cheetah.utils import DirtyNameWarning, is_mps_available_and_functional


@pytest.mark.for_every_element("element")
def test_element_subclasses_is_active_boolean(element):
    """
    Test that the `is_active` property of all `Element` subclasses returns a boolean if
    the element class has an `is_active` property.
    """
    assert not hasattr(element, "is_active") or isinstance(element.is_active, bool)


@pytest.mark.for_every_element("element")
def test_all_element_subclasses_is_skippable_boolean(element):
    """
    Test that the `is_skippable` property of all `Element` subclasses returns a boolean.
    """
    assert isinstance(element.is_skippable, bool)


@pytest.mark.for_every_element(
    "element",
    except_if=lambda element: "linear" not in element.supported_tracking_methods,
)
def test_linear_tracking_is_skippable(element: cheetah.Element):
    """
    Test that all elements supporting `tracking_method` to be set to `"linear"` are
    skippable when it is set to `"linear"`.
    """
    element.tracking_method = "linear"

    assert element.is_skippable


@pytest.mark.for_every_element(
    "element",
    except_if=lambda element: "second_order" not in element.supported_tracking_methods,
)
def test_second_order_tracking_is_not_skippable(element: cheetah.Element):
    """
    Test that elements with their `tracking_method` set to `second_order` are not
    skippable.
    """
    element.tracking_method = "second_order"

    assert not element.is_skippable


@pytest.mark.for_every_element("element")
def test_defining_features_dtype(element):
    """
    Test that all defining features of `Element` subclasses that are `torch.Tensor`are
    properly converted between different dtypes. This transitively tests if all defining
    features are registered as pytorch buffers.
    """

    # Ensure all features have the same dtype initially
    for feature in element.defining_tensors:
        assert getattr(element, feature).dtype == torch.float32

    element.to(torch.float64)

    # Ensure all features have been converted to float64
    for feature in element.defining_tensors:
        assert getattr(element, feature).dtype == torch.float64


@pytest.mark.for_every_element("element")
@pytest.mark.parametrize(
    "device, dtype",
    [
        (torch.device("cpu"), torch.float32),
        (torch.device("cpu"), torch.float64),
        pytest.param(
            torch.device("cuda"),
            torch.float32,
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA not available"
            ),
        ),
        pytest.param(
            torch.device("mps"),
            torch.float32,
            marks=pytest.mark.skipif(
                not is_mps_available_and_functional(), reason="MPS not available"
            ),
        ),
    ],
    ids=["cpu-float32", "cpu-float64", "cuda-float32", "mps-float32"],
)
def test_particle_beam_tracking_with_device_and_dtype(element, device, dtype):
    """
    Test that `Element` subclasses work correctly on various devices and with various
    dtypes if tracked with a `ParticleBeam`.
    """
    segment = cheetah.Segment(
        elements=[
            cheetah.Drift(length=torch.tensor(0.25)),
            element,
            cheetah.Drift(length=torch.tensor(0.25)),
        ]
    ).to(device=device, dtype=dtype)
    incoming_beam = cheetah.ParticleBeam.from_parameters(
        num_particles=10_000,
        total_charge=torch.tensor(1e-9),
        mu_x=torch.tensor(5e-5),
        sigma_px=torch.tensor(1e-4),
        sigma_py=torch.tensor(1e-4),
    ).to(device=device, dtype=dtype)

    # Run in part to see if errors are raised
    outgoing_beam = segment.track(incoming_beam)

    # Check device and dtype of the output
    non_module_features = [
        feature for feature in outgoing_beam.defining_features if feature != "species"
    ]
    for feature in non_module_features:
        assert getattr(outgoing_beam, feature).device.type == device.type
        assert getattr(outgoing_beam, feature).dtype == dtype


@pytest.mark.for_every_element(
    "element",
    xfail_if=lambda element: isinstance(element, cheetah.SpaceChargeKick)
    or (
        isinstance(
            element,
            (
                cheetah.Dipole,
                cheetah.Drift,
                cheetah.Quadrupole,
                cheetah.RBend,
                cheetah.Sextupole,
                cheetah.TransverseDeflectingCavity,
            ),
        )
        and element.tracking_method != "linear"
    ),
)
@pytest.mark.parametrize(
    "device, dtype",
    [
        (torch.device("cpu"), torch.float32),
        (torch.device("cpu"), torch.float64),
        pytest.param(
            torch.device("cuda"),
            torch.float32,
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA not available"
            ),
        ),
        pytest.param(
            torch.device("mps"),
            torch.float32,
            marks=pytest.mark.skipif(
                not is_mps_available_and_functional(), reason="MPS not available"
            ),
        ),
    ],
    ids=["cpu-float32", "cpu-float64", "cuda-float32", "mps-float32"],
)
def test_parameter_beam_tracking_with_device_and_dtype(element, device, dtype):
    """
    Test that `Element` subclasses work correctly on various devices and with various
    dtypes if tracked with a `ParameterBeam`.
    """
    segment = cheetah.Segment(
        elements=[
            cheetah.Drift(length=torch.tensor(0.25)),
            element,
            cheetah.Drift(length=torch.tensor(0.25)),
        ]
    ).to(device=device, dtype=dtype)
    incoming_beam = cheetah.ParameterBeam.from_parameters(
        total_charge=torch.tensor(1e-9),
        mu_x=torch.tensor(5e-5),
        sigma_px=torch.tensor(1e-4),
        sigma_py=torch.tensor(1e-4),
    ).to(device=device, dtype=dtype)

    # Run in part to see if errors are raised
    outgoing_beam = segment.track(incoming_beam)

    # Check device and dtype of the output
    non_module_features = [
        feature for feature in outgoing_beam.defining_features if feature != "species"
    ]
    for feature in non_module_features:
        assert getattr(outgoing_beam, feature).device.type == device.type
        assert getattr(outgoing_beam, feature).dtype == dtype


@pytest.mark.for_every_element("element")
@pytest.mark.parametrize("beam_cls", [cheetah.ParameterBeam, cheetah.ParticleBeam])
def test_species_preservation(element, beam_cls):
    """
    Test that tracking through an element preserves the particle species.

    Regression test for GitHub issue #570.
    """
    # Skip tests with ParameterBeam and drift-kick-drift tracking because that
    # combination is not supported.
    if beam_cls == cheetah.ParameterBeam and element.tracking_method != "linear":
        pytest.xfail("ParameterBeam does not support drift-kick-drift elements")

    # Test with proton beam because it is different from the default electron species
    incoming = beam_cls.from_twiss(
        beta_x=torch.tensor(3.14),
        beta_y=torch.tensor(42.0),
        species=cheetah.Species("proton"),
        energy=torch.tensor(155e6),
    )

    outgoing = element.track(incoming)

    assert outgoing.species.name == incoming.species.name
    assert (
        outgoing.species.num_elementary_charges
        == incoming.species.num_elementary_charges
    )
    assert outgoing.species.mass_eV == incoming.species.mass_eV


def test_transfer_map_cache():
    """Test that the transfer map is cached after the first computation."""
    quadrupole = cheetah.Quadrupole(length=torch.tensor(0.5), k1=torch.tensor(1.0))
    energy = torch.tensor(155e6)
    species = cheetah.Species("electron")

    first_cached_transfer_map = quadrupole.first_order_transfer_map(energy, species)

    second_cached_transfer_map = quadrupole.first_order_transfer_map(energy, species)

    assert id(first_cached_transfer_map) == id(second_cached_transfer_map)
    assert torch.equal(first_cached_transfer_map, second_cached_transfer_map)


def test_transfer_map_cache_caches_different_between_elements_of_same_type():
    """
    Test that the transfer map is cached after the first computation, while two elements
    of the same type do not share the same cache.
    """
    quadrupole_1 = cheetah.Quadrupole(length=torch.tensor(0.5), k1=torch.tensor(1.0))
    energy = torch.tensor(155e6)
    species = cheetah.Species("electron")

    first_cached_transfer_map = quadrupole_1.first_order_transfer_map(energy, species)

    quadrupole_2 = cheetah.Quadrupole(length=torch.tensor(0.5), k1=torch.tensor(1.0))
    quadrupole_2.first_order_transfer_map(energy, species)

    second_cached_transfer_map = quadrupole_1.first_order_transfer_map(energy, species)

    assert id(first_cached_transfer_map) == id(second_cached_transfer_map)
    assert torch.equal(first_cached_transfer_map, second_cached_transfer_map)


def test_transfer_map_cache_dtype_conversion():
    """
    Test that converting an element to a different dtype invalidates the cache and that
    the transfer map is recomputed in the new dtype.
    """
    quadrupole = cheetah.Quadrupole(length=torch.tensor(0.5), k1=torch.tensor(1.0))
    energy = torch.tensor(155e6)
    species = cheetah.Species("electron")

    original_transfer_map = quadrupole.first_order_transfer_map(energy, species)
    assert original_transfer_map.dtype == torch.float32

    quadrupole.to(torch.float64)
    converted_transfer_map = quadrupole.first_order_transfer_map(energy, species)

    assert id(original_transfer_map) != id(converted_transfer_map)
    assert converted_transfer_map.dtype == torch.float64
    torch.testing.assert_close(
        original_transfer_map.to(torch.float64), converted_transfer_map
    )


def test_transfer_map_cache_invalidation_element_property_assignment():
    """Test that assigning to an element property invalidates the transfer map cache."""
    quadrupole = cheetah.Quadrupole(length=torch.tensor(0.5), k1=torch.tensor(1.0))
    energy = torch.tensor(155e6)
    species = cheetah.Species("electron")

    original_transfer_map = quadrupole.first_order_transfer_map(energy, species)

    # Assign to a property
    quadrupole.k1 = torch.tensor(2.0)
    updated_transfer_map = quadrupole.first_order_transfer_map(energy, species)

    assert not torch.equal(original_transfer_map, updated_transfer_map)


def test_transfer_map_cache_invalidation_element_property_inplace():
    """
    Test that changing an element property inplace invalidates the transfer map cache.
    """
    strength = torch.tensor([1.0, 2.0])

    quadrupole = cheetah.Quadrupole(length=torch.tensor(0.5), k1=strength)
    energy = torch.tensor(155e6)
    species = cheetah.Species("electron")

    original_transfer_map = quadrupole.first_order_transfer_map(energy, species)

    # Change property inplace
    strength[0] = torch.tensor(42.0)
    updated_transfer_map = quadrupole.first_order_transfer_map(energy, species)

    assert not torch.equal(original_transfer_map, updated_transfer_map)


def test_transfer_map_cache_invalidation_energy():
    """Test that changing the beam energy invalidates the transfer map cache."""
    quadrupole = cheetah.Quadrupole(length=torch.tensor(0.5), k1=torch.tensor(1.0))
    original_energy = torch.tensor(155e6)
    species = cheetah.Species("electron")

    original_transfer_map = quadrupole.first_order_transfer_map(
        original_energy, species
    )

    updated_energy = torch.tensor(200e6)
    updated_transfer_map = quadrupole.first_order_transfer_map(updated_energy, species)

    assert not torch.equal(original_transfer_map, updated_transfer_map)


def test_transfer_map_cache_invalidation_species():
    """Test that changing the beam species invalidates the transfer map cache."""
    quadrupole = cheetah.Quadrupole(length=torch.tensor(0.5), k1=torch.tensor(1.0))
    energy = torch.tensor(155e6)
    original_species = cheetah.Species("electron")

    original_transfer_map = quadrupole.first_order_transfer_map(
        energy, original_species
    )

    updated_species = cheetah.Species("proton")
    updated_transfer_map = quadrupole.first_order_transfer_map(energy, updated_species)

    assert not torch.equal(original_transfer_map, updated_transfer_map)


def test_transfer_map_cache_invalidation_repeated_reassignment():
    """
    Test that replacing a defining-feature tensor multiple times between calls does not
    return a stale cached transfer map due to memory address reuse.

    Regression test for #745 (fixing #737).
    """
    quadrupole = cheetah.Quadrupole(length=torch.tensor(0.5), k1=torch.tensor(1.0))
    energy = torch.tensor(155e6)
    species = cheetah.Species("electron")

    expected = cheetah.Quadrupole(
        length=torch.tensor(0.5), k1=torch.tensor(5.0)
    ).first_order_transfer_map(energy, species)

    # Repeat often enough to trigger allocator address reuse
    for _ in range(500):
        # Populate cache
        quadrupole.k1 = torch.tensor(1.0)
        _ = quadrupole.first_order_transfer_map(energy, species)

        # Assign twice very quickly so the cached tensor is freed and the new one may
        # reuse its address
        quadrupole.k1 = torch.tensor(7.0)
        quadrupole.k1 = torch.tensor(5.0)
        actual = quadrupole.first_order_transfer_map(energy, species)

        assert torch.equal(actual, expected)


@pytest.mark.for_every_element("element")
@pytest.mark.parametrize("beam_cls", [cheetah.ParameterBeam, cheetah.ParticleBeam])
def test_consistency(element, beam_cls):
    """
    Test that tracking results are consistent with a previous version of Cheetah.

    NOTE: To generate new ground truth expected outputs, uncomment the relevant blocks
        below, and run `pytest -k test_consistency`. Please undo the commenting change
        before committing. Please do NOT commit changes to the ground truth expected
        outputs for elements that did not have intentional changes to their tracking
        behaviour.
    """
    element = element.to(torch.float64)

    incoming_beam_path = (
        Path("tests") / "resources" / "ACHIP_EA1_2021.1351.001_subsampled_3000.pkl"
    )
    with incoming_beam_path.open("rb") as f:
        incoming_beam = pickle.load(f).to(torch.float64)
        if not isinstance(incoming_beam, beam_cls):
            incoming_beam = incoming_beam.as_parameter_beam()

    try:
        actual_outgoing_beam = element.track(incoming_beam)
    except AssertionError as e:
        # Expect test to fail if error message contains "is currently only supported for
        # `ParticleBeam`"
        # NOTE: Some elements only warn about their incompatibility with ParameterBeam,
        #   and return a best-effort output. In those cases the consistency test should
        #   still be run, and the output should be compared to the expected output.
        if (
            beam_cls == cheetah.ParameterBeam
            and "is currently only supported for `ParticleBeam`" in str(e)
        ):
            pytest.xfail(
                "The element under test does not support ParameterBeam tracking."
            )
        else:
            raise e

    expected_outgoing_beam_path = (
        Path("tests")
        / "resources"
        / "consistency_expected_outgoing"
        / f"{element.__class__.__name__}_{beam_cls.__name__}_{element.name}.pkl"
    )
    # NOTE: Comment out the following block to generate ground truth expected outputs
    with expected_outgoing_beam_path.open("rb") as f:
        expected_outgoing_beam = pickle.load(f)

    # NOTE: Uncomment the following block to generate ground truth expected outputs
    # expected_outgoing_beam_path.parent.mkdir(parents=True, exist_ok=True)
    # with expected_outgoing_beam_path.open("wb") as f:
    #     pickle.dump(actual_outgoing_beam, f)

    assert actual_outgoing_beam.species.name == expected_outgoing_beam.species.name
    torch.testing.assert_close(
        actual_outgoing_beam.energy, expected_outgoing_beam.energy
    )
    torch.testing.assert_close(actual_outgoing_beam.s, expected_outgoing_beam.s)
    if isinstance(actual_outgoing_beam, cheetah.ParameterBeam):
        torch.testing.assert_close(actual_outgoing_beam.mu, expected_outgoing_beam.mu)
        torch.testing.assert_close(actual_outgoing_beam.cov, expected_outgoing_beam.cov)
        torch.testing.assert_close(
            actual_outgoing_beam.total_charge, expected_outgoing_beam.total_charge
        )
    else:  # ParticleBeam
        torch.testing.assert_close(
            actual_outgoing_beam.particles, expected_outgoing_beam.particles
        )
        torch.testing.assert_close(
            actual_outgoing_beam.particle_charges,
            expected_outgoing_beam.particle_charges,
        )
        torch.testing.assert_close(
            actual_outgoing_beam.survival_probabilities,
            expected_outgoing_beam.survival_probabilities,
        )


@pytest.mark.parametrize("sanitize_name", [None, True, False])
def test_element_dirty_name_warning(sanitize_name):
    """
    Test that `Element` subclasses raise `DirtyNameWarning` only when `sanitize_name` is
    not specified (i.e. is `None`), and that no warning is raised when `sanitize_name`
    is explicitly set to `True` or `False`.
    """
    dirty_name = "dirty:name"

    if sanitize_name is None:
        # Check that the warning is raised
        with pytest.warns(DirtyNameWarning):
            _ = cheetah.Marker(name=dirty_name, sanitize_name=sanitize_name)
    else:
        # Check that no warning is raised
        with warnings.catch_warnings():
            warnings.simplefilter("error", DirtyNameWarning)
            _ = cheetah.Marker(name=dirty_name, sanitize_name=sanitize_name)


@pytest.mark.for_every_element("element")
def test_element_no_internal_dirty_name_warning(element):
    """Test that no internal `DirtyNameWarning` are produced by methods of `Element`."""
    element.name = "dirty:element"

    with warnings.catch_warnings():
        warnings.simplefilter("error", category=DirtyNameWarning)

        _ = element.clone()
        _ = element.split(torch.tensor(1.0))
        _ = element.merge(element.clone())


@pytest.mark.for_every_element("original")
def test_element_merging_metadata(original):
    """
    Test that metadata is properly merged with its element and the original elements are
    not modified.
    """
    other = original.clone()

    original.metadata = {"original": None}
    other.metadata = {"other": None}

    merged_element = original.merge(other)

    # If `None`, the element does not support merging, which passes the test
    if merged_element is not None:
        assert original.metadata == {"original": None}
        assert other.metadata == {"other": None}
        assert merged_element.metadata == {"original": None, "other": None}


@pytest.mark.for_every_element("element")
def test_element_tracking_preserves_beam_gradients(element):
    """Test that tracking gives finite gradients with respect to the incoming beam."""
    energy = torch.tensor(1e8)
    if isinstance(element, cheetah.Aperture) or element.tracking_method != "linear":
        incoming_beam = cheetah.ParticleBeam.from_parameters(
            num_particles=50, energy=energy
        )
        incoming = incoming_beam.particles.requires_grad_()
        outgoing = element.track(incoming_beam).particles
    else:
        incoming_beam = cheetah.ParameterBeam.from_parameters(energy=energy)
        incoming = incoming_beam.mu.requires_grad_()
        outgoing = element.track(incoming_beam).mu

    (gradient,) = torch.autograd.grad(outgoing.sum(), incoming)
    assert gradient.isfinite().all()


@pytest.mark.for_every_element(
    "element",
    except_if=lambda element: element.tracking_method != "linear"
    or not isinstance(
        element,
        (
            cheetah.CombinedCorrector,
            cheetah.Dipole,
            cheetah.Drift,
            cheetah.HorizontalCorrector,
            cheetah.Marker,
            cheetah.Quadrupole,
            cheetah.Sextupole,
            cheetah.Solenoid,
            cheetah.Undulator,
            cheetah.VerticalCorrector,
        ),
    ),
)
def test_linear_transfer_map_is_symplectic(element):
    """Test symplecticity for linear maps of the selected conservative elements."""
    transfer_map = element.first_order_transfer_map(
        torch.tensor(1e8), cheetah.Species("electron")
    )[..., :6, :6]

    # Arrival time is canonically paired with the negative energy deviation
    upper_diagonal = transfer_map.new_tensor([1.0, 0.0, 1.0, 0.0, -1.0]).diag(1)
    symplectic_form = upper_diagonal - upper_diagonal.mT
    transformed_form = transfer_map.mT @ symplectic_form @ transfer_map

    torch.testing.assert_close(
        transformed_form,
        symplectic_form.expand_as(transformed_form),
        atol=1e-4,
        rtol=1e-4,
    )
