import warnings

import pytest
import torch

import cheetah
from cheetah.utils import DirtyNameWarning

from .resources import ARESlatticeStage3v1_9 as ares


@pytest.mark.parametrize("tracking_method", cheetah.Drift.supported_tracking_methods)
@pytest.mark.parametrize("self_reference", [False, True])
def test_tracking_method_name_collision(tmp_path, tracking_method, self_reference):
    """Preserve tracking methods even when their names identify lattice elements."""
    drift = cheetah.Drift(
        length=torch.tensor(1.0),
        tracking_method=tracking_method,
        name=tracking_method if self_reference else "drift",
    )
    elements = [drift]
    if not self_reference:
        elements.append(cheetah.Marker(name=tracking_method))
    original = cheetah.Segment(elements, name="test_segment")
    filename = tmp_path / "tracking_method_collision.json"
    original.to_lattice_json(filename)

    reloaded = cheetah.Segment.from_lattice_json(filename)

    assert reloaded.elements[0].tracking_method == tracking_method
    assert reloaded.elements[0].name == drift.name
    torch.testing.assert_close(reloaded.elements[0].length, drift.length)


def test_nested_element_reference(tmp_path, monkeypatch):
    """Resolve genuine element references while preserving tracking-method strings."""

    class DriftWithReference(cheetah.Drift):
        """Test element with a serialisable reference to another element."""

        def __init__(self, reference, **kwargs):
            """Initialise the drift and its referenced element."""
            super().__init__(**kwargs)
            self.reference = reference

        @property
        def defining_features(self):
            """Include the referenced element in serialisation."""
            return super().defining_features + ["reference"]

    monkeypatch.setattr(
        cheetah, "DriftWithReference", DriftWithReference, raising=False
    )
    drift = DriftWithReference(
        reference=cheetah.Marker(name="second_order"),
        length=torch.tensor(1.0),
        tracking_method="second_order",
        name="drift",
    )
    original = cheetah.Segment(
        [cheetah.Segment([drift], name="nested")], name="test_segment"
    )
    filename = tmp_path / "nested_reference.json"
    original.to_lattice_json(filename)

    reloaded = cheetah.Segment.from_lattice_json(filename)
    reloaded_drift = reloaded.nested.drift

    assert isinstance(reloaded_drift.reference, cheetah.Marker)
    assert reloaded_drift.reference.name == "second_order"
    assert reloaded_drift.tracking_method == "second_order"
    torch.testing.assert_close(reloaded_drift.length, drift.length)


@pytest.mark.filterwarnings("ignore::cheetah.utils.DefaultParameterWarning")
def test_save_and_reload_ares_example(tmp_path):
    """
    Test that saving Cheetah `Segment` to LatticeJSON works and that it can be reloaded
    correctly at the example of the full ARES lattice.
    """
    original_segment = cheetah.Segment.from_ocelot(ares.cell, name="ARES_Segment")

    original_segment.to_lattice_json(
        str(tmp_path / "ares_lattice.json"),
        title="ARES LatticeJSON",
        info="Save and reload test for Cheetah using the ARES lattice",
    )

    reloaded_segment = cheetah.Segment.from_lattice_json(
        str(tmp_path / "ares_lattice.json")
    )

    assert original_segment.name == reloaded_segment.name
    assert len(original_segment.elements) == len(reloaded_segment.elements)
    assert original_segment.length == reloaded_segment.length

    # TODO: Improve element comparison when equality is working again
    for original_element, reloaded_element in zip(
        original_segment.elements, reloaded_segment.elements
    ):
        assert original_element.name == reloaded_element.name
        assert original_element.__class__ == reloaded_element.__class__


def test_save_and_reload_custom_transfer_map(tmp_path):
    """
    Test that saving and reloading a `CustomTransferMap` works. `CustomTransferMap`
    never appears in the ARES lattice and must therefore be tested separately.
    """
    custom_transfer_map_element = cheetah.CustomTransferMap(
        predefined_transfer_map=torch.eye(7, 7),
        length=torch.tensor(1.0),
        name="my_custom_transfer_map_element",
    )
    segment = cheetah.Segment([custom_transfer_map_element], name="test_segment")

    segment.to_lattice_json(
        str(tmp_path / "custom_transfer_map_lattice.json"),
        title="Custom Transfer Map LatticeJSON",
        info="Save and reload test for Cheetah using a custom transfer map",
    )

    reloaded_segment = cheetah.Segment.from_lattice_json(
        str(tmp_path / "custom_transfer_map_lattice.json")
    )

    # I really only care that the transfer map element is recovered correctly, the
    # segment was tested in a different test.
    reloaded_custom_transfer_map_element = reloaded_segment.elements[0]

    torch.testing.assert_close(
        custom_transfer_map_element.predefined_transfer_map,
        reloaded_custom_transfer_map_element.predefined_transfer_map,
    )
    torch.testing.assert_close(
        custom_transfer_map_element.length, reloaded_custom_transfer_map_element.length
    )
    assert custom_transfer_map_element.name == reloaded_custom_transfer_map_element.name


def test_save_and_reload_patch(tmp_path):
    """
    Test that saving and reloading a `Patch` works. `Patch` never appears in the ARES
    lattice and must therefore be tested separately.
    """
    original_patch = cheetah.Patch(
        position_offset=torch.tensor([0.1, 0.2, 0.3]),
        time_offset=torch.tensor(1.0e-9),
        pitch=torch.tensor([0.05, -0.05]),
        tilt=torch.tensor(0.2),
        energy_offset=torch.tensor(1.0e6),
        drift_to_exit=False,
        name="my_patch",
    )
    original_segment = cheetah.Segment([original_patch], name="test_segment")
    original_segment.to_lattice_json(tmp_path / "patch_lattice.json")

    reloaded_segment = cheetah.Segment.from_lattice_json(
        tmp_path / "patch_lattice.json"
    )
    reloaded_patch = reloaded_segment.my_patch

    assert isinstance(reloaded_patch, cheetah.Patch)
    assert reloaded_patch.name == original_patch.name
    torch.testing.assert_close(
        reloaded_patch.position_offset, original_patch.position_offset
    )
    torch.testing.assert_close(reloaded_patch.time_offset, original_patch.time_offset)
    torch.testing.assert_close(reloaded_patch.pitch, original_patch.pitch)
    torch.testing.assert_close(reloaded_patch.tilt, original_patch.tilt)
    torch.testing.assert_close(
        reloaded_patch.energy_offset, original_patch.energy_offset
    )
    assert reloaded_patch.drift_to_exit == original_patch.drift_to_exit


def test_save_and_reload_metadata(tmp_path):
    """
    Test that saving and reloading an element with metadata correctly preserves the
    metadata.
    """
    quadrupole = cheetah.Quadrupole(
        length=torch.tensor(0.3),
        k1=torch.tensor(4.2),
        name="my_quadrupole",
        metadata={"control_system": {"pv_base": "A:Q1:", "readbacks": ["MeasCurrent"]}},
    )
    segment = cheetah.Segment(elements=[quadrupole], name="test_segment")

    segment.to_lattice_json(str(tmp_path / "metadata_lattice.json"))

    reloaded_segment = cheetah.Segment.from_lattice_json(
        str(tmp_path / "metadata_lattice.json")
    )
    reloaded_quadrupole = reloaded_segment.my_quadrupole

    assert reloaded_quadrupole.metadata == quadrupole.metadata


@pytest.mark.parametrize(
    "desired_dtype", [torch.float32, torch.float64], ids=["float32", "float64"]
)
def test_desired_dtype(tmp_path, desired_dtype: torch.dtype):
    """
    Test that the lattice JSON import correctly interprets its optional dtype parameter.
    """
    original_segment = cheetah.Segment(
        elements=[
            cheetah.Drift(length=torch.tensor(1.0)),
            cheetah.Dipole(length=torch.tensor(0.5), angle=torch.tensor(1e-3)),
            cheetah.Quadrupole(length=torch.tensor(0.3), k1=torch.tensor(31.415)),
        ]
    )
    original_segment.to_lattice_json(str(tmp_path / "dummy_lattice.json"))

    reloaded_segment = cheetah.Segment.from_lattice_json(
        str(tmp_path / "dummy_lattice.json"), dtype=desired_dtype
    )

    assert all(
        getattr(element, feature).dtype == desired_dtype
        for element in reloaded_segment.elements
        for feature in element.defining_tensors
    )


@pytest.mark.parametrize("sanitize_names", [None, True, False])
def test_lattice_json_sanitize_name_warning(tmp_path, sanitize_names):
    """
    Test that the `DirtyNameWarning` is suppressed by the `sanitize_name` argument.
    """
    original_segment = cheetah.Segment(
        elements=[
            cheetah.Drift(
                length=torch.tensor(1.0), name="dirty:drift#1", sanitize_name=False
            )
        ],
        name="dirty!segment",
        sanitize_name=False,
    )
    original_segment.to_lattice_json(tmp_path / "dirty_lattice.json")

    if sanitize_names is None:
        with pytest.warns(DirtyNameWarning):
            _ = cheetah.Segment.from_lattice_json(
                tmp_path / "dirty_lattice.json", sanitize_names=sanitize_names
            )
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error", DirtyNameWarning)
            _ = cheetah.Segment.from_lattice_json(
                tmp_path / "dirty_lattice.json", sanitize_names=sanitize_names
            )
