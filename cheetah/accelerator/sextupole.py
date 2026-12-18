from typing import Literal

import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Rectangle

from cheetah.accelerator.element import Element
from cheetah.particles import Beam, Species
from cheetah.track_methods import (
    base_ttensor,
    combined_rotation_misalignment_matrix,
    drift_matrix,
)
from cheetah.utils import (
    cache_transfer_map,
    merge_element_names,
    squash_index_for_unavailable_dims,
)


class Sextupole(Element):
    """
    A sextupole element in a particle accelerator.

    :param length: Length in meters.
    :param k2: Sextupole strength in 1/m^3.
    :param misalignment: Transverse misalignment in x and y directions in meters.
    :param tilt: Tilt angle of the quadrupole in x-y plane in radians.
    :param tracking_method: Method to use for tracking through the element.
        Note: By default, the sextupole is created with linear tracking method so it
        will not have second order effects.
    :param name: Unique identifier of the element.
    :param sanitize_name: Whether to sanitise the name to be a valid Python variable
        name. This is needed if you want to use the `segment.element_name` syntax to
        access the element in a segment. If `None` (default), a warning is raised for
        invalid names. Set to `True` to sanitise, or `False` to silence the warning.
    :param metadata: Dictionary of arbitrary, serialisable annotations attached to the
        element (e.g. control-system addresses or PVs). This information is *not* used
        in simulation and may contain any extra data the user wants to store along with
        the lattice. See :doc:`/getting_started/control_systems` for more information.
    :param device: Device on which to create the element's tensors.
    :param dtype: Data type of the element's tensors.
    """

    supported_tracking_methods = ["linear", "second_order"]

    def __init__(
        self,
        length: torch.Tensor,
        k2: torch.Tensor | None = None,
        misalignment: torch.Tensor | None = None,
        tilt: torch.Tensor | None = None,
        tracking_method: Literal["linear", "second_order"] = "second_order",
        name: str | None = None,
        sanitize_name: bool | None = None,
        metadata: dict | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__(
            name=name, sanitize_name=sanitize_name, metadata=metadata, **factory_kwargs
        )

        self.length = length

        self.register_buffer_or_parameter(
            "k2", k2 if k2 is not None else torch.tensor(0.0, **factory_kwargs)
        )
        self.register_buffer_or_parameter(
            "misalignment",
            (
                misalignment
                if misalignment is not None
                else torch.tensor((0.0, 0.0), **factory_kwargs)
            ),
        )
        self.register_buffer_or_parameter(
            "tilt", tilt if tilt is not None else torch.tensor(0.0, **factory_kwargs)
        )

        self.tracking_method = tracking_method

    @cache_transfer_map
    def first_order_transfer_map(
        self, energy: torch.Tensor, species: Species
    ) -> torch.Tensor:
        return drift_matrix(length=self.length, species=species, energy=energy)

    @cache_transfer_map
    def second_order_transfer_map(self, energy, species):
        zero = self.length.new_zeros(())

        T = base_ttensor(
            length=self.length,
            k1=zero,
            k2=self.k2,
            hx=zero,
            species=species,
            energy=energy,
        )

        # Fill the first-order transfer map into the second-order transfer map
        T[..., :, 6, :] = drift_matrix(
            length=self.length, species=species, energy=energy
        )

        # Apply misalignments and rotation to the entire second-order transfer map
        R_entry, R_exit = combined_rotation_misalignment_matrix(
            angle=self.tilt, misalignment=self.misalignment
        )
        T = torch.einsum(
            "...ij,...jkl,...kn,...lm->...inm", R_exit, T, R_entry, R_entry
        )

        return T

    def track(self, incoming: Beam) -> Beam:
        return (
            self._track_second_order(incoming)
            if self.tracking_method == "second_order"
            else self._track_first_order(incoming)
        )

    @property
    def is_skippable(self) -> bool:
        return self.tracking_method == "linear"

    @property
    def is_active(self) -> bool:
        return (self.k2 != 0.0).any().item()

    def merge(self, other: "Sextupole") -> "Sextupole | None":
        if not (
            self.tracking_method == other.tracking_method
            and self.k2.equal(other.k2)
            and self.misalignment.equal(other.misalignment)
            and self.tilt.equal(other.tilt)
        ):
            return None

        return self.__class__(
            length=self.length + other.length,
            k2=self.k2,
            misalignment=self.misalignment,
            tilt=self.tilt,
            tracking_method=self.tracking_method,
            name=merge_element_names(self.name, other.name),
            sanitize_name=False,
            metadata={**other.metadata, **self.metadata},
            dtype=self.length.dtype,
            device=self.length.device,
        )

    @property
    def is_splittable(self) -> bool:
        return True

    def split(
        self,
        resolution: torch.Tensor | float | None = None,
        num_splits: int | None = None,
    ) -> list[Element]:
        num_splits = self._compute_num_splits(resolution, num_splits)
        return [
            Sextupole(
                self.length / num_splits,
                self.k2,
                misalignment=self.misalignment,
                tilt=self.tilt,
                tracking_method=self.tracking_method,
                name=f"{self.name}_split_{i}",
                sanitize_name=False,
                metadata=self.metadata,
                dtype=self.length.dtype,
                device=self.length.device,
            )
            for i in range(num_splits)
        ]

    def plot(
        self, s: float, vector_idx: tuple | None = None, ax: plt.Axes | None = None
    ) -> plt.Axes:
        ax = ax or plt.subplot(111)

        plot_k2 = (
            self.k2[squash_index_for_unavailable_dims(vector_idx, self.k2.shape)]
            if len(self.k2.shape) > 0
            else self.k2
        )

        plot_s = (
            s[squash_index_for_unavailable_dims(vector_idx, s.shape)]
            if len(s.shape) > 0
            else s
        )
        plot_length = (
            self.length[squash_index_for_unavailable_dims(vector_idx, s.shape)]
            if len(self.length.shape) > 0
            else self.length
        )

        alpha = 1 if self.is_active else 0.2
        height = 0.8 * (plot_k2.sign() if self.is_active else 1)
        patch = Rectangle(
            (plot_s, 0), plot_length, height, color="tab:orange", alpha=alpha, zorder=2
        )
        ax.add_patch(patch)

    @property
    def defining_features(self) -> list[str]:
        return super().defining_features + ["length", "k2", "misalignment", "tilt"]
