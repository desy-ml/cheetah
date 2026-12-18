from typing import Literal

import torch

from cheetah.accelerator.dipole import Dipole
from cheetah.utils import UniqueNameGenerator

generate_unique_name = UniqueNameGenerator(prefix="unnamed_element")


class RBend(Dipole):
    """
    Rectangular bending magnet.

    :param length: Length in meters.
    :param angle: Deflection angle in rad.
    :param k1: Focussing strength in 1/m^-2.
    :param rbend_e1: The angle of inclination of the entrance face in rad.
    :param rbend_e2: The angle of inclination of the exit face in rad.
    :param gap: The magnet gap in meters. Note that in MAD and ELEGANT: HGAP = gap/2.
    :param gap_exit: The magnet gap at the exit in meters. Note that in MAD and
        ELEGANT: HGAP = gap/2. Only set if different from `gap`. Only used with
        `"drift_kick_drift"` tracking method.
    :param fringe_integral: Fringe field integral (of the enterance face).
    :param fringe_integral_exit: Fringe field integral of the exit face. Only set if
        different from `fringe_integral`. Only used with `"drift_kick_drift"` tracking
        method.
    :param fringe_at: Where to apply the fringe fields for `"drift_kick_drift"`
        tracking. The available options are:
        - "neither": Do not apply fringe fields.
        - "entrance": Apply fringe fields at the entrance end.
        - "exit": Apply fringe fields at the exit end.
        - "both": Apply fringe fields at both ends.
    :param fringe_type: Type of fringe field for `"drift_kick_drift"` tracking.
        Currently only supports `"linear_edge"`.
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

    def __init__(
        self,
        length: torch.Tensor,
        angle: torch.Tensor | None = None,
        k1: torch.Tensor | None = None,
        rbend_e1: torch.Tensor | None = None,
        rbend_e2: torch.Tensor | None = None,
        tilt: torch.Tensor | None = None,
        gap: torch.Tensor | None = None,
        gap_exit: torch.Tensor | None = None,
        fringe_integral: torch.Tensor | None = None,
        fringe_integral_exit: torch.Tensor | None = None,
        fringe_at: Literal["neither", "entrance", "exit", "both"] = "both",
        fringe_type: Literal["linear_edge"] = "linear_edge",
        tracking_method: Literal[
            "linear", "second_order", "drift_kick_drift"
        ] = "linear",
        name: str | None = None,
        sanitize_name: bool | None = None,
        metadata: dict | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}

        # Set default values needed for conversion from RBend to Dipole
        angle = angle if angle is not None else torch.tensor(0.0, **factory_kwargs)
        rbend_e1 = (
            rbend_e1 if rbend_e1 is not None else torch.tensor(0.0, **factory_kwargs)
        )
        rbend_e2 = (
            rbend_e2 if rbend_e2 is not None else torch.tensor(0.0, **factory_kwargs)
        )

        super().__init__(
            length=length,
            angle=angle,
            k1=k1,
            dipole_e1=rbend_e1 + angle / 2,
            dipole_e2=rbend_e2 + angle / 2,
            tilt=tilt,
            gap=gap,
            gap_exit=gap_exit,
            fringe_integral=fringe_integral,
            fringe_integral_exit=fringe_integral_exit,
            fringe_at=fringe_at,
            fringe_type=fringe_type,
            tracking_method=tracking_method,
            name=name,
            sanitize_name=sanitize_name,
            metadata=metadata,
            **factory_kwargs,
        )

    @property
    def rbend_e1(self) -> torch.Tensor:
        return self.dipole_e1 - self.angle / 2

    @rbend_e1.setter
    def rbend_e1(self, value: torch.Tensor) -> None:
        self.dipole_e1 = value + self.angle / 2

    @property
    def rbend_e2(self) -> torch.Tensor:
        return self.dipole_e2 - self.angle / 2

    @rbend_e2.setter
    def rbend_e2(self, value: torch.Tensor) -> None:
        self.dipole_e2 = value + self.angle / 2

    @property
    def defining_features(self) -> list[str]:
        dipole_features = super().defining_features
        dipole_features.remove("dipole_e1")
        dipole_features.remove("dipole_e2")
        return dipole_features + ["rbend_e1", "rbend_e2"]
