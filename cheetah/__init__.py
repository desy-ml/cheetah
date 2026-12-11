from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("cheetah-accelerator")
except PackageNotFoundError:
    __version__ = "unknown"

from . import converters  # noqa: F401
from .accelerator import (  # noqa: F401
    BAM,
    BCM,
    BPM,
    Aperture,
    Cavity,
    CombinedCorrector,
    CustomTransferMap,
    Dipole,
    Drift,
    Element,
    HorizontalCorrector,
    Marker,
    Patch,
    Quadrupole,
    RBend,
    Screen,
    Segment,
    Sextupole,
    Solenoid,
    SpaceChargeKick,
    TransverseDeflectingCavity,
    Undulator,
    VerticalCorrector,
)
from .particles import Beam, ParameterBeam, ParticleBeam, Species  # noqa: F401
from .utils import (  # noqa: F401
    DefaultParameterWarning,
    DirtyNameWarning,
    NoBeamPropertiesInLatticeWarning,
    NotUnderstoodPropertyWarning,
    PhysicsWarning,
    UnknownElementWarning,
    VisualizationWarning,
)
