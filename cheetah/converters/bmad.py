import os
import warnings
from pathlib import Path

import torch

import cheetah
from cheetah.converters.utils import fortran_namelist
from cheetah.utils import PhysicsWarning, UnknownElementWarning


def convert_element(
    name: str,
    context: dict,
    superimpositions: dict[str, list[str]],
    sanitize_name: bool | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> "cheetah.Element":
    """
    Convert a parsed Bmad element dict to a Cheetah `Element`.

    :param name: Name of the (top-level) element to convert.
    :param context: Context dictionary parsed from Bmad lattice file(s).
    :param superimpositions: Mapping of base element names to lists of superimposed
        element names.
    :param sanitize_name: Whether to sanitise the name to be a valid Python variable
        name. If `None` (default), a warning is raised for invalid names. Set to `True`
        to sanitise, or `False` to silence the warning.
    :param device: Device to put the element on. If `None`, the current default device
        of PyTorch is used.
    :param dtype: Data type to use for the element. If `None`, the current default dtype
        of PyTorch is used.
    :return: Converted Cheetah `Element`. If you are calling this function yourself
        as a user of Cheetah, this is most likely a `Segment`.
    """
    factory_kwargs = {
        "device": device or torch.get_default_device(),
        "dtype": dtype or torch.get_default_dtype(),
    }

    bmad_parsed = context[name]
    metadata = (
        {k: bmad_parsed[k] for k in ["alias", "type"] if k in bmad_parsed}
        if isinstance(bmad_parsed, dict)
        else {}
    )

    shared_properties = ["element_type", "alias", "type", "ref", "superimpose"]

    if isinstance(bmad_parsed, list):
        elements = []
        for element_name in bmad_parsed:
            converted = convert_element(
                element_name,
                context,
                superimpositions=superimpositions,
                sanitize_name=sanitize_name,
                device=device,
                dtype=dtype,
            )

            if element_name in superimpositions:
                elements.extend(
                    apply_superimpositions(
                        base_element=converted,
                        element_name=element_name,
                        context=context,
                        superimpositions=superimpositions,
                        sanitize_name=sanitize_name,
                        device=device,
                        dtype=dtype,
                    )
                )
            else:
                elements.append(converted)

        return cheetah.Segment(
            elements=elements, name=name, sanitize_name=sanitize_name
        )
    elif isinstance(bmad_parsed, dict) and "element_type" in bmad_parsed:
        if bmad_parsed["element_type"] == "marker":
            fortran_namelist.validate_understood_properties(
                shared_properties, bmad_parsed
            )
            return cheetah.Marker(
                name=name,
                sanitize_name=sanitize_name,
                metadata=metadata,
                **factory_kwargs,
            )
        elif bmad_parsed["element_type"] == "monitor":
            fortran_namelist.validate_understood_properties(
                shared_properties + ["l"], bmad_parsed
            )
            if "l" in bmad_parsed:
                return cheetah.Drift(
                    length=torch.tensor(bmad_parsed["l"], **factory_kwargs),
                    name=name,
                    sanitize_name=sanitize_name,
                    metadata=metadata,
                    **factory_kwargs,
                )
            else:
                return cheetah.Marker(
                    name=name,
                    sanitize_name=sanitize_name,
                    metadata=metadata,
                    **factory_kwargs,
                )
        elif bmad_parsed["element_type"] == "instrument":
            fortran_namelist.validate_understood_properties(
                shared_properties + ["l"], bmad_parsed
            )
            if "l" in bmad_parsed:
                return cheetah.Drift(
                    length=torch.tensor(bmad_parsed["l"], **factory_kwargs),
                    name=name,
                    sanitize_name=sanitize_name,
                    metadata=metadata,
                    **factory_kwargs,
                )
            else:
                return cheetah.Marker(
                    name=name,
                    sanitize_name=sanitize_name,
                    metadata=metadata,
                    **factory_kwargs,
                )
        elif bmad_parsed["element_type"] == "pipe":
            fortran_namelist.validate_understood_properties(
                shared_properties + ["l", "descrip"], bmad_parsed
            )
            return cheetah.Drift(
                length=torch.tensor(bmad_parsed["l"], **factory_kwargs),
                name=name,
                sanitize_name=sanitize_name,
                metadata=metadata,
                **factory_kwargs,
            )
        elif bmad_parsed["element_type"] == "drift":
            fortran_namelist.validate_understood_properties(
                shared_properties + ["l", "descrip"], bmad_parsed
            )
            return cheetah.Drift(
                length=torch.tensor(bmad_parsed["l"], **factory_kwargs),
                name=name,
                sanitize_name=sanitize_name,
                metadata=metadata,
                **factory_kwargs,
            )
        elif bmad_parsed["element_type"] == "hkicker":
            fortran_namelist.validate_understood_properties(
                shared_properties + ["l", "kick"], bmad_parsed
            )
            return cheetah.HorizontalCorrector(
                length=torch.tensor(bmad_parsed.get("l", 0.0), **factory_kwargs),
                angle=torch.tensor(bmad_parsed.get("kick", 0.0), **factory_kwargs),
                name=name,
                sanitize_name=sanitize_name,
                metadata=metadata,
                **factory_kwargs,
            )
        elif bmad_parsed["element_type"] == "vkicker":
            fortran_namelist.validate_understood_properties(
                shared_properties + ["l", "kick"], bmad_parsed
            )
            return cheetah.VerticalCorrector(
                length=torch.tensor(bmad_parsed.get("l", 0.0), **factory_kwargs),
                angle=torch.tensor(bmad_parsed.get("kick", 0.0), **factory_kwargs),
                name=name,
                sanitize_name=sanitize_name,
                metadata=metadata,
                **factory_kwargs,
            )
        elif bmad_parsed["element_type"] == "sbend":
            fortran_namelist.validate_understood_properties(
                shared_properties
                + ["hgap", "l", "angle", "e1", "e2", "fint", "fintx", "ref_tilt"],
                bmad_parsed,
            )
            return cheetah.Dipole(
                length=torch.tensor(bmad_parsed["l"], **factory_kwargs),
                gap=torch.tensor(2 * bmad_parsed.get("hgap", 0.0), **factory_kwargs),
                angle=torch.tensor(bmad_parsed.get("angle", 0.0), **factory_kwargs),
                dipole_e1=torch.tensor(bmad_parsed.get("e1", 0.0), **factory_kwargs),
                dipole_e2=torch.tensor(bmad_parsed.get("e2", 0.0), **factory_kwargs),
                tilt=torch.tensor(bmad_parsed.get("ref_tilt", 0.0), **factory_kwargs),
                fringe_integral=torch.tensor(
                    bmad_parsed.get("fint", 0.0), **factory_kwargs
                ),
                fringe_integral_exit=(
                    torch.tensor(bmad_parsed["fintx"], **factory_kwargs)
                    if "fintx" in bmad_parsed
                    else None
                ),
                name=name,
                sanitize_name=sanitize_name,
                metadata=metadata,
                **factory_kwargs,
            )
        elif bmad_parsed["element_type"] == "quadrupole":
            fortran_namelist.validate_understood_properties(
                shared_properties + ["l", "k1", "tilt"], bmad_parsed
            )
            return cheetah.Quadrupole(
                length=torch.tensor(bmad_parsed["l"], **factory_kwargs),
                k1=torch.tensor(bmad_parsed["k1"], **factory_kwargs),
                tilt=torch.tensor(bmad_parsed.get("tilt", 0.0), **factory_kwargs),
                name=name,
                sanitize_name=sanitize_name,
                metadata=metadata,
                **factory_kwargs,
            )
        elif bmad_parsed["element_type"] == "sextupole":
            fortran_namelist.validate_understood_properties(
                shared_properties + ["l", "k2", "tilt"], bmad_parsed
            )
            return cheetah.Sextupole(
                length=torch.tensor(bmad_parsed["l"], **factory_kwargs),
                k2=torch.tensor(bmad_parsed["k2"], **factory_kwargs),
                tilt=torch.tensor(bmad_parsed.get("tilt", 0.0), **factory_kwargs),
                name=name,
                sanitize_name=sanitize_name,
                metadata=metadata,
                **factory_kwargs,
            )
        elif bmad_parsed["element_type"] == "solenoid":
            fortran_namelist.validate_understood_properties(
                shared_properties + ["l", "ks"], bmad_parsed
            )
            return cheetah.Solenoid(
                length=torch.tensor(bmad_parsed["l"], **factory_kwargs),
                k=torch.tensor(bmad_parsed["ks"], **factory_kwargs),
                name=name,
                sanitize_name=sanitize_name,
                metadata=metadata,
                **factory_kwargs,
            )
        elif bmad_parsed["element_type"] == "multipole":
            supported = shared_properties + ["l", "k1l", "t1"]
            unsupported = set(bmad_parsed) - set(supported)
            if unsupported or bmad_parsed.get("l", 0.0) != 0.0:
                raise ValueError(
                    f"Only thin k1l/t1 Bmad multipoles are supported: {name}; "
                    f"unsupported properties: {sorted(unsupported)}; "
                    f"length: {bmad_parsed.get('l', 0.0)}"
                )
            tilt = bmad_parsed.get("t1", 0.0)
            if tilt is True:
                tilt = torch.pi / 4.0
            return cheetah.Multipole(
                length=torch.tensor(0.0, **factory_kwargs),
                polynom_b=torch.tensor(
                    [0.0, bmad_parsed.get("k1l", 0.0)], **factory_kwargs
                ),
                tilt=torch.tensor(tilt, **factory_kwargs),
                name=name,
                sanitize_name=sanitize_name,
                metadata=metadata,
                **factory_kwargs,
            )
        elif bmad_parsed["element_type"] == "lcavity":
            fortran_namelist.validate_understood_properties(
                shared_properties + ["l", "rf_frequency", "voltage", "phi0"],
                bmad_parsed,
            )
            return cheetah.Cavity(
                length=torch.tensor(bmad_parsed["l"], **factory_kwargs),
                voltage=torch.tensor(bmad_parsed.get("voltage", 0.0), **factory_kwargs),
                phase=-(
                    torch.tensor(bmad_parsed.get("phi0", 0.0), **factory_kwargs)
                    * 2
                    * torch.pi
                ).rad2deg(),
                frequency=torch.tensor(bmad_parsed["rf_frequency"], **factory_kwargs),
                cavity_type=bmad_parsed["cavity_type"],
                name=name,
                sanitize_name=sanitize_name,
                metadata=metadata,
                **factory_kwargs,
            )
        elif bmad_parsed["element_type"] == "crab_cavity":
            fortran_namelist.validate_understood_properties(
                shared_properties + ["l", "rf_frequency", "voltage", "phi0"],
                bmad_parsed,
            )
            return cheetah.TransverseDeflectingCavity(
                length=torch.tensor(bmad_parsed["l"], **factory_kwargs),
                voltage=torch.tensor(bmad_parsed.get("voltage", 0.0), **factory_kwargs),
                phase=-(torch.tensor(bmad_parsed.get("phi0", 0.0), **factory_kwargs)),
                frequency=torch.tensor(bmad_parsed["rf_frequency"], **factory_kwargs),
                name=name,
                sanitize_name=sanitize_name,
                metadata=metadata,
                **factory_kwargs,
            )
        elif bmad_parsed["element_type"] == "rcollimator":
            fortran_namelist.validate_understood_properties(
                shared_properties + ["l", "x_limit", "y_limit"],
                bmad_parsed,
            )
            return cheetah.Segment(
                elements=[
                    cheetah.Drift(
                        length=torch.tensor(
                            bmad_parsed.get("l", 0.0), **factory_kwargs
                        ),
                        name=name + "_drift",
                        sanitize_name=sanitize_name,
                        **factory_kwargs,
                    ),
                    cheetah.Aperture(
                        x_max=torch.tensor(
                            bmad_parsed.get("x_limit", torch.inf), **factory_kwargs
                        ),
                        y_max=torch.tensor(
                            bmad_parsed.get("y_limit", torch.inf), **factory_kwargs
                        ),
                        shape="rectangular",
                        name=name + "_aperture",
                        sanitize_name=sanitize_name,
                        **factory_kwargs,
                    ),
                ],
                name=name,
                sanitize_name=sanitize_name,
                metadata=metadata,
            )
        elif bmad_parsed["element_type"] == "ecollimator":
            fortran_namelist.validate_understood_properties(
                shared_properties + ["l", "x_limit", "y_limit"],
                bmad_parsed,
            )
            return cheetah.Segment(
                elements=[
                    cheetah.Drift(
                        length=torch.tensor(
                            bmad_parsed.get("l", 0.0), **factory_kwargs
                        ),
                        name=name + "_drift",
                        sanitize_name=sanitize_name,
                        **factory_kwargs,
                    ),
                    cheetah.Aperture(
                        x_max=torch.tensor(
                            bmad_parsed.get("x_limit", torch.inf), **factory_kwargs
                        ),
                        y_max=torch.tensor(
                            bmad_parsed.get("y_limit", torch.inf), **factory_kwargs
                        ),
                        shape="elliptical",
                        name=name + "_aperture",
                        sanitize_name=sanitize_name,
                        **factory_kwargs,
                    ),
                ],
                name=name,
                sanitize_name=sanitize_name,
                metadata=metadata,
            )
        elif bmad_parsed["element_type"] == "wiggler":
            fortran_namelist.validate_understood_properties(
                shared_properties + ["l", "l_period"], bmad_parsed
            )

            # TODO: Map the magnetic strength `b_max of Bmad to the undulator
            # coefficient `kx`.
            return cheetah.Undulator(
                length=torch.tensor(bmad_parsed["l"], **factory_kwargs),
                period=torch.tensor(bmad_parsed["l_period"], **factory_kwargs),
                name=name,
                sanitize_name=sanitize_name,
                metadata=metadata,
                **factory_kwargs,
            )
        elif bmad_parsed["element_type"] == "patch":
            fortran_namelist.validate_understood_properties(
                shared_properties
                + [
                    "x_offset",
                    "y_offset",
                    "z_offset",
                    "x_pitch",
                    "y_pitch",
                    "tilt",
                    "t_offset",
                    "e_tot_offset",
                ],
                bmad_parsed,
            )
            return cheetah.Patch(
                position_offset=torch.tensor(
                    [
                        bmad_parsed.get("x_offset", 0.0),
                        bmad_parsed.get("y_offset", 0.0),
                        bmad_parsed.get("z_offset", 0.0),
                    ],
                    **factory_kwargs,
                ),
                pitch=torch.tensor(
                    [bmad_parsed.get("x_pitch", 0.0), bmad_parsed.get("y_pitch", 0.0)],
                    **factory_kwargs,
                ),
                tilt=torch.tensor(bmad_parsed.get("tilt", 0.0), **factory_kwargs),
                time_offset=torch.tensor(
                    bmad_parsed.get("t_offset", 0.0), **factory_kwargs
                ),
                energy_offset=torch.tensor(
                    bmad_parsed.get("e_tot_offset", 0.0), **factory_kwargs
                ),
                name=name,
                sanitize_name=sanitize_name,
                metadata=metadata,
                **factory_kwargs,
            )
        else:
            warnings.warn(
                f"Element {name} of type {bmad_parsed['element_type']} cannot be"
                " converted correctly. Using drift section instead.",
                category=UnknownElementWarning,
                stacklevel=2,
            )
            return cheetah.Drift(
                length=torch.tensor(bmad_parsed.get("l", 0.0), **factory_kwargs),
                name=name,
                sanitize_name=sanitize_name,
                metadata=metadata,
                **factory_kwargs,
            )
    else:
        raise ValueError(f"Unknown Bmad element type for {name = }")  # noqa: E202, E251


def apply_superimpositions(
    base_element: "cheetah.Element",
    element_name: str,
    context: dict,
    superimpositions: dict[str, list[str]],
    sanitize_name: bool | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> list["cheetah.Element"]:
    """
    Inline zero-length superimposed elements into a base element by splitting it.

    :param base_element: Converted base element to superimpose on.
    :param element_name: Name of the base element.
    :param context: Context dictionary parsed from Bmad lattice file(s).
    :param superimpositions: Mapping of base element names to lists of superimposed
        element names.
    :param sanitize_name: Whether to sanitise element names.
    :param device: Device to put elements on.
    :param dtype: Data type to use for elements.
    :return: List of elements with superimpositions inlined, or `[base_element]` if
        superimposition fails.
    """
    try:
        base_element_halves = base_element.split(base_element.length / 2.0)
        assert (
            len(base_element_halves) == 2
        ), "Base element could not be split into two halves."
    except (AssertionError, AttributeError) as error:
        names_str = ", ".join(superimpositions[element_name])
        warnings.warn(
            f"Could not superimpose {names_str} on {element_name}. "
            f"Keeping only the base element. Reason: {error}",
            category=PhysicsWarning,
            stacklevel=2,
        )
        return [base_element]

    superimposed_elements = [
        convert_element(
            superimposed_name,
            context,
            superimpositions=superimpositions,
            sanitize_name=sanitize_name,
            device=device,
            dtype=dtype,
        )
        for superimposed_name in superimpositions[element_name]
    ]

    valid_superimposed_elements = []
    for element in superimposed_elements:
        if (element.length == 0.0).all():
            valid_superimposed_elements.append(element)
        else:
            warnings.warn(
                f"Could not superimpose {element.name} on {element_name}. "
                "Superimposed element must have zero length.",
                category=PhysicsWarning,
                stacklevel=2,
            )

    if valid_superimposed_elements:
        return [
            base_element_halves[0],
            *valid_superimposed_elements,
            base_element_halves[1],
        ]

    return [base_element]


def collect_superimpositions(context: dict) -> dict[str, list[str]]:
    """
    Map base element names to lists of their superimposed element names from context.

    :param context: Context dictionary parsed from Bmad lattice file(s).
    :return: Mapping of base element names to lists of superimposed element names.
    """
    superimpositions = {}
    for variable_name, variable_definition in context.items():
        if isinstance(variable_definition, dict):  # Is an element definition
            if "superimpose" in variable_definition:
                superimpose_flag = variable_definition["superimpose"]
                if isinstance(superimpose_flag, str):
                    superimpose_flag = superimpose_flag.lower() in {"t", "true", "1"}

                if superimpose_flag:
                    assert (
                        "ref" in variable_definition
                    ), f"Superimposed element {variable_name} is missing ref property."
                    ref_name = variable_definition["ref"]
                    if ref_name in context:
                        assert isinstance(context[ref_name], dict), (
                            f"Ref {ref_name} of superimposed element {variable_name} is"
                            " not an element."
                        )
                        superimpositions.setdefault(ref_name, []).append(variable_name)

    return superimpositions


def convert_lattice(
    bmad_lattice_file_path: Path,
    environment_variables: dict | None = None,
    sanitize_names: bool | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> "cheetah.Element":
    """
    Convert a Bmad lattice file to a Cheetah `Segment`.

    NOTE: This function was designed at the example of the LCLS lattice. While this
        lattice is extensive, this function might not properly convert all features of
        a Bmad lattice. If you find that this function does not work for your lattice,
        please open an issue on GitHub.

    :param bmad_lattice_file_path: Path to the Bmad lattice file.
    :param environment_variables: Dictionary of environment variables to use when
        parsing the lattice file.
    :param sanitize_names: Whether to sanitise the names of the elements to be valid
        Python variable names. This is needed if you want to use the
        `segment.element_name` syntax to access the element in a segment. If `None`
        (default), a warning is raised for invalid names. Set to `True` to sanitise,
        or `False` to silence the warning.
    :param device: Device to use for the lattice. If `None`, the current default device
        of PyTorch is used.
    :param dtype: Data type to use for the lattice. If `None`, the current default dtype
        of PyTorch is used.
    :return: Cheetah `Segment` representing the Bmad lattice.
    """
    # If provided, set environment variables
    if environment_variables is not None:
        for key, value in environment_variables.items():
            os.environ[key] = value

    # Replace environment variables in the lattice file path
    resolved_lattice_file_path = Path(
        *[
            os.environ[part[1:]] if part.startswith("$") else part
            for part in bmad_lattice_file_path.parts
        ]
    )

    # Read and clean the lattice file(s)
    lines = fortran_namelist.read_clean_lines(resolved_lattice_file_path)

    # Merge multi-line statements
    merged_lines = fortran_namelist.merge_delimiter_continued_lines(
        lines, delimiter="&", remove_delimiter=True
    )
    merged_lines = fortran_namelist.merge_delimiter_continued_lines(
        merged_lines, delimiter=",", remove_delimiter=False
    )
    merged_lines = fortran_namelist.merge_delimiter_continued_lines(
        merged_lines, delimiter="{", remove_delimiter=False
    )
    assert len(merged_lines) <= len(
        lines
    ), "Merging lines should never produce more lines than there were before."

    # Parse the lattice file(s), i.e. basically execute them
    context = fortran_namelist.parse_lines(merged_lines)

    superimpositions = collect_superimpositions(context)

    # Convert the parsed lattice info to Cheetah elements
    return convert_element(
        name=context["__use__"],
        context=context,
        sanitize_name=sanitize_names,
        superimpositions=superimpositions,
        device=device,
        dtype=dtype,
    )
