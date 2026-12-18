import json
from typing import Any

import torch

import cheetah


def feature2nontorch(value: Any) -> Any:
    """
    If necessary, convert an the value of a feature of a `cheetah.Element` to a
    non-torch type that can be saved to LatticeJSON.

    :param value: Value of the feature that might be in some kind of PyTorch format,
        such as `torch.Tensor` or `torch.nn.Parameter`.
    :return: Value of the feature if it is not in a PyTorch format, otherwise the
        value converted to a non-PyTorch format.
    """
    return (
        value.tolist()
        if isinstance(value, (torch.Tensor, torch.nn.Parameter))
        else value
    )


def convert_element(
    element: "cheetah.Element", elements_dict: dict | None = None
) -> tuple[str, str, dict]:
    """
    Deconstruct an element into its name, class and parameters for saving to JSON. If a
    property of the element is another element, it is recursively converted and added to
    `elements_dict`.

    :param element: Cheetah element
    :param elements_dict: Optional dictionary to accumulate sub-elements.
    :return: Tuple of element name, element class, and element parameters.
    """
    if elements_dict is None:
        elements_dict = {}

    params: dict[str, Any] = {}
    for feature in element.defining_features:
        if feature == "name":
            continue

        value = getattr(element, feature)
        if isinstance(value, cheetah.Element):
            subelement_name, subelement_class, subelement_params = convert_element(
                value, elements_dict
            )
            elements_dict[subelement_name] = [subelement_class, subelement_params]
            params[feature] = subelement_name
        else:
            params[feature] = feature2nontorch(value)

    # Add `metadata` explicitly because it is not in `defining_features` (because it
    # does not affect the simulation itself)
    params["metadata"] = element.metadata

    return element.name, element.__class__.__name__, params


def convert_segment(segment: "cheetah.Segment") -> tuple[dict, dict]:
    """
    Deconstruct a segment into its name, a list of its elements and a dictionary of its
    element parameters for saving to JSON.

    :param segment: Cheetah segment.
    :return: Tuple of elments and lattices dictionaries found in segment, including the
        segment itself.
    """
    elements = {}
    lattices = {}

    cell = []

    for element in segment.elements:
        element_name = element.name
        if isinstance(element, cheetah.Segment):
            segment_elements, segment_lattices = convert_segment(element)

            elements.update(segment_elements)
            lattices.update(segment_lattices)
        else:
            _, element_class, element_params = convert_element(element, elements)

            elements[element_name] = [element_class, element_params]

        cell.append(element_name)

    lattices[segment.name] = cell

    return elements, lattices


def save_cheetah_model(
    segment: "cheetah.Segment",
    filename: str,
    title: str | None = None,
    info: str = "This is a placeholder lattice description",
) -> None:
    """
    Save a cheetah model to json file accoding to the lattice-json convention
    c.f. https://github.com/nobeam/latticejson

    :param segment: Cheetah `Segment` to save.
    :param filename: Name/path of the file to save the lattice to.
    :param title: Title of the lattice. If not provided, defaults to the name of the
        `Segment` object. If that also does not have a name, defaults to "Unnamed
        Lattice".
    :param info: Information about the lattice. Defaults to "This is a placeholder
        lattice description".
    """
    if title is None:
        title = segment.name if segment.name is not None else "Unnamed Lattice"

    metadata: dict[str, Any] = {
        "version": "cheetah-0.8",
        "title": title,
        "info": info,
        "root": segment.name if segment.name is not None else "cell",
    }

    lattice_dict = metadata.copy()

    elements, lattices = convert_segment(segment)
    lattice_dict["elements"] = elements
    lattice_dict["lattices"] = lattices

    with open(filename, "w") as f:
        s = json.dumps(lattice_dict, cls=CompactJSONEncoder, indent=4)
        f.write(s)


class CompactJSONEncoder(json.JSONEncoder):
    """
    A JSON Encoder which only indents the first two levels.

    Taken from https://github.com/nobeam/latticejson/blob/main/latticejson/format.py
    """

    def encode(self, o: Any, level: int = 0) -> str:
        indent = self.indent if isinstance(self.indent, int) else 4
        if isinstance(o, dict) and level < 2:
            items_indent = (level + 1) * indent * " "
            items_string = ",\n".join(
                f"{items_indent}{json.dumps(key)}: {self.encode(value, level=level + 1)}"  # noqa: E501
                for key, value in o.items()
            )
            dict_indent = level * indent * " "
            newline = "\n" if level == 0 else ""
            return f"{{\n{items_string}\n{dict_indent}}}{newline}"
        else:
            return json.dumps(o)


def nontorch2feature(
    value: Any, device: torch.device | None = None, dtype: torch.dtype | None = None
) -> Any:
    """
    Convert a value like a `float`, `int`, etc. to a `torch.Tensor` if necessary. Values
    of type `str` and `bool` are not converted, because all currently existing
    `cheetah.Element` subclasses expect these values to not be of type `torch.Tensor`.
    (`dict` values are used for the free-form `metadata` field.)

    :param value: Value to convert to a `torch.Tensor` if necessary.
    :param device: Device to place the lattice elements on.
    :param dtype: Data type to use for the lattice elements.
    :return: Value converted to a `torch.Tensor` if necessary.
    """
    return (
        value
        if value is None
        or isinstance(value, (str, bool, int))
        or isinstance(value, dict)
        or isinstance(value, (tuple, list))
        and all(isinstance(v, (str, bool, int)) for v in value)
        else torch.tensor(value, device=device, dtype=dtype)
    )


def parse_element(
    name: str,
    lattice_dict: dict,
    sanitize_name: bool | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> "cheetah.Element":
    """
    Parse an `Element` named `name` from a `lattice_dict`.

    :param name: Name of the `Element` to parse.
    :param lattice_dict: Dictionary containing the lattice information.
    :param sanitize_name: Whether to sanitise the name to be a valid Python variable
        name. This is needed if you want to use the `segment.element_name` syntax to
        access the element in a segment. If `None` (default), a warning is raised for
        invalid names. Set to `True` to sanitise, or `False` to silence the warning.
    :param device: Device to place the lattice elements on.
    :param dtype: Data type to use for the lattice elements.
    """
    class_name, params = lattice_dict["elements"][name]
    element_class = getattr(cheetah, class_name, None)
    if not isinstance(element_class, type) or not issubclass(
        element_class, cheetah.Element
    ):
        raise ValueError(f"Unknown LatticeJSON element type '{class_name}'.")

    converted_params = {
        key: (
            parse_element(value, lattice_dict, sanitize_name, device, dtype)
            if isinstance(value, str) and value in lattice_dict["elements"]
            else nontorch2feature(value, device, dtype)
        )
        for key, value in params.items()
    }

    return element_class(name=name, sanitize_name=sanitize_name, **converted_params)


def parse_segment(
    name: str,
    lattice_dict: dict,
    sanitize_names: bool | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> "cheetah.Segment":
    """
    Parse a `Segment` named `name` from a `lattice_dict`.

    :param name: Name of the `Segment` to parse.
    :param lattice_dict: Dictionary containing the lattice information.
    :param sanitize_names: Whether to sanitise the names of the elements to be valid
        Python variable names. This is needed if you want to use the
        `segment.element_name` syntax to access the element in a segment. If `None`
        (default), a warning is raised for invalid names. Set to `True` to sanitise or
        `False` to silence the warning.
    :param device: Device to place the lattice elements on.
    :param dtype: Data type to use for the lattice elements.
    """
    elements = []
    for element_name in lattice_dict["lattices"][name]:
        # Construct new element
        if element_name in lattice_dict["lattices"]:
            new_element = parse_segment(
                element_name, lattice_dict, sanitize_names, device=device, dtype=dtype
            )
        else:
            new_element = parse_element(
                element_name, lattice_dict, sanitize_names, device=device, dtype=dtype
            )

        # Append the element to the list of elements
        elements.append(new_element)

    return cheetah.Segment(elements=elements, name=name, sanitize_name=sanitize_names)


def load_cheetah_model(
    filename: str,
    sanitize_names: bool | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> "cheetah.Segment":
    """
    Load a Cheetah model from a JSON file.

    :param filename: Name/path of the file to load the lattice from.
    :param sanitize_names: Whether to sanitise the names of the elements to be valid
        Python variable names. This is needed if you want to use the
        `segment.element_name` syntax to access the element in a segment. If `None`
        (default), a warning is raised for invalid names. Set to `True` to sanitise or
        `False` to silence the warning.
    :param device: Device to place the lattice elements on.
    :param dtype: Data type to use for the lattice elements.
    :return: Loaded Cheetah `Segment`.
    """
    dtype = dtype if dtype is not None else torch.get_default_dtype()

    with open(filename, "r") as f:
        lattice_dict = json.load(f)

    root_name = lattice_dict["root"]

    return parse_segment(root_name, lattice_dict, sanitize_names, device, dtype)
