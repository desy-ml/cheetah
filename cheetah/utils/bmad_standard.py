import torch


def lab_to_element_coordinates(
    x_offset: torch.Tensor,
    y_offset: torch.Tensor,
    tilt: torch.Tensor,
    x: torch.Tensor,
    px: torch.Tensor,
    y: torch.Tensor,
    py: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Transforms particle coordinates from lab to element frame.

    :param x_offset: Element horizontal offset [m].
    :param y_offset: Element vertical offset [m].
    :param tilt: Tilt angle [rad].
    :param x: Horizontal coordinate in lab frame [m].
    :param px: Horizontal momentum in lab frame.
    :param y: Vertical coordinate in lab frame [m].
    :param py: Vertical momentum in lab frame.
    :return: Transformed coordinates (x, px, y, py) in element frame.
    """
    sin_tilt = tilt.sin().unsqueeze(-1)
    cos_tilt = tilt.cos().unsqueeze(-1)
    x_shifted = x - x_offset.unsqueeze(-1)
    y_shifted = y - y_offset.unsqueeze(-1)

    x_element = x_shifted * cos_tilt + y_shifted * sin_tilt
    y_element = -x_shifted * sin_tilt + y_shifted * cos_tilt
    px_element = px * cos_tilt + py * sin_tilt
    py_element = -px * sin_tilt + py * cos_tilt

    return x_element, px_element, y_element, py_element


def element_to_lab_coordinates(
    x_offset: torch.Tensor,
    y_offset: torch.Tensor,
    tilt: torch.Tensor,
    x: torch.Tensor,
    px: torch.Tensor,
    y: torch.Tensor,
    py: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Transforms particle coordinates from element to lab frame.

    :param x_offset: Element horizontal offset [m].
    :param y_offset: Element vertical offset [m].
    :param tilt: Tilt angle [rad].
    :param x: Horizontal coordinate in element frame [m].
    :param px: Horizontal momentum in element frame.
    :param y: Vertical coordinate in element frame [m].
    :param py: Vertical momentum in element frame.
    :return: Transformed coordinates (x, px, y, py) in lab frame.
    """
    sin_tilt = tilt.sin().unsqueeze(-1)
    cos_tilt = tilt.cos().unsqueeze(-1)

    x_lab = x * cos_tilt - y * sin_tilt + x_offset.unsqueeze(-1)
    y_lab = x * sin_tilt + y * cos_tilt + y_offset.unsqueeze(-1)
    px_lab = px * cos_tilt - py * sin_tilt
    py_lab = px * sin_tilt + py * cos_tilt

    return x_lab, px_lab, y_lab, py_lab


def longitudinal_kinematics(
    delta: torch.Tensor,
    energy0: torch.Tensor,
    mc2: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes normalised momentum, particle beta, and low-energy path-length factor
    directly from Cheetah's energy deviation `delta`.

    :param delta: Relative energy deviation delta = (E - E0) / (p0 c).
    :param energy0: Reference particle energy [eV].
    :param mc2: Particle rest mass energy [eV].
    :return: Tuple `(p_norm, beta, dz_low_factor)` where
        `dz_low = length * dz_low_factor`.
    """
    energy0 = energy0.unsqueeze(-1)
    p0c = (energy0.square() - mc2.square()).sqrt()

    delta_p0c = delta * p0c
    energy = energy0 + delta_p0c
    pc = (energy.square() - mc2.square()).sqrt()
    beta = pc / energy
    p_norm = pc / p0c
    dz_low_factor = sqrt1pm1(
        (mc2.square() * delta_p0c * (2.0 * energy0 + delta_p0c))
        / (p0c * energy).square()
    )

    return p_norm, beta, dz_low_factor


def quadrupole_coefficients(
    k1: torch.Tensor,
    length: torch.Tensor,
    p_norm: torch.Tensor,
) -> tuple[list[list[torch.Tensor]], list[torch.Tensor]]:
    """
    Returns 2x2 transfer matrix elements and geometric path length coefficients.

    :param k1: Chromatic quadrupole strength [1/m^2] (k1 > 0 ==> defocusing).
    :param length: Quadrupole segment length [m].
    :param p_norm: Normalized momentum P/P0.
    :return: Tuple of transfer matrix and path length coefficients:
        [[a11, a12], [a21, a22]]: 2x2 transfer matrix.
        [c1, c2, c3]: Coefficients such that dz = c1 * u^2 + c2 * u * pu + c3 * pu^2.
    """
    length = length.unsqueeze(-1)

    # The sign of k1 is flipped compared to track_methods by convention
    k = (torch.complex(-k1, torch.zeros_like(k1))).sqrt()
    c = (k * length).cos().real
    s = ((k * length / torch.pi).sinc() * length).real

    a11 = c
    a12 = s / p_norm
    a21 = k1 * s * p_norm
    a22 = c

    cs = c * s
    c1 = k1 * (length - cs) / 4.0
    c2 = -k1 * s.square() / (2.0 * p_norm)
    c3 = -(length + cs) / (4.0 * p_norm.square())

    return [[a11, a12], [a21, a22]], [c1, c2, c3]


def sqrt1pm1(x: torch.Tensor) -> torch.Tensor:
    """
    Calculates `sqrt(1 + x) - 1` to machine precision.

    Uses the rationalized form `x / (sqrt(1 + x) + 1)` to prevent catastrophic
    cancellation when `|x| << 1`.

    :param x: Input tensor.
    :return: Evaluated `sqrt(1 + x) - 1`.
    """
    return x / ((1.0 + x).sqrt() + 1.0)


def track_drift(
    length: torch.Tensor,
    x: torch.Tensor,
    px: torch.Tensor,
    y: torch.Tensor,
    py: torch.Tensor,
    tau: torch.Tensor,
    delta: torch.Tensor,
    energy0: torch.Tensor,
    mc2: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact drift tracking in Cheetah canonical coordinates.

    :param length: Drift length [m].
    :param x: Horizontal position [m].
    :param px: Normalized horizontal momentum.
    :param y: Vertical position [m].
    :param py: Normalized vertical momentum.
    :param tau: Longitudinal time-like position tau = -c * dt [m].
    :param delta: Relative energy deviation delta = (E - E0) / (p0 c).
    :param energy0: Reference particle energy [eV].
    :param mc2: Particle rest mass energy [eV].
    :return: Updated coordinates (x, y, tau) [m].
    """
    length = length.unsqueeze(-1)
    p_norm, beta, dz_low_factor = longitudinal_kinematics(delta, energy0, mc2)

    px_dir = px / p_norm
    py_dir = py / p_norm
    pxy_squared = px_dir.square() + py_dir.square()
    pl = (1.0 - pxy_squared).sqrt()

    dz = length * (dz_low_factor + sqrt1pm1(-pxy_squared) / pl)

    x_out = x + length * px_dir / pl
    y_out = y + length * py_dir / pl
    tau_out = tau - dz / beta

    return x_out, y_out, tau_out
