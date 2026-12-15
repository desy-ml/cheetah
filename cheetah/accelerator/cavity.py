import math
from typing import Literal

import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Rectangle
from scipy import constants

from cheetah.accelerator.drift import Drift
from cheetah.accelerator.element import Element
from cheetah.particles import Beam, ParameterBeam, ParticleBeam, Species
from cheetah.track_methods import drift_matrix
from cheetah.utils import (
    UniqueNameGenerator,
    cache_transfer_map,
    compute_relativistic_factors,
)
from cheetah.utils.autograd import log1pdiv

generate_unique_name = UniqueNameGenerator(prefix="unnamed_element")


class Cavity(Element):
    """
    Accelerating cavity in a particle accelerator.

    NOTE: In legacy mode, when computing gradients with exactly zero energy gain, it is
        possible that some gradient components are lost. This is unlikely to cause
        (therefore do not hesitate to have cavities with zero voltage in your lattice),
        but this note is here to make you aware of this possibility.

    :param length: Total element length in meters, including inactive end regions.
    :param voltage: Voltage of the cavity in volts. NOTE: This assumes the physical
        voltage. Positive voltage will accelerate electron-like particles.
        For particle with charge `n * e`, the energy gain on crest will be
        `n * voltage`.
    :param phase: Phase of the cavity in degrees.
    :param frequency: Frequency of the cavity in Hz.
    :param cavity_type: Type of the cavity. In legacy mode only transverse transport
        depends on the type; longitudinal transport is shared. Traveling-wave transverse
        transport uses exact reference momenta, including at non-ultrarelativistic
        energies.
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
    :param active_length: Active RF length in meters. If provided, it must be positive
        and no greater than `length`. The remaining length is split into equal entrance
        and exit drifts. If `None`, the full `length` is active, preserving the existing
        model.
    :param tracking_method: ``"cavity"`` preserves legacy transport for both beam
        types. ``"drift_kick_drift"`` integrates traveling-wave `ParticleBeam`
        transport with exact free flight, sinusoidal RF kicks and physical end lenses.
    :param num_steps: Positive integer number of active-body integration intervals
        for ``"drift_kick_drift"``. Higher resolution costs more time and memory.
    """

    supported_tracking_methods = ["cavity", "drift_kick_drift"]

    def __init__(
        self,
        length: torch.Tensor,
        voltage: torch.Tensor | None = None,
        phase: torch.Tensor | None = None,
        frequency: torch.Tensor | None = None,
        cavity_type: Literal["standing_wave", "traveling_wave"] = "standing_wave",
        name: str | None = None,
        sanitize_name: bool | None = None,
        metadata: dict | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        active_length: torch.Tensor | None = None,
        tracking_method: Literal["cavity", "drift_kick_drift"] = "cavity",
        num_steps: int = 256,
    ) -> None:
        """Initialise the cavity geometry, RF settings and tracking resolution."""
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__(
            name=name, sanitize_name=sanitize_name, metadata=metadata, **factory_kwargs
        )

        self.length = length
        if active_length is None:
            self.register_buffer("active_length", None)
        else:
            self.register_buffer_or_parameter("active_length", active_length)

        self.register_buffer_or_parameter(
            "voltage",
            voltage if voltage is not None else torch.tensor(0.0, **factory_kwargs),
        )
        self.register_buffer_or_parameter(
            "phase",
            phase if phase is not None else torch.tensor(0.0, **factory_kwargs),
        )
        self.register_buffer_or_parameter(
            "frequency",
            frequency if frequency is not None else torch.tensor(0.0, **factory_kwargs),
        )

        self.cavity_type = cavity_type
        self.tracking_method = tracking_method
        self.num_steps = num_steps

    @property
    def num_steps(self) -> int:
        """Number of active-body integration intervals."""
        return self._num_steps

    @num_steps.setter
    def num_steps(self, value: int) -> None:
        """Reject invalid resolution, including changes made after construction."""
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError("num_steps must be a positive integer")
        self._num_steps = value

    @property
    def is_active(self) -> bool:
        return (self.voltage != 0).any().item()

    @property
    def is_skippable(self) -> bool:
        return self.tracking_method == "cavity" and not self.is_active

    @cache_transfer_map
    def first_order_transfer_map(
        self, energy: torch.Tensor, species: Species
    ) -> torch.Tensor:
        """Return the legacy map or the nonlinear integrator's reference Jacobian."""
        if self.tracking_method == "drift_kick_drift":

            def track_coordinates(coordinates: torch.Tensor) -> torch.Tensor:
                """Linearise the particle integrator about the reference orbit."""
                particles = torch.cat((coordinates, coordinates.new_ones(1)))[None]
                beam = ParticleBeam(particles=particles, energy=energy, species=species)
                return self._track_drift_kick_drift(beam).particles[..., 0, :6]

            jacobian = torch.func.jacrev(track_coordinates)(energy.new_zeros(6))
            matrix = jacobian.new_zeros((*jacobian.shape[:-2], 7, 7))
            matrix[..., :6, :6] = jacobian
            matrix[..., 6, 6] = 1.0
            return matrix
        matrix = self._cavity_rmatrix(energy, species)
        if self.active_length is None:
            return matrix
        end_length = (self.length - self.active_length) / 2.0
        outgoing_energy = (
            energy
            - self.voltage * self.phase.deg2rad().cos() * species.num_elementary_charges
        )
        return (
            drift_matrix(end_length, outgoing_energy, species)
            @ matrix
            @ drift_matrix(end_length, energy, species)
        )

    def track(self, incoming: Beam) -> Beam:
        """Track through the active RF region and any symmetric inactive end drifts."""
        if self.tracking_method == "drift_kick_drift":
            return self._track_drift_kick_drift(incoming)
        if self.active_length is None:
            return self._track_active(
                incoming,
                self.length,
                self.first_order_transfer_map(incoming.energy, incoming.species),
            )
        matrix = self._cavity_rmatrix(incoming.energy, incoming.species)
        drift = Drift(length=(self.length - self.active_length) / 2.0)
        outgoing = self._track_active(drift.track(incoming), self.active_length, matrix)
        return drift.track(outgoing)

    def _rf_grid(self) -> torch.Tensor:
        """Validate nonlinear settings and locate the original physical RF kicks."""
        if self.tracking_method != "drift_kick_drift":
            raise ValueError("RF slicing requires drift_kick_drift tracking")
        if self.cavity_type != "traveling_wave":
            raise ValueError("Nonlinear cavity tracking requires traveling_wave")
        active = self.length if self.active_length is None else self.active_length
        if not torch.all(
            torch.isfinite(self.length)
            & torch.isfinite(active)
            & (active > 0.0)
            & (active <= self.length)
        ):
            raise ValueError("active_length must satisfy 0 < active_length <= length")
        if not all(
            torch.isfinite(value).all()
            for value in (self.voltage, self.phase, self.frequency)
        ):
            raise ValueError("Nonlinear cavity RF settings must be finite")
        indices = torch.arange(
            self.num_steps + 1, device=active.device, dtype=active.dtype
        )
        return ((self.length - active) / 2.0).unsqueeze(-1) + (
            active.unsqueeze(-1) * (indices / self.num_steps)
        )

    def rf_fraction(self, fraction: float) -> torch.Tensor:
        """Return the reference voltage fraction applied before a slice endpoint.

        :param fraction: Endpoint as a fraction of total cavity length, in [0, 1].
        :return: Voltage fraction for each vectorised cavity. Kicks at the endpoint
            belong to the following slice, except at 1 where the exit kick is included.
        """
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("RF slice fraction must be between zero and one")
        positions = self._rf_grid()
        if fraction == 1.0:
            return positions.new_ones(())
        applied = positions < (self.length * fraction).unsqueeze(-1)
        weights = positions.new_ones(self.num_steps + 1)
        weights[0] = weights[-1] = 0.5
        return (applied * weights).sum(dim=-1) / self.num_steps

    def track_slice(
        self,
        incoming: ParticleBeam,
        start: float,
        end: float,
        entrance_energy: torch.Tensor,
    ) -> ParticleBeam:
        """Track an interval on the original RF grid with physical fringes only.

        :param incoming: Particles at `start`, with the reference energy at that point.
        :param start: Start fraction of total cavity length.
        :param end: End fraction, satisfying ``0 <= start < end <= 1``.
        :param entrance_energy: Reference energy at the original cavity entrance,
            not at the start of this slice.
        :return: Particles at `end`. Adjacent slices must use the same entrance energy.
            An endpoint kick belongs to the next slice, except at the cavity exit.
        """
        if not 0.0 <= start < end <= 1.0:
            raise ValueError("RF slicing requires 0 <= start < end <= 1")
        return self._track_drift_kick_drift(
            incoming, start=start, end=end, entrance_energy=entrance_energy
        )

    def _track_drift_kick_drift(
        self,
        incoming: ParticleBeam,
        *,
        start: float = 0.0,
        end: float = 1.0,
        entrance_energy: torch.Tensor | None = None,
    ) -> ParticleBeam:
        """Integrate the traveling-wave Hamiltonian in energy/time coordinates."""
        if not isinstance(incoming, ParticleBeam):
            raise TypeError("Nonlinear cavity tracking requires a ParticleBeam")
        positions = self._rf_grid()
        active = self.length if self.active_length is None else self.active_length
        if entrance_energy is None:
            entrance_energy = incoming.energy
        else:
            expected = entrance_energy - (
                self.voltage
                * self.phase.deg2rad().cos()
                * incoming.species.num_elementary_charges
                * self.rf_fraction(start)
            )
            tolerance = 8.0 * torch.finfo(expected.dtype).eps
            if not torch.allclose(incoming.energy, expected, rtol=tolerance, atol=0.0):
                raise ValueError(
                    "Slice reference energy does not match entrance_energy"
                )
        mass = incoming.species.mass_eV
        energy = incoming.energy.unsqueeze(-1)
        gain = -self.voltage * incoming.species.num_elementary_charges
        total_gain = gain * self.phase.deg2rad().cos()
        final_energy = entrance_energy + total_gain
        if not torch.all(
            torch.isfinite(entrance_energy)
            & torch.isfinite(final_energy)
            & (entrance_energy > mass)
            & (final_energy > mass)
        ):
            raise ValueError(
                "Cavity entrance and exit energy must exceed the rest energy"
            )
        momentum = (energy.square() - mass.square()).sqrt()
        x, y, tau = incoming.x, incoming.y, incoming.tau
        px, py = incoming.px * momentum, incoming.py * momentum
        deviation = incoming.p * momentum
        voltage = gain.unsqueeze(-1)
        phase = self.phase.deg2rad().unsqueeze(-1)
        wave_number = (
            2.0 * torch.pi * self.frequency / constants.speed_of_light
        ).unsqueeze(-1)
        gradient = voltage / active.unsqueeze(-1)
        step_voltage = voltage / self.num_steps
        valid_particles = energy.new_tensor(True, dtype=torch.bool)

        def drift(distance: torch.Tensor) -> None:
            """Advance exact free flight without subtracting nearly equal times."""
            nonlocal x, y, tau, valid_particles
            particle_energy = energy + deviation
            longitudinal_squared = (
                particle_energy.square() - mass.square() - px.square() - py.square()
            )
            # Defer the host check to the exit to avoid synchronising CUDA every step
            valid_particles = (
                valid_particles
                & (particle_energy > mass)
                & (longitudinal_squared > 0.0)
                & torch.isfinite(longitudinal_squared)
            )
            longitudinal = longitudinal_squared.sqrt()
            reference_momentum = (energy.square() - mass.square()).sqrt()
            difference = (
                -mass.square() * deviation * (2.0 * energy + deviation)
                + energy.square() * (px.square() + py.square())
            ) / (
                (particle_energy * reference_momentum + energy * longitudinal)
                * longitudinal
                * reference_momentum
            )
            x = x + distance * px / longitudinal
            y = y + distance * py / longitudinal
            tau = tau + distance * difference

        def fringe(sign: torch.Tensor) -> None:
            """Apply the canonical RF lens and its transverse-dependent energy kick."""
            nonlocal px, py, deviation
            particle_phase = phase - wave_number * tau
            lens = sign * gradient * particle_phase.cos() / 2.0
            px = px - lens * x
            py = py - lens * y
            deviation = deviation + (
                sign
                * gradient
                * wave_number
                * particle_phase.sin()
                * (x.square() + y.square())
                / 4.0
            )

        left = (self.length * start).unsqueeze(-1)
        right = (self.length * end).unsqueeze(-1)
        cursor = left
        first, last = 0, self.num_steps
        if start != 0.0 or end != 1.0:
            end_length = ((self.length - active) / 2.0).unsqueeze(-1)
            step_length = (active / self.num_steps).unsqueeze(-1)
            first = max(
                0, int(((left - end_length) / step_length).floor().min().item())
            )
            last = min(
                self.num_steps,
                int(((right - end_length) / step_length).ceil().max().item()),
            )
        for index in range(first, last + 1):
            position = positions[..., index, None]
            stop = position.maximum(left).minimum(right)
            drift(stop - cursor)
            cursor = stop
            apply = (position >= left) & ((position < right) | (end == 1.0))
            if index == 0:
                fringe(apply.to(energy))
            fraction = apply * (0.5 if index in (0, self.num_steps) else 1.0)
            half_slip = wave_number * tau / 2.0
            deviation = deviation + (
                2.0
                * fraction
                * step_voltage
                * (phase - half_slip).sin()
                * half_slip.sin()
            )
            # Anchor each kick to the entrance to avoid cumulative reference roundoff
            cumulative = min((index + 0.5) / self.num_steps, 1.0)
            energy = torch.where(
                apply, (entrance_energy + total_gain * cumulative).unsqueeze(-1), energy
            )
            if index == self.num_steps:
                fringe(-apply.to(energy))
        drift(right - cursor)
        if not valid_particles.all():
            raise ValueError("Cavity particle has nonpositive longitudinal momentum")
        outgoing_energy = entrance_energy + total_gain * self.rf_fraction(end)
        outgoing_momentum = (
            (outgoing_energy.square() - mass.square()).sqrt().unsqueeze(-1)
        )
        coordinates = torch.broadcast_tensors(
            x,
            px / outgoing_momentum,
            y,
            py / outgoing_momentum,
            tau,
            deviation / outgoing_momentum,
        )
        return ParticleBeam(
            particles=torch.stack((*coordinates, torch.ones_like(coordinates[0])), -1),
            energy=outgoing_energy,
            particle_charges=incoming.particle_charges,
            survival_probabilities=incoming.survival_probabilities,
            s=incoming.s + self.length * (end - start),
            species=incoming.species,
        )

    def _track_active(
        self, incoming: Beam, length: torch.Tensor, tm: torch.Tensor
    ) -> Beam:
        """Track the active RF region using its existing nonlinear cavity model."""
        gamma0, igamma2, beta0 = compute_relativistic_factors(
            incoming.energy, incoming.species.mass_eV
        )

        phi = self.phase.deg2rad()

        if isinstance(incoming, ParameterBeam):
            outgoing_mu = (tm @ incoming.mu.unsqueeze(-1)).squeeze(-1)
            # Like Ocelot's beam matrices, the covariance stays first order
            outgoing_cov = tm @ incoming.cov @ tm.mT
        else:  # ParticleBeam
            outgoing_particles = incoming.particles @ tm.mT
        effective_voltage = -self.voltage * incoming.species.num_elementary_charges
        delta_energy = effective_voltage * phi.cos()

        T566 = 1.5 * length * igamma2 / beta0.pow(3)
        T556 = self.length.new_zeros(())
        T555 = self.length.new_zeros(())

        k = 2.0 * torch.pi * self.frequency / constants.speed_of_light
        outgoing_energy = incoming.energy + delta_energy
        gamma1, _, beta1 = compute_relativistic_factors(
            outgoing_energy, incoming.species.mass_eV
        )

        # The RF phase slips by `k * tau`, matching `r65` and `r66` of the transfer map
        r66 = tm[..., 5, 5]
        kick_scale = effective_voltage / (outgoing_energy * beta1)
        if isinstance(incoming, ParameterBeam):
            outgoing_mu[..., 5] = incoming.mu[..., 5] * r66 + kick_scale * (
                (phi - k * incoming.mu[..., 4]).cos() - phi.cos()
            )
        else:  # ParticleBeam
            outgoing_particles[..., 5] = incoming.particles[..., 5] * r66.unsqueeze(
                -1
            ) + kick_scale.unsqueeze(-1) * (
                (phi.unsqueeze(-1) - k.unsqueeze(-1) * incoming.particles[..., 4]).cos()
                - phi.cos().unsqueeze(-1)
            )

        dgamma = self.voltage / incoming.species.mass_eV

        # TODO: Branch stays in for now because no proper limit exists and would
        # probably require a different model altogether.
        if (delta_energy > 0).any():
            T566 = (
                length
                * (beta0.pow(3) * gamma0.pow(3) - beta1.pow(3) * gamma1.pow(3))
                / (
                    2.0
                    * beta0
                    * beta1.pow(3)
                    * gamma0
                    * (gamma0 - gamma1)
                    * gamma1.pow(3)
                )
            )
            T556 = (
                beta0
                * k
                * length
                * dgamma
                * gamma0
                * (beta1.pow(3) * gamma1.pow(3) + beta0 * (gamma0 - gamma1.pow(3)))
                * phi.sin()
                / (beta1.pow(3) * gamma1.pow(3) * (gamma0 - gamma1).square())
            )
            T555 = (
                beta0.square()
                * k.square()
                * length
                * dgamma
                / 2.0
                * (
                    dgamma
                    * (
                        2.0 * gamma0 * gamma1.pow(3) * (beta0 * beta1.pow(3) - 1.0)
                        + gamma0.square()
                        + 3.0 * gamma1.square()
                        - 2.0
                    )
                    / (beta1.pow(3) * gamma1.pow(3) * (gamma0 - gamma1).pow(3))
                    * phi.sin().square()
                    - (gamma1 * gamma0 * (beta1 * beta0 - 1.0) + 1.0)
                    / (beta1 * gamma1 * (gamma0 - gamma1).square())
                    * phi.cos()
                )
            )

        if isinstance(incoming, ParameterBeam):
            outgoing_mu[..., 4] = outgoing_mu[..., 4] + (
                T566 * incoming.mu[..., 5].square()
                + T556 * incoming.mu[..., 4] * incoming.mu[..., 5]
                + T555 * incoming.mu[..., 4].square()
            )
        else:  # ParticleBeam
            outgoing_particles[..., 4] = outgoing_particles[..., 4] + (
                T566.unsqueeze(-1) * incoming.particles[..., 5].square()
                + T556.unsqueeze(-1)
                * incoming.particles[..., 4]
                * incoming.particles[..., 5]
                + T555.unsqueeze(-1) * incoming.particles[..., 4].square()
            )

        if isinstance(incoming, ParameterBeam):
            outgoing = ParameterBeam(
                mu=outgoing_mu,
                cov=outgoing_cov,
                energy=outgoing_energy,
                total_charge=incoming.total_charge,
                s=incoming.s + length,
                species=incoming.species,
                device=outgoing_mu.device,
                dtype=outgoing_mu.dtype,
            )
            return outgoing
        else:  # ParticleBeam
            outgoing = ParticleBeam(
                particles=outgoing_particles,
                energy=outgoing_energy,
                particle_charges=incoming.particle_charges,
                survival_probabilities=incoming.survival_probabilities,
                s=incoming.s + length,
                species=incoming.species,
                device=outgoing_particles.device,
                dtype=outgoing_particles.dtype,
            )
            return outgoing

    def _cavity_rmatrix(self, energy: torch.Tensor, species: Species) -> torch.Tensor:
        """Produces an R-matrix for a cavity when it is on, i.e. voltage > 0.0."""
        assert torch.all(energy > 0), "Initial energy must be larger than 0"
        factory_kwargs = {"device": self.length.device, "dtype": self.length.dtype}
        length = self.length if self.active_length is None else self.active_length
        if self.active_length is not None and not torch.all(
            torch.isfinite(length)
            & (length > 0.0)
            & (length <= self.length)
            & torch.isfinite(self.length)
        ):
            raise ValueError(
                "active_length must be finite and satisfy 0 < active_length <= length"
            )

        phi = self.phase.deg2rad()
        effective_voltage = -self.voltage * species.num_elementary_charges
        delta_energy = effective_voltage * phi.cos()

        Ei = energy / species.mass_eV
        dE = delta_energy / species.mass_eV
        Ef = Ei + dE
        Ep = dE / length  # Derivative of the energy

        k = 2 * torch.pi * self.frequency / constants.speed_of_light
        beta0 = (1 - Ei.square().reciprocal()).sqrt()
        beta1 = (1 - Ef.square().reciprocal()).sqrt()

        # Longitudinal transport does not depend on the cavity type (as in Bmad)
        # TODO: Branch stays in for now because no proper limit exists and would
        # probably require a different model altogether. The safe denominator keeps
        # gradients finite at `dE == 0`.
        r55 = 1.0 + (
            k
            * length
            * beta0
            * phi.tan()
            * (Ei * Ef * (beta0 * beta1 - 1) + 1)
            / (beta1 * Ef * dE.where(dE != 0.0, 1.0))
        ).where(dE != 0.0, 0.0)
        r56 = -length / (Ef.square() * Ei * beta1) * (Ef + Ei) / (beta1 + beta0)
        r65 = k * phi.sin() * effective_voltage / (beta1 * (energy + delta_energy))
        # Now calculate the r66 term from exact long. phase-space scaling
        r66 = (Ei / Ef * beta0 / beta1 + r56 * r65) / r55

        if self.cavity_type == "standing_wave":
            alpha = (
                math.sqrt(0.125)
                * effective_voltage
                / energy
                * log1pdiv(delta_energy / energy)
            )

            r11 = alpha.cos() - math.sqrt(2.0) * phi.cos() * alpha.sin()
            r12 = (alpha / torch.pi).sinc() * log1pdiv(delta_energy / energy) * length
            r21 = -(
                effective_voltage
                / ((energy + delta_energy) * math.sqrt(2.0) * length)
                * (0.5 + phi.cos().square())
                * alpha.sin()
            )

            r22 = Ei / Ef * (alpha.cos() + math.sqrt(2.0) * phi.cos() * alpha.sin())

        elif self.cavity_type == "traveling_wave":
            # Reference paper: Rosenzweig and Serafini, PhysRevE, Vol.49, p.1599,(1994)
            assert torch.all(Ei > 1.0) and torch.all(
                Ef > 1.0
            ), "Traveling-wave entrance and exit energies must exceed the rest energy"
            Pi = (Ei.square() - 1.0).sqrt()
            Pf = (Ef.square() - 1.0).sqrt()
            log_ratio_slope = (1.0 + (Ei + Ef) / (Pi + Pf)) / (Ei + Pi)
            vector_shape = torch.broadcast_shapes(
                length.shape, dE.shape, Ei.shape, Ef.shape
            )

            M_body = torch.eye(2, **factory_kwargs).repeat((*vector_shape, 1, 1))
            # Stable form of `L * Pi * log((Ef + Pf) / (Ei + Pi)) / dE`
            M_body[..., 0, 1] = (
                length * Pi * log_ratio_slope * log1pdiv(dE * log_ratio_slope)
            )
            M_body[..., 1, 1] = Pi / Pf

            M_f_entry = torch.eye(2, **factory_kwargs).repeat((*vector_shape, 1, 1))
            M_f_entry[..., 1, 0] = -Ep / (2 * Pi)

            M_f_exit = torch.eye(2, **factory_kwargs).repeat((*vector_shape, 1, 1))
            M_f_exit[..., 1, 0] = Ep / (2 * Pf)

            M_combined = M_f_exit @ M_body @ M_f_entry

            r11 = M_combined[..., 0, 0]
            r12 = M_combined[..., 0, 1]
            r21 = M_combined[..., 1, 0]
            r22 = M_combined[..., 1, 1]
        else:
            raise ValueError(f"Invalid cavity type: {self.cavity_type}")

        # Make sure that all matrix elements have the same shape
        r11, r12, r21, r22, r55, r56, r65, r66 = torch.broadcast_tensors(
            r11, r12, r21, r22, r55, r56, r65, r66
        )

        R = torch.eye(7, **factory_kwargs).repeat((*r11.shape, 1, 1))
        R[..., 0, 0] = r11
        R[..., 0, 1] = r12
        R[..., 1, 0] = r21
        R[..., 1, 1] = r22
        R[..., 2, 2] = r11
        R[..., 2, 3] = r12
        R[..., 3, 2] = r21
        R[..., 3, 3] = r22
        R[..., 4, 4] = r55
        R[..., 4, 5] = r56
        R[..., 5, 4] = r65
        R[..., 5, 5] = r66

        return R

    def plot(
        self, s: float, vector_idx: tuple | None = None, ax: plt.Axes | None = None
    ) -> plt.Axes:
        ax = ax or plt.subplot(111)

        plot_s = s[vector_idx] if s.dim() > 0 else s
        plot_length = self.length[vector_idx] if self.length.dim() > 0 else self.length

        alpha = 1 if self.is_active else 0.2
        height = 0.4

        patch = Rectangle(
            (plot_s, 0), plot_length, height, color="gold", alpha=alpha, zorder=2
        )
        ax.add_patch(patch)

    @property
    def defining_features(self) -> list[str]:
        return super().defining_features + [
            "length",
            "voltage",
            "phase",
            "frequency",
            "cavity_type",
            "active_length",
            "num_steps",
        ]
