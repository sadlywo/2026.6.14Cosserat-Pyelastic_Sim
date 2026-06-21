from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from elastica.external_forces import NoForces

from src.utils.math_utils import normalize


def _ramp(time: float, ramp_up_time: float) -> float:
    if ramp_up_time <= 0.0:
        return 1.0
    return float(min(1.0, max(0.0, time / ramp_up_time)))


class SinusoidalEndpointForce(NoForces):
    def __init__(
        self,
        direction: Sequence[float],
        amplitude: float,
        frequency_hz: float,
        phase: float = 0.0,
        ramp_up_time: float = 0.05,
    ):
        super().__init__()
        self.direction = normalize(np.asarray(direction, dtype=float))
        self.amplitude = float(amplitude)
        self.frequency_hz = float(frequency_hz)
        self.phase = float(phase)
        self.ramp_up_time = float(ramp_up_time)

    def apply_forces(self, system, time: np.float64 = 0.0):
        value = (
            self.amplitude
            * np.sin(2.0 * np.pi * self.frequency_hz * time + self.phase)
            * _ramp(time, self.ramp_up_time)
        )
        system.external_forces[:, -1] += value * self.direction


class MultiFrequencyEndpointForce(NoForces):
    def __init__(
        self,
        direction: Sequence[float],
        amplitudes: Sequence[float],
        frequencies_hz: Sequence[float],
        phases: Sequence[float],
        ramp_up_time: float = 0.05,
    ):
        super().__init__()
        self.direction = normalize(np.asarray(direction, dtype=float))
        self.amplitudes = np.asarray(amplitudes, dtype=float)
        self.frequencies_hz = np.asarray(frequencies_hz, dtype=float)
        self.phases = np.asarray(phases, dtype=float)
        self.ramp_up_time = float(ramp_up_time)

    def apply_forces(self, system, time: np.float64 = 0.0):
        signal = np.sum(
            self.amplitudes
            * np.sin(2.0 * np.pi * self.frequencies_hz * time + self.phases)
        )
        system.external_forces[:, -1] += signal * _ramp(time, self.ramp_up_time) * self.direction


class DistributedSinusoidalForce(NoForces):
    def __init__(
        self,
        direction: Sequence[float],
        total_force: float,
        frequency_hz: float,
        phase: float = 0.0,
        ramp_up_time: float = 0.05,
    ):
        super().__init__()
        self.direction = normalize(np.asarray(direction, dtype=float))
        self.total_force = float(total_force)
        self.frequency_hz = float(frequency_hz)
        self.phase = float(phase)
        self.ramp_up_time = float(ramp_up_time)

    def apply_forces(self, system, time: np.float64 = 0.0):
        n_nodes = system.external_forces.shape[1]
        weights = np.linspace(0.15, 1.0, n_nodes)
        weights /= np.sum(weights)
        signal = (
            self.total_force
            * np.sin(2.0 * np.pi * self.frequency_hz * time + self.phase)
            * _ramp(time, self.ramp_up_time)
        )
        system.external_forces[:, :] += signal * self.direction[:, None] * weights[None, :]


class GravityForce(NoForces):
    def __init__(self, acceleration: Sequence[float]):
        super().__init__()
        self.acceleration = np.asarray(acceleration, dtype=float)

    def apply_forces(self, system, time: np.float64 = 0.0):
        system.external_forces[:, :] += self.acceleration[:, None] * system.mass[None, :]


class PointForce(NoForces):
    def __init__(
        self,
        node_fraction: float,
        force: Sequence[float],
        start_time: float = 0.0,
        end_time: float = np.inf,
        ramp_up_time: float = 0.02,
    ):
        super().__init__()
        self.node_fraction = float(np.clip(node_fraction, 0.0, 1.0))
        self.force = np.asarray(force, dtype=float)
        self.start_time = float(start_time)
        self.end_time = float(end_time)
        self.ramp_up_time = float(ramp_up_time)

    def apply_forces(self, system, time: np.float64 = 0.0):
        if time < self.start_time or time > self.end_time:
            return
        idx = int(round(self.node_fraction * (system.external_forces.shape[1] - 1)))
        local_time = max(0.0, time - self.start_time)
        system.external_forces[:, idx] += self.force * _ramp(local_time, self.ramp_up_time)


class ImpulsePointForce(NoForces):
    def __init__(
        self,
        node_fraction: float,
        impulse_force: Sequence[float],
        center_time: float,
        duration: float,
    ):
        super().__init__()
        self.node_fraction = float(np.clip(node_fraction, 0.0, 1.0))
        self.impulse_force = np.asarray(impulse_force, dtype=float)
        self.center_time = float(center_time)
        self.duration = float(duration)

    def apply_forces(self, system, time: np.float64 = 0.0):
        half = 0.5 * self.duration
        if abs(time - self.center_time) > half:
            return
        phase = (time - (self.center_time - half)) / max(self.duration, 1e-12)
        envelope = np.sin(np.pi * phase)
        idx = int(round(self.node_fraction * (system.external_forces.shape[1] - 1)))
        system.external_forces[:, idx] += envelope * self.impulse_force


class ContactPlanePenalty(NoForces):
    def __init__(
        self,
        plane_point: Sequence[float],
        normal: Sequence[float],
        stiffness: float = 4.0,
        damping: float = 0.02,
    ):
        super().__init__()
        self.plane_point = np.asarray(plane_point, dtype=float)
        self.normal = normalize(np.asarray(normal, dtype=float))
        self.stiffness = float(stiffness)
        self.damping = float(damping)

    def apply_forces(self, system, time: np.float64 = 0.0):
        positions = system.position_collection
        signed_distance = self.normal @ (positions - self.plane_point[:, None])
        penetrating = signed_distance < 0.0
        if not np.any(penetrating):
            return
        normal_velocity = self.normal @ system.velocity_collection
        penalty = -self.stiffness * signed_distance - self.damping * normal_velocity
        penalty = np.maximum(penalty, 0.0)
        system.external_forces[:, penetrating] += self.normal[:, None] * penalty[penetrating][None, :]


class ContactSpherePenalty(NoForces):
    def __init__(
        self,
        center: Sequence[float],
        radius: float,
        stiffness: float = 3.0,
        damping: float = 0.02,
    ):
        super().__init__()
        self.center = np.asarray(center, dtype=float)
        self.radius = float(radius)
        self.stiffness = float(stiffness)
        self.damping = float(damping)

    def apply_forces(self, system, time: np.float64 = 0.0):
        delta = system.position_collection - self.center[:, None]
        distances = np.linalg.norm(delta, axis=0)
        penetrating = distances < self.radius
        if not np.any(penetrating):
            return
        normals = np.zeros_like(delta)
        normals[:, penetrating] = delta[:, penetrating] / np.maximum(distances[penetrating], 1e-9)
        normal_velocity = np.sum(normals * system.velocity_collection, axis=0)
        depth = self.radius - distances
        penalty = self.stiffness * depth - self.damping * normal_velocity
        penalty = np.maximum(penalty, 0.0)
        system.external_forces[:, penetrating] += normals[:, penetrating] * penalty[penetrating][None, :]


@dataclass(frozen=True)
class ForceProgram:
    experiment_type: str
    seed: int


def register_forces(simulator, rod, config: dict, rng: np.random.Generator) -> ForceProgram:
    trajectory = config.get("trajectory", {})
    experiment_type = trajectory.get("experiment_type", "free_motion")
    amplitude = float(trajectory.get("amplitude", 0.2))
    frequency = float(trajectory.get("frequency_hz", 1.0))
    point_fraction = float(trajectory.get("point_force_node_fraction", 0.65))

    if experiment_type == "free_motion":
        simulator.add_forcing_to(rod).using(
            SinusoidalEndpointForce,
            direction=[1.0, 0.0, 0.0],
            amplitude=amplitude,
            frequency_hz=frequency,
            phase=0.0,
        )
        frequencies = trajectory.get("multi_frequency_hz", [0.6, 1.7, 2.9])
        phases = rng.uniform(0.0, 2.0 * np.pi, len(frequencies))
        amplitudes = amplitude * np.array([0.25, 0.18, 0.12])[: len(frequencies)]
        simulator.add_forcing_to(rod).using(
            MultiFrequencyEndpointForce,
            direction=[0.0, 1.0, 0.0],
            amplitudes=amplitudes,
            frequencies_hz=frequencies,
            phases=phases,
        )
    elif experiment_type == "actuation_driven":
        tendon_force = float(trajectory.get("tendon_force", 0.15))
        simulator.add_forcing_to(rod).using(
            SinusoidalEndpointForce,
            direction=[1.0, 0.35, 0.0],
            amplitude=tendon_force,
            frequency_hz=frequency,
        )
        simulator.add_forcing_to(rod).using(
            DistributedSinusoidalForce,
            direction=[0.0, 1.0, 0.0],
            total_force=0.45 * tendon_force,
            frequency_hz=1.5 * frequency,
            phase=np.pi / 4.0,
        )
    elif experiment_type == "external_disturbance":
        scale = float(trajectory.get("random_force_scale", 0.08))
        force_direction = rng.normal(0.0, 1.0, size=3)
        force_direction[2] *= 0.15
        force_direction = normalize(force_direction)
        force = force_direction * rng.uniform(1.2 * scale, 2.0 * scale)
        impulse_direction = rng.normal(0.0, 1.0, size=3)
        impulse_direction[2] *= 0.2
        impulse_direction = normalize(impulse_direction)
        simulator.add_forcing_to(rod).using(
            PointForce,
            node_fraction=point_fraction,
            force=force,
            start_time=0.04,
            end_time=1e9,
        )
        simulator.add_forcing_to(rod).using(
            ImpulsePointForce,
            node_fraction=0.85,
            impulse_force=impulse_direction * rng.uniform(2.5 * scale, 4.0 * scale),
            center_time=0.18,
            duration=0.035,
        )
        plane_z = float(trajectory.get("contact_plane_z", -0.02))
        simulator.add_forcing_to(rod).using(
            ContactPlanePenalty,
            plane_point=[0.0, 0.0, plane_z],
            normal=[0.0, 0.0, 1.0],
            stiffness=2.0,
            damping=0.015,
        )
    elif experiment_type == "hanging_contact":
        gravity = trajectory.get("gravity", [0.0, 0.0, -9.81])
        contact_direction = normalize(
            np.asarray(trajectory.get("contact_force_direction", [1.0, 0.35, 0.0]), dtype=float)
        )
        contact_force = float(trajectory.get("contact_force_magnitude", amplitude))
        contact_center_time = float(trajectory.get("contact_center_time", 0.75))
        contact_duration = float(trajectory.get("contact_duration", 0.12))
        simulator.add_forcing_to(rod).using(GravityForce, acceleration=gravity)
        simulator.add_forcing_to(rod).using(
            ImpulsePointForce,
            node_fraction=point_fraction,
            impulse_force=contact_direction * contact_force,
            center_time=contact_center_time,
            duration=contact_duration,
        )
    else:
        raise ValueError(f"Unknown experiment_type: {experiment_type}")

    return ForceProgram(experiment_type=experiment_type, seed=int(config["simulation"].get("seed", 0)))
