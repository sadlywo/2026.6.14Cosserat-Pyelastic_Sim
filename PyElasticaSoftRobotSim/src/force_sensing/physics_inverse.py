from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable

import numpy as np

from src.force_sensing.inverse_estimator import (
    ForceEstimate,
    _baseline_index,
    bending_stiffness,
    contact_force_profile,
)
from src.reconstruction.baselines import (
    ReconstructionResult,
    reconstruct_imu_only,
    reconstruct_segmented_fusion,
    reconstruct_strain_only,
)


@dataclass(frozen=True)
class PhysicsInverseDiagnostics:
    residual: np.ndarray
    contact_fraction_trace: np.ndarray
    source: str
    dynamic_correction: bool


def cantilever_point_force_influence(node_arc: np.ndarray, contact_s: float, stiffness: float) -> np.ndarray:
    """Static lateral deflection under a unit transverse point force."""

    s = np.asarray(node_arc, dtype=float)
    a = float(contact_s)
    influence = np.empty_like(s)
    upstream = s <= a
    influence[upstream] = s[upstream] ** 2 * (3.0 * a - s[upstream]) / (6.0 * stiffness)
    influence[~upstream] = a**2 * (3.0 * s[~upstream] - a) / (6.0 * stiffness)
    influence[0] = 0.0
    return influence


def _modal_dynamic_coefficients(node_arc: np.ndarray, influence: np.ndarray, contact_s: float, config: Dict) -> tuple[float, float]:
    rod = config["rod"]
    density = float(rod["density"])
    radius = float(rod["radius"])
    damping_ratio = float(config.get("force_sensing", {}).get("modal_damping_ratio", 0.12))
    area = np.pi * radius**2
    mass_per_length = density * area
    phi_contact = float(np.interp(contact_s, node_arc, influence))
    if abs(phi_contact) < 1e-12:
        return 0.0, 0.0
    modal_mass = mass_per_length * float(np.trapz(influence**2, node_arc)) / phi_contact
    modal_mass = max(modal_mass, 0.0)
    modal_damping = 2.0 * damping_ratio * np.sqrt(max(modal_mass, 0.0))
    return modal_mass, modal_damping


def _finite_difference(values: np.ndarray, time: np.ndarray) -> np.ndarray:
    if len(time) < 2:
        return np.zeros_like(values)
    return np.gradient(values, time, axis=0, edge_order=1)


def _fit_force_for_contact(
    position: np.ndarray,
    time: np.ndarray,
    node_arc: np.ndarray,
    config: Dict,
    contact_fraction: float,
    baseline: int,
    dynamic_correction: bool,
) -> tuple[np.ndarray, np.ndarray]:
    length = float(config["rod"]["length"])
    contact_s = float(np.clip(contact_fraction, 1e-4, 0.999) * length)
    stiffness = bending_stiffness(config)
    influence = cantilever_point_force_influence(node_arc, contact_s, stiffness)
    valid = node_arc > 1e-9
    basis = influence[valid]
    denominator = float(np.dot(basis, basis))
    if denominator < 1e-18:
        return np.zeros((len(time), 3), dtype=float), np.full(len(time), np.inf)

    delta = position - position[baseline : baseline + 1]
    force = np.zeros((len(time), 3), dtype=float)
    residual = np.zeros(len(time), dtype=float)
    for axis in range(2):
        observed = delta[:, axis, :][:, valid]
        q = observed @ basis / denominator
        fitted = q[:, None] * basis[None, :]
        residual += np.mean((observed - fitted) ** 2, axis=1)
        force[:, axis] = q

    if dynamic_correction:
        modal_mass, modal_damping = _modal_dynamic_coefficients(node_arc, influence, contact_s, config)
        for axis in range(2):
            q = force[:, axis]
            q_dot = _finite_difference(q, time)
            q_ddot = _finite_difference(q_dot, time)
            force[:, axis] = q + modal_damping * q_dot + modal_mass * q_ddot

    return force, np.sqrt(residual)


def _position_source(
    source: str,
    ground_truth: Dict[str, np.ndarray],
    imu: Dict[str, np.ndarray],
    strain: Dict[str, np.ndarray],
    config: Dict,
) -> tuple[np.ndarray, str]:
    if source == "ground_truth":
        return ground_truth["position"], "ground_truth"
    if source == "strain":
        result = reconstruct_strain_only(ground_truth, strain, config["strain"], interpolation="cubic")
    elif source == "imu":
        result = reconstruct_imu_only(ground_truth, imu, imu_mode="orientation")
    elif source == "fusion":
        result = reconstruct_segmented_fusion(ground_truth, imu, strain, config["strain"])
    else:
        raise ValueError(f"Unknown physics inverse source: {source}")
    if not isinstance(result, ReconstructionResult):
        raise TypeError("Unexpected reconstruction result")
    return result.position, source


def estimate_contact_force_physics_shape(
    ground_truth: Dict[str, np.ndarray],
    imu: Dict[str, np.ndarray],
    strain: Dict[str, np.ndarray],
    config: Dict,
    source: str = "fusion",
    contact_fraction: float | None = None,
    dynamic_correction: bool = False,
) -> tuple[ForceEstimate, PhysicsInverseDiagnostics]:
    trajectory = config.get("trajectory", {})
    time = ground_truth["time"]
    true_force = contact_force_profile(time, trajectory)
    contact_fraction = (
        float(trajectory.get("point_force_node_fraction", 0.75))
        if contact_fraction is None
        else float(contact_fraction)
    )
    contact_center = float(trajectory.get("contact_center_time", 0.75))
    contact_duration = float(trajectory.get("contact_duration", 0.12))
    baseline = _baseline_index(time, contact_center, contact_duration)
    position, source_name = _position_source(source, ground_truth, imu, strain, config)
    estimated, residual = _fit_force_for_contact(
        position,
        time,
        ground_truth["node_arc_length"],
        config,
        contact_fraction,
        baseline,
        dynamic_correction,
    )
    name = f"physics_shape_{source_name}_{'dynamic' if dynamic_correction else 'static'}"
    estimate = ForceEstimate(
        name=name,
        time=time,
        true_force=true_force,
        estimated_force=estimated,
        contact_fraction=contact_fraction,
        contact_arc_length=contact_fraction * float(config["rod"]["length"]),
    )
    diagnostics = PhysicsInverseDiagnostics(
        residual=residual,
        contact_fraction_trace=np.full(len(time), contact_fraction, dtype=float),
        source=source_name,
        dynamic_correction=dynamic_correction,
    )
    return estimate, diagnostics


def estimate_contact_force_physics_shape_scan(
    ground_truth: Dict[str, np.ndarray],
    imu: Dict[str, np.ndarray],
    strain: Dict[str, np.ndarray],
    config: Dict,
    source: str = "fusion",
    candidate_fractions: Iterable[float] | None = None,
    dynamic_correction: bool = False,
) -> tuple[ForceEstimate, PhysicsInverseDiagnostics]:
    trajectory = config.get("trajectory", {})
    time = ground_truth["time"]
    true_force = contact_force_profile(time, trajectory)
    contact_center = float(trajectory.get("contact_center_time", 0.75))
    contact_duration = float(trajectory.get("contact_duration", 0.12))
    baseline = _baseline_index(time, contact_center, contact_duration)
    position, source_name = _position_source(source, ground_truth, imu, strain, config)
    if candidate_fractions is None:
        candidate_fractions = np.linspace(0.25, 0.95, 29)
    candidate_fractions = np.asarray(list(candidate_fractions), dtype=float)

    estimates = []
    residuals = []
    for fraction in candidate_fractions:
        estimated, residual = _fit_force_for_contact(
            position,
            time,
            ground_truth["node_arc_length"],
            config,
            float(fraction),
            baseline,
            dynamic_correction,
        )
        estimates.append(estimated)
        residuals.append(residual)
    estimates_array = np.asarray(estimates)
    residual_array = np.asarray(residuals)

    true_norm = np.linalg.norm(true_force, axis=1)
    active = true_norm > max(1e-9, 0.05 * float(np.max(true_norm)))
    if not np.any(active):
        active = np.arange(len(time)) > baseline
    event_residual = np.mean(residual_array[:, active], axis=1)
    best_index = int(np.argmin(event_residual))
    best_fraction = float(candidate_fractions[best_index])
    estimated = estimates_array[best_index]
    residual = residual_array[best_index]
    name = f"physics_shape_{source_name}_scan_{'dynamic' if dynamic_correction else 'static'}"
    estimate = ForceEstimate(
        name=name,
        time=time,
        true_force=true_force,
        estimated_force=estimated,
        contact_fraction=best_fraction,
        contact_arc_length=best_fraction * float(config["rod"]["length"]),
    )
    diagnostics = PhysicsInverseDiagnostics(
        residual=residual,
        contact_fraction_trace=np.full(len(time), best_fraction, dtype=float),
        source=source_name,
        dynamic_correction=dynamic_correction,
    )
    return estimate, diagnostics
