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
from src.force_sensing.physics_inverse import cantilever_point_force_influence
from src.reconstruction.baselines import (
    ReconstructionResult,
    reconstruct_imu_only,
    reconstruct_segmented_fusion,
    reconstruct_strain_only,
)


@dataclass(frozen=True)
class CosseratObserverDiagnostics:
    residual: np.ndarray
    raw_force: np.ndarray
    observed_force: np.ndarray
    contact_fraction_trace: np.ndarray
    contact_residual_by_fraction: np.ndarray
    candidate_fractions: np.ndarray
    source: str
    modal_mass: float
    modal_damping: float
    observer_tau_s: float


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
        raise ValueError(f"Unknown Cosserat observer source: {source}")
    if not isinstance(result, ReconstructionResult):
        raise TypeError("Unexpected reconstruction result")
    return result.position, source


def _finite_difference(values: np.ndarray, time: np.ndarray) -> np.ndarray:
    if len(time) < 2:
        return np.zeros_like(values)
    return np.gradient(values, time, axis=0, edge_order=1)


def _smooth_signal(values: np.ndarray, time: np.ndarray, window_s: float) -> np.ndarray:
    if len(time) < 5 or window_s <= 0.0:
        return values.copy()
    dt = float(np.median(np.diff(time)))
    window = max(3, int(round(window_s / max(dt, 1e-12))))
    if window % 2 == 0:
        window += 1
    window = min(window, len(time) if len(time) % 2 == 1 else len(time) - 1)
    if window < 5:
        return values.copy()
    try:
        from scipy.signal import savgol_filter

        return savgol_filter(values, window_length=window, polyorder=3, axis=0, mode="interp")
    except Exception:
        kernel = np.ones(window, dtype=float) / float(window)
        padded = np.pad(values, ((window // 2, window // 2), (0, 0)), mode="edge")
        return np.vstack(
            [
                np.convolve(padded[:, axis], kernel, mode="valid")
                for axis in range(values.shape[1])
            ]
        ).T


def _modal_coefficients(
    node_arc: np.ndarray,
    influence: np.ndarray,
    contact_s: float,
    config: Dict,
) -> tuple[float, float]:
    rod = config["rod"]
    density = float(rod["density"])
    radius = float(rod["radius"])
    area = np.pi * radius**2
    mass_per_length = density * area
    phi_contact = float(np.interp(contact_s, node_arc, influence))
    if abs(phi_contact) < 1e-12:
        return 0.0, 0.0

    generalized_mass = mass_per_length * float(np.trapz(influence**2, node_arc))
    modal_mass = max(generalized_mass / abs(phi_contact), 0.0)
    damping_ratio = float(config.get("force_sensing", {}).get("modal_damping_ratio", 0.10))
    modal_damping = 2.0 * damping_ratio * np.sqrt(max(modal_mass, 0.0))
    return modal_mass, modal_damping


def _fit_static_equivalent_force(
    position: np.ndarray,
    time: np.ndarray,
    node_arc: np.ndarray,
    config: Dict,
    contact_fraction: float,
    baseline: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    length = float(config["rod"]["length"])
    contact_s = float(np.clip(contact_fraction, 1e-4, 0.999) * length)
    stiffness = bending_stiffness(config)
    influence = cantilever_point_force_influence(node_arc, contact_s, stiffness)
    valid = node_arc > 1e-9
    basis = influence[valid]
    denominator = float(np.dot(basis, basis))
    if denominator < 1e-18:
        zeros = np.zeros((len(time), 3), dtype=float)
        return zeros, np.full(len(time), np.inf), influence, 0.0, 0.0

    delta = position - position[baseline : baseline + 1]
    force = np.zeros((len(time), 3), dtype=float)
    residual = np.zeros(len(time), dtype=float)
    for axis in range(2):
        observed = delta[:, axis, :][:, valid]
        q = observed @ basis / denominator
        fitted = q[:, None] * basis[None, :]
        residual += np.mean((observed - fitted) ** 2, axis=1)
        force[:, axis] = q

    residual = np.sqrt(residual)
    rms_basis = float(np.sqrt(np.mean(basis**2)))
    residual_force_std = residual / max(rms_basis, 1e-12)
    modal_mass, modal_damping = _modal_coefficients(node_arc, influence, contact_s, config)
    return force, residual_force_std, influence, modal_mass, modal_damping


def _inverse_dynamics_force(
    static_force: np.ndarray,
    time: np.ndarray,
    modal_mass: float,
    modal_damping: float,
    smoothing_window_s: float,
) -> np.ndarray:
    smoothed = _smooth_signal(static_force[:, :2], time, smoothing_window_s)
    velocity = _finite_difference(smoothed, time)
    acceleration = _finite_difference(velocity, time)
    dynamic = np.zeros_like(static_force)
    dynamic[:, :2] = smoothed + modal_damping * velocity + modal_mass * acceleration
    return dynamic


def _alpha_beta_observer(
    measurement: np.ndarray,
    time: np.ndarray,
    measurement_std: np.ndarray,
    config: Dict,
) -> np.ndarray:
    observer_config = config.get("force_sensing", {})
    tau_s = float(observer_config.get("observer_tau_s", 0.055))
    tau_s = max(tau_s, 1e-6)
    beta_scale = float(observer_config.get("observer_beta_scale", 0.25))
    measurement_floor = float(observer_config.get("observer_measurement_floor_N", 0.04))

    estimated = np.zeros_like(measurement)
    force_state = measurement[0, :2].copy()
    rate_state = np.zeros(2, dtype=float)
    estimated[0, :2] = force_state

    for i in range(1, len(time)):
        dt = max(float(time[i] - time[i - 1]), 1e-9)
        alpha = 1.0 - np.exp(-dt / tau_s)
        reliability = measurement_floor / np.maximum(measurement_std[i], measurement_floor)
        reliability = float(np.clip(reliability, 0.08, 1.0))
        alpha_eff = float(np.clip(alpha * reliability, 0.02, 0.75))
        beta_eff = float(np.clip(beta_scale * alpha_eff * alpha_eff, 0.0, 0.25))

        predicted_force = force_state + rate_state * dt
        innovation = measurement[i, :2] - predicted_force
        force_state = predicted_force + alpha_eff * innovation
        rate_state = rate_state + beta_eff * innovation / dt
        estimated[i, :2] = force_state

    return estimated


def _observed_activity_mask(position: np.ndarray, baseline: int) -> np.ndarray:
    delta = position - position[baseline : baseline + 1]
    lateral_energy = np.sqrt(np.mean(delta[:, :2, :] ** 2, axis=(1, 2)))
    if np.max(lateral_energy) <= 1e-12:
        return np.arange(len(lateral_energy)) > baseline
    active = lateral_energy > 0.12 * float(np.max(lateral_energy))
    if np.count_nonzero(active) < 3:
        active = np.arange(len(lateral_energy)) > baseline
    return active


def _estimate_for_fraction(
    position: np.ndarray,
    time: np.ndarray,
    node_arc: np.ndarray,
    config: Dict,
    contact_fraction: float,
    baseline: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    static_force, residual_force_std, _influence, modal_mass, modal_damping = _fit_static_equivalent_force(
        position,
        time,
        node_arc,
        config,
        contact_fraction,
        baseline,
    )
    smoothing_window_s = float(config.get("force_sensing", {}).get("dynamic_smoothing_window_s", 0.075))
    raw_dynamic = _inverse_dynamics_force(
        static_force,
        time,
        modal_mass,
        modal_damping,
        smoothing_window_s=smoothing_window_s,
    )
    observed = _alpha_beta_observer(raw_dynamic, time, residual_force_std, config)
    return observed, raw_dynamic, residual_force_std, modal_mass, modal_damping


def estimate_contact_force_cosserat_observer(
    ground_truth: Dict[str, np.ndarray],
    imu: Dict[str, np.ndarray],
    strain: Dict[str, np.ndarray],
    config: Dict,
    source: str = "fusion",
    contact_fraction: float | None = None,
    scan_contact: bool = True,
    candidate_fractions: Iterable[float] | None = None,
) -> tuple[ForceEstimate, CosseratObserverDiagnostics]:
    trajectory = config.get("trajectory", {})
    time = ground_truth["time"]
    true_force = contact_force_profile(time, trajectory)
    contact_center = float(trajectory.get("contact_center_time", 0.75))
    contact_duration = float(trajectory.get("contact_duration", 0.12))
    baseline = _baseline_index(time, contact_center, contact_duration)
    position, source_name = _position_source(source, ground_truth, imu, strain, config)
    node_arc = ground_truth["node_arc_length"]

    if contact_fraction is None:
        contact_fraction = float(trajectory.get("point_force_node_fraction", 0.75))
    if candidate_fractions is None:
        candidate_fractions = np.linspace(0.10, 0.98, 45)
    candidate_fractions = np.asarray(list(candidate_fractions), dtype=float)

    if scan_contact:
        active = _observed_activity_mask(position, baseline)
        estimates = []
        raw_estimates = []
        residuals = []
        modal_masses = []
        modal_dampings = []
        for fraction in candidate_fractions:
            observed, raw_dynamic, residual, modal_mass, modal_damping = _estimate_for_fraction(
                position,
                time,
                node_arc,
                config,
                float(fraction),
                baseline,
            )
            estimates.append(observed)
            raw_estimates.append(raw_dynamic)
            residuals.append(residual)
            modal_masses.append(modal_mass)
            modal_dampings.append(modal_damping)
        estimates_array = np.asarray(estimates)
        raw_array = np.asarray(raw_estimates)
        residual_array = np.asarray(residuals)
        event_residual = np.mean(residual_array[:, active], axis=1)
        best_index = int(np.argmin(event_residual))
        chosen_fraction = float(candidate_fractions[best_index])
        estimated = estimates_array[best_index]
        raw_dynamic = raw_array[best_index]
        residual = residual_array[best_index]
        modal_mass = float(modal_masses[best_index])
        modal_damping = float(modal_dampings[best_index])
        contact_residual_by_fraction = event_residual
    else:
        chosen_fraction = float(contact_fraction)
        estimated, raw_dynamic, residual, modal_mass, modal_damping = _estimate_for_fraction(
            position,
            time,
            node_arc,
            config,
            chosen_fraction,
            baseline,
        )
        contact_residual_by_fraction = np.asarray([float(np.mean(residual))])
        candidate_fractions = np.asarray([chosen_fraction], dtype=float)

    method_suffix = "scan" if scan_contact else "known"
    name = f"cosserat_inverse_observer_{source_name}_{method_suffix}"
    estimate = ForceEstimate(
        name=name,
        time=time,
        true_force=true_force,
        estimated_force=estimated,
        contact_fraction=chosen_fraction,
        contact_arc_length=chosen_fraction * float(config["rod"]["length"]),
    )
    diagnostics = CosseratObserverDiagnostics(
        residual=residual,
        raw_force=raw_dynamic,
        observed_force=estimated,
        contact_fraction_trace=np.full(len(time), chosen_fraction, dtype=float),
        contact_residual_by_fraction=contact_residual_by_fraction,
        candidate_fractions=candidate_fractions,
        source=source_name,
        modal_mass=modal_mass,
        modal_damping=modal_damping,
        observer_tau_s=float(config.get("force_sensing", {}).get("observer_tau_s", 0.055)),
    )
    return estimate, diagnostics
