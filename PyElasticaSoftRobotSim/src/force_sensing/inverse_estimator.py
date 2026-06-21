from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from src.reconstruction.baselines import (
    calibrate_imu_orientations,
    reconstruct_imu_only,
    reconstruct_segmented_fusion,
    reconstruct_strain_only,
)
from src.utils.math_utils import normalize, rotvec_from_rotation


@dataclass(frozen=True)
class ForceEstimate:
    name: str
    time: np.ndarray
    true_force: np.ndarray
    estimated_force: np.ndarray
    contact_fraction: float
    contact_arc_length: float


def contact_force_profile(time: np.ndarray, trajectory_config: Dict) -> np.ndarray:
    direction = normalize(
        np.asarray(trajectory_config.get("contact_force_direction", [1.0, 0.35, 0.0]), dtype=float)
    )
    magnitude = float(trajectory_config.get("contact_force_magnitude", trajectory_config.get("amplitude", 0.03)))
    center = float(trajectory_config.get("contact_center_time", 0.75))
    duration = float(trajectory_config.get("contact_duration", 0.12))
    half = 0.5 * duration
    force = np.zeros((len(time), 3), dtype=float)
    active = np.abs(time - center) <= half
    if np.any(active):
        phase = (time[active] - (center - half)) / max(duration, 1e-12)
        envelope = np.sin(np.pi * phase)
        force[active] = magnitude * envelope[:, None] * direction[None, :]
    return force


def bending_stiffness(config: Dict) -> float:
    rod = config["rod"]
    radius = float(rod["radius"])
    youngs_modulus = float(rod["youngs_modulus"])
    second_moment = 0.25 * np.pi * radius**4
    return youngs_modulus * second_moment


def _baseline_index(time: np.ndarray, contact_center: float, contact_duration: float) -> int:
    target = max(float(time[0]), contact_center - 0.75 * contact_duration)
    pre_contact = np.where(time <= target)[0]
    if len(pre_contact) == 0:
        return 0
    return int(pre_contact[-1])


def _fit_lateral_force_from_kappa(
    kappa: np.ndarray,
    time: np.ndarray,
    arc: np.ndarray,
    config: Dict,
    contact_fraction: float,
    contact_center: float,
    contact_duration: float,
) -> np.ndarray:
    length = float(config["rod"]["length"])
    contact_s = float(np.clip(contact_fraction, 0.0, 1.0) * length)
    stiffness = bending_stiffness(config)
    baseline = _baseline_index(time, contact_center, contact_duration)
    delta = kappa[:, :2, :] - kappa[baseline : baseline + 1, :2, :]
    arc = np.asarray(arc, dtype=float)
    n_samples = min(delta.shape[-1], len(arc))
    delta = delta[:, :, :n_samples]
    arc = arc[:n_samples]
    upstream = arc < contact_s
    lever = contact_s - arc[upstream]
    valid = upstream & (contact_s - arc > 1e-4)
    lever = contact_s - arc[valid]
    if lever.size < 2:
        return np.zeros((len(time), 3), dtype=float)

    estimated = np.zeros((len(time), 3), dtype=float)
    for t in range(len(time)):
        moment = stiffness * delta[t][:, valid]
        rows = []
        rhs = []
        for j, arm in enumerate(lever):
            rows.append([0.0, arm])
            rhs.append(moment[0, j])
            rows.append([-arm, 0.0])
            rhs.append(moment[1, j])
        matrix = np.asarray(rows, dtype=float)
        values = np.asarray(rhs, dtype=float)
        lateral, *_ = np.linalg.lstsq(matrix, values, rcond=None)
        estimated[t, :2] = lateral
    return estimated


def estimate_contact_force_known_location(
    ground_truth: Dict[str, np.ndarray],
    imu: Dict[str, np.ndarray],
    strain: Dict[str, np.ndarray],
    config: Dict,
    method: str,
) -> ForceEstimate:
    trajectory = config.get("trajectory", {})
    time = ground_truth["time"]
    contact_fraction = float(trajectory.get("point_force_node_fraction", 0.75))
    contact_center = float(trajectory.get("contact_center_time", 0.75))
    contact_duration = float(trajectory.get("contact_duration", 0.12))
    true_force = contact_force_profile(time, trajectory)

    if method == "strain":
        result = reconstruct_strain_only(ground_truth, strain, config["strain"], interpolation="cubic")
    elif method == "imu":
        result = reconstruct_imu_only(ground_truth, imu, imu_mode="orientation")
    elif method == "fusion":
        result = reconstruct_segmented_fusion(ground_truth, imu, strain, config["strain"])
    else:
        raise ValueError(f"Unknown force estimation method: {method}")

    estimated = _fit_lateral_force_from_kappa(
        result.kappa,
        time,
        ground_truth["element_arc_length"],
        config,
        contact_fraction,
        contact_center,
        contact_duration,
    )
    return ForceEstimate(
        name=method,
        time=time,
        true_force=true_force,
        estimated_force=estimated,
        contact_fraction=contact_fraction,
        contact_arc_length=contact_fraction * float(config["rod"]["length"]),
    )


def _lagged_features(features: np.ndarray, n_lags: int) -> np.ndarray:
    if n_lags <= 0:
        return features
    rows = []
    for lag in range(n_lags + 1):
        shifted = np.zeros_like(features)
        if lag == 0:
            shifted[:] = features
        else:
            shifted[lag:] = features[:-lag]
            shifted[:lag] = features[0]
        rows.append(shifted)
    return np.hstack(rows)


def sensor_feature_matrix(
    ground_truth: Dict[str, np.ndarray],
    imu: Dict[str, np.ndarray],
    strain: Dict[str, np.ndarray],
    config: Dict,
    n_lags: int = 4,
) -> np.ndarray:
    time = ground_truth["time"]
    trajectory = config.get("trajectory", {})
    contact_center = float(trajectory.get("contact_center_time", 0.75))
    contact_duration = float(trajectory.get("contact_duration", 0.12))
    baseline = _baseline_index(time, contact_center, contact_duration)

    strain_delta = strain["measured_strain"] - strain["measured_strain"][baseline : baseline + 1]
    strain_features = strain_delta.reshape(len(time), -1)

    imu_rot = calibrate_imu_orientations(imu, ground_truth, mode="orientation")
    orientation_features = np.zeros((len(time), imu_rot.shape[1] * 3), dtype=float)
    for t in range(len(time)):
        values = []
        for sensor_id in range(imu_rot.shape[1]):
            relative = imu_rot[baseline, sensor_id].T @ imu_rot[t, sensor_id]
            values.extend(rotvec_from_rotation(relative))
        orientation_features[t] = values

    features = np.hstack([strain_features, orientation_features])
    return _lagged_features(features, n_lags=n_lags)


def estimate_contact_force_calibrated_linear(
    ground_truth: Dict[str, np.ndarray],
    imu: Dict[str, np.ndarray],
    strain: Dict[str, np.ndarray],
    config: Dict,
    ridge: float = 1e-4,
    n_lags: int = 4,
) -> ForceEstimate:
    time = ground_truth["time"]
    trajectory = config.get("trajectory", {})
    contact_fraction = float(trajectory.get("point_force_node_fraction", 0.75))
    true_force = contact_force_profile(time, trajectory)
    features = sensor_feature_matrix(ground_truth, imu, strain, config, n_lags=n_lags)
    feature_mean = np.mean(features, axis=0, keepdims=True)
    feature_std = np.std(features, axis=0, keepdims=True)
    feature_std = np.maximum(feature_std, 1e-9)
    normalized = (features - feature_mean) / feature_std
    design = np.hstack([np.ones((len(time), 1)), normalized])
    penalty = ridge * np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ true_force)
    estimated = design @ weights
    return ForceEstimate(
        name="calibrated_sensor_linear",
        time=time,
        true_force=true_force,
        estimated_force=estimated,
        contact_fraction=contact_fraction,
        contact_arc_length=contact_fraction * float(config["rod"]["length"]),
    )


def summarize_force_estimate(estimate: ForceEstimate) -> Dict[str, float | str]:
    true_norm = np.linalg.norm(estimate.true_force, axis=1)
    est_norm = np.linalg.norm(estimate.estimated_force, axis=1)
    active = true_norm > max(1e-9, 0.05 * float(np.max(true_norm)))
    if not np.any(active):
        active = np.ones_like(true_norm, dtype=bool)
    error = estimate.estimated_force - estimate.true_force
    norm_error = np.linalg.norm(error[active], axis=1)
    direction_dot = np.sum(
        estimate.estimated_force[active] * estimate.true_force[active],
        axis=1,
    ) / np.maximum(est_norm[active] * true_norm[active], 1e-12)
    angle_error = np.rad2deg(np.arccos(np.clip(direction_dot, -1.0, 1.0)))
    peak_true_idx = int(np.argmax(true_norm))
    peak_est_idx = int(np.argmax(est_norm))
    return {
        "method": estimate.name,
        "contact_fraction": estimate.contact_fraction,
        "true_peak_force_N": float(true_norm[peak_true_idx]),
        "estimated_peak_force_N": float(est_norm[peak_est_idx]),
        "peak_force_error_N": float(est_norm[peak_est_idx] - true_norm[peak_true_idx]),
        "active_force_rmse_N": float(np.sqrt(np.mean(norm_error**2))),
        "active_direction_mean_error_deg": float(np.mean(angle_error)),
        "true_peak_time_s": float(estimate.time[peak_true_idx]),
        "estimated_peak_time_s": float(estimate.time[peak_est_idx]),
    }
