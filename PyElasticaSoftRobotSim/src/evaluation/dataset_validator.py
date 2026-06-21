from __future__ import annotations

from typing import Any, Dict

import numpy as np

from src.utils.math_utils import so3_geodesic_distance


def tip_position_error(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    return np.linalg.norm(pred - gt, axis=-1)


def centerline_rmse(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((pred - gt) ** 2, axis=1))))


def orientation_error(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    errors = np.zeros(pred.shape[0], dtype=float)
    for t in range(pred.shape[0]):
        errors[t] = so3_geodesic_distance(pred[t], gt[t])
    return errors


def drift_accumulation(error: np.ndarray, time: np.ndarray) -> float:
    if len(error) < 2:
        return 0.0
    slope = np.polyfit(time - time[0], error, deg=1)[0]
    return float(slope)


def validate_case_arrays(
    ground_truth: Dict[str, np.ndarray],
    imu: Dict[str, np.ndarray],
    strain: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    checks = {
        "finite_ground_truth": bool(np.all(np.isfinite(ground_truth["position"]))),
        "finite_imu": bool(np.all(np.isfinite(imu["angular_velocity"]))),
        "finite_strain": bool(np.all(np.isfinite(strain["measured_strain"]))),
        "n_time": int(len(ground_truth["time"])),
        "n_imu": int(len(imu["arc_length_positions"])),
        "n_strain": int(len(strain["arc_length_positions"])),
        "tip_path_length": float(
            np.sum(np.linalg.norm(np.diff(ground_truth["tip_position"], axis=0), axis=1))
        )
        if len(ground_truth["tip_position"]) > 1
        else 0.0,
        "max_abs_strain": float(np.max(np.abs(strain["measured_strain"]))),
        "max_abs_gyro": float(np.max(np.abs(imu["angular_velocity"]))),
    }
    checks["valid"] = all(
        [
            checks["finite_ground_truth"],
            checks["finite_imu"],
            checks["finite_strain"],
            checks["n_time"] > 1,
        ]
    )
    return checks


def compute_reconstruction_metrics(
    predicted_centerline: np.ndarray,
    predicted_rotation: np.ndarray,
    ground_truth: Dict[str, np.ndarray],
) -> Dict[str, float]:
    gt_centerline = ground_truth["position"]
    gt_rotation = ground_truth["rotation"]
    tip_error = tip_position_error(predicted_centerline[:, :, -1], gt_centerline[:, :, -1])

    orient_errors = []
    for t in range(predicted_rotation.shape[0]):
        local = []
        for e in range(predicted_rotation.shape[-1]):
            local.append(so3_geodesic_distance(predicted_rotation[t, :, :, e], gt_rotation[t, :, :, e]))
        orient_errors.append(float(np.mean(local)))
    orient_errors = np.asarray(orient_errors)

    return {
        "tip_position_error_mean": float(np.mean(tip_error)),
        "tip_position_error_max": float(np.max(tip_error)),
        "centerline_rmse": centerline_rmse(predicted_centerline, gt_centerline),
        "orientation_error_mean_rad": float(np.mean(orient_errors)),
        "orientation_error_max_rad": float(np.max(orient_errors)),
        "drift_accumulation_tip_error": drift_accumulation(tip_error, ground_truth["time"]),
    }
