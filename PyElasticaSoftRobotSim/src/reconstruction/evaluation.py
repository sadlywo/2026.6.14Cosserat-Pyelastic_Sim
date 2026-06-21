from __future__ import annotations

from typing import Dict

import numpy as np

from src.reconstruction.baselines import ReconstructionResult
from src.utils.math_utils import so3_geodesic_distance


def per_frame_metrics(result: ReconstructionResult, ground_truth: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    gt_position = ground_truth["position"]
    gt_rotation = ground_truth["rotation"]
    n_time = len(ground_truth["time"])
    tip_error = np.linalg.norm(result.position[:, :, -1] - gt_position[:, :, -1], axis=1)
    centerline_rmse = np.sqrt(np.mean(np.sum((result.position - gt_position) ** 2, axis=1), axis=1))
    orientation_mean = np.zeros(n_time, dtype=float)
    orientation_max = np.zeros(n_time, dtype=float)
    for t in range(n_time):
        errors = [
            so3_geodesic_distance(result.rotation[t, :, :, e], gt_rotation[t, :, :, e])
            for e in range(gt_rotation.shape[-1])
        ]
        orientation_mean[t] = float(np.mean(errors))
        orientation_max[t] = float(np.max(errors))
    return {
        "time": ground_truth["time"],
        "tip_error": tip_error,
        "centerline_rmse": centerline_rmse,
        "orientation_mean_rad": orientation_mean,
        "orientation_max_rad": orientation_max,
    }


def max_accurate_duration(
    metrics: Dict[str, np.ndarray],
    tip_threshold_m: float,
    centerline_threshold_m: float,
    orientation_threshold_rad: float,
) -> float:
    ok = (
        (metrics["tip_error"] <= tip_threshold_m)
        & (metrics["centerline_rmse"] <= centerline_threshold_m)
        & (metrics["orientation_mean_rad"] <= orientation_threshold_rad)
    )
    time = metrics["time"]
    if np.all(ok):
        return float(time[-1] - time[0])
    first_bad = int(np.argmax(~ok))
    if first_bad == 0:
        return 0.0
    return float(time[first_bad - 1] - time[0])


def summarize_reconstruction(
    result: ReconstructionResult,
    ground_truth: Dict[str, np.ndarray],
    tip_threshold_m: float = 0.02,
    centerline_threshold_m: float = 0.015,
    orientation_threshold_deg: float = 5.0,
) -> Dict[str, float | str]:
    metrics = per_frame_metrics(result, ground_truth)
    orientation_threshold_rad = np.deg2rad(orientation_threshold_deg)
    return {
        "method": result.name,
        "duration_s": float(metrics["time"][-1] - metrics["time"][0]),
        "max_accurate_duration_s": max_accurate_duration(
            metrics,
            tip_threshold_m,
            centerline_threshold_m,
            orientation_threshold_rad,
        ),
        "tip_error_mean_m": float(np.mean(metrics["tip_error"])),
        "tip_error_max_m": float(np.max(metrics["tip_error"])),
        "centerline_rmse_mean_m": float(np.mean(metrics["centerline_rmse"])),
        "centerline_rmse_max_m": float(np.max(metrics["centerline_rmse"])),
        "orientation_mean_deg": float(np.rad2deg(np.mean(metrics["orientation_mean_rad"]))),
        "orientation_max_deg": float(np.rad2deg(np.max(metrics["orientation_max_rad"]))),
    }
