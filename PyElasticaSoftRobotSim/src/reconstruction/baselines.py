from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

import numpy as np

from src.physics.cosserat_interface import resolve_sensor_positions
from src.reconstruction.forward_integrator import integrate_centerline_from_curvature
from src.utils.math_utils import (
    project_to_so3,
    rotation_from_rotvec,
    rotvec_from_rotation,
    so3_error_vector,
)


@dataclass
class ReconstructionResult:
    name: str
    position: np.ndarray
    rotation: np.ndarray
    kappa: np.ndarray


def _interp_rows(x: np.ndarray, y: np.ndarray, x_new: np.ndarray, kind: str = "linear") -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_new = np.asarray(x_new, dtype=float)
    if len(x) == 1:
        return np.repeat(y[:, :1], len(x_new), axis=1)
    if kind == "cubic" and len(x) >= 4:
        try:
            from scipy.interpolate import CubicSpline

            return CubicSpline(x, y, axis=1, bc_type="natural", extrapolate=True)(x_new)
        except Exception:
            pass
    return np.vstack([np.interp(x_new, x, y_row) for y_row in y])


def _nearest_rotation_at_arc(rotations: np.ndarray, element_arc: np.ndarray, sensor_arc: np.ndarray) -> np.ndarray:
    idx = np.array([int(np.argmin(np.abs(element_arc - s))) for s in sensor_arc], dtype=int)
    return rotations[:, :, idx]


def calibrate_imu_orientations(
    imu: Dict[str, np.ndarray],
    ground_truth: Dict[str, np.ndarray],
    mode: str = "orientation",
) -> np.ndarray:
    measured = imu["orientation"]
    n_time, n_sensors = measured.shape[:2]
    elem_idx = imu["element_indices"]
    reference = np.zeros_like(measured)
    for i in range(n_sensors):
        reference[:, i] = ground_truth["rotation"][:, :, :, elem_idx[i]]

    calibrated = np.zeros_like(measured)
    if mode == "orientation":
        for i in range(n_sensors):
            initial_measured = measured[0, i]
            initial_true = reference[0, i]
            for t in range(n_time):
                calibrated[t, i] = project_to_so3(measured[t, i] @ initial_measured.T @ initial_true)
        return calibrated

    if mode == "gyro_dead_reckoning":
        time = imu["time"]
        gyro = imu["angular_velocity"]
        calibrated[0] = reference[0]
        for t in range(1, n_time):
            dt = float(time[t] - time[t - 1])
            for i in range(n_sensors):
                calibrated[t, i] = project_to_so3(
                    calibrated[t - 1, i] @ rotation_from_rotvec(gyro[t - 1, i] * dt)
                )
        return calibrated

    raise ValueError(f"Unknown IMU mode: {mode}")


def estimate_curvature_from_strain(
    strain: Dict[str, np.ndarray],
    sensor_config: Dict,
    rod_length: float,
) -> tuple[np.ndarray, np.ndarray]:
    measured = strain["measured_strain"]
    positions = strain["arc_length_positions"]
    gauge_angles = strain.get(
        "gauge_angles_rad",
        np.deg2rad(np.asarray(sensor_config.get("gauge_angles_deg", [0.0, 120.0, 240.0]), dtype=float)),
    )
    gauge_radius = float(sensor_config.get("gauge_radius", 0.01))
    a = gauge_radius * np.column_stack([np.cos(gauge_angles), np.sin(gauge_angles)])
    pseudo = np.linalg.pinv(a)
    n_time, n_sensors = measured.shape[:2]
    kxy = np.zeros((n_time, 2, n_sensors), dtype=float)
    for t in range(n_time):
        for j in range(n_sensors):
            kxy[t, :, j] = pseudo @ measured[t, j]
    return positions, kxy


def interpolate_strain_curvature_to_elements(
    strain: Dict[str, np.ndarray],
    sensor_config: Dict,
    ground_truth: Dict[str, np.ndarray],
    kind: str = "cubic",
) -> np.ndarray:
    length = float(ground_truth["node_arc_length"][-1])
    positions, kxy = estimate_curvature_from_strain(strain, sensor_config, length)
    element_arc = ground_truth["element_arc_length"]
    n_time = len(ground_truth["time"])
    kappa = np.zeros((n_time, 3, len(element_arc)), dtype=float)
    x = np.concatenate([[0.0], positions, [length]])
    for t in range(n_time):
        y = np.column_stack([kxy[t, :, 0], kxy[t], kxy[t, :, -1]])
        kappa[t, :2] = _interp_rows(x, y, element_arc, kind=kind)
    return kappa


def _base_rotation(ground_truth: Dict[str, np.ndarray]) -> np.ndarray:
    return ground_truth["rotation"][0, :, :, 0]


def reconstruct_from_kappa(name: str, kappa: np.ndarray, ground_truth: Dict[str, np.ndarray]) -> ReconstructionResult:
    n_time = len(ground_truth["time"])
    n_nodes = len(ground_truth["node_arc_length"])
    n_elems = len(ground_truth["element_arc_length"])
    position = np.zeros((n_time, 3, n_nodes), dtype=float)
    rotation = np.zeros((n_time, 3, 3, n_elems), dtype=float)
    base_rot = _base_rotation(ground_truth)
    for t in range(n_time):
        position[t], rotation[t] = integrate_centerline_from_curvature(
            kappa[t],
            ground_truth["node_arc_length"],
            base_position=ground_truth["position"][0, :, 0],
            base_rotation=base_rot,
        )
    return ReconstructionResult(name=name, position=position, rotation=rotation, kappa=kappa)


def reconstruct_strain_only(
    ground_truth: Dict[str, np.ndarray],
    strain: Dict[str, np.ndarray],
    sensor_config: Dict,
    interpolation: str = "cubic",
) -> ReconstructionResult:
    kappa = interpolate_strain_curvature_to_elements(strain, sensor_config, ground_truth, kind=interpolation)
    return reconstruct_from_kappa(f"strain_{interpolation}", kappa, ground_truth)


def _piecewise_kappa_from_orientation_anchors(
    anchor_s: np.ndarray,
    anchor_r: np.ndarray,
    element_arc: np.ndarray,
    length: float,
) -> np.ndarray:
    order = np.argsort(anchor_s)
    anchor_s = anchor_s[order]
    anchor_r = anchor_r[order]
    kappa = np.zeros((3, len(element_arc)), dtype=float)
    for i in range(len(anchor_s) - 1):
        s0, s1 = float(anchor_s[i]), float(anchor_s[i + 1])
        ds = max(s1 - s0, 1e-9)
        relative = anchor_r[i].T @ anchor_r[i + 1]
        segment_kappa = rotvec_from_rotation(relative) / ds
        mask = (element_arc >= s0) & (element_arc < s1)
        kappa[:, mask] = segment_kappa[:, None]
    if np.any(element_arc >= anchor_s[-1]) and len(anchor_s) >= 2:
        kappa[:, element_arc >= anchor_s[-1]] = kappa[:, np.searchsorted(element_arc, anchor_s[-1], side="left") - 1][:, None]
    return kappa


def reconstruct_imu_only(
    ground_truth: Dict[str, np.ndarray],
    imu: Dict[str, np.ndarray],
    imu_mode: str = "orientation",
) -> ReconstructionResult:
    imu_rot = calibrate_imu_orientations(imu, ground_truth, mode=imu_mode)
    n_time = len(ground_truth["time"])
    element_arc = ground_truth["element_arc_length"]
    length = float(ground_truth["node_arc_length"][-1])
    base_rot = _base_rotation(ground_truth)
    kappa = np.zeros((n_time, 3, len(element_arc)), dtype=float)
    for t in range(n_time):
        anchor_s = np.concatenate([[0.0], imu["arc_length_positions"]])
        anchor_r = np.concatenate([base_rot[None, :, :], imu_rot[t]], axis=0)
        kappa[t] = _piecewise_kappa_from_orientation_anchors(anchor_s, anchor_r, element_arc, length)
    return reconstruct_from_kappa(f"imu_{imu_mode}", kappa, ground_truth)


def reconstruct_weighted_curvature_fusion(
    ground_truth: Dict[str, np.ndarray],
    imu: Dict[str, np.ndarray],
    strain: Dict[str, np.ndarray],
    sensor_config: Dict,
    strain_weight: float = 0.65,
) -> ReconstructionResult:
    strain_kappa = interpolate_strain_curvature_to_elements(strain, sensor_config, ground_truth, kind="cubic")
    imu_kappa = reconstruct_imu_only(ground_truth, imu, imu_mode="orientation").kappa
    weight = float(np.clip(strain_weight, 0.0, 1.0))
    fused = weight * strain_kappa + (1.0 - weight) * imu_kappa
    return reconstruct_from_kappa(f"fusion_weighted_curvature_w{weight:.2f}", fused, ground_truth)


def reconstruct_segmented_fusion(
    ground_truth: Dict[str, np.ndarray],
    imu: Dict[str, np.ndarray],
    strain: Dict[str, np.ndarray],
    sensor_config: Dict,
) -> ReconstructionResult:
    base = interpolate_strain_curvature_to_elements(strain, sensor_config, ground_truth, kind="cubic")
    imu_rot = calibrate_imu_orientations(imu, ground_truth, mode="orientation")
    n_time = len(ground_truth["time"])
    element_arc = ground_truth["element_arc_length"]
    node_arc = ground_truth["node_arc_length"]
    base_rot = _base_rotation(ground_truth)
    corrected = base.copy()
    anchors_s = np.concatenate([[0.0], imu["arc_length_positions"]])

    for t in range(n_time):
        anchors_r = np.concatenate([base_rot[None, :, :], imu_rot[t]], axis=0)
        corrected_t = corrected[t]
        for i in range(len(anchors_s) - 1):
            s0, s1 = float(anchors_s[i]), float(anchors_s[i + 1])
            mask = (element_arc >= s0) & (element_arc < s1)
            if not np.any(mask):
                continue
            local_kappa = corrected_t[:, mask]
            local_nodes = node_arc[(node_arc >= s0) & (node_arc <= s1)]
            if len(local_nodes) != local_kappa.shape[1] + 1:
                local_nodes = np.linspace(s0, s1, local_kappa.shape[1] + 1)
            _, local_rot = integrate_centerline_from_curvature(
                local_kappa,
                local_nodes,
                base_rotation=anchors_r[i],
            )
            ds = max(s1 - s0, 1e-9)
            predicted_end = anchors_r[i] @ rotation_from_rotvec(np.sum(local_kappa, axis=1) * (ds / local_kappa.shape[1]))
            error = so3_error_vector(predicted_end, anchors_r[i + 1])
            corrected_t[:, mask] += (error / ds)[:, None]
    return reconstruct_from_kappa("fusion_segmented_pose_correction", corrected, ground_truth)


def reconstruct_optimized_fusion(
    ground_truth: Dict[str, np.ndarray],
    imu: Dict[str, np.ndarray],
    strain: Dict[str, np.ndarray],
    sensor_config: Dict,
    max_nfev: int = 15,
    frame_stride: int = 1,
) -> ReconstructionResult:
    try:
        from scipy.optimize import least_squares
    except Exception as exc:
        raise RuntimeError("scipy.optimize.least_squares is required for optimized fusion") from exc

    base = interpolate_strain_curvature_to_elements(strain, sensor_config, ground_truth, kind="cubic")
    imu_rot = calibrate_imu_orientations(imu, ground_truth, mode="orientation")
    n_time = len(ground_truth["time"])
    element_arc = ground_truth["element_arc_length"]
    node_arc = ground_truth["node_arc_length"]
    length = float(node_arc[-1])
    base_rot = _base_rotation(ground_truth)
    control_s = np.unique(np.concatenate([[0.0, length], imu["arc_length_positions"]]))
    n_ctrl = len(control_s)
    optimized = base.copy()
    previous = np.zeros((3, n_ctrl), dtype=float)
    sensor_element_indices = np.array([int(np.argmin(np.abs(element_arc - s))) for s in imu["arc_length_positions"]])

    def control_to_elements(delta_ctrl: np.ndarray) -> np.ndarray:
        return _interp_rows(control_s, delta_ctrl, element_arc, kind="linear")

    for t in range(n_time):
        if t % frame_stride != 0:
            optimized[t] = base[t] + control_to_elements(previous)
            continue

        def residual(flat: np.ndarray) -> np.ndarray:
            delta_ctrl = flat.reshape(3, n_ctrl)
            kappa = base[t] + control_to_elements(delta_ctrl)
            _, rot = integrate_centerline_from_curvature(
                kappa,
                node_arc,
                base_position=ground_truth["position"][0, :, 0],
                base_rotation=base_rot,
            )
            parts: List[np.ndarray] = []
            for j, elem_idx in enumerate(sensor_element_indices):
                parts.append(4.0 * so3_error_vector(rot[:, :, elem_idx], imu_rot[t, j]))
            parts.append(1.8 * flat)
            second = np.diff(delta_ctrl, n=2, axis=1).ravel() if n_ctrl >= 3 else np.array([])
            if second.size:
                parts.append(1.0 * second)
            return np.concatenate(parts)

        result = least_squares(
            residual,
            previous.ravel(),
            max_nfev=max_nfev,
            ftol=1e-4,
            xtol=1e-4,
            gtol=1e-4,
        )
        previous = result.x.reshape(3, n_ctrl)
        optimized[t] = base[t] + control_to_elements(previous)

    return reconstruct_from_kappa("fusion_optimized_pose_strain", optimized, ground_truth)


def run_reconstruction_suite(
    ground_truth: Dict[str, np.ndarray],
    imu: Dict[str, np.ndarray],
    strain: Dict[str, np.ndarray],
    sensor_config: Dict,
    include_optimized: bool = True,
    optimized_stride: int = 1,
) -> List[ReconstructionResult]:
    results = [
        reconstruct_strain_only(ground_truth, strain, sensor_config, interpolation="linear"),
        reconstruct_strain_only(ground_truth, strain, sensor_config, interpolation="cubic"),
        reconstruct_imu_only(ground_truth, imu, imu_mode="orientation"),
        reconstruct_imu_only(ground_truth, imu, imu_mode="gyro_dead_reckoning"),
        reconstruct_weighted_curvature_fusion(ground_truth, imu, strain, sensor_config),
        reconstruct_segmented_fusion(ground_truth, imu, strain, sensor_config),
    ]
    if include_optimized:
        results.append(
            reconstruct_optimized_fusion(
                ground_truth,
                imu,
                strain,
                sensor_config,
                frame_stride=optimized_stride,
            )
        )
    return results
