from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.ground_truth_extractor import load_ground_truth, load_sensor_file
from src.reconstruction.baselines import (
    calibrate_imu_orientations,
    estimate_curvature_from_strain,
    reconstruct_imu_only,
    reconstruct_segmented_fusion,
    reconstruct_strain_only,
)
from src.reconstruction.evaluation import per_frame_metrics
from src.utils.config import load_project_config
from src.utils.math_utils import so3_geodesic_distance
from src.utils.logger import configure_logger


def _load_config_from_ground_truth(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as data:
        if "metadata_json" in data.files:
            raw = data["metadata_json"].item()
            return json.loads(str(raw)).get("config", {})
    return {}


def _load_case(case_id: str):
    gt_path = PROJECT_ROOT / "outputs" / "trajectories" / f"{case_id}_ground_truth.npz"
    imu_path = PROJECT_ROOT / "outputs" / "imu_data" / f"{case_id}_imu.npz"
    strain_path = PROJECT_ROOT / "outputs" / "strain_data" / f"{case_id}_strain.npz"
    if not gt_path.exists():
        raise FileNotFoundError(gt_path)
    if not imu_path.exists():
        raise FileNotFoundError(imu_path)
    if not strain_path.exists():
        raise FileNotFoundError(strain_path)
    ground_truth = load_ground_truth(gt_path)
    imu = load_sensor_file(imu_path)
    strain = load_sensor_file(strain_path)
    config = _load_config_from_ground_truth(gt_path) or load_project_config(PROJECT_ROOT)
    return ground_truth, imu, strain, config


def _position_at_arc(position: np.ndarray, node_arc: np.ndarray, arc_positions: np.ndarray) -> np.ndarray:
    return np.vstack([np.interp(arc_positions, node_arc, position[axis]) for axis in range(3)])


def _set_equal_3d_limits(ax, points: np.ndarray) -> None:
    xyz_min = points.min(axis=0)
    xyz_max = points.max(axis=0)
    center = 0.5 * (xyz_min + xyz_max)
    half = 0.55 * float(np.max(np.maximum(xyz_max - xyz_min, 1e-6)))
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)


def _mean_anchor_mismatch(result, imu_rot: np.ndarray, imu_elem_idx: np.ndarray) -> np.ndarray:
    n_time = result.rotation.shape[0]
    mismatch = np.zeros(n_time, dtype=float)
    for t in range(n_time):
        values = [
            so3_geodesic_distance(result.rotation[t, :, :, int(elem_idx)], imu_rot[t, sensor_id])
            for sensor_id, elem_idx in enumerate(imu_elem_idx)
        ]
        mismatch[t] = float(np.mean(values))
    return mismatch


def _method_bundle(ground_truth, imu, strain, strain_config):
    strain_result = reconstruct_strain_only(ground_truth, strain, strain_config, interpolation="cubic")
    imu_result = reconstruct_imu_only(ground_truth, imu, imu_mode="orientation")
    fusion_result = reconstruct_segmented_fusion(ground_truth, imu, strain, strain_config)
    return {
        "strain": strain_result,
        "imu": imu_result,
        "fusion": fusion_result,
    }


def create_sensor_roles_overview(case_id: str, frame_time: float | None = None) -> str:
    import matplotlib.pyplot as plt

    ground_truth, imu, strain, config = _load_case(case_id)
    results = _method_bundle(ground_truth, imu, strain, config["strain"])
    time = ground_truth["time"]
    frame_index = int(np.searchsorted(time, time[-1] * 0.5 if frame_time is None else frame_time))
    frame_index = int(np.clip(frame_index, 0, len(time) - 1))

    node_arc = ground_truth["node_arc_length"]
    element_arc = ground_truth["element_arc_length"]
    strain_positions, strain_kxy = estimate_curvature_from_strain(
        strain,
        config["strain"],
        float(node_arc[-1]),
    )
    imu_positions = imu["arc_length_positions"]
    imu_rot = calibrate_imu_orientations(imu, ground_truth, mode="orientation")

    all_points = [
        np.moveaxis(ground_truth["position"], 1, -1).reshape(-1, 3),
        np.moveaxis(results["strain"].position, 1, -1).reshape(-1, 3),
        np.moveaxis(results["imu"].position, 1, -1).reshape(-1, 3),
        np.moveaxis(results["fusion"].position, 1, -1).reshape(-1, 3),
    ]

    strain_metrics = per_frame_metrics(results["strain"], ground_truth)
    imu_metrics = per_frame_metrics(results["imu"], ground_truth)
    fusion_metrics = per_frame_metrics(results["fusion"], ground_truth)
    strain_anchor = _mean_anchor_mismatch(results["strain"], imu_rot, imu["element_indices"])
    fusion_anchor = _mean_anchor_mismatch(results["fusion"], imu_rot, imu["element_indices"])
    imu_anchor_quality = np.zeros(len(time), dtype=float)
    for t in range(len(time)):
        values = [
            so3_geodesic_distance(
                imu_rot[t, sensor_id],
                ground_truth["rotation"][t, :, :, int(elem_idx)],
            )
            for sensor_id, elem_idx in enumerate(imu["element_indices"])
        ]
        imu_anchor_quality[t] = float(np.mean(values))

    fig = plt.figure(figsize=(14, 10))
    ax3d = fig.add_subplot(2, 2, 1, projection="3d")
    ax_curve = fig.add_subplot(2, 2, 2)
    ax_anchor = fig.add_subplot(2, 2, 3)
    ax_error = fig.add_subplot(2, 2, 4)

    gt_frame = ground_truth["position"][frame_index]
    strain_frame = results["strain"].position[frame_index]
    imu_frame = results["imu"].position[frame_index]
    fusion_frame = results["fusion"].position[frame_index]

    ax3d.plot(gt_frame[0], gt_frame[1], gt_frame[2], color="black", lw=3.0, label="ground truth")
    ax3d.plot(strain_frame[0], strain_frame[1], strain_frame[2], color="#ff7f0e", lw=2.0, ls="--", label="strain-only")
    ax3d.plot(imu_frame[0], imu_frame[1], imu_frame[2], color="#2ca02c", lw=2.0, ls="--", label="IMU anchors")
    ax3d.plot(fusion_frame[0], fusion_frame[1], fusion_frame[2], color="#8c564b", lw=2.6, label="segmented fusion")
    strain_xyz = _position_at_arc(gt_frame, node_arc, strain_positions)
    imu_xyz = _position_at_arc(gt_frame, node_arc, imu_positions)
    ax3d.scatter(strain_xyz[0], strain_xyz[1], strain_xyz[2], color="#ff7f0e", marker="s", s=28, label="strain samples")
    ax3d.scatter(imu_xyz[0], imu_xyz[1], imu_xyz[2], color="#2ca02c", marker="o", s=42, label="IMU pose anchors")
    _set_equal_3d_limits(ax3d, np.vstack(all_points))
    ax3d.set_title(f"shape reconstruction at t={time[frame_index]:.2f}s")
    ax3d.set_xlabel("x [m]")
    ax3d.set_ylabel("y [m]")
    ax3d.set_zlabel("z [m]")
    ax3d.view_init(elev=24, azim=-58)
    ax3d.legend(fontsize=8)

    gt_kappa = np.linalg.norm(ground_truth["kappa"][frame_index, :2], axis=0)
    strain_kappa = np.linalg.norm(results["strain"].kappa[frame_index, :2], axis=0)
    imu_kappa = np.linalg.norm(results["imu"].kappa[frame_index, :2], axis=0)
    fusion_kappa = np.linalg.norm(results["fusion"].kappa[frame_index, :2], axis=0)
    strain_sample_kappa = np.linalg.norm(strain_kxy[frame_index], axis=0)
    gt_arc = np.linspace(float(node_arc[1]), float(node_arc[-2]), len(gt_kappa)) if len(gt_kappa) != len(element_arc) else element_arc
    ax_curve.plot(gt_arc, gt_kappa, color="black", lw=2.3, label="ground truth curvature")
    ax_curve.plot(element_arc[: len(strain_kappa)], strain_kappa, color="#ff7f0e", lw=1.8, ls="--", label="strain interpolation")
    ax_curve.plot(element_arc[: len(imu_kappa)], imu_kappa, color="#2ca02c", lw=1.8, ls=":", label="IMU piecewise curvature")
    ax_curve.plot(element_arc[: len(fusion_kappa)], fusion_kappa, color="#8c564b", lw=2.0, label="fusion corrected")
    ax_curve.scatter(strain_positions, strain_sample_kappa, color="#ff7f0e", s=28, zorder=5, label="strain gauges")
    for pos in imu_positions:
        ax_curve.axvline(pos, color="#2ca02c", lw=1.0, alpha=0.28)
    ax_curve.set_title("curvature information along arc length")
    ax_curve.set_xlabel("arc length s [m]")
    ax_curve.set_ylabel("bending curvature norm [1/m]")
    ax_curve.grid(True, alpha=0.3)
    ax_curve.legend(fontsize=8)

    ax_anchor.plot(time, np.rad2deg(strain_anchor), color="#ff7f0e", lw=1.8, label="strain-only vs IMU anchors")
    ax_anchor.plot(time, np.rad2deg(fusion_anchor), color="#8c564b", lw=2.0, label="fusion vs IMU anchors")
    ax_anchor.plot(time, np.rad2deg(imu_anchor_quality), color="#2ca02c", lw=1.5, label="IMU anchor vs ground truth")
    ax_anchor.axvline(time[frame_index], color="0.3", lw=1.0, alpha=0.6)
    ax_anchor.set_title("orientation-anchor consistency")
    ax_anchor.set_xlabel("time [s]")
    ax_anchor.set_ylabel("mean SO(3) error [deg]")
    ax_anchor.grid(True, alpha=0.3)
    ax_anchor.legend(fontsize=8)

    ax_error.plot(time, strain_metrics["tip_error"] * 1000.0, color="#ff7f0e", lw=1.6, label="strain-only tip")
    ax_error.plot(time, imu_metrics["tip_error"] * 1000.0, color="#2ca02c", lw=1.6, label="IMU-only tip")
    ax_error.plot(time, fusion_metrics["tip_error"] * 1000.0, color="#8c564b", lw=2.0, label="fusion tip")
    ax_error.axhline(20.0, color="0.2", lw=1.0, ls="--", alpha=0.65, label="20 mm threshold")
    ax_error.axvline(time[frame_index], color="0.3", lw=1.0, alpha=0.6)
    ax_error.set_title("final shape-estimation effect")
    ax_error.set_xlabel("time [s]")
    ax_error.set_ylabel("tip error [mm]")
    ax_error.grid(True, alpha=0.3)
    ax_error.legend(fontsize=8)

    fig.suptitle(f"Sensor roles in reconstruction: {case_id}", fontsize=15)
    fig.tight_layout()
    output = PROJECT_ROOT / "outputs" / "figures" / f"{case_id}_sensor_roles_overview.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return str(output)


def create_sensor_roles_gif(case_id: str, max_frames: int = 100, fps: int = 12) -> str:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    ground_truth, imu, strain, config = _load_case(case_id)
    results = _method_bundle(ground_truth, imu, strain, config["strain"])
    time = ground_truth["time"]
    frame_indices = np.linspace(0, len(time) - 1, min(max_frames, len(time)), dtype=int)
    node_arc = ground_truth["node_arc_length"]
    strain_positions = strain["arc_length_positions"]
    imu_positions = imu["arc_length_positions"]

    all_points = [
        np.moveaxis(ground_truth["position"], 1, -1).reshape(-1, 3),
        np.moveaxis(results["strain"].position, 1, -1).reshape(-1, 3),
        np.moveaxis(results["imu"].position, 1, -1).reshape(-1, 3),
        np.moveaxis(results["fusion"].position, 1, -1).reshape(-1, 3),
    ]

    strain_metrics = per_frame_metrics(results["strain"], ground_truth)
    imu_metrics = per_frame_metrics(results["imu"], ground_truth)
    fusion_metrics = per_frame_metrics(results["fusion"], ground_truth)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    _set_equal_3d_limits(ax, np.vstack(all_points))
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.view_init(elev=24, azim=-58)
    ax.grid(True, alpha=0.25)

    gt_line, = ax.plot([], [], [], color="black", lw=3.0, label="ground truth")
    strain_line, = ax.plot([], [], [], color="#ff7f0e", lw=2.0, ls="--", label="strain: local curvature")
    imu_line, = ax.plot([], [], [], color="#2ca02c", lw=2.0, ls="--", label="IMU: orientation anchors")
    fusion_line, = ax.plot([], [], [], color="#8c564b", lw=2.8, label="fusion: corrected shape")
    strain_scatter = ax.scatter([], [], [], color="#ff7f0e", marker="s", s=30, label="strain gauges")
    imu_scatter = ax.scatter([], [], [], color="#2ca02c", marker="o", s=46, label="IMU anchors")
    ax.legend(loc="upper left", fontsize=8)

    def update(frame_number: int):
        idx = frame_indices[frame_number]
        gt = ground_truth["position"][idx]
        strain_est = results["strain"].position[idx]
        imu_est = results["imu"].position[idx]
        fusion_est = results["fusion"].position[idx]

        gt_line.set_data(gt[0], gt[1])
        gt_line.set_3d_properties(gt[2])
        strain_line.set_data(strain_est[0], strain_est[1])
        strain_line.set_3d_properties(strain_est[2])
        imu_line.set_data(imu_est[0], imu_est[1])
        imu_line.set_3d_properties(imu_est[2])
        fusion_line.set_data(fusion_est[0], fusion_est[1])
        fusion_line.set_3d_properties(fusion_est[2])

        strain_xyz = _position_at_arc(gt, node_arc, strain_positions)
        imu_xyz = _position_at_arc(gt, node_arc, imu_positions)
        strain_scatter._offsets3d = (strain_xyz[0], strain_xyz[1], strain_xyz[2])
        imu_scatter._offsets3d = (imu_xyz[0], imu_xyz[1], imu_xyz[2])

        fig.suptitle(
            "Sensor-role view: "
            f"t={time[idx]:.2f}s | "
            f"strain tip={strain_metrics['tip_error'][idx] * 1000.0:.1f} mm, "
            f"IMU tip={imu_metrics['tip_error'][idx] * 1000.0:.1f} mm, "
            f"fusion tip={fusion_metrics['tip_error'][idx] * 1000.0:.1f} mm"
        )
        return gt_line, strain_line, imu_line, fusion_line, strain_scatter, imu_scatter

    output = PROJECT_ROOT / "outputs" / "figures" / f"{case_id}_sensor_roles_3d.gif"
    output.parent.mkdir(parents=True, exist_ok=True)
    animation = FuncAnimation(fig, update, frames=len(frame_indices), interval=1000 / fps, blit=False)
    animation.save(output, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return str(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize the separate roles of strain gauges and IMUs.")
    parser.add_argument("--case", required=True, help="Case id without '_ground_truth.npz'.")
    parser.add_argument("--frame-time", type=float, default=None, help="Time shown in the static overview.")
    parser.add_argument("--max-frames", type=int, default=100)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args()

    logger = configure_logger(PROJECT_ROOT, "INFO")
    overview = create_sensor_roles_overview(args.case, frame_time=args.frame_time)
    logger.info("Saved %s", overview)
    if not args.no_gif:
        gif = create_sensor_roles_gif(args.case, max_frames=args.max_frames, fps=args.fps)
        logger.info("Saved %s", gif)


if __name__ == "__main__":
    main()
