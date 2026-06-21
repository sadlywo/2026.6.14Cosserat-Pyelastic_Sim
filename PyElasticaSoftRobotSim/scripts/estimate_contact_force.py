from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.ground_truth_extractor import load_ground_truth, load_sensor_file
from src.force_sensing.inverse_estimator import (
    estimate_contact_force_calibrated_linear,
    estimate_contact_force_known_location,
    summarize_force_estimate,
)
from src.force_sensing.cosserat_observer import estimate_contact_force_cosserat_observer
from src.force_sensing.physics_inverse import (
    estimate_contact_force_physics_shape,
    estimate_contact_force_physics_shape_scan,
)
from src.utils.config import load_project_config
from src.utils.logger import configure_logger


def _load_config_from_ground_truth(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as data:
        if "metadata_json" in data.files:
            raw = data["metadata_json"].item()
            return json.loads(str(raw)).get("config", {})
    return {}


def _plot_force_estimates(case_id: str, estimates: list, output_path: Path) -> str:
    import matplotlib.pyplot as plt

    colors = {
        "strain": "#ff7f0e",
        "imu": "#2ca02c",
        "fusion": "#8c564b",
        "calibrated_sensor_linear": "#1f77b4",
        "physics_shape_fusion_static": "#9467bd",
        "physics_shape_fusion_dynamic": "#17becf",
        "physics_shape_fusion_scan_static": "#bcbd22",
        "physics_shape_fusion_scan_dynamic": "#e377c2",
        "cosserat_inverse_observer_fusion_known": "#006d77",
        "cosserat_inverse_observer_fusion_scan": "#d95f02",
    }
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    time = estimates[0].time
    true_force = estimates[0].true_force
    labels = ["Fx", "Fy", "|F|"]
    true_values = [
        true_force[:, 0],
        true_force[:, 1],
        np.linalg.norm(true_force, axis=1),
    ]
    for ax, label, true_value in zip(axes, labels, true_values):
        ax.plot(time, true_value, color="black", lw=2.3, label=f"true {label}")
        for estimate in estimates:
            est = estimate.estimated_force
            value = est[:, 0] if label == "Fx" else est[:, 1] if label == "Fy" else np.linalg.norm(est, axis=1)
            ax.plot(time, value, color=colors.get(estimate.name, "#555555"), lw=1.5, label=f"{estimate.name} estimate")
        ax.set_ylabel(f"{label} [N]")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("time [s]")
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle(f"Known-location contact force estimation: {case_id}")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return str(output_path)


def _create_force_sensing_gif(case_id: str, estimates: list, ground_truth: dict, output_path: Path, max_frames: int, fps: int) -> str:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    time = ground_truth["time"]
    position = ground_truth["position"]
    contact_fraction = estimates[0].contact_fraction
    contact_node = int(round(contact_fraction * (position.shape[-1] - 1)))
    frame_indices = np.linspace(0, len(time) - 1, min(max_frames, len(time)), dtype=int)

    points = np.moveaxis(position, 1, -1).reshape(-1, 3)
    xyz_min = points.min(axis=0)
    xyz_max = points.max(axis=0)
    center = 0.5 * (xyz_min + xyz_max)
    half = 0.6 * float(np.max(np.maximum(xyz_max - xyz_min, 1e-6)))

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.view_init(elev=24, azim=-58)
    line, = ax.plot([], [], [], color="black", lw=3, label="hanging rod")
    contact_marker = ax.scatter([], [], [], color="#d62728", s=50, label="contact point")
    true_arrow = None
    est_arrow = None
    ax.legend(loc="upper left")

    force_scale = 0.3 / max(1e-9, np.max(np.linalg.norm(estimates[0].true_force, axis=1)))

    def update(frame_number: int):
        nonlocal true_arrow, est_arrow
        idx = frame_indices[frame_number]
        centerline = position[idx]
        contact_point = centerline[:, contact_node]
        line.set_data(centerline[0], centerline[1])
        line.set_3d_properties(centerline[2])
        contact_marker._offsets3d = ([contact_point[0]], [contact_point[1]], [contact_point[2]])
        if true_arrow is not None:
            true_arrow.remove()
        if est_arrow is not None:
            est_arrow.remove()
        true_force = estimates[0].true_force[idx]
        preferred = next((est for est in estimates if est.name == "calibrated_sensor_linear"), None)
        if preferred is None:
            preferred = next(est for est in estimates if est.name == "fusion")
        fusion_force = preferred.estimated_force[idx]
        true_arrow = ax.quiver(
            contact_point[0],
            contact_point[1],
            contact_point[2],
            true_force[0],
            true_force[1],
            true_force[2],
            length=force_scale,
            color="black",
            normalize=False,
        )
        est_arrow = ax.quiver(
            contact_point[0],
            contact_point[1],
            contact_point[2],
            fusion_force[0],
            fusion_force[1],
            fusion_force[2],
            length=force_scale,
            color="#8c564b",
            normalize=False,
        )
        fig.suptitle(
            f"{case_id}, t={time[idx]:.2f}s | "
            f"true |F|={np.linalg.norm(true_force):.3f} N, "
            f"{preferred.name} |F|={np.linalg.norm(fusion_force):.3f} N"
        )
        return line, contact_marker

    output_path.parent.mkdir(parents=True, exist_ok=True)
    animation = FuncAnimation(fig, update, frames=len(frame_indices), interval=1000 / fps, blit=False)
    animation.save(output_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return str(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate known-location contact force from strain and IMU data.")
    parser.add_argument("--case", required=True, help="Case id without '_ground_truth.npz'.")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["strain", "imu", "fusion", "calibrated"],
        choices=[
            "strain",
            "imu",
            "fusion",
            "physics",
            "physics_scan",
            "physics_dynamic",
            "physics_scan_dynamic",
            "cosserat_observer",
            "cosserat_observer_scan",
            "calibrated",
        ],
    )
    parser.add_argument("--physics-source", default="fusion", choices=["ground_truth", "strain", "imu", "fusion"])
    parser.add_argument("--calibration-lags", type=int, default=4)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--max-frames", type=int, default=100)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args()

    logger = configure_logger(PROJECT_ROOT, "INFO")
    case_id = args.case
    gt_path = PROJECT_ROOT / "outputs" / "trajectories" / f"{case_id}_ground_truth.npz"
    imu_path = PROJECT_ROOT / "outputs" / "imu_data" / f"{case_id}_imu.npz"
    strain_path = PROJECT_ROOT / "outputs" / "strain_data" / f"{case_id}_strain.npz"
    ground_truth = load_ground_truth(gt_path)
    imu = load_sensor_file(imu_path)
    strain = load_sensor_file(strain_path)
    config = _load_config_from_ground_truth(gt_path) or load_project_config(PROJECT_ROOT)

    estimates = []
    for method in args.methods:
        if method == "calibrated":
            estimates.append(
                estimate_contact_force_calibrated_linear(
                    ground_truth,
                    imu,
                    strain,
                    config,
                    ridge=args.ridge,
                    n_lags=args.calibration_lags,
                )
            )
        elif method == "physics":
            estimate, _ = estimate_contact_force_physics_shape(
                ground_truth,
                imu,
                strain,
                config,
                source=args.physics_source,
                dynamic_correction=False,
            )
            estimates.append(estimate)
        elif method == "physics_dynamic":
            estimate, _ = estimate_contact_force_physics_shape(
                ground_truth,
                imu,
                strain,
                config,
                source=args.physics_source,
                dynamic_correction=True,
            )
            estimates.append(estimate)
        elif method == "physics_scan":
            estimate, _ = estimate_contact_force_physics_shape_scan(
                ground_truth,
                imu,
                strain,
                config,
                source=args.physics_source,
                dynamic_correction=False,
            )
            estimates.append(estimate)
        elif method == "physics_scan_dynamic":
            estimate, _ = estimate_contact_force_physics_shape_scan(
                ground_truth,
                imu,
                strain,
                config,
                source=args.physics_source,
                dynamic_correction=True,
            )
            estimates.append(estimate)
        elif method == "cosserat_observer":
            estimate, _ = estimate_contact_force_cosserat_observer(
                ground_truth,
                imu,
                strain,
                config,
                source=args.physics_source,
                scan_contact=False,
            )
            estimates.append(estimate)
        elif method == "cosserat_observer_scan":
            estimate, _ = estimate_contact_force_cosserat_observer(
                ground_truth,
                imu,
                strain,
                config,
                source=args.physics_source,
                scan_contact=True,
            )
            estimates.append(estimate)
        else:
            estimates.append(estimate_contact_force_known_location(ground_truth, imu, strain, config, method))
    summaries = [summarize_force_estimate(estimate) for estimate in estimates]

    output_dir = PROJECT_ROOT / "outputs" / "force_sensing" / case_id
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "force_estimation_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    npz_path = output_dir / "force_estimation_timeseries.npz"
    np.savez_compressed(
        npz_path,
        time=ground_truth["time"],
        true_force=estimates[0].true_force,
        **{f"{estimate.name}_estimated_force": estimate.estimated_force for estimate in estimates},
    )
    figure_path = output_dir / "force_estimation_timeseries.png"
    _plot_force_estimates(case_id, estimates, figure_path)

    files = [csv_path, npz_path, figure_path]
    if not args.no_gif:
        gif_path = output_dir / "force_sensing_3d.gif"
        _create_force_sensing_gif(case_id, estimates, ground_truth, gif_path, args.max_frames, args.fps)
        files.append(gif_path)

    for row in summaries:
        logger.info(
            "%s | true peak %.4f N | est peak %.4f N | RMSE %.4f N | direction %.2f deg",
            row["method"],
            row["true_peak_force_N"],
            row["estimated_peak_force_N"],
            row["active_force_rmse_N"],
            row["active_direction_mean_error_deg"],
        )
    for file in files:
        logger.info("Output: %s", file)


if __name__ == "__main__":
    main()
