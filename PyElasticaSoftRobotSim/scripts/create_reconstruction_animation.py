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
from src.reconstruction.baselines import run_reconstruction_suite
from src.utils.config import load_project_config
from src.utils.logger import configure_logger


def _load_config_from_ground_truth(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as data:
        if "metadata_json" in data.files:
            raw = data["metadata_json"].item()
            return json.loads(str(raw)).get("config", {})
    return {}


def _set_equal_3d_limits(ax, points: np.ndarray) -> None:
    xyz_min = points.min(axis=0)
    xyz_max = points.max(axis=0)
    center = 0.5 * (xyz_min + xyz_max)
    half = 0.55 * float(np.max(np.maximum(xyz_max - xyz_min, 1e-6)))
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)


def create_reconstruction_comparison_gif(
    case_id: str,
    include_optimized: bool,
    optimized_stride: int,
    max_frames: int,
    fps: int,
) -> str:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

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
    results = run_reconstruction_suite(
        ground_truth,
        imu,
        strain,
        config["strain"],
        include_optimized=include_optimized,
        optimized_stride=max(1, optimized_stride),
    )

    time = ground_truth["time"]
    n_time = len(time)
    frame_indices = np.linspace(0, n_time - 1, min(max_frames, n_time), dtype=int)

    all_points = [np.moveaxis(ground_truth["position"], 1, -1).reshape(-1, 3)]
    all_points.extend(np.moveaxis(result.position, 1, -1).reshape(-1, 3) for result in results)
    envelope = np.vstack(all_points)

    colors = {
        "ground_truth": "black",
        "strain_linear": "#1f77b4",
        "strain_cubic": "#ff7f0e",
        "imu_orientation": "#2ca02c",
        "imu_gyro_dead_reckoning": "#d62728",
        "fusion_weighted_curvature_w0.65": "#9467bd",
        "fusion_segmented_pose_correction": "#8c564b",
        "fusion_optimized_pose_strain": "#e377c2",
    }

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    _set_equal_3d_limits(ax, envelope)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.view_init(elev=24, azim=-58)
    ax.grid(True, alpha=0.25)

    gt_line, = ax.plot([], [], [], color=colors["ground_truth"], lw=3.2, label="ground truth")
    gt_tip = ax.scatter([], [], [], color=colors["ground_truth"], s=32)
    method_lines = {}
    method_tips = {}
    for result in results:
        color = colors.get(result.name, None)
        line, = ax.plot([], [], [], color=color, lw=1.8, alpha=0.9, label=result.name)
        tip = ax.scatter([], [], [], color=color, s=18, alpha=0.9)
        method_lines[result.name] = line
        method_tips[result.name] = tip

    ax.legend(loc="upper left", fontsize=8)

    def update(frame_number: int):
        idx = frame_indices[frame_number]
        centerline = ground_truth["position"][idx]
        gt_line.set_data(centerline[0], centerline[1])
        gt_line.set_3d_properties(centerline[2])
        gt_tip._offsets3d = ([centerline[0, -1]], [centerline[1, -1]], [centerline[2, -1]])
        artists = [gt_line, gt_tip]
        for result in results:
            estimate = result.position[idx]
            line = method_lines[result.name]
            tip = method_tips[result.name]
            line.set_data(estimate[0], estimate[1])
            line.set_3d_properties(estimate[2])
            tip._offsets3d = ([estimate[0, -1]], [estimate[1, -1]], [estimate[2, -1]])
            artists.extend([line, tip])
        fig.suptitle(f"3D reconstruction comparison: {case_id}, t={time[idx]:.2f} s")
        return artists

    output_path = PROJECT_ROOT / "outputs" / "figures" / f"{case_id}_reconstruction_comparison_3d.gif"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    animation = FuncAnimation(fig, update, frames=len(frame_indices), interval=1000 / fps, blit=False)
    animation.save(output_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return str(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a 3D GIF comparing reconstruction baselines.")
    parser.add_argument("--case", required=True, help="Case id without '_ground_truth.npz'.")
    parser.add_argument("--no-optimized", action="store_true", help="Skip optimized fusion.")
    parser.add_argument("--optimized-stride", type=int, default=10)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--fps", type=int, default=12)
    args = parser.parse_args()

    logger = configure_logger(PROJECT_ROOT, "INFO")
    output = create_reconstruction_comparison_gif(
        args.case,
        include_optimized=not args.no_optimized,
        optimized_stride=args.optimized_stride,
        max_frames=args.max_frames,
        fps=args.fps,
    )
    logger.info("Saved %s", output)


if __name__ == "__main__":
    main()
