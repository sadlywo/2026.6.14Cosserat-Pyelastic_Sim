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
from src.force_sensing.cosserat_observer import estimate_contact_force_cosserat_observer
from src.force_sensing.inverse_estimator import bending_stiffness, summarize_force_estimate
from src.utils.config import load_project_config
from src.utils.logger import configure_logger


def _load_config_from_ground_truth(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as data:
        if "metadata_json" in data.files:
            raw = data["metadata_json"].item()
            return json.loads(str(raw)).get("config", {})
    return {}


def _read_manifest(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _load_case(case_id: str):
    gt_path = PROJECT_ROOT / "outputs" / "trajectories" / f"{case_id}_ground_truth.npz"
    imu_path = PROJECT_ROOT / "outputs" / "imu_data" / f"{case_id}_imu.npz"
    strain_path = PROJECT_ROOT / "outputs" / "strain_data" / f"{case_id}_strain.npz"
    ground_truth = load_ground_truth(gt_path)
    imu = load_sensor_file(imu_path)
    strain = load_sensor_file(strain_path)
    config = _load_config_from_ground_truth(gt_path) or load_project_config(PROJECT_ROOT)
    return ground_truth, imu, strain, config


def _parse_float_list(text: str | None) -> list[float] | None:
    if not text:
        return None
    return [float(item.strip()) for item in text.split(",") if item.strip()]


def _parse_vector(text: str | None) -> np.ndarray | None:
    if not text:
        return None
    values = _parse_float_list(text)
    if values is None or len(values) != 3:
        raise ValueError("--direction-filter must contain three comma-separated values.")
    vector = np.asarray(values, dtype=float)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12:
        raise ValueError("--direction-filter cannot be a zero vector.")
    return vector / norm


def _parse_case_ids(text: str | None) -> set[str] | None:
    if not text:
        return None
    return {item.strip() for item in text.split(",") if item.strip()}


def _row_direction(row: dict) -> np.ndarray:
    vector = np.asarray(
        [
            float(row.get("direction_x", 0.0)),
            float(row.get("direction_y", 0.0)),
            float(row.get("direction_z", 0.0)),
        ],
        dtype=float,
    )
    norm = float(np.linalg.norm(vector))
    return vector / max(norm, 1e-12)


def _select_cases(
    manifest: list[dict],
    force_filter: float | None,
    max_cases: int,
    direction_filter: np.ndarray | None = None,
    position_filter: list[float] | None = None,
    case_ids: set[str] | None = None,
) -> list[dict]:
    rows = manifest
    if case_ids is not None:
        rows = [row for row in rows if row["case_id"] in case_ids]
    if force_filter is not None:
        rows = [row for row in rows if abs(float(row["force_N"]) - force_filter) < 1e-9]
    if direction_filter is not None:
        rows = [
            row
            for row in rows
            if np.linalg.norm(_row_direction(row) - direction_filter) < 1e-6
        ]
    if position_filter is not None:
        rows = [
            row
            for row in rows
            if any(abs(float(row.get("position_fraction", 0.0)) - position) < 1e-6 for position in position_filter)
        ]
    rows = sorted(
        rows,
        key=lambda row: (
            float(row.get("position_fraction", 0.0)),
            float(row.get("direction_x", 0.0)),
            float(row.get("direction_y", 0.0)),
            row["case_id"],
        ),
    )
    return rows[:max_cases]


def _angle_error_deg(true_force: np.ndarray, estimated_force: np.ndarray) -> np.ndarray:
    true_norm = np.linalg.norm(true_force, axis=1)
    estimated_norm = np.linalg.norm(estimated_force, axis=1)
    dot = np.sum(true_force * estimated_force, axis=1)
    denom = np.maximum(true_norm * estimated_norm, 1e-12)
    angles = np.rad2deg(np.arccos(np.clip(dot / denom, -1.0, 1.0)))
    inactive = (true_norm < 1e-9) | (estimated_norm < 1e-9)
    angles[inactive] = np.nan
    return angles


def _mass_and_stiffness(config: dict) -> tuple[float, float]:
    rod = config["rod"]
    length = float(rod["length"])
    radius = float(rod["radius"])
    density = float(rod["density"])
    mass = density * np.pi * radius**2 * length
    return mass, bending_stiffness(config)


def _axis_limits(case_payloads: list[dict]) -> tuple[np.ndarray, float]:
    points = []
    for payload in case_payloads:
        position = payload["ground_truth"]["position"]
        points.append(np.moveaxis(position, 1, -1).reshape(-1, 3))
    all_points = np.vstack(points)
    xyz_min = np.min(all_points, axis=0)
    xyz_max = np.max(all_points, axis=0)
    center = 0.5 * (xyz_min + xyz_max)
    span = np.maximum(xyz_max - xyz_min, 1e-4)
    half = 0.62 * float(np.max(span))
    return center, half


def _top_limits(case_payloads: list[dict]) -> tuple[np.ndarray, float]:
    xy_points = []
    for payload in case_payloads:
        position = payload["ground_truth"]["position"]
        xy_points.append(np.moveaxis(position[:, :2, :], 1, -1).reshape(-1, 2))
    all_xy = np.vstack(xy_points)
    xy_min = np.min(all_xy, axis=0)
    xy_max = np.max(all_xy, axis=0)
    center = 0.5 * (xy_min + xy_max)
    span = np.maximum(xy_max - xy_min, 1e-4)
    half = max(0.055, 0.60 * float(np.max(span)))
    return center, half


def _draw_case_gif(case_payloads: list[dict], output_path: Path, max_frames: int, fps: int) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.gridspec import GridSpec

    n_cases = len(case_payloads)
    if n_cases >= 8:
        n_cols = 5
    else:
        n_cols = min(3, n_cases)
    n_rows = int(np.ceil(n_cases / n_cols))
    fig = plt.figure(figsize=(4.35 * n_cols, 5.45 * n_rows))
    grid = GridSpec(n_rows, n_cols, figure=fig, hspace=0.30, wspace=0.22)
    axes_3d = []
    axes_top = []
    for i in range(n_cases):
        subgrid = grid[i // n_cols, i % n_cols].subgridspec(
            2,
            1,
            height_ratios=[3.0, 1.05],
            hspace=0.04,
        )
        axes_3d.append(fig.add_subplot(subgrid[0], projection="3d"))
        axes_top.append(fig.add_subplot(subgrid[1]))

    center, half = _axis_limits(case_payloads)
    top_center, top_half = _top_limits(case_payloads)
    true_color = "#D55E00"
    estimated_color = "#0072B2"
    rod_color = "#303030"
    baseline_color = "#B8B8B8"
    marker_color = "#009E73"
    strain_color = "#767676"
    frame_artists: list[list] = [[] for _ in range(n_cases)]

    for ax, ax_top, payload in zip(axes_3d, axes_top, case_payloads):
        gt = payload["ground_truth"]
        position = gt["position"]
        baseline_position = position[payload["baseline_index"]]
        true_node = payload["true_contact_node"]
        estimated_node = payload["estimated_contact_node"]
        mass, stiffness = payload["mass_kg"], payload["bending_stiffness"]

        ax.plot(
            baseline_position[0],
            baseline_position[1],
            baseline_position[2],
            color=baseline_color,
            lw=2.0,
            alpha=0.75,
        )
        ax.scatter(
            [baseline_position[0, true_node]],
            [baseline_position[1, true_node]],
            [baseline_position[2, true_node]],
            color=marker_color,
            s=18,
            alpha=0.55,
        )
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_zlim(center[2] - half, center[2] + half)
        ax.view_init(elev=22, azim=-58)
        ax.set_xlabel("x [m]", labelpad=-1)
        ax.set_ylabel("y [m]", labelpad=-1)
        ax.set_zlabel("z [m]", labelpad=-1)
        ax.grid(True, alpha=0.25)
        ax.set_title(
            f"{payload['label']}\n"
            f"m={mass:.3f} kg, EI={stiffness:.3f} N m^2",
            fontsize=9,
            pad=6,
        )
        payload["line"], = ax.plot([], [], [], color=rod_color, lw=5.0, solid_capstyle="round")
        payload["true_marker"] = ax.scatter([], [], [], color=true_color, s=34, depthshade=True)
        payload["estimated_marker"] = ax.scatter([], [], [], color=estimated_color, s=30, depthshade=True)
        payload["text"] = ax.text2D(
            0.02,
            0.02,
            "",
            transform=ax.transAxes,
            fontsize=8,
            family="monospace",
            color="#202020",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#D0D0D0", alpha=0.88),
        )
        ax.quiver(
            center[0] - 0.42 * half,
            center[1] - 0.42 * half,
            center[2] + 0.45 * half,
            0.0,
            0.0,
            -0.13 * half,
            color="#777777",
            linewidth=1.0,
            arrow_length_ratio=0.25,
        )
        ax.text(
            center[0] - 0.42 * half,
            center[1] - 0.42 * half,
            center[2] + 0.28 * half,
            "g",
            color="#777777",
            fontsize=8,
        )

        ax_top.plot(
            baseline_position[0],
            baseline_position[1],
            color=baseline_color,
            lw=1.2,
            alpha=0.75,
        )
        if payload["strain_node_indices"].size:
            strain_points = baseline_position[:2, payload["strain_node_indices"]]
            ax_top.scatter(
                strain_points[0],
                strain_points[1],
                marker="|",
                s=42,
                color=strain_color,
                linewidths=1.1,
                label="strain gauges",
            )
        ax_top.scatter(
            [baseline_position[0, true_node]],
            [baseline_position[1, true_node]],
            color=marker_color,
            s=22,
            zorder=4,
        )
        ax_top.set_xlim(top_center[0] - top_half, top_center[0] + top_half)
        ax_top.set_ylim(top_center[1] - top_half, top_center[1] + top_half)
        ax_top.set_aspect("equal", adjustable="box")
        ax_top.grid(True, alpha=0.20, linewidth=0.7)
        ax_top.set_xlabel("x [m]", labelpad=0)
        ax_top.set_ylabel("y [m]", labelpad=0)
        ax_top.tick_params(labelsize=7, pad=1)
        ax_top.set_title(f"top view: {payload['contact_class']}", fontsize=8, pad=1)
        payload["top_line"], = ax_top.plot([], [], color=rod_color, lw=2.0)
        payload["top_true_marker"] = ax_top.scatter([], [], color=true_color, s=22, zorder=5)
        payload["top_estimated_marker"] = ax_top.scatter([], [], color=estimated_color, s=18, zorder=5)

    min_time_count = min(len(payload["ground_truth"]["time"]) for payload in case_payloads)
    frame_indices = np.linspace(0, min_time_count - 1, min(max_frames, min_time_count), dtype=int)
    peak_force = max(float(np.max(np.linalg.norm(payload["estimate"].true_force, axis=1))) for payload in case_payloads)
    force_scale = 0.34 * half / max(peak_force, 1e-9)
    top_force_scale = 0.45 * top_half / max(peak_force, 1e-9)

    legend_lines = [
        plt.Line2D([0], [0], color=true_color, lw=2.4, label="true force"),
        plt.Line2D([0], [0], color=estimated_color, lw=2.4, label="sensed force"),
        plt.Line2D([0], [0], color=rod_color, lw=5.0, label="hanging rod"),
        plt.Line2D([0], [0], color=strain_color, marker="|", lw=0, markersize=9, label="strain-gauge arc"),
    ]
    fig.legend(
        handles=legend_lines,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=3,
        frameon=False,
        fontsize=10,
    )

    def update(frame_number: int):
        idx = int(frame_indices[frame_number])
        artists = []
        for case_index, (ax, ax_top, payload) in enumerate(zip(axes_3d, axes_top, case_payloads)):
            for artist in frame_artists[case_index]:
                artist.remove()
            frame_artists[case_index] = []

            gt = payload["ground_truth"]
            estimate = payload["estimate"]
            position = gt["position"]
            time = gt["time"]
            centerline = position[idx]
            true_node = payload["true_contact_node"]
            estimated_node = payload["estimated_contact_node"]
            true_point = centerline[:, true_node]
            estimated_point = centerline[:, estimated_node]
            true_force = estimate.true_force[idx]
            estimated_force = estimate.estimated_force[idx]

            payload["line"].set_data(centerline[0], centerline[1])
            payload["line"].set_3d_properties(centerline[2])
            payload["true_marker"]._offsets3d = ([true_point[0]], [true_point[1]], [true_point[2]])
            payload["estimated_marker"]._offsets3d = (
                [estimated_point[0]],
                [estimated_point[1]],
                [estimated_point[2]],
            )

            true_arrow = ax.quiver(
                true_point[0],
                true_point[1],
                true_point[2],
                true_force[0] * force_scale,
                true_force[1] * force_scale,
                true_force[2] * force_scale,
                color=true_color,
                linewidth=2.1,
                arrow_length_ratio=0.24,
            )
            estimated_arrow = ax.quiver(
                estimated_point[0],
                estimated_point[1],
                estimated_point[2],
                estimated_force[0] * force_scale,
                estimated_force[1] * force_scale,
                estimated_force[2] * force_scale,
                color=estimated_color,
                linewidth=2.1,
                arrow_length_ratio=0.24,
            )
            top_true_arrow = ax_top.quiver(
                true_point[0],
                true_point[1],
                true_force[0] * top_force_scale,
                true_force[1] * top_force_scale,
                angles="xy",
                scale_units="xy",
                scale=1.0,
                color=true_color,
                width=0.010,
                zorder=6,
            )
            top_estimated_arrow = ax_top.quiver(
                estimated_point[0],
                estimated_point[1],
                estimated_force[0] * top_force_scale,
                estimated_force[1] * top_force_scale,
                angles="xy",
                scale_units="xy",
                scale=1.0,
                color=estimated_color,
                width=0.010,
                zorder=6,
            )
            frame_artists[case_index].extend(
                [true_arrow, estimated_arrow, top_true_arrow, top_estimated_arrow]
            )

            payload["top_line"].set_data(centerline[0], centerline[1])
            payload["top_true_marker"].set_offsets(np.asarray([[true_point[0], true_point[1]]]))
            payload["top_estimated_marker"].set_offsets(np.asarray([[estimated_point[0], estimated_point[1]]]))

            true_norm = float(np.linalg.norm(true_force))
            estimated_norm = float(np.linalg.norm(estimated_force))
            vector_error = float(np.linalg.norm(estimated_force - true_force))
            angle = payload["angle_error_deg"][idx]
            angle_text = "--" if not np.isfinite(angle) else f"{angle:5.1f} deg"
            payload["text"].set_text(
                f"t={time[idx]:.2f}s\n"
                f"|F| true/est {true_norm:4.2f}/{estimated_norm:4.2f} N\n"
                f"vec err {vector_error:4.2f} N\n"
                f"dir err {angle_text}\n"
                f"s err {payload['position_error_mm']:4.1f} mm"
            )
            artists.extend(
                [
                    payload["line"],
                    payload["true_marker"],
                    payload["estimated_marker"],
                    payload["text"],
                    true_arrow,
                    estimated_arrow,
                    payload["top_line"],
                    payload["top_true_marker"],
                    payload["top_estimated_marker"],
                    top_true_arrow,
                    top_estimated_arrow,
                ]
            )
        fig.suptitle(
            "Cosserat inverse dynamics observer: 3D shape and top-view force-vector sensing",
            y=0.976,
            fontsize=13,
        )
        return artists

    fig.tight_layout(rect=[0.0, 0.050, 1.0, 0.935])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    animation = FuncAnimation(fig, update, frames=len(frame_indices), interval=1000 / fps, blit=False)
    animation.save(output_path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a 3D GIF for multi-case contact force sensing.")
    parser.add_argument(
        "--manifest",
        default="outputs/force_sensing/force_grid_40mm20cm_v1/manifest.csv",
        help="Manifest CSV generated by generate_force_sensing_dataset.py.",
    )
    parser.add_argument("--output-id", default="force_grid_40mm20cm_v1")
    parser.add_argument("--force-filter", type=float, default=5.0)
    parser.add_argument("--max-cases", type=int, default=6)
    parser.add_argument("--max-frames", type=int, default=90)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--direction-filter", default=None, help="Optional normalized direction filter, e.g. 1,0,0.")
    parser.add_argument("--positions", default=None, help="Optional comma-separated position fractions to display.")
    parser.add_argument("--case-ids", default=None, help="Optional comma-separated explicit case ids.")
    parser.add_argument("--physics-source", default="fusion", choices=["ground_truth", "strain", "imu", "fusion"])
    args = parser.parse_args()

    logger = configure_logger(PROJECT_ROOT, "INFO")
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = PROJECT_ROOT / manifest_path
    manifest = _read_manifest(manifest_path)
    rows = _select_cases(
        manifest,
        args.force_filter,
        args.max_cases,
        direction_filter=_parse_vector(args.direction_filter),
        position_filter=_parse_float_list(args.positions),
        case_ids=_parse_case_ids(args.case_ids),
    )
    if not rows:
        raise RuntimeError(f"No cases selected from manifest: {manifest_path}")

    payloads = []
    summary_rows = []
    for row in rows:
        case_id = row["case_id"]
        logger.info("Estimating %s", case_id)
        ground_truth, imu, strain, config = _load_case(case_id)
        estimate, diagnostics = estimate_contact_force_cosserat_observer(
            ground_truth,
            imu,
            strain,
            config,
            source=args.physics_source,
            scan_contact=True,
        )
        true_fraction = float(row.get("position_fraction", config.get("trajectory", {}).get("point_force_node_fraction", 0.75)))
        length = float(config["rod"]["length"])
        true_node = int(round(true_fraction * (ground_truth["position"].shape[-1] - 1)))
        estimated_node = int(round(estimate.contact_fraction * (ground_truth["position"].shape[-1] - 1)))
        strain_fractions = np.asarray(strain["arc_length_positions"], dtype=float) / max(length, 1e-12)
        strain_node_indices = np.asarray(
            [
                int(np.argmin(np.abs(ground_truth["node_arc_length"] - sensor_s)))
                for sensor_s in strain["arc_length_positions"]
            ],
            dtype=int,
        )
        contact_class = row.get("contact_class", "")
        if not contact_class:
            contact_class = "on-strain" if np.min(np.abs(strain_fractions - true_fraction)) < 1e-4 else "off-strain"
        mass, stiffness = _mass_and_stiffness(config)
        label = (
            f"F={float(row['force_N']):.1f} N, "
            f"s={true_fraction:.2f}L, "
            f"d=({float(row['direction_x']):.2g},{float(row['direction_y']):.2g}), "
            f"{contact_class}"
        )
        angle_error = _angle_error_deg(estimate.true_force, estimate.estimated_force)
        summary = summarize_force_estimate(estimate)
        position_error_mm = abs(estimate.contact_fraction - true_fraction) * length * 1000.0
        summary_rows.append(
            {
                "case_id": case_id,
                "contact_class": contact_class,
                "true_position_fraction": true_fraction,
                "estimated_position_fraction": estimate.contact_fraction,
                "position_error_mm": position_error_mm,
                "modal_mass": diagnostics.modal_mass,
                "modal_damping": diagnostics.modal_damping,
                **summary,
            }
        )
        payloads.append(
            {
                "case_id": case_id,
                "label": label,
                "ground_truth": ground_truth,
                "estimate": estimate,
                "diagnostics": diagnostics,
                "true_contact_node": true_node,
                "estimated_contact_node": estimated_node,
                "position_error_mm": position_error_mm,
                "angle_error_deg": angle_error,
                "baseline_index": int(np.argmin(np.abs(ground_truth["time"] - (float(config["trajectory"]["contact_center_time"]) - 0.75 * float(config["trajectory"]["contact_duration"]))))),
                "mass_kg": mass,
                "bending_stiffness": stiffness,
                "contact_class": contact_class,
                "strain_node_indices": strain_node_indices,
            }
        )

    output_dir = PROJECT_ROOT / "outputs" / "force_sensing" / args.output_id
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "cosserat_inverse_observer_collision_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    npz_path = output_dir / "cosserat_inverse_observer_collision_timeseries.npz"
    np.savez_compressed(
        npz_path,
        **{
            f"{payload['case_id']}_true_force": payload["estimate"].true_force
            for payload in payloads
        },
        **{
            f"{payload['case_id']}_estimated_force": payload["estimate"].estimated_force
            for payload in payloads
        },
        **{
            f"{payload['case_id']}_time": payload["estimate"].time
            for payload in payloads
        },
    )

    gif_path = output_dir / "cosserat_inverse_observer_collision_sensing.gif"
    _draw_case_gif(payloads, gif_path, max_frames=args.max_frames, fps=args.fps)
    logger.info("Saved summary: %s", summary_path)
    logger.info("Saved timeseries: %s", npz_path)
    logger.info("Saved GIF: %s", gif_path)


if __name__ == "__main__":
    main()
