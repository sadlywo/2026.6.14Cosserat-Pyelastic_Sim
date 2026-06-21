from __future__ import annotations

import argparse
import copy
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
from src.force_sensing.inverse_estimator import summarize_force_estimate
from src.simulation.rod_system import run_simulation_case
from src.utils.config import load_project_config
from src.utils.logger import configure_logger


def _parse_float_list(text: str) -> list[float]:
    return [float(item.strip()) for item in text.split(",") if item.strip()]


def _parse_directions(text: str) -> list[list[float]]:
    directions = []
    for item in text.split(";"):
        values = [float(part.strip()) for part in item.split(",") if part.strip()]
        if len(values) != 3:
            raise ValueError(f"Direction must have 3 values: {item}")
        vector = np.asarray(values, dtype=float)
        norm = float(np.linalg.norm(vector))
        if norm < 1e-12:
            raise ValueError("Direction cannot be zero")
        directions.append((vector / norm).tolist())
    return directions


def _case_id(output_id: str, contact_class: str, position: float, direction_index: int, force: float) -> str:
    return (
        f"{output_id}_{contact_class}_"
        f"p{int(round(position * 1000)):03d}_"
        f"d{direction_index:02d}_"
        f"f{int(round(force * 1000)):04d}mN"
    )


def _trajectory_path(case_id: str) -> Path:
    return PROJECT_ROOT / "outputs" / "trajectories" / f"{case_id}_ground_truth.npz"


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
    ground_truth = load_ground_truth(gt_path)
    imu = load_sensor_file(imu_path)
    strain = load_sensor_file(strain_path)
    config = _load_config_from_ground_truth(gt_path) or load_project_config(PROJECT_ROOT)
    return ground_truth, imu, strain, config


def _build_case_config(base_config: dict, args: argparse.Namespace, position: float, direction: list[float]) -> dict:
    config = copy.deepcopy(base_config)
    config["simulation"]["final_time"] = args.final_time
    config["simulation"]["time_step"] = args.time_step
    config["simulation"]["callback_skip"] = args.callback_skip
    config["dataset"]["include_visualization"] = False

    config["rod"]["length"] = args.rod_length
    config["rod"]["radius"] = args.rod_radius
    config["rod"]["density"] = args.rod_density
    config["rod"]["start"] = [0.0, 0.0, 0.0]
    config["rod"]["direction"] = [0.0, 0.0, -1.0]
    config["rod"]["normal"] = [0.0, 1.0, 0.0]
    config["strain"]["gauge_radius"] = args.rod_radius
    config["strain"]["arc_length_positions"] = args.on_strain_positions
    config["imu"]["arc_length_positions"] = [0.2, 0.55, 0.9]

    config["trajectory"]["experiment_type"] = "hanging_contact"
    config["trajectory"]["contact_force_magnitude"] = args.force
    config["trajectory"]["contact_force_direction"] = direction
    config["trajectory"]["point_force_node_fraction"] = position
    config["trajectory"]["contact_center_time"] = args.contact_center_time
    config["trajectory"]["contact_duration"] = args.contact_duration
    config["trajectory"]["gravity"] = [0.0, 0.0, -9.81]
    return config


def _direction_label(direction: list[float]) -> str:
    vector = np.asarray(direction, dtype=float)
    if abs(vector[0] - 1.0) < 1e-6 and abs(vector[1]) < 1e-6:
        return "+x"
    if abs(vector[1] - 1.0) < 1e-6 and abs(vector[0]) < 1e-6:
        return "+y"
    return f"({vector[0]:.2f},{vector[1]:.2f})"


def _plot_summary(rows: list[dict], output_base: Path, strain_positions: list[float]) -> None:
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.size"] = 8
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.linewidth"] = 0.8
    plt.rcParams["legend.frameon"] = False

    metrics = [
        ("estimated_peak_force_N", "peak force estimate [N]", "a"),
        ("active_force_rmse_N", "active RMSE [N]", "b"),
        ("active_direction_mean_error_deg", "direction error [deg]", "c"),
        ("position_error_mm", "position error [mm]", "d"),
    ]
    class_style = {
        "on-strain": ("#0F4D92", "o", "on strain gauge"),
        "off-strain": ("#D55E00", "s", "between gauges"),
    }
    direction_offsets = {
        "+x": -0.006,
        "+y": 0.0,
        "(0.71,0.71)": 0.006,
    }

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.9), sharex=True)
    for ax, (key, ylabel, panel) in zip(axes.ravel(), metrics):
        for strain_position in strain_positions:
            ax.axvline(strain_position, color="#C9C9C9", lw=0.8, ls=(0, (2, 2)), zorder=0)
        for contact_class, (color, marker, label) in class_style.items():
            class_rows = [row for row in rows if row["contact_class"] == contact_class]
            for direction in sorted({row["direction_label"] for row in class_rows}):
                sub = [row for row in class_rows if row["direction_label"] == direction]
                x = np.asarray([float(row["position_fraction"]) for row in sub])
                y = np.asarray([float(row[key]) for row in sub])
                offset = direction_offsets.get(direction, 0.0)
                ax.scatter(
                    x + offset,
                    y,
                    s=24,
                    color=color,
                    marker=marker,
                    edgecolor="white",
                    linewidth=0.6,
                    alpha=0.92,
                    label=label if direction == sorted({row["direction_label"] for row in class_rows})[0] else None,
                )
        if key == "estimated_peak_force_N":
            force_levels = sorted({float(row["force_N"]) for row in rows})
            for force_level in force_levels:
                ax.axhline(force_level, color="#303030", lw=0.8, ls="--", alpha=0.60)
        ax.text(-0.12, 1.04, panel, transform=ax.transAxes, fontweight="bold", fontsize=10)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.22)
    axes[-1, 0].set_xlabel("contact position s/L")
    axes[-1, 1].set_xlabel("contact position s/L")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.52, 1.01))
    fig.suptitle(
        "Contact force sensing at strain-gauge and inter-gauge positions",
        y=1.055,
        fontsize=10,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run and evaluate on/off-strain contact-position scans.")
    parser.add_argument("--output-id", default="force_position_scan_40mm20cm_v1")
    parser.add_argument("--force", type=float, default=5.0)
    parser.add_argument("--on-strain-positions", default="0.15,0.35,0.55,0.75,0.90")
    parser.add_argument("--off-strain-positions", default="0.25,0.45,0.65,0.825,0.95")
    parser.add_argument("--directions", default="1,0,0;0,1,0;1,1,0")
    parser.add_argument("--final-time", type=float, default=3.0)
    parser.add_argument("--time-step", type=float, default=5e-5)
    parser.add_argument("--callback-skip", type=int, default=200)
    parser.add_argument("--rod-length", type=float, default=0.2)
    parser.add_argument("--rod-radius", type=float, default=0.02)
    parser.add_argument("--rod-density", type=float, default=1080.0)
    parser.add_argument("--contact-center-time", type=float, default=1.4)
    parser.add_argument("--contact-duration", type=float, default=0.9)
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--no-sim", action="store_true", help="Only evaluate cases that already exist.")
    args = parser.parse_args()

    logger = configure_logger(PROJECT_ROOT, "INFO")
    args.on_strain_positions = _parse_float_list(args.on_strain_positions)
    args.off_strain_positions = _parse_float_list(args.off_strain_positions)
    directions = _parse_directions(args.directions)
    base_config = load_project_config(PROJECT_ROOT)

    position_specs = [("on-strain", position) for position in args.on_strain_positions]
    position_specs.extend(("off-strain", position) for position in args.off_strain_positions)

    manifest_rows = []
    summary_rows = []
    for contact_class, position in position_specs:
        for direction_index, direction in enumerate(directions):
            case_id = _case_id(args.output_id, contact_class, position, direction_index, args.force)
            trajectory_path = _trajectory_path(case_id)
            config = _build_case_config(base_config, args, position, direction)
            if args.no_sim and not trajectory_path.exists():
                raise FileNotFoundError(f"Missing existing trajectory for --no-sim: {trajectory_path}")
            if not args.no_sim and (args.force_rerun or not trajectory_path.exists()):
                logger.info(
                    "Running %s | class=%s | s/L=%.3f | direction=%s",
                    case_id,
                    contact_class,
                    position,
                    _direction_label(direction),
                )
                run_simulation_case(PROJECT_ROOT, config, run_id=case_id, save_outputs=True)
            else:
                logger.info("Using existing %s", case_id)

            manifest_rows.append(
                {
                    "case_id": case_id,
                    "split": "scan",
                    "contact_class": contact_class,
                    "force_N": args.force,
                    "position_fraction": position,
                    "direction_label": _direction_label(direction),
                    "direction_x": direction[0],
                    "direction_y": direction[1],
                    "direction_z": direction[2],
                }
            )

            ground_truth, imu, strain, config = _load_case(case_id)
            estimate, diagnostics = estimate_contact_force_cosserat_observer(
                ground_truth,
                imu,
                strain,
                config,
                source="fusion",
                scan_contact=True,
            )
            summary = summarize_force_estimate(estimate)
            length = float(config["rod"]["length"])
            position_error_mm = abs(estimate.contact_fraction - position) * length * 1000.0
            summary_rows.append(
                {
                    "case_id": case_id,
                    "contact_class": contact_class,
                    "force_N": args.force,
                    "position_fraction": position,
                    "estimated_position_fraction": estimate.contact_fraction,
                    "position_error_mm": position_error_mm,
                    "direction_label": _direction_label(direction),
                    "direction_x": direction[0],
                    "direction_y": direction[1],
                    "direction_z": direction[2],
                    "modal_mass": diagnostics.modal_mass,
                    "modal_damping": diagnostics.modal_damping,
                    **summary,
                }
            )

    output_dir = PROJECT_ROOT / "outputs" / "force_sensing" / args.output_id
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    summary_path = output_dir / "position_scan_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    _plot_summary(summary_rows, output_dir / "position_scan_summary", args.on_strain_positions)

    for contact_class in ["on-strain", "off-strain"]:
        rows = [row for row in summary_rows if row["contact_class"] == contact_class]
        mean_rmse = float(np.mean([float(row["active_force_rmse_N"]) for row in rows]))
        mean_direction = float(np.mean([float(row["active_direction_mean_error_deg"]) for row in rows]))
        mean_position = float(np.mean([float(row["position_error_mm"]) for row in rows]))
        logger.info(
            "%s | mean RMSE %.3f N | mean direction %.2f deg | mean position %.2f mm",
            contact_class,
            mean_rmse,
            mean_direction,
            mean_position,
        )
    logger.info("Saved manifest: %s", manifest_path)
    logger.info("Saved summary: %s", summary_path)
    logger.info("Saved figure base: %s", output_dir / "position_scan_summary")


if __name__ == "__main__":
    main()
