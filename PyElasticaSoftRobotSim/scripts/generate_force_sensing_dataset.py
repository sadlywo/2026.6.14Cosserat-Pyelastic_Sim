from __future__ import annotations

import argparse
import copy
import csv
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
        norm = float(np.linalg.norm(values))
        if norm < 1e-12:
            raise ValueError("Direction cannot be zero")
        directions.append((np.asarray(values) / norm).tolist())
    return directions


def _case_id(output_id: str, force: float, position: float, direction_index: int) -> str:
    return f"{output_id}_f{int(round(force * 1000)):04d}mN_p{int(round(position * 100)):02d}_d{direction_index:02d}"


def _split_name(force_index: int, position_index: int, direction_index: int, test_mod: int) -> str:
    if test_mod <= 1:
        return "train"
    return "test" if (force_index + 2 * position_index + 3 * direction_index) % test_mod == 0 else "train"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a hanging-contact force-sensing dataset.")
    parser.add_argument("--output-id", default="force_dataset")
    parser.add_argument("--forces", default="0.5,1,2,5", help="Comma-separated peak forces in N.")
    parser.add_argument("--positions", default="0.45,0.65,0.85", help="Comma-separated contact fractions.")
    parser.add_argument(
        "--directions",
        default="1,0,0;0,1,0;1,1,0;-1,0.5,0",
        help="Semicolon-separated force directions.",
    )
    parser.add_argument("--test-mod", type=int, default=4, help="Deterministic split modulus; <=1 makes all train.")
    parser.add_argument("--final-time", type=float, default=3.0)
    parser.add_argument("--time-step", type=float, default=5e-5)
    parser.add_argument("--callback-skip", type=int, default=200)
    parser.add_argument("--rod-length", type=float, default=0.2)
    parser.add_argument("--rod-radius", type=float, default=0.02)
    parser.add_argument("--rod-density", type=float, default=1080.0)
    parser.add_argument("--contact-center-time", type=float, default=1.4)
    parser.add_argument("--contact-duration", type=float, default=0.9)
    parser.add_argument("--no-run-existing", action="store_true", help="Skip cases whose trajectory file already exists.")
    args = parser.parse_args()

    logger = configure_logger(PROJECT_ROOT, "INFO")
    base_config = load_project_config(PROJECT_ROOT)
    forces = _parse_float_list(args.forces)
    positions = _parse_float_list(args.positions)
    directions = _parse_directions(args.directions)

    manifest_rows = []
    for force_index, force in enumerate(forces):
        for position_index, position in enumerate(positions):
            for direction_index, direction in enumerate(directions):
                run_id = _case_id(args.output_id, force, position, direction_index)
                split = _split_name(force_index, position_index, direction_index, args.test_mod)
                trajectory_path = PROJECT_ROOT / "outputs" / "trajectories" / f"{run_id}_ground_truth.npz"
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
                config["imu"]["arc_length_positions"] = [0.2, 0.55, 0.9]
                config["trajectory"]["experiment_type"] = "hanging_contact"
                config["trajectory"]["contact_force_magnitude"] = force
                config["trajectory"]["contact_force_direction"] = direction
                config["trajectory"]["point_force_node_fraction"] = position
                config["trajectory"]["contact_center_time"] = args.contact_center_time
                config["trajectory"]["contact_duration"] = args.contact_duration
                config["trajectory"]["gravity"] = [0.0, 0.0, -9.81]

                if args.no_run_existing and trajectory_path.exists():
                    logger.info("Skipping existing %s", run_id)
                else:
                    logger.info("Running %s | force=%.3f N | pos=%.2f | dir=%s | split=%s", run_id, force, position, direction, split)
                    run_simulation_case(PROJECT_ROOT, config, run_id=run_id, save_outputs=True)

                manifest_rows.append(
                    {
                        "case_id": run_id,
                        "split": split,
                        "force_N": force,
                        "position_fraction": position,
                        "direction_x": direction[0],
                        "direction_y": direction[1],
                        "direction_z": direction[2],
                    }
                )

    output_dir = PROJECT_ROOT / "outputs" / "force_sensing" / args.output_id
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)
    logger.info("Saved manifest: %s", manifest_path)


if __name__ == "__main__":
    main()
