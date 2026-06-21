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


def _load_config_and_validation(case_id: str) -> tuple[dict, dict]:
    path = PROJECT_ROOT / "outputs" / "trajectories" / f"{case_id}_ground_truth.npz"
    with np.load(path, allow_pickle=True) as data:
        payload = json.loads(str(data["metadata_json"].item()))
    return payload.get("config", {}), payload.get("validation", {})


def _load_rows(case_id: str) -> list[dict]:
    path = PROJECT_ROOT / "outputs" / "force_sensing" / case_id / "force_estimation_summary.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _aggregate(cases: list[str]) -> list[dict]:
    rows = []
    for case_id in cases:
        config, validation = _load_config_and_validation(case_id)
        force = float(config.get("trajectory", {}).get("contact_force_magnitude", np.nan))
        max_abs_strain = float(validation.get("max_abs_strain", np.nan))
        max_abs_gyro = float(validation.get("max_abs_gyro", np.nan))
        for row in _load_rows(case_id):
            rows.append(
                {
                    "case_id": case_id,
                    "contact_force_N": force,
                    "max_abs_strain": max_abs_strain,
                    "max_abs_gyro_rad_s": max_abs_gyro,
                    **row,
                }
            )
    return rows


def _plot(rows: list[dict], output_path: Path) -> str:
    import matplotlib.pyplot as plt

    methods = sorted({row["method"] for row in rows})
    color_by_method = {
        "strain": "#ff7f0e",
        "imu": "#2ca02c",
        "fusion": "#8c564b",
        "calibrated_sensor_linear": "#1f77b4",
    }
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax_peak, ax_rmse, ax_dir, ax_signal = axes.ravel()

    forces = sorted({float(row["contact_force_N"]) for row in rows})
    strain_signal = []
    gyro_signal = []
    for force in forces:
        force_rows = [row for row in rows if float(row["contact_force_N"]) == force]
        strain_signal.append(float(force_rows[0]["max_abs_strain"]))
        gyro_signal.append(float(force_rows[0]["max_abs_gyro_rad_s"]))

    for method in methods:
        method_rows = sorted(
            [row for row in rows if row["method"] == method],
            key=lambda item: float(item["contact_force_N"]),
        )
        x = np.asarray([float(row["contact_force_N"]) for row in method_rows])
        peak = np.asarray([float(row["estimated_peak_force_N"]) for row in method_rows])
        rmse = np.asarray([float(row["active_force_rmse_N"]) for row in method_rows])
        direction = np.asarray([float(row["active_direction_mean_error_deg"]) for row in method_rows])
        label = method.replace("_", " ")
        color = color_by_method.get(method)
        ax_peak.plot(x, peak, marker="o", color=color, label=label)
        ax_rmse.plot(x, rmse, marker="o", color=color, label=label)
        ax_dir.plot(x, direction, marker="o", color=color, label=label)

    ax_peak.plot(forces, forces, color="black", lw=1.5, ls="--", label="ideal")
    ax_peak.set_title("peak force")
    ax_peak.set_xlabel("true peak force [N]")
    ax_peak.set_ylabel("estimated peak force [N]")
    ax_peak.grid(True, alpha=0.3)
    ax_peak.legend(fontsize=7)

    ax_rmse.set_title("active-window force RMSE")
    ax_rmse.set_xlabel("true peak force [N]")
    ax_rmse.set_ylabel("RMSE [N]")
    ax_rmse.grid(True, alpha=0.3)

    ax_dir.set_title("mean direction error")
    ax_dir.set_xlabel("true peak force [N]")
    ax_dir.set_ylabel("direction error [deg]")
    ax_dir.grid(True, alpha=0.3)

    ax_signal.plot(forces, strain_signal, marker="s", color="#ff7f0e", label="max |strain|")
    ax_signal_twin = ax_signal.twinx()
    ax_signal_twin.plot(forces, gyro_signal, marker="o", color="#2ca02c", label="max |gyro|")
    ax_signal.set_title("sensor response grows with force")
    ax_signal.set_xlabel("true peak force [N]")
    ax_signal.set_ylabel("max |strain|", color="#ff7f0e")
    ax_signal_twin.set_ylabel("max |gyro| [rad/s]", color="#2ca02c")
    ax_signal.grid(True, alpha=0.3)

    fig.suptitle("Hanging contact force sweep")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return str(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize multiple hanging-contact force estimation cases.")
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--output-id", default="force_sweep")
    args = parser.parse_args()

    rows = _aggregate(args.cases)
    output_dir = PROJECT_ROOT / "outputs" / "force_sensing" / args.output_id
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "force_sweep_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    figure_path = output_dir / "force_sweep_summary.png"
    _plot(rows, figure_path)
    print(csv_path)
    print(figure_path)


if __name__ == "__main__":
    main()
