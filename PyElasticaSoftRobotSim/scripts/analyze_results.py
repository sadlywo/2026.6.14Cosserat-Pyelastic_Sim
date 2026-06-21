from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_project_config
from src.utils.logger import configure_logger


def summarize_case(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as data:
        position = data["position"]
        tip = position[:, :, -1]
        tip_lateral = np.linalg.norm(tip[:, :2] - tip[0, :2], axis=1)
        centerline_lateral = np.linalg.norm(
            position[:, :2, :] - position[0, :2, :][None, :, :],
            axis=1,
        )
        curvature = np.linalg.norm(data["kappa"][:, :2, :], axis=1)
        time = data["time"]

    return {
        "case": path.name.replace("_ground_truth.npz", ""),
        "frames": int(len(time)),
        "duration_s": float(time[-1] - time[0]) if len(time) else 0.0,
        "max_tip_lateral_m": float(np.max(tip_lateral)),
        "max_centerline_lateral_m": float(np.max(centerline_lateral)),
        "max_curvature_1_per_m": float(np.max(curvature)),
        "mean_curvature_1_per_m": float(np.mean(curvature)),
        "tip_path_length_m": float(np.sum(np.linalg.norm(np.diff(tip, axis=0), axis=1)))
        if len(tip) > 1
        else 0.0,
    }


def main() -> None:
    config = load_project_config(PROJECT_ROOT)
    logger = configure_logger(PROJECT_ROOT, config.get("logging", {}).get("level", "INFO"))
    files = sorted((PROJECT_ROOT / "outputs" / "trajectories").glob("*_ground_truth.npz"))
    if not files:
        raise FileNotFoundError("No ground-truth trajectory files found.")

    rows = [summarize_case(path) for path in files]
    summary_path = PROJECT_ROOT / "outputs" / "datasets" / "trajectory_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    logger.info("Wrote %s", summary_path.relative_to(PROJECT_ROOT))
    for row in rows[-6:]:
        logger.info(
            "%s | frames=%d | max_tip=%.3f m | max_curvature=%.3f 1/m",
            row["case"],
            row["frames"],
            row["max_tip_lateral_m"],
            row["max_curvature_1_per_m"],
        )


if __name__ == "__main__":
    main()
