from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.ground_truth_extractor import load_ground_truth, load_sensor_file
from src.utils.config import load_project_config
from src.utils.logger import configure_logger, update_project_state
from src.visualization.trajectory_viewer import create_default_figures


def _latest_file(directory: Path, pattern: str) -> Path:
    files = sorted(directory.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        raise FileNotFoundError(f"No files matching {pattern} in {directory}")
    return files[0]


def main() -> None:
    config = load_project_config(PROJECT_ROOT)
    logger = configure_logger(PROJECT_ROOT, config.get("logging", {}).get("level", "INFO"))

    gt_path = _latest_file(PROJECT_ROOT / "outputs" / "trajectories", "*_ground_truth.npz")
    run_id = gt_path.name.replace("_ground_truth.npz", "")
    imu_path = PROJECT_ROOT / "outputs" / "imu_data" / f"{run_id}_imu.npz"
    strain_path = PROJECT_ROOT / "outputs" / "strain_data" / f"{run_id}_strain.npz"

    ground_truth = load_ground_truth(gt_path)
    imu = load_sensor_file(imu_path) if imu_path.exists() else None
    strain = load_sensor_file(strain_path) if strain_path.exists() else None

    files = create_default_figures(PROJECT_ROOT, run_id, ground_truth, imu, strain)
    update_project_state(
        PROJECT_ROOT,
        {
            "simulation_version": "0.1.0",
            "run_id": f"visualize_{run_id}",
            "engine": "elastica/PyElastica",
            "config": config,
            "files": files,
        },
    )
    logger.info("Visualized run_id=%s", run_id)
    for file in files:
        logger.info("Figure: %s", file)


if __name__ == "__main__":
    main()
