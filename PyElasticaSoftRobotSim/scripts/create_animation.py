from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.ground_truth_extractor import load_ground_truth
from src.utils.config import load_project_config
from src.utils.logger import configure_logger, update_project_state
from src.visualization.trajectory_viewer import create_centerline_gif


def _latest_file(directory: Path, pattern: str) -> Path:
    files = sorted(directory.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        raise FileNotFoundError(f"No files matching {pattern} in {directory}")
    return files[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a GIF animation from a saved trajectory.")
    parser.add_argument("--case", default=None, help="Case id without '_ground_truth.npz'. Defaults to latest.")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--max-frames", type=int, default=90)
    args = parser.parse_args()

    config = load_project_config(PROJECT_ROOT)
    logger = configure_logger(PROJECT_ROOT, config.get("logging", {}).get("level", "INFO"))

    trajectory_dir = PROJECT_ROOT / "outputs" / "trajectories"
    if args.case:
        gt_path = trajectory_dir / f"{args.case}_ground_truth.npz"
        if not gt_path.exists():
            raise FileNotFoundError(gt_path)
    else:
        gt_path = _latest_file(trajectory_dir, "*_ground_truth.npz")

    run_id = gt_path.name.replace("_ground_truth.npz", "")
    ground_truth = load_ground_truth(gt_path)
    gif_path = PROJECT_ROOT / "outputs" / "figures" / f"{run_id}_animation.gif"
    create_centerline_gif(ground_truth, gif_path, fps=args.fps, max_frames=args.max_frames)

    rel_path = str(gif_path.relative_to(PROJECT_ROOT))
    update_project_state(
        PROJECT_ROOT,
        {
            "simulation_version": "0.1.0",
            "run_id": f"animation_{run_id}",
            "engine": "elastica/PyElastica",
            "config": config,
            "files": [rel_path],
        },
    )
    logger.info("GIF animation saved: %s", rel_path)


if __name__ == "__main__":
    main()
