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
from src.reconstruction.baselines import run_reconstruction_suite
from src.reconstruction.evaluation import per_frame_metrics, summarize_reconstruction
from src.utils.config import load_project_config
from src.utils.logger import configure_logger, update_project_state


def _latest_file(directory: Path, pattern: str) -> Path:
    files = sorted(directory.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        raise FileNotFoundError(f"No files matching {pattern} in {directory}")
    return files[0]


def _load_config_from_ground_truth(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as data:
        if "metadata_json" in data.files:
            raw = data["metadata_json"].item()
            return json.loads(str(raw)).get("config", {})
    return {}


def _plot_errors(case_id: str, metric_by_method: dict, output_path: Path) -> str:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for method, metrics in metric_by_method.items():
        time = metrics["time"]
        axes[0].plot(time, metrics["tip_error"] * 1000.0, label=method)
        axes[1].plot(time, metrics["centerline_rmse"] * 1000.0, label=method)
        axes[2].plot(time, np.rad2deg(metrics["orientation_mean_rad"]), label=method)
    axes[0].set_ylabel("tip error [mm]")
    axes[1].set_ylabel("centerline RMSE [mm]")
    axes[2].set_ylabel("mean orientation [deg]")
    axes[2].set_xlabel("time [s]")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle(f"Reconstruction error comparison: {case_id}")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return str(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate reconstruction baselines.")
    parser.add_argument("--case", default=None, help="Case id without '_ground_truth.npz'. Defaults to latest.")
    parser.add_argument("--no-optimized", action="store_true", help="Skip optimized fusion.")
    parser.add_argument("--optimized-stride", type=int, default=1, help="Run optimized fusion every N frames.")
    parser.add_argument("--tip-threshold-mm", type=float, default=20.0)
    parser.add_argument("--centerline-threshold-mm", type=float, default=15.0)
    parser.add_argument("--orientation-threshold-deg", type=float, default=5.0)
    args = parser.parse_args()

    base_config = load_project_config(PROJECT_ROOT)
    logger = configure_logger(PROJECT_ROOT, base_config.get("logging", {}).get("level", "INFO"))

    trajectory_dir = PROJECT_ROOT / "outputs" / "trajectories"
    if args.case:
        gt_path = trajectory_dir / f"{args.case}_ground_truth.npz"
    else:
        gt_path = _latest_file(trajectory_dir, "*_ground_truth.npz")
    if not gt_path.exists():
        raise FileNotFoundError(gt_path)

    case_id = gt_path.name.replace("_ground_truth.npz", "")
    imu_path = PROJECT_ROOT / "outputs" / "imu_data" / f"{case_id}_imu.npz"
    strain_path = PROJECT_ROOT / "outputs" / "strain_data" / f"{case_id}_strain.npz"
    ground_truth = load_ground_truth(gt_path)
    imu = load_sensor_file(imu_path)
    strain = load_sensor_file(strain_path)
    run_config = _load_config_from_ground_truth(gt_path) or base_config

    logger.info("Evaluating reconstruction baselines for %s", case_id)
    results = run_reconstruction_suite(
        ground_truth,
        imu,
        strain,
        run_config["strain"],
        include_optimized=not args.no_optimized,
        optimized_stride=max(1, args.optimized_stride),
    )

    summaries = [
        summarize_reconstruction(
            result,
            ground_truth,
            tip_threshold_m=args.tip_threshold_mm / 1000.0,
            centerline_threshold_m=args.centerline_threshold_mm / 1000.0,
            orientation_threshold_deg=args.orientation_threshold_deg,
        )
        for result in results
    ]

    output_dir = PROJECT_ROOT / "outputs" / "datasets"
    csv_path = output_dir / f"{case_id}_reconstruction_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    metrics = {result.name: per_frame_metrics(result, ground_truth) for result in results}
    npz_path = output_dir / f"{case_id}_reconstruction_metrics.npz"
    np.savez_compressed(
        npz_path,
        summaries=np.asarray(summaries, dtype=object),
        **{f"{name}_{key}": value for name, metric in metrics.items() for key, value in metric.items()},
    )
    figure_path = PROJECT_ROOT / "outputs" / "figures" / f"{case_id}_reconstruction_errors.png"
    _plot_errors(case_id, metrics, figure_path)

    files = [
        str(csv_path.relative_to(PROJECT_ROOT)),
        str(npz_path.relative_to(PROJECT_ROOT)),
        str(figure_path.relative_to(PROJECT_ROOT)),
    ]
    update_project_state(
        PROJECT_ROOT,
        {
            "simulation_version": "0.1.0",
            "run_id": f"reconstruction_{case_id}",
            "engine": "elastica/PyElastica",
            "config": run_config,
            "files": files,
        },
    )

    for row in summaries:
        logger.info(
            "%s | accurate %.3f / %.3f s | tip mean %.2f mm | centerline %.2f mm | orient %.2f deg",
            row["method"],
            row["max_accurate_duration_s"],
            row["duration_s"],
            1000.0 * row["tip_error_mean_m"],
            1000.0 * row["centerline_rmse_mean_m"],
            row["orientation_mean_deg"],
        )
    logger.info("Saved %s", files)


if __name__ == "__main__":
    main()
