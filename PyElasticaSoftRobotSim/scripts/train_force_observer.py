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
from src.force_sensing.calibrated_observer import (
    fit_calibrated_force_observer,
    predict_case_force,
    save_observer,
)
from src.force_sensing.inverse_estimator import summarize_force_estimate
from src.force_sensing.physics_inverse import (
    estimate_contact_force_physics_shape,
    estimate_contact_force_physics_shape_scan,
)
from src.utils.logger import configure_logger


def _load_config_from_ground_truth(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as data:
        payload = json.loads(str(data["metadata_json"].item()))
    return payload.get("config", {})


def _load_case(case_id: str):
    gt_path = PROJECT_ROOT / "outputs" / "trajectories" / f"{case_id}_ground_truth.npz"
    imu_path = PROJECT_ROOT / "outputs" / "imu_data" / f"{case_id}_imu.npz"
    strain_path = PROJECT_ROOT / "outputs" / "strain_data" / f"{case_id}_strain.npz"
    ground_truth = load_ground_truth(gt_path)
    imu = load_sensor_file(imu_path)
    strain = load_sensor_file(strain_path)
    config = _load_config_from_ground_truth(gt_path)
    return ground_truth, imu, strain, config


def _read_manifest(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _plot_summary(rows: list[dict], output_path: Path) -> str:
    import matplotlib.pyplot as plt

    test_rows = [row for row in rows if row["split"] == "test"] or rows
    methods = sorted({row["method"] for row in test_rows})
    colors = {
        "calibrated_observer": "#1f77b4",
        "physics_shape_fusion_static": "#9467bd",
        "physics_shape_fusion_scan_static": "#bcbd22",
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for method in methods:
        method_rows = [row for row in test_rows if row["method"] == method]
        true_peak = np.asarray([float(row["true_peak_force_N"]) for row in method_rows])
        est_peak = np.asarray([float(row["estimated_peak_force_N"]) for row in method_rows])
        rmse = np.asarray([float(row["active_force_rmse_N"]) for row in method_rows])
        direction = np.asarray([float(row["active_direction_mean_error_deg"]) for row in method_rows])
        color = colors.get(method)
        axes[0].scatter(true_peak, est_peak, label=method, color=color)
        axes[1].scatter(true_peak, rmse, label=method, color=color)
        axes[2].scatter(true_peak, direction, label=method, color=color)
    peak_values = [float(row["true_peak_force_N"]) for row in test_rows]
    if peak_values:
        lo, hi = min(peak_values), max(peak_values)
        axes[0].plot([lo, hi], [lo, hi], color="black", ls="--", lw=1.2)
    axes[0].set_title("held-out peak force")
    axes[0].set_xlabel("true peak [N]")
    axes[0].set_ylabel("estimated peak [N]")
    axes[1].set_title("held-out RMSE")
    axes[1].set_xlabel("true peak [N]")
    axes[1].set_ylabel("RMSE [N]")
    axes[2].set_title("held-out direction error")
    axes[2].set_xlabel("true peak [N]")
    axes[2].set_ylabel("error [deg]")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return str(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/test a calibrated force observer from a manifest.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-id", default=None)
    parser.add_argument("--n-lags", type=int, default=4)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--include-physics", action="store_true")
    args = parser.parse_args()

    logger = configure_logger(PROJECT_ROOT, "INFO")
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = PROJECT_ROOT / manifest_path
    manifest = _read_manifest(manifest_path)
    output_id = args.output_id or manifest_path.parent.name
    output_dir = PROJECT_ROOT / "outputs" / "force_sensing" / output_id
    output_dir.mkdir(parents=True, exist_ok=True)

    loaded = {row["case_id"]: _load_case(row["case_id"]) for row in manifest}
    train_ids = [row["case_id"] for row in manifest if row.get("split", "train") == "train"]
    test_ids = [row["case_id"] for row in manifest if row.get("split", "train") == "test"]
    if not train_ids:
        raise RuntimeError("Manifest contains no train cases.")
    if not test_ids:
        logger.warning("Manifest contains no test cases; evaluating on train cases.")
        test_ids = train_ids

    observer = fit_calibrated_force_observer(
        [loaded[case_id] for case_id in train_ids],
        n_lags=args.n_lags,
        ridge=args.ridge,
    )
    model_path = output_dir / "calibrated_force_observer.npz"
    save_observer(model_path, observer, train_ids, test_ids)

    row_by_case = {row["case_id"]: row for row in manifest}
    summary_rows = []
    for split, case_ids in [("train", train_ids), ("test", test_ids)]:
        for case_id in case_ids:
            ground_truth, imu, strain, config = loaded[case_id]
            estimates = [predict_case_force(observer, ground_truth, imu, strain, config)]
            if args.include_physics:
                physics_known, _ = estimate_contact_force_physics_shape(
                    ground_truth,
                    imu,
                    strain,
                    config,
                    source="fusion",
                    dynamic_correction=False,
                )
                physics_scan, _ = estimate_contact_force_physics_shape_scan(
                    ground_truth,
                    imu,
                    strain,
                    config,
                    source="fusion",
                    dynamic_correction=False,
                )
                estimates.extend([physics_known, physics_scan])
            for estimate in estimates:
                summary = summarize_force_estimate(estimate)
                manifest_row = row_by_case[case_id]
                summary_rows.append(
                    {
                        "case_id": case_id,
                        "split": split,
                        "force_N": manifest_row.get("force_N", ""),
                        "position_fraction": manifest_row.get("position_fraction", ""),
                        "direction_x": manifest_row.get("direction_x", ""),
                        "direction_y": manifest_row.get("direction_y", ""),
                        "direction_z": manifest_row.get("direction_z", ""),
                        **summary,
                    }
                )

    summary_path = output_dir / "observer_evaluation_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    figure_path = output_dir / "observer_evaluation_summary.png"
    _plot_summary(summary_rows, figure_path)
    logger.info("Saved model: %s", model_path)
    logger.info("Saved summary: %s", summary_path)
    logger.info("Saved figure: %s", figure_path)


if __name__ == "__main__":
    main()
