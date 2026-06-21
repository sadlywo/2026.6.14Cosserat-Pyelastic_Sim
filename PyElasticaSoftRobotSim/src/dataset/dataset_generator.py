from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def _metadata_array(config: Dict[str, Any], validation: Dict[str, Any]) -> np.ndarray:
    payload = {
        "config": config,
        "validation": validation,
    }
    return np.array(json.dumps(payload, indent=2), dtype=object)


def save_case_outputs(
    project_root: str | Path,
    run_id: str,
    config: Dict[str, Any],
    ground_truth: Dict[str, np.ndarray],
    imu: Dict[str, np.ndarray],
    strain: Dict[str, np.ndarray],
    validation: Dict[str, Any],
) -> List[str]:
    root = Path(project_root)
    trajectory_path = root / "outputs" / "trajectories" / f"{run_id}_ground_truth.npz"
    imu_path = root / "outputs" / "imu_data" / f"{run_id}_imu.npz"
    strain_path = root / "outputs" / "strain_data" / f"{run_id}_strain.npz"

    gt_to_save = {k: v for k, v in ground_truth.items() if isinstance(v, np.ndarray)}
    gt_to_save["metadata_json"] = _metadata_array(config, validation)
    np.savez_compressed(trajectory_path, **gt_to_save)
    np.savez_compressed(imu_path, **imu)
    np.savez_compressed(strain_path, **strain)
    return [
        str(trajectory_path.relative_to(root)),
        str(imu_path.relative_to(root)),
        str(strain_path.relative_to(root)),
    ]


def save_packaged_dataset(
    project_root: str | Path,
    dataset_id: str,
    cases: List[Dict[str, Any]],
    config: Dict[str, Any],
) -> str:
    root = Path(project_root)
    path = root / "outputs" / "datasets" / f"{dataset_id}.npz"
    np.savez_compressed(
        path,
        dataset_id=np.array(dataset_id),
        config_json=np.array(json.dumps(config, indent=2), dtype=object),
        case_ids=np.asarray([case["run_id"] for case in cases]),
        files=np.asarray([case["files"] for case in cases], dtype=object),
        validation=np.asarray([case["validation"] for case in cases], dtype=object),
    )
    return str(path.relative_to(root))
