from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

import numpy as np

from src.force_sensing.inverse_estimator import (
    ForceEstimate,
    contact_force_profile,
    sensor_feature_matrix,
)


@dataclass(frozen=True)
class CalibratedForceObserver:
    weights: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray
    n_lags: int
    ridge: float

    def predict_features(self, features: np.ndarray) -> np.ndarray:
        normalized = (features - self.feature_mean[None, :]) / self.feature_std[None, :]
        design = np.hstack([np.ones((len(features), 1)), normalized])
        return design @ self.weights


def fit_calibrated_force_observer(
    cases: Iterable[tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], Dict]],
    n_lags: int = 4,
    ridge: float = 1e-3,
) -> CalibratedForceObserver:
    feature_blocks: List[np.ndarray] = []
    label_blocks: List[np.ndarray] = []
    for ground_truth, imu, strain, config in cases:
        feature_blocks.append(sensor_feature_matrix(ground_truth, imu, strain, config, n_lags=n_lags))
        label_blocks.append(contact_force_profile(ground_truth["time"], config.get("trajectory", {})))
    features = np.vstack(feature_blocks)
    labels = np.vstack(label_blocks)
    feature_mean = np.mean(features, axis=0)
    feature_std = np.maximum(np.std(features, axis=0), 1e-9)
    normalized = (features - feature_mean[None, :]) / feature_std[None, :]
    design = np.hstack([np.ones((len(features), 1)), normalized])
    penalty = ridge * np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ labels)
    return CalibratedForceObserver(
        weights=weights,
        feature_mean=feature_mean,
        feature_std=feature_std,
        n_lags=n_lags,
        ridge=ridge,
    )


def predict_case_force(
    observer: CalibratedForceObserver,
    ground_truth: Dict[str, np.ndarray],
    imu: Dict[str, np.ndarray],
    strain: Dict[str, np.ndarray],
    config: Dict,
    name: str = "calibrated_observer",
) -> ForceEstimate:
    features = sensor_feature_matrix(ground_truth, imu, strain, config, n_lags=observer.n_lags)
    estimated = observer.predict_features(features)
    true_force = contact_force_profile(ground_truth["time"], config.get("trajectory", {}))
    contact_fraction = float(config.get("trajectory", {}).get("point_force_node_fraction", 0.75))
    return ForceEstimate(
        name=name,
        time=ground_truth["time"],
        true_force=true_force,
        estimated_force=estimated,
        contact_fraction=contact_fraction,
        contact_arc_length=contact_fraction * float(config["rod"]["length"]),
    )


def save_observer(path, observer: CalibratedForceObserver, train_case_ids: list[str], test_case_ids: list[str]) -> None:
    np.savez_compressed(
        path,
        weights=observer.weights,
        feature_mean=observer.feature_mean,
        feature_std=observer.feature_std,
        n_lags=np.asarray(observer.n_lags),
        ridge=np.asarray(observer.ridge),
        train_case_ids=np.asarray(train_case_ids),
        test_case_ids=np.asarray(test_case_ids),
    )


def load_observer(path) -> CalibratedForceObserver:
    with np.load(path, allow_pickle=True) as data:
        return CalibratedForceObserver(
            weights=data["weights"],
            feature_mean=data["feature_mean"],
            feature_std=data["feature_std"],
            n_lags=int(data["n_lags"]),
            ridge=float(data["ridge"]),
        )
