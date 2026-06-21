from __future__ import annotations

from typing import Dict

import numpy as np

from src.physics.cosserat_interface import nearest_voronoi_indices, resolve_sensor_positions
from src.physics.strain_mapping import curvature_to_gauge_strain, nonlinear_strain_response
from src.sensors.noise_models import gaussian_noise


class StrainSensorEmulator:
    def __init__(self, config: Dict, rng: np.random.Generator):
        self.config = config
        self.rng = rng

    def generate(self, ground_truth: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        length = float(ground_truth["node_arc_length"][-1])
        positions_m = resolve_sensor_positions(self.config["arc_length_positions"], length)
        n_time = len(ground_truth["time"])
        n_sensors = len(positions_m)
        gauge_angles = np.deg2rad(np.asarray(self.config.get("gauge_angles_deg", [0.0]), dtype=float))
        n_gauges = len(gauge_angles)
        kappa = ground_truth["kappa"]
        voronoi_idx = nearest_voronoi_indices(positions_m, length, kappa.shape[-1])

        gauge_radius = float(self.config.get("gauge_radius", 0.01))
        torsion_coupling = float(self.config.get("torsion_coupling", 0.0))
        quadratic = float(self.config.get("nonlinear_quadratic", 0.0))
        cubic = float(self.config.get("nonlinear_cubic", 0.0))
        hysteresis_alpha = float(self.config.get("hysteresis_alpha", 0.0))
        noise_std = float(self.config.get("noise_std", 0.0))
        saturation = float(self.config.get("saturation", 0.0))

        ideal = np.zeros((n_time, n_sensors, n_gauges))
        measured = np.zeros_like(ideal)
        hysteresis_state = np.zeros((n_sensors, n_gauges), dtype=float)

        for t in range(n_time):
            for i in range(n_sensors):
                local_kappa = kappa[t, :, voronoi_idx[i]]
                strain = curvature_to_gauge_strain(
                    local_kappa[None, :],
                    gauge_angles,
                    gauge_radius,
                    torsion_coupling,
                )[0]
                ideal[t, i] = strain
                response = nonlinear_strain_response(strain, quadratic, cubic, saturation)
                hysteresis_state = hysteresis_state.copy()
                hysteresis_state[i] = (
                    hysteresis_alpha * hysteresis_state[i]
                    + (1.0 - hysteresis_alpha) * response
                )
                measured[t, i] = hysteresis_state[i] + gaussian_noise(self.rng, noise_std, n_gauges)
                if saturation > 0.0:
                    measured[t, i] = np.clip(measured[t, i], -saturation, saturation)

        return {
            "time": ground_truth["time"].copy(),
            "arc_length_positions": positions_m,
            "voronoi_indices": voronoi_idx,
            "gauge_angles_rad": gauge_angles,
            "ideal_strain": ideal,
            "measured_strain": measured,
        }
