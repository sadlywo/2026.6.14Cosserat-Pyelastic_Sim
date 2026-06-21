from __future__ import annotations

from typing import Dict

import numpy as np

from src.physics.cosserat_interface import (
    nearest_element_indices,
    nearest_node_indices,
    resolve_sensor_positions,
)
from src.sensors.noise_models import BiasRandomWalk, LowFrequencyDrift, gaussian_noise, random_small_rotation
from src.utils.math_utils import project_to_so3, rotation_from_rotvec


class IMUEmulator:
    def __init__(self, config: Dict, rng: np.random.Generator):
        self.config = config
        self.rng = rng

    def generate(self, ground_truth: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        length = float(ground_truth["node_arc_length"][-1])
        positions_m = resolve_sensor_positions(self.config["arc_length_positions"], length)
        n_sensors = len(positions_m)
        n_time = len(ground_truth["time"])
        node_idx = nearest_node_indices(positions_m, length, ground_truth["position"].shape[-1])
        elem_idx = nearest_element_indices(positions_m, length, ground_truth["rotation"].shape[-1])

        gyro_noise_std = float(self.config.get("gyro_noise_std", 0.0))
        gyro_bias_initial_std = float(self.config.get("gyro_bias_initial_std", 0.0))
        gyro_bias_random_walk_std = float(self.config.get("gyro_bias_random_walk_std", 0.0))
        accel_noise_std = float(self.config.get("accel_noise_std", 0.0))
        accel_drift_std = float(self.config.get("accel_low_frequency_drift_std", 0.0))
        orientation_noise_std = float(self.config.get("orientation_noise_std", 0.0))
        misalignment_std = float(self.config.get("misalignment_std", 0.0))
        gyro_saturation = float(self.config.get("gyro_saturation", np.inf))
        accel_saturation = float(self.config.get("accel_saturation", np.inf))
        orientation_model = str(self.config.get("orientation_model", "ideal_noisy"))
        drift_initial_std = float(self.config.get("orientation_drift_initial_std", 0.0))
        drift_rate_initial_std = float(self.config.get("orientation_drift_rate_initial_std", 0.0))
        drift_rate_random_walk_std = float(self.config.get("orientation_drift_rate_random_walk_std", 0.0))
        angle_random_walk_std = float(self.config.get("orientation_angle_random_walk_std", 0.0))
        roll_pitch_correction_tau_s = float(self.config.get("orientation_roll_pitch_correction_tau_s", 0.0))
        yaw_correction_tau_s = float(self.config.get("orientation_yaw_correction_tau_s", 0.0))

        gyro_bias = BiasRandomWalk(
            gyro_bias_initial_std,
            gyro_bias_random_walk_std,
            shape=(n_sensors, 3),
            rng=self.rng,
        )
        accel_drift = LowFrequencyDrift(accel_drift_std, shape=(n_sensors, 3), rng=self.rng)
        misalignment = np.stack(
            [random_small_rotation(self.rng, misalignment_std) for _ in range(n_sensors)],
            axis=0,
        )
        drift_rotvec = self.rng.normal(0.0, drift_initial_std, size=(n_sensors, 3))
        drift_rate = self.rng.normal(0.0, drift_rate_initial_std, size=(n_sensors, 3))

        orientation = np.zeros((n_time, n_sensors, 3, 3))
        angular_velocity = np.zeros((n_time, n_sensors, 3))
        linear_acceleration = np.zeros((n_time, n_sensors, 3))
        gyro_bias_trace = np.zeros((n_time, n_sensors, 3))
        orientation_drift_trace = np.zeros((n_time, n_sensors, 3))
        orientation_drift_rate_trace = np.zeros((n_time, n_sensors, 3))

        for t in range(n_time):
            if t > 0 and orientation_model in {"ahrs_drift", "realistic_drift"}:
                dt = float(ground_truth["time"][t] - ground_truth["time"][t - 1])
                dt = max(dt, 0.0)
                drift_rate += self.rng.normal(
                    0.0,
                    drift_rate_random_walk_std * np.sqrt(dt),
                    size=drift_rate.shape,
                )
                drift_rotvec += drift_rate * dt
                drift_rotvec += self.rng.normal(
                    0.0,
                    angle_random_walk_std * np.sqrt(dt),
                    size=drift_rotvec.shape,
                )
                if roll_pitch_correction_tau_s > 0.0:
                    correction = np.exp(-dt / roll_pitch_correction_tau_s)
                    drift_rotvec[:, :2] *= correction
                    drift_rate[:, :2] *= correction
                if yaw_correction_tau_s > 0.0:
                    correction = np.exp(-dt / yaw_correction_tau_s)
                    drift_rotvec[:, 2] *= correction
                    drift_rate[:, 2] *= correction

            current_bias = gyro_bias.step()
            current_drift = accel_drift.step()
            gyro_bias_trace[t] = current_bias
            orientation_drift_trace[t] = drift_rotvec
            orientation_drift_rate_trace[t] = drift_rate
            for i in range(n_sensors):
                true_rotation = ground_truth["rotation"][t, :, :, elem_idx[i]]
                drift_rotation = (
                    rotation_from_rotvec(drift_rotvec[i])
                    if orientation_model in {"ahrs_drift", "realistic_drift"}
                    else np.eye(3)
                )
                measured_rotation = (
                    true_rotation
                    @ misalignment[i]
                    @ drift_rotation
                    @ random_small_rotation(self.rng, orientation_noise_std)
                )
                orientation[t, i] = project_to_so3(measured_rotation)

                omega = ground_truth["omega"][t, :, elem_idx[i]]
                omega = omega + current_bias[i] + gaussian_noise(self.rng, gyro_noise_std, 3)
                angular_velocity[t, i] = np.clip(omega, -gyro_saturation, gyro_saturation)

                accel = ground_truth["acceleration"][t, :, node_idx[i]]
                accel = accel + current_drift[i] + gaussian_noise(self.rng, accel_noise_std, 3)
                linear_acceleration[t, i] = np.clip(accel, -accel_saturation, accel_saturation)

        return {
            "time": ground_truth["time"].copy(),
            "arc_length_positions": positions_m,
            "node_indices": node_idx,
            "element_indices": elem_idx,
            "orientation": orientation,
            "angular_velocity": angular_velocity,
            "linear_acceleration": linear_acceleration,
            "gyro_bias": gyro_bias_trace,
            "misalignment": misalignment,
            "orientation_model": np.asarray(orientation_model),
            "orientation_drift_rotvec": orientation_drift_trace,
            "orientation_drift_rate": orientation_drift_rate_trace,
        }
