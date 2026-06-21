from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.simulation.rod_system import run_simulation_case
from src.utils.config import load_project_config
from src.utils.logger import configure_logger, update_project_state
from src.visualization.trajectory_viewer import create_default_figures


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one PyElastica soft robot simulation.")
    parser.add_argument("--run-id", default=None, help="Optional output case id.")
    parser.add_argument("--final-time", type=float, default=None, help="Override simulation.final_time.")
    parser.add_argument("--time-step", type=float, default=None, help="Override simulation.time_step.")
    parser.add_argument("--callback-skip", type=int, default=None, help="Override simulation.callback_skip.")
    parser.add_argument(
        "--experiment-type",
        default=None,
        choices=["free_motion", "actuation_driven", "external_disturbance", "hanging_contact"],
    )
    parser.add_argument("--amplitude", type=float, default=None, help="Override trajectory.amplitude.")
    parser.add_argument("--frequency-hz", type=float, default=None, help="Override trajectory.frequency_hz.")
    parser.add_argument("--rod-length", type=float, default=None, help="Override rod.length in m.")
    parser.add_argument("--rod-radius", type=float, default=None, help="Override rod.radius in m.")
    parser.add_argument("--rod-density", type=float, default=None, help="Override rod.density in kg/m^3.")
    parser.add_argument("--youngs-modulus", type=float, default=None, help="Override rod.youngs_modulus in Pa.")
    parser.add_argument("--shear-modulus", type=float, default=None, help="Override rod.shear_modulus in Pa.")
    parser.add_argument("--damping", type=float, default=None, help="Override rod.damping_coefficient.")
    parser.add_argument("--rod-start", default=None, help="Comma-separated rod start point, e.g. 0,0,0.")
    parser.add_argument("--rod-direction", default=None, help="Comma-separated rod direction, e.g. 0,0,-1.")
    parser.add_argument("--rod-normal", default=None, help="Comma-separated rod normal, e.g. 0,1,0.")
    parser.add_argument("--strain-gauge-radius", type=float, default=None, help="Override strain.gauge_radius in m.")
    parser.add_argument(
        "--imu-positions",
        default=None,
        help="Comma-separated IMU arc-length positions, e.g. 0.25,0.55,0.9.",
    )
    parser.add_argument(
        "--strain-positions",
        default=None,
        help="Comma-separated strain sensor arc-length positions, e.g. 0.15,0.35,0.55,0.75,0.9.",
    )
    parser.add_argument(
        "--imu-profile",
        default=None,
        choices=["icm42688p_calibrated", "icm42688p_uncalibrated"],
        help="Apply a named IMU parameter profile.",
    )
    parser.add_argument(
        "--orientation-model",
        default=None,
        choices=["ideal_noisy", "ahrs_drift", "realistic_drift"],
        help="Override IMU orientation output model.",
    )
    parser.add_argument(
        "--orientation-drift-rate",
        type=float,
        default=None,
        help="Override orientation_drift_rate_initial_std in rad/s.",
    )
    parser.add_argument(
        "--orientation-drift-rw",
        type=float,
        default=None,
        help="Override orientation_drift_rate_random_walk_std in rad/s/sqrt(s).",
    )
    parser.add_argument(
        "--orientation-yaw-correction-tau",
        type=float,
        default=None,
        help="Override yaw correction time constant in seconds; 0 disables yaw correction.",
    )
    parser.add_argument("--contact-force", type=float, default=None, help="Hanging-contact peak force in N.")
    parser.add_argument("--contact-direction", default=None, help="Comma-separated contact force direction.")
    parser.add_argument("--contact-node-fraction", type=float, default=None, help="Contact location as fraction of rod length.")
    parser.add_argument("--contact-center-time", type=float, default=None, help="Half-sine contact center time in s.")
    parser.add_argument("--contact-duration", type=float, default=None, help="Half-sine contact duration in s.")
    parser.add_argument("--gravity", default=None, help="Comma-separated gravity vector, e.g. 0,0,-9.81.")
    parser.add_argument("--no-figures", action="store_true", help="Skip PNG figure generation.")
    return parser.parse_args()


def _parse_position_list(text: str) -> list[float]:
    positions = [float(part.strip()) for part in text.split(",") if part.strip()]
    if not positions:
        raise ValueError("At least one sensor position must be provided.")
    return positions


def _parse_vector(text: str, length: int = 3) -> list[float]:
    values = [float(part.strip()) for part in text.split(",") if part.strip()]
    if len(values) != length:
        raise ValueError(f"Expected {length} comma-separated values, got {values}")
    return values


def _apply_imu_profile(config: dict, profile: str) -> None:
    profiles = {
        "icm42688p_calibrated": {
            "imu_profile": "icm42688p_calibrated",
            "gyro_noise_std": 0.00049,
            "gyro_bias_initial_std": 0.00087,
            "gyro_bias_random_walk_std": 0.00001,
            "accel_noise_std": 0.0069,
            "accel_low_frequency_drift_std": 0.003,
            "orientation_model": "ahrs_drift",
            "orientation_noise_std": 0.002,
            "orientation_drift_initial_std": 0.003,
            "orientation_drift_rate_initial_std": 0.00087,
            "orientation_drift_rate_random_walk_std": 0.00002,
            "orientation_angle_random_walk_std": 0.00025,
            "orientation_roll_pitch_correction_tau_s": 6.0,
            "orientation_yaw_correction_tau_s": 0.0,
        },
        "icm42688p_uncalibrated": {
            "imu_profile": "icm42688p_uncalibrated",
            "gyro_noise_std": 0.00049,
            "gyro_bias_initial_std": 0.00291,
            "gyro_bias_random_walk_std": 0.00001,
            "accel_noise_std": 0.0069,
            "accel_low_frequency_drift_std": 0.003,
            "orientation_model": "ahrs_drift",
            "orientation_noise_std": 0.002,
            "orientation_drift_initial_std": 0.005,
            "orientation_drift_rate_initial_std": 0.00291,
            "orientation_drift_rate_random_walk_std": 0.00002,
            "orientation_angle_random_walk_std": 0.00025,
            "orientation_roll_pitch_correction_tau_s": 6.0,
            "orientation_yaw_correction_tau_s": 0.0,
        },
    }
    if profile not in profiles:
        raise ValueError(f"Unknown IMU profile: {profile}")
    config["imu"].update(profiles[profile])


def _apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    if args.final_time is not None:
        config["simulation"]["final_time"] = args.final_time
    if args.time_step is not None:
        config["simulation"]["time_step"] = args.time_step
    if args.callback_skip is not None:
        config["simulation"]["callback_skip"] = args.callback_skip
    if args.experiment_type is not None:
        config["trajectory"]["experiment_type"] = args.experiment_type
    if args.amplitude is not None:
        config["trajectory"]["amplitude"] = args.amplitude
    if args.frequency_hz is not None:
        config["trajectory"]["frequency_hz"] = args.frequency_hz
    if args.rod_length is not None:
        config["rod"]["length"] = args.rod_length
    if args.rod_radius is not None:
        config["rod"]["radius"] = args.rod_radius
    if args.rod_density is not None:
        config["rod"]["density"] = args.rod_density
    if args.youngs_modulus is not None:
        config["rod"]["youngs_modulus"] = args.youngs_modulus
    if args.shear_modulus is not None:
        config["rod"]["shear_modulus"] = args.shear_modulus
    if args.damping is not None:
        config["rod"]["damping_coefficient"] = args.damping
    if args.rod_start is not None:
        config["rod"]["start"] = _parse_vector(args.rod_start)
    if args.rod_direction is not None:
        config["rod"]["direction"] = _parse_vector(args.rod_direction)
    if args.rod_normal is not None:
        config["rod"]["normal"] = _parse_vector(args.rod_normal)
    if args.strain_gauge_radius is not None:
        config["strain"]["gauge_radius"] = args.strain_gauge_radius
    if args.imu_positions is not None:
        config["imu"]["arc_length_positions"] = _parse_position_list(args.imu_positions)
    if args.strain_positions is not None:
        config["strain"]["arc_length_positions"] = _parse_position_list(args.strain_positions)
    if args.imu_profile is not None:
        _apply_imu_profile(config, args.imu_profile)
    if args.orientation_model is not None:
        config["imu"]["orientation_model"] = args.orientation_model
    if args.orientation_drift_rate is not None:
        config["imu"]["orientation_drift_rate_initial_std"] = args.orientation_drift_rate
    if args.orientation_drift_rw is not None:
        config["imu"]["orientation_drift_rate_random_walk_std"] = args.orientation_drift_rw
    if args.orientation_yaw_correction_tau is not None:
        config["imu"]["orientation_yaw_correction_tau_s"] = args.orientation_yaw_correction_tau
    if args.contact_force is not None:
        config["trajectory"]["contact_force_magnitude"] = args.contact_force
    if args.contact_direction is not None:
        config["trajectory"]["contact_force_direction"] = _parse_vector(args.contact_direction)
    if args.contact_node_fraction is not None:
        config["trajectory"]["point_force_node_fraction"] = args.contact_node_fraction
    if args.contact_center_time is not None:
        config["trajectory"]["contact_center_time"] = args.contact_center_time
    if args.contact_duration is not None:
        config["trajectory"]["contact_duration"] = args.contact_duration
    if args.gravity is not None:
        config["trajectory"]["gravity"] = _parse_vector(args.gravity)
    if args.no_figures:
        config["dataset"]["include_visualization"] = False
    return config


def main() -> None:
    args = _parse_args()
    config = load_project_config(PROJECT_ROOT)
    config = _apply_overrides(config, args)
    logger = configure_logger(PROJECT_ROOT, config.get("logging", {}).get("level", "INFO"))
    logger.info("Starting PyElastica continuum robot simulation")

    result = run_simulation_case(PROJECT_ROOT, config, run_id=args.run_id)
    files = list(result.files)

    if config.get("dataset", {}).get("include_visualization", True):
        figure_files = create_default_figures(
            PROJECT_ROOT,
            result.run_id,
            result.ground_truth,
            result.imu,
            result.strain,
        )
        files.extend(figure_files)
        update_project_state(
            PROJECT_ROOT,
            {
                "simulation_version": "0.1.0",
                "run_id": result.run_id,
                "engine": "elastica/PyElastica",
                "config": config,
                "files": files,
            },
        )

    logger.info("Finished run_id=%s", result.run_id)
    logger.info("Validation: %s", result.validation)
    for file in files:
        logger.info("Output: %s", file)


if __name__ == "__main__":
    main()
