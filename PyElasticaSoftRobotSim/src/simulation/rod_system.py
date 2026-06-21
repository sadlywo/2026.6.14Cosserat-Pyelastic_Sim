from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from elastica import (
    BaseSystemCollection,
    CallBackBaseClass,
    CallBacks,
    Constraints,
    Forcing,
    PositionVerlet,
    integrate,
)

try:
    from elastica import AnalyticalLinearDamper, Damping
except ImportError:
    AnalyticalLinearDamper = None
    Damping = None

from src.dataset.dataset_generator import save_case_outputs
from src.evaluation.dataset_validator import validate_case_arrays
from src.physics.kinematics_extractor import callback_data_to_ground_truth
from src.sensors.imu_emulator import IMUEmulator
from src.sensors.strain_emulator import StrainSensorEmulator
from src.simulation.boundary_conditions import apply_boundary_conditions
from src.simulation.elastica_rod import create_cosserat_rod
from src.simulation.external_forces import register_forces
from src.utils.logger import ensure_output_dirs, update_project_state
from src.utils.seed import set_global_seed


if Damping is not None:

    class ContinuumRobotSimulator(BaseSystemCollection, Constraints, Forcing, Damping, CallBacks):
        pass

else:

    class ContinuumRobotSimulator(BaseSystemCollection, Constraints, Forcing, CallBacks):
        pass


class RodStateCallback(CallBackBaseClass):
    def __init__(self, step_skip: int, callback_data: Dict[str, List[np.ndarray]]):
        super().__init__()
        self.step_skip = max(1, int(step_skip))
        self.callback_data = callback_data

    def make_callback(self, system, time, current_step: int):
        if current_step % self.step_skip != 0:
            return
        self.callback_data["time"].append(float(time))
        self.callback_data["position"].append(system.position_collection.copy())
        self.callback_data["director"].append(system.director_collection.copy())
        self.callback_data["velocity"].append(system.velocity_collection.copy())
        self.callback_data["omega"].append(system.omega_collection.copy())
        self.callback_data["acceleration"].append(system.acceleration_collection.copy())
        self.callback_data["alpha"].append(system.alpha_collection.copy())
        self.callback_data["sigma"].append(system.sigma.copy())
        self.callback_data["kappa"].append(system.kappa.copy())


@dataclass
class SimulationRun:
    run_id: str
    ground_truth: Dict[str, np.ndarray]
    imu: Dict[str, np.ndarray]
    strain: Dict[str, np.ndarray]
    validation: Dict[str, Any]
    files: List[str]


def _empty_callback_data() -> Dict[str, List[np.ndarray]]:
    return {
        "time": [],
        "position": [],
        "director": [],
        "velocity": [],
        "omega": [],
        "acceleration": [],
        "alpha": [],
        "sigma": [],
        "kappa": [],
    }


def _make_run_id(config: Dict[str, Any], sample_index: int | None = None) -> str:
    exp = config.get("trajectory", {}).get("experiment_type", "case")
    seed = int(config.get("simulation", {}).get("seed", 0))
    suffix = f"{sample_index:03d}" if sample_index is not None else "single"
    return f"{exp}_seed{seed}_{suffix}"


def run_simulation_case(
    project_root: str | Path,
    config: Dict[str, Any],
    run_id: str | None = None,
    sample_index: int | None = None,
    save_outputs: bool = True,
) -> SimulationRun:
    root = Path(project_root)
    ensure_output_dirs(root)
    rng = set_global_seed(config.get("simulation", {}).get("seed", None))

    simulator = ContinuumRobotSimulator()
    rod = create_cosserat_rod(config)
    simulator.append(rod)
    apply_boundary_conditions(simulator, rod, config)
    register_forces(simulator, rod, config, rng)
    if AnalyticalLinearDamper is not None and hasattr(simulator, "dampen"):
        simulator.dampen(rod).using(
            AnalyticalLinearDamper,
            uniform_damping_constant=float(config["rod"].get("damping_coefficient", 0.0)),
            time_step=float(config["simulation"].get("time_step", 1e-4)),
        )

    callback_data = _empty_callback_data()
    simulator.collect_diagnostics(rod).using(
        RodStateCallback,
        step_skip=int(config["simulation"].get("callback_skip", 1)),
        callback_data=callback_data,
    )

    simulator.finalize()
    final_time = float(config["simulation"].get("final_time", 0.5))
    dt = float(config["simulation"].get("time_step", 1e-3))
    n_steps = max(1, int(round(final_time / dt)))
    progress_bar = bool(config["simulation"].get("progress_bar", False))
    integrate(PositionVerlet(), simulator, final_time, n_steps=n_steps, progress_bar=progress_bar)

    ground_truth = callback_data_to_ground_truth(callback_data, config)
    imu = IMUEmulator(config["imu"], rng).generate(ground_truth)
    strain = StrainSensorEmulator(config["strain"], rng).generate(ground_truth)
    validation = validate_case_arrays(ground_truth, imu, strain)

    actual_run_id = run_id or _make_run_id(config, sample_index)
    files: List[str] = []
    if save_outputs:
        files = save_case_outputs(root, actual_run_id, config, ground_truth, imu, strain, validation)
        update_project_state(
            root,
            {
                "simulation_version": "0.1.0",
                "run_id": actual_run_id,
                "engine": "elastica/PyElastica",
                "config": config,
                "files": files,
            },
        )

    return SimulationRun(
        run_id=actual_run_id,
        ground_truth=ground_truth,
        imu=imu,
        strain=strain,
        validation=validation,
        files=files,
    )
