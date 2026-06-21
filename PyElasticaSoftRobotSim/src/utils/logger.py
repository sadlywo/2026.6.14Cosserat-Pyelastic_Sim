from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable


def configure_logger(project_root: str | Path, level: str = "INFO") -> logging.Logger:
    root = Path(project_root)
    log_dir = root / "outputs" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("PyElasticaSoftRobotSim")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(log_dir / "simulation.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    return logger


def ensure_output_dirs(project_root: str | Path) -> None:
    root = Path(project_root)
    for subdir in [
        "outputs/trajectories",
        "outputs/imu_data",
        "outputs/strain_data",
        "outputs/figures",
        "outputs/datasets",
        "outputs/force_sensing",
        "outputs/logs",
    ]:
        (root / subdir).mkdir(parents=True, exist_ok=True)


def _format_files(files: Iterable[str]) -> str:
    items = [f"- `{file}`" for file in files]
    return "\n".join(items) if items else "- none"


def update_project_state(project_root: str | Path, summary: Dict[str, Any]) -> None:
    root = Path(project_root)
    state_path = root / "PROJECT_STATE.md"
    files = summary.get("files", [])
    config = summary.get("config", {})
    rod = config.get("rod", {})
    sim = config.get("simulation", {})
    dataset = config.get("dataset", {})
    trajectory = config.get("trajectory", {})

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    content = f"""# Project State

- Simulation version: {summary.get("simulation_version", "0.1.0")}
- Dataset version: {dataset.get("version", "dataset-v0.1")}
- Last run: {now}
- Last run id: {summary.get("run_id", "unknown")}
- PyElastica engine: {summary.get("engine", "elastica")}

## PyElastica Configuration

- Rod model: dynamic Cosserat rod
- Integrator: {sim.get("integrator", "PositionVerlet")}
- Final time: {sim.get("final_time", "unknown")} s
- Time step: {sim.get("time_step", "unknown")} s
- Elements: {rod.get("n_elements", "unknown")}
- Length: {rod.get("length", "unknown")} m
- Radius: {rod.get("radius", "unknown")} m
- Young modulus: {rod.get("youngs_modulus", "unknown")} Pa
- Shear modulus: {rod.get("shear_modulus", "unknown")} Pa
- Damping coefficient: {rod.get("damping_coefficient", "unknown")}
- Experiment type: {trajectory.get("experiment_type", "unknown")}

## Latest Outputs

{_format_files(files)}

## Physics Assumptions

- Rod is initialized as a straight circular Cosserat rod.
- Internal elastic forces and torques are handled by PyElastica.
- Damping uses `AnalyticalLinearDamper` on newer PyElastica releases and legacy
  constructor damping on older releases.
- Tendon actuation is approximated with equivalent endpoint and distributed loads.
- Contact uses a simple penalty force against configured obstacles.
- IMU acceleration is derived from PyElastica nodal acceleration when available.

## Limitations

- Penalty contact is adequate for perturbation datasets, not detailed contact mechanics.
- Default cases prioritize stable local execution over very high spatial resolution.
- IMU orientation interpolation currently uses nearest element frames.
- Strain sensors are sparse and modeled phenomenologically.

## Next Experiments

- Calibrate rod material constants against benchtop bending and torsion data.
- Add explicit routed tendon geometry and friction.
- Add richer obstacle fields and multi-contact validation cases.
- Benchmark reconstruction models against generated drift/noise regimes.

## Reproducibility Checklist

- [x] YAML-based configuration
- [x] Fixed random seed support
- [x] Dataset version tag
- [x] Run metadata saved with outputs
- [x] Project state update after each run
- [ ] Hardware-calibrated material parameters
- [ ] Deterministic PyElastica backend audit for each target machine
"""
    state_path.write_text(content, encoding="utf-8")
