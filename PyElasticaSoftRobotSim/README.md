# PyElastica-Based Ground Truth Simulator for IMU-Strain Self-Supervised Learning

This project is a PyElastica-based simulation framework for soft continuum robot
shape reconstruction datasets. It uses dynamic Cosserat rod simulation as the
ground-truth engine, then emulates imperfect MEMS IMUs and sparse nonlinear
strain sensors.

## Features

- Dynamic Cosserat rod simulation through PyElastica.
- Clamped base and free or force-controlled tip.
- Time-dependent endpoint, distributed, point, tendon-like, impulse, and simple
  contact penalty forces.
- IMU emulation with bias random walk, Gaussian noise, low-frequency drift,
  orientation misalignment, and saturation.
- Strain sensor emulation with nonlinear mapping, hysteresis, sparse sampling,
  and measurement noise.
- Dataset generation for free motion, actuation-driven motion, and external
  disturbance cases.
- Ground-truth extraction for centerline position, directors, curvature, strain,
  velocities, and angular velocities.
- Evaluation metrics for tip error, centerline RMSE, SO(3) geodesic error,
  drift accumulation, and robustness.
- Matplotlib/PyVista-ready visualization utilities.
- Contact-force sensing baselines, including physics inverse estimation,
  calibrated observers, and a Cosserat inverse-dynamics observer.
- Automatic `PROJECT_STATE.md` update after simulation and dataset runs.

## Install

Create or activate a Python environment, then install:

```bash
pip install -r requirements.txt
```

The code includes a small YAML fallback parser so the default configs can still
load when `PyYAML` is not installed, but `PyYAML` is recommended.

## Run

With your conda environment:

```powershell
conda activate Sim_Env
cd D:\VSCode_WorkSpace\Study\2026.6.14Cosserat-Pyelastic_Sim\PyElasticaSoftRobotSim
python scripts/run_simulation.py
python scripts/run_simulation.py --final-time 5.0 --callback-skip 100 --run-id long_free_motion
python scripts/generate_dataset.py
python scripts/visualize_case.py
python scripts/analyze_results.py
python scripts/create_animation.py
python scripts/evaluate_reconstruction.py --case long_free_motion_5s --optimized-stride 2
python scripts/run_force_position_scan.py --output-id force_position_scan_40mm20cm_v1
python scripts/create_force_collision_sensing_gif.py --manifest outputs/force_sensing/force_position_scan_40mm20cm_v1/manifest.csv --direction-filter 1,0,0 --max-cases 10
```

Or without activating the shell:

```powershell
conda run -n Sim_Env python scripts/run_simulation.py
conda run -n Sim_Env python scripts/generate_dataset.py
conda run -n Sim_Env python scripts/visualize_case.py
conda run -n Sim_Env python scripts/analyze_results.py
conda run -n Sim_Env python scripts/create_animation.py
```

From this directory with any prepared Python environment:

```bash
python scripts/run_simulation.py
python scripts/generate_dataset.py
python scripts/visualize_case.py
```

On Windows with the Python launcher:

```powershell
py scripts/run_simulation.py
py scripts/generate_dataset.py
py scripts/visualize_case.py
```

## Outputs

- `outputs/trajectories/*.npz`: ground truth trajectory and metadata.
- `outputs/imu_data/*.npz`: IMU measurements.
- `outputs/strain_data/*.npz`: strain sensor measurements.
- `outputs/figures/*.png`: static plots.
- `outputs/figures/*_animation.gif`: centerline deformation animations.
- `outputs/datasets/*.npz`: packaged ML-ready datasets.
- `outputs/datasets/trajectory_summary.csv`: trajectory-level quality summary.
- `outputs/datasets/*_reconstruction_summary.csv`: reconstruction accuracy and maximum accurate duration.
- `outputs/logs/*.log`: run logs.

Generated outputs are ignored by Git. Keep only scripts, configs, source code,
and documentation under version control unless a small result file is explicitly
needed as an example.

## Contact Force Sensing

The hanging-contact workflow uses a 40 mm diameter, 20 cm soft arm by default
for practical contact-force studies. The force observer first reconstructs the
centerline from strain and IMU data, then estimates the contact force through a
Cosserat-inspired inverse-dynamics observer.

Useful commands:

```powershell
python scripts/generate_force_sensing_dataset.py --output-id force_grid_40mm20cm_v1 --forces 1,5 --positions 0.45,0.75 --directions "1,0,0;0,1,0;1,1,0"
python scripts/estimate_contact_force.py --case force_grid_40mm20cm_v1_f5000mN_p75_d02 --methods cosserat_observer_scan physics_scan calibrated
python scripts/run_force_position_scan.py --output-id force_position_scan_40mm20cm_v1
python scripts/create_force_collision_sensing_gif.py --manifest outputs/force_sensing/force_position_scan_40mm20cm_v1/manifest.csv --direction-filter 1,0,0 --max-cases 10
```

The position scan separates contact points into two classes:

- `on-strain`: force applied at a strain-gauge arc-length position.
- `off-strain`: force applied between strain-gauge positions.

This makes it easier to quantify whether sparse strain placement creates larger
force magnitude, direction, or contact-location errors.

## Notes

This framework is intended as a research scaffold, not a static PCC toy model.
The rod state is generated by PyElastica dynamics. Contact is implemented as a
simple penalty force so it is suitable for perturbation studies, but not as a
replacement for high-fidelity surface contact solvers.

For PyElastica versions that deprecate rod-constructor damping, the simulator
uses the `Damping` mixin and `AnalyticalLinearDamper`. Older PyElastica versions
fall back to the legacy `nu` constructor argument.
