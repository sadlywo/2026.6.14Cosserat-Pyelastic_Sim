# Hanging Contact Force Sensing

This module explores whether sparse strain gauges and IMU orientation changes can
be used to infer the direction and magnitude of an external contact force on a
hanging soft rod.

## Files

- `src/simulation/external_forces.py`
  - Adds `GravityForce`.
  - Adds the `hanging_contact` experiment type.
  - Uses a half-sine point contact force at a configured arc-length fraction.
- `src/force_sensing/inverse_estimator.py`
  - Provides known-location curvature-to-force baselines and single-case
    calibrated sensor-force maps.
- `src/force_sensing/physics_inverse.py`
  - Implements the physics-first path: centerline displacement is fitted to the
    cantilever point-force influence function.
  - Supports known contact location and grid-scanned contact location.
- `src/force_sensing/calibrated_observer.py`
  - Implements the data/calibration path: multi-case ridge-regression observer
    trained from strain, IMU orientation, and lagged sensor features.
- `scripts/estimate_contact_force.py`
  - Loads one simulated case and writes force-estimation artifacts.
- `scripts/generate_force_sensing_dataset.py`
  - Generates a multi-force, multi-direction, multi-position hanging-contact
    dataset and writes a manifest.
- `scripts/train_force_observer.py`
  - Trains the calibrated observer on manifest train cases and evaluates held-out
    test cases.
- `outputs/force_sensing/<case>/`
  - Stores force-estimation summaries, time-series arrays, PNG plots, and GIFs.

## Current Assumptions

- The rod is initialized as a vertically hanging cantilever with the base clamped.
- Contact location is assumed known or approximately known.
- The curvature-only analytic baseline assumes quasi-static lateral bending, so
  it is not expected to recover short impact forces accurately.
- The shape-based physics inverse does not use force labels. It uses the
  reconstructed centerline and a physical influence function, and can estimate
  force with known or scanned contact location.
- The calibrated observer uses force labels for training. It must be evaluated
  on held-out forces, directions, and contact positions before making engineering
  claims.

## Example

```powershell
C:\Users\11514\.conda\envs\Sim_Env\python.exe .\scripts\run_simulation.py --run-id hanging_contact_push_3s --experiment-type hanging_contact --final-time 3.0 --callback-skip 100 --rod-start 0,0,0 --rod-direction 0,0,-1 --rod-normal 0,1,0 --contact-force 0.012 --contact-direction 1,0.35,0 --contact-node-fraction 0.75 --contact-center-time 1.4 --contact-duration 0.9 --imu-positions 0.2,0.55,0.9 --imu-profile icm42688p_calibrated --no-figures

C:\Users\11514\.conda\envs\Sim_Env\python.exe .\scripts\estimate_contact_force.py --case hanging_contact_push_3s --max-frames 100 --fps 12
```

Physics inverse on a single case:

```powershell
C:\Users\11514\.conda\envs\Sim_Env\python.exe .\scripts\estimate_contact_force.py --case hanging_contact_40mm_20cm_5N --methods physics physics_scan calibrated --physics-source fusion --no-gif
```

Generate and evaluate a small train/test grid:

```powershell
C:\Users\11514\.conda\envs\Sim_Env\python.exe .\scripts\generate_force_sensing_dataset.py --output-id force_grid_40mm20cm_v1 --forces 1,5 --positions 0.45,0.75 --directions "1,0,0;0,1,0;1,1,0" --test-mod 3 --final-time 3.0 --time-step 0.00005 --callback-skip 200 --rod-length 0.2 --rod-radius 0.02 --rod-density 1080

C:\Users\11514\.conda\envs\Sim_Env\python.exe .\scripts\train_force_observer.py --manifest outputs\force_sensing\force_grid_40mm20cm_v1\manifest.csv --output-id force_grid_40mm20cm_v1 --n-lags 4 --ridge 0.001 --include-physics
```

## Recommended Next Step

Expand the grid to include more forces, directions, positions, and impact
durations. For hardware, replace simulated force labels with load-cell labels
and keep the same manifest/train/test workflow.
