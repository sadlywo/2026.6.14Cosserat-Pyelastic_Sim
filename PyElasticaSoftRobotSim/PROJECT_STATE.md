# Project State

- Simulation version: 0.1.0
- Dataset version: dataset-v0.1
- Last run: 2026-06-16T06:51:22+00:00
- Last run id: force_position_scan_40mm20cm_v1_off-strain_p950_d02_f5000mN
- PyElastica engine: elastica/PyElastica

## PyElastica Configuration

- Rod model: dynamic Cosserat rod
- Integrator: PositionVerlet
- Final time: 3.0 s
- Time step: 5e-05 s
- Elements: 36
- Length: 0.2 m
- Radius: 0.02 m
- Young modulus: 1000000.0 Pa
- Shear modulus: 330000.0 Pa
- Damping coefficient: 1.0
- Experiment type: hanging_contact

## Latest Outputs

- `outputs\trajectories\force_position_scan_40mm20cm_v1_off-strain_p950_d02_f5000mN_ground_truth.npz`
- `outputs\imu_data\force_position_scan_40mm20cm_v1_off-strain_p950_d02_f5000mN_imu.npz`
- `outputs\strain_data\force_position_scan_40mm20cm_v1_off-strain_p950_d02_f5000mN_strain.npz`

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
