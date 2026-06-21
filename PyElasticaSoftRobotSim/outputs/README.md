# Generated Outputs

This directory stores generated simulation data, sensor measurements, figures,
animations, logs, and force-sensing evaluation files.

The contents are intentionally ignored by Git except for this README. Recreate
outputs with the scripts in `scripts/`, for example:

```powershell
python scripts/run_simulation.py
python scripts/evaluate_reconstruction.py --case long_free_motion_10s_3imu
python scripts/run_force_position_scan.py --output-id force_position_scan_40mm20cm_v1
python scripts/create_force_collision_sensing_gif.py --manifest outputs/force_sensing/force_position_scan_40mm20cm_v1/manifest.csv --direction-filter 1,0,0 --max-cases 10
```

For manuscript or report preparation, copy selected figures out of this ignored
directory into a versioned results folder only after deciding they are final.
