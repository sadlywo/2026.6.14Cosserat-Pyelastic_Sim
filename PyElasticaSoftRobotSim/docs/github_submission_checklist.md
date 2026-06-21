# GitHub Submission Checklist

Use this checklist before publishing the project repository.

## Keep In Git

- `config/`: reproducible default rod, sensor, and simulation settings.
- `src/`: simulation, sensor, reconstruction, and force-sensing modules.
- `scripts/`: command-line entry points for running experiments and figures.
- `docs/`: method notes and workflow documentation.
- `README.md`, `requirements.txt`, `.gitignore`.

## Do Not Commit By Default

- `outputs/`: generated `.npz`, `.csv`, `.png`, `.gif`, `.pdf`, `.svg`, and logs.
- `archive/`: local caches and old exploratory files.
- `__pycache__/`, `.pyc`, IDE folders, local virtual environments.

## Recommended First Commit

```powershell
git init
git add .gitignore README.md requirements.txt config docs scripts src outputs/README.md archive/README.md
git status
git commit -m "Initial PyElastica soft robot reconstruction and force sensing framework"
```

## Reproducibility Commands

```powershell
conda activate Sim_Env
python scripts/run_simulation.py
python scripts/evaluate_reconstruction.py --case long_free_motion_10s_3imu --optimized-stride 2
python scripts/run_force_position_scan.py --output-id force_position_scan_40mm20cm_v1
python scripts/create_force_collision_sensing_gif.py --manifest outputs/force_sensing/force_position_scan_40mm20cm_v1/manifest.csv --direction-filter 1,0,0 --max-cases 10
```

## Figure/Result Policy

Generated figures should remain in `outputs/` during exploration. For a paper,
copy only final selected figures into a separate manuscript folder and document
the exact script command and source CSV used to create each figure.

## Sanity Checks

```powershell
python -m py_compile scripts/*.py src/*/*.py
python scripts/run_force_position_scan.py --output-id force_position_scan_40mm20cm_v1 --no-sim
```

The second command assumes the scan dataset has already been generated once.
