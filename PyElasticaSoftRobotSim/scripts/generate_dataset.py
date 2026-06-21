from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.dataset_generator import save_packaged_dataset
from src.dataset.trajectory_sampler import TrajectorySampler
from src.simulation.rod_system import run_simulation_case
from src.utils.config import load_project_config
from src.utils.logger import configure_logger, update_project_state
from src.visualization.trajectory_viewer import create_default_figures


def main() -> None:
    config = load_project_config(PROJECT_ROOT)
    logger = configure_logger(PROJECT_ROOT, config.get("logging", {}).get("level", "INFO"))
    n_samples = int(config.get("dataset", {}).get("n_samples", 1))
    prefix = str(config.get("dataset", {}).get("output_prefix", "soft_robot_case"))
    dataset_version = str(config.get("dataset", {}).get("version", "dataset-v0.1"))

    logger.info("Generating dataset with %d samples", n_samples)
    sampler = TrajectorySampler(config, seed=int(config["simulation"].get("seed", 0)))
    cases = []
    all_files = []
    for idx, sample_config in enumerate(sampler.sample_configs(n_samples)):
        run_id = f"{prefix}_{idx:03d}_{sample_config['trajectory']['experiment_type']}"
        logger.info("Running sample %d/%d: %s", idx + 1, n_samples, run_id)
        result = run_simulation_case(
            PROJECT_ROOT,
            sample_config,
            run_id=run_id,
            sample_index=idx,
            save_outputs=True,
        )
        files = list(result.files)
        if sample_config.get("dataset", {}).get("include_visualization", False):
            files.extend(
                create_default_figures(
                    PROJECT_ROOT,
                    result.run_id,
                    result.ground_truth,
                    result.imu,
                    result.strain,
                )
            )
        all_files.extend(files)
        cases.append(
            {
                "run_id": result.run_id,
                "files": files,
                "validation": result.validation,
            }
        )

    dataset_id = f"{dataset_version}_{prefix}_{n_samples:03d}"
    dataset_file = save_packaged_dataset(PROJECT_ROOT, dataset_id, cases, config)
    all_files.append(dataset_file)
    update_project_state(
        PROJECT_ROOT,
        {
            "simulation_version": "0.1.0",
            "run_id": dataset_id,
            "engine": "elastica/PyElastica",
            "config": config,
            "files": all_files,
        },
    )
    logger.info("Dataset saved: %s", dataset_file)
    logger.info("All samples valid: %s", all(case["validation"].get("valid", False) for case in cases))


if __name__ == "__main__":
    main()
