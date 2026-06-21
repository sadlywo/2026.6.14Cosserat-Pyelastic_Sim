from __future__ import annotations

import copy
from typing import Dict, List

import numpy as np


class TrajectorySampler:
    def __init__(self, base_config: Dict, seed: int):
        self.base_config = base_config
        self.rng = np.random.default_rng(seed)

    def sample_configs(self, n_samples: int) -> List[Dict]:
        experiment_types = ["free_motion", "actuation_driven", "external_disturbance"]
        configs = []
        base_seed = int(self.base_config.get("simulation", {}).get("seed", 0))
        for idx in range(n_samples):
            cfg = copy.deepcopy(self.base_config)
            exp = experiment_types[idx % len(experiment_types)]
            cfg["trajectory"]["experiment_type"] = exp
            cfg["simulation"]["seed"] = base_seed + idx
            cfg["trajectory"]["amplitude"] = float(self.rng.uniform(0.025, 0.06))
            cfg["trajectory"]["frequency_hz"] = float(self.rng.uniform(0.7, 1.8))
            cfg["trajectory"]["random_force_scale"] = float(self.rng.uniform(0.018, 0.045))
            cfg["trajectory"]["tendon_force"] = float(self.rng.uniform(0.035, 0.075))
            cfg["trajectory"]["point_force_node_fraction"] = float(self.rng.uniform(0.72, 0.92))
            configs.append(cfg)
        return configs
