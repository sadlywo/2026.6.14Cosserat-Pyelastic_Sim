from __future__ import annotations

import numpy as np

from src.utils.math_utils import rotation_from_rotvec


class BiasRandomWalk:
    def __init__(self, initial_std: float, walk_std: float, shape, rng: np.random.Generator):
        self.bias = rng.normal(0.0, initial_std, size=shape)
        self.walk_std = float(walk_std)
        self.rng = rng

    def step(self) -> np.ndarray:
        self.bias = self.bias + self.rng.normal(0.0, self.walk_std, size=self.bias.shape)
        return self.bias.copy()


class LowFrequencyDrift:
    def __init__(self, std: float, shape, rng: np.random.Generator, rho: float = 0.995):
        self.state = np.zeros(shape, dtype=float)
        self.std = float(std)
        self.rho = float(rho)
        self.rng = rng

    def step(self) -> np.ndarray:
        innovation_scale = self.std * np.sqrt(max(1e-9, 1.0 - self.rho**2))
        self.state = self.rho * self.state + self.rng.normal(0.0, innovation_scale, size=self.state.shape)
        return self.state.copy()


def gaussian_noise(rng: np.random.Generator, std: float, shape) -> np.ndarray:
    if std <= 0.0:
        return np.zeros(shape, dtype=float)
    return rng.normal(0.0, std, size=shape)


def random_small_rotation(rng: np.random.Generator, std: float) -> np.ndarray:
    if std <= 0.0:
        return np.eye(3)
    return rotation_from_rotvec(rng.normal(0.0, std, size=3))
