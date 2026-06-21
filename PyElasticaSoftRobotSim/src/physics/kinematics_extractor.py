from __future__ import annotations

from typing import Dict, List

import numpy as np

from src.physics.cosserat_interface import (
    directors_to_rotation_matrices,
    element_arc_positions,
    node_arc_positions,
    voronoi_arc_positions,
)


def _stack_callback(callback_data: Dict[str, List[np.ndarray]], key: str) -> np.ndarray:
    if not callback_data[key]:
        raise RuntimeError(f"No callback data saved for key '{key}'")
    return np.asarray(callback_data[key])


def callback_data_to_ground_truth(callback_data: Dict[str, List[np.ndarray]], config: Dict) -> Dict[str, np.ndarray]:
    position = _stack_callback(callback_data, "position")
    director = _stack_callback(callback_data, "director")
    velocity = _stack_callback(callback_data, "velocity")
    omega = _stack_callback(callback_data, "omega")
    acceleration = _stack_callback(callback_data, "acceleration")
    alpha = _stack_callback(callback_data, "alpha")
    sigma = _stack_callback(callback_data, "sigma")
    kappa = _stack_callback(callback_data, "kappa")
    time = np.asarray(callback_data["time"], dtype=float)

    length = float(config["rod"]["length"])
    n_nodes = position.shape[-1]
    n_elems = director.shape[-1]
    rotations = directors_to_rotation_matrices(director)

    return {
        "time": time,
        "position": position,
        "director": director,
        "rotation": rotations,
        "velocity": velocity,
        "omega": omega,
        "acceleration": acceleration,
        "alpha": alpha,
        "sigma": sigma,
        "kappa": kappa,
        "node_arc_length": node_arc_positions(length, n_nodes),
        "element_arc_length": element_arc_positions(length, n_elems),
        "voronoi_arc_length": voronoi_arc_positions(length, kappa.shape[-1]),
        "tip_position": position[:, :, -1],
        "metadata": np.array(
            [
                ("length", length),
                ("n_nodes", n_nodes),
                ("n_elems", n_elems),
            ],
            dtype=object,
        ),
    }
