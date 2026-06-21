from __future__ import annotations

import numpy as np

from src.utils.math_utils import body_to_world_from_director, nearest_index


def node_arc_positions(length: float, n_nodes: int) -> np.ndarray:
    return np.linspace(0.0, float(length), int(n_nodes))


def element_arc_positions(length: float, n_elems: int) -> np.ndarray:
    ds = float(length) / float(n_elems)
    return np.linspace(0.5 * ds, float(length) - 0.5 * ds, int(n_elems))


def voronoi_arc_positions(length: float, n_voronoi: int) -> np.ndarray:
    if n_voronoi <= 0:
        return np.array([], dtype=float)
    return np.linspace(0.0, float(length), int(n_voronoi) + 2)[1:-1]


def resolve_sensor_positions(positions, length: float) -> np.ndarray:
    values = np.asarray(positions, dtype=float)
    if values.size == 0:
        return values
    if np.max(values) <= 1.0:
        return values * float(length)
    return values


def nearest_node_indices(positions_m: np.ndarray, length: float, n_nodes: int) -> np.ndarray:
    arcs = node_arc_positions(length, n_nodes)
    return np.array([nearest_index(arcs, p) for p in positions_m], dtype=int)


def nearest_element_indices(positions_m: np.ndarray, length: float, n_elems: int) -> np.ndarray:
    arcs = element_arc_positions(length, n_elems)
    return np.array([nearest_index(arcs, p) for p in positions_m], dtype=int)


def nearest_voronoi_indices(positions_m: np.ndarray, length: float, n_voronoi: int) -> np.ndarray:
    arcs = voronoi_arc_positions(length, n_voronoi)
    return np.array([nearest_index(arcs, p) for p in positions_m], dtype=int)


def directors_to_rotation_matrices(directors: np.ndarray) -> np.ndarray:
    if not np.all(np.isfinite(directors)):
        raise FloatingPointError(
            "PyElastica produced non-finite director values. "
            "Reduce time_step or force amplitude in config/simulation_config.yaml."
        )
    rotations = np.empty_like(directors)
    for t in range(directors.shape[0]):
        for e in range(directors.shape[-1]):
            rotations[t, :, :, e] = body_to_world_from_director(directors[t, :, :, e])
    return rotations
