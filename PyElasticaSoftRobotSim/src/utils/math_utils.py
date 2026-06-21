from __future__ import annotations

import numpy as np


def as_vector(values, length: int = 3) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.shape != (length,):
        raise ValueError(f"Expected vector of shape ({length},), got {array.shape}")
    return array


def normalize(vector: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < eps:
        raise ValueError("Cannot normalize a near-zero vector")
    return vector / norm


def skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=float)


def rotation_from_rotvec(rotvec: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-12:
        return np.eye(3) + skew(rotvec)
    axis = rotvec / theta
    k = skew(axis)
    return np.eye(3) + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)


def rotvec_from_rotation(rotation: np.ndarray) -> np.ndarray:
    rotation = project_to_so3(rotation)
    cos_theta = np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0)
    theta = float(np.arccos(cos_theta))
    if theta < 1e-12:
        return np.zeros(3, dtype=float)
    vector = np.array(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ],
        dtype=float,
    )
    return theta / (2.0 * np.sin(theta)) * vector


def project_to_so3(matrix: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(matrix)
    projected = u @ vt
    if np.linalg.det(projected) < 0:
        u[:, -1] *= -1.0
        projected = u @ vt
    return projected


def so3_geodesic_distance(r_a: np.ndarray, r_b: np.ndarray) -> float:
    delta = project_to_so3(r_a).T @ project_to_so3(r_b)
    trace_value = np.clip((np.trace(delta) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.arccos(trace_value))


def so3_error_vector(r_pred: np.ndarray, r_measured: np.ndarray) -> np.ndarray:
    return rotvec_from_rotation(project_to_so3(r_pred).T @ project_to_so3(r_measured))


def nearest_index(values: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(values - target)))


def finite_difference_time(values: np.ndarray, dt: float) -> np.ndarray:
    if values.shape[0] < 2:
        return np.zeros_like(values)
    return np.gradient(values, dt, axis=0, edge_order=1)


def body_to_world_from_director(director: np.ndarray) -> np.ndarray:
    # PyElastica stores material directors as rows; columns are body axes in world.
    return project_to_so3(director.T)


def world_to_body_from_director(director: np.ndarray) -> np.ndarray:
    return project_to_so3(director)
