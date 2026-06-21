from __future__ import annotations

import numpy as np

from src.utils.math_utils import rotation_from_rotvec


def integrate_centerline_from_curvature(
    kappa_element: np.ndarray,
    node_arc_length: np.ndarray,
    base_position: np.ndarray | None = None,
    base_rotation: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate Cosserat kinematics from a curvature field.

    Assumes no shear and no axial stretch: dr/ds = R e3, dR/ds = R [kappa]x.
    `kappa_element` has shape (3, n_elements), sampled over each element.
    Returns node positions (3, n_nodes) and element-center rotations
    (3, 3, n_elements).
    """

    n_elems = kappa_element.shape[1]
    if len(node_arc_length) != n_elems + 1:
        raise ValueError("node_arc_length must have n_elements + 1 samples")

    position = np.zeros((3, n_elems + 1), dtype=float)
    rotation = np.zeros((3, 3, n_elems), dtype=float)
    position[:, 0] = np.zeros(3) if base_position is None else base_position
    r_current = position[:, 0].copy()
    r_matrix = np.eye(3) if base_rotation is None else base_rotation.copy()
    e3 = np.array([0.0, 0.0, 1.0], dtype=float)

    for elem in range(n_elems):
        ds = float(node_arc_length[elem + 1] - node_arc_length[elem])
        kappa = kappa_element[:, elem]
        half_update = rotation_from_rotvec(kappa * (0.5 * ds))
        full_update = rotation_from_rotvec(kappa * ds)
        r_mid = r_matrix @ half_update
        rotation[:, :, elem] = r_mid
        r_current = r_current + r_mid @ e3 * ds
        position[:, elem + 1] = r_current
        r_matrix = r_matrix @ full_update

    return position, rotation


def integrate_orientation_only(
    kappa_element: np.ndarray,
    node_arc_length: np.ndarray,
    base_rotation: np.ndarray | None = None,
) -> np.ndarray:
    return integrate_centerline_from_curvature(
        kappa_element,
        node_arc_length,
        base_position=np.zeros(3),
        base_rotation=base_rotation,
    )[1]
