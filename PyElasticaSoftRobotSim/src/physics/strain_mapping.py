from __future__ import annotations

import numpy as np


def curvature_to_gauge_strain(
    kappa: np.ndarray,
    gauge_angles_rad: np.ndarray,
    gauge_radius: float,
    torsion_coupling: float,
) -> np.ndarray:
    k1 = kappa[..., 0]
    k2 = kappa[..., 1]
    twist = kappa[..., 2]
    outputs = []
    for angle in gauge_angles_rad:
        bending = gauge_radius * (k1 * np.cos(angle) + k2 * np.sin(angle))
        outputs.append(bending + torsion_coupling * gauge_radius * twist)
    return np.stack(outputs, axis=-1)


def nonlinear_strain_response(
    strain: np.ndarray,
    quadratic: float,
    cubic: float,
    saturation: float,
) -> np.ndarray:
    response = strain + quadratic * np.sign(strain) * strain**2 + cubic * strain**3
    if saturation > 0.0:
        response = np.clip(response, -saturation, saturation)
    return response
