from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from elastica import CosseratRod

from src.utils.math_utils import as_vector, normalize


@dataclass(frozen=True)
class RodParameters:
    length: float
    radius: float
    n_elements: int
    density: float
    youngs_modulus: float
    shear_modulus: float
    damping_coefficient: float
    start: np.ndarray
    direction: np.ndarray
    normal: np.ndarray


def rod_parameters_from_config(config: Dict) -> RodParameters:
    rod = config["rod"]
    return RodParameters(
        length=float(rod["length"]),
        radius=float(rod["radius"]),
        n_elements=int(rod["n_elements"]),
        density=float(rod["density"]),
        youngs_modulus=float(rod["youngs_modulus"]),
        shear_modulus=float(rod["shear_modulus"]),
        damping_coefficient=float(rod["damping_coefficient"]),
        start=as_vector(rod.get("start", [0.0, 0.0, 0.0])),
        direction=normalize(as_vector(rod.get("direction", [0.0, 0.0, 1.0]))),
        normal=normalize(as_vector(rod.get("normal", [0.0, 1.0, 0.0]))),
    )


def create_cosserat_rod(config: Dict) -> CosseratRod:
    params = rod_parameters_from_config(config)
    common_kwargs = dict(
        n_elements=params.n_elements,
        start=params.start,
        direction=params.direction,
        normal=params.normal,
        base_length=params.length,
        base_radius=params.radius,
        density=params.density,
        youngs_modulus=params.youngs_modulus,
        shear_modulus=params.shear_modulus,
    )
    try:
        return CosseratRod.straight_rod(**common_kwargs)
    except TypeError:
        # PyElastica < 0.3 expects the old `nu` argument at rod construction.
        return CosseratRod.straight_rod(
            nu=params.damping_coefficient,
            **common_kwargs,
        )
