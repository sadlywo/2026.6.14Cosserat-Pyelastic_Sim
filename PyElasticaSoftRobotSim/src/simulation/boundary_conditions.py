from __future__ import annotations

from typing import Dict

from elastica import FreeBC, OneEndFixedBC


def apply_boundary_conditions(simulator, rod, config: Dict) -> None:
    boundary = config.get("boundary", {})
    base = boundary.get("base", "clamped")
    tip = boundary.get("tip", "free")

    if base == "clamped":
        simulator.constrain(rod).using(
            OneEndFixedBC,
            constrained_position_idx=(0,),
            constrained_director_idx=(0,),
        )
    elif base == "free":
        simulator.constrain(rod).using(FreeBC)
    else:
        raise ValueError(f"Unsupported base boundary condition: {base}")

    if tip not in {"free", "force_controlled"}:
        raise ValueError(f"Unsupported tip boundary condition: {tip}")
