from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np


class PyVistaRenderer:
    def __init__(self, off_screen: bool = True):
        try:
            import pyvista as pv  # type: ignore
        except ModuleNotFoundError as exc:
            raise RuntimeError("PyVista is not installed. Install pyvista or use trajectory_viewer.") from exc
        self.pv = pv
        self.off_screen = off_screen

    def render_frame(
        self,
        ground_truth: Dict[str, np.ndarray],
        frame_index: int,
        output_path: Optional[str | Path] = None,
        show_imu_frames: bool = True,
    ) -> Optional[str]:
        pv = self.pv
        position = ground_truth["position"][frame_index]
        points = position.T
        line = pv.Spline(points, n_points=max(50, points.shape[0] * 3))
        tube = line.tube(radius=0.006)

        plotter = pv.Plotter(off_screen=self.off_screen)
        plotter.add_mesh(tube, color="royalblue", smooth_shading=True)
        plotter.add_axes()
        plotter.camera_position = "xz"

        if show_imu_frames:
            rotations = ground_truth["rotation"][frame_index]
            elem_arc = ground_truth["element_arc_length"]
            for idx in np.linspace(0, rotations.shape[-1] - 1, min(4, rotations.shape[-1]), dtype=int):
                point_idx = min(idx, position.shape[-1] - 1)
                origin = position[:, point_idx]
                axes = rotations[:, :, idx]
                for col, color in enumerate(["red", "green", "blue"]):
                    arrow = pv.Arrow(origin, axes[:, col], scale=0.04)
                    plotter.add_mesh(arrow, color=color)

        if output_path is None:
            plotter.show()
            return None
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plotter.screenshot(str(output_path))
        plotter.close()
        return str(output_path)
