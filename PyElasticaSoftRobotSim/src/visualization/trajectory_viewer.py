from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np


def _project_points(points: np.ndarray, width: int, height: int, padding: int = 30) -> np.ndarray:
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    span = np.maximum(maxs - mins, 1e-9)
    scale = min((width - 2 * padding) / span[0], (height - 2 * padding) / span[1])
    xy = (points - mins) * scale
    xy[:, 0] += padding
    xy[:, 1] = height - padding - xy[:, 1]
    return xy


def _draw_polyline(draw, xy: np.ndarray, fill, width: int = 2) -> None:
    pts = [(float(x), float(y)) for x, y in xy]
    if len(pts) >= 2:
        draw.line(pts, fill=fill, width=width, joint="curve")


def _centerline_pillow(ground_truth: Dict[str, np.ndarray], output_path: Path, n_snapshots: int) -> str:
    from PIL import Image, ImageDraw

    positions = ground_truth["position"]
    time = ground_truth["time"]
    indices = np.linspace(0, len(time) - 1, min(n_snapshots, len(time)), dtype=int)
    image = Image.new("RGB", (1000, 520), "white")
    draw = ImageDraw.Draw(image)
    draw.text((24, 16), "Cosserat rod centerline snapshots (Pillow fallback)", fill=(20, 20, 20))
    colors = [(33, 102, 172), (67, 147, 195), (146, 197, 222), (244, 165, 130), (214, 96, 77), (178, 24, 43)]

    panels = [("x-z projection", (30, 60, 480, 490), (0, 2)), ("y-z projection", (520, 60, 970, 490), (1, 2))]
    for title, box, axes in panels:
        x0, y0, x1, y1 = box
        draw.rectangle(box, outline=(120, 120, 120))
        draw.text((x0 + 8, y0 + 6), title, fill=(20, 20, 20))
        all_points = []
        for idx in indices:
            centerline = positions[idx][list(axes)].T
            all_points.append(centerline)
        merged = np.vstack(all_points)
        projected_all = _project_points(merged, x1 - x0, y1 - y0, padding=35)
        cursor = 0
        for n, idx in enumerate(indices):
            count = positions[idx].shape[1]
            local = projected_all[cursor : cursor + count].copy()
            local[:, 0] += x0
            local[:, 1] += y0
            _draw_polyline(draw, local, colors[n % len(colors)], width=3)
            draw.text((x0 + 10, y1 - 18 - 16 * n), f"t={time[idx]:.3f}s", fill=colors[n % len(colors)])
            cursor += count
    image.save(output_path)
    return str(output_path)


def _heat_color(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, 0.0, 1.0)
    r = np.clip(3.0 * values - 1.0, 0.0, 1.0)
    g = np.clip(1.5 - np.abs(3.0 * values - 1.5), 0.0, 1.0)
    b = np.clip(1.0 - 3.0 * values, 0.0, 1.0)
    return (255 * np.stack([r, g, b], axis=-1)).astype(np.uint8)


def _curvature_pillow(ground_truth: Dict[str, np.ndarray], output_path: Path) -> str:
    from PIL import Image, ImageDraw

    kappa = ground_truth["kappa"]
    curvature = np.linalg.norm(kappa[:, :2, :], axis=1)
    normalized = curvature / max(float(np.max(curvature)), 1e-12)
    heat = Image.fromarray(_heat_color(normalized), mode="RGB").resize((820, 380))
    image = Image.new("RGB", (940, 500), "white")
    image.paste(heat, (70, 55))
    draw = ImageDraw.Draw(image)
    draw.rectangle((70, 55, 890, 435), outline=(80, 80, 80))
    draw.text((70, 20), "Curvature heatmap along arc length (Pillow fallback)", fill=(20, 20, 20))
    draw.text((70, 448), "arc length", fill=(20, 20, 20))
    draw.text((12, 225), "time", fill=(20, 20, 20))
    draw.text((720, 448), f"max curvature={float(np.max(curvature)):.4g} 1/m", fill=(20, 20, 20))
    image.save(output_path)
    return str(output_path)


def _timeseries_pillow(imu: Dict[str, np.ndarray], strain: Dict[str, np.ndarray], output_path: Path) -> str:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (1000, 620), "white")
    draw = ImageDraw.Draw(image)
    draw.text((24, 18), "Sensor time series (Pillow fallback)", fill=(20, 20, 20))
    panels = [
        ("IMU 0 angular velocity", imu["time"], imu["angular_velocity"][:, 0, :], (50, 60, 950, 300)),
        ("Strain sensor 0 gauges", strain["time"], strain["measured_strain"][:, 0, :], (50, 350, 950, 590)),
    ]
    colors = [(178, 24, 43), (33, 102, 172), (0, 128, 86), (115, 60, 150)]
    for title, time, series, box in panels:
        x0, y0, x1, y1 = box
        draw.rectangle(box, outline=(120, 120, 120))
        draw.text((x0 + 8, y0 + 6), title, fill=(20, 20, 20))
        t_norm = (time - time[0]) / max(float(time[-1] - time[0]), 1e-12)
        y_min = float(np.min(series))
        y_max = float(np.max(series))
        span = max(y_max - y_min, 1e-12)
        for col in range(series.shape[1]):
            y_norm = (series[:, col] - y_min) / span
            xy = np.column_stack(
                [
                    x0 + 35 + t_norm * (x1 - x0 - 60),
                    y1 - 25 - y_norm * (y1 - y0 - 55),
                ]
            )
            _draw_polyline(draw, xy, colors[col % len(colors)], width=2)
            draw.text((x1 - 120, y0 + 24 + 16 * col), f"ch {col}", fill=colors[col % len(colors)])
        draw.text((x0 + 8, y1 - 18), f"range [{y_min:.3g}, {y_max:.3g}]", fill=(60, 60, 60))
    image.save(output_path)
    return str(output_path)


def plot_centerline_snapshots(
    ground_truth: Dict[str, np.ndarray],
    output_path: str | Path,
    n_snapshots: int = 6,
) -> str:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
    except (ImportError, ModuleNotFoundError):
        return _centerline_pillow(ground_truth, output_path, n_snapshots)

    positions = ground_truth["position"]
    time = ground_truth["time"]
    indices = np.linspace(0, len(time) - 1, min(n_snapshots, len(time)), dtype=int)

    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="3d")
    for idx in indices:
        centerline = positions[idx]
        ax.plot(centerline[0], centerline[1], centerline[2], label=f"t={time[idx]:.3f}s")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title("Cosserat rod centerline snapshots")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    ax.set_box_aspect((1, 1, 1))
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return str(output_path)


def plot_shape_diagnostics(
    ground_truth: Dict[str, np.ndarray],
    output_path: str | Path,
    n_snapshots: int = 6,
) -> str:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
    except (ImportError, ModuleNotFoundError):
        return _centerline_pillow(ground_truth, output_path, n_snapshots)

    positions = ground_truth["position"]
    time = ground_truth["time"]
    s = ground_truth["node_arc_length"]
    tip = positions[:, :, -1]
    tip_lateral = np.linalg.norm(tip[:, :2] - tip[0, :2], axis=1)
    indices = np.linspace(0, len(time) - 1, min(n_snapshots, len(time)), dtype=int)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for idx in indices:
        axes[0, 0].plot(s, positions[idx, 0], label=f"t={time[idx]:.3f}s")
        axes[0, 1].plot(s, positions[idx, 1])

    axes[0, 0].set_title("x deflection along arc length")
    axes[0, 0].set_xlabel("s [m]")
    axes[0, 0].set_ylabel("x [m]")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=7)

    axes[0, 1].set_title("y deflection along arc length")
    axes[0, 1].set_xlabel("s [m]")
    axes[0, 1].set_ylabel("y [m]")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(tip[:, 0], tip[:, 1], color="tab:purple")
    axes[1, 0].scatter(tip[0, 0], tip[0, 1], color="black", s=30, label="start")
    axes[1, 0].scatter(tip[-1, 0], tip[-1, 1], color="tab:red", s=30, label="end")
    axes[1, 0].set_title("tip path in x-y plane")
    axes[1, 0].set_xlabel("tip x [m]")
    axes[1, 0].set_ylabel("tip y [m]")
    axes[1, 0].axis("equal")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=8)

    axes[1, 1].plot(time, tip_lateral, color="tab:orange")
    axes[1, 1].set_title(f"tip lateral displacement, max={np.max(tip_lateral):.3f} m")
    axes[1, 1].set_xlabel("time [s]")
    axes[1, 1].set_ylabel("||tip xy - initial|| [m]")
    axes[1, 1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return str(output_path)


def plot_curvature_heatmap(ground_truth: Dict[str, np.ndarray], output_path: str | Path) -> str:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
    except (ImportError, ModuleNotFoundError):
        return _curvature_pillow(ground_truth, output_path)

    kappa = ground_truth["kappa"]
    curvature = np.linalg.norm(kappa[:, :2, :], axis=1)

    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(
        curvature,
        origin="lower",
        aspect="auto",
        extent=[
            ground_truth["voronoi_arc_length"][0],
            ground_truth["voronoi_arc_length"][-1],
            ground_truth["time"][0],
            ground_truth["time"][-1],
        ],
    )
    fig.colorbar(im, ax=ax, label="curvature [1/m]")
    ax.set_xlabel("arc length [m]")
    ax.set_ylabel("time [s]")
    ax.set_title("Curvature heatmap")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return str(output_path)


def plot_sensor_timeseries(
    imu: Dict[str, np.ndarray],
    strain: Dict[str, np.ndarray],
    output_path: str | Path,
) -> str:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
    except (ImportError, ModuleNotFoundError):
        return _timeseries_pillow(imu, strain, output_path)

    time = imu["time"]

    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    axes[0].plot(time, imu["angular_velocity"][:, 0, :])
    axes[0].set_ylabel("gyro [rad/s]")
    axes[0].set_title("IMU 0 angular velocity")
    axes[1].plot(strain["time"], strain["measured_strain"][:, 0, :])
    axes[1].set_ylabel("strain")
    axes[1].set_xlabel("time [s]")
    axes[1].set_title("Strain sensor 0 gauges")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return str(output_path)


def create_centerline_gif(
    ground_truth: Dict[str, np.ndarray],
    output_path: str | Path,
    fps: int = 20,
    max_frames: int = 90,
) -> str:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    position = ground_truth["position"]
    time = ground_truth["time"]
    tip = position[:, :, -1]
    n_time = len(time)
    frame_indices = np.linspace(0, n_time - 1, min(max_frames, n_time), dtype=int)

    xyz_min = position.min(axis=(0, 2))
    xyz_max = position.max(axis=(0, 2))
    xyz_span = np.maximum(xyz_max - xyz_min, 1e-6)
    xyz_center = 0.5 * (xyz_min + xyz_max)
    xyz_half = 0.55 * float(np.max(xyz_span))

    xy_min = tip[:, :2].min(axis=0)
    xy_max = tip[:, :2].max(axis=0)
    xy_span = np.maximum(xy_max - xy_min, 1e-6)
    xy_center = 0.5 * (xy_min + xy_max)
    xy_half = 0.6 * float(np.max(xy_span))

    fig = plt.figure(figsize=(10, 5))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    axxy = fig.add_subplot(1, 2, 2)

    line3d, = ax3d.plot([], [], [], lw=3, color="tab:blue")
    tip3d = ax3d.scatter([], [], [], s=35, color="tab:red")
    pathxy, = axxy.plot([], [], lw=2.5, color="tab:purple")
    tipxy = axxy.scatter([], [], s=40, color="tab:red", zorder=3)

    ax3d.set_xlim(xyz_center[0] - xyz_half, xyz_center[0] + xyz_half)
    ax3d.set_ylim(xyz_center[1] - xyz_half, xyz_center[1] + xyz_half)
    ax3d.set_zlim(max(0.0, xyz_center[2] - xyz_half), xyz_center[2] + xyz_half)
    ax3d.set_xlabel("x [m]")
    ax3d.set_ylabel("y [m]")
    ax3d.set_zlabel("z [m]")
    ax3d.set_title("centerline deformation")
    ax3d.view_init(elev=22, azim=-62)

    axxy.set_xlim(xy_center[0] - xy_half, xy_center[0] + xy_half)
    axxy.set_ylim(xy_center[1] - xy_half, xy_center[1] + xy_half)
    axxy.set_xlabel("tip x [m]")
    axxy.set_ylabel("tip y [m]")
    axxy.set_title("tip trajectory in x-y")
    axxy.grid(True, alpha=0.3)
    axxy.set_aspect("equal", adjustable="box")

    def update(frame_number: int):
        idx = frame_indices[frame_number]
        centerline = position[idx]
        line3d.set_data(centerline[0], centerline[1])
        line3d.set_3d_properties(centerline[2])
        tip3d._offsets3d = ([tip[idx, 0]], [tip[idx, 1]], [tip[idx, 2]])
        pathxy.set_data(tip[: idx + 1, 0], tip[: idx + 1, 1])
        tipxy.set_offsets([[tip[idx, 0], tip[idx, 1]]])
        fig.suptitle(f"Cosserat rod dynamic response, t={time[idx]:.3f} s")
        return line3d, tip3d, pathxy, tipxy

    animation = FuncAnimation(fig, update, frames=len(frame_indices), interval=1000 / fps, blit=False)
    animation.save(output_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return str(output_path)


def create_default_figures(
    project_root: str | Path,
    run_id: str,
    ground_truth: Dict[str, np.ndarray],
    imu: Optional[Dict[str, np.ndarray]] = None,
    strain: Optional[Dict[str, np.ndarray]] = None,
) -> list[str]:
    root = Path(project_root)
    figure_dir = root / "outputs" / "figures"
    files = [
        plot_centerline_snapshots(ground_truth, figure_dir / f"{run_id}_centerline.png"),
        plot_shape_diagnostics(ground_truth, figure_dir / f"{run_id}_shape_diagnostics.png"),
        plot_curvature_heatmap(ground_truth, figure_dir / f"{run_id}_curvature.png"),
    ]
    if imu is not None and strain is not None:
        files.append(plot_sensor_timeseries(imu, strain, figure_dir / f"{run_id}_sensors.png"))
    return [str(Path(file).relative_to(root)) for file in files]
