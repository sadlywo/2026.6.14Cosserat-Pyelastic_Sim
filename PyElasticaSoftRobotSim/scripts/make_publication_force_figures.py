from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


PALETTE = {
    "calibrated_observer": "#3C6E8F",
    "calibrated_sensor_linear": "#3C6E8F",
    "physics_shape_fusion_static": "#8B6F47",
    "physics_shape_fusion_scan_static": "#7A8A3A",
    "true": "#222222",
    "grid": "#D9D9D9",
}

LABELS = {
    "calibrated_observer": "Calibrated observer",
    "calibrated_sensor_linear": "Calibrated observer",
    "physics_shape_fusion_static": "Physics inverse",
    "physics_shape_fusion_scan_static": "Physics inverse, position scan",
}


def _setup_matplotlib():
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "legend.frameon": False,
            "figure.dpi": 180,
        }
    )


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _method_rows(rows: list[dict], method: str, split: str = "test") -> list[dict]:
    return [row for row in rows if row["method"] == method and row["split"] == split]


def _panel_label(ax, label: str) -> None:
    ax.text(
        -0.16,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        va="top",
        ha="left",
    )


def _style_axis(ax) -> None:
    ax.grid(True, color=PALETTE["grid"], linewidth=0.5, alpha=0.65)
    ax.set_axisbelow(True)


def _plot_peak(ax, rows: list[dict]) -> None:
    methods = ["physics_shape_fusion_static", "physics_shape_fusion_scan_static", "calibrated_observer"]
    for method in methods:
        data = _method_rows(rows, method)
        x = np.asarray([float(row["true_peak_force_N"]) for row in data])
        y = np.asarray([float(row["estimated_peak_force_N"]) for row in data])
        ax.scatter(
            x,
            y,
            s=20,
            color=PALETTE[method],
            edgecolor="white",
            linewidth=0.4,
            label=LABELS[method],
            alpha=0.95,
        )
    all_true = np.asarray([float(row["true_peak_force_N"]) for row in rows if row["split"] == "test"])
    lim_max = max(1.05 * float(np.max(all_true)), 1.0)
    ax.plot([0, lim_max], [0, lim_max], color=PALETTE["true"], linestyle=(0, (3, 2)), linewidth=1.0)
    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)
    ax.set_xlabel("True peak force (N)")
    ax.set_ylabel("Estimated peak force (N)")
    ax.set_title("Held-out peak force")
    _style_axis(ax)
    ax.legend(loc="upper left", fontsize=6.5, handletextpad=0.2)


def _plot_error_summary(ax, rows: list[dict], metric: str, ylabel: str, title: str) -> None:
    methods = ["physics_shape_fusion_static", "physics_shape_fusion_scan_static", "calibrated_observer"]
    positions = np.arange(len(methods))
    means = []
    sems = []
    for method in methods:
        values = np.asarray([float(row[metric]) for row in _method_rows(rows, method)], dtype=float)
        means.append(float(np.mean(values)))
        sems.append(float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0)
        jitter = np.linspace(-0.06, 0.06, len(values)) if len(values) else []
        ax.scatter(
            np.full(len(values), positions[len(means) - 1]) + jitter,
            values,
            s=13,
            color=PALETTE[method],
            edgecolor="white",
            linewidth=0.35,
            alpha=0.85,
        )
    ax.bar(
        positions,
        means,
        yerr=sems,
        width=0.58,
        color=[PALETTE[method] for method in methods],
        alpha=0.22,
        edgecolor=[PALETTE[method] for method in methods],
        linewidth=0.8,
        capsize=2.0,
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(["Physics", "Physics\nscan", "Calibrated"], rotation=0)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    _style_axis(ax)


def _plot_example_trace(ax, npz_path: Path) -> None:
    data = np.load(npz_path, allow_pickle=True)
    time = data["time"]
    true_norm = np.linalg.norm(data["true_force"], axis=1)
    ax.plot(time, true_norm, color=PALETTE["true"], linewidth=1.6, label="True force")
    for key, method, linestyle in [
        ("physics_shape_fusion_static_estimated_force", "physics_shape_fusion_static", (0, (4, 2))),
        ("physics_shape_fusion_scan_static_estimated_force", "physics_shape_fusion_scan_static", (0, (1.3, 1.7))),
        ("calibrated_sensor_linear_estimated_force", "calibrated_sensor_linear", "solid"),
    ]:
        if key not in data.files:
            continue
        force_norm = np.linalg.norm(data[key], axis=1)
        ax.plot(
            time,
            force_norm,
            color=PALETTE[method],
            linewidth=1.2,
            linestyle=linestyle,
            label=LABELS[method],
        )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Force magnitude (N)")
    ax.set_title("Representative 5 N contact")
    _style_axis(ax)
    ax.legend(loc="upper right", fontsize=6.5, handlelength=1.5)


def save_publication_figure(fig, output_base: Path) -> None:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")


def make_force_observer_figure(summary_csv: Path, example_npz: Path, output_base: Path) -> None:
    _setup_matplotlib()
    import matplotlib.pyplot as plt

    rows = _read_csv(summary_csv)
    fig = plt.figure(figsize=(7.2, 5.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.2, 1.0, 1.0], height_ratios=[1.0, 1.0])
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, 1:])

    _plot_peak(ax_a, rows)
    _plot_error_summary(ax_b, rows, "active_force_rmse_N", "RMSE (N)", "Force error")
    _plot_error_summary(ax_c, rows, "active_direction_mean_error_deg", "Direction error (deg)", "Direction error")
    _plot_example_trace(ax_d, example_npz)

    _panel_label(ax_a, "a")
    _panel_label(ax_b, "b")
    _panel_label(ax_c, "c")
    _panel_label(ax_d, "d")

    fig.suptitle(
        "Physics-guided and calibrated force sensing in a hanging soft arm",
        fontsize=8.5,
        y=0.995,
    )
    fig.tight_layout(pad=1.0, w_pad=1.2, h_pad=1.2)
    save_publication_figure(fig, output_base)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create publication-style force-sensing figures.")
    parser.add_argument(
        "--summary-csv",
        default="outputs/force_sensing/force_grid_40mm20cm_v1/observer_evaluation_summary.csv",
    )
    parser.add_argument(
        "--example-npz",
        default="outputs/force_sensing/hanging_contact_40mm_20cm_5N/force_estimation_timeseries.npz",
    )
    parser.add_argument(
        "--output-base",
        default="outputs/force_sensing/force_grid_40mm20cm_v1/publication_force_observer",
    )
    args = parser.parse_args()
    make_force_observer_figure(
        PROJECT_ROOT / args.summary_csv,
        PROJECT_ROOT / args.example_npz,
        PROJECT_ROOT / args.output_base,
    )
    print(PROJECT_ROOT / args.output_base)


if __name__ == "__main__":
    main()
