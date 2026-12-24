"""Generate decision boundary figures from C++ exported CSV files."""

import argparse
import csv
from pathlib import Path

from plot_style import (
    BORDER_COLOR,
    DPI,
    MUTED_COLOR,
    PALETTE,
    TEXT_COLOR,
    TITLE_COLOR,
    apply_style,
)

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np


def _load_dict_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_metrics(path: Path) -> dict[str, float]:
    return {row["model"]: float(row["test_acc"]) for row in _load_dict_csv(path)}


def _plot_grid_figure(
    points_path: Path,
    grid_path: Path,
    metrics_path: Path,
    out_path: Path,
    models: list[tuple[str, str]],
    ncols: int,
    nrows: int,
    figsize: tuple[float, float],
    x_col: str,
    y_col: str,
    x_label: str,
    y_label: str,
    class_colors: list[str],
    class_fills: list[str],
    class_names: list[str],
    title: str,
    subtitle: str,
) -> Path:
    pts_rows = _load_dict_csv(points_path)
    grid_rows = _load_dict_csv(grid_path)
    metrics = _load_metrics(metrics_path)

    px = np.array([float(r[x_col]) for r in pts_rows])
    py = np.array([float(r[y_col]) for r in pts_rows])
    plabel = np.array([int(r["label"]) for r in pts_rows])
    is_train = np.array([r["split"] == "train" for r in pts_rows])

    gx_flat = np.array([float(r[x_col]) for r in grid_rows])
    gy_flat = np.array([float(r[y_col]) for r in grid_rows])
    res = int(round(np.sqrt(len(grid_rows))))
    gx = gx_flat.reshape(res, res)
    gy = gy_flat.reshape(res, res)

    num_classes = len(class_colors)
    fill_cmap = ListedColormap(class_fills)
    contour_levels = np.arange(-0.5, num_classes + 0.5, 1.0)
    boundary_levels = np.arange(0.5, num_classes - 0.5, 1.0)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        sharex=True,
        sharey=True,
        constrained_layout=False,
    )
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (key, label) in zip(axes_flat, models):
        z = np.array([int(r[key]) for r in grid_rows]).reshape(res, res)
        ax.contourf(gx, gy, z, levels=contour_levels, cmap=fill_cmap, alpha=0.88)
        ax.contour(
            gx,
            gy,
            z,
            levels=boundary_levels,
            colors=["#334155"],
            linewidths=1.0,
            alpha=0.7,
        )

        for cls_idx in range(num_classes):
            c_train = is_train & (plabel == cls_idx)
            c_test = (~is_train) & (plabel == cls_idx)
            ax.scatter(
                px[c_train],
                py[c_train],
                c=class_colors[cls_idx],
                marker="o",
                s=24,
                edgecolors="#FFFFFF",
                linewidths=0.6,
                alpha=0.92,
                zorder=3,
            )
            ax.scatter(
                px[c_test],
                py[c_test],
                c=class_colors[cls_idx],
                marker="D",
                s=30,
                edgecolors="#0F172A",
                linewidths=0.75,
                alpha=0.98,
                zorder=4,
            )

        acc_pct = metrics[key] * 100.0
        ax.set_title(f"{label}  (Test Acc: {acc_pct:.1f}%)", pad=7, fontsize=10.5)
        ax.grid(False)
        ax.set_xlim(gx.min(), gx.max())
        ax.set_ylim(gy.min(), gy.max())
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER_COLOR)

    for r in range(nrows):
        axes_flat[r * ncols].set_ylabel(y_label, color=TEXT_COLOR)
    for c in range(ncols):
        axes_flat[(nrows - 1) * ncols + c].set_xlabel(x_label, color=TEXT_COLOR)

    handles = [
        mlines.Line2D(
            [],
            [],
            color=class_colors[i],
            marker="o",
            linestyle="None",
            markersize=6.5,
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.6,
            label=class_names[i],
        )
        for i in range(num_classes)
    ]
    handles.extend(
        [
            mlines.Line2D(
                [],
                [],
                color="#475569",
                marker="o",
                linestyle="None",
                markersize=6.0,
                markeredgecolor="#FFFFFF",
                markeredgewidth=0.6,
                label="Train (80%)",
            ),
            mlines.Line2D(
                [],
                [],
                color="#475569",
                marker="D",
                linestyle="None",
                markersize=6.0,
                markeredgecolor="#0F172A",
                markeredgewidth=0.75,
                label="Test (20%)",
            ),
        ]
    )

    fig.suptitle(title, y=0.975, color=TITLE_COLOR, fontsize=13.5, fontweight="bold")
    fig.text(0.5, 0.927, subtitle, ha="center", va="center", color=MUTED_COLOR, fontsize=9.3)
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        bbox_to_anchor=(0.5, 0.015),
        frameon=True,
        edgecolor=BORDER_COLOR,
        fontsize=8.8,
    )
    fig.subplots_adjust(left=0.065, right=0.985, top=0.87, bottom=0.11, wspace=0.10, hspace=0.22)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return out_path


def plot_decision_boundaries(data_dir: Path, out_dir: Path) -> list[Path]:
    apply_style()
    moons_out = _plot_grid_figure(
        points_path=data_dir / "moons_points.csv",
        grid_path=data_dir / "moons_grid.csv",
        metrics_path=data_dir / "moons_metrics.csv",
        out_path=out_dir / "moons_decision_boundaries.png",
        models=[
            ("perceptron", "Perceptron"),
            ("logistic", "Logistic Regression"),
            ("knn", "k-NN (k=5)"),
            ("tree", "CART Decision Tree"),
            ("rf", "Random Forest (25 trees)"),
            ("mlp", "MLP (2-16-8-2, Adam)"),
        ],
        ncols=3,
        nrows=2,
        figsize=(12.2, 7.6),
        x_col="x1",
        y_col="x2",
        x_label="Standardized x1",
        y_label="Standardized x2",
        class_colors=[PALETTE["blue"], PALETTE["orange"]],
        class_fills=["#DBEAFE", "#FFEDD5"],
        class_names=["Class 0", "Class 1"],
        title="Decision Boundaries on moons.csv (C++17 Classifiers)",
        subtitle="Linear models underfit the interleaved half-moons while non-linear models separate both classes",
    )

    blobs_out = _plot_grid_figure(
        points_path=data_dir / "blobs_points.csv",
        grid_path=data_dir / "blobs_grid.csv",
        metrics_path=data_dir / "blobs_metrics.csv",
        out_path=out_dir / "blobs_decision_boundaries.png",
        models=[
            ("knn", "k-NN (k=5)"),
            ("tree", "CART Decision Tree"),
            ("rf", "Random Forest (25 trees)"),
            ("mlp", "MLP (2-16-8-3, Adam)"),
        ],
        ncols=2,
        nrows=2,
        figsize=(9.8, 8.2),
        x_col="f2",
        y_col="f3",
        x_label="Standardized f2",
        y_label="Standardized f3",
        class_colors=[PALETTE["blue"], PALETTE["orange"], PALETTE["teal"]],
        class_fills=["#DBEAFE", "#FFEDD5", "#CCFBF1"],
        class_names=["Class 0", "Class 1", "Class 2"],
        title="3-Class Decision Boundaries on blobs_3class.csv (f2 vs f3)",
        subtitle="Standardized 2D feature slice comparing distance-based, axis-aligned, ensemble, and neural boundaries",
    )
    return [moons_out, blobs_out]


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot 2D decision boundaries from exported CSVs.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with exported CSV files.")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/images"), help="Output image directory.")
    args = parser.parse_args()
    for path in plot_decision_boundaries(args.data_dir, args.out_dir):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
