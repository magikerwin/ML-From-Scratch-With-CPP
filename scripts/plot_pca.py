"""Generate 3-panel PCA analysis figure from C++ exported CSVs."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_style import DPI, MUTED_COLOR, PALETTE, TEXT_COLOR, TITLE_COLOR, apply_style


def _read_csv(path: Path) -> list[dict[str, float]]:
    with path.open(newline="", encoding="utf-8") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def plot_pca(data_dir: Path, out_dir: Path) -> list[Path]:
    apply_style()
    pts = _read_csv(data_dir / "pca_2d_points.csv")
    axes_rows = _read_csv(data_dir / "pca_2d_axes.csv")
    blobs = _read_csv(data_dir / "pca_blobs_2d.csv")
    scree = _read_csv(data_dir / "pca_scree.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.4))
    fig.subplots_adjust(wspace=0.30, top=0.82, bottom=0.16, left=0.055, right=0.955)
    fig.suptitle(
        "PCA (Jacobi Eigendecomposition): Principal Axes, 4D Projection & Scree Spectrum",
        color=TITLE_COLOR,
        y=0.96,
    )

    # Panel A: 2D Principal Axes & 1D Projection Residuals
    xs = np.array([r["x"] for r in pts])
    ys = np.array([r["y"] for r in pts])
    xp = np.array([r["x_proj"] for r in pts])
    yp = np.array([r["y_proj"] for r in pts])

    for i in range(0, len(pts), 2):
        ax1.plot([xs[i], xp[i]], [ys[i], yp[i]], color="#CBD5E1", lw=0.75, zorder=1)
    ax1.scatter(xs, ys, s=22, color=PALETTE["blue"], alpha=0.65, edgecolors="white", linewidths=0.35, label="Samples", zorder=2)
    ax1.scatter(xp, yp, s=11, color=PALETTE["orange"], alpha=0.75, label="1D PC1 proj.", zorder=3)

    colors_pc = [PALETTE["orange"], PALETTE["teal"]]
    for idx, row in enumerate(axes_rows):
        mx, my = row["mean_x"], row["mean_y"]
        scale = 2.0 * row["std_dev"]
        vx, vy = row["vx"] * scale, row["vy"] * scale
        pct = row["variance_ratio"] * 100.0
        ax1.annotate(
            "",
            xy=(mx + vx, my + vy),
            xytext=(mx, my),
            arrowprops={"arrowstyle": "-|>", "color": colors_pc[idx], "lw": 2.3, "mutation_scale": 13},
            zorder=4,
        )
        ax1.plot([], [], color=colors_pc[idx], lw=2.3, label=f"PC{idx + 1} ({pct:.1f}%)")

    ax1.set_title("2D Principal Axes & 1D Projection")
    ax1.set_xlabel("Feature x1")
    ax1.set_ylabel("Feature x2")
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.legend(loc="upper left", fontsize=7.6)

    # Panel B: 4D blobs_3class.csv projected to 2D PCA
    class_colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["teal"]]
    for cls in (0, 1, 2):
        pc1 = [r["pc1"] for r in blobs if int(round(r["label"])) == cls]
        pc2 = [r["pc2"] for r in blobs if int(round(r["label"])) == cls]
        ax2.scatter(
            pc1,
            pc2,
            s=28,
            color=class_colors[cls],
            alpha=0.82,
            edgecolors="white",
            linewidths=0.45,
            label=f"Class {cls}",
            zorder=3,
        )
    r1 = scree[0]["variance_ratio"] * 100.0
    r2 = scree[1]["variance_ratio"] * 100.0
    ax2.set_title("4D blobs_3class.csv -> 2D PCA")
    ax2.set_xlabel(f"PC1 ({r1:.1f}% variance)")
    ax2.set_ylabel(f"PC2 ({r2:.1f}% variance)")
    ax2.legend(loc="best", fontsize=7.8)

    # Panel C: Explained Variance Scree + Cumulative Curve
    comps = np.array([int(round(r["component"])) for r in scree])
    ratios = np.array([r["variance_ratio"] * 100.0 for r in scree])
    cum = np.array([r["cumulative_ratio"] * 100.0 for r in scree])

    bars = ax3.bar(
        comps,
        ratios,
        width=0.56,
        color=PALETTE["blue"],
        alpha=0.85,
        edgecolor="white",
        linewidth=0.6,
        label="Individual (%)",
        zorder=2,
    )
    ax3.plot(
        comps,
        cum,
        color=PALETTE["orange"],
        marker="o",
        markersize=5.5,
        lw=2.1,
        label="Cumulative (%)",
        zorder=4,
    )
    for bar, val in zip(bars, ratios):
        ax3.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.2,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=TEXT_COLOR,
        )
    for x_c, c_val in zip(comps, cum):
        if x_c == 1:
            continue
        ax3.text(
            x_c,
            c_val + 4.5,
            f"{c_val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=PALETTE["orange"],
            fontweight="bold",
        )
    ax3.set_title("Explained Variance Scree (4D)")
    ax3.set_xlabel("Principal Component")
    ax3.set_ylabel("Explained Variance (%)")
    ax3.set_xticks(comps)
    ax3.set_xticklabels([f"PC{c}" for c in comps])
    ax3.set_ylim(0, 118)
    ax3.legend(loc="center right", fontsize=7.8)

    out_path = out_dir / "pca_analysis.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, facecolor=fig.get_facecolor())
    plt.close(fig)
    return [out_path]
