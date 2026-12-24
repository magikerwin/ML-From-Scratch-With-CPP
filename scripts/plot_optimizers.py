"""Generate optimizer trajectory and convergence curve figure from C++ CSV exports."""

import argparse
import csv
from pathlib import Path

from plot_style import (
    BORDER_COLOR,
    DPI,
    MUTED_COLOR,
    OPT_COLORS,
    OPT_STYLES,
    TITLE_COLOR,
    apply_style,
)

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

OPT_ORDER = ["SGD", "SGD+Momentum", "RMSProp", "Adam", "AdamW"]


def _load_trajectories(path: Path, x_key: str = "iter") -> dict[str, dict[str, np.ndarray]]:
    grouped: dict[str, dict[str, list[float]]] = {}
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = row["optimizer"]
            entry = grouped.setdefault(name, {"step": [], "x": [], "y": [], "loss": []})
            entry["step"].append(float(row[x_key]))
            entry["loss"].append(float(row["loss"]))
            if "x" in row and "y" in row:
                entry["x"].append(float(row["x"]))
                entry["y"].append(float(row["y"]))
    return {
        name: {k: np.array(v) for k, v in data.items() if v}
        for name, data in grouped.items()
    }


def plot_optimizers(data_dir: Path, out_dir: Path) -> list[Path]:
    apply_style()
    rosen = _load_trajectories(data_dir / "opt_rosenbrock.csv", x_key="iter")
    illcond = _load_trajectories(data_dir / "opt_illcond.csv", x_key="iter")
    mlp_moons = _load_trajectories(data_dir / "opt_mlp_moons.csv", x_key="epoch")

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.8))
    ax_r_traj, ax_r_loss = axes[0, 0], axes[0, 1]
    ax_q_traj, ax_m_loss = axes[1, 0], axes[1, 1]

    # Top-left: Rosenbrock 2D log-contours + trajectories
    rx = np.linspace(-1.55, 1.35, 300)
    ry = np.linspace(-0.35, 1.85, 300)
    rxx, ryy = np.meshgrid(rx, ry)
    rz = (1.0 - rxx) ** 2 + 10.0 * (ryy - rxx**2) ** 2
    r_levels = np.logspace(-2, 2.3, 18)
    ax_r_traj.contour(
        rxx,
        ryy,
        rz + 1e-4,
        levels=r_levels,
        norm=LogNorm(vmin=1e-2, vmax=200.0),
        cmap="Blues",
        linewidths=0.85,
        alpha=0.72,
    )
    ax_r_traj.grid(False)
    for name in OPT_ORDER:
        d = rosen[name]
        ax_r_traj.plot(
            d["x"],
            d["y"],
            color=OPT_COLORS[name],
            linestyle=OPT_STYLES[name],
            linewidth=2.0,
            label=name,
            alpha=0.92,
        )
    ax_r_traj.scatter([-1.2], [1.0], color="#0F172A", s=46, marker="o", zorder=6, label="Start (-1.2, 1.0)")
    ax_r_traj.scatter([1.0], [1.0], color="#DC2626", s=110, marker="*", zorder=7, label="Minimum (1, 1)")
    ax_r_traj.set_title("Rosenbrock Valley Trajectories (300 iters)")
    ax_r_traj.set_xlabel("x")
    ax_r_traj.set_ylabel("y")
    ax_r_traj.set_xlim(-1.55, 1.35)
    ax_r_traj.set_ylim(-0.35, 1.95)
    ax_r_traj.legend(loc="upper center", bbox_to_anchor=(0.46, 0.99), fontsize=7.4, ncol=2)

    # Top-right: Rosenbrock loss vs iteration
    for name in OPT_ORDER:
        d = rosen[name]
        ax_r_loss.plot(
            d["step"],
            np.maximum(d["loss"], 1e-7),
            color=OPT_COLORS[name],
            linestyle=OPT_STYLES[name],
            linewidth=2.0,
            label=f"{name} ({d['loss'][-1]:.2g})",
        )
    ax_r_loss.set_yscale("log")
    ax_r_loss.set_title("Rosenbrock Objective Loss (log scale)")
    ax_r_loss.set_xlabel("Iteration")
    ax_r_loss.set_ylabel("f(x, y)")
    ax_r_loss.set_xlim(0, 300)
    ax_r_loss.set_ylim(1e-6, 20)
    ax_r_loss.legend(loc="upper right", fontsize=7.8)

    # Bottom-left: Ill-conditioned quadratic contours + trajectories
    qx = np.linspace(-3.9, 2.0, 260)
    qy = np.linspace(-2.4, 2.1, 260)
    qxx, qyy = np.meshgrid(qx, qy)
    qz = 0.05 * (qxx - 1.0) ** 2 + 2.5 * (qyy + 1.0) ** 2
    q_levels = np.logspace(-1.5, 1.5, 14)
    ax_q_traj.contour(
        qxx,
        qyy,
        qz + 1e-4,
        levels=q_levels,
        norm=LogNorm(vmin=0.03, vmax=35.0),
        cmap="Blues",
        linewidths=0.85,
        alpha=0.72,
    )
    ax_q_traj.grid(False)
    for name in OPT_ORDER:
        d = illcond[name]
        ax_q_traj.plot(
            d["x"],
            d["y"],
            color=OPT_COLORS[name],
            linestyle=OPT_STYLES[name],
            linewidth=1.9,
            label=name,
            alpha=0.92,
        )
    ax_q_traj.scatter([-3.5], [1.5], color="#0F172A", s=46, marker="o", zorder=6, label="Start (-3.5, 1.5)")
    ax_q_traj.scatter([1.0], [-1.0], color="#DC2626", s=110, marker="*", zorder=7, label="Minimum (1, -1)")
    ax_q_traj.set_title("Ill-Conditioned Quadratic (κ = 50, 120 iters)")
    ax_q_traj.set_xlabel("x")
    ax_q_traj.set_ylabel("y")
    ax_q_traj.set_xlim(-3.9, 2.0)
    ax_q_traj.set_ylim(-2.4, 2.1)
    ax_q_traj.legend(loc="upper right", fontsize=7.4, ncol=2)

    # Bottom-right: MLP Cross-Entropy loss on moons.csv
    for name in OPT_ORDER:
        d = mlp_moons[name]
        ax_m_loss.plot(
            d["step"],
            np.maximum(d["loss"], 1e-6),
            color=OPT_COLORS[name],
            linestyle=OPT_STYLES[name],
            linewidth=2.0,
            label=f"{name} ({d['loss'][-1]:.2g})",
        )
    ax_m_loss.set_yscale("log")
    ax_m_loss.set_title("MLP Training Loss on moons.csv (120 epochs)")
    ax_m_loss.set_xlabel("Epoch")
    ax_m_loss.set_ylabel("Cross-Entropy Loss")
    ax_m_loss.set_xlim(1, 120)
    ax_m_loss.legend(loc="lower left", fontsize=7.8)

    for ax in axes.ravel():
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER_COLOR)

    fig.suptitle(
        "C++17 Optimizer Comparison (include/ml/optimizers.hpp)",
        y=0.975,
        color=TITLE_COLOR,
        fontsize=13.5,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.935,
        "Trajectories and convergence across non-convex Rosenbrock, ill-conditioned quadratic, and MLP training",
        ha="center",
        va="center",
        color=MUTED_COLOR,
        fontsize=9.3,
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.075, wspace=0.22, hspace=0.28)

    out_path = out_dir / "optimizer_curves.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return [out_path]


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot optimizer trajectories and loss curves.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with exported CSV files.")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/images"), help="Output image directory.")
    args = parser.parse_args()
    for path in plot_optimizers(args.data_dir, args.out_dir):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
