"""Generate linear and non-linear regression comparison figure from C++ CSV exports."""

import argparse
import csv
from pathlib import Path

from plot_style import (
    BORDER_COLOR,
    DPI,
    MUTED_COLOR,
    PALETTE,
    TITLE_COLOR,
    apply_style,
)

import matplotlib.pyplot as plt
import numpy as np


def _load_dict_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_regression(data_dir: Path, out_dir: Path) -> list[Path]:
    apply_style()
    lin_pts = _load_dict_csv(data_dir / "reg_linear_points.csv")
    lin_curve = _load_dict_csv(data_dir / "reg_linear_curve.csv")
    lin_metrics = {r["model"]: r for r in _load_dict_csv(data_dir / "reg_linear_metrics.csv")}

    nl_pts = _load_dict_csv(data_dir / "reg_nonlinear_points.csv")
    nl_curve = _load_dict_csv(data_dir / "reg_nonlinear_curve.csv")
    nl_metrics = {r["model"]: r for r in _load_dict_csv(data_dir / "reg_nonlinear_metrics.csv")}

    fig, (ax_lin, ax_nl) = plt.subplots(1, 2, figsize=(12.6, 5.2))

    # Left: Linear regression (OLS vs SGD/Adam + residual segments)
    lx = np.array([float(r["x"]) for r in lin_pts])
    ly = np.array([float(r["y"]) for r in lin_pts])
    cx = np.array([float(r["x"]) for r in lin_curve])
    c_ols = np.array([float(r["ols_pred"]) for r in lin_curve])
    c_sgd = np.array([float(r["sgd_pred"]) for r in lin_curve])

    ols_m = lin_metrics["ols"]
    sgd_m = lin_metrics["sgd_adam"]
    ols_b, ols_w = float(ols_m["intercept"]), float(ols_m["slope"])
    ols_y_hat = ols_b + ols_w * lx

    for xi, yi, yhi in zip(lx, ly, ols_y_hat):
        ax_lin.plot([xi, xi], [yi, yhi], color="#94A3B8", linewidth=0.9, alpha=0.65, zorder=1)
    ax_lin.scatter(
        lx,
        ly,
        color=PALETTE["slate"],
        s=34,
        edgecolors="#FFFFFF",
        linewidths=0.65,
        label="Data (y = 1.5 + 2.2x + ε)",
        zorder=3,
    )
    ax_lin.plot(
        cx,
        c_ols,
        color=PALETTE["blue"],
        linewidth=2.3,
        label=f"SimpleLinearReg OLS (RMSE={float(ols_m['rmse']):.3f}, R²={float(ols_m['r2']):.3f})",
        zorder=4,
    )
    ax_lin.plot(
        cx,
        c_sgd,
        color=PALETTE["orange"],
        linewidth=2.0,
        linestyle="--",
        label=f"MultiVarLinReg Adam (RMSE={float(sgd_m['rmse']):.3f}, R²={float(sgd_m['r2']):.3f})",
        zorder=5,
    )
    ax_lin.set_title("Linear Fit: OLS vs Adam SGD (with residuals)")
    ax_lin.set_xlabel("x")
    ax_lin.set_ylabel("y")
    ax_lin.set_xlim(-2.25, 5.25)
    ax_lin.legend(loc="upper left", fontsize=7.9)

    # Right: Non-linear 1D regression
    nx = np.array([float(r["x"]) for r in nl_pts])
    ny = np.array([float(r["y"]) for r in nl_pts])
    is_train = np.array([r["split"] == "train" for r in nl_pts])

    ncx = np.array([float(r["x"]) for r in nl_curve])
    true_y = np.array([float(r["true_y"]) for r in nl_curve])

    ax_nl.scatter(
        nx[is_train],
        ny[is_train],
        color="#64748B",
        marker="o",
        s=26,
        alpha=0.75,
        edgecolors="#FFFFFF",
        linewidths=0.5,
        label="Train (80%)",
        zorder=2,
    )
    ax_nl.scatter(
        nx[~is_train],
        ny[~is_train],
        color="#0F172A",
        marker="D",
        s=32,
        edgecolors="#FFFFFF",
        linewidths=0.6,
        label="Test (20%)",
        zorder=3,
    )
    ax_nl.plot(
        ncx,
        true_y,
        color="#0F172A",
        linewidth=1.6,
        linestyle=":",
        label="True: sin(x) + 0.25x",
        zorder=4,
    )

    series = [
        ("knn", "k-NN (k=5)", PALETTE["teal"], "-.", 1.9),
        ("tree", "CART Tree (depth=4)", PALETTE["violet"], "-", 1.8),
        ("rf", "Random Forest (25)", PALETTE["orange"], "-", 2.0),
        ("mlp", "MLP (Tanh+Linear)", PALETTE["blue"], "-", 2.2),
    ]
    for key, label, color, ls, lw in series:
        m = nl_metrics[key]
        ax_nl.plot(
            ncx,
            np.array([float(r[key]) for r in nl_curve]),
            color=color,
            linestyle=ls,
            linewidth=lw,
            label=f"{label} (RMSE={float(m['test_rmse']):.3f}, R²={float(m['test_r2']):.3f})",
            alpha=0.92,
            zorder=5,
        )

    ax_nl.set_title("Non-Linear Fit: sin(x) + 0.25x + noise")
    ax_nl.set_xlabel("x")
    ax_nl.set_ylabel("y")
    ax_nl.set_xlim(-3.6, 3.6)
    ax_nl.legend(loc="upper left", fontsize=7.5)

    for ax in (ax_lin, ax_nl):
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER_COLOR)

    fig.suptitle(
        "C++17 Regression Model Comparisons",
        y=0.97,
        color=TITLE_COLOR,
        fontsize=13.5,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.915,
        "Closed-form OLS vs Adam SGD on linear data, and non-parametric / tree / ensemble / neural fits on sin(x) + 0.25x",
        ha="center",
        va="center",
        color=MUTED_COLOR,
        fontsize=9.2,
    )
    fig.subplots_adjust(left=0.06, right=0.985, top=0.84, bottom=0.12, wspace=0.17)

    out_path = out_dir / "regression_fits.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return [out_path]


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot linear and non-linear regression fits.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with exported CSV files.")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/images"), help="Output image directory.")
    args = parser.parse_args()
    for path in plot_regression(args.data_dir, args.out_dir):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
