"""Plot C++17 (-O3) vs single-threaded OpenBLAS NumPy vs Pure Python benchmark results."""

import argparse
import csv
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from plot_style import (
    BORDER_COLOR,
    DPI,
    MUTED_COLOR,
    PALETTE,
    TEXT_COLOR,
    TITLE_COLOR,
    apply_style,
)

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

DISPLAY_NAMES = {
    "matmul": "Matmul (160×160)",
    "kmeans": "k-Means (N=1500, K=8)",
    "knn": "k-NN (1500×300, 16D)",
    "logistic_sgd": "Logistic SGD (60 ep)",
    "random_forest": "Random Forest (15 trees)",
    "mlp_adam": "MLP + Adam (40 ep)",
    "matrix_factorization": "Matrix Fact. (60 ep)",
}


def _fmt_ms(val: float) -> str:
    if val >= 100.0:
        return f"{val:.0f} ms"
    if val >= 10.0:
        return f"{val:.1f} ms"
    return f"{val:.2f} ms"


def _fmt_speedup(val: float) -> str:
    if val >= 100.0:
        return f"{val:.0f}×"
    if val >= 10.0:
        return f"{val:.1f}×"
    return f"{val:.2f}×"


def plot_benchmarks(results_csv: Path, out_path: Path) -> Path:
    apply_style()
    with results_csv.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    labels = [DISPLAY_NAMES.get(r["benchmark"], r["benchmark"]) for r in rows]
    cpp_ms = np.array([float(r["cpp_ms"]) for r in rows])
    np_ms = np.array([float(r["numpy_ms"]) for r in rows])
    py_ms = np.array([float(r["python_ms"]) for r in rows])
    sp_np = np.array([float(r["speedup_vs_numpy"]) for r in rows])
    sp_py = np.array([float(r["speedup_vs_python"]) for r in rows])

    # Display first workload at top of horizontal bar chart
    y = np.arange(len(rows))[::-1]
    fig, (ax_time, ax_sp) = plt.subplots(1, 2, figsize=(13.2, 5.9), sharey=True)

    # Left panel: Median execution time (ms, log scale)
    h_t = 0.25
    b_cpp = ax_time.barh(y + h_t, cpp_ms, height=h_t, color=PALETTE["blue"], label="C++17 (-O3)", zorder=3)
    b_np = ax_time.barh(y, np_ms, height=h_t, color=PALETTE["teal"], label="NumPy (OpenBLAS 1T)", zorder=3)
    b_py = ax_time.barh(y - h_t, py_ms, height=h_t, color=PALETTE["slate"], label="Pure Python", zorder=3)

    ax_time.set_xscale("log")
    t_min = min(cpp_ms.min(), np_ms.min(), py_ms.min())
    t_max = max(cpp_ms.max(), np_ms.max(), py_ms.max())
    ax_time.set_xlim(t_min * 0.55, t_max * 4.2)
    ax_time.set_title("Median Runtime (lower is better)", pad=10)
    ax_time.set_xlabel("Time (ms, log scale)")
    ax_time.set_yticks(y)
    ax_time.set_yticklabels(labels, fontsize=9.2, color=TITLE_COLOR, fontweight="bold")
    ax_time.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax_time.grid(axis="x", which="major", alpha=0.85)
    ax_time.grid(axis="y", visible=False)
    ax_time.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
        fontsize=8.0,
    )

    for bars, vals in ((b_cpp, cpp_ms), (b_np, np_ms), (b_py, py_ms)):
        for bar, val in zip(bars, vals):
            ax_time.text(
                val * 1.12,
                bar.get_y() + bar.get_height() / 2.0,
                _fmt_ms(val),
                va="center",
                ha="left",
                fontsize=7.1,
                color=TEXT_COLOR,
            )

    # Right panel: C++17 speedup factor (log scale) with 1x parity line
    h_s = 0.34
    bs_py = ax_sp.barh(
        y + h_s / 2.0,
        sp_py,
        height=h_s,
        color=PALETTE["orange"],
        label="C++ vs. Pure Python",
        zorder=3,
    )
    bs_np = ax_sp.barh(
        y - h_s / 2.0,
        sp_np,
        height=h_s,
        color=PALETTE["violet"],
        label="C++ vs. NumPy (OpenBLAS 1T)",
        zorder=3,
    )

    ax_sp.set_xscale("log")
    s_min = min(sp_np.min(), sp_py.min(), 0.12)
    s_max = max(sp_np.max(), sp_py.max())
    ax_sp.set_xlim(s_min * 0.65, s_max * 3.4)
    ax_sp.axvline(1.0, color="#DC2626", linestyle="--", linewidth=1.35, zorder=4, label="1× parity")
    ax_sp.set_title("C++17 (-O3) Speedup Factor (> 1× means C++ faster)", pad=10)
    ax_sp.set_xlabel("Speedup (×, log scale)")
    ax_sp.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax_sp.grid(axis="x", which="major", alpha=0.85)
    ax_sp.grid(axis="y", visible=False)
    ax_sp.tick_params(axis="y", length=0)
    ax_sp.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
        fontsize=7.8,
    )

    for bars, vals in ((bs_py, sp_py), (bs_np, sp_np)):
        for bar, val in zip(bars, vals):
            # Avoid overlapping the dashed 1x parity line when a bar ends just left of 1.0
            x_pos = max(val, 1.0) * 1.12 if 0.65 <= val < 1.0 else val * 1.13
            ax_sp.text(
                x_pos,
                bar.get_y() + bar.get_height() / 2.0,
                _fmt_speedup(val),
                va="center",
                ha="left",
                fontsize=7.4,
                color=TEXT_COLOR,
                fontweight="bold",
            )

    for ax in (ax_time, ax_sp):
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER_COLOR)

    fig.suptitle(
        "Single-Threaded Benchmarks: C++17 (-O3) vs. NumPy (OpenBLAS 1T) vs. Pure Python",
        y=0.962,
        color=TITLE_COLOR,
        fontsize=13.5,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.912,
        "Median of 5 timed runs (1 warmup) on identical CSV datasets — g++ 13.3.0, Python 3.12.3, NumPy 1.26.4",
        ha="center",
        va="center",
        color=MUTED_COLOR,
        fontsize=9.2,
    )
    fig.subplots_adjust(left=0.165, right=0.978, top=0.835, bottom=0.195, wspace=0.07)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark comparison PNG figure.")
    parser.add_argument("--results", type=Path, default=BENCH_DIR / "results.csv")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "images" / "benchmarks.png")
    args = parser.parse_args()
    out = plot_benchmarks(args.results, args.out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
