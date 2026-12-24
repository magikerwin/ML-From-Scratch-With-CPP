"""Generate CNN training curves, synthetic patterns, and learned Conv2D filter figure."""

import argparse
import csv
from pathlib import Path

from plot_style import (
    BORDER_COLOR,
    DPI,
    MUTED_COLOR,
    OPT_COLORS,
    OPT_STYLES,
    TEXT_COLOR,
    TITLE_COLOR,
    apply_style,
)

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

OPT_ORDER = ["SGD+Momentum", "RMSProp", "Adam", "AdamW"]
PATTERN_NAMES = ["Horizontal", "Vertical", "Cross", "Square"]


def _load_curves(path: Path) -> dict[str, dict[str, np.ndarray]]:
    grouped: dict[str, dict[str, list[float]]] = {}
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = row["optimizer"]
            entry = grouped.setdefault(name, {"epoch": [], "loss": [], "acc": []})
            entry["epoch"].append(float(row["epoch"]))
            entry["loss"].append(float(row["train_loss"]))
            entry["acc"].append(float(row["train_acc"]))
    return {
        name: {k: np.array(v) for k, v in data.items()}
        for name, data in grouped.items()
    }


def _load_summary(path: Path) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["optimizer"]] = (float(row["test_acc"]), float(row["final_loss"]))
    return out


def _load_grids(path: Path, id_col: str, val_col: str) -> list[np.ndarray]:
    entries: dict[int, list[tuple[int, int, float]]] = {}
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            idx = int(row[id_col])
            entries.setdefault(idx, []).append((int(row["row"]), int(row["col"]), float(row[val_col])))

    grids: list[np.ndarray] = []
    for idx in sorted(entries):
        cells = entries[idx]
        max_r = max(r for r, _, _ in cells) + 1
        max_c = max(c for _, c, _ in cells) + 1
        arr = np.zeros((max_r, max_c), dtype=float)
        for r, c, v in cells:
            arr[r, c] = v
        grids.append(arr)
    return grids


def plot_cnn(data_dir: Path, out_dir: Path) -> list[Path]:
    apply_style()
    curves = _load_curves(data_dir / "cnn_curves.csv")
    summary = _load_summary(data_dir / "cnn_summary.csv")
    patterns = _load_grids(data_dir / "cnn_patterns.csv", "class_idx", "value")
    filters = _load_grids(data_dir / "cnn_filters.csv", "filter_idx", "weight")

    fig = plt.figure(figsize=(12.2, 8.2))
    outer = gridspec.GridSpec(
        3,
        1,
        height_ratios=[1.75, 0.88, 0.88],
        hspace=0.68,
        left=0.065,
        right=0.945,
        top=0.87,
        bottom=0.045,
    )

    # Top row: training loss & training accuracy curves
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.20)
    ax_loss = fig.add_subplot(top_gs[0, 0])
    ax_acc = fig.add_subplot(top_gs[0, 1])

    for name in OPT_ORDER:
        d = curves[name]
        test_acc, final_loss = summary[name]
        ax_loss.plot(
            d["epoch"],
            np.maximum(d["loss"], 1e-6),
            color=OPT_COLORS[name],
            linestyle=OPT_STYLES[name],
            linewidth=2.1,
            label=f"{name} (final={final_loss:.1e})",
        )
        ax_acc.plot(
            d["epoch"],
            d["acc"] * 100.0,
            color=OPT_COLORS[name],
            linestyle=OPT_STYLES[name],
            linewidth=2.1,
            label=f"{name} (test={test_acc * 100.0:.0f}%)",
        )

    ax_loss.set_yscale("log")
    ax_loss.set_title("Cross-Entropy Training Loss (40 epochs)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss (log scale)")
    ax_loss.set_xlim(1, 40)
    ax_loss.legend(loc="upper right", fontsize=8.0)

    ax_acc.set_title("Training Accuracy (40 epochs)")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_xlim(1, 40)
    ax_acc.set_ylim(15, 106)
    ax_acc.legend(loc="lower right", fontsize=8.0)

    for ax in (ax_loss, ax_acc):
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER_COLOR)

    # Middle row: 4 canonical 8x8 input patterns
    pat_gs = gridspec.GridSpecFromSubplotSpec(1, 6, subplot_spec=outer[1], wspace=0.25)
    pat_axes = []
    for idx in range(4):
        ax_p = fig.add_subplot(pat_gs[0, idx + 1])
        ax_p.imshow(patterns[idx], cmap="Blues", vmin=0.0, vmax=1.1, interpolation="nearest", aspect="equal")
        ax_p.set_title(PATTERN_NAMES[idx], fontsize=9.0, pad=5, fontweight="bold", color=TEXT_COLOR)
        ax_p.set_xticks([])
        ax_p.set_yticks([])
        ax_p.grid(False)
        for spine in ax_p.spines.values():
            spine.set_edgecolor(BORDER_COLOR)
            spine.set_linewidth(0.9)
        pat_axes.append(ax_p)

    # Bottom row: 6 learned 3x3 Conv2D filters (Adam CNN) with shared diverging colorbar
    filt_gs = gridspec.GridSpecFromSubplotSpec(
        1,
        7,
        subplot_spec=outer[2],
        width_ratios=[1, 1, 1, 1, 1, 1, 0.14],
        wspace=0.22,
    )
    v_abs = max(float(np.max(np.abs(f))) for f in filters)
    im = None
    filt_axes = []
    for idx, filt in enumerate(filters):
        ax_f = fig.add_subplot(filt_gs[0, idx])
        im = ax_f.imshow(
            filt,
            cmap="RdBu_r",
            vmin=-v_abs,
            vmax=v_abs,
            interpolation="nearest",
            aspect="equal",
        )
        ax_f.set_title(f"Filter {idx + 1}", fontsize=9.0, pad=5, fontweight="bold", color=TEXT_COLOR)
        ax_f.set_xticks([])
        ax_f.set_yticks([])
        ax_f.grid(False)
        for spine in ax_f.spines.values():
            spine.set_edgecolor(BORDER_COLOR)
            spine.set_linewidth(0.9)
        filt_axes.append(ax_f)

    cax = fig.add_subplot(filt_gs[0, 6])
    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=7.8, colors=TEXT_COLOR)
    cbar.outline.set_edgecolor(BORDER_COLOR)
    cbar.set_label("Weight", fontsize=8.5, color=TEXT_COLOR)

    fig.canvas.draw()
    pat_y = max(ax.get_position().y1 for ax in pat_axes) + 0.045
    filt_y = max(ax.get_position().y1 for ax in filt_axes) + 0.045
    fig.text(
        0.505,
        pat_y,
        "Canonical 8×8 Input Patterns (4 classes; noisy variants used for train/test)",
        ha="center",
        va="bottom",
        fontsize=10.2,
        fontweight="bold",
        color=TITLE_COLOR,
    )
    fig.text(
        0.505,
        filt_y,
        "Learned 3×3 Conv2D Filters (Adam-trained SimpleCNN, centered at 0)",
        ha="center",
        va="bottom",
        fontsize=10.2,
        fontweight="bold",
        color=TITLE_COLOR,
    )

    fig.suptitle(
        "C++17 2D CNN Training Curves & Learned Filters (CNN/cnn.hpp)",
        y=0.965,
        color=TITLE_COLOR,
        fontsize=13.5,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.923,
        "Conv2D (im2col + GEMM) → ReLU → MaxPool2D → Dense → Softmax on 8×8 geometric patterns",
        ha="center",
        va="center",
        color=MUTED_COLOR,
        fontsize=9.3,
    )

    out_path = out_dir / "cnn_training_and_filters.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return [out_path]


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot CNN training curves and learned filters.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with exported CSV files.")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/images"), help="Output image directory.")
    args = parser.parse_args()
    for path in plot_cnn(args.data_dir, args.out_dir):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
