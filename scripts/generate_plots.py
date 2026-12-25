"""One-command runner to export C++ ML plot data and regenerate all repository figures."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from plot_cnn import plot_cnn
from plot_decision_boundaries import plot_decision_boundaries
from plot_optimizers import plot_optimizers
from plot_pca import plot_pca
from plot_regression import plot_regression


def _resolve_exporter(build_dir: Path, tmp_dir: Path) -> Path:
    candidates = [
        build_dir / "export_plot_data",
        build_dir / "export_plot_data.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        raise RuntimeError("No C++ compiler found and export_plot_data binary was not present in build dir.")

    binary = tmp_dir / "export_plot_data"
    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        f"-I{REPO_ROOT}",
        f"-I{REPO_ROOT / 'include'}",
        f'-DML_DATA_DIR="{REPO_ROOT / "data"}"',
        str(SCRIPT_DIR / "export_plot_data.cpp"),
        "-o",
        str(binary),
    ]
    print(f"Compiling standalone exporter: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    return binary


def _render_all(data_dir: Path, out_dir: Path) -> list[Path]:
    outputs: list[Path] = []
    outputs.extend(plot_decision_boundaries(data_dir, out_dir))
    outputs.extend(plot_optimizers(data_dir, out_dir))
    outputs.extend(plot_regression(data_dir, out_dir))
    outputs.extend(plot_cnn(data_dir, out_dir))
    outputs.extend(plot_pca(data_dir, out_dir))
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Export C++ ML data and regenerate all PNG figures.")
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=REPO_ROOT / "build",
        help="CMake build directory containing export_plot_data (falls back to g++ if missing).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "images",
        help="Output directory for generated PNG images.",
    )
    parser.add_argument(
        "--keep-data",
        type=Path,
        default=None,
        help="Optional directory to keep exported intermediate CSV files.",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="ml_plots_") as tmp_str:
        tmp_dir = Path(tmp_str)
        data_dir = args.keep_data if args.keep_data is not None else tmp_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        exporter = _resolve_exporter(args.build_dir, tmp_dir)
        subprocess.run([str(exporter), "--out", str(data_dir)], check=True)

        outputs = _render_all(data_dir, args.out_dir)
        for path in outputs:
            print(f"Generated {path}")


if __name__ == "__main__":
    main()
