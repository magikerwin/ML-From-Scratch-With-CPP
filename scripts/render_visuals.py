"""Render subtractive 2x HTML/SVG technical visuals via headless Chrome."""

import argparse
import shutil
import struct
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
VISUALS_DIR = REPO_ROOT / "docs" / "visuals"
IMAGES_DIR = REPO_ROOT / "docs" / "images"

if str(REPO_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

VISUALS: dict[str, tuple[Path, Path, int, int]] = {
    "benchmarks": (VISUALS_DIR / "benchmarks.html", IMAGES_DIR / "benchmarks.png", 960, 520),
    "architecture": (VISUALS_DIR / "architecture.html", IMAGES_DIR / "architecture.png", 960, 490),
    "cnn": (VISUALS_DIR / "cnn_im2col_flow.html", IMAGES_DIR / "cnn_im2col_flow.png", 960, 450),
    "cart": (VISUALS_DIR / "cart_rf_pipeline.html", IMAGES_DIR / "cart_rf_pipeline.png", 960, 460),
}


def _find_chrome() -> str:
    chrome = (
        shutil.which("google-chrome")
        or shutil.which("chromium")
        or shutil.which("chromium-browser")
    )
    if chrome is None:
        raise RuntimeError("No headless Chrome or Chromium executable found on PATH.")
    return chrome


def _png_dimensions(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        header = f.read(24)
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError(f"Invalid PNG output: {path}")
    width, height = struct.unpack(">II", header[16:24])
    return width, height


def render_one(slug: str, chrome: str) -> None:
    html_path, png_path, width, height = VISUALS[slug]
    if slug == "benchmarks":
        from plot_benchmarks import generate_benchmark_html

        generate_benchmark_html(REPO_ROOT / "benchmarks" / "results.csv", html_path)

    if not html_path.is_file():
        raise FileNotFoundError(f"Missing HTML source: {html_path}")

    png_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--force-device-scale-factor=2",
        f"--window-size={width},{height}",
        "--hide-scrollbars",
        f"--screenshot={png_path.resolve()}",
        html_path.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    px_w, px_h = _png_dimensions(png_path)
    print(f"Rendered {slug}: {png_path.relative_to(REPO_ROOT)} ({px_w}x{px_h})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 2x HTML/SVG visuals via headless Chrome.")
    parser.add_argument(
        "--only",
        choices=["all", *VISUALS.keys()],
        default="all",
        help="Render a single visual slug or all visuals.",
    )
    args = parser.parse_args()
    chrome = _find_chrome()
    targets = list(VISUALS.keys()) if args.only == "all" else [args.only]
    for slug in targets:
        render_one(slug, chrome)


if __name__ == "__main__":
    main()
