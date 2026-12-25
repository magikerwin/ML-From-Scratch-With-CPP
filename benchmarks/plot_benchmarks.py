"""Generate subtractive 2x HTML/SVG benchmark chart rendered via headless Chrome."""

import argparse
import csv
import html
import math
import shutil
import subprocess
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
DEFAULT_HTML = REPO_ROOT / "docs" / "visuals" / "benchmarks.html"

DISPLAY_NAMES = {
    "matmul": "Matmul (160×160)",
    "kmeans": "k-Means (N = 1,500, K = 8)",
    "knn": "k-NN (1,500 × 300, 16D)",
    "logistic_sgd": "Logistic SGD (60 ep)",
    "random_forest": "Random Forest (15 trees)",
    "mlp_adam": "MLP + Adam (40 ep, bs = 16)",
    "matrix_factorization": "Matrix Fact. (60 ep)",
}


def _fmt_ms(val: float) -> str:
    if val >= 100.0:
        return f"{val:,.0f}"
    if val >= 10.0:
        return f"{val:.1f}"
    return f"{val:.2f}"


def _fmt_speedup(val: float) -> str:
    if val >= 100.0:
        return f"{val:.0f}×"
    if val >= 10.0:
        return f"{val:.1f}×"
    return f"{val:.2f}×"


def _log_x(val: float, v_min: float, v_max: float, x0: float, x1: float) -> float:
    lo = math.log10(v_min)
    hi = math.log10(v_max)
    clamped = max(v_min, min(v_max, val))
    return x0 + (math.log10(clamped) - lo) / (hi - lo) * (x1 - x0)


def generate_benchmark_html(results_csv: Path, html_path: Path = DEFAULT_HTML) -> Path:
    """Build standalone 960x520 subtractive HTML/SVG figure from benchmarks/results.csv."""
    with results_csv.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Sort descending by C++ speedup vs NumPy for a clean monotonic visual slope across 1x
    rows.sort(key=lambda r: float(r["speedup_vs_numpy"]), reverse=True)

    # Compute dynamic heading and adaptive log bounds from measured CSV
    sp_py_vals = [float(r["speedup_vs_python"]) for r in rows]
    sp_np_vals = [float(r["speedup_vs_numpy"]) for r in rows]
    all_ms = [float(r[k]) for r in rows for k in ("cpp_ms", "numpy_ms", "python_ms")]
    lo_py = min(sp_py_vals)
    hi_py = max(sp_py_vals)
    np_wins = sum(1 for v in sp_np_vals if v > 1.0)
    heading = (
        f"C++17 beats Python {_fmt_speedup(lo_py)} to {_fmt_speedup(hi_py)} "
        f"and leads NumPy on {np_wins} of {len(rows)} workloads"
    )

    width = 960
    height = 520
    # Left panel: median runtime (ms, log scale)
    lx0, lx1 = 218.0, 528.0
    lt_min = min(0.2, min(all_ms) * 0.65)
    lt_max = max(5000.0, max(all_ms) * 2.2)
    # Right panel: speedup vs NumPy 1T (log scale)
    rx0, rx1 = 592.0, 912.0
    rs_min = min(0.04, min(sp_np_vals) * 0.45)
    rs_max = max(650.0, max(sp_np_vals) * 2.4)

    y_top = 114.0
    row_step = 51.0
    svg_parts: list[str] = []

    # Quiet vertical hairlines and ticks
    for tick, label in ((0.3, "0.3"), (1.0, "1"), (10.0, "10"), (100.0, "100"), (1000.0, "1,000")):
        if lt_min <= tick <= lt_max:
            tx = _log_x(tick, lt_min, lt_max, lx0, lx1)
            svg_parts.append(
                f'<line x1="{tx:.1f}" y1="90" x2="{tx:.1f}" y2="454" stroke="#E5E7EB" stroke-width="1"/>'
                f'<text x="{tx:.1f}" y="472" text-anchor="middle" font-size="11" fill="#575B5F">{label}</text>'
            )

    for tick, label in ((0.1, "0.1×"), (1.0, "1×"), (10.0, "10×"), (100.0, "100×")):
        if rs_min <= tick <= rs_max:
            tx = _log_x(tick, rs_min, rs_max, rx0, rx1)
            is_parity = tick == 1.0
            stroke = "#111111" if is_parity else "#E5E7EB"
            dash = ' stroke-dasharray="4 3"' if is_parity else ""
            sw = "1.25" if is_parity else "1"
            y_start = 86 if is_parity else 90
            svg_parts.append(
                f'<line x1="{tx:.1f}" y1="{y_start}" x2="{tx:.1f}" y2="454" '
                f'stroke="{stroke}" stroke-width="{sw}"{dash}/>'
                f'<text x="{tx:.1f}" y="472" text-anchor="middle" font-size="11" '
                f'fill="{"#111111" if is_parity else "#575B5F"}" '
                f'font-weight="{"600" if is_parity else "400"}">{label}</text>'
            )

    # Panel column headers
    svg_parts.append(
        f'<text x="{lx0:.1f}" y="72" font-size="12" font-weight="600" fill="#111111">'
        "Median runtime (ms, log scale)</text>"
        f'<text x="{rx0:.1f}" y="72" font-size="12" font-weight="600" fill="#111111">'
        "C++17 speedup vs NumPy 1T (log scale)</text>"
    )

    # Subtle direction cues around 1x parity line
    px_parity = _log_x(1.0, rs_min, rs_max, rx0, rx1)
    svg_parts.append(
        f'<text x="{px_parity - 8:.1f}" y="492" text-anchor="end" font-size="10.5" fill="#575B5F">'
        "OpenBLAS faster</text>"
        f'<text x="{px_parity + 8:.1f}" y="492" text-anchor="start" font-size="10.5" fill="#E8431F" '
        'font-weight="600">C++17 faster</text>'
    )
    svg_parts.append(
        f'<text x="{(lx0 + lx1) / 2:.1f}" y="492" text-anchor="middle" font-size="10.5" fill="#575B5F">'
        "g++ -O3 -march=native, OPENBLAS_NUM_THREADS=1, median of 5</text>"
    )

    # Inline top-row direct series key for left panel (no boxed legend)
    svg_parts.append(
        f'<rect x="{lx0:.1f}" y="82" width="10" height="5" fill="#E8431F"/>'
        f'<text x="{lx0 + 14:.1f}" y="88" font-size="10.5" fill="#111111" font-weight="600">C++17 native</text>'
        f'<rect x="{lx0 + 98:.1f}" y="82" width="10" height="5" fill="#575B5F"/>'
        f'<text x="{lx0 + 112:.1f}" y="88" font-size="10.5" fill="#575B5F">NumPy 1T</text>'
        f'<rect x="{lx0 + 178:.1f}" y="82" width="10" height="5" fill="#C7CDD4"/>'
        f'<text x="{lx0 + 192:.1f}" y="88" font-size="10.5" fill="#575B5F">Pure Python</text>'
    )

    # Axis baselines
    svg_parts.append(
        f'<line x1="{lx0:.1f}" y1="454" x2="{lx1:.1f}" y2="454" stroke="#D8DCE0" stroke-width="1"/>'
        f'<line x1="{rx0:.1f}" y1="454" x2="{rx1:.1f}" y2="454" stroke="#D8DCE0" stroke-width="1"/>'
    )

    for idx, r in enumerate(rows):
        yc = y_top + idx * row_step
        name = html.escape(DISPLAY_NAMES.get(r["benchmark"], r["benchmark"]))
        cpp_ms = float(r["cpp_ms"])
        np_ms = float(r["numpy_ms"])
        py_ms = float(r["python_ms"])
        sp_np = float(r["speedup_vs_numpy"])
        sp_py = float(r["speedup_vs_python"])

        if idx > 0:
            svg_parts.append(
                f'<line x1="28" y1="{yc - 25:.1f}" x2="{width - 28}" y2="{yc - 25:.1f}" '
                'stroke="#F1F3F5" stroke-width="1"/>'
            )

        # Row label (workload name + compact vs Python multiplier once, cleanly muted)
        svg_parts.append(
            f'<text x="206" y="{yc - 2:.1f}" text-anchor="end" font-size="12" '
            f'font-weight="600" fill="#111111">{name}</text>'
            f'<text x="206" y="{yc + 13:.1f}" text-anchor="end" font-size="10.5" '
            f'fill="#575B5F">{_fmt_speedup(sp_py)} vs Python</text>'
        )

        # Left panel: 3 clean thin horizontal bars (C++, NumPy, Python)
        bar_h = 8.0
        for dy, val, color, text_color, fw in (
            (-12.5, cpp_ms, "#E8431F", "#111111", "600"),
            (-2.5, np_ms, "#575B5F", "#575B5F", "400"),
            (7.5, py_ms, "#C7CDD4", "#575B5F", "400"),
        ):
            bx = _log_x(val, lt_min, lt_max, lx0, lx1)
            bw = max(2.0, bx - lx0)
            svg_parts.append(
                f'<rect x="{lx0:.1f}" y="{yc + dy:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" '
                f'fill="{color}"/>'
                f'<text x="{lx0 + bw + 5:.1f}" y="{yc + dy + 7.2:.1f}" font-size="10" '
                f'font-weight="{fw}" fill="{text_color}" class="halo">{_fmt_ms(val)}</text>'
            )

        # Right panel: diverging bar from 1x parity line (C++ vs NumPy 1T)
        bx_sp = _log_x(sp_np, rs_min, rs_max, rx0, rx1)
        bar_y = yc - 7.5
        bar_hs = 15.0
        if sp_np >= 1.0:
            bw_sp = max(2.0, bx_sp - px_parity)
            svg_parts.append(
                f'<rect x="{px_parity:.1f}" y="{bar_y:.1f}" width="{bw_sp:.1f}" height="{bar_hs:.1f}" '
                'fill="#E8431F"/>'
                f'<text x="{px_parity + bw_sp + 6:.1f}" y="{yc + 4.0:.1f}" font-size="11.5" '
                f'font-weight="600" fill="#111111" class="halo">{_fmt_speedup(sp_np)}</text>'
            )
        else:
            bw_sp = max(2.0, px_parity - bx_sp)
            svg_parts.append(
                f'<rect x="{bx_sp:.1f}" y="{bar_y:.1f}" width="{bw_sp:.1f}" height="{bar_hs:.1f}" '
                'fill="#9AA2AC"/>'
                f'<text x="{bx_sp - 6:.1f}" y="{yc + 4.0:.1f}" text-anchor="end" font-size="11.5" '
                f'font-weight="600" fill="#575B5F" class="halo">{_fmt_speedup(sp_np)}</text>'
            )

    svg_body = "\n    ".join(svg_parts)
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>C++17 vs NumPy vs Pure Python Benchmarks</title>
<style>
  html, body {{
    width: {width}px;
    height: {height}px;
    margin: 0;
    padding: 0;
    overflow: hidden;
    background: #FFFFFF;
    color: #111111;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "DejaVu Sans", sans-serif;
    font-variant-numeric: tabular-nums;
  }}
  .halo {{
    paint-order: stroke fill;
    stroke: #FFFFFF;
    stroke-width: 4px;
    stroke-linejoin: round;
  }}
</style>
</head>
<body>
<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">
  <rect width="{width}" height="{height}" fill="#FFFFFF"/>
  <text x="28" y="38" font-size="19" font-weight="650" letter-spacing="-0.02em" fill="#111111">
    {html.escape(heading)}
  </text>
  <line x1="28" y1="52" x2="{width - 28}" y2="52" stroke="#D8DCE0" stroke-width="1"/>
  {svg_body}
</svg>
</body>
</html>
"""
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(doc, encoding="utf-8")
    return html_path


def render_html_to_png(html_path: Path, png_path: Path, width: int = 960, height: int = 520) -> Path:
    chrome = (
        shutil.which("google-chrome")
        or shutil.which("chromium")
        or shutil.which("chromium-browser")
    )
    if chrome is None:
        raise RuntimeError("No headless Chrome/Chromium executable found on PATH.")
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
    return png_path


def plot_benchmarks(results_csv: Path, out_path: Path) -> Path:
    """Generate benchmark HTML/SVG source and render 2x PNG via headless Chrome."""
    html_path = generate_benchmark_html(results_csv, DEFAULT_HTML)
    return render_html_to_png(html_path, out_path, width=960, height=520)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render subtractive 2x HTML/SVG benchmark chart.")
    parser.add_argument("--results", type=Path, default=BENCH_DIR / "results.csv")
    parser.add_argument("--html-out", type=Path, default=DEFAULT_HTML)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "images" / "benchmarks.png")
    args = parser.parse_args()
    generate_benchmark_html(args.results, args.html_out)
    out = render_html_to_png(args.html_out, args.out, width=960, height=520)
    print(f"Wrote {args.html_out} and {out}")


if __name__ == "__main__":
    main()
