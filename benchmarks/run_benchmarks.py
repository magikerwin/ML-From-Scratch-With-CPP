"""Orchestrate fair single-threaded C++17 (-O3) vs NumPy vs Pure Python benchmarks."""

import argparse
import csv
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

WORKLOAD_ORDER = [
    "matmul",
    "kmeans",
    "knn",
    "logistic_sgd",
    "random_forest",
    "mlp_adam",
    "matrix_factorization",
]


def _write_csv(path: Path, header: list[str] | None, rows: list[list[object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if header is not None:
            writer.writerow(header)
        writer.writerows(rows)


def _generate_datasets(data_dir: Path, seed: int = 42) -> None:
    rng = random.Random(seed)
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. matmul: 160x160 dense float64 matrices uniform in [-1, 1]
    mat_n = 160
    mat_a = [[f"{rng.uniform(-1.0, 1.0):.8f}" for _ in range(mat_n)] for _ in range(mat_n)]
    mat_b = [[f"{rng.uniform(-1.0, 1.0):.8f}" for _ in range(mat_n)] for _ in range(mat_n)]
    _write_csv(data_dir / "matmul_a.csv", None, mat_a)
    _write_csv(data_dir / "matmul_b.csv", None, mat_b)

    # 2. kmeans: 8 2D Gaussian clusters, N=1500, std=1.8
    centers_2d = [
        (-10.0, -8.0),
        (-2.0, -10.0),
        (8.0, -7.0),
        (-9.0, 3.0),
        (0.0, 0.0),
        (9.0, 4.0),
        (-5.0, 10.0),
        (6.0, 11.0),
    ]
    km_rows = []
    for i in range(1500):
        cx, cy = centers_2d[i % len(centers_2d)]
        km_rows.append([f"{cx + rng.gauss(0.0, 1.8):.6f}", f"{cy + rng.gauss(0.0, 1.8):.6f}"])
    rng.shuffle(km_rows)
    _write_csv(data_dir / "kmeans_points.csv", ["x", "y"], km_rows)

    # 3. knn: 3 Gaussian clusters in 16D (1500 train, 300 query)
    knn_centers = [
        [2.2 if j % 3 == 0 else -1.0 for j in range(16)],
        [2.2 if j % 3 == 1 else -1.0 for j in range(16)],
        [2.2 if j % 3 == 2 else -1.0 for j in range(16)],
    ]

    def make_knn(count: int) -> list[list[object]]:
        rows = []
        for i in range(count):
            c = i % 3
            vals = [f"{knn_centers[c][j] + rng.gauss(0.0, 1.2):.6f}" for j in range(16)]
            vals.append(c)
            rows.append(vals)
        rng.shuffle(rows)
        return rows

    knn_hdr = [f"f{j}" for j in range(16)] + ["label"]
    _write_csv(data_dir / "knn_train.csv", knn_hdr, make_knn(1500))
    _write_csv(data_dir / "knn_query.csv", knn_hdr, make_knn(300))

    # 4. logistic_sgd: linearly separable noisy binary dataset (N=1000, F=16)
    true_w = [rng.uniform(-1.5, 1.5) for _ in range(16)]
    log_rows = []
    for _ in range(1000):
        x = [rng.gauss(0.0, 1.0) for _ in range(16)]
        score = sum(w * xi for w, xi in zip(true_w, x)) + rng.gauss(0.0, 0.4)
        lbl = 1 if score >= 0.0 else 0
        log_rows.append([f"{v:.6f}" for v in x] + [lbl])
    _write_csv(data_dir / "logistic_data.csv", [f"f{j}" for j in range(16)] + ["label"], log_rows)

    # 5. rf: 3-class non-linear/clustered dataset (N=400, F=8)
    rf_rows = []
    for i in range(400):
        c = i % 3
        x = [rng.gauss(0.0, 1.0) for _ in range(8)]
        if c == 0:
            x[0] += 2.0
            x[1] -= 1.5
        elif c == 1:
            x[2] += 2.2
            x[3] += 1.6
        else:
            x[0] -= 1.8
            x[4] += 2.1
        rf_rows.append([f"{v:.6f}" for v in x] + [c])
    rng.shuffle(rf_rows)
    _write_csv(data_dir / "rf_data.csv", [f"f{j}" for j in range(8)] + ["label"], rf_rows)

    # 6. mlp: 3-class dataset (N=300, F=8, standardized)
    raw_mlp_x = []
    mlp_y = []
    for i in range(300):
        c = i % 3
        ang = (2.0 * math.pi * c / 3.0) + rng.gauss(0.0, 0.45)
        rad = 2.0 + rng.gauss(0.0, 0.45)
        x = [
            rad * math.cos(ang),
            rad * math.sin(ang),
            math.sin(ang * 2.0) + rng.gauss(0.0, 0.5),
            math.cos(ang * 2.0) + rng.gauss(0.0, 0.5),
        ] + [rng.gauss(0.0, 1.0) for _ in range(4)]
        raw_mlp_x.append(x)
        mlp_y.append(c)
    means = [sum(row[j] for row in raw_mlp_x) / len(raw_mlp_x) for j in range(8)]
    stds = [
        math.sqrt(sum((row[j] - means[j]) ** 2 for row in raw_mlp_x) / len(raw_mlp_x)) or 1.0
        for j in range(8)
    ]
    mlp_rows = [
        [f"{(row[j] - means[j]) / stds[j]:.6f}" for j in range(8)] + [lbl]
        for row, lbl in zip(raw_mlp_x, mlp_y)
    ]
    _write_csv(data_dir / "mlp_data.csv", [f"f{j}" for j in range(8)] + ["label"], mlp_rows)

    # 7. mf: rank-4 synthetic ratings (U=80, I=60, 1500 unique ratings in [1, 5])
    num_users, num_items, rank = 80, 60, 4
    U = [[rng.gauss(0.0, 0.6) for _ in range(rank)] for _ in range(num_users)]
    V = [[rng.gauss(0.0, 0.6) for _ in range(rank)] for _ in range(num_items)]
    bu = [rng.gauss(0.0, 0.25) for _ in range(num_users)]
    bi = [rng.gauss(0.0, 0.25) for _ in range(num_items)]
    pairs = [(u, it) for u in range(num_users) for it in range(num_items)]
    chosen = rng.sample(pairs, 1500)
    mf_rows = []
    for u, it in chosen:
        val = 3.0 + bu[u] + bi[it] + sum(a * b for a, b in zip(U[u], V[it])) + rng.gauss(0.0, 0.15)
        val = max(1.0, min(5.0, val))
        mf_rows.append([u, it, f"{val:.6f}"])
    _write_csv(data_dir / "mf_ratings.csv", ["user", "item", "rating"], mf_rows)


def _compile_cpp(tmp_dir: Path, portable: bool = False) -> Path:
    compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        raise RuntimeError("No C++ compiler found to compile benchmarks/bench_cpp.cpp")
    binary = tmp_dir / "bench_cpp"
    cmd = [compiler, "-std=c++17", "-O3"]
    if not portable:
        cmd.append("-march=native")
    cmd.extend(
        [
            "-DNDEBUG",
            f"-I{REPO_ROOT}",
            f"-I{REPO_ROOT / 'include'}",
            str(BENCH_DIR / "bench_cpp.cpp"),
            "-o",
            str(binary),
        ]
    )
    label = "-O3" if portable else "-O3 -march=native"
    print(f"Compiling C++ benchmark ({label}): {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    return binary


def _load_backend_csv(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return {row["benchmark"]: row for row in csv.DictReader(f)}


def _format_table(rows: list[dict[str, object]]) -> str:
    lines = [
        "| Workload | C++17 (ms) | NumPy 1T (ms) | Pure Python (ms) | C++ vs. NumPy | C++ vs. Python | Metric |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['benchmark']}` | {r['cpp_ms']:.2f} | {r['numpy_ms']:.2f} | {r['python_ms']:.2f} "
            f"| {r['speedup_vs_numpy']:.2f}x | {r['speedup_vs_python']:.1f}x | {r['metric_name']} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run C++17 (-O3 -march=native) vs NumPy vs Pure Python benchmarks.")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out-csv", type=Path, default=BENCH_DIR / "results.csv")
    parser.add_argument("--cpp-bin", type=Path, default=None, help="Optional prebuilt -O3 bench_cpp binary.")
    parser.add_argument("--portable", action="store_true", help="Omit -march=native for portable baseline timing.")
    parser.add_argument("--plot", action="store_true", help="Generate benchmark comparison PNG figure.")
    parser.add_argument("--out-img", type=Path, default=REPO_ROOT / "docs" / "images" / "benchmarks.png")
    args = parser.parse_args()

    env = os.environ.copy()
    for var in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[var] = "1"

    with tempfile.TemporaryDirectory(prefix="ml_bench_") as tmp_str:
        tmp_dir = Path(tmp_str)
        data_dir = tmp_dir / "data"
        _generate_datasets(data_dir, seed=42)

        cpp_bin = (
            args.cpp_bin
            if args.cpp_bin is not None
            else _compile_cpp(tmp_dir, portable=args.portable)
        )
        cpp_csv = tmp_dir / "cpp.csv"
        np_csv = tmp_dir / "numpy.csv"
        py_csv = tmp_dir / "python.csv"

        subprocess.run(
            [str(cpp_bin), "--data-dir", str(data_dir), "--repeats", str(args.repeats), "--out", str(cpp_csv)],
            check=True,
            env=env,
        )
        subprocess.run(
            [
                sys.executable,
                str(BENCH_DIR / "bench_python.py"),
                "--data-dir",
                str(data_dir),
                "--repeats",
                str(args.repeats),
                "--backend",
                "numpy",
                "--out",
                str(np_csv),
            ],
            check=True,
            env=env,
        )
        subprocess.run(
            [
                sys.executable,
                str(BENCH_DIR / "bench_python.py"),
                "--data-dir",
                str(data_dir),
                "--repeats",
                str(args.repeats),
                "--backend",
                "python",
                "--out",
                str(py_csv),
            ],
            check=True,
            env=env,
        )

        cpp_res = _load_backend_csv(cpp_csv)
        np_res = _load_backend_csv(np_csv)
        py_res = _load_backend_csv(py_csv)

        # Verify matmul checksum parity across all three backends
        c_chk = float(cpp_res["matmul"]["metric_value"])
        n_chk = float(np_res["matmul"]["metric_value"])
        p_chk = float(py_res["matmul"]["metric_value"])
        if max(abs(c_chk - n_chk), abs(c_chk - p_chk)) > 1e-6:
            raise RuntimeError(
                f"matmul checksum mismatch: cpp={c_chk:.10f}, numpy={n_chk:.10f}, python={p_chk:.10f}"
            )

        merged: list[dict[str, object]] = []
        for name in WORKLOAD_ORDER:
            c_ms = float(cpp_res[name]["median_ms"])
            n_ms = float(np_res[name]["median_ms"])
            p_ms = float(py_res[name]["median_ms"])
            merged.append(
                {
                    "benchmark": name,
                    "cpp_ms": c_ms,
                    "numpy_ms": n_ms,
                    "python_ms": p_ms,
                    "speedup_vs_numpy": n_ms / c_ms,
                    "speedup_vs_python": p_ms / c_ms,
                    "cpp_metric": float(cpp_res[name]["metric_value"]),
                    "numpy_metric": float(np_res[name]["metric_value"]),
                    "python_metric": float(py_res[name]["metric_value"]),
                    "metric_name": cpp_res[name]["metric_name"],
                }
            )

        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "benchmark",
            "cpp_ms",
            "numpy_ms",
            "python_ms",
            "speedup_vs_numpy",
            "speedup_vs_python",
            "cpp_metric",
            "numpy_metric",
            "python_metric",
            "metric_name",
        ]
        with args.out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in merged:
                writer.writerow(
                    {
                        k: (f"{v:.8g}" if isinstance(v, float) else v)
                        for k, v in r.items()
                    }
                )

        print(f"\nSaved merged benchmark CSV to {args.out_csv}\n")
        print(_format_table(merged))
        print("\nVerification metrics (C++ / NumPy / Python):")
        for r in merged:
            print(
                f"  {r['benchmark']:22s} ({r['metric_name']:8s}): "
                f"{r['cpp_metric']:.6g} / {r['numpy_metric']:.6g} / {r['python_metric']:.6g}"
            )

        if args.plot:
            from plot_benchmarks import plot_benchmarks

            out_img = plot_benchmarks(args.out_csv, args.out_img)
            print(f"\nGenerated benchmark figure: {out_img}")


if __name__ == "__main__":
    main()
