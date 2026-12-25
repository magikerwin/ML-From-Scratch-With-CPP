# Benchmarks: C++17 (`-O3`) vs. NumPy (OpenBLAS 1T) vs. Pure Python

Fair, single-threaded comparison running identical deterministic CSV datasets across our header-only C++17 implementations, vectorized NumPy backed by OpenBLAS, and pure Python stdlib equivalents.

![C++17 vs NumPy vs Pure Python benchmarks](../docs/images/benchmarks.png)

## Environment & Methodology

- **CPU:** Intel Xeon @ 2.30 GHz (x86_64, AVX2/FMA3)
- **C++17:** `g++ 13.3.0` compiled with `-std=c++17 -O3 -march=native -DNDEBUG` (no sanitizers; pass `--portable` to omit `-march=native`)
- **Python / NumPy:** `Python 3.12.3`, `NumPy 1.26.4` linked to **OpenBLAS 0.3.26** (`libopenblas0-pthread`)
- **Single-threaded fairness:** `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`
- **Timing:** 1 warmup run + median of 5 timed runs (`std::chrono::steady_clock` in C++, `time.perf_counter()` in Python); CSV loading happens outside timed regions.
- **Correctness guards:** Every run returns a real verification metric (`checksum`, `wcss`, `accuracy`, or `rmse`) accumulated into a `volatile` sink in C++ to prevent dead-code elimination.

## Results (Median Runtime)

| Workload | Dimensions / Hyperparameters | C++17 native | NumPy 1T | Pure Python | C++ vs. NumPy | C++ vs. Python |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `matmul` | `160 × 160` float64 GEMM | 1.14 ms | 0.32 ms | 257.48 ms | 0.28× | 226.8× |
| `kmeans` | `N = 1,500`, 2D, `K = 8`, `max_epochs = 25` | 0.53 ms | 11.32 ms | 60.05 ms | 21.18× | 112.4× |
| `knn` | `N_train = 1,500`, `N_query = 300`, `F = 16`, `k = 5` | 5.78 ms | 14.07 ms | 711.71 ms | 2.43× | 123.1× |
| `logistic_sgd` | `N = 1,000`, `F = 16`, 60 epochs online SGD | 8.24 ms | 252.99 ms | 174.40 ms | 30.69× | 21.2× |
| `random_forest` | `N = 400`, `F = 8`, 15 trees, `max_depth = 6` | 6.23 ms | 96.38 ms | 55.28 ms | 15.46× | 8.9× |
| `mlp_adam` | `N = 300`, `8 → 32 → 16 → 3`, 40 epochs, `bs = 16` | 27.48 ms | 183.57 ms | 2,093.15 ms | 6.68× | 76.2× |
| `matrix_factorization` | `U = 80`, `I = 60`, 1,500 ratings, `K = 16`, 60 epochs | 4.73 ms | 1,498.00 ms | 401.71 ms | 316.57× | 84.9× |

Raw merged outputs live in [`results.csv`](./results.csv). All `matmul` checksums agreed across backends (`323.193`), and accuracy/RMSE metrics matched across implementations (`knn`: `1.000`, `mlp_adam`: `1.000`, `logistic_sgd`: `0.969–0.973`, `random_forest`: `0.980–0.995`, `matrix_factorization` RMSE: `0.1325–0.1336`).

## Key Takeaways

- **8.9×–227× faster than pure Python everywhere:** Compiled, contiguous C++17 eliminates interpreter loop overhead, dynamic boxing, and per-element object allocation across every benchmark.
- **Beats OpenBLAS NumPy on 6 of 7 workloads (2.4×–317×):** After flattening `k-NN` storage with 4-query blocking and zero-allocation voting (`13.79 ms → 5.78 ms`, flipping `0.93× → 2.43×` vs. NumPy) and enabling `-march=native`, C++ leads NumPy on `matrix_factorization` (`317×`), `logistic_sgd` (`30.7×`), `kmeans` (`21.2×`), `random_forest` (`15.5×`), `mlp_adam` (`6.68×`), and `knn` (`2.43×`).
- **Hand-tuned OpenBLAS still leads on dense GEMM:** Cache-tiling `ml::Matrix::matmul` with a 4-row micro-kernel and `-march=native` cut runtime from `1.92 ms` to `1.14 ms` (`1.7×` faster, `227×` vs. Python), narrowing the gap to OpenBLAS's assembly AVX2 microkernels (`0.32 ms`, `0.28×`).

## Reproduce

```bash
pip install -r scripts/requirements.txt
python3 benchmarks/run_benchmarks.py --repeats 5 --out-csv benchmarks/results.csv --plot
```

`run_benchmarks.py` generates deterministic shared CSV inputs in a temporary directory, compiles `benchmarks/bench_cpp.cpp` with `-std=c++17 -O3 -march=native -DNDEBUG` (use `--portable` to omit `-march=native`), runs all three single-threaded backends, verifies `matmul` checksum parity, writes `benchmarks/results.csv`, and renders `docs/images/benchmarks.png`.

Files in this directory:
- [`bench_cpp.cpp`](./bench_cpp.cpp) — C++17 benchmark harness (also built via CMake target `bench_cpp`)
- [`bench_python.py`](./bench_python.py) — pure Python and vectorized NumPy implementations
- [`run_benchmarks.py`](./run_benchmarks.py) — single-threaded dataset generator, runner, and verifier
- [`plot_benchmarks.py`](./plot_benchmarks.py) — subtractive 2× HTML/SVG benchmark chart generator (headless Chrome)
- [`results.csv`](./results.csv) — latest measured timings and verification metrics
