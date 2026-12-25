# Benchmarks: C++17 (`-O3`) vs. NumPy (OpenBLAS 1T) vs. Pure Python

Fair, single-threaded comparison running identical deterministic CSV datasets across our header-only C++17 implementations, vectorized NumPy backed by OpenBLAS, and pure Python stdlib equivalents.

![C++17 vs NumPy vs Pure Python benchmarks](../docs/images/benchmarks.png)

## Environment & Methodology

- **CPU:** Intel Xeon @ 2.30 GHz (x86_64, AVX2/FMA3)
- **C++17:** `g++ 13.3.0` compiled with `-std=c++17 -O3 -DNDEBUG` (no sanitizers)
- **Python / NumPy:** `Python 3.12.3`, `NumPy 1.26.4` linked to **OpenBLAS 0.3.26** (`libopenblas0-pthread`)
- **Single-threaded fairness:** `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`
- **Timing:** 1 warmup run + median of 5 timed runs (`std::chrono::steady_clock` in C++, `time.perf_counter()` in Python); CSV loading happens outside timed regions.
- **Correctness guards:** Every run returns a real verification metric (`checksum`, `wcss`, `accuracy`, or `rmse`) accumulated into a `volatile` sink in C++ to prevent dead-code elimination.

## Results (Median Runtime)

| Workload | Dimensions / Hyperparameters | C++17 `-O3` | NumPy 1T | Pure Python | C++ vs. NumPy | C++ vs. Python |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `matmul` | `160 × 160` float64 GEMM | 1.92 ms | 0.30 ms | 251.51 ms | 0.16× | 131.2× |
| `kmeans` | `N = 1,500`, 2D, `K = 8`, `max_epochs = 25` | 0.50 ms | 10.92 ms | 60.68 ms | 21.79× | 121.1× |
| `knn` | `N_train = 1,500`, `N_query = 300`, `F = 16`, `k = 5` | 13.79 ms | 12.81 ms | 699.75 ms | 0.93× | 50.7× |
| `logistic_sgd` | `N = 1,000`, `F = 16`, 60 epochs online SGD | 7.97 ms | 247.39 ms | 171.70 ms | 31.04× | 21.5× |
| `random_forest` | `N = 400`, `F = 8`, 15 trees, `max_depth = 6` | 6.01 ms | 94.27 ms | 54.73 ms | 15.68× | 9.1× |
| `mlp_adam` | `N = 300`, `8 → 32 → 16 → 3`, 40 epochs, `bs = 16` | 29.54 ms | 174.01 ms | 2,070.54 ms | 5.89× | 70.1× |
| `matrix_factorization` | `U = 80`, `I = 60`, 1,500 ratings, `K = 16`, 60 epochs | 5.75 ms | 1,438.33 ms | 411.40 ms | 250.02× | 71.5× |

Raw merged outputs live in [`results.csv`](./results.csv). All `matmul` checksums agreed across backends (`323.193`), and accuracy/RMSE metrics matched across implementations (`knn`: `1.000`, `mlp_adam`: `1.000`, `logistic_sgd`: `0.969–0.973`, `random_forest`: `0.980–0.995`, `matrix_factorization` RMSE: `0.1325–0.1336`).

## Key Takeaways

- **9×–131× faster than pure Python everywhere:** Compiled, contiguous C++17 eliminates interpreter loop overhead, dynamic boxing, and per-element object allocation across every benchmark.
- **5.9×–250× faster than OpenBLAS NumPy on irregular and online loops:** For workloads dominated by branching, tree recursion, small-batch updates, or per-sample SGD (`matrix_factorization`, `logistic_sgd`, `kmeans`, `random_forest`, small-batch `mlp_adam`), Python loop and NumPy per-call dispatch overhead dwarf the arithmetic cost. This is the same reason libraries like `scikit-learn` implement tree splitters and SGD solvers in Cython/C++.
- **Hand-tuned OpenBLAS leads on dense GEMM (and ties on batched distance):** On `160 × 160` `matmul`, OpenBLAS's assembly-level AVX2 microkernels run **6.4× faster** than our portable `i-k-j` `ml::Matrix::matmul` loop (`0.30 ms` vs. `1.92 ms`), and bring vectorized `knn` (`q @ Xᵀ`) to near parity (`12.81 ms` vs. `13.79 ms`).

## Reproduce

```bash
pip install -r scripts/requirements.txt
python3 benchmarks/run_benchmarks.py --repeats 5 --out-csv benchmarks/results.csv --plot
```

`run_benchmarks.py` generates deterministic shared CSV inputs in a temporary directory, compiles `benchmarks/bench_cpp.cpp` with `-std=c++17 -O3 -DNDEBUG`, runs all three single-threaded backends, verifies `matmul` checksum parity, writes `benchmarks/results.csv`, and renders `docs/images/benchmarks.png`.

Files in this directory:
- [`bench_cpp.cpp`](./bench_cpp.cpp) — C++17 benchmark harness (also built via CMake target `bench_cpp`)
- [`bench_python.py`](./bench_python.py) — pure Python and vectorized NumPy implementations
- [`run_benchmarks.py`](./run_benchmarks.py) — single-threaded dataset generator, runner, and verifier
- [`plot_benchmarks.py`](./plot_benchmarks.py) — subtractive 2× HTML/SVG benchmark chart generator (headless Chrome)
- [`results.csv`](./results.csv) — latest measured timings and verification metrics
