# <img src="assets/logo.svg" width="28" height="28" align="absmiddle" alt="ML From Scratch with C++" /> Machine Learning From Scratch with C++

[![CI](https://github.com/magikerwin/ML-From-Scratch-With-CPP/actions/workflows/ci.yml/badge.svg)](https://github.com/magikerwin/ML-From-Scratch-With-CPP/actions/workflows/ci.yml)

> Header-only C++17 implementations of classic machine learning and deep learning algorithms with **zero third-party dependencies**. Explore interactive decision boundaries, k-means++ stepping, 5-optimizer races, and a drawable 2D CNN right in your browser!
>
> **[Try the Live WebAssembly Studio](https://magikerwin.github.io/ML-From-Scratch-With-CPP/)**

![WebAssembly Studio Demo](./assets/web_demo.webp)

## Highlights

- **Zero external dependencies:** Pure standard library C++17 (`namespace ml`), no Eigen/OpenCV/Python required to build or test.
- **Reusable core & consistent API:** Shared `include/ml/` utilities with separate `(X, y)` inputs and `fit` / `predict` methods.
- **Memory-safe & warning-free:** Verified on **GCC** and **Clang** with `-Wall -Wextra -Wpedantic -Werror` and **ASan/UBSan**.
- **Tested math & behavior:** 18 CTest suites covering exact solutions, non-linear XOR, monotonic WCSS, finite-difference CNN gradients, Jacobi PCA identities, held-out benchmark evaluation, and the WebAssembly workbench core.

## Algorithms

| Algorithm | Category | Header | Key Features |
| :--- | :--- | :--- | :--- |
| [Simple Linear Regression](./SimpleLinearReg) | Regression | `simple_linear_regression.hpp` | Closed-form OLS (`β₁`, `β₀`), RMSE helper, zero-variance guard |
| [Multivariate Linear Regression](./MultiVarLinearRegWithSGD) | Regression | `multivar_linear_regression.hpp` | Shuffled SGD, pluggable `ml::Optimizer` support |
| [Logistic Regression](./LogisticRegWithSGD) | Classification | `logistic_regression.hpp` | Numerically stable sigmoid, binary cross-entropy, `predict_proba` |
| [Perceptron](./Perceptron) | Classification | `perceptron.hpp` | Rosenblatt update rule on misclassified samples, early stopping |
| [k-NN](./k-nn) | Classification / Regression | `knn.hpp` | `O(N)` `std::nth_element` selection, `KNNClassifier` & `KNNRegressor` |
| [k-Means](./k-means) | Clustering | `kmeans.hpp` | k-means++ initialization, empty-cluster re-seeding, WCSS tracking, plots |
| [CART Decision Trees](./RegressionTrees) | Classification / Regression | `decision_tree.hpp` | `O(F·N log N)` sorted-sweep splits, Gini & shifted SSE, feature subsampling |
| [Random Forest](./RandomForest) | Ensemble | `random_forest.hpp` | Bootstrap bagging, random feature subsets, classifier & regressor |
| [MLP with Backprop](./MLPWithBP) | Neural Network | `mlp.hpp` | Arbitrary depth, `Sigmoid`/`ReLU`/`Tanh`/`Softmax`/`Linear`, Xavier/He init |
| [2D CNN](./CNN) | Deep Learning | `cnn.hpp` | `im2col` + GEMM `Conv2D`, `MaxPool2D`, `ReLU`, `Softmax` + Cross-Entropy |
| [Optimizers](./Optimizer) | Optimization | `optimizer.hpp` | Scalar & vector/matrix `SGD`, `RMSProp`, `Adam`, `AdamW` |
| [Collaborative Filtering](./CollaborativeFiltering) | Recommender | `collaborative_filtering.hpp` | Biased matrix factorization, L2-regularized SGD, `recommend_top_k` |
| [PCA](./PCA) | Dimensionality Reduction | `pca.hpp` | Covariance + Jacobi eigendecomposition, explained variance, `inverse_transform` |

## Shared Core Library (`include/ml/`)

| Header | Contents |
| :--- | :--- |
| [`include/ml/matrix.hpp`](./include/ml/matrix.hpp) | Contiguous row-major `ml::Matrix` with cache-friendly `i-k-j` `matmul`, `matvec`, transpose, elementwise ops |
| [`include/ml/optimizers.hpp`](./include/ml/optimizers.hpp) | Polymorphic `ml::Optimizer` base plus `SGD` (momentum + weight decay), `RMSProp`, `Adam`, and `AdamW` |
| [`include/ml/preprocessing.hpp`](./include/ml/preprocessing.hpp) | Deterministic `ml::train_test_split` and `ml::StandardScaler` (safe on zero-variance columns) |
| [`include/ml/metrics.hpp`](./include/ml/metrics.hpp) | `mse`, `rmse`, `r2_score`, `accuracy`, `precision`, `recall`, and `f1_score` |
| [`include/ml/csv.hpp`](./include/ml/csv.hpp) | `ml::load_csv` and `ml::load_numeric_csv` (CRLF-safe) |

## Quick Start

### Build & Run All Tests (CMake + CTest)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DML_WERROR=ON -DML_ENABLE_SANITIZERS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### Run an Individual Demo (Makefile)

```bash
make -C k-means run
make -C CNN run
```

### Build WebAssembly Studio Locally

Requires Emscripten (`em++`):

```bash
bash wasm/build_wasm.sh
python3 -m http.server 8000 --directory web
```

The GitHub Pages workflow (`.github/workflows/deploy.yml`) compiles `wasm/ml_wasm.cpp` with `-O3 -msimd128` into `web/pkg/` and deploys `web/` automatically on pushes to `main`.

### Minimal Library Example

```cpp
#include "RandomForest/random_forest.hpp"
#include "ml/csv.hpp"
#include "ml/metrics.hpp"
#include "ml/preprocessing.hpp"

#include <iostream>
#include <vector>

int main() {
    const auto rows = ml::load_numeric_csv("data/blobs_3class.csv");
    std::vector<std::vector<double>> X;
    std::vector<double> y;
    for (const auto& row : rows) {
        X.emplace_back(row.begin(), row.end() - 1);
        y.push_back(row.back());
    }

    const auto split = ml::train_test_split(X, y, 0.2, 42);
    ml::StandardScaler scaler;
    const auto X_train = scaler.fit_transform(split.X_train);
    const auto X_test = scaler.transform(split.X_test);

    ml::RandomForestClassifier rf(25, 6, 2, 0, 42);
    rf.fit(X_train, split.y_train);
    std::cout << "Accuracy: " << ml::metrics::accuracy(split.y_test, rf.predict(X_test)) << std::endl;
}
```

## Visualizations

All figures below are generated directly from the C++17 implementations via [`scripts/export_plot_data.cpp`](./scripts/export_plot_data.cpp) and Matplotlib:

### Decision Boundaries (`moons.csv` & `blobs_3class.csv`)

![Decision boundaries on moons.csv](./docs/images/moons_decision_boundaries.png)

![3-class decision boundaries on blobs_3class.csv](./docs/images/blobs_decision_boundaries.png)

### Optimizers (`SGD`, `SGD+Momentum`, `RMSProp`, `Adam`, `AdamW`)

![Optimizer trajectories and loss curves](./docs/images/optimizer_curves.png)

### Linear & Non-Linear Regression

![Linear and non-linear regression comparisons](./docs/images/regression_fits.png)

### 2D CNN Training Curves & Learned Filters

![2D CNN training curves and learned 3x3 filters](./docs/images/cnn_training_and_filters.png)

### Dimensionality Reduction (`PCA`)

![PCA axes, 4D-to-2D projection, and scree plot](./docs/images/pca_analysis.png)

### Regenerate Plots

```bash
pip install -r scripts/requirements.txt
python3 scripts/generate_plots.py
```

If `build/export_plot_data` is already built via CMake, `generate_plots.py` reuses it directly; otherwise it compiles `scripts/export_plot_data.cpp` with `g++ -std=c++17 -O2` into a temporary directory. To re-render the subtractive 2× HTML/SVG diagrams and benchmark chart via headless Chrome:

```bash
python3 scripts/render_visuals.py
```

## Benchmarks

Single-threaded comparison against vectorized NumPy (OpenBLAS 1T) and pure Python across 7 shared-CSV workloads (`g++ 13.3.0 -O3 -march=native`, `Python 3.12.3`, `NumPy 1.26.4`, median of 5 runs):

- **8.9×–227× faster than pure Python** across every workload (`matmul`, `kmeans`, `knn`, `logistic_sgd`, `random_forest`, `mlp_adam`, `matrix_factorization`).
- **Leads OpenBLAS NumPy on 6 of 7 workloads (2.4×–317×):** `matrix_factorization` 317×, `logistic_sgd` 30.7×, `kmeans` 21.2×, `random_forest` 15.5×, `mlp_adam` 6.68×, and `knn` 2.43× (after contiguous 4-query blocking and zero-alloc voting).
- **OpenBLAS leads on dense GEMM:** tiled 4-row `ml::Matrix::matmul` with `-march=native` reaches `1.14 ms` (`227×` vs. Python) vs. OpenBLAS assembly AVX2 at `0.32 ms` (`0.28×`).

![C++17 vs NumPy vs Pure Python benchmarks](./docs/images/benchmarks.png)

See [`benchmarks/README.md`](./benchmarks/README.md) for the full table, environment details, and reproduction commands.

## Architecture

![Zero-dependency C++17 architecture](./docs/images/architecture.png)

## Repository Structure

```text
ML-From-Scratch-With-CPP/
├── include/ml/              # Shared header-only core (Matrix, CSV, metrics, preprocessing, optimizers)
├── wasm/                    # Pure C++17 workbench core, Emscripten SIMD128 bridge & build script
├── web/                     # Zero-build vanilla ES module UI for the WebAssembly Studio
├── assets/                  # Brand emblem SVG and animated WebAssembly demo preview
├── benchmarks/              # C++17 (-O3) vs NumPy (OpenBLAS 1T) vs Pure Python suite & results
├── data/                    # Benchmark CSV datasets (moons.csv, blobs_3class.csv, ratings.csv)
├── docs/images/             # Rendered PNG plots and 2× diagrams embedded in READMEs
├── docs/visuals/            # Standalone HTML/SVG sources rendered by scripts/render_visuals.py
├── scripts/                 # C++ plot data exporter, Matplotlib plots & 2× Chrome renderer
├── tests/                   # 18 CTest suites (unit, convergence, gradient checks, PCA, held-out & WASM core)
├── SimpleLinearReg/         # Closed-form ordinary least squares
├── MultiVarLinearRegWithSGD/# Multivariate linear regression with shuffled SGD / Optimizer
├── LogisticRegWithSGD/      # Binary logistic regression with cross-entropy
├── Perceptron/              # Rosenblatt linear classifier
├── k-nn/                    # k-NN classifier & regressor
├── k-means/                 # k-means++ clustering + sample plots & notebook
├── RegressionTrees/         # CART classification & regression trees
├── RandomForest/            # Bagged ensemble classifier & regressor
├── MLPWithBP/               # Multi-layer perceptron with backpropagation
├── CNN/                     # 2D CNN with im2col/col2im Conv2D & MaxPool2D
├── Optimizer/               # SGD, RMSProp, Adam, AdamW demos
├── CollaborativeFiltering/  # Matrix factorization recommender
├── PCA/                     # Principal Component Analysis (Jacobi eigendecomposition)
├── .github/workflows/ci.yml     # GCC & Clang CI with -Werror and ASan/UBSan
├── .github/workflows/deploy.yml # Two-job GitHub Pages build & deploy for WebAssembly Studio
└── CMakeLists.txt               # Unified CMake + CTest build
```

## References

- https://machinelearningmastery.com/machine-learning-algorithms-from-scratch/
- https://github.com/eriklindernoren/ML-From-Scratch

## License

Released under the [MIT License](./LICENSE).