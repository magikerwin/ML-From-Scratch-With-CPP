#include "CollaborativeFiltering/collaborative_filtering.hpp"
#include "LogisticRegWithSGD/logistic_regression.hpp"
#include "MLPWithBP/mlp.hpp"
#include "RandomForest/random_forest.hpp"
#include "k-means/kmeans.hpp"
#include "k-nn/knn.hpp"
#include "ml/csv.hpp"
#include "ml/matrix.hpp"
#include "ml/metrics.hpp"
#include "ml/optimizers.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

volatile double g_sink = 0.0;

struct BenchResult {
    std::string benchmark;
    double median_ms = 0.0;
    double min_ms = 0.0;
    std::string metric_name;
    double metric_value = 0.0;
};

double compute_median(std::vector<double> vals) {
    std::sort(vals.begin(), vals.end());
    const std::size_t n = vals.size();
    if (n % 2 == 1) {
        return vals[n / 2];
    }
    return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

template <typename Fn>
BenchResult run_bench(const std::string& name,
                      const std::string& metric_name,
                      std::size_t repeats,
                      Fn&& fn) {
    // 1 warmup run to stabilize caches and instruction paths
    double metric = fn();
    g_sink += metric;

    std::vector<double> timings_ms;
    timings_ms.reserve(repeats);
    for (std::size_t r = 0; r < repeats; ++r) {
        const auto start = std::chrono::steady_clock::now();
        metric = fn();
        const auto end = std::chrono::steady_clock::now();
        g_sink += metric;
        const std::chrono::duration<double, std::milli> elapsed = end - start;
        timings_ms.push_back(elapsed.count());
    }

    const double min_ms = *std::min_element(timings_ms.begin(), timings_ms.end());
    const double median_ms = compute_median(timings_ms);
    return {name, median_ms, min_ms, metric_name, metric};
}

ml::Matrix load_matrix_csv(const fs::path& path) {
    const auto rows = ml::load_numeric_csv(path.string(), false);
    if (rows.empty() || rows[0].empty()) {
        throw std::runtime_error("Empty matrix CSV: " + path.string());
    }
    const std::size_t r = rows.size();
    const std::size_t c = rows[0].size();
    ml::Matrix m(r, c, 0.0);
    for (std::size_t i = 0; i < r; ++i) {
        if (rows[i].size() != c) {
            throw std::runtime_error("Ragged matrix CSV: " + path.string());
        }
        for (std::size_t j = 0; j < c; ++j) {
            m(i, j) = rows[i][j];
        }
    }
    return m;
}

struct LabeledDataset {
    std::vector<std::vector<double>> X;
    std::vector<double> y;
};

LabeledDataset load_labeled_csv(const fs::path& path) {
    const auto rows = ml::load_numeric_csv(path.string(), true);
    if (rows.empty() || rows[0].size() < 2) {
        throw std::runtime_error("Invalid labeled CSV: " + path.string());
    }
    LabeledDataset ds;
    ds.X.reserve(rows.size());
    ds.y.reserve(rows.size());
    for (const auto& row : rows) {
        ds.X.emplace_back(row.begin(), row.end() - 1);
        ds.y.push_back(row.back());
    }
    return ds;
}

std::vector<std::vector<double>> one_hot(const std::vector<double>& labels, std::size_t num_classes) {
    std::vector<std::vector<double>> out;
    out.reserve(labels.size());
    for (double label : labels) {
        std::vector<double> row(num_classes, 0.0);
        row[static_cast<std::size_t>(label)] = 1.0;
        out.push_back(std::move(row));
    }
    return out;
}

std::vector<double> argmax_labels(const std::vector<std::vector<double>>& probs) {
    std::vector<double> preds;
    preds.reserve(probs.size());
    for (const auto& row : probs) {
        preds.push_back(
            static_cast<double>(std::max_element(row.begin(), row.end()) - row.begin()));
    }
    return preds;
}

} // namespace

int main(int argc, char** argv) {
    fs::path data_dir = "bench_data";
    std::size_t repeats = 5;
    fs::path out_path = "cpp_results.csv";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--data-dir" && i + 1 < argc) {
            data_dir = argv[++i];
        } else if (arg == "--repeats" && i + 1 < argc) {
            repeats = static_cast<std::size_t>(std::stoul(argv[++i]));
            if (repeats == 0) {
                throw std::invalid_argument("--repeats must be greater than zero");
            }
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else {
            std::cerr << "Usage: " << argv[0]
                      << " [--data-dir <dir>] [--repeats <N>] [--out <csv_path>]\n";
            return 1;
        }
    }

    // Load all shared benchmark inputs before timing
    const ml::Matrix mat_a = load_matrix_csv(data_dir / "matmul_a.csv");
    const ml::Matrix mat_b = load_matrix_csv(data_dir / "matmul_b.csv");

    const auto km_rows = ml::load_numeric_csv((data_dir / "kmeans_points.csv").string(), true);
    std::vector<ml::Point> km_points_base;
    km_points_base.reserve(km_rows.size());
    for (const auto& row : km_rows) {
        km_points_base.emplace_back(row[0], row[1]);
    }

    const LabeledDataset knn_train = load_labeled_csv(data_dir / "knn_train.csv");
    const LabeledDataset knn_query = load_labeled_csv(data_dir / "knn_query.csv");
    const LabeledDataset log_data = load_labeled_csv(data_dir / "logistic_data.csv");
    const LabeledDataset rf_data = load_labeled_csv(data_dir / "rf_data.csv");
    const LabeledDataset mlp_data = load_labeled_csv(data_dir / "mlp_data.csv");
    const auto mlp_y_oh = one_hot(mlp_data.y, 3);

    const auto mf_rows = ml::load_numeric_csv((data_dir / "mf_ratings.csv").string(), true);
    std::vector<ml::Rating> mf_ratings;
    mf_ratings.reserve(mf_rows.size());
    std::size_t num_users = 0;
    std::size_t num_items = 0;
    for (const auto& row : mf_rows) {
        const auto u = static_cast<std::size_t>(row[0]);
        const auto item = static_cast<std::size_t>(row[1]);
        num_users = std::max(num_users, u + 1);
        num_items = std::max(num_items, item + 1);
        mf_ratings.push_back({u, item, row[2]});
    }

    std::vector<BenchResult> results;
    results.reserve(7);

    // 1. Dense GEMM (160x160 float64)
    results.push_back(run_bench("matmul", "checksum", repeats, [&]() {
        const ml::Matrix c = ml::Matrix::matmul(mat_a, mat_b);
        double sum = 0.0;
        for (double v : c.data()) {
            sum += v;
        }
        return sum;
    }));

    // 2. k-Means (N=1500, 2D, K=8, max_epochs=25)
    results.push_back(run_bench("kmeans", "wcss", repeats, [&]() {
        std::vector<ml::Point> pts = km_points_base;
        ml::KMeans km(8, 25, 42);
        km.fit(pts);
        return km.wcss_history().empty() ? 0.0 : km.wcss_history().back();
    }));

    // 3. k-NN (N_train=1500, N_query=300, F=16, k=5)
    results.push_back(run_bench("knn", "accuracy", repeats, [&]() {
        ml::KNNClassifier knn(5);
        knn.fit(knn_train.X, knn_train.y);
        const auto preds = knn.predict(knn_query.X);
        return ml::metrics::accuracy(knn_query.y, preds);
    }));

    // 4. Logistic Regression Online SGD (N=1000, F=16, 60 epochs)
    results.push_back(run_bench("logistic_sgd", "accuracy", repeats, [&]() {
        ml::LogisticRegressionSGD clf(0.05, 60);
        clf.fit(log_data.X, log_data.y, true, 42);
        const auto preds_i = clf.predict(log_data.X);
        std::vector<double> preds_d(preds_i.begin(), preds_i.end());
        return ml::metrics::accuracy(log_data.y, preds_d);
    }));

    // 5. Random Forest (N=400, F=8, 15 trees, max_depth=6, min_size=2)
    results.push_back(run_bench("random_forest", "accuracy", repeats, [&]() {
        ml::RandomForestClassifier rf(15, 6, 2, 0, 42);
        rf.fit(rf_data.X, rf_data.y);
        const auto preds = rf.predict(rf_data.X);
        return ml::metrics::accuracy(rf_data.y, preds);
    }));

    // 6. MLP + Adam (N=300, 8->32->16->3, 40 epochs, batch_size=16)
    results.push_back(run_bench("mlp_adam", "accuracy", repeats, [&]() {
        ml::MLP mlp({8, 32, 16, 3},
                    {ml::Activation::ReLU, ml::Activation::ReLU, ml::Activation::Softmax},
                    ml::Loss::CrossEntropy,
                    42);
        ml::Adam adam(0.01);
        mlp.fit(mlp_data.X, mlp_y_oh, adam, 40, 16, true);
        return ml::metrics::accuracy(mlp_data.y, argmax_labels(mlp.predict(mlp_data.X)));
    }));

    // 7. Matrix Factorization Collaborative Filtering (U=80, I=60, 1500 ratings, K=16, 60 epochs)
    results.push_back(run_bench("matrix_factorization", "rmse", repeats, [&]() {
        ml::MatrixFactorization mf(16, 0.015, 0.02, 60, 42);
        mf.fit(num_users, num_items, mf_ratings);
        return mf.rmse(mf_ratings);
    }));

    if (out_path.has_parent_path()) {
        fs::create_directories(out_path.parent_path());
    }
    std::ofstream out(out_path);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open output CSV: " + out_path.string());
    }
    out << "benchmark,backend,median_ms,min_ms,metric_name,metric_value\n";
    out << std::setprecision(10);
    for (const auto& res : results) {
        out << res.benchmark << ",cpp_o3," << res.median_ms << ',' << res.min_ms << ','
            << res.metric_name << ',' << res.metric_value << '\n';
    }
    std::cout << "Wrote C++ benchmark results to " << out_path.string() << '\n';
    return 0;
}
