#ifndef ML_WASM_CORE_HPP
#define ML_WASM_CORE_HPP

// Ensure <string> is visible before include/ml/matrix.hpp under libc++
#include <string>

#include "CNN/cnn.hpp"
#include "LogisticRegWithSGD/logistic_regression.hpp"
#include "MLPWithBP/mlp.hpp"
#include "RandomForest/random_forest.hpp"
#include "RegressionTrees/decision_tree.hpp"
#include "k-means/kmeans.hpp"
#include "k-nn/knn.hpp"
#include "ml/matrix.hpp"
#include "ml/metrics.hpp"
#include "ml/optimizers.hpp"
#include "ml/preprocessing.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

namespace ml {
namespace wasm {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDefaultDomainMin = -1.25;
constexpr double kDefaultDomainMax = 1.25;

struct DatasetResult {
    std::vector<double> xs;
    std::vector<double> ys;
    std::vector<int> labels;
    int num_classes = 2;
};

struct ClassifyResult {
    double train_accuracy = 0.0;
    int grid_res = 0;
    std::vector<int> grid_class;
    std::vector<double> grid_conf;
    std::vector<double> loss_history;
};

struct KMeansResult {
    int num_steps = 0;
    int k = 0;
    std::vector<double> wcss;
    std::vector<double> centroids_xy;
    std::vector<int> assignments;
};

struct OptimizerRaceResult {
    int steps = 0;
    std::array<int, 5> diverged = {0, 0, 0, 0, 0};
    std::vector<double> traj;
};

struct CNNTrainResult {
    double train_accuracy = 0.0;
    std::vector<double> loss_history;
    std::vector<double> accuracy_history;
    std::vector<double> conv_weights;
};

struct CNNPredictResult {
    std::array<double, 4> probs = {0.25, 0.25, 0.25, 0.25};
    std::vector<double> feature_maps;
};

inline double clamp_coord(double v) {
    return std::clamp(v, -1.05, 1.05);
}

inline DatasetResult make_classify_dataset(int dataset_id, unsigned int seed = 42) {
    DatasetResult out;
    std::mt19937 rng(seed);

    if (dataset_id == 1) {
        // 3 distinct Gaussian blobs
        out.num_classes = 3;
        constexpr std::size_t kPerClass = 60;
        const std::array<std::array<double, 2>, 3> centers = {{
            {{-0.56, -0.44}},
            {{0.58, -0.38}},
            {{0.02, 0.56}},
        }};
        std::normal_distribution<double> noise(0.0, 0.20);
        out.xs.reserve(kPerClass * 3);
        out.ys.reserve(kPerClass * 3);
        out.labels.reserve(kPerClass * 3);
        for (int c = 0; c < 3; ++c) {
            const auto uc = static_cast<std::size_t>(c);
            for (std::size_t i = 0; i < kPerClass; ++i) {
                out.xs.push_back(clamp_coord(centers[uc][0] + noise(rng)));
                out.ys.push_back(clamp_coord(centers[uc][1] + noise(rng)));
                out.labels.push_back(c);
            }
        }
        return out;
    }

    if (dataset_id == 2) {
        // 2-arm Archimedean spiral
        out.num_classes = 2;
        constexpr std::size_t kPerClass = 90;
        std::normal_distribution<double> noise(0.0, 0.042);
        out.xs.reserve(kPerClass * 2);
        out.ys.reserve(kPerClass * 2);
        out.labels.reserve(kPerClass * 2);
        for (int c = 0; c < 2; ++c) {
            for (std::size_t i = 0; i < kPerClass; ++i) {
                const double t = static_cast<double>(i) / static_cast<double>(kPerClass - 1);
                const double r = 0.14 + 0.80 * t;
                const double theta = 2.45 * kPi * t + static_cast<double>(c) * kPi;
                out.xs.push_back(clamp_coord(r * std::cos(theta) + noise(rng)));
                out.ys.push_back(clamp_coord(r * std::sin(theta) + noise(rng)));
                out.labels.push_back(c);
            }
        }
        return out;
    }

    // Default (0): Two interleaved moons
    out.num_classes = 2;
    constexpr std::size_t kPerClass = 80;
    std::normal_distribution<double> noise(0.0, 0.085);
    out.xs.reserve(kPerClass * 2);
    out.ys.reserve(kPerClass * 2);
    out.labels.reserve(kPerClass * 2);
    for (std::size_t i = 0; i < kPerClass; ++i) {
        const double t = kPi * static_cast<double>(i) / static_cast<double>(kPerClass - 1);
        const double x0 = (std::cos(t) - 0.5) * 0.68 + noise(rng);
        const double y0 = (std::sin(t) - 0.25) * 0.68 + noise(rng);
        out.xs.push_back(clamp_coord(x0));
        out.ys.push_back(clamp_coord(y0));
        out.labels.push_back(0);
    }
    for (std::size_t i = 0; i < kPerClass; ++i) {
        const double t = kPi * static_cast<double>(i) / static_cast<double>(kPerClass - 1);
        const double x1 = (1.0 - std::cos(t) - 0.5) * 0.68 + noise(rng);
        const double y1 = (0.5 - std::sin(t) - 0.25) * 0.68 + noise(rng);
        out.xs.push_back(clamp_coord(x1));
        out.ys.push_back(clamp_coord(y1));
        out.labels.push_back(1);
    }
    return out;
}

inline DatasetResult make_kmeans_dataset(int dataset_id, unsigned int seed = 42) {
    DatasetResult out;
    out.num_classes = 1;
    std::mt19937 rng(seed);

    if (dataset_id == 1) {
        // 4 well-separated blobs
        constexpr std::size_t kPerCluster = 40;
        const std::array<std::array<double, 2>, 4> centers = {{
            {{-0.55, 0.52}},
            {{0.55, 0.55}},
            {{-0.52, -0.55}},
            {{0.56, -0.52}},
        }};
        std::normal_distribution<double> noise(0.0, 0.16);
        out.xs.reserve(kPerCluster * 4);
        out.ys.reserve(kPerCluster * 4);
        out.labels.assign(kPerCluster * 4, 0);
        for (const auto& c : centers) {
            for (std::size_t i = 0; i < kPerCluster; ++i) {
                out.xs.push_back(clamp_coord(c[0] + noise(rng)));
                out.ys.push_back(clamp_coord(c[1] + noise(rng)));
            }
        }
        return out;
    }

    if (dataset_id == 2) {
        // 2 concentric rings (shows k-Means linear Voronoi partition limit)
        constexpr std::size_t kInner = 75;
        constexpr std::size_t kOuter = 105;
        std::uniform_real_distribution<double> angle_dist(0.0, 2.0 * kPi);
        std::normal_distribution<double> noise(0.0, 0.045);
        out.xs.reserve(kInner + kOuter);
        out.ys.reserve(kInner + kOuter);
        out.labels.assign(kInner + kOuter, 0);
        for (std::size_t i = 0; i < kInner; ++i) {
            const double a = angle_dist(rng);
            const double r = 0.34 + noise(rng);
            out.xs.push_back(clamp_coord(r * std::cos(a)));
            out.ys.push_back(clamp_coord(r * std::sin(a)));
        }
        for (std::size_t i = 0; i < kOuter; ++i) {
            const double a = angle_dist(rng);
            const double r = 0.84 + noise(rng);
            out.xs.push_back(clamp_coord(r * std::cos(a)));
            out.ys.push_back(clamp_coord(r * std::sin(a)));
        }
        return out;
    }

    // Default (0): 5 mall-customer-like clusters
    constexpr std::size_t kPerCluster = 36;
    const std::array<std::array<double, 2>, 5> centers = {{
        {{0.0, 0.0}},
        {{-0.68, 0.62}},
        {{0.66, 0.64}},
        {{-0.66, -0.64}},
        {{0.68, -0.60}},
    }};
    std::normal_distribution<double> noise(0.0, 0.14);
    out.xs.reserve(kPerCluster * 5);
    out.ys.reserve(kPerCluster * 5);
    out.labels.assign(kPerCluster * 5, 0);
    for (const auto& c : centers) {
        for (std::size_t i = 0; i < kPerCluster; ++i) {
            out.xs.push_back(clamp_coord(c[0] + noise(rng)));
            out.ys.push_back(clamp_coord(c[1] + noise(rng)));
        }
    }
    return out;
}

inline ClassifyResult run_classify(const std::vector<double>& xs,
                                   const std::vector<double>& ys,
                                   const std::vector<int>& labels,
                                   int num_classes,
                                   int model_id,
                                   double param1,
                                   double param2,
                                   int grid_res = 64,
                                   double domain_min = kDefaultDomainMin,
                                   double domain_max = kDefaultDomainMax,
                                   unsigned int seed = 42) {
    if (xs.empty() || xs.size() != ys.size() || xs.size() != labels.size()) {
        throw std::invalid_argument("run_classify input vectors must be non-empty and equal length");
    }
    const int nc = std::max(2, num_classes);
    const int res = std::clamp(grid_res, 16, 128);
    const std::size_t n = xs.size();
    const std::size_t grid_count = static_cast<std::size_t>(res) * static_cast<std::size_t>(res);

    std::vector<std::vector<double>> X_train;
    X_train.reserve(n);
    std::vector<double> y_train_d;
    y_train_d.reserve(n);
    std::vector<int> y_train_i;
    y_train_i.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        X_train.push_back({xs[i], ys[i]});
        const int lbl = std::clamp(labels[i], 0, nc - 1);
        y_train_i.push_back(lbl);
        y_train_d.push_back(static_cast<double>(lbl));
    }

    std::vector<std::vector<double>> X_grid;
    X_grid.reserve(grid_count);
    const double span = domain_max - domain_min;
    for (int r = 0; r < res; ++r) {
        const double gy = domain_min + (static_cast<double>(r) + 0.5) / static_cast<double>(res) * span;
        for (int c = 0; c < res; ++c) {
            const double gx = domain_min + (static_cast<double>(c) + 0.5) / static_cast<double>(res) * span;
            X_grid.push_back({gx, gy});
        }
    }

    ClassifyResult out;
    out.grid_res = res;
    out.grid_class.assign(grid_count, 0);
    out.grid_conf.assign(grid_count, 1.0);

    if (model_id == 0) {
        // k-NN Classifier (contiguous 4-query batch blocking)
        const auto k = static_cast<std::size_t>(
            std::clamp<long long>(std::llround(param1), 1, static_cast<long long>(n)));
        KNNClassifier clf(k);
        clf.fit(X_train, y_train_d);
        const auto train_preds_d = clf.predict(X_train);
        std::vector<int> train_preds;
        train_preds.reserve(n);
        for (double v : train_preds_d) {
            train_preds.push_back(static_cast<int>(std::llround(v)));
        }
        out.train_accuracy = metrics::accuracy(y_train_i, train_preds);

        const auto grid_preds = clf.predict(X_grid);
        for (std::size_t i = 0; i < grid_count; ++i) {
            out.grid_class[i] = static_cast<int>(std::llround(grid_preds[i]));
            out.grid_conf[i] = 1.0;
        }
        return out;
    }

    if (model_id == 1) {
        // CART Decision Tree
        const auto max_depth = static_cast<std::size_t>(std::clamp<long long>(std::llround(param1), 1, 12));
        DecisionTreeClassifier clf(max_depth, 2, 0, seed);
        clf.fit(X_train, y_train_d);
        const auto train_preds_d = clf.predict(X_train);
        std::vector<int> train_preds;
        train_preds.reserve(n);
        for (double v : train_preds_d) {
            train_preds.push_back(static_cast<int>(std::llround(v)));
        }
        out.train_accuracy = metrics::accuracy(y_train_i, train_preds);

        const auto grid_preds = clf.predict(X_grid);
        for (std::size_t i = 0; i < grid_count; ++i) {
            out.grid_class[i] = static_cast<int>(std::llround(grid_preds[i]));
            out.grid_conf[i] = 1.0;
        }
        return out;
    }

    if (model_id == 2) {
        // Random Forest Classifier
        const auto n_trees = static_cast<std::size_t>(std::clamp<long long>(std::llround(param1), 1, 80));
        const auto max_depth = static_cast<std::size_t>(std::clamp<long long>(std::llround(param2), 1, 10));
        RandomForestClassifier clf(n_trees, max_depth, 2, 0, seed);
        clf.fit(X_train, y_train_d);
        const auto train_preds_d = clf.predict(X_train);
        std::vector<int> train_preds;
        train_preds.reserve(n);
        for (double v : train_preds_d) {
            train_preds.push_back(static_cast<int>(std::llround(v)));
        }
        out.train_accuracy = metrics::accuracy(y_train_i, train_preds);

        const auto grid_preds = clf.predict(X_grid);
        for (std::size_t i = 0; i < grid_count; ++i) {
            out.grid_class[i] = static_cast<int>(std::llround(grid_preds[i]));
            out.grid_conf[i] = 1.0;
        }
        return out;
    }

    StandardScaler scaler;
    const auto X_train_s = scaler.fit_transform(X_train);
    const auto X_grid_s = scaler.transform(X_grid);

    if (model_id == 3) {
        // MLP + Adam (Tanh -> Tanh -> Softmax, Cross-Entropy)
        const auto hidden = static_cast<std::size_t>(std::clamp<long long>(std::llround(param1), 4, 24));
        const auto epochs = static_cast<std::size_t>(std::clamp<long long>(std::llround(param2), 20, 240));
        const auto ncu = static_cast<std::size_t>(nc);

        std::vector<std::vector<double>> y_oh(n, std::vector<double>(ncu, 0.0));
        for (std::size_t i = 0; i < n; ++i) {
            y_oh[i][static_cast<std::size_t>(y_train_i[i])] = 1.0;
        }

        MLP mlp({2, hidden, hidden, ncu},
                {Activation::Tanh, Activation::Tanh, Activation::Softmax},
                Loss::CrossEntropy,
                seed);
        Adam adam(0.03);
        mlp.fit(X_train_s, y_oh, adam, epochs, 16, true);
        out.loss_history = mlp.loss_history();

        const auto train_probs = mlp.predict(X_train_s);
        std::vector<int> train_preds;
        train_preds.reserve(n);
        for (const auto& probs : train_probs) {
            const auto best = std::max_element(probs.begin(), probs.end());
            train_preds.push_back(static_cast<int>(best - probs.begin()));
        }
        out.train_accuracy = metrics::accuracy(y_train_i, train_preds);

        const auto grid_probs = mlp.predict(X_grid_s);
        for (std::size_t i = 0; i < grid_count; ++i) {
            const auto& probs = grid_probs[i];
            const auto best = std::max_element(probs.begin(), probs.end());
            out.grid_class[i] = static_cast<int>(best - probs.begin());
            out.grid_conf[i] = *best;
        }
        return out;
    }

    // Model 4: Logistic Regression with SGD (binary or one-vs-rest multiclass)
    const double lr = std::clamp(param1 / 100.0, 0.01, 2.0);
    const auto epochs = static_cast<std::size_t>(std::clamp<long long>(std::llround(param2), 10, 250));

    if (nc == 2) {
        std::vector<double> y_bin(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            y_bin[i] = (y_train_i[i] == 1) ? 1.0 : 0.0;
        }
        LogisticRegressionSGD clf(lr, epochs);
        clf.fit(X_train_s, y_bin, true, seed);
        const auto train_preds = clf.predict(X_train_s);
        out.train_accuracy = metrics::accuracy(y_train_i, train_preds);

        for (std::size_t i = 0; i < grid_count; ++i) {
            const double p1 = clf.predict_proba(X_grid_s[i]);
            out.grid_class[i] = (p1 >= 0.5) ? 1 : 0;
            out.grid_conf[i] = std::max(p1, 1.0 - p1);
        }
        return out;
    }

    std::vector<LogisticRegressionSGD> models;
    models.reserve(static_cast<std::size_t>(nc));
    for (int c = 0; c < nc; ++c) {
        std::vector<double> y_bin(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            y_bin[i] = (y_train_i[i] == c) ? 1.0 : 0.0;
        }
        LogisticRegressionSGD clf(lr, epochs);
        clf.fit(X_train_s, y_bin, true, seed + static_cast<unsigned int>(c));
        models.push_back(std::move(clf));
    }

    std::vector<int> train_preds;
    train_preds.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        int best_c = 0;
        double best_p = -1.0;
        for (int c = 0; c < nc; ++c) {
            const double p = models[static_cast<std::size_t>(c)].predict_proba(X_train_s[i]);
            if (p > best_p) {
                best_p = p;
                best_c = c;
            }
        }
        train_preds.push_back(best_c);
    }
    out.train_accuracy = metrics::accuracy(y_train_i, train_preds);

    for (std::size_t i = 0; i < grid_count; ++i) {
        int best_c = 0;
        double best_p = -1.0;
        double sum_p = 0.0;
        for (int c = 0; c < nc; ++c) {
            const double p = models[static_cast<std::size_t>(c)].predict_proba(X_grid_s[i]);
            sum_p += p;
            if (p > best_p) {
                best_p = p;
                best_c = c;
            }
        }
        out.grid_class[i] = best_c;
        out.grid_conf[i] = (sum_p > 0.0) ? (best_p / sum_p) : (1.0 / static_cast<double>(nc));
    }
    return out;
}

inline KMeansResult run_kmeans_steps(const std::vector<double>& xs,
                                     const std::vector<double>& ys,
                                     int k_in,
                                     int max_iter_in = 20,
                                     unsigned int seed = 42) {
    if (xs.empty() || xs.size() != ys.size()) {
        throw std::invalid_argument("run_kmeans_steps input vectors must be non-empty and equal length");
    }
    const std::size_t n = xs.size();
    const int k = std::clamp(k_in, 2, std::min(7, static_cast<int>(n)));
    const std::size_t max_iter = static_cast<std::size_t>(std::clamp(max_iter_in, 1, 25));

    std::vector<Point> base_points;
    base_points.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        base_points.emplace_back(xs[i], ys[i]);
    }

    KMeansResult out;
    out.k = k;
    out.wcss.reserve(max_iter);
    out.centroids_xy.reserve(max_iter * static_cast<std::size_t>(k) * 2);
    out.assignments.reserve(max_iter * n);

    for (std::size_t iter = 1; iter <= max_iter; ++iter) {
        std::vector<Point> pts = base_points;
        KMeans km(static_cast<std::size_t>(k), iter, seed);
        km.fit(pts);
        const auto& hist = km.wcss_history();
        if (hist.empty()) {
            break;
        }
        // Stop appending duplicate states once Lloyd's loop converged earlier
        if (iter > 1 && hist.size() < iter) {
            break;
        }
        out.wcss.push_back(hist.back());
        const auto& centroids = km.centroids();
        for (int c = 0; c < k; ++c) {
            const auto uc = static_cast<std::size_t>(c);
            if (uc < centroids.size()) {
                out.centroids_xy.push_back(centroids[uc].x);
                out.centroids_xy.push_back(centroids[uc].y);
            } else {
                out.centroids_xy.push_back(0.0);
                out.centroids_xy.push_back(0.0);
            }
        }
        for (const auto& pt : pts) {
            out.assignments.push_back(pt.cluster);
        }
        ++out.num_steps;
    }
    return out;
}

inline void eval_surface(int surface_id, double x, double y, double& f, double& gx, double& gy) {
    if (surface_id == 1) {
        // Ill-conditioned quadratic ravine (kappa = 50)
        f = 0.5 * x * x + 25.0 * y * y;
        gx = x;
        gy = 50.0 * y;
        return;
    }
    if (surface_id == 2) {
        // Beale function (minimum at (3.0, 0.5))
        const double y2 = y * y;
        const double y3 = y2 * y;
        const double a = 1.5 - x + x * y;
        const double b = 2.25 - x + x * y2;
        const double c = 2.625 - x + x * y3;
        f = a * a + b * b + c * c;
        gx = 2.0 * (a * (-1.0 + y) + b * (-1.0 + y2) + c * (-1.0 + y3));
        gy = 2.0 * (a * x + b * (2.0 * x * y) + c * (3.0 * x * y2));
        return;
    }
    // Default (0): Rosenbrock banana valley (minimum at (1.0, 1.0))
    const double t1 = 1.0 - x;
    const double t2 = y - x * x;
    f = t1 * t1 + 100.0 * t2 * t2;
    gx = -2.0 * t1 - 400.0 * x * t2;
    gy = 200.0 * t2;
}

inline OptimizerRaceResult run_optimizer_race(int surface_id,
                                              double start_x,
                                              double start_y,
                                              double lr_in,
                                              int steps_in) {
    const double lr = std::clamp(lr_in, 1e-4, 0.5);
    const int steps = std::clamp(steps_in, 10, 400);
    const std::size_t stride = static_cast<std::size_t>(steps + 1) * 3;

    std::array<std::unique_ptr<Optimizer>, 5> opts = {{
        std::make_unique<SGD>(lr, 0.0, 0.0),
        std::make_unique<SGD>(lr, 0.9, 0.0),
        std::make_unique<RMSProp>(lr, 0.99, 1e-8),
        std::make_unique<Adam>(lr, 0.9, 0.999, 1e-8),
        std::make_unique<AdamW>(lr, 0.9, 0.999, 1e-8, 0.01),
    }};

    OptimizerRaceResult out;
    out.steps = steps;
    out.traj.assign(5 * stride, 0.0);

    for (std::size_t oi = 0; oi < 5; ++oi) {
        std::vector<double> params = {start_x, start_y};
        std::vector<double> grads = {0.0, 0.0};
        double last_x = start_x;
        double last_y = start_y;
        double last_f = 0.0;
        double unused_gx = 0.0;
        double unused_gy = 0.0;
        eval_surface(surface_id, last_x, last_y, last_f, unused_gx, unused_gy);

        const std::size_t base = oi * stride;
        out.traj[base] = last_x;
        out.traj[base + 1] = last_y;
        out.traj[base + 2] = last_f;

        bool dead = !std::isfinite(last_f) || std::abs(last_x) > 50.0 || std::abs(last_y) > 50.0;
        if (dead) {
            out.diverged[oi] = 1;
        }

        for (int s = 1; s <= steps; ++s) {
            const std::size_t off = base + static_cast<std::size_t>(s) * 3;
            if (!dead) {
                double f = 0.0;
                eval_surface(surface_id, params[0], params[1], f, grads[0], grads[1]);
                opts[oi]->step(params, grads);
                double next_f = 0.0;
                double dummy_x = 0.0;
                double dummy_y = 0.0;
                eval_surface(surface_id, params[0], params[1], next_f, dummy_x, dummy_y);
                if (!std::isfinite(params[0]) || !std::isfinite(params[1]) ||
                    !std::isfinite(next_f) || std::abs(params[0]) > 50.0 ||
                    std::abs(params[1]) > 50.0) {
                    dead = true;
                    out.diverged[oi] = 1;
                } else {
                    last_x = params[0];
                    last_y = params[1];
                    last_f = next_f;
                }
            }
            out.traj[off] = last_x;
            out.traj[off + 1] = last_y;
            out.traj[off + 2] = last_f;
        }
    }
    return out;
}

class CNNWorkbench {
public:
    static Tensor3D make_pattern_tensor(int cls, int shift) {
        Tensor3D img(1, 8, 8, 0.0);
        const auto s = static_cast<std::size_t>(std::max(0, shift) % 6);
        const int c = std::clamp(cls, 0, 3);

        if (c == 0) {
            // Horizontal bars
            if (s < 4) {
                const std::size_t r1 = (1 + s) % 8;
                const std::size_t r2 = (5 + s) % 8;
                for (std::size_t col = 0; col < 8; ++col) {
                    img(0, r1, col) = 1.0;
                    img(0, r2, col) = 1.0;
                }
            } else {
                const std::size_t r0 = (s == 4) ? 2 : 4;
                for (std::size_t col = 0; col < 8; ++col) {
                    img(0, r0, col) = 1.0;
                    img(0, r0 + 1, col) = 1.0;
                }
            }
        } else if (c == 1) {
            // Vertical bars
            if (s < 4) {
                const std::size_t c1 = (1 + s) % 8;
                const std::size_t c2 = (5 + s) % 8;
                for (std::size_t row = 0; row < 8; ++row) {
                    img(0, row, c1) = 1.0;
                    img(0, row, c2) = 1.0;
                }
            } else {
                const std::size_t c0 = (s == 4) ? 2 : 4;
                for (std::size_t row = 0; row < 8; ++row) {
                    img(0, row, c0) = 1.0;
                    img(0, row, c0 + 1) = 1.0;
                }
            }
        } else if (c == 2) {
            // Cross (+)
            const std::size_t r_mid = 3 + (s % 2);
            const std::size_t c_mid = (s < 4) ? (3 + ((s / 2) % 2)) : (s == 4 ? 2 : 5);
            for (std::size_t i = 0; i < 8; ++i) {
                img(0, r_mid, i) = 1.0;
                img(0, i, c_mid) = 1.0;
            }
        } else {
            // Hollow square
            const std::size_t lo = (s < 4) ? (1 + (s % 2)) : (s == 4 ? 0 : 2);
            const std::size_t hi = (s < 4) ? (5 + (s % 2) + (s >= 2 ? 1 : 0)) : (s == 4 ? 6 : 6);
            const std::size_t hi_c = std::min<std::size_t>(hi, 7);
            for (std::size_t i = lo; i <= hi_c; ++i) {
                img(0, lo, i) = 1.0;
                img(0, hi_c, i) = 1.0;
                img(0, i, lo) = 1.0;
                img(0, i, hi_c) = 1.0;
            }
        }
        return img;
    }

    static std::vector<double> make_preset_pattern(int cls, int shift) {
        return make_pattern_tensor(cls, shift).data();
    }

    CNNTrainResult train(int epochs_in = 36, unsigned int seed = 42) {
        const auto epochs = static_cast<std::size_t>(std::clamp(epochs_in, 10, 60));
        std::vector<Tensor3D> X_train;
        std::vector<std::size_t> y_train;
        X_train.reserve(24);
        y_train.reserve(24);

        for (int cls = 0; cls < 4; ++cls) {
            for (int shift = 0; shift < 6; ++shift) {
                X_train.push_back(make_pattern_tensor(cls, shift));
                y_train.push_back(static_cast<std::size_t>(cls));
            }
        }

        cnn_ = std::make_unique<SimpleCNN>(1, 8, 8, 6, 3, 2, 4, seed);
        Adam adam(0.025);
        cnn_->fit(X_train, y_train, adam, epochs, 4, true);

        const auto preds = cnn_->predict(X_train);
        std::size_t correct = 0;
        for (std::size_t i = 0; i < y_train.size(); ++i) {
            if (preds[i] == y_train[i]) {
                ++correct;
            }
        }

        CNNTrainResult out;
        out.train_accuracy = static_cast<double>(correct) / static_cast<double>(y_train.size());
        out.loss_history = cnn_->loss_history();
        out.accuracy_history = cnn_->accuracy_history();
        out.conv_weights = cnn_->conv().weights().data();
        return out;
    }

    CNNPredictResult predict(const double* pixels_64) const {
        if (!cnn_) {
            throw std::logic_error("CNNWorkbench has not been trained");
        }
        Tensor3D img(1, 8, 8, 0.0);
        for (std::size_t i = 0; i < 64; ++i) {
            img.data()[i] = std::clamp(pixels_64[i], 0.0, 1.0);
        }

        CNNPredictResult out;
        const auto probs = cnn_->predict_proba(img);
        for (std::size_t i = 0; i < 4 && i < probs.size(); ++i) {
            out.probs[i] = probs[i];
        }

        Tensor3D act = cnn_->conv().forward_const(img);
        for (double& v : act.data()) {
            if (v < 0.0) {
                v = 0.0;
            }
        }
        out.feature_maps = std::move(act.data());
        return out;
    }

    bool is_trained() const { return cnn_ != nullptr; }

private:
    std::unique_ptr<SimpleCNN> cnn_;
};

} // namespace wasm
} // namespace ml

#endif // ML_WASM_CORE_HPP
