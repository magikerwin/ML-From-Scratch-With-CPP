#include "CNN/cnn.hpp"
#include "LogisticRegWithSGD/logistic_regression.hpp"
#include "MLPWithBP/mlp.hpp"
#include "MultiVarLinearRegWithSGD/multivar_linear_regression.hpp"
#include "PCA/pca.hpp"
#include "Perceptron/perceptron.hpp"
#include "RandomForest/random_forest.hpp"
#include "RegressionTrees/decision_tree.hpp"
#include "SimpleLinearReg/simple_linear_regression.hpp"
#include "k-nn/knn.hpp"
#include "ml/csv.hpp"
#include "ml/metrics.hpp"
#include "ml/optimizers.hpp"
#include "ml/preprocessing.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef ML_DATA_DIR
#define ML_DATA_DIR "data"
#endif

namespace {

namespace fs = std::filesystem;

std::ofstream open_csv(const fs::path& path) {
    std::ofstream out(path);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open output file: " + path.string());
    }
    out << std::setprecision(10);
    return out;
}

std::vector<std::vector<double>> one_hot(const std::vector<int>& labels, std::size_t num_classes) {
    std::vector<std::vector<double>> out;
    out.reserve(labels.size());
    for (int label : labels) {
        std::vector<double> row(num_classes, 0.0);
        row[static_cast<std::size_t>(label)] = 1.0;
        out.push_back(std::move(row));
    }
    return out;
}

std::vector<int> argmax_labels(const std::vector<std::vector<double>>& probs) {
    std::vector<int> preds;
    preds.reserve(probs.size());
    for (const auto& row : probs) {
        preds.push_back(static_cast<int>(std::max_element(row.begin(), row.end()) - row.begin()));
    }
    return preds;
}

std::vector<double> to_doubles(const std::vector<int>& vals) {
    std::vector<double> out;
    out.reserve(vals.size());
    for (int v : vals) {
        out.push_back(static_cast<double>(v));
    }
    return out;
}

struct AxisBounds {
    double x_min = 0.0;
    double x_max = 0.0;
    double y_min = 0.0;
    double y_max = 0.0;
};

AxisBounds compute_bounds(const std::vector<std::vector<double>>& X_train,
                          const std::vector<std::vector<double>>& X_test,
                          double pad = 0.45) {
    double x_min = X_train[0][0];
    double x_max = X_train[0][0];
    double y_min = X_train[0][1];
    double y_max = X_train[0][1];
    auto update = [&](const std::vector<std::vector<double>>& pts) {
        for (const auto& p : pts) {
            x_min = std::min(x_min, p[0]);
            x_max = std::max(x_max, p[0]);
            y_min = std::min(y_min, p[1]);
            y_max = std::max(y_max, p[1]);
        }
    };
    update(X_train);
    update(X_test);
    return {x_min - pad, x_max + pad, y_min - pad, y_max + pad};
}

std::vector<std::vector<double>> make_grid(const AxisBounds& b, std::size_t resolution) {
    std::vector<std::vector<double>> grid;
    grid.reserve(resolution * resolution);
    const double dx = (b.x_max - b.x_min) / static_cast<double>(resolution - 1);
    const double dy = (b.y_max - b.y_min) / static_cast<double>(resolution - 1);
    for (std::size_t r = 0; r < resolution; ++r) {
        const double y = b.y_min + static_cast<double>(r) * dy;
        for (std::size_t c = 0; c < resolution; ++c) {
            const double x = b.x_min + static_cast<double>(c) * dx;
            grid.push_back({x, y});
        }
    }
    return grid;
}

void write_2d_points_csv(const fs::path& path,
                         const std::string& header,
                         const std::vector<std::vector<double>>& X_train,
                         const std::vector<int>& y_train,
                         const std::vector<std::vector<double>>& X_test,
                         const std::vector<int>& y_test) {
    auto out = open_csv(path);
    out << header << '\n';
    for (std::size_t i = 0; i < X_train.size(); ++i) {
        out << X_train[i][0] << ',' << X_train[i][1] << ',' << y_train[i] << ",train\n";
    }
    for (std::size_t i = 0; i < X_test.size(); ++i) {
        out << X_test[i][0] << ',' << X_test[i][1] << ',' << y_test[i] << ",test\n";
    }
}

void export_moons_boundaries(const fs::path& out_dir,
                             std::vector<std::vector<double>>& X_train_out,
                             std::vector<int>& y_train_out) {
    const auto rows = ml::load_numeric_csv(std::string(ML_DATA_DIR) + "/moons.csv", true);
    std::vector<std::vector<double>> X;
    std::vector<int> y;
    X.reserve(rows.size());
    y.reserve(rows.size());
    for (const auto& row : rows) {
        X.push_back({row[0], row[1]});
        y.push_back(static_cast<int>(row[2]));
    }

    const auto split = ml::train_test_split(X, y, 0.2, 42, true);
    ml::StandardScaler scaler;
    const auto X_train = scaler.fit_transform(split.X_train);
    const auto X_test = scaler.transform(split.X_test);
    const auto y_train_d = to_doubles(split.y_train);
    const auto y_test_d = to_doubles(split.y_test);
    X_train_out = X_train;
    y_train_out = split.y_train;

    ml::Perceptron perceptron(0.05, 50);
    perceptron.fit(X_train, split.y_train);

    ml::LogisticRegressionSGD logistic(0.1, 120);
    ml::Adam log_adam(0.05);
    logistic.fit(X_train, y_train_d, log_adam, true, 42);

    ml::KNNClassifier knn(5);
    knn.fit(X_train, y_train_d);

    ml::DecisionTreeClassifier tree(6, 2);
    tree.fit(X_train, y_train_d);

    ml::RandomForestClassifier rf(25, 6, 2, 0, 42);
    rf.fit(X_train, y_train_d);

    ml::MLP mlp({2, 16, 8, 2},
                {ml::Activation::ReLU, ml::Activation::ReLU, ml::Activation::Softmax},
                ml::Loss::CrossEntropy,
                42);
    ml::Adam mlp_adam(0.01);
    mlp.fit(X_train, one_hot(split.y_train, 2), mlp_adam, 150, 16, true);

    const auto metrics_path = out_dir / "moons_metrics.csv";
    auto m_out = open_csv(metrics_path);
    m_out << "model,test_acc\n";
    m_out << "perceptron," << ml::metrics::accuracy(split.y_test, perceptron.predict(X_test)) << '\n';
    m_out << "logistic," << ml::metrics::accuracy(split.y_test, logistic.predict(X_test)) << '\n';
    m_out << "knn," << ml::metrics::accuracy(y_test_d, knn.predict(X_test)) << '\n';
    m_out << "tree," << ml::metrics::accuracy(y_test_d, tree.predict(X_test)) << '\n';
    m_out << "rf," << ml::metrics::accuracy(y_test_d, rf.predict(X_test)) << '\n';
    m_out << "mlp," << ml::metrics::accuracy(split.y_test, argmax_labels(mlp.predict(X_test))) << '\n';

    write_2d_points_csv(out_dir / "moons_points.csv", "x1,x2,label,split",
                        X_train, split.y_train, X_test, split.y_test);

    constexpr std::size_t kRes = 160;
    const auto grid = make_grid(compute_bounds(X_train, X_test, 0.45), kRes);
    const auto p_pred = perceptron.predict(grid);
    const auto l_pred = logistic.predict(grid);
    const auto k_pred = knn.predict(grid);
    const auto t_pred = tree.predict(grid);
    const auto r_pred = rf.predict(grid);
    const auto m_pred = argmax_labels(mlp.predict(grid));

    auto g_out = open_csv(out_dir / "moons_grid.csv");
    g_out << "x1,x2,perceptron,logistic,knn,tree,rf,mlp\n";
    for (std::size_t i = 0; i < grid.size(); ++i) {
        g_out << grid[i][0] << ',' << grid[i][1] << ','
              << p_pred[i] << ',' << l_pred[i] << ','
              << static_cast<int>(k_pred[i]) << ',' << static_cast<int>(t_pred[i]) << ','
              << static_cast<int>(r_pred[i]) << ',' << m_pred[i] << '\n';
    }
}

void export_blobs_boundaries(const fs::path& out_dir) {
    const auto rows = ml::load_numeric_csv(std::string(ML_DATA_DIR) + "/blobs_3class.csv", true);
    std::vector<std::vector<double>> X;
    std::vector<int> y;
    X.reserve(rows.size());
    y.reserve(rows.size());
    // 2D slice (f2, f3) preserves interesting near-boundary structure across all 3 classes
    for (const auto& row : rows) {
        X.push_back({row[1], row[2]});
        y.push_back(static_cast<int>(row[4]));
    }

    const auto split = ml::train_test_split(X, y, 0.2, 42, true);
    ml::StandardScaler scaler;
    const auto X_train = scaler.fit_transform(split.X_train);
    const auto X_test = scaler.transform(split.X_test);
    const auto y_train_d = to_doubles(split.y_train);
    const auto y_test_d = to_doubles(split.y_test);

    ml::KNNClassifier knn(5);
    knn.fit(X_train, y_train_d);

    ml::DecisionTreeClassifier tree(6, 2);
    tree.fit(X_train, y_train_d);

    ml::RandomForestClassifier rf(25, 6, 2, 0, 42);
    rf.fit(X_train, y_train_d);

    ml::MLP mlp({2, 16, 8, 3},
                {ml::Activation::ReLU, ml::Activation::ReLU, ml::Activation::Softmax},
                ml::Loss::CrossEntropy,
                42);
    ml::Adam mlp_adam(0.01);
    mlp.fit(X_train, one_hot(split.y_train, 3), mlp_adam, 150, 16, true);

    auto m_out = open_csv(out_dir / "blobs_metrics.csv");
    m_out << "model,test_acc\n";
    m_out << "knn," << ml::metrics::accuracy(y_test_d, knn.predict(X_test)) << '\n';
    m_out << "tree," << ml::metrics::accuracy(y_test_d, tree.predict(X_test)) << '\n';
    m_out << "rf," << ml::metrics::accuracy(y_test_d, rf.predict(X_test)) << '\n';
    m_out << "mlp," << ml::metrics::accuracy(split.y_test, argmax_labels(mlp.predict(X_test))) << '\n';

    write_2d_points_csv(out_dir / "blobs_points.csv", "f2,f3,label,split",
                        X_train, split.y_train, X_test, split.y_test);

    constexpr std::size_t kRes = 160;
    const auto grid = make_grid(compute_bounds(X_train, X_test, 0.45), kRes);
    const auto k_pred = knn.predict(grid);
    const auto t_pred = tree.predict(grid);
    const auto r_pred = rf.predict(grid);
    const auto m_pred = argmax_labels(mlp.predict(grid));

    auto g_out = open_csv(out_dir / "blobs_grid.csv");
    g_out << "f2,f3,knn,tree,rf,mlp\n";
    for (std::size_t i = 0; i < grid.size(); ++i) {
        g_out << grid[i][0] << ',' << grid[i][1] << ','
              << static_cast<int>(k_pred[i]) << ',' << static_cast<int>(t_pred[i]) << ','
              << static_cast<int>(r_pred[i]) << ',' << m_pred[i] << '\n';
    }
}

void export_boundaries(const fs::path& out_dir) {
    std::vector<std::vector<double>> X_train;
    std::vector<int> y_train;
    export_moons_boundaries(out_dir, X_train, y_train);
    export_blobs_boundaries(out_dir);
}

struct NamedOptimizer {
    std::string name;
    std::unique_ptr<ml::Optimizer> opt;
};

template <typename LossFn, typename GradFn>
void write_2d_trajectory(const fs::path& path,
                         const std::vector<double>& start,
                         std::size_t iters,
                         std::vector<NamedOptimizer> opts,
                         LossFn loss_fn,
                         GradFn grad_fn) {
    auto out = open_csv(path);
    out << "iter,optimizer,x,y,loss\n";
    for (auto& item : opts) {
        std::vector<double> params = start;
        item.opt->reset();
        const double init_loss = loss_fn(params[0], params[1]);
        out << 0 << ',' << item.name << ',' << params[0] << ',' << params[1] << ',' << init_loss << '\n';
        for (std::size_t t = 1; t <= iters; ++t) {
            const auto grads = grad_fn(params[0], params[1]);
            item.opt->step(params, grads);
            const double loss = loss_fn(params[0], params[1]);
            if (!std::isfinite(params[0]) || !std::isfinite(params[1]) || !std::isfinite(loss)) {
                throw std::runtime_error("Non-finite trajectory for optimizer: " + item.name);
            }
            out << t << ',' << item.name << ',' << params[0] << ',' << params[1] << ',' << loss << '\n';
        }
    }
}

void export_optimizers(const fs::path& out_dir) {
    // 1. Rosenbrock valley: f(x, y) = (1 - x)^2 + 10*(y - x^2)^2
    {
        std::vector<NamedOptimizer> opts;
        opts.push_back({"SGD", std::make_unique<ml::SGD>(0.01)});
        opts.push_back({"SGD+Momentum", std::make_unique<ml::SGD>(0.004, 0.9)});
        opts.push_back({"RMSProp", std::make_unique<ml::RMSProp>(0.02, 0.9)});
        opts.push_back({"Adam", std::make_unique<ml::Adam>(0.05)});
        opts.push_back({"AdamW", std::make_unique<ml::AdamW>(0.05, 0.9, 0.999, 1e-8, 0.005)});

        auto loss_fn = [](double x, double y) {
            const double a = 1.0 - x;
            const double b = y - x * x;
            return a * a + 10.0 * b * b;
        };
        auto grad_fn = [](double x, double y) {
            const double b = y - x * x;
            return std::vector<double>{-2.0 * (1.0 - x) - 40.0 * x * b, 20.0 * b};
        };
        write_2d_trajectory(out_dir / "opt_rosenbrock.csv", {-1.2, 1.0}, 300,
                            std::move(opts), loss_fn, grad_fn);
    }

    // 2. Ill-conditioned quadratic (condition number = 50): f(x, y) = 0.05*(x - 1)^2 + 2.5*(y + 1)^2
    {
        std::vector<NamedOptimizer> opts;
        opts.push_back({"SGD", std::make_unique<ml::SGD>(0.35)});
        opts.push_back({"SGD+Momentum", std::make_unique<ml::SGD>(0.12, 0.8)});
        opts.push_back({"RMSProp", std::make_unique<ml::RMSProp>(0.15, 0.9)});
        opts.push_back({"Adam", std::make_unique<ml::Adam>(0.25)});
        opts.push_back({"AdamW", std::make_unique<ml::AdamW>(0.25, 0.9, 0.999, 1e-8, 0.01)});

        auto loss_fn = [](double x, double y) {
            const double dx = x - 1.0;
            const double dy = y + 1.0;
            return 0.05 * dx * dx + 2.5 * dy * dy;
        };
        auto grad_fn = [](double x, double y) {
            return std::vector<double>{0.1 * (x - 1.0), 5.0 * (y + 1.0)};
        };
        write_2d_trajectory(out_dir / "opt_illcond.csv", {-3.5, 1.5}, 120,
                            std::move(opts), loss_fn, grad_fn);
    }

    // 3. MLP Cross-Entropy loss curves on standardized moons.csv
    {
        const auto rows = ml::load_numeric_csv(std::string(ML_DATA_DIR) + "/moons.csv", true);
        std::vector<std::vector<double>> X;
        std::vector<int> y;
        for (const auto& row : rows) {
            X.push_back({row[0], row[1]});
            y.push_back(static_cast<int>(row[2]));
        }
        const auto split = ml::train_test_split(X, y, 0.2, 42, true);
        ml::StandardScaler scaler;
        const auto X_train = scaler.fit_transform(split.X_train);
        const auto y_train_oh = one_hot(split.y_train, 2);

        std::vector<NamedOptimizer> opts;
        opts.push_back({"SGD", std::make_unique<ml::SGD>(0.05)});
        opts.push_back({"SGD+Momentum", std::make_unique<ml::SGD>(0.05, 0.9)});
        opts.push_back({"RMSProp", std::make_unique<ml::RMSProp>(0.01)});
        opts.push_back({"Adam", std::make_unique<ml::Adam>(0.01)});
        opts.push_back({"AdamW", std::make_unique<ml::AdamW>(0.01, 0.9, 0.999, 1e-8, 0.01)});

        constexpr std::size_t kEpochs = 120;
        auto out = open_csv(out_dir / "opt_mlp_moons.csv");
        out << "epoch,optimizer,loss\n";
        for (const auto& item : opts) {
            ml::MLP mlp({2, 16, 8, 2},
                        {ml::Activation::ReLU, ml::Activation::ReLU, ml::Activation::Softmax},
                        ml::Loss::CrossEntropy,
                        42);
            mlp.fit(X_train, y_train_oh, *item.opt, kEpochs, 16, true);
            const auto& hist = mlp.loss_history();
            for (std::size_t e = 0; e < hist.size(); ++e) {
                if (!std::isfinite(hist[e])) {
                    throw std::runtime_error("Non-finite MLP loss for optimizer: " + item.name);
                }
                out << (e + 1) << ',' << item.name << ',' << hist[e] << '\n';
            }
        }
    }
}

void export_regression(const fs::path& out_dir) {
    // 1. Linear regression: OLS vs MultiVarLinearRegressionSGD (Adam)
    {
        constexpr std::size_t kN = 40;
        std::mt19937 gen(42);
        std::normal_distribution<double> noise(0.0, 0.7);
        std::vector<double> x(kN);
        std::vector<std::vector<double>> X(kN);
        std::vector<double> y(kN);
        for (std::size_t i = 0; i < kN; ++i) {
            const double xi = -2.0 + 7.0 * static_cast<double>(i) / static_cast<double>(kN - 1);
            x[i] = xi;
            X[i] = {xi};
            y[i] = 1.5 + 2.2 * xi + noise(gen);
        }

        ml::SimpleLinearRegression ols;
        ols.fit(x, y);

        ml::MultiVarLinearRegressionSGD sgd_model(0.05, 200);
        ml::Adam adam(0.05);
        sgd_model.fit(X, y, adam, true, 42);

        const auto ols_train_pred = ols.predict(x);
        const auto sgd_train_pred = sgd_model.predict(X);

        auto p_out = open_csv(out_dir / "reg_linear_points.csv");
        p_out << "x,y\n";
        for (std::size_t i = 0; i < kN; ++i) {
            p_out << x[i] << ',' << y[i] << '\n';
        }

        auto c_out = open_csv(out_dir / "reg_linear_curve.csv");
        c_out << "x,ols_pred,sgd_pred\n";
        constexpr std::size_t kCurve = 120;
        for (std::size_t i = 0; i < kCurve; ++i) {
            const double xi = -2.2 + 7.4 * static_cast<double>(i) / static_cast<double>(kCurve - 1);
            c_out << xi << ',' << ols.predict(xi) << ',' << sgd_model.predict(std::vector<double>{xi}) << '\n';
        }

        auto m_out = open_csv(out_dir / "reg_linear_metrics.csv");
        m_out << "model,rmse,r2,intercept,slope\n";
        m_out << "ols," << ml::metrics::rmse(y, ols_train_pred) << ','
              << ml::metrics::r2_score(y, ols_train_pred) << ','
              << ols.intercept() << ',' << ols.slope() << '\n';
        m_out << "sgd_adam," << ml::metrics::rmse(y, sgd_train_pred) << ','
              << ml::metrics::r2_score(y, sgd_train_pred) << ','
              << sgd_model.bias() << ',' << sgd_model.weights()[0] << '\n';
    }

    // 2. Non-linear 1D regression: y = sin(x) + 0.25*x + noise
    {
        constexpr std::size_t kN = 80;
        std::mt19937 gen(42);
        std::normal_distribution<double> noise(0.0, 0.22);
        std::vector<std::vector<double>> X;
        std::vector<double> y;
        X.reserve(kN);
        y.reserve(kN);
        for (std::size_t i = 0; i < kN; ++i) {
            const double xi = -3.5 + 7.0 * static_cast<double>(i) / static_cast<double>(kN - 1);
            X.push_back({xi});
            y.push_back(std::sin(xi) + 0.25 * xi + noise(gen));
        }

        const auto split = ml::train_test_split(X, y, 0.2, 42, true);
        std::vector<std::vector<double>> y_train_mat;
        y_train_mat.reserve(split.y_train.size());
        for (double v : split.y_train) {
            y_train_mat.push_back({v});
        }

        ml::KNNRegressor knn(5);
        knn.fit(split.X_train, split.y_train);

        ml::DecisionTreeRegressor tree(4, 2);
        tree.fit(split.X_train, split.y_train);

        ml::RandomForestRegressor rf(25, 5, 2, 0, 42);
        rf.fit(split.X_train, split.y_train);

        ml::MLP mlp({1, 24, 16, 1},
                    {ml::Activation::Tanh, ml::Activation::Tanh, ml::Activation::Linear},
                    ml::Loss::MSE,
                    42);
        ml::Adam adam(0.02);
        mlp.fit(split.X_train, y_train_mat, adam, 350, 8, true);

        auto extract_col0 = [](const std::vector<std::vector<double>>& mat) {
            std::vector<double> col;
            col.reserve(mat.size());
            for (const auto& row : mat) {
                col.push_back(row[0]);
            }
            return col;
        };

        const auto knn_test = knn.predict(split.X_test);
        const auto tree_test = tree.predict(split.X_test);
        const auto rf_test = rf.predict(split.X_test);
        const auto mlp_test = extract_col0(mlp.predict(split.X_test));

        auto m_out = open_csv(out_dir / "reg_nonlinear_metrics.csv");
        m_out << "model,test_rmse,test_r2\n";
        m_out << "knn," << ml::metrics::rmse(split.y_test, knn_test) << ','
              << ml::metrics::r2_score(split.y_test, knn_test) << '\n';
        m_out << "tree," << ml::metrics::rmse(split.y_test, tree_test) << ','
              << ml::metrics::r2_score(split.y_test, tree_test) << '\n';
        m_out << "rf," << ml::metrics::rmse(split.y_test, rf_test) << ','
              << ml::metrics::r2_score(split.y_test, rf_test) << '\n';
        m_out << "mlp," << ml::metrics::rmse(split.y_test, mlp_test) << ','
              << ml::metrics::r2_score(split.y_test, mlp_test) << '\n';

        auto p_out = open_csv(out_dir / "reg_nonlinear_points.csv");
        p_out << "x,y,split\n";
        for (std::size_t i = 0; i < split.X_train.size(); ++i) {
            p_out << split.X_train[i][0] << ',' << split.y_train[i] << ",train\n";
        }
        for (std::size_t i = 0; i < split.X_test.size(); ++i) {
            p_out << split.X_test[i][0] << ',' << split.y_test[i] << ",test\n";
        }

        constexpr std::size_t kCurve = 250;
        std::vector<std::vector<double>> xs;
        xs.reserve(kCurve);
        for (std::size_t i = 0; i < kCurve; ++i) {
            const double xi = -3.5 + 7.0 * static_cast<double>(i) / static_cast<double>(kCurve - 1);
            xs.push_back({xi});
        }
        const auto knn_c = knn.predict(xs);
        const auto tree_c = tree.predict(xs);
        const auto rf_c = rf.predict(xs);
        const auto mlp_c = extract_col0(mlp.predict(xs));

        auto c_out = open_csv(out_dir / "reg_nonlinear_curve.csv");
        c_out << "x,true_y,knn,tree,rf,mlp\n";
        for (std::size_t i = 0; i < kCurve; ++i) {
            const double xi = xs[i][0];
            c_out << xi << ',' << (std::sin(xi) + 0.25 * xi) << ','
                  << knn_c[i] << ',' << tree_c[i] << ',' << rf_c[i] << ',' << mlp_c[i] << '\n';
        }
    }
}

ml::Tensor3D make_cnn_pattern(std::size_t cls, std::size_t variant, double noise, std::mt19937& gen) {
    ml::Tensor3D img(1, 8, 8, 0.0);
    if (cls == 0) {
        // Horizontal bars
        const std::size_t r1 = (variant % 2 == 0) ? 1 : 2;
        const std::size_t r2 = r1 + 4;
        for (std::size_t c = 0; c < 8; ++c) {
            img(0, r1, c) = 1.0;
            img(0, r2, c) = 1.0;
        }
    } else if (cls == 1) {
        // Vertical bars
        const std::size_t c1 = (variant % 2 == 0) ? 1 : 2;
        const std::size_t c2 = c1 + 4;
        for (std::size_t r = 0; r < 8; ++r) {
            img(0, r, c1) = 1.0;
            img(0, r, c2) = 1.0;
        }
    } else if (cls == 2) {
        // Cross
        const std::size_t mid = 3 + (variant % 2);
        for (std::size_t i = 0; i < 8; ++i) {
            img(0, mid, i) = 1.0;
            img(0, i, mid) = 1.0;
        }
    } else {
        // Hollow square
        const std::size_t lo = 1 + (variant % 2);
        const std::size_t hi = lo + 4;
        for (std::size_t i = lo; i <= hi; ++i) {
            img(0, lo, i) = 1.0;
            img(0, hi, i) = 1.0;
            img(0, i, lo) = 1.0;
            img(0, i, hi) = 1.0;
        }
    }
    if (noise > 0.0) {
        std::normal_distribution<double> nd(0.0, noise);
        for (double& v : img.data()) {
            v += nd(gen);
        }
    }
    return img;
}

void export_cnn(const fs::path& out_dir) {
    std::mt19937 gen(42);
    std::vector<ml::Tensor3D> X_train;
    std::vector<std::size_t> y_train;
    std::vector<ml::Tensor3D> X_test;
    std::vector<std::size_t> y_test;

    for (std::size_t cls = 0; cls < 4; ++cls) {
        for (std::size_t i = 0; i < 8; ++i) {
            X_train.push_back(make_cnn_pattern(cls, i, 0.05, gen));
            y_train.push_back(cls);
        }
        for (std::size_t i = 0; i < 5; ++i) {
            X_test.push_back(make_cnn_pattern(cls, i, 0.08, gen));
            y_test.push_back(cls);
        }
    }

    // Export 4 clean canonical input patterns
    {
        auto p_out = open_csv(out_dir / "cnn_patterns.csv");
        p_out << "class_idx,row,col,value\n";
        std::mt19937 dummy(0);
        for (std::size_t cls = 0; cls < 4; ++cls) {
            const auto pat = make_cnn_pattern(cls, 0, 0.0, dummy);
            for (std::size_t r = 0; r < 8; ++r) {
                for (std::size_t c = 0; c < 8; ++c) {
                    p_out << cls << ',' << r << ',' << c << ',' << pat(0, r, c) << '\n';
                }
            }
        }
    }

    std::vector<NamedOptimizer> opts;
    opts.push_back({"SGD+Momentum", std::make_unique<ml::SGD>(0.03, 0.9)});
    opts.push_back({"RMSProp", std::make_unique<ml::RMSProp>(0.01)});
    opts.push_back({"Adam", std::make_unique<ml::Adam>(0.02)});
    opts.push_back({"AdamW", std::make_unique<ml::AdamW>(0.02, 0.9, 0.999, 1e-8, 0.01)});

    auto c_out = open_csv(out_dir / "cnn_curves.csv");
    c_out << "epoch,optimizer,train_loss,train_acc\n";

    auto s_out = open_csv(out_dir / "cnn_summary.csv");
    s_out << "optimizer,test_acc,final_loss\n";

    constexpr std::size_t kEpochs = 40;
    for (const auto& item : opts) {
        ml::SimpleCNN cnn(1, 8, 8, 6, 3, 2, 4, 42);
        cnn.fit(X_train, y_train, *item.opt, kEpochs, 4, true);

        const auto& loss_hist = cnn.loss_history();
        const auto& acc_hist = cnn.accuracy_history();
        for (std::size_t e = 0; e < loss_hist.size(); ++e) {
            c_out << (e + 1) << ',' << item.name << ',' << loss_hist[e] << ',' << acc_hist[e] << '\n';
        }

        const double test_acc = ml::metrics::accuracy(y_test, cnn.predict(X_test));
        s_out << item.name << ',' << test_acc << ',' << cnn.last_loss() << '\n';

        if (item.name == "Adam") {
            auto f_out = open_csv(out_dir / "cnn_filters.csv");
            f_out << "filter_idx,row,col,weight\n";
            const auto& conv = cnn.conv();
            const std::size_t k = conv.kernel_size();
            const auto& weights = conv.weights();
            for (std::size_t oc = 0; oc < conv.out_channels(); ++oc) {
                for (std::size_t r = 0; r < k; ++r) {
                    for (std::size_t c = 0; c < k; ++c) {
                        f_out << oc << ',' << r << ',' << c << ',' << weights(oc, r * k + c) << '\n';
                    }
                }
            }
        }
    }
}

void export_pca(const fs::path& out_dir) {
    // 1. Correlated 2D dataset for principal axes & 1D projection residuals
    std::mt19937 rng(42);
    std::normal_distribution<double> u_dist(0.0, 2.4);
    std::normal_distribution<double> v_dist(0.0, 0.55);
    constexpr double kAngle = 0.56; // ~32 degrees
    const double ca = std::cos(kAngle);
    const double sa = std::sin(kAngle);

    constexpr std::size_t kPts = 120;
    std::vector<std::vector<double>> X2;
    X2.reserve(kPts);
    for (std::size_t i = 0; i < kPts; ++i) {
        const double u = u_dist(rng);
        const double v = v_dist(rng);
        X2.push_back({1.2 + u * ca - v * sa, -0.6 + u * sa + v * ca});
    }

    ml::PCA pca2_full(2);
    pca2_full.fit(X2);
    ml::PCA pca2_1d(1);
    const auto Z1 = pca2_1d.fit_transform(X2);
    const auto X2_proj = pca2_1d.inverse_transform(Z1);

    auto p2_out = open_csv(out_dir / "pca_2d_points.csv");
    p2_out << "x,y,x_proj,y_proj\n";
    for (std::size_t i = 0; i < kPts; ++i) {
        p2_out << X2[i][0] << ',' << X2[i][1] << ',' << X2_proj[i][0] << ',' << X2_proj[i][1] << '\n';
    }

    auto a2_out = open_csv(out_dir / "pca_2d_axes.csv");
    a2_out << "comp,mean_x,mean_y,vx,vy,std_dev,variance_ratio\n";
    const auto& mean2 = pca2_full.mean();
    const auto& comps2 = pca2_full.components();
    const auto& eigs2 = pca2_full.explained_variance();
    const auto& ratios2 = pca2_full.explained_variance_ratio();
    for (std::size_t r = 0; r < 2; ++r) {
        a2_out << (r + 1) << ',' << mean2[0] << ',' << mean2[1] << ','
               << comps2(r, 0) << ',' << comps2(r, 1) << ','
               << std::sqrt(eigs2[r]) << ',' << ratios2[r] << '\n';
    }

    // 2. Standardized 4D blobs_3class.csv projected to 2D and full scree spectrum
    const auto rows = ml::load_numeric_csv(std::string(ML_DATA_DIR) + "/blobs_3class.csv");
    std::vector<std::vector<double>> X4;
    std::vector<int> y4;
    X4.reserve(rows.size());
    y4.reserve(rows.size());
    for (const auto& row : rows) {
        X4.emplace_back(row.begin(), row.end() - 1);
        y4.push_back(static_cast<int>(std::llround(row.back())));
    }

    ml::StandardScaler scaler;
    const auto X4_s = scaler.fit_transform(X4);

    ml::PCA pca4_2d(2);
    const auto Z_blobs = pca4_2d.fit_transform(X4_s);
    auto b_out = open_csv(out_dir / "pca_blobs_2d.csv");
    b_out << "pc1,pc2,label\n";
    for (std::size_t i = 0; i < Z_blobs.size(); ++i) {
        b_out << Z_blobs[i][0] << ',' << Z_blobs[i][1] << ',' << y4[i] << '\n';
    }

    ml::PCA pca4_full(4);
    pca4_full.fit(X4_s);
    const auto& eigs4 = pca4_full.explained_variance();
    const auto& ratios4 = pca4_full.explained_variance_ratio();
    auto sc_out = open_csv(out_dir / "pca_scree.csv");
    sc_out << "component,eigenvalue,variance_ratio,cumulative_ratio,recon_mse\n";
    double cum = 0.0;
    for (std::size_t k = 1; k <= 4; ++k) {
        ml::PCA pca_k(k);
        const auto Zk = pca_k.fit_transform(X4_s);
        const auto Xhat = pca_k.inverse_transform(Zk);
        double mse = 0.0;
        for (std::size_t i = 0; i < X4_s.size(); ++i) {
            for (std::size_t j = 0; j < 4; ++j) {
                const double diff = X4_s[i][j] - Xhat[i][j];
                mse += diff * diff;
            }
        }
        mse /= static_cast<double>(X4_s.size());
        cum += ratios4[k - 1];
        sc_out << k << ',' << eigs4[k - 1] << ',' << ratios4[k - 1] << ',' << cum << ',' << mse << '\n';
    }
}

} // namespace

int main(int argc, char** argv) {
    fs::path out_dir = "plot_data";
    std::string only = "all";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--out" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (arg == "--only" && i + 1 < argc) {
            only = argv[++i];
        } else {
            std::cerr << "Usage: " << argv[0]
                      << " [--out <dir>] [--only <all|boundaries|optimizers|regression|cnn|pca>]\n";
            return 1;
        }
    }

    fs::create_directories(out_dir);

    if (only == "all" || only == "boundaries") {
        export_boundaries(out_dir);
    }
    if (only == "all" || only == "optimizers") {
        export_optimizers(out_dir);
    }
    if (only == "all" || only == "regression") {
        export_regression(out_dir);
    }
    if (only == "all" || only == "cnn") {
        export_cnn(out_dir);
    }
    if (only == "all" || only == "pca") {
        export_pca(out_dir);
    }

    if (only != "all" && only != "boundaries" && only != "optimizers" &&
        only != "regression" && only != "cnn" && only != "pca") {
        std::cerr << "Unknown --only target: " << only << '\n';
        return 1;
    }

    std::cout << "Exported plot data (" << only << ") to " << out_dir.string() << '\n';
    return 0;
}
