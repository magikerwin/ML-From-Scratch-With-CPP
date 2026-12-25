#include "PCA/pca.hpp"
#include "k-nn/knn.hpp"
#include "ml/csv.hpp"
#include "ml/metrics.hpp"
#include "ml/preprocessing.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

#ifndef ML_DATA_DIR
#define ML_DATA_DIR "data"
#endif

namespace {

std::vector<std::vector<double>> make_4d_correlated_dataset(std::size_t n_samples = 120) {
    std::mt19937 rng(7);
    std::normal_distribution<double> a(0.0, 3.0);
    std::normal_distribution<double> b(0.0, 1.5);
    std::normal_distribution<double> c(0.0, 0.7);
    std::normal_distribution<double> d(0.0, 0.25);

    std::vector<std::vector<double>> X;
    X.reserve(n_samples);
    for (std::size_t i = 0; i < n_samples; ++i) {
        const double v1 = a(rng);
        const double v2 = b(rng);
        const double v3 = c(rng);
        const double v4 = d(rng);
        X.push_back({
            0.8 * v1 - 0.3 * v2 + 0.2 * v3 + 0.1 * v4 + 2.0,
            -0.5 * v1 + 0.9 * v2 + 0.1 * v3 - 0.2 * v4 - 1.5,
            0.4 * v1 + 0.5 * v2 - 0.8 * v3 + 0.3 * v4 + 0.5,
            -0.9 * v1 - 0.2 * v2 + 0.3 * v3 + 0.8 * v4 + 4.0,
        });
    }
    return X;
}

} // namespace

int main() {
    return ml_test::run_tests({
        {"validation_and_error_guards", [] {
            CHECK_THROWS(std::invalid_argument, ml::PCA(0));

            ml::PCA pca(2);
            CHECK_THROWS(std::logic_error, pca.mean());
            CHECK_THROWS(std::logic_error, pca.components());
            CHECK_THROWS(std::logic_error, pca.explained_variance());
            CHECK_THROWS(std::logic_error, pca.explained_variance_ratio());
            CHECK_THROWS(std::logic_error, pca.total_variance());
            CHECK_THROWS(std::logic_error, pca.n_features());
            CHECK_THROWS(std::logic_error, pca.transform(std::vector<double>{1.0, 2.0}));
            CHECK_THROWS(std::logic_error, pca.inverse_transform(std::vector<double>{1.0, 2.0}));

            CHECK_THROWS(std::invalid_argument, pca.fit({{1.0, 2.0}}));
            CHECK_THROWS(std::invalid_argument, pca.fit({{1.0}, {2.0}}));
            CHECK_THROWS(std::invalid_argument, pca.fit({{1.0, 2.0}, {3.0}}));

            ml::PCA pca2(2);
            pca2.fit({{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 9.0, 10.0}});
            CHECK_THROWS(std::invalid_argument, pca2.transform(std::vector<double>{1.0, 2.0}));
            CHECK_THROWS(std::invalid_argument, pca2.inverse_transform(std::vector<double>{1.0}));
        }},
        {"exact_2d_rotated_principal_axes", [] {
            constexpr double kPi = 3.14159265358979323846;
            const double angle = kPi / 6.0; // 30 degrees
            const double c = std::cos(angle);
            const double s = std::sin(angle);

            // Symmetric zero-covariance grid along exact orthogonal axes u1=(c, s), u2=(-s, c)
            const std::vector<double> t1 = {-6.0, -6.0, -2.0, -2.0, 2.0, 2.0, 6.0, 6.0};
            const std::vector<double> t2 = {-0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5};
            std::vector<std::vector<double>> X;
            for (std::size_t i = 0; i < t1.size(); ++i) {
                X.push_back({1.5 + t1[i] * c - t2[i] * s, -0.8 + t1[i] * s + t2[i] * c});
            }

            ml::PCA pca(2);
            pca.fit(X);
            const auto& comps = pca.components();
            const double dot0 = std::abs(comps(0, 0) * c + comps(0, 1) * s);
            const double dot1 = std::abs(comps(1, 0) * (-s) + comps(1, 1) * c);
            CHECK(dot0 > 0.9999);
            CHECK(dot1 > 0.9999);

            // Deterministic sign convention: largest-magnitude entry is positive
            for (std::size_t r = 0; r < 2; ++r) {
                const std::size_t idx = std::abs(comps(r, 0)) >= std::abs(comps(r, 1)) ? 0 : 1;
                CHECK(comps(r, idx) > 0.0);
            }
            CHECK(pca.explained_variance_ratio()[0] > 0.90);
        }},
        {"orthogonality_trace_and_exact_reconstruction", [] {
            const auto X = make_4d_correlated_dataset();
            const std::size_t n = X.size();
            const std::size_t d = X[0].size();

            ml::PCA pca(d);
            const auto Z = pca.fit_transform(X);
            const auto X_hat = pca.inverse_transform(Z);

            // V * V^T == I_d
            const auto& v = pca.components();
            const auto gram = ml::Matrix::matmul(v, v.transpose());
            for (std::size_t i = 0; i < d; ++i) {
                for (std::size_t j = 0; j < d; ++j) {
                    CHECK_NEAR(gram(i, j), i == j ? 1.0 : 0.0, 1e-10);
                }
            }

            // sum(explained_variance) == tr(Sigma)
            std::vector<double> mean(d, 0.0);
            for (const auto& row : X) {
                for (std::size_t j = 0; j < d; ++j) {
                    mean[j] += row[j];
                }
            }
            for (double& m : mean) {
                m /= static_cast<double>(n);
            }
            double trace = 0.0;
            for (const auto& row : X) {
                for (std::size_t j = 0; j < d; ++j) {
                    const double diff = row[j] - mean[j];
                    trace += diff * diff;
                }
            }
            trace /= static_cast<double>(n - 1);

            double eig_sum = 0.0;
            double ratio_sum = 0.0;
            for (std::size_t j = 0; j < d; ++j) {
                eig_sum += pca.explained_variance()[j];
                ratio_sum += pca.explained_variance_ratio()[j];
                if (j > 0) {
                    CHECK(pca.explained_variance()[j - 1] >= pca.explained_variance()[j]);
                }
            }
            CHECK_NEAR(eig_sum, trace, 1e-10);
            CHECK_NEAR(ratio_sum, 1.0, 1e-10);

            // Exact round-trip reconstruction when k == d
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = 0; j < d; ++j) {
                    CHECK_NEAR(X_hat[i][j], X[i][j], 1e-10);
                }
            }
        }},
        {"dropped_variance_equals_reconstruction_mse", [] {
            const auto X = make_4d_correlated_dataset();
            const std::size_t n = X.size();
            const std::size_t d = X[0].size();

            ml::PCA full_pca(d);
            full_pca.fit(X);
            const auto& full_eigs = full_pca.explained_variance();

            for (std::size_t k = 1; k < d; ++k) {
                ml::PCA pca_k(k);
                const auto Z = pca_k.fit_transform(X);
                const auto X_hat = pca_k.inverse_transform(Z);

                double mse_per_sample = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    for (std::size_t j = 0; j < d; ++j) {
                        const double diff = X[i][j] - X_hat[i][j];
                        mse_per_sample += diff * diff;
                    }
                }
                mse_per_sample /= static_cast<double>(n);

                double dropped_sum = 0.0;
                for (std::size_t j = k; j < d; ++j) {
                    dropped_sum += full_eigs[j];
                }
                const double expected =
                    (static_cast<double>(n - 1) / static_cast<double>(n)) * dropped_sum;
                CHECK_NEAR(mse_per_sample, expected, 1e-9);
            }
        }},
        {"zero_variance_constant_data_safe", [] {
            const std::vector<std::vector<double>> X(10, {3.0, -2.0, 5.0});
            ml::PCA pca(2);
            const auto Z = pca.fit_transform(X);
            const auto X_hat = pca.inverse_transform(Z);

            CHECK_NEAR(pca.total_variance(), 0.0, 1e-12);
            for (std::size_t j = 0; j < 2; ++j) {
                CHECK_NEAR(pca.explained_variance()[j], 0.0, 1e-12);
                CHECK_NEAR(pca.explained_variance_ratio()[j], 0.0, 1e-12);
            }
            for (std::size_t i = 0; i < X.size(); ++i) {
                for (std::size_t j = 0; j < 3; ++j) {
                    CHECK(std::isfinite(X_hat[i][j]));
                    CHECK_NEAR(X_hat[i][j], X[i][j], 1e-12);
                }
            }
        }},
        {"blobs_3class_4d_to_2d_projection", [] {
            const auto rows = ml::load_numeric_csv(std::string(ML_DATA_DIR) + "/blobs_3class.csv");
            std::vector<std::vector<double>> X;
            std::vector<double> y;
            X.reserve(rows.size());
            y.reserve(rows.size());
            for (const auto& row : rows) {
                X.emplace_back(row.begin(), row.end() - 1);
                y.push_back(row.back());
            }

            const auto split = ml::train_test_split(X, y, 0.25, 42);
            ml::StandardScaler scaler;
            const auto X_train_s = scaler.fit_transform(split.X_train);
            const auto X_test_s = scaler.transform(split.X_test);

            ml::PCA pca(2);
            const auto Z_train = pca.fit_transform(X_train_s);
            const auto Z_test = pca.transform(X_test_s);
            for (const auto& row : Z_test) {
                CHECK(std::isfinite(row[0]) && std::isfinite(row[1]));
            }
            const auto& ratios = pca.explained_variance_ratio();
            CHECK(ratios[0] + ratios[1] > 0.75);

            ml::KNNClassifier knn(5);
            knn.fit(Z_train, split.y_train);
            const double acc = ml::metrics::accuracy(split.y_test, knn.predict(Z_test));
            CHECK(acc >= 0.90);
        }},
    });
}
