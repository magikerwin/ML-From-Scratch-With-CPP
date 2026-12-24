#include "ml/csv.hpp"
#include "ml/metrics.hpp"
#include "test_utils.hpp"

#include <stdexcept>
#include <vector>

#ifndef ML_KMEANS_CSV
#define ML_KMEANS_CSV "k-means/mall_customers.csv"
#endif

int main() {
    return ml_test::run_tests({
        {"csv_loading", []() {
            const auto rows = ml::load_csv(ML_KMEANS_CSV, true);
            CHECK(rows.size() == 200);
            CHECK(rows[0].size() == 5);
            CHECK(rows[0][1] == "Male");

            const auto with_header = ml::load_csv(ML_KMEANS_CSV, false);
            CHECK(with_header.size() == 201);
            CHECK(with_header[0][0] == "CustomerID");

            CHECK_THROWS(std::runtime_error, (void)ml::load_csv("/tmp/no_such_ml_csv_file.csv"));
        }},
        {"regression_metrics", []() {
            const std::vector<double> y_true = {3.0, -0.5, 2.0, 7.0};
            const std::vector<double> y_pred = {2.5, 0.0, 2.0, 8.0};
            CHECK_NEAR(ml::metrics::mse(y_true, y_pred), 0.375, 1e-12);
            CHECK_NEAR(ml::metrics::rmse(y_true, y_pred), 0.6123724357, 1e-9);
            CHECK_NEAR(ml::metrics::r2_score(y_true, y_pred), 0.948608137, 1e-9);
            CHECK_NEAR(ml::metrics::r2_score({2.0, 2.0}, {2.0, 2.0}), 1.0, 1e-12);

            CHECK_THROWS(std::invalid_argument, (void)ml::metrics::mse({}, {}));
            CHECK_THROWS(std::invalid_argument, (void)ml::metrics::rmse({1.0}, {1.0, 2.0}));
            CHECK_THROWS(std::invalid_argument, (void)ml::metrics::r2_score({1.0}, {}));
        }},
        {"classification_metrics", []() {
            const std::vector<int> y_true = {1, 1, 1, 0, 0, 0};
            const std::vector<int> y_pred = {1, 1, 0, 1, 0, 0};
            CHECK_NEAR(ml::metrics::accuracy(y_true, y_pred), 4.0 / 6.0, 1e-12);
            CHECK_NEAR(ml::metrics::precision(y_true, y_pred), 2.0 / 3.0, 1e-12);
            CHECK_NEAR(ml::metrics::recall(y_true, y_pred), 2.0 / 3.0, 1e-12);
            CHECK_NEAR(ml::metrics::f1_score(y_true, y_pred), 2.0 / 3.0, 1e-12);

            const std::vector<double> dt = {0.0, 1.0, 1.0};
            const std::vector<double> dp = {0.0, 0.0, 1.0};
            CHECK_NEAR(ml::metrics::accuracy(dt, dp), 2.0 / 3.0, 1e-12);
            CHECK_NEAR(ml::metrics::precision(dt, dp, 1.0), 1.0, 1e-12);
            CHECK_NEAR(ml::metrics::recall(dt, dp, 1.0), 0.5, 1e-12);

            CHECK_THROWS(std::invalid_argument,
                         (void)ml::metrics::accuracy(std::vector<int>{}, std::vector<int>{}));
            CHECK_THROWS(std::invalid_argument,
                         (void)ml::metrics::precision(std::vector<int>{1}, std::vector<int>{1, 0}));
        }},
    });
}
