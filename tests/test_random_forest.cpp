#include "RandomForest/random_forest.hpp"
#include "ml/metrics.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

int main() {
    return ml_test::run_tests({
        {"classifier_3class_held_out_and_determinism", []() {
            const std::vector<std::vector<double>> X_train = {
                {0.0, 0.0, 0.1}, {0.3, 0.1, 0.0}, {0.1, 0.4, 0.2}, {-0.2, 0.2, -0.1},
                {5.0, 5.0, 5.1}, {5.3, 4.9, 5.0}, {4.8, 5.2, 4.9}, {5.1, 5.3, 5.2},
                {10.0, 0.0, 10.1}, {9.8, 0.3, 9.9}, {10.2, -0.2, 10.0}, {9.9, 0.1, 10.3},
            };
            const std::vector<double> y_train = {
                0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0,
            };

            ml::RandomForestClassifier a(20, 5, 1, 0, 42);
            ml::RandomForestClassifier b(20, 5, 1, 0, 42);
            a.fit(X_train, y_train);
            b.fit(X_train, y_train);

            const std::vector<std::vector<double>> X_test = {
                {0.1, 0.2, 0.0}, {5.1, 5.0, 5.1}, {10.0, 0.1, 10.0},
            };
            const std::vector<double> y_test = {0.0, 1.0, 2.0};
            const auto pa = a.predict(X_test);
            const auto pb = b.predict(X_test);
            CHECK(pa == y_test);
            CHECK(pa == pb);
            CHECK(a.size() == 20);
        }},
        {"regressor_nonlinear_held_out_rmse", []() {
            std::vector<std::vector<double>> X_train;
            std::vector<double> y_train;
            for (int i = -10; i <= 10; ++i) {
                const double x = static_cast<double>(i) * 0.5;
                X_train.push_back({x, std::sin(x)});
                y_train.push_back(x * x);
            }

            ml::RandomForestRegressor reg(30, 6, 1, 0, 42);
            reg.fit(X_train, y_train);

            const std::vector<std::vector<double>> X_test = {
                {-2.25, std::sin(-2.25)}, {0.25, std::sin(0.25)}, {3.25, std::sin(3.25)},
            };
            const std::vector<double> y_test = {5.0625, 0.0625, 10.5625};
            const double rmse = ml::metrics::rmse(y_test, reg.predict(X_test));
            CHECK(rmse < 2.5);
        }},
        {"validation_errors", []() {
            CHECK_THROWS(std::invalid_argument, ml::RandomForestClassifier(0));
            CHECK_THROWS(std::invalid_argument, ml::RandomForestClassifier(5, 0));
            CHECK_THROWS(std::invalid_argument, ml::RandomForestClassifier(5, 3, 0));
            CHECK_THROWS(std::invalid_argument, ml::RandomForestRegressor(0));
            CHECK_THROWS(std::invalid_argument, ml::RandomForestRegressor(5, 0));
            CHECK_THROWS(std::invalid_argument, ml::RandomForestRegressor(5, 3, 0));

            ml::RandomForestClassifier clf(5);
            ml::RandomForestRegressor reg(5);
            CHECK_THROWS(std::logic_error, (void)clf.predict(std::vector<double>{1.0}));
            CHECK_THROWS(std::logic_error, (void)reg.predict(std::vector<double>{1.0}));
            CHECK_THROWS(std::invalid_argument, clf.fit({}, {}));
            CHECK_THROWS(std::invalid_argument, reg.fit({}, {}));
        }},
    });
}
