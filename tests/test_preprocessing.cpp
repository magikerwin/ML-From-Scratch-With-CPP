#include "ml/preprocessing.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <cstddef>
#include <set>
#include <stdexcept>
#include <vector>

int main() {
    return ml_test::run_tests({
        {"train_test_split_sizes_determinism_and_no_loss", []() {
            std::vector<std::vector<double>> X;
            std::vector<int> y;
            for (int i = 0; i < 10; ++i) {
                X.push_back({static_cast<double>(i)});
                y.push_back(i);
            }

            const auto s1 = ml::train_test_split(X, y, 0.3, 42, true);
            const auto s2 = ml::train_test_split(X, y, 0.3, 42, true);
            CHECK(s1.X_train.size() == 7 && s1.X_test.size() == 3);
            CHECK(s1.y_train == s2.y_train && s1.y_test == s2.y_test);

            std::set<int> seen(s1.y_train.begin(), s1.y_train.end());
            seen.insert(s1.y_test.begin(), s1.y_test.end());
            CHECK(seen.size() == 10);

            const auto unshuffled = ml::train_test_split(X, y, 0.2, 42, false);
            CHECK(unshuffled.y_test.size() == 2);
            CHECK(unshuffled.y_test[0] == 8 && unshuffled.y_test[1] == 9);
        }},
        {"standard_scaler_zero_mean_unit_var_and_constant_col", []() {
            const std::vector<std::vector<double>> X = {
                {1.0, 5.0}, {2.0, 5.0}, {3.0, 5.0}, {4.0, 5.0},
            };
            ml::StandardScaler scaler;
            const auto scaled = scaler.fit_transform(X);

            double mean0 = 0.0;
            for (const auto& row : scaled) {
                mean0 += row[0];
                CHECK(std::isfinite(row[1]));
                CHECK_NEAR(row[1], 0.0, 1e-12);
            }
            mean0 /= static_cast<double>(scaled.size());
            double var0 = 0.0;
            for (const auto& row : scaled) {
                const double d = row[0] - mean0;
                var0 += d * d;
            }
            var0 /= static_cast<double>(scaled.size());

            CHECK_NEAR(mean0, 0.0, 1e-12);
            CHECK_NEAR(var0, 1.0, 1e-12);
            CHECK_NEAR(scaler.stddev()[1], 1.0, 1e-12);
        }},
        {"validation_errors", []() {
            CHECK_THROWS(std::invalid_argument,
                         (void)ml::train_test_split(std::vector<std::vector<double>>{},
                                                    std::vector<int>{}));
            CHECK_THROWS(std::invalid_argument,
                         (void)ml::train_test_split({{1.0}, {2.0}}, std::vector<int>{0}));
            CHECK_THROWS(std::invalid_argument,
                         (void)ml::train_test_split({{1.0}, {2.0}}, std::vector<int>{0, 1}, 0.0));
            CHECK_THROWS(std::invalid_argument,
                         (void)ml::train_test_split({{1.0}, {2.0}}, std::vector<int>{0, 1}, 1.0));
            CHECK_THROWS(std::invalid_argument,
                         (void)ml::train_test_split({{1.0}}, std::vector<int>{0}, 0.5));

            ml::StandardScaler scaler;
            CHECK_THROWS(std::logic_error, (void)scaler.transform({{1.0}}));
            CHECK_THROWS(std::logic_error, (void)scaler.mean());
            CHECK_THROWS(std::invalid_argument, scaler.fit({}));
            CHECK_THROWS(std::invalid_argument, scaler.fit({{}}));
            CHECK_THROWS(std::invalid_argument, scaler.fit({{1.0}, {1.0, 2.0}}));
            scaler.fit({{1.0, 2.0}, {3.0, 4.0}});
            CHECK_THROWS(std::invalid_argument, (void)scaler.transform({{1.0}}));
        }},
    });
}
