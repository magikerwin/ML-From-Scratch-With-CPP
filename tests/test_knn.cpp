#include "k-nn/knn.hpp"
#include "test_utils.hpp"

#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

int main() {
    return ml_test::run_tests({
        {"held_out_multiclass_accuracy_and_fractional_labels", []() {
            const std::vector<std::vector<double>> X_train = {
                {0.0, 0.0, 0.0}, {0.2, 0.1, 0.0}, {0.1, 0.3, 0.1},
                {5.0, 5.0, 5.0}, {5.2, 4.9, 5.1}, {4.8, 5.1, 5.0},
                {10.0, 0.0, 10.0}, {10.1, 0.2, 9.8}, {9.9, -0.1, 10.2},
            };
            const std::vector<double> y_train = {
                -1.5, -1.5, -1.5, 2.5, 2.5, 2.5, 7.25, 7.25, 7.25,
            };

            ml::KNNClassifier model(3);
            model.fit(X_train, y_train);

            const std::vector<std::vector<double>> X_test = {
                {0.05, 0.15, 0.05}, {5.05, 5.05, 4.95}, {10.05, 0.05, 9.95},
            };
            const std::vector<double> y_test = {-1.5, 2.5, 7.25};
            const auto preds = model.predict(X_test);
            CHECK(preds == y_test);
        }},
        {"deterministic_tie_breaking", []() {
            const std::vector<std::vector<double>> X_train = {
                {0.0, 0.0}, {2.0, 0.0},
            };
            const std::vector<double> y_train = {3.0, 1.0};

            ml::KNNClassifier model(2);
            model.fit(X_train, y_train);
            // Ties between labels 3.0 and 1.0 resolve to smallest label (1.0)
            CHECK_NEAR(model.predict(std::vector<double>{1.0, 0.0}), 1.0, 1e-12);
        }},
        {"batch_predict_matches_single_and_large_k", []() {
            std::mt19937 gen(42);
            std::uniform_real_distribution<double> dist(-3.0, 3.0);
            std::vector<std::vector<double>> X_train(40, std::vector<double>(4));
            std::vector<double> y_cls(40);
            std::vector<double> y_reg(40);
            for (std::size_t i = 0; i < 40; ++i) {
                for (double& v : X_train[i]) v = dist(gen);
                y_cls[i] = static_cast<double>(i % 3);
                y_reg[i] = X_train[i][0] * 1.5 - X_train[i][1];
            }

            std::vector<std::vector<double>> X_queries(13, std::vector<double>(4));
            for (auto& q : X_queries) {
                for (double& v : q) v = dist(gen);
            }

            for (std::size_t k : {std::size_t{5}, std::size_t{35}}) {
                ml::KNNClassifier clf(k);
                ml::KNNRegressor reg(k);
                clf.fit(X_train, y_cls);
                reg.fit(X_train, y_reg);

                for (std::size_t bs : {std::size_t{1}, std::size_t{3}, std::size_t{4}, std::size_t{7}, std::size_t{13}}) {
                    std::vector<std::vector<double>> batch(X_queries.begin(),
                                                           X_queries.begin() + static_cast<std::ptrdiff_t>(bs));
                    const auto c_batch = clf.predict(batch);
                    const auto r_batch = reg.predict(batch);
                    for (std::size_t i = 0; i < bs; ++i) {
                        CHECK_NEAR(c_batch[i], clf.predict(batch[i]), 1e-12);
                        CHECK_NEAR(r_batch[i], reg.predict(batch[i]), 1e-12);
                    }
                }
            }

            // Invalid feature dimension inside batch must throw
            ml::KNNClassifier clf(5);
            clf.fit(X_train, y_cls);
            CHECK_THROWS(std::invalid_argument,
                         (void)clf.predict(std::vector<std::vector<double>>{X_queries[0], {1.0, 2.0}}));
        }},
        {"validation_errors", []() {
            CHECK_THROWS(std::invalid_argument, ml::KNNClassifier(0));

            ml::KNNClassifier model(3);
            CHECK_THROWS(std::logic_error, (void)model.predict(std::vector<double>{1.0, 2.0}));
            CHECK_THROWS(std::invalid_argument, model.fit({}, {}));
            CHECK_THROWS(std::invalid_argument, model.fit({{1.0}, {2.0}, {3.0}}, {0.0, 1.0}));
            CHECK_THROWS(std::invalid_argument, model.fit({{1.0}, {2.0}}, {0.0, 1.0}));
            CHECK_THROWS(std::invalid_argument, model.fit({{}, {}, {}}, {0.0, 1.0, 0.0}));
            CHECK_THROWS(std::invalid_argument,
                         model.fit({{1.0}, {1.0, 2.0}, {3.0}}, {0.0, 1.0, 0.0}));

            model.fit({{0.0, 0.0}, {1.0, 0.0}, {2.0, 0.0}}, {0.0, 0.0, 1.0});
            CHECK_THROWS(std::invalid_argument, (void)model.predict(std::vector<double>{0.0}));
        }},
        {"regressor_mean_prediction_and_validation", []() {
            CHECK_THROWS(std::invalid_argument, ml::KNNRegressor(0));

            ml::KNNRegressor reg(2);
            CHECK_THROWS(std::logic_error, (void)reg.predict(std::vector<double>{1.0}));
            CHECK_THROWS(std::invalid_argument, reg.fit({}, {}));
            CHECK_THROWS(std::invalid_argument, reg.fit({{1.0}}, {2.0}));

            const std::vector<std::vector<double>> X = {{0.0}, {1.0}, {2.0}, {10.0}};
            const std::vector<double> y = {0.0, 2.0, 4.0, 20.0};
            reg.fit(X, y);
            CHECK_NEAR(reg.predict(std::vector<double>{1.4}), 3.0, 1e-12);
            CHECK_NEAR(reg.predict(std::vector<double>{0.2}), 1.0, 1e-12);
            CHECK_THROWS(std::invalid_argument, (void)reg.predict(std::vector<double>{1.0, 2.0}));
        }},
    });
}
