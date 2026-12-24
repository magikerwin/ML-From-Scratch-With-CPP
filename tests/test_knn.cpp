#include "k-nn/knn.hpp"
#include "test_utils.hpp"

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
