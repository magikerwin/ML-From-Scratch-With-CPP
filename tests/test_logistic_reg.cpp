#include "LogisticRegWithSGD/logistic_regression.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

int main() {
    return ml_test::run_tests({
        {"numerically_stable_sigmoid", []() {
            const double neg = ml::sigmoid(-1000.0);
            const double pos = ml::sigmoid(1000.0);
            CHECK(std::isfinite(neg));
            CHECK(std::isfinite(pos));
            CHECK_NEAR(neg, 0.0, 1e-12);
            CHECK_NEAR(pos, 1.0, 1e-12);
            CHECK_NEAR(ml::sigmoid(0.0), 0.5, 1e-12);
        }},
        {"bce_loss_decreases_and_generalizes", []() {
            const std::vector<std::vector<double>> X_train = {
                {2.7810836, 2.550537003},
                {1.465489372, 2.362125076},
                {3.396561688, 4.400293529},
                {1.38807019, 1.850220317},
                {3.06407232, 3.005305973},
                {7.627531214, 2.759262235},
                {5.332441248, 2.088626775},
                {6.922596716, 1.77106367},
                {8.675418651, -0.242068655},
                {7.673756466, 3.508563011},
            };
            const std::vector<double> y_train = {
                0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            };

            ml::LogisticRegressionSGD early(0.3, 1);
            early.fit(X_train, y_train);
            ml::LogisticRegressionSGD trained(0.3, 100);
            trained.fit(X_train, y_train);

            CHECK(trained.last_loss() < early.last_loss());

            // Held-out test split on clearly separated regions
            const std::vector<std::vector<double>> X_test = {
                {1.5, 3.0}, {2.0, 2.2}, {7.0, 1.5}, {8.2, 2.0},
            };
            const std::vector<int> y_test = {0, 0, 1, 1};
            const auto preds = trained.predict(X_test);
            CHECK(preds == y_test);
        }},
        {"converges_with_adam_optimizer", []() {
            const std::vector<std::vector<double>> X_train = {
                {2.7810836, 2.550537003},
                {1.465489372, 2.362125076},
                {3.396561688, 4.400293529},
                {1.38807019, 1.850220317},
                {3.06407232, 3.005305973},
                {7.627531214, 2.759262235},
                {5.332441248, 2.088626775},
                {6.922596716, 1.77106367},
                {8.675418651, -0.242068655},
                {7.673756466, 3.508563011},
            };
            const std::vector<double> y_train = {
                0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            };

            ml::LogisticRegressionSGD model(0.1, 150);
            ml::Adam adam(0.1);
            model.fit(X_train, y_train, adam, true, 7);

            const std::vector<std::vector<double>> X_test = {
                {1.5, 3.0}, {2.0, 2.2}, {7.0, 1.5}, {8.2, 2.0},
            };
            const std::vector<int> y_test = {0, 0, 1, 1};
            CHECK(model.predict(X_test) == y_test);
        }},
        {"validation_errors", []() {
            CHECK_THROWS(std::invalid_argument, ml::LogisticRegressionSGD(-0.1, 10));
            CHECK_THROWS(std::invalid_argument, ml::LogisticRegressionSGD(0.1, 0));

            ml::LogisticRegressionSGD model;
            CHECK_THROWS(std::logic_error, (void)model.predict_proba({1.0}));
            CHECK_THROWS(std::logic_error, (void)model.predict(std::vector<double>{1.0}));
            CHECK_THROWS(std::invalid_argument, model.fit({}, {}));
            CHECK_THROWS(std::invalid_argument, model.fit({{1.0}}, {0.0, 1.0}));
            CHECK_THROWS(std::invalid_argument, model.fit({{}}, {0.0}));
            CHECK_THROWS(std::invalid_argument, model.fit({{1.0}, {1.0, 2.0}}, {0.0, 1.0}));
            CHECK_THROWS(std::invalid_argument, model.fit({{1.0}}, {1.5}));
            CHECK_THROWS(std::invalid_argument, model.fit({{1.0}}, {-0.1}));

            model.fit({{1.0, 2.0}, {3.0, 4.0}}, {0.0, 1.0});
            CHECK_THROWS(std::invalid_argument, (void)model.predict_proba({1.0}));
        }},
    });
}
