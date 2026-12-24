#include "MultiVarLinearRegWithSGD/multivar_linear_regression.hpp"
#include "SimpleLinearReg/simple_linear_regression.hpp"
#include "test_utils.hpp"

#include <stdexcept>
#include <vector>

int main() {
    return ml_test::run_tests({
        {"agrees_with_simple_ols_in_1d", []() {
            const std::vector<double> x = {1.0, 2.0, 4.0, 3.0, 5.0};
            const std::vector<double> y = {1.0, 3.0, 3.0, 2.0, 5.0};
            const std::vector<std::vector<double>> X = {{1.0}, {2.0}, {4.0}, {3.0}, {5.0}};

            ml::SimpleLinearRegression ols;
            ols.fit(x, y);

            ml::MultiVarLinearRegressionSGD sgd(0.001, 20000);
            sgd.fit(X, y);

            CHECK_NEAR(sgd.bias(), ols.intercept(), 2e-2);
            CHECK_NEAR(sgd.weights()[0], ols.slope(), 2e-2);
        }},
        {"recovers_3d_coefficients", []() {
            // y = 2 - x1 + 0.5*x2 + 4*x3
            const std::vector<std::vector<double>> X = {
                {1.0, 0.0, 0.0},
                {0.0, 2.0, 0.0},
                {0.0, 0.0, 1.0},
                {1.0, 2.0, 1.0},
                {2.0, 4.0, 1.0},
                {3.0, 2.0, 2.0},
                {0.0, 0.0, 0.0},
            };
            const std::vector<double> y = {1.0, 3.0, 6.0, 6.0, 6.0, 8.0, 2.0};

            ml::MultiVarLinearRegressionSGD model(0.01, 2000);
            model.fit(X, y);

            CHECK_NEAR(model.bias(), 2.0, 1e-2);
            CHECK(model.weights().size() == 3);
            CHECK_NEAR(model.weights()[0], -1.0, 1e-2);
            CHECK_NEAR(model.weights()[1], 0.5, 1e-2);
            CHECK_NEAR(model.weights()[2], 4.0, 1e-2);
            CHECK_NEAR(ml::MultiVarLinearRegressionSGD::rmse(y, model.predict(X)), 0.0, 1e-2);
        }},
        {"converges_with_adam_optimizer", []() {
            const std::vector<std::vector<double>> X = {
                {1.0, 0.0, 0.0},
                {0.0, 2.0, 0.0},
                {0.0, 0.0, 1.0},
                {1.0, 2.0, 1.0},
                {2.0, 4.0, 1.0},
                {3.0, 2.0, 2.0},
                {0.0, 0.0, 0.0},
            };
            const std::vector<double> y = {1.0, 3.0, 6.0, 6.0, 6.0, 8.0, 2.0};

            ml::MultiVarLinearRegressionSGD model(0.01, 1000);
            ml::Adam adam(0.05);
            model.fit(X, y, adam, true, 7);

            CHECK_NEAR(model.bias(), 2.0, 1e-2);
            CHECK_NEAR(model.weights()[0], -1.0, 1e-2);
            CHECK_NEAR(model.weights()[1], 0.5, 1e-2);
            CHECK_NEAR(model.weights()[2], 4.0, 1e-2);
        }},
        {"validation_errors", []() {
            CHECK_THROWS(std::invalid_argument, ml::MultiVarLinearRegressionSGD(0.0, 10));
            CHECK_THROWS(std::invalid_argument, ml::MultiVarLinearRegressionSGD(0.01, 0));

            ml::MultiVarLinearRegressionSGD model;
            CHECK_THROWS(std::logic_error, (void)model.predict(std::vector<double>{1.0}));
            CHECK_THROWS(std::logic_error, (void)model.bias());
            CHECK_THROWS(std::invalid_argument, model.fit({}, {}));
            CHECK_THROWS(std::invalid_argument, model.fit({{1.0}}, {1.0, 2.0}));
            CHECK_THROWS(std::invalid_argument, model.fit({{}}, {1.0}));
            CHECK_THROWS(std::invalid_argument, model.fit({{1.0}, {1.0, 2.0}}, {1.0, 2.0}));

            model.fit({{1.0, 2.0}, {2.0, 3.0}}, {3.0, 5.0});
            CHECK_THROWS(std::invalid_argument, (void)model.predict(std::vector<double>{1.0}));
        }},
    });
}
