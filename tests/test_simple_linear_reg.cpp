#include "SimpleLinearReg/simple_linear_regression.hpp"
#include "test_utils.hpp"

#include <stdexcept>
#include <vector>

int main() {
    return ml_test::run_tests({
        {"exact_ols_and_rmse", []() {
            const std::vector<double> x = {1.0, 2.0, 4.0, 3.0, 5.0};
            const std::vector<double> y = {1.0, 3.0, 3.0, 2.0, 5.0};
            ml::SimpleLinearRegression model;
            model.fit(x, y);
            CHECK_NEAR(model.intercept(), 0.4, 1e-9);
            CHECK_NEAR(model.slope(), 0.8, 1e-9);
            CHECK_NEAR(model.predict(2.0), 2.0, 1e-9);
            const auto preds = model.predict(x);
            CHECK(preds.size() == x.size());
            CHECK_NEAR(ml::SimpleLinearRegression::rmse(y, preds), 0.692820323, 1e-6);
        }},
        {"validation_errors", []() {
            ml::SimpleLinearRegression model;
            CHECK_THROWS(std::logic_error, (void)model.predict(1.0));
            CHECK_THROWS(std::logic_error, (void)model.intercept());
            CHECK_THROWS(std::logic_error, (void)model.slope());
            CHECK_THROWS(std::invalid_argument, model.fit({}, {}));
            CHECK_THROWS(std::invalid_argument, model.fit({1.0, 2.0}, {1.0}));
            CHECK_THROWS(std::invalid_argument, model.fit({3.0, 3.0}, {1.0, 2.0}));
            CHECK_THROWS(std::invalid_argument,
                         (void)ml::SimpleLinearRegression::rmse({}, {}));
            CHECK_THROWS(std::invalid_argument,
                         (void)ml::SimpleLinearRegression::rmse({1.0}, {1.0, 2.0}));
        }},
    });
}
