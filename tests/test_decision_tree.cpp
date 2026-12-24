#include "RegressionTrees/decision_tree.hpp"
#include "test_utils.hpp"

#include <stdexcept>
#include <vector>

int main() {
    return ml_test::run_tests({
        {"held_out_accuracy_and_negative_fractional_labels", []() {
            const std::vector<std::vector<double>> X_train = {
                {1.0, 1.0, 0.5}, {1.5, 1.2, 0.4}, {2.0, 1.5, 0.6},
                {6.0, 5.5, 4.0}, {7.0, 6.0, 4.5}, {6.5, 5.0, 4.2},
            };
            const std::vector<double> y_train = {-1.0, -1.0, -1.0, 1.5, 1.5, 1.5};

            ml::DecisionTreeClassifier tree(3, 1);
            tree.fit(X_train, y_train);

            const std::vector<std::vector<double>> X_test = {
                {1.2, 1.1, 0.5}, {6.8, 5.2, 4.1},
            };
            const std::vector<double> y_test = {-1.0, 1.5};
            CHECK(tree.predict(X_test) == y_test);
        }},
        {"identical_features_collapse_to_leaf", []() {
            const std::vector<std::vector<double>> X = {
                {2.0, 3.0}, {2.0, 3.0}, {2.0, 3.0},
            };
            const std::vector<double> y = {1.0, 1.0, 0.0};

            ml::DecisionTreeClassifier tree(3, 1);
            tree.fit(X, y);
            CHECK_NEAR(tree.predict(std::vector<double>{2.0, 3.0}), 1.0, 1e-12);
            CHECK_NEAR(tree.predict(std::vector<double>{-999.0, 999.0}), 1.0, 1e-12);
        }},
        {"validation_errors", []() {
            CHECK_THROWS(std::invalid_argument, ml::DecisionTreeClassifier(0, 1));
            CHECK_THROWS(std::invalid_argument, ml::DecisionTreeClassifier(3, 0));

            ml::DecisionTreeClassifier tree;
            CHECK_THROWS(std::logic_error, (void)tree.predict(std::vector<double>{1.0, 2.0}));
            CHECK_THROWS(std::invalid_argument, tree.fit({}, {}));
            CHECK_THROWS(std::invalid_argument, tree.fit({{1.0}}, {0.0, 1.0}));
            CHECK_THROWS(std::invalid_argument, tree.fit({{}}, {0.0}));
            CHECK_THROWS(std::invalid_argument, tree.fit({{1.0}, {1.0, 2.0}}, {0.0, 1.0}));

            tree.fit({{1.0, 2.0}, {3.0, 4.0}}, {0.0, 1.0});
            CHECK_THROWS(std::invalid_argument, (void)tree.predict(std::vector<double>{1.0}));
        }},
        {"regressor_nonlinear_constant_negative_and_subsampling", []() {
            const std::vector<std::vector<double>> X = {
                {0.0, 1.0}, {1.0, 2.0}, {2.0, 3.0}, {3.0, 4.0}, {4.0, 5.0}, {5.0, 6.0},
            };
            const std::vector<double> y = {0.0, 1.0, 4.0, 9.0, 16.0, 25.0};

            ml::DecisionTreeRegressor reg(5, 1);
            reg.fit(X, y);
            const auto preds = reg.predict(X);
            for (std::size_t i = 0; i < y.size(); ++i) {
                CHECK_NEAR(preds[i], y[i], 1e-12);
            }

            // Constant targets collapse immediately
            ml::DecisionTreeRegressor const_reg(3, 1);
            const_reg.fit({{0.0}, {1.0}, {2.0}}, {7.5, 7.5, 7.5});
            CHECK_NEAR(const_reg.predict(std::vector<double>{10.0}), 7.5, 1e-12);

            // Negative targets
            ml::DecisionTreeRegressor neg_reg(3, 1);
            neg_reg.fit({{0.0}, {1.0}, {5.0}, {6.0}}, {-10.0, -10.0, -2.0, -2.0});
            CHECK_NEAR(neg_reg.predict(std::vector<double>{0.5}), -10.0, 1e-12);
            CHECK_NEAR(neg_reg.predict(std::vector<double>{5.5}), -2.0, 1e-12);

            // Feature subsampling works deterministically
            ml::DecisionTreeRegressor sub_reg(4, 1, 1, 123);
            sub_reg.fit(X, y);
            CHECK_NEAR(sub_reg.predict(std::vector<double>{5.0, 6.0}), 25.0, 1e-6);
        }},
        {"regressor_validation_errors", []() {
            CHECK_THROWS(std::invalid_argument, ml::DecisionTreeRegressor(0, 1));
            CHECK_THROWS(std::invalid_argument, ml::DecisionTreeRegressor(3, 0));

            ml::DecisionTreeRegressor reg;
            CHECK_THROWS(std::logic_error, (void)reg.predict(std::vector<double>{1.0}));
            CHECK_THROWS(std::invalid_argument, reg.fit({}, {}));
            CHECK_THROWS(std::invalid_argument, reg.fit({{1.0}}, {0.0, 1.0}));
            reg.fit({{1.0, 2.0}, {3.0, 4.0}}, {1.0, 3.0});
            CHECK_THROWS(std::invalid_argument, (void)reg.predict(std::vector<double>{1.0}));
        }},
    });
}
