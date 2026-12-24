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
    });
}
