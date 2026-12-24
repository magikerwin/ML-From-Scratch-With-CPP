/*
Random Forest (bagging + random feature subsampling on top of CART):
- RandomForestClassifier: majority vote across bootstrap-trained trees
- RandomForestRegressor: mean prediction across bootstrap-trained trees
*/

#include "random_forest.hpp"

#include <iostream>
#include <vector>

int main() {
    const std::vector<std::vector<double>> X_clf = {
        {0.0, 0.0}, {0.5, 0.2}, {0.2, 0.8},
        {5.0, 5.0}, {5.4, 4.8}, {4.8, 5.5},
        {10.0, 0.0}, {9.8, 0.4}, {10.3, -0.2},
    };
    const std::vector<double> y_clf = {0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0};

    ml::RandomForestClassifier clf(15, 4, 1, 0, 42);
    clf.fit(X_clf, y_clf);
    std::cout << "RandomForestClassifier test pred = "
              << clf.predict(std::vector<double>{5.1, 5.1}) << " (expected 1)\n";

    std::vector<std::vector<double>> X_reg;
    std::vector<double> y_reg;
    for (int i = -4; i <= 4; ++i) {
        const double x = static_cast<double>(i);
        X_reg.push_back({x, x * 0.5});
        y_reg.push_back(x * x);
    }
    ml::RandomForestRegressor reg(20, 5, 1, 0, 42);
    reg.fit(X_reg, y_reg);
    std::cout << "RandomForestRegressor pred(3, 1.5) = "
              << reg.predict(std::vector<double>{3.0, 1.5}) << " (expected ~9)\n";
    return 0;
}
