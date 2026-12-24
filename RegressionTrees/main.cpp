/*
CART (Classification and Regression Trees):
- DecisionTreeClassifier: Gini impurity with O(F * N log N) split search
- DecisionTreeRegressor: SSE variance reduction with O(F * N log N) split search
*/

#include "decision_tree.hpp"

#include <iostream>
#include <vector>

int main() {
    const std::vector<std::vector<double>> X_clf = {
        {2.771244718, 1.784783929},
        {1.728571309, 1.169761413},
        {3.678319846, 2.81281357},
        {3.961043357, 2.61995032},
        {2.999208922, 2.209014212},
        {7.497545867, 3.162953546},
        {9.00220326, 3.339047188},
        {7.444542326, 0.476683375},
        {10.12493903, 3.234550982},
        {6.642287351, 3.319983761},
    };
    const std::vector<double> y_clf = {0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0};

    ml::DecisionTreeClassifier clf(3, 1);
    clf.fit(X_clf, y_clf);
    std::cout << "Classification tree:\n";
    clf.print();

    const std::vector<std::vector<double>> X_reg = {
        {0.0}, {1.0}, {2.0}, {3.0}, {4.0}, {5.0},
    };
    const std::vector<double> y_reg = {0.0, 1.0, 4.0, 9.0, 16.0, 25.0};

    ml::DecisionTreeRegressor reg(4, 1);
    reg.fit(X_reg, y_reg);
    std::cout << "Regression tree (x^2):\n";
    reg.print();
    return 0;
}