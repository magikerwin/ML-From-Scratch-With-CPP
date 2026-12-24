/*
CART (Classification and Regression Trees) — Classification Tree using Gini impurity:

1. Gini index (cost function to evaluate splits in the dataset)
2. Recursive splitting with max_depth and min_size stopping criteria
3. Terminal majority-vote leaf nodes
4. Make predictions
*/

#include "decision_tree.hpp"

#include <iostream>
#include <vector>

int main() {
    const std::vector<std::vector<double>> X_train = {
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
    const std::vector<double> y_train = {0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0};

    ml::DecisionTreeClassifier tree(3, 1);
    tree.fit(X_train, y_train);
    tree.print();

    const std::vector<double> preds = tree.predict(X_train);
    for (std::size_t i = 0; i < preds.size(); ++i) {
        std::cout << "pred: " << preds[i] << ", gt: " << y_train[i] << '\n';
    }
    return 0;
}