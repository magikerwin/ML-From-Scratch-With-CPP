/*
Multivariate linear regression with SGD algorithm:

1. estimate coefficients with SGD
    1.1 init weights
    1.2 get loss
    1.3 update weights and bias
        -- bias = bias - lr * (y_hat - y)
        -- weight_j = weight_j - lr * (y_hat - y) * x_j
2. make predictions
*/

#include "multivar_linear_regression.hpp"

#include <iostream>
#include <vector>

int main() {
    // y = 1 + 2*x1 + 3*x2
    const std::vector<std::vector<double>> X_train = {
        {1.0, 1.0},
        {2.0, 1.0},
        {1.0, 2.0},
        {2.0, 3.0},
        {3.0, 2.0},
    };
    const std::vector<double> y_train = {6.0, 8.0, 9.0, 14.0, 13.0};

    ml::MultiVarLinearRegressionSGD model(0.01, 1000);
    model.fit(X_train, y_train);

    std::cout << "loss = " << model.last_loss() << '\n';
    std::cout << "coefficients = {" << model.bias();
    for (double w : model.weights()) {
        std::cout << ", " << w;
    }
    std::cout << "}\n";

    const std::vector<double> preds = model.predict(X_train);
    for (std::size_t i = 0; i < preds.size(); ++i) {
        std::cout << "pred: " << preds[i] << ", gt: " << y_train[i] << '\n';
    }
    return 0;
}