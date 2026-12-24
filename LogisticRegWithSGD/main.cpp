/*
logistic regression with SGD algorithm:

loss: binary cross-entropy
activation function: sigmoid

1. estimate coefficients with SGD
    1.1 init weights
    1.2 get loss
    1.3 update weights and bias
        b = b - lr * (y_hat - y)
        w = w - lr * (y_hat - y) * x
2. make predictions
*/

#include "logistic_regression.hpp"

#include <iostream>
#include <vector>

int main() {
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
    const std::vector<double> y_train = {0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0};

    ml::LogisticRegressionSGD model(0.3, 100);
    model.fit(X_train, y_train);

    std::cout << "loss = " << model.last_loss() << '\n';
    std::cout << "coeff = {" << model.bias();
    for (double w : model.weights()) {
        std::cout << ", " << w;
    }
    std::cout << "}\n";

    for (std::size_t i = 0; i < X_train.size(); ++i) {
        std::cout << "prob: " << model.predict_proba(X_train[i])
                  << ", pred: " << model.predict(X_train[i])
                  << ", gt: " << y_train[i] << '\n';
    }
    return 0;
}