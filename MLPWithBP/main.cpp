/*
MLP with Backpropagation:
- Arbitrary depth layers backed by ml::Matrix
- Activations: Sigmoid, ReLU, Tanh, Softmax, Linear
- Losses: MSE, CrossEntropy
- Initialization: Xavier/Glorot and He
- Mini-batch training with shared ml::Optimizer implementations
*/

#include "mlp.hpp"

#include <iostream>
#include <vector>

int main() {
    ml::MLP net(2, 3, 1, 42);
    net.print_weights();

    const std::vector<std::vector<double>> X_train = {
        {15.0, 11.0},
        {11.0, 19.0},
        {7.0, 15.0},
        {11.0, 9.0},
        {-1.0, -2.0},
        {-5.0, -12.0},
        {-4.0, -1.0},
        {-1.0, -11.0},
    };
    const std::vector<std::vector<double>> y_train = {
        {0.0}, {0.0}, {0.0}, {0.0}, {1.0}, {1.0}, {1.0}, {1.0},
    };

    net.fit(X_train, y_train, 0.5, 20);
    std::cout << "final MSE = " << net.last_loss() << '\n';

    const auto preds = net.predict(X_train);
    std::cout << "predictions:\n";
    for (std::size_t i = 0; i < preds.size(); ++i) {
        std::cout << "pred: " << preds[i][0] << ", gt: " << y_train[i][0] << '\n';
    }
    return 0;
}