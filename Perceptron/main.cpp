/*
perceptron algorithm:

update rule: Rosenblatt perceptron update on misclassified samples
activation: 0/1

1. compute prediction
2. update weights when misclassified (with early stopping)
3. make predictions
*/

#include "perceptron.hpp"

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
    const std::vector<int> y_train = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1};

    ml::Perceptron model(0.1, 50);
    model.fit(X_train, y_train);

    std::cout << "converged in " << model.epochs_trained() << " epochs\n";
    std::cout << "weights = {" << model.bias();
    for (double w : model.weights()) {
        std::cout << ", " << w;
    }
    std::cout << "}\n";

    const std::vector<int> preds = model.predict(X_train);
    for (std::size_t i = 0; i < preds.size(); ++i) {
        std::cout << "pred: " << preds[i] << ", gt: " << y_train[i] << '\n';
    }
    return 0;
}