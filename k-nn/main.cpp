/*
k-NN algorithm:

1. get k nearest neighbors by squared Euclidean distance
2. make predictions according to neighbors (classification: majority vote)
*/

#include "knn.hpp"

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

    ml::KNNClassifier model(3);
    model.fit(X_train, y_train);

    const std::vector<double> test_point = {2.7810836, 2.550537003};
    std::cout << "input: {" << test_point[0] << ", " << test_point[1]
              << "}, prediction: " << model.predict(test_point) << '\n';
    return 0;
}