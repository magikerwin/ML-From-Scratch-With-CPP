/*
Simple linear regression algorithm:

1. calculate mean and variance
2. calculate covariance
3. estimate coefficients (b1 = cov(x, y) / var(x), b0 = mean(y) - b1 * mean(x))
4. make predictions

Note:
sum(y_i - y_mean) = sum(y_i) - sum(y_mean) = 0
sum((x_i - x_mean) * (y_i - y_mean)) = sum(x_i * (y_i - y_mean))
*/

#include "simple_linear_regression.hpp"

#include <iostream>
#include <vector>

int main() {
    const std::vector<double> x_train = {1.0, 2.0, 4.0, 3.0, 5.0};
    const std::vector<double> y_train = {1.0, 3.0, 3.0, 2.0, 5.0};

    ml::SimpleLinearRegression model;
    model.fit(x_train, y_train);

    std::cout << "coefficients = {" << model.intercept() << ", " << model.slope() << "}\n";
    const std::vector<double> preds = model.predict(x_train);
    std::cout << "rmse = " << ml::SimpleLinearRegression::rmse(y_train, preds) << '\n';
    return 0;
}