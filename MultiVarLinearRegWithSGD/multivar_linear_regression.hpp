#ifndef ML_MULTIVAR_LINEAR_REGRESSION_HPP
#define ML_MULTIVAR_LINEAR_REGRESSION_HPP

#include "ml/optimizers.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace ml {

class MultiVarLinearRegressionSGD {
public:
    explicit MultiVarLinearRegressionSGD(double learning_rate = 0.01, std::size_t epochs = 1000)
        : learning_rate_(learning_rate), epochs_(epochs) {
        if (learning_rate_ <= 0.0) {
            throw std::invalid_argument("learning_rate must be positive");
        }
        if (epochs_ == 0) {
            throw std::invalid_argument("epochs must be greater than zero");
        }
    }

    void fit(const std::vector<std::vector<double>>& X,
             const std::vector<double>& y,
             bool shuffle = true,
             unsigned int seed = 42) {
        SGD sgd(learning_rate_, 0.0, 0.0);
        fit(X, y, sgd, shuffle, seed);
    }

    void fit(const std::vector<std::vector<double>>& X,
             const std::vector<double>& y,
             Optimizer& optimizer,
             bool shuffle = true,
             unsigned int seed = 42) {
        if (X.empty() || X.size() != y.size()) {
            throw std::invalid_argument("X and y must be non-empty and have the same size");
        }
        const std::size_t num_features = X[0].size();
        if (num_features == 0) {
            throw std::invalid_argument("feature vectors must be non-empty");
        }
        for (const auto& row : X) {
            if (row.size() != num_features) {
                throw std::invalid_argument("all rows in X must have the same number of features");
            }
        }

        optimizer.reset();
        // params[0] is bias, params[1..num_features] are feature weights
        std::vector<double> params(num_features + 1, 0.0);
        std::vector<double> grads(num_features + 1, 0.0);
        std::vector<std::size_t> order(X.size());
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 gen(seed);

        for (std::size_t e = 0; e < epochs_; ++e) {
            if (shuffle) {
                std::shuffle(order.begin(), order.end(), gen);
            }
            double sum_sq_error = 0.0;
            for (std::size_t idx : order) {
                double pred = params[0];
                for (std::size_t j = 0; j < num_features; ++j) {
                    pred += params[j + 1] * X[idx][j];
                }
                const double diff = pred - y[idx];
                sum_sq_error += diff * diff;

                grads[0] = diff;
                for (std::size_t j = 0; j < num_features; ++j) {
                    grads[j + 1] = diff * X[idx][j];
                }
                optimizer.step(params, grads);
            }
            last_loss_ = sum_sq_error;
        }

        bias_ = params[0];
        weights_.assign(params.begin() + 1, params.end());
        fitted_ = true;
    }

    double predict(const std::vector<double>& x) const {
        ensure_fitted();
        if (x.size() != weights_.size()) {
            throw std::invalid_argument("input feature dimension does not match fitted model");
        }
        return predict_raw(x);
    }

    std::vector<double> predict(const std::vector<std::vector<double>>& X) const {
        ensure_fitted();
        std::vector<double> preds;
        preds.reserve(X.size());
        for (const auto& row : X) {
            preds.push_back(predict(row));
        }
        return preds;
    }

    double bias() const {
        ensure_fitted();
        return bias_;
    }

    const std::vector<double>& weights() const {
        ensure_fitted();
        return weights_;
    }

    double last_loss() const {
        ensure_fitted();
        return last_loss_;
    }

    static double rmse(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
        if (y_true.empty() || y_true.size() != y_pred.size()) {
            throw std::invalid_argument("y_true and y_pred must be non-empty and have the same size");
        }
        double sum = 0.0;
        for (std::size_t i = 0; i < y_true.size(); ++i) {
            const double err = y_true[i] - y_pred[i];
            sum += err * err;
        }
        return std::sqrt(sum / static_cast<double>(y_true.size()));
    }

private:
    double predict_raw(const std::vector<double>& x) const {
        double y_hat = bias_;
        for (std::size_t j = 0; j < weights_.size(); ++j) {
            y_hat += weights_[j] * x[j];
        }
        return y_hat;
    }

    void ensure_fitted() const {
        if (!fitted_) {
            throw std::logic_error("MultiVarLinearRegressionSGD model has not been fitted");
        }
    }

    double learning_rate_;
    std::size_t epochs_;
    double bias_ = 0.0;
    std::vector<double> weights_;
    double last_loss_ = 0.0;
    bool fitted_ = false;
};

} // namespace ml

#endif // ML_MULTIVAR_LINEAR_REGRESSION_HPP
