#ifndef ML_LOGISTIC_REGRESSION_HPP
#define ML_LOGISTIC_REGRESSION_HPP

#include "ml/optimizers.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace ml {

inline double sigmoid(double x) {
    if (x >= 0.0) {
        return 1.0 / (1.0 + std::exp(-x));
    }
    const double e = std::exp(x);
    return e / (1.0 + e);
}

class LogisticRegressionSGD {
public:
    explicit LogisticRegressionSGD(double learning_rate = 0.3, std::size_t epochs = 100)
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
        for (double label : y) {
            if (label < 0.0 || label > 1.0) {
                throw std::invalid_argument("labels must be in [0.0, 1.0]");
            }
        }

        optimizer.reset();
        std::vector<double> params(num_features + 1, 0.0);
        std::vector<double> grads(num_features + 1, 0.0);
        std::vector<std::size_t> order(X.size());
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 gen(seed);

        constexpr double kEps = 1e-15;
        for (std::size_t e = 0; e < epochs_; ++e) {
            if (shuffle) {
                std::shuffle(order.begin(), order.end(), gen);
            }
            double total_loss = 0.0;
            for (std::size_t idx : order) {
                double z = params[0];
                for (std::size_t j = 0; j < num_features; ++j) {
                    z += params[j + 1] * X[idx][j];
                }
                const double prob = sigmoid(z);
                const double p = std::clamp(prob, kEps, 1.0 - kEps);
                total_loss += -(y[idx] * std::log(p) + (1.0 - y[idx]) * std::log(1.0 - p));

                const double diff = prob - y[idx];
                grads[0] = diff;
                for (std::size_t j = 0; j < num_features; ++j) {
                    grads[j + 1] = diff * X[idx][j];
                }
                optimizer.step(params, grads);
            }
            last_loss_ = total_loss;
        }

        bias_ = params[0];
        weights_.assign(params.begin() + 1, params.end());
        fitted_ = true;
    }

    double predict_proba(const std::vector<double>& x) const {
        ensure_fitted();
        if (x.size() != weights_.size()) {
            throw std::invalid_argument("input feature dimension does not match fitted model");
        }
        return predict_proba_raw(x);
    }

    int predict(const std::vector<double>& x, double threshold = 0.5) const {
        return predict_proba(x) >= threshold ? 1 : 0;
    }

    std::vector<int> predict(const std::vector<std::vector<double>>& X,
                             double threshold = 0.5) const {
        ensure_fitted();
        std::vector<int> preds;
        preds.reserve(X.size());
        for (const auto& row : X) {
            preds.push_back(predict(row, threshold));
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

private:
    double predict_proba_raw(const std::vector<double>& x) const {
        double z = bias_;
        for (std::size_t j = 0; j < weights_.size(); ++j) {
            z += weights_[j] * x[j];
        }
        return sigmoid(z);
    }

    void ensure_fitted() const {
        if (!fitted_) {
            throw std::logic_error("LogisticRegressionSGD model has not been fitted");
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

#endif // ML_LOGISTIC_REGRESSION_HPP
