#ifndef ML_LOGISTIC_REGRESSION_HPP
#define ML_LOGISTIC_REGRESSION_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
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

    void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y) {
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

        bias_ = 0.0;
        weights_.assign(num_features, 0.0);
        fitted_ = true;

        constexpr double kEps = 1e-15;
        for (std::size_t e = 0; e < epochs_; ++e) {
            double total_loss = 0.0;
            for (std::size_t s = 0; s < X.size(); ++s) {
                const double prob = predict_proba_raw(X[s]);
                const double p = std::clamp(prob, kEps, 1.0 - kEps);
                total_loss += -(y[s] * std::log(p) + (1.0 - y[s]) * std::log(1.0 - p));

                const double diff = prob - y[s];
                bias_ -= learning_rate_ * diff;
                for (std::size_t j = 0; j < num_features; ++j) {
                    weights_[j] -= learning_rate_ * diff * X[s][j];
                }
            }
            last_loss_ = total_loss;
        }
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
