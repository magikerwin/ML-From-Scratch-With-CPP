#ifndef ML_PERCEPTRON_HPP
#define ML_PERCEPTRON_HPP

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace ml {

class Perceptron {
public:
    explicit Perceptron(double learning_rate = 0.1, std::size_t epochs = 50)
        : learning_rate_(learning_rate), epochs_(epochs) {
        if (learning_rate_ <= 0.0) {
            throw std::invalid_argument("learning_rate must be positive");
        }
        if (epochs_ == 0) {
            throw std::invalid_argument("epochs must be greater than zero");
        }
    }

    void fit(const std::vector<std::vector<double>>& X, const std::vector<int>& y) {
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
        for (int label : y) {
            if (label != 0 && label != 1) {
                throw std::invalid_argument("labels must be 0 or 1");
            }
        }

        bias_ = 0.0;
        weights_.assign(num_features, 0.0);
        epochs_trained_ = 0;
        fitted_ = true;

        for (std::size_t e = 0; e < epochs_; ++e) {
            std::size_t errors = 0;
            for (std::size_t s = 0; s < X.size(); ++s) {
                const int pred = predict_raw(X[s]);
                const int diff = y[s] - pred;
                if (diff != 0) {
                    ++errors;
                    // Rosenblatt Perceptron update rule on misclassified samples
                    bias_ += learning_rate_ * static_cast<double>(diff);
                    for (std::size_t j = 0; j < num_features; ++j) {
                        weights_[j] += learning_rate_ * static_cast<double>(diff) * X[s][j];
                    }
                }
            }
            epochs_trained_ = e + 1;
            if (errors == 0) {
                break;
            }
        }
    }

    int predict(const std::vector<double>& x) const {
        ensure_fitted();
        if (x.size() != weights_.size()) {
            throw std::invalid_argument("input feature dimension does not match fitted model");
        }
        return predict_raw(x);
    }

    std::vector<int> predict(const std::vector<std::vector<double>>& X) const {
        ensure_fitted();
        std::vector<int> preds;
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

    std::size_t epochs_trained() const {
        ensure_fitted();
        return epochs_trained_;
    }

private:
    int predict_raw(const std::vector<double>& x) const {
        double z = bias_;
        for (std::size_t j = 0; j < weights_.size(); ++j) {
            z += weights_[j] * x[j];
        }
        return z >= 0.0 ? 1 : 0;
    }

    void ensure_fitted() const {
        if (!fitted_) {
            throw std::logic_error("Perceptron model has not been fitted");
        }
    }

    double learning_rate_;
    std::size_t epochs_;
    double bias_ = 0.0;
    std::vector<double> weights_;
    std::size_t epochs_trained_ = 0;
    bool fitted_ = false;
};

} // namespace ml

#endif // ML_PERCEPTRON_HPP
