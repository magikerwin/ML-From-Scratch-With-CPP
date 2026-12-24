#ifndef ML_PREPROCESSING_HPP
#define ML_PREPROCESSING_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace ml {

template <typename TargetT>
struct TrainTestSplit {
    std::vector<std::vector<double>> X_train;
    std::vector<std::vector<double>> X_test;
    std::vector<TargetT> y_train;
    std::vector<TargetT> y_test;
};

template <typename TargetT>
TrainTestSplit<TargetT> train_test_split(const std::vector<std::vector<double>>& X,
                                         const std::vector<TargetT>& y,
                                         double test_ratio = 0.2,
                                         unsigned int seed = 42,
                                         bool shuffle = true) {
    if (X.empty() || X.size() != y.size()) {
        throw std::invalid_argument("X and y must be non-empty and have the same size");
    }
    if (test_ratio <= 0.0 || test_ratio >= 1.0) {
        throw std::invalid_argument("test_ratio must be in (0.0, 1.0)");
    }
    if (X.size() < 2) {
        throw std::invalid_argument("dataset must have at least 2 samples to split");
    }

    std::size_t num_test = static_cast<std::size_t>(std::llround(static_cast<double>(X.size()) * test_ratio));
    num_test = std::clamp<std::size_t>(num_test, 1, X.size() - 1);
    const std::size_t num_train = X.size() - num_test;

    std::vector<std::size_t> indices(X.size());
    std::iota(indices.begin(), indices.end(), 0);
    if (shuffle) {
        std::mt19937 gen(seed);
        std::shuffle(indices.begin(), indices.end(), gen);
    }

    TrainTestSplit<TargetT> split;
    split.X_train.reserve(num_train);
    split.y_train.reserve(num_train);
    split.X_test.reserve(num_test);
    split.y_test.reserve(num_test);

    for (std::size_t i = 0; i < num_train; ++i) {
        split.X_train.push_back(X[indices[i]]);
        split.y_train.push_back(y[indices[i]]);
    }
    for (std::size_t i = num_train; i < X.size(); ++i) {
        split.X_test.push_back(X[indices[i]]);
        split.y_test.push_back(y[indices[i]]);
    }
    return split;
}

class StandardScaler {
public:
    void fit(const std::vector<std::vector<double>>& X) {
        if (X.empty()) {
            throw std::invalid_argument("X must not be empty");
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

        const auto n = static_cast<double>(X.size());
        mean_.assign(num_features, 0.0);
        for (const auto& row : X) {
            for (std::size_t j = 0; j < num_features; ++j) {
                mean_[j] += row[j];
            }
        }
        for (std::size_t j = 0; j < num_features; ++j) {
            mean_[j] /= n;
        }

        stddev_.assign(num_features, 0.0);
        for (const auto& row : X) {
            for (std::size_t j = 0; j < num_features; ++j) {
                const double diff = row[j] - mean_[j];
                stddev_[j] += diff * diff;
            }
        }
        for (std::size_t j = 0; j < num_features; ++j) {
            const double sd = std::sqrt(stddev_[j] / n);
            stddev_[j] = (sd == 0.0) ? 1.0 : sd;
        }
        fitted_ = true;
    }

    std::vector<std::vector<double>> transform(const std::vector<std::vector<double>>& X) const {
        ensure_fitted();
        const std::size_t num_features = mean_.size();
        std::vector<std::vector<double>> out;
        out.reserve(X.size());
        for (const auto& row : X) {
            if (row.size() != num_features) {
                throw std::invalid_argument("input feature dimension does not match fitted scaler");
            }
            std::vector<double> scaled(num_features);
            for (std::size_t j = 0; j < num_features; ++j) {
                scaled[j] = (row[j] - mean_[j]) / stddev_[j];
            }
            out.push_back(std::move(scaled));
        }
        return out;
    }

    std::vector<std::vector<double>> fit_transform(const std::vector<std::vector<double>>& X) {
        fit(X);
        return transform(X);
    }

    const std::vector<double>& mean() const {
        ensure_fitted();
        return mean_;
    }

    const std::vector<double>& stddev() const {
        ensure_fitted();
        return stddev_;
    }

private:
    void ensure_fitted() const {
        if (!fitted_) {
            throw std::logic_error("StandardScaler has not been fitted");
        }
    }

    std::vector<double> mean_;
    std::vector<double> stddev_;
    bool fitted_ = false;
};

} // namespace ml

#endif // ML_PREPROCESSING_HPP
