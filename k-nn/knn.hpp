#ifndef ML_KNN_HPP
#define ML_KNN_HPP

#include <algorithm>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ml {

class KNNClassifier {
public:
    explicit KNNClassifier(std::size_t k = 3) : k_(k) {
        if (k_ == 0) {
            throw std::invalid_argument("k must be greater than zero");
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
        if (k_ > X.size()) {
            throw std::invalid_argument("k must not exceed the number of training samples");
        }

        X_train_ = X;
        y_train_ = y;
        num_features_ = num_features;
        fitted_ = true;
    }

    double predict(const std::vector<double>& x) const {
        ensure_fitted();
        if (x.size() != num_features_) {
            throw std::invalid_argument("input feature dimension does not match fitted model");
        }

        std::vector<std::pair<double, std::size_t>> dist_idx;
        dist_idx.reserve(X_train_.size());
        for (std::size_t i = 0; i < X_train_.size(); ++i) {
            dist_idx.emplace_back(squared_distance(X_train_[i], x), i);
        }

        std::sort(dist_idx.begin(), dist_idx.end());

        // std::map ensures deterministic tie-breaking by smallest label value
        std::map<double, std::size_t> counts;
        for (std::size_t i = 0; i < k_; ++i) {
            ++counts[y_train_[dist_idx[i].second]];
        }

        std::size_t max_count = 0;
        double best_label = 0.0;
        for (const auto& entry : counts) {
            if (entry.second > max_count) {
                max_count = entry.second;
                best_label = entry.first;
            }
        }
        return best_label;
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

private:
    static double squared_distance(const std::vector<double>& a, const std::vector<double>& b) {
        double dist = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const double diff = a[i] - b[i];
            dist += diff * diff;
        }
        return dist;
    }

    void ensure_fitted() const {
        if (!fitted_) {
            throw std::logic_error("KNNClassifier model has not been fitted");
        }
    }

    std::size_t k_;
    std::size_t num_features_ = 0;
    std::vector<std::vector<double>> X_train_;
    std::vector<double> y_train_;
    bool fitted_ = false;
};

} // namespace ml

#endif // ML_KNN_HPP
