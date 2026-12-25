#ifndef ML_KNN_HPP
#define ML_KNN_HPP

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ml {

namespace detail {

constexpr std::size_t kSmallKThreshold = 32;

inline double knn_squared_distance(const double* a, const double* b, std::size_t dim) {
    double dist = 0.0;
    for (std::size_t j = 0; j < dim; ++j) {
        const double diff = a[j] - b[j];
        dist += diff * diff;
    }
    return dist;
}

inline void validate_knn_fit(std::size_t k,
                             const std::vector<std::vector<double>>& X,
                             const std::vector<double>& y) {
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
    if (k > X.size()) {
        throw std::invalid_argument("k must not exceed the number of training samples");
    }
}

inline std::vector<double> flatten_rows(const std::vector<std::vector<double>>& X,
                                        std::size_t num_features) {
    std::vector<double> flat;
    flat.reserve(X.size() * num_features);
    for (const auto& row : X) {
        flat.insert(flat.end(), row.begin(), row.end());
    }
    return flat;
}

// Maintains top_k sorted ascending by (distance, index), evicting back() when full.
inline void update_top_k(std::vector<std::pair<double, std::size_t>>& top_k,
                         std::size_t k,
                         double dist,
                         std::size_t idx) {
    const std::pair<double, std::size_t> candidate{dist, idx};
    if (top_k.size() < k) {
        top_k.push_back(candidate);
        std::size_t pos = top_k.size() - 1;
        while (pos > 0 && candidate < top_k[pos - 1]) {
            top_k[pos] = top_k[pos - 1];
            --pos;
        }
        top_k[pos] = candidate;
        return;
    }
    if (!(candidate < top_k.back())) {
        return;
    }
    std::size_t pos = k - 1;
    while (pos > 0 && candidate < top_k[pos - 1]) {
        top_k[pos] = top_k[pos - 1];
        --pos;
    }
    top_k[pos] = candidate;
}

inline void find_k_nearest_single(const std::vector<double>& X_flat,
                                  std::size_t num_samples,
                                  std::size_t num_features,
                                  const double* query,
                                  std::size_t k,
                                  std::vector<std::pair<double, std::size_t>>& buffer) {
    buffer.clear();
    if (k <= kSmallKThreshold && k < num_samples) {
        for (std::size_t i = 0; i < num_samples; ++i) {
            const double* row = X_flat.data() + i * num_features;
            const double d = knn_squared_distance(row, query, num_features);
            update_top_k(buffer, k, d, i);
        }
        return;
    }

    buffer.reserve(num_samples);
    for (std::size_t i = 0; i < num_samples; ++i) {
        const double* row = X_flat.data() + i * num_features;
        buffer.emplace_back(knn_squared_distance(row, query, num_features), i);
    }
    if (k < buffer.size()) {
        std::nth_element(buffer.begin(),
                         buffer.begin() + static_cast<std::ptrdiff_t>(k),
                         buffer.end());
    }
}

inline void find_k_nearest_4(const std::vector<double>& X_flat,
                             std::size_t num_samples,
                             std::size_t num_features,
                             const double* q0,
                             const double* q1,
                             const double* q2,
                             const double* q3,
                             std::size_t k,
                             std::vector<std::pair<double, std::size_t>>& tk0,
                             std::vector<std::pair<double, std::size_t>>& tk1,
                             std::vector<std::pair<double, std::size_t>>& tk2,
                             std::vector<std::pair<double, std::size_t>>& tk3) {
    tk0.clear();
    tk1.clear();
    tk2.clear();
    tk3.clear();
    for (std::size_t i = 0; i < num_samples; ++i) {
        const double* tr = X_flat.data() + i * num_features;
        double d0 = 0.0;
        double d1 = 0.0;
        double d2 = 0.0;
        double d3 = 0.0;
        for (std::size_t j = 0; j < num_features; ++j) {
            const double tv = tr[j];
            const double diff0 = tv - q0[j];
            const double diff1 = tv - q1[j];
            const double diff2 = tv - q2[j];
            const double diff3 = tv - q3[j];
            d0 += diff0 * diff0;
            d1 += diff1 * diff1;
            d2 += diff2 * diff2;
            d3 += diff3 * diff3;
        }
        update_top_k(tk0, k, d0, i);
        update_top_k(tk1, k, d1, i);
        update_top_k(tk2, k, d2, i);
        update_top_k(tk3, k, d3, i);
    }
}

// Zero-allocation majority vote with deterministic smallest-label tie-breaking
inline double majority_vote(const std::vector<std::pair<double, std::size_t>>& dist_idx,
                            std::size_t k,
                            const std::vector<double>& y_train,
                            std::vector<double>& label_scratch) {
    label_scratch.resize(k);
    for (std::size_t i = 0; i < k; ++i) {
        label_scratch[i] = y_train[dist_idx[i].second];
    }
    std::sort(label_scratch.begin(), label_scratch.end());

    double best_label = label_scratch[0];
    std::size_t best_count = 1;
    std::size_t run_count = 1;
    for (std::size_t i = 1; i < k; ++i) {
        if (label_scratch[i] == label_scratch[i - 1]) {
            ++run_count;
        } else {
            if (run_count > best_count) {
                best_count = run_count;
                best_label = label_scratch[i - 1];
            }
            run_count = 1;
        }
    }
    if (run_count > best_count) {
        best_label = label_scratch[k - 1];
    }
    return best_label;
}

inline double mean_target(const std::vector<std::pair<double, std::size_t>>& dist_idx,
                          std::size_t k,
                          const std::vector<double>& y_train) {
    double sum = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
        sum += y_train[dist_idx[i].second];
    }
    return sum / static_cast<double>(k);
}

} // namespace detail

class KNNClassifier {
public:
    explicit KNNClassifier(std::size_t k = 3) : k_(k) {
        if (k_ == 0) {
            throw std::invalid_argument("k must be greater than zero");
        }
    }

    void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y) {
        detail::validate_knn_fit(k_, X, y);
        num_samples_ = X.size();
        num_features_ = X[0].size();
        X_train_flat_ = detail::flatten_rows(X, num_features_);
        y_train_ = y;
        fitted_ = true;
    }

    double predict(const std::vector<double>& x) const {
        ensure_fitted();
        if (x.size() != num_features_) {
            throw std::invalid_argument("input feature dimension does not match fitted model");
        }

        std::vector<std::pair<double, std::size_t>> buffer;
        buffer.reserve(k_ <= detail::kSmallKThreshold && k_ < num_samples_ ? k_ : num_samples_);
        detail::find_k_nearest_single(
            X_train_flat_, num_samples_, num_features_, x.data(), k_, buffer);
        std::vector<double> label_scratch;
        label_scratch.reserve(k_);
        return detail::majority_vote(buffer, k_, y_train_, label_scratch);
    }

    std::vector<double> predict(const std::vector<std::vector<double>>& X) const {
        ensure_fitted();
        for (const auto& row : X) {
            if (row.size() != num_features_) {
                throw std::invalid_argument("input feature dimension does not match fitted model");
            }
        }

        std::vector<double> preds;
        preds.reserve(X.size());
        std::vector<double> label_scratch;
        label_scratch.reserve(k_);

        if (k_ <= detail::kSmallKThreshold && k_ < num_samples_) {
            std::vector<std::pair<double, std::size_t>> tk0, tk1, tk2, tk3;
            tk0.reserve(k_);
            tk1.reserve(k_);
            tk2.reserve(k_);
            tk3.reserve(k_);

            std::size_t q = 0;
            for (; q + 4 <= X.size(); q += 4) {
                detail::find_k_nearest_4(X_train_flat_,
                                         num_samples_,
                                         num_features_,
                                         X[q].data(),
                                         X[q + 1].data(),
                                         X[q + 2].data(),
                                         X[q + 3].data(),
                                         k_,
                                         tk0,
                                         tk1,
                                         tk2,
                                         tk3);
                preds.push_back(detail::majority_vote(tk0, k_, y_train_, label_scratch));
                preds.push_back(detail::majority_vote(tk1, k_, y_train_, label_scratch));
                preds.push_back(detail::majority_vote(tk2, k_, y_train_, label_scratch));
                preds.push_back(detail::majority_vote(tk3, k_, y_train_, label_scratch));
            }
            for (; q < X.size(); ++q) {
                detail::find_k_nearest_single(
                    X_train_flat_, num_samples_, num_features_, X[q].data(), k_, tk0);
                preds.push_back(detail::majority_vote(tk0, k_, y_train_, label_scratch));
            }
            return preds;
        }

        std::vector<std::pair<double, std::size_t>> buffer;
        buffer.reserve(num_samples_);
        for (const auto& row : X) {
            detail::find_k_nearest_single(
                X_train_flat_, num_samples_, num_features_, row.data(), k_, buffer);
            preds.push_back(detail::majority_vote(buffer, k_, y_train_, label_scratch));
        }
        return preds;
    }

private:
    void ensure_fitted() const {
        if (!fitted_) {
            throw std::logic_error("KNNClassifier model has not been fitted");
        }
    }

    std::size_t k_;
    std::size_t num_samples_ = 0;
    std::size_t num_features_ = 0;
    std::vector<double> X_train_flat_;
    std::vector<double> y_train_;
    bool fitted_ = false;
};

class KNNRegressor {
public:
    explicit KNNRegressor(std::size_t k = 3) : k_(k) {
        if (k_ == 0) {
            throw std::invalid_argument("k must be greater than zero");
        }
    }

    void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y) {
        detail::validate_knn_fit(k_, X, y);
        num_samples_ = X.size();
        num_features_ = X[0].size();
        X_train_flat_ = detail::flatten_rows(X, num_features_);
        y_train_ = y;
        fitted_ = true;
    }

    double predict(const std::vector<double>& x) const {
        ensure_fitted();
        if (x.size() != num_features_) {
            throw std::invalid_argument("input feature dimension does not match fitted model");
        }

        std::vector<std::pair<double, std::size_t>> buffer;
        buffer.reserve(k_ <= detail::kSmallKThreshold && k_ < num_samples_ ? k_ : num_samples_);
        detail::find_k_nearest_single(
            X_train_flat_, num_samples_, num_features_, x.data(), k_, buffer);
        return detail::mean_target(buffer, k_, y_train_);
    }

    std::vector<double> predict(const std::vector<std::vector<double>>& X) const {
        ensure_fitted();
        for (const auto& row : X) {
            if (row.size() != num_features_) {
                throw std::invalid_argument("input feature dimension does not match fitted model");
            }
        }

        std::vector<double> preds;
        preds.reserve(X.size());

        if (k_ <= detail::kSmallKThreshold && k_ < num_samples_) {
            std::vector<std::pair<double, std::size_t>> tk0, tk1, tk2, tk3;
            tk0.reserve(k_);
            tk1.reserve(k_);
            tk2.reserve(k_);
            tk3.reserve(k_);

            std::size_t q = 0;
            for (; q + 4 <= X.size(); q += 4) {
                detail::find_k_nearest_4(X_train_flat_,
                                         num_samples_,
                                         num_features_,
                                         X[q].data(),
                                         X[q + 1].data(),
                                         X[q + 2].data(),
                                         X[q + 3].data(),
                                         k_,
                                         tk0,
                                         tk1,
                                         tk2,
                                         tk3);
                preds.push_back(detail::mean_target(tk0, k_, y_train_));
                preds.push_back(detail::mean_target(tk1, k_, y_train_));
                preds.push_back(detail::mean_target(tk2, k_, y_train_));
                preds.push_back(detail::mean_target(tk3, k_, y_train_));
            }
            for (; q < X.size(); ++q) {
                detail::find_k_nearest_single(
                    X_train_flat_, num_samples_, num_features_, X[q].data(), k_, tk0);
                preds.push_back(detail::mean_target(tk0, k_, y_train_));
            }
            return preds;
        }

        std::vector<std::pair<double, std::size_t>> buffer;
        buffer.reserve(num_samples_);
        for (const auto& row : X) {
            detail::find_k_nearest_single(
                X_train_flat_, num_samples_, num_features_, row.data(), k_, buffer);
            preds.push_back(detail::mean_target(buffer, k_, y_train_));
        }
        return preds;
    }

private:
    void ensure_fitted() const {
        if (!fitted_) {
            throw std::logic_error("KNNRegressor model has not been fitted");
        }
    }

    std::size_t k_;
    std::size_t num_samples_ = 0;
    std::size_t num_features_ = 0;
    std::vector<double> X_train_flat_;
    std::vector<double> y_train_;
    bool fitted_ = false;
};

} // namespace ml

#endif // ML_KNN_HPP
