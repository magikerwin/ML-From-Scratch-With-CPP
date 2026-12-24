#ifndef ML_DECISION_TREE_HPP
#define ML_DECISION_TREE_HPP

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace ml {

namespace detail {

inline void validate_tree_fit(const std::vector<std::vector<double>>& X,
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
}

inline std::vector<std::size_t> select_features(std::size_t num_features,
                                                std::size_t max_features,
                                                std::mt19937& rng) {
    std::vector<std::size_t> features(num_features);
    std::iota(features.begin(), features.end(), 0);
    if (max_features > 0 && max_features < num_features) {
        std::shuffle(features.begin(), features.end(), rng);
        features.resize(max_features);
    }
    return features;
}

inline double split_threshold(double left_val, double right_val) {
    const double mid = 0.5 * (left_val + right_val);
    return (mid > left_val && mid <= right_val) ? mid : right_val;
}

} // namespace detail

class DecisionTreeClassifier {
public:
    explicit DecisionTreeClassifier(std::size_t max_depth = 3,
                                    std::size_t min_size = 1,
                                    std::size_t max_features = 0,
                                    unsigned int seed = 42)
        : max_depth_(max_depth),
          min_size_(min_size),
          max_features_(max_features),
          seed_(seed) {
        if (max_depth_ == 0) {
            throw std::invalid_argument("max_depth must be greater than zero");
        }
        if (min_size_ == 0) {
            throw std::invalid_argument("min_size must be greater than zero");
        }
    }

    void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y) {
        detail::validate_tree_fit(X, y);
        num_features_ = X[0].size();
        std::vector<std::size_t> all_indices(X.size());
        std::iota(all_indices.begin(), all_indices.end(), 0);
        std::mt19937 rng(seed_);
        root_ = build_node(X, y, all_indices, 1, rng);
    }

    double predict(const std::vector<double>& x) const {
        if (!root_) {
            throw std::logic_error("DecisionTreeClassifier model has not been fitted");
        }
        if (x.size() != num_features_) {
            throw std::invalid_argument("input feature dimension does not match fitted model");
        }
        const Node* curr = root_.get();
        while (!curr->is_leaf) {
            curr = (x[curr->feature_idx] < curr->threshold) ? curr->left.get() : curr->right.get();
        }
        return curr->label;
    }

    std::vector<double> predict(const std::vector<std::vector<double>>& X) const {
        if (!root_) {
            throw std::logic_error("DecisionTreeClassifier model has not been fitted");
        }
        std::vector<double> preds;
        preds.reserve(X.size());
        for (const auto& row : X) {
            preds.push_back(predict(row));
        }
        return preds;
    }

    void print(std::ostream& os = std::cout) const {
        print_node(root_.get(), 0, os);
    }

private:
    struct Node {
        std::size_t feature_idx = 0;
        double threshold = 0.0;
        double gini = 0.0;
        bool is_leaf = false;
        double label = 0.0;
        std::unique_ptr<Node> left;
        std::unique_ptr<Node> right;
    };

    static std::unique_ptr<Node> make_leaf(const std::vector<double>& y,
                                           const std::vector<std::size_t>& indices) {
        auto node = std::make_unique<Node>();
        node->is_leaf = true;
        node->label = majority_label(y, indices);
        return node;
    }

    static double majority_label(const std::vector<double>& y,
                                 const std::vector<std::size_t>& indices) {
        if (indices.empty()) {
            return 0.0;
        }
        // std::map ensures deterministic tie-breaking by smallest label value
        std::map<double, std::size_t> counts;
        for (std::size_t idx : indices) {
            ++counts[y[idx]];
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

    std::unique_ptr<Node> build_node(const std::vector<std::vector<double>>& X,
                                     const std::vector<double>& y,
                                     const std::vector<std::size_t>& indices,
                                     std::size_t depth,
                                     std::mt19937& rng) const {
        if (indices.size() <= min_size_ || depth > max_depth_) {
            return make_leaf(y, indices);
        }

        std::map<double, std::size_t> class_to_id;
        std::vector<std::size_t> total_counts;
        for (std::size_t idx : indices) {
            auto it = class_to_id.find(y[idx]);
            if (it == class_to_id.end()) {
                const std::size_t id = total_counts.size();
                class_to_id.emplace(y[idx], id);
                total_counts.push_back(1);
            } else {
                ++total_counts[it->second];
            }
        }
        if (total_counts.size() <= 1) {
            return make_leaf(y, indices);
        }

        const std::size_t n = indices.size();
        const auto n_d = static_cast<double>(n);
        const std::size_t num_classes = total_counts.size();

        double total_sq = 0.0;
        for (std::size_t c : total_counts) {
            const auto cd = static_cast<double>(c);
            total_sq += cd * cd;
        }

        const auto features = detail::select_features(num_features_, max_features_, rng);
        double best_gini = std::numeric_limits<double>::max();
        std::size_t best_feature = 0;
        double best_threshold = 0.0;
        bool found_split = false;

        std::vector<std::size_t> sorted = indices;
        std::vector<std::size_t> left_counts(num_classes, 0);
        std::vector<std::size_t> right_counts(num_classes, 0);

        for (std::size_t f : features) {
            std::sort(sorted.begin(), sorted.end(), [&](std::size_t a, std::size_t b) {
                return X[a][f] < X[b][f];
            });
            std::fill(left_counts.begin(), left_counts.end(), 0);
            right_counts = total_counts;
            double left_sq = 0.0;
            double right_sq = total_sq;

            for (std::size_t pos = 0; pos + 1 < n; ++pos) {
                const std::size_t cid = class_to_id[y[sorted[pos]]];
                left_sq += 2.0 * static_cast<double>(left_counts[cid]) + 1.0;
                ++left_counts[cid];
                right_sq -= 2.0 * static_cast<double>(right_counts[cid]) - 1.0;
                --right_counts[cid];

                const double v_left = X[sorted[pos]][f];
                const double v_right = X[sorted[pos + 1]][f];
                if (v_left == v_right) {
                    continue;
                }

                const auto left_n = static_cast<double>(pos + 1);
                const auto right_n = static_cast<double>(n - pos - 1);
                const double left_gini = 1.0 - left_sq / (left_n * left_n);
                const double right_gini = 1.0 - right_sq / (right_n * right_n);
                const double weighted_gini = (left_n * left_gini + right_n * right_gini) / n_d;

                if (weighted_gini < best_gini) {
                    best_gini = weighted_gini;
                    best_feature = f;
                    best_threshold = detail::split_threshold(v_left, v_right);
                    found_split = true;
                }
            }
        }

        if (!found_split) {
            return make_leaf(y, indices);
        }

        std::vector<std::size_t> best_left;
        std::vector<std::size_t> best_right;
        best_left.reserve(n);
        best_right.reserve(n);
        for (std::size_t idx : indices) {
            if (X[idx][best_feature] < best_threshold) {
                best_left.push_back(idx);
            } else {
                best_right.push_back(idx);
            }
        }
        if (best_left.empty() || best_right.empty()) {
            return make_leaf(y, indices);
        }

        auto node = std::make_unique<Node>();
        node->feature_idx = best_feature;
        node->threshold = best_threshold;
        node->gini = best_gini;
        if (depth >= max_depth_) {
            node->left = make_leaf(y, best_left);
            node->right = make_leaf(y, best_right);
        } else {
            node->left = build_node(X, y, best_left, depth + 1, rng);
            node->right = build_node(X, y, best_right, depth + 1, rng);
        }
        return node;
    }

    static void print_node(const Node* node, std::size_t depth, std::ostream& os) {
        if (node == nullptr) {
            return;
        }
        if (node->is_leaf) {
            os << "depth: " << depth << ", label: " << node->label << '\n';
        } else {
            os << "depth: " << depth << ", featureIdx: " << node->feature_idx
               << ", threshold: " << node->threshold << '\n';
        }
        print_node(node->left.get(), depth + 1, os);
        print_node(node->right.get(), depth + 1, os);
    }

    std::size_t max_depth_;
    std::size_t min_size_;
    std::size_t max_features_;
    unsigned int seed_;
    std::size_t num_features_ = 0;
    std::unique_ptr<Node> root_;
};

class DecisionTreeRegressor {
public:
    explicit DecisionTreeRegressor(std::size_t max_depth = 5,
                                   std::size_t min_size = 2,
                                   std::size_t max_features = 0,
                                   unsigned int seed = 42)
        : max_depth_(max_depth),
          min_size_(min_size),
          max_features_(max_features),
          seed_(seed) {
        if (max_depth_ == 0) {
            throw std::invalid_argument("max_depth must be greater than zero");
        }
        if (min_size_ == 0) {
            throw std::invalid_argument("min_size must be greater than zero");
        }
    }

    void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y) {
        detail::validate_tree_fit(X, y);
        num_features_ = X[0].size();
        std::vector<std::size_t> all_indices(X.size());
        std::iota(all_indices.begin(), all_indices.end(), 0);
        std::mt19937 rng(seed_);
        root_ = build_node(X, y, all_indices, 1, rng);
    }

    double predict(const std::vector<double>& x) const {
        if (!root_) {
            throw std::logic_error("DecisionTreeRegressor model has not been fitted");
        }
        if (x.size() != num_features_) {
            throw std::invalid_argument("input feature dimension does not match fitted model");
        }
        const Node* curr = root_.get();
        while (!curr->is_leaf) {
            curr = (x[curr->feature_idx] < curr->threshold) ? curr->left.get() : curr->right.get();
        }
        return curr->value;
    }

    std::vector<double> predict(const std::vector<std::vector<double>>& X) const {
        if (!root_) {
            throw std::logic_error("DecisionTreeRegressor model has not been fitted");
        }
        std::vector<double> preds;
        preds.reserve(X.size());
        for (const auto& row : X) {
            preds.push_back(predict(row));
        }
        return preds;
    }

    void print(std::ostream& os = std::cout) const {
        print_node(root_.get(), 0, os);
    }

private:
    struct Node {
        std::size_t feature_idx = 0;
        double threshold = 0.0;
        double sse = 0.0;
        bool is_leaf = false;
        double value = 0.0;
        std::unique_ptr<Node> left;
        std::unique_ptr<Node> right;
    };

    static double mean_value(const std::vector<double>& y,
                             const std::vector<std::size_t>& indices) {
        if (indices.empty()) {
            return 0.0;
        }
        double sum = 0.0;
        for (std::size_t idx : indices) {
            sum += y[idx];
        }
        return sum / static_cast<double>(indices.size());
    }

    static std::unique_ptr<Node> make_leaf(const std::vector<double>& y,
                                           const std::vector<std::size_t>& indices) {
        auto node = std::make_unique<Node>();
        node->is_leaf = true;
        node->value = mean_value(y, indices);
        return node;
    }

    std::unique_ptr<Node> build_node(const std::vector<std::vector<double>>& X,
                                     const std::vector<double>& y,
                                     const std::vector<std::size_t>& indices,
                                     std::size_t depth,
                                     std::mt19937& rng) const {
        if (indices.size() <= min_size_ || depth > max_depth_) {
            return make_leaf(y, indices);
        }

        const std::size_t n = indices.size();
        const double node_mean = mean_value(y, indices);
        // Shift targets by node mean to prevent catastrophic cancellation in SSE updates
        double total_sum = 0.0;
        double total_sum2 = 0.0;
        for (std::size_t idx : indices) {
            const double d = y[idx] - node_mean;
            total_sum += d;
            total_sum2 += d * d;
        }
        if (total_sum2 <= 1e-15) {
            return make_leaf(y, indices);
        }

        const auto features = detail::select_features(num_features_, max_features_, rng);
        double best_sse = total_sum2;
        std::size_t best_feature = 0;
        double best_threshold = 0.0;
        bool found_split = false;

        std::vector<std::size_t> sorted = indices;
        for (std::size_t f : features) {
            std::sort(sorted.begin(), sorted.end(), [&](std::size_t a, std::size_t b) {
                return X[a][f] < X[b][f];
            });
            double left_sum = 0.0;
            double left_sum2 = 0.0;
            double right_sum = total_sum;
            double right_sum2 = total_sum2;

            for (std::size_t pos = 0; pos + 1 < n; ++pos) {
                const double d = y[sorted[pos]] - node_mean;
                left_sum += d;
                left_sum2 += d * d;
                right_sum -= d;
                right_sum2 -= d * d;

                const double v_left = X[sorted[pos]][f];
                const double v_right = X[sorted[pos + 1]][f];
                if (v_left == v_right) {
                    continue;
                }

                const auto left_n = static_cast<double>(pos + 1);
                const auto right_n = static_cast<double>(n - pos - 1);
                const double left_sse = std::max(0.0, left_sum2 - (left_sum * left_sum) / left_n);
                const double right_sse =
                    std::max(0.0, right_sum2 - (right_sum * right_sum) / right_n);
                const double split_sse = left_sse + right_sse;

                if (split_sse + 1e-15 < best_sse) {
                    best_sse = split_sse;
                    best_feature = f;
                    best_threshold = detail::split_threshold(v_left, v_right);
                    found_split = true;
                }
            }
        }

        if (!found_split) {
            return make_leaf(y, indices);
        }

        std::vector<std::size_t> best_left;
        std::vector<std::size_t> best_right;
        best_left.reserve(n);
        best_right.reserve(n);
        for (std::size_t idx : indices) {
            if (X[idx][best_feature] < best_threshold) {
                best_left.push_back(idx);
            } else {
                best_right.push_back(idx);
            }
        }
        if (best_left.empty() || best_right.empty()) {
            return make_leaf(y, indices);
        }

        auto node = std::make_unique<Node>();
        node->feature_idx = best_feature;
        node->threshold = best_threshold;
        node->sse = best_sse;
        if (depth >= max_depth_) {
            node->left = make_leaf(y, best_left);
            node->right = make_leaf(y, best_right);
        } else {
            node->left = build_node(X, y, best_left, depth + 1, rng);
            node->right = build_node(X, y, best_right, depth + 1, rng);
        }
        return node;
    }

    static void print_node(const Node* node, std::size_t depth, std::ostream& os) {
        if (node == nullptr) {
            return;
        }
        if (node->is_leaf) {
            os << "depth: " << depth << ", value: " << node->value << '\n';
        } else {
            os << "depth: " << depth << ", featureIdx: " << node->feature_idx
               << ", threshold: " << node->threshold << '\n';
        }
        print_node(node->left.get(), depth + 1, os);
        print_node(node->right.get(), depth + 1, os);
    }

    std::size_t max_depth_;
    std::size_t min_size_;
    std::size_t max_features_;
    unsigned int seed_;
    std::size_t num_features_ = 0;
    std::unique_ptr<Node> root_;
};

} // namespace ml

#endif // ML_DECISION_TREE_HPP
