#ifndef ML_DECISION_TREE_HPP
#define ML_DECISION_TREE_HPP

#include <cstddef>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <vector>

namespace ml {

class DecisionTreeClassifier {
public:
    explicit DecisionTreeClassifier(std::size_t max_depth = 3, std::size_t min_size = 1)
        : max_depth_(max_depth), min_size_(min_size) {
        if (max_depth_ == 0) {
            throw std::invalid_argument("max_depth must be greater than zero");
        }
        if (min_size_ == 0) {
            throw std::invalid_argument("min_size must be greater than zero");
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

        num_features_ = num_features;
        std::vector<std::size_t> all_indices(X.size());
        for (std::size_t i = 0; i < X.size(); ++i) {
            all_indices[i] = i;
        }

        root_ = build_node(X, y, all_indices, 1);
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

    static double gini_index(const std::vector<double>& y,
                             const std::vector<std::size_t>& left_idx,
                             const std::vector<std::size_t>& right_idx,
                             const std::vector<double>& classes) {
        const auto total = static_cast<double>(left_idx.size() + right_idx.size());
        if (total == 0.0) {
            return 0.0;
        }

        auto group_score = [&](const std::vector<std::size_t>& group) {
            if (group.empty()) {
                return 0.0;
            }
            const auto size = static_cast<double>(group.size());
            double score = 1.0;
            for (double cls : classes) {
                std::size_t count = 0;
                for (std::size_t idx : group) {
                    if (y[idx] == cls) {
                        ++count;
                    }
                }
                const double p = static_cast<double>(count) / size;
                score -= p * p;
            }
            return (size / total) * score;
        };

        return group_score(left_idx) + group_score(right_idx);
    }

    std::unique_ptr<Node> build_node(const std::vector<std::vector<double>>& X,
                                     const std::vector<double>& y,
                                     const std::vector<std::size_t>& indices,
                                     std::size_t depth) const {
        if (indices.size() <= min_size_ || depth > max_depth_) {
            return make_leaf(y, indices);
        }

        std::set<double> unique_classes;
        for (std::size_t idx : indices) {
            unique_classes.insert(y[idx]);
        }
        if (unique_classes.size() <= 1) {
            return make_leaf(y, indices);
        }
        const std::vector<double> classes(unique_classes.begin(), unique_classes.end());

        double best_gini = std::numeric_limits<double>::max();
        std::size_t best_feature = 0;
        double best_threshold = 0.0;
        std::vector<std::size_t> best_left;
        std::vector<std::size_t> best_right;

        std::vector<std::size_t> left;
        std::vector<std::size_t> right;
        left.reserve(indices.size());
        right.reserve(indices.size());

        for (std::size_t f = 0; f < num_features_; ++f) {
            for (std::size_t candidate_idx : indices) {
                const double threshold = X[candidate_idx][f];
                left.clear();
                right.clear();
                for (std::size_t idx : indices) {
                    if (X[idx][f] < threshold) {
                        left.push_back(idx);
                    } else {
                        right.push_back(idx);
                    }
                }
                const double gini = gini_index(y, left, right, classes);
                if (gini < best_gini) {
                    best_gini = gini;
                    best_feature = f;
                    best_threshold = threshold;
                    best_left = left;
                    best_right = right;
                }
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
            node->left = build_node(X, y, best_left, depth + 1);
            node->right = build_node(X, y, best_right, depth + 1);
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
    std::size_t num_features_ = 0;
    std::unique_ptr<Node> root_;
};

} // namespace ml

#endif // ML_DECISION_TREE_HPP
