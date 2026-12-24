#ifndef ML_RANDOM_FOREST_HPP
#define ML_RANDOM_FOREST_HPP

#include "RegressionTrees/decision_tree.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <random>
#include <stdexcept>
#include <vector>

namespace ml {

class RandomForestClassifier {
public:
    explicit RandomForestClassifier(std::size_t n_estimators = 15,
                                    std::size_t max_depth = 6,
                                    std::size_t min_size = 2,
                                    std::size_t max_features = 0,
                                    unsigned int seed = 42)
        : n_estimators_(n_estimators),
          max_depth_(max_depth),
          min_size_(min_size),
          max_features_(max_features),
          seed_(seed) {
        if (n_estimators_ == 0) {
            throw std::invalid_argument("n_estimators must be greater than zero");
        }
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
        const std::size_t effective_max_features =
            (max_features_ == 0)
                ? std::max<std::size_t>(
                      1, static_cast<std::size_t>(std::floor(std::sqrt(static_cast<double>(num_features_)))))
                : std::min(max_features_, num_features_);

        trees_.clear();
        trees_.reserve(n_estimators_);

        std::mt19937 gen(seed_);
        std::uniform_int_distribution<std::size_t> sample_dist(0, X.size() - 1);
        std::vector<std::vector<double>> boot_X(X.size());
        std::vector<double> boot_y(y.size());

        for (std::size_t t = 0; t < n_estimators_; ++t) {
            for (std::size_t i = 0; i < X.size(); ++i) {
                const std::size_t idx = sample_dist(gen);
                boot_X[i] = X[idx];
                boot_y[i] = y[idx];
            }
            DecisionTreeClassifier tree(
                max_depth_, min_size_, effective_max_features, static_cast<unsigned int>(gen()));
            tree.fit(boot_X, boot_y);
            trees_.push_back(std::move(tree));
        }
    }

    double predict(const std::vector<double>& x) const {
        if (trees_.empty()) {
            throw std::logic_error("RandomForestClassifier model has not been fitted");
        }
        if (x.size() != num_features_) {
            throw std::invalid_argument("input feature dimension does not match fitted model");
        }
        // std::map gives deterministic tie-breaking by smallest label
        std::map<double, std::size_t> votes;
        for (const auto& tree : trees_) {
            ++votes[tree.predict(x)];
        }
        std::size_t best_count = 0;
        double best_label = 0.0;
        for (const auto& entry : votes) {
            if (entry.second > best_count) {
                best_count = entry.second;
                best_label = entry.first;
            }
        }
        return best_label;
    }

    std::vector<double> predict(const std::vector<std::vector<double>>& X) const {
        if (trees_.empty()) {
            throw std::logic_error("RandomForestClassifier model has not been fitted");
        }
        std::vector<double> preds;
        preds.reserve(X.size());
        for (const auto& row : X) {
            preds.push_back(predict(row));
        }
        return preds;
    }

    std::size_t size() const { return trees_.size(); }

private:
    std::size_t n_estimators_;
    std::size_t max_depth_;
    std::size_t min_size_;
    std::size_t max_features_;
    unsigned int seed_;
    std::size_t num_features_ = 0;
    std::vector<DecisionTreeClassifier> trees_;
};

class RandomForestRegressor {
public:
    explicit RandomForestRegressor(std::size_t n_estimators = 15,
                                   std::size_t max_depth = 6,
                                   std::size_t min_size = 2,
                                   std::size_t max_features = 0,
                                   unsigned int seed = 42)
        : n_estimators_(n_estimators),
          max_depth_(max_depth),
          min_size_(min_size),
          max_features_(max_features),
          seed_(seed) {
        if (n_estimators_ == 0) {
            throw std::invalid_argument("n_estimators must be greater than zero");
        }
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
        const std::size_t effective_max_features =
            (max_features_ == 0) ? std::max<std::size_t>(1, num_features_ / 3)
                                 : std::min(max_features_, num_features_);

        trees_.clear();
        trees_.reserve(n_estimators_);

        std::mt19937 gen(seed_);
        std::uniform_int_distribution<std::size_t> sample_dist(0, X.size() - 1);
        std::vector<std::vector<double>> boot_X(X.size());
        std::vector<double> boot_y(y.size());

        for (std::size_t t = 0; t < n_estimators_; ++t) {
            for (std::size_t i = 0; i < X.size(); ++i) {
                const std::size_t idx = sample_dist(gen);
                boot_X[i] = X[idx];
                boot_y[i] = y[idx];
            }
            DecisionTreeRegressor tree(
                max_depth_, min_size_, effective_max_features, static_cast<unsigned int>(gen()));
            tree.fit(boot_X, boot_y);
            trees_.push_back(std::move(tree));
        }
    }

    double predict(const std::vector<double>& x) const {
        if (trees_.empty()) {
            throw std::logic_error("RandomForestRegressor model has not been fitted");
        }
        if (x.size() != num_features_) {
            throw std::invalid_argument("input feature dimension does not match fitted model");
        }
        double sum = 0.0;
        for (const auto& tree : trees_) {
            sum += tree.predict(x);
        }
        return sum / static_cast<double>(trees_.size());
    }

    std::vector<double> predict(const std::vector<std::vector<double>>& X) const {
        if (trees_.empty()) {
            throw std::logic_error("RandomForestRegressor model has not been fitted");
        }
        std::vector<double> preds;
        preds.reserve(X.size());
        for (const auto& row : X) {
            preds.push_back(predict(row));
        }
        return preds;
    }

    std::size_t size() const { return trees_.size(); }

private:
    std::size_t n_estimators_;
    std::size_t max_depth_;
    std::size_t min_size_;
    std::size_t max_features_;
    unsigned int seed_;
    std::size_t num_features_ = 0;
    std::vector<DecisionTreeRegressor> trees_;
};

} // namespace ml

#endif // ML_RANDOM_FOREST_HPP
