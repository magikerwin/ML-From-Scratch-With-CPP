#ifndef ML_COLLABORATIVE_FILTERING_HPP
#define ML_COLLABORATIVE_FILTERING_HPP

#include "ml/matrix.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ml {

struct Rating {
    std::size_t user = 0;
    std::size_t item = 0;
    double rating = 0.0;
};

class MatrixFactorization {
public:
    explicit MatrixFactorization(std::size_t num_factors = 8,
                                 double learning_rate = 0.02,
                                 double reg = 0.02,
                                 std::size_t epochs = 200,
                                 unsigned int seed = 42)
        : num_factors_(num_factors),
          learning_rate_(learning_rate),
          reg_(reg),
          epochs_(epochs),
          seed_(seed) {
        if (num_factors_ == 0) {
            throw std::invalid_argument("num_factors must be greater than zero");
        }
        if (learning_rate_ <= 0.0) {
            throw std::invalid_argument("learning_rate must be positive");
        }
        if (reg_ < 0.0) {
            throw std::invalid_argument("reg must be non-negative");
        }
        if (epochs_ == 0) {
            throw std::invalid_argument("epochs must be greater than zero");
        }
    }

    void fit(std::size_t num_users,
             std::size_t num_items,
             const std::vector<Rating>& ratings) {
        if (num_users == 0 || num_items == 0) {
            throw std::invalid_argument("num_users and num_items must be greater than zero");
        }
        if (ratings.empty()) {
            throw std::invalid_argument("ratings must not be empty");
        }
        double sum = 0.0;
        for (const auto& r : ratings) {
            if (r.user >= num_users || r.item >= num_items) {
                throw std::out_of_range("rating user or item index out of range");
            }
            sum += r.rating;
        }

        num_users_ = num_users;
        num_items_ = num_items;
        global_mean_ = sum / static_cast<double>(ratings.size());
        user_bias_.assign(num_users_, 0.0);
        item_bias_.assign(num_items_, 0.0);
        user_factors_ = Matrix(num_users_, num_factors_, 0.0);
        item_factors_ = Matrix(num_items_, num_factors_, 0.0);

        std::mt19937 gen(seed_);
        std::normal_distribution<double> init_dist(0.0, 0.1);
        for (double& v : user_factors_.data()) {
            v = init_dist(gen);
        }
        for (double& v : item_factors_.data()) {
            v = init_dist(gen);
        }

        std::vector<std::size_t> order(ratings.size());
        std::iota(order.begin(), order.end(), 0);

        for (std::size_t e = 0; e < epochs_; ++e) {
            std::shuffle(order.begin(), order.end(), gen);
            double total_sq_err = 0.0;
            for (std::size_t idx : order) {
                const auto& r = ratings[idx];
                const double pred = predict_raw(r.user, r.item);
                const double err = r.rating - pred;
                total_sq_err += err * err;

                user_bias_[r.user] += learning_rate_ * (err - reg_ * user_bias_[r.user]);
                item_bias_[r.item] += learning_rate_ * (err - reg_ * item_bias_[r.item]);

                double* p_row = user_factors_.row_ptr(r.user);
                double* q_row = item_factors_.row_ptr(r.item);
                for (std::size_t f = 0; f < num_factors_; ++f) {
                    const double p_old = p_row[f];
                    const double q_old = q_row[f];
                    p_row[f] += learning_rate_ * (err * q_old - reg_ * p_old);
                    q_row[f] += learning_rate_ * (err * p_old - reg_ * q_old);
                }
            }
            last_loss_ = total_sq_err / static_cast<double>(ratings.size());
        }
        fitted_ = true;
    }

    double predict(std::size_t user, std::size_t item) const {
        ensure_fitted();
        if (user >= num_users_ || item >= num_items_) {
            throw std::out_of_range("user or item index out of range");
        }
        return predict_raw(user, item);
    }

    double rmse(const std::vector<Rating>& ratings) const {
        ensure_fitted();
        if (ratings.empty()) {
            throw std::invalid_argument("ratings must not be empty");
        }
        double sum = 0.0;
        for (const auto& r : ratings) {
            const double err = r.rating - predict(r.user, r.item);
            sum += err * err;
        }
        return std::sqrt(sum / static_cast<double>(ratings.size()));
    }

    std::vector<std::size_t> recommend_top_k(
        std::size_t user,
        std::size_t k,
        const std::vector<std::size_t>& exclude_items = {}) const {
        ensure_fitted();
        if (user >= num_users_) {
            throw std::out_of_range("user index out of range");
        }
        std::unordered_set<std::size_t> excluded(exclude_items.begin(), exclude_items.end());
        std::vector<std::pair<double, std::size_t>> scored;
        scored.reserve(num_items_);
        for (std::size_t item = 0; item < num_items_; ++item) {
            if (excluded.count(item) == 0) {
                scored.emplace_back(predict_raw(user, item), item);
            }
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) {
                return a.first > b.first;
            }
            return a.second < b.second;
        });
        const std::size_t count = std::min(k, scored.size());
        std::vector<std::size_t> top_items;
        top_items.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            top_items.push_back(scored[i].second);
        }
        return top_items;
    }

    double last_loss() const {
        ensure_fitted();
        return last_loss_;
    }

private:
    double predict_raw(std::size_t user, std::size_t item) const {
        double dot = 0.0;
        const double* p_row = user_factors_.row_ptr(user);
        const double* q_row = item_factors_.row_ptr(item);
        for (std::size_t f = 0; f < num_factors_; ++f) {
            dot += p_row[f] * q_row[f];
        }
        return global_mean_ + user_bias_[user] + item_bias_[item] + dot;
    }

    void ensure_fitted() const {
        if (!fitted_) {
            throw std::logic_error("MatrixFactorization model has not been fitted");
        }
    }

    std::size_t num_factors_;
    double learning_rate_;
    double reg_;
    std::size_t epochs_;
    unsigned int seed_;
    std::size_t num_users_ = 0;
    std::size_t num_items_ = 0;
    double global_mean_ = 0.0;
    std::vector<double> user_bias_;
    std::vector<double> item_bias_;
    Matrix user_factors_;
    Matrix item_factors_;
    double last_loss_ = 0.0;
    bool fitted_ = false;
};

} // namespace ml

#endif // ML_COLLABORATIVE_FILTERING_HPP
