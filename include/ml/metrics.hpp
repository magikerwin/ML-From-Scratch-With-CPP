#ifndef ML_METRICS_HPP
#define ML_METRICS_HPP

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace ml {
namespace metrics {

inline double mse(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
    if (y_true.empty() || y_true.size() != y_pred.size()) {
        throw std::invalid_argument("y_true and y_pred must be non-empty and have the same size");
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < y_true.size(); ++i) {
        const double err = y_true[i] - y_pred[i];
        sum += err * err;
    }
    return sum / static_cast<double>(y_true.size());
}

inline double rmse(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
    return std::sqrt(mse(y_true, y_pred));
}

inline double r2_score(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
    if (y_true.empty() || y_true.size() != y_pred.size()) {
        throw std::invalid_argument("y_true and y_pred must be non-empty and have the same size");
    }
    double mean_y = 0.0;
    for (double v : y_true) {
        mean_y += v;
    }
    mean_y /= static_cast<double>(y_true.size());

    double ss_res = 0.0;
    double ss_tot = 0.0;
    for (std::size_t i = 0; i < y_true.size(); ++i) {
        const double res = y_true[i] - y_pred[i];
        const double tot = y_true[i] - mean_y;
        ss_res += res * res;
        ss_tot += tot * tot;
    }
    if (ss_tot == 0.0) {
        return ss_res == 0.0 ? 1.0 : 0.0;
    }
    return 1.0 - ss_res / ss_tot;
}

template <typename T>
double accuracy(const std::vector<T>& y_true, const std::vector<T>& y_pred) {
    if (y_true.empty() || y_true.size() != y_pred.size()) {
        throw std::invalid_argument("y_true and y_pred must be non-empty and have the same size");
    }
    std::size_t correct = 0;
    for (std::size_t i = 0; i < y_true.size(); ++i) {
        if (y_true[i] == y_pred[i]) {
            ++correct;
        }
    }
    return static_cast<double>(correct) / static_cast<double>(y_true.size());
}

template <typename T>
double precision(const std::vector<T>& y_true,
                 const std::vector<T>& y_pred,
                 T pos_label = static_cast<T>(1)) {
    if (y_true.empty() || y_true.size() != y_pred.size()) {
        throw std::invalid_argument("y_true and y_pred must be non-empty and have the same size");
    }
    std::size_t tp = 0;
    std::size_t fp = 0;
    for (std::size_t i = 0; i < y_true.size(); ++i) {
        if (y_pred[i] == pos_label) {
            if (y_true[i] == pos_label) {
                ++tp;
            } else {
                ++fp;
            }
        }
    }
    if (tp + fp == 0) {
        return 0.0;
    }
    return static_cast<double>(tp) / static_cast<double>(tp + fp);
}

template <typename T>
double recall(const std::vector<T>& y_true,
              const std::vector<T>& y_pred,
              T pos_label = static_cast<T>(1)) {
    if (y_true.empty() || y_true.size() != y_pred.size()) {
        throw std::invalid_argument("y_true and y_pred must be non-empty and have the same size");
    }
    std::size_t tp = 0;
    std::size_t fn = 0;
    for (std::size_t i = 0; i < y_true.size(); ++i) {
        if (y_true[i] == pos_label) {
            if (y_pred[i] == pos_label) {
                ++tp;
            } else {
                ++fn;
            }
        }
    }
    if (tp + fn == 0) {
        return 0.0;
    }
    return static_cast<double>(tp) / static_cast<double>(tp + fn);
}

template <typename T>
double f1_score(const std::vector<T>& y_true,
                const std::vector<T>& y_pred,
                T pos_label = static_cast<T>(1)) {
    const double p = precision(y_true, y_pred, pos_label);
    const double r = recall(y_true, y_pred, pos_label);
    if (p + r == 0.0) {
        return 0.0;
    }
    return 2.0 * p * r / (p + r);
}

} // namespace metrics
} // namespace ml

#endif // ML_METRICS_HPP
