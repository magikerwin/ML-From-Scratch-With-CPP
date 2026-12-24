#ifndef ML_SIMPLE_LINEAR_REGRESSION_HPP
#define ML_SIMPLE_LINEAR_REGRESSION_HPP

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace ml {

class SimpleLinearRegression {
public:
    void fit(const std::vector<double>& x, const std::vector<double>& y) {
        if (x.empty() || x.size() != y.size()) {
            throw std::invalid_argument("x and y must be non-empty and have the same size");
        }

        const double mean_x = mean(x);
        const double mean_y = mean(y);
        double var_x = 0.0;
        double cov_xy = 0.0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            const double dx = x[i] - mean_x;
            var_x += dx * dx;
            cov_xy += dx * (y[i] - mean_y);
        }
        if (var_x == 0.0) {
            throw std::invalid_argument("variance of x must be non-zero");
        }

        slope_ = cov_xy / var_x;
        intercept_ = mean_y - slope_ * mean_x;
        fitted_ = true;
    }

    double predict(double x) const {
        ensure_fitted();
        return intercept_ + slope_ * x;
    }

    std::vector<double> predict(const std::vector<double>& xs) const {
        ensure_fitted();
        std::vector<double> preds;
        preds.reserve(xs.size());
        for (double x : xs) {
            preds.push_back(intercept_ + slope_ * x);
        }
        return preds;
    }

    double intercept() const {
        ensure_fitted();
        return intercept_;
    }

    double slope() const {
        ensure_fitted();
        return slope_;
    }

    static double rmse(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
        if (y_true.empty() || y_true.size() != y_pred.size()) {
            throw std::invalid_argument("y_true and y_pred must be non-empty and have the same size");
        }
        double sum = 0.0;
        for (std::size_t i = 0; i < y_true.size(); ++i) {
            const double err = y_true[i] - y_pred[i];
            sum += err * err;
        }
        return std::sqrt(sum / static_cast<double>(y_true.size()));
    }

private:
    static double mean(const std::vector<double>& values) {
        double sum = 0.0;
        for (double v : values) {
            sum += v;
        }
        return sum / static_cast<double>(values.size());
    }

    void ensure_fitted() const {
        if (!fitted_) {
            throw std::logic_error("SimpleLinearRegression model has not been fitted");
        }
    }

    double intercept_ = 0.0;
    double slope_ = 0.0;
    bool fitted_ = false;
};

} // namespace ml

#endif // ML_SIMPLE_LINEAR_REGRESSION_HPP
