#ifndef ML_OPTIMIZER_HPP
#define ML_OPTIMIZER_HPP

#include "ml/optimizers.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace ml {

class SGDOptimizer {
public:
    explicit SGDOptimizer(double learning_rate = 0.01, double momentum = 0.9)
        : learning_rate_(learning_rate), momentum_(momentum) {
        if (learning_rate_ <= 0.0) {
            throw std::invalid_argument("learning_rate must be positive");
        }
        if (momentum_ < 0.0 || momentum_ >= 1.0) {
            throw std::invalid_argument("momentum must be in [0.0, 1.0)");
        }
    }

    void update(std::size_t t, double& weight, double grad) {
        if (t == 0) {
            throw std::invalid_argument("time step t must be >= 1");
        }
        moving_avg_ = momentum_ * moving_avg_ + (1.0 - momentum_) * grad;
        const double bias_correction = 1.0 - std::pow(momentum_, static_cast<double>(t));
        const double corrected = moving_avg_ / bias_correction;
        weight -= learning_rate_ * corrected;
    }

private:
    double learning_rate_;
    double momentum_;
    double moving_avg_ = 0.0;
};

class AdamOptimizer {
public:
    explicit AdamOptimizer(double learning_rate = 0.01,
                           double beta1 = 0.9,
                           double beta2 = 0.999,
                           double epsilon = 1e-8)
        : learning_rate_(learning_rate),
          beta1_(beta1),
          beta2_(beta2),
          epsilon_(epsilon) {
        if (learning_rate_ <= 0.0) {
            throw std::invalid_argument("learning_rate must be positive");
        }
        if (beta1_ < 0.0 || beta1_ >= 1.0) {
            throw std::invalid_argument("beta1 must be in [0.0, 1.0)");
        }
        if (beta2_ < 0.0 || beta2_ >= 1.0) {
            throw std::invalid_argument("beta2 must be in [0.0, 1.0)");
        }
        if (epsilon_ <= 0.0) {
            throw std::invalid_argument("epsilon must be positive");
        }
    }

    void update(std::size_t t, double& weight, double grad) {
        if (t == 0) {
            throw std::invalid_argument("time step t must be >= 1");
        }
        const auto step = static_cast<double>(t);
        m_ = beta1_ * m_ + (1.0 - beta1_) * grad;
        v_ = beta2_ * v_ + (1.0 - beta2_) * (grad * grad);

        const double m_hat = m_ / (1.0 - std::pow(beta1_, step));
        const double v_hat = v_ / (1.0 - std::pow(beta2_, step));
        weight -= learning_rate_ * m_hat / (std::sqrt(v_hat) + epsilon_);
    }

private:
    double learning_rate_;
    double beta1_;
    double beta2_;
    double epsilon_;
    double m_ = 0.0;
    double v_ = 0.0;
};

} // namespace ml

#endif // ML_OPTIMIZER_HPP
