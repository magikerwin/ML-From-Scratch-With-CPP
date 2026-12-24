#ifndef ML_OPTIMIZERS_HPP
#define ML_OPTIMIZERS_HPP

#include "ml/matrix.hpp"

#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

namespace ml {

class Optimizer {
public:
    virtual ~Optimizer() = default;

    virtual void step(std::vector<double>& params, const std::vector<double>& grads) = 0;

    virtual void step(Matrix& params, const Matrix& grads) {
        if (params.rows() != grads.rows() || params.cols() != grads.cols()) {
            throw std::invalid_argument("Optimizer::step matrix shape mismatch");
        }
        step(params.data(), grads.data());
    }

    virtual void reset() = 0;
    virtual std::unique_ptr<Optimizer> clone() const = 0;
};

class SGD : public Optimizer {
public:
    explicit SGD(double learning_rate = 0.01, double momentum = 0.0, double weight_decay = 0.0)
        : lr_(learning_rate), momentum_(momentum), weight_decay_(weight_decay) {
        if (lr_ <= 0.0) {
            throw std::invalid_argument("learning_rate must be positive");
        }
        if (momentum_ < 0.0 || momentum_ >= 1.0) {
            throw std::invalid_argument("momentum must be in [0.0, 1.0)");
        }
        if (weight_decay_ < 0.0) {
            throw std::invalid_argument("weight_decay must be non-negative");
        }
    }

    using Optimizer::step;
    void step(std::vector<double>& params, const std::vector<double>& grads) override {
        if (params.size() != grads.size()) {
            throw std::invalid_argument("SGD::step params and grads size mismatch");
        }
        if (velocity_.size() != params.size()) {
            velocity_.assign(params.size(), 0.0);
        }
        for (std::size_t i = 0; i < params.size(); ++i) {
            const double g = grads[i] + weight_decay_ * params[i];
            if (momentum_ > 0.0) {
                velocity_[i] = momentum_ * velocity_[i] + g;
                params[i] -= lr_ * velocity_[i];
            } else {
                params[i] -= lr_ * g;
            }
        }
    }

    void reset() override { velocity_.clear(); }

    std::unique_ptr<Optimizer> clone() const override {
        return std::make_unique<SGD>(lr_, momentum_, weight_decay_);
    }

private:
    double lr_;
    double momentum_;
    double weight_decay_;
    std::vector<double> velocity_;
};

class RMSProp : public Optimizer {
public:
    explicit RMSProp(double learning_rate = 0.01, double alpha = 0.99, double epsilon = 1e-8)
        : lr_(learning_rate), alpha_(alpha), epsilon_(epsilon) {
        if (lr_ <= 0.0) {
            throw std::invalid_argument("learning_rate must be positive");
        }
        if (alpha_ < 0.0 || alpha_ >= 1.0) {
            throw std::invalid_argument("alpha must be in [0.0, 1.0)");
        }
        if (epsilon_ <= 0.0) {
            throw std::invalid_argument("epsilon must be positive");
        }
    }

    using Optimizer::step;
    void step(std::vector<double>& params, const std::vector<double>& grads) override {
        if (params.size() != grads.size()) {
            throw std::invalid_argument("RMSProp::step params and grads size mismatch");
        }
        if (sq_avg_.size() != params.size()) {
            sq_avg_.assign(params.size(), 0.0);
        }
        for (std::size_t i = 0; i < params.size(); ++i) {
            sq_avg_[i] = alpha_ * sq_avg_[i] + (1.0 - alpha_) * grads[i] * grads[i];
            params[i] -= lr_ * grads[i] / (std::sqrt(sq_avg_[i]) + epsilon_);
        }
    }

    void reset() override { sq_avg_.clear(); }

    std::unique_ptr<Optimizer> clone() const override {
        return std::make_unique<RMSProp>(lr_, alpha_, epsilon_);
    }

private:
    double lr_;
    double alpha_;
    double epsilon_;
    std::vector<double> sq_avg_;
};

class Adam : public Optimizer {
public:
    explicit Adam(double learning_rate = 0.01,
                  double beta1 = 0.9,
                  double beta2 = 0.999,
                  double epsilon = 1e-8)
        : lr_(learning_rate), beta1_(beta1), beta2_(beta2), epsilon_(epsilon) {
        if (lr_ <= 0.0) {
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

    using Optimizer::step;
    void step(std::vector<double>& params, const std::vector<double>& grads) override {
        if (params.size() != grads.size()) {
            throw std::invalid_argument("Adam::step params and grads size mismatch");
        }
        if (m_.size() != params.size()) {
            m_.assign(params.size(), 0.0);
            v_.assign(params.size(), 0.0);
            t_ = 0;
        }
        ++t_;
        const double bc1 = 1.0 - std::pow(beta1_, static_cast<double>(t_));
        const double bc2 = 1.0 - std::pow(beta2_, static_cast<double>(t_));
        for (std::size_t i = 0; i < params.size(); ++i) {
            m_[i] = beta1_ * m_[i] + (1.0 - beta1_) * grads[i];
            v_[i] = beta2_ * v_[i] + (1.0 - beta2_) * grads[i] * grads[i];
            const double m_hat = m_[i] / bc1;
            const double v_hat = v_[i] / bc2;
            params[i] -= lr_ * m_hat / (std::sqrt(v_hat) + epsilon_);
        }
    }

    void reset() override {
        m_.clear();
        v_.clear();
        t_ = 0;
    }

    std::unique_ptr<Optimizer> clone() const override {
        return std::make_unique<Adam>(lr_, beta1_, beta2_, epsilon_);
    }

private:
    double lr_;
    double beta1_;
    double beta2_;
    double epsilon_;
    std::vector<double> m_;
    std::vector<double> v_;
    std::size_t t_ = 0;
};

class AdamW : public Optimizer {
public:
    explicit AdamW(double learning_rate = 0.01,
                   double beta1 = 0.9,
                   double beta2 = 0.999,
                   double epsilon = 1e-8,
                   double weight_decay = 0.01)
        : lr_(learning_rate),
          beta1_(beta1),
          beta2_(beta2),
          epsilon_(epsilon),
          weight_decay_(weight_decay) {
        if (lr_ <= 0.0) {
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
        if (weight_decay_ < 0.0) {
            throw std::invalid_argument("weight_decay must be non-negative");
        }
    }

    using Optimizer::step;
    void step(std::vector<double>& params, const std::vector<double>& grads) override {
        if (params.size() != grads.size()) {
            throw std::invalid_argument("AdamW::step params and grads size mismatch");
        }
        if (m_.size() != params.size()) {
            m_.assign(params.size(), 0.0);
            v_.assign(params.size(), 0.0);
            t_ = 0;
        }
        ++t_;
        const double decay = 1.0 - lr_ * weight_decay_;
        const double bc1 = 1.0 - std::pow(beta1_, static_cast<double>(t_));
        const double bc2 = 1.0 - std::pow(beta2_, static_cast<double>(t_));
        for (std::size_t i = 0; i < params.size(); ++i) {
            // Decoupled weight decay applied before the Adam update
            params[i] *= decay;
            m_[i] = beta1_ * m_[i] + (1.0 - beta1_) * grads[i];
            v_[i] = beta2_ * v_[i] + (1.0 - beta2_) * grads[i] * grads[i];
            const double m_hat = m_[i] / bc1;
            const double v_hat = v_[i] / bc2;
            params[i] -= lr_ * m_hat / (std::sqrt(v_hat) + epsilon_);
        }
    }

    void reset() override {
        m_.clear();
        v_.clear();
        t_ = 0;
    }

    std::unique_ptr<Optimizer> clone() const override {
        return std::make_unique<AdamW>(lr_, beta1_, beta2_, epsilon_, weight_decay_);
    }

private:
    double lr_;
    double beta1_;
    double beta2_;
    double epsilon_;
    double weight_decay_;
    std::vector<double> m_;
    std::vector<double> v_;
    std::size_t t_ = 0;
};

} // namespace ml

#endif // ML_OPTIMIZERS_HPP
