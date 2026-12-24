#include "Optimizer/optimizer.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace {

template <typename Opt>
double minimize_quadratic(Opt& opt, double target, double init) {
    double w = init;
    for (std::size_t t = 1; t <= 5000; ++t) {
        const double prev = w;
        const double grad = 2.0 * (w - target);
        opt.update(t, w, grad);
        if (std::fabs(w - prev) < 1e-7) {
            break;
        }
    }
    return w;
}

std::vector<double> minimize_2d(ml::Optimizer& opt,
                                const std::vector<double>& target,
                                std::vector<double> params,
                                std::size_t iters = 2000) {
    std::vector<double> grads(params.size(), 0.0);
    for (std::size_t t = 0; t < iters; ++t) {
        for (std::size_t i = 0; i < params.size(); ++i) {
            grads[i] = 2.0 * (params[i] - target[i]);
        }
        opt.step(params, grads);
    }
    return params;
}

} // namespace

int main() {
    return ml_test::run_tests({
        {"sgd_and_adam_converge_to_minima", []() {
            for (double target : {1.0, -3.0}) {
                for (double init : {-10.0, 0.0, 8.5}) {
                    ml::AdamOptimizer adam(0.05);
                    CHECK_NEAR(minimize_quadratic(adam, target, init), target, 1e-3);

                    ml::SGDOptimizer sgd(0.05, 0.9);
                    CHECK_NEAR(minimize_quadratic(sgd, target, init), target, 1e-3);
                }
            }
        }},
        {"vector_optimizers_converge_2d", []() {
            const std::vector<double> target = {1.5, -2.5};
            const std::vector<double> init = {-4.0, 5.0};

            ml::SGD sgd(0.05, 0.9);
            const auto r_sgd = minimize_2d(sgd, target, init);
            CHECK_NEAR(r_sgd[0], target[0], 1e-3);
            CHECK_NEAR(r_sgd[1], target[1], 1e-3);

            ml::RMSProp rms(0.05);
            const auto r_rms = minimize_2d(rms, target, init);
            CHECK_NEAR(r_rms[0], target[0], 0.05);
            CHECK_NEAR(r_rms[1], target[1], 0.05);

            ml::Adam adam(0.05);
            const auto r_adam = minimize_2d(adam, target, init);
            CHECK_NEAR(r_adam[0], target[0], 1e-3);
            CHECK_NEAR(r_adam[1], target[1], 1e-3);

            ml::AdamW adamw(0.05, 0.9, 0.999, 1e-8, 0.0);
            const auto r_adamw = minimize_2d(adamw, target, init);
            CHECK_NEAR(r_adamw[0], target[0], 1e-3);
            CHECK_NEAR(r_adamw[1], target[1], 1e-3);
        }},
        {"matrix_step_adamw_decay_and_clone", []() {
            ml::Adam opt(0.05);
            ml::Matrix params(2, 2, {3.0, -3.0, 2.0, -2.0});
            const ml::Matrix target(2, 2, {1.0, -1.0, 0.0, 0.5});
            ml::Matrix grads(2, 2);
            for (std::size_t t = 0; t < 1500; ++t) {
                for (std::size_t i = 0; i < params.size(); ++i) {
                    grads.data()[i] = 2.0 * (params.data()[i] - target.data()[i]);
                }
                opt.step(params, grads);
            }
            for (std::size_t i = 0; i < params.size(); ++i) {
                CHECK_NEAR(params.data()[i], target.data()[i], 1e-3);
            }

            // Decoupled weight decay shrinks parameters even with zero gradient
            ml::AdamW decay_opt(0.1, 0.9, 0.999, 1e-8, 0.5);
            std::vector<double> p = {2.0, -4.0};
            decay_opt.step(p, {0.0, 0.0});
            CHECK_NEAR(p[0], 2.0 * (1.0 - 0.1 * 0.5), 1e-12);
            CHECK_NEAR(p[1], -4.0 * (1.0 - 0.1 * 0.5), 1e-12);

            auto cloned = opt.clone();
            std::vector<double> cp = {1.0};
            cloned->step(cp, {1.0});
            CHECK(cp[0] < 1.0);
        }},
        {"validation_errors", []() {
            CHECK_THROWS(std::invalid_argument, ml::SGDOptimizer(0.0, 0.9));
            CHECK_THROWS(std::invalid_argument, ml::SGDOptimizer(0.01, -0.1));
            CHECK_THROWS(std::invalid_argument, ml::SGDOptimizer(0.01, 1.0));

            CHECK_THROWS(std::invalid_argument, ml::AdamOptimizer(0.0));
            CHECK_THROWS(std::invalid_argument, ml::AdamOptimizer(0.01, -0.1, 0.999));
            CHECK_THROWS(std::invalid_argument, ml::AdamOptimizer(0.01, 1.0, 0.999));
            CHECK_THROWS(std::invalid_argument, ml::AdamOptimizer(0.01, 0.9, -0.1));
            CHECK_THROWS(std::invalid_argument, ml::AdamOptimizer(0.01, 0.9, 1.0));
            CHECK_THROWS(std::invalid_argument, ml::AdamOptimizer(0.01, 0.9, 0.999, 0.0));

            ml::SGDOptimizer sgd;
            ml::AdamOptimizer adam;
            double w = 0.0;
            CHECK_THROWS(std::invalid_argument, sgd.update(0, w, 1.0));
            CHECK_THROWS(std::invalid_argument, adam.update(0, w, 1.0));

            CHECK_THROWS(std::invalid_argument, ml::SGD(0.0));
            CHECK_THROWS(std::invalid_argument, ml::SGD(0.01, 1.0));
            CHECK_THROWS(std::invalid_argument, ml::SGD(0.01, 0.0, -0.1));
            CHECK_THROWS(std::invalid_argument, ml::RMSProp(0.01, 1.0));
            CHECK_THROWS(std::invalid_argument, ml::RMSProp(0.01, 0.99, 0.0));
            CHECK_THROWS(std::invalid_argument, ml::Adam(0.0));
            CHECK_THROWS(std::invalid_argument, ml::AdamW(0.01, 0.9, 0.999, 1e-8, -0.1));

            ml::Adam vopt;
            std::vector<double> vp = {1.0};
            CHECK_THROWS(std::invalid_argument, vopt.step(vp, {1.0, 2.0}));
            ml::Matrix mp(2, 2);
            CHECK_THROWS(std::invalid_argument, vopt.step(mp, ml::Matrix(2, 3)));
        }},
    });
}
