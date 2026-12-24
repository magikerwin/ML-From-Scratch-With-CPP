#include "Optimizer/optimizer.hpp"
#include "test_utils.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>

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
        }},
    });
}
