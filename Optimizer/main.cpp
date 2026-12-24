/*
Optimizers (SGD with momentum, Adam):

1. initialize hyperparameters (beta1, beta2, epsilon)
2. update moving averages for momentum and squared gradients
3. apply bias correction
4. update weight
*/

#include "optimizer.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>

namespace {

double get_gradient(double x) {
    return 2.0 * x - 2.0; // derivative of (x - 1)^2
}

template <typename Opt>
void run_optimizer(const char* name, Opt& opt, double tol = 1e-7, std::size_t max_iters = 10000) {
    double weight = 0.0;
    for (std::size_t t = 1; t <= max_iters; ++t) {
        const double prev_weight = weight;
        opt.update(t, weight, get_gradient(weight));
        if (std::fabs(weight - prev_weight) < tol) {
            std::cout << name << " converged at iter " << t << ", weight = " << weight << '\n';
            return;
        }
    }
    std::cout << name << " stopped at iter " << max_iters << ", weight = " << weight << '\n';
}

} // namespace

int main() {
    ml::AdamOptimizer adam(0.01);
    ml::SGDOptimizer sgd(0.01);

    run_optimizer("AdamOptimizer", adam);
    run_optimizer("SGDOptimizer", sgd);
    return 0;
}