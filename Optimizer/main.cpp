/*
Optimizers (SGD with momentum, RMSProp, Adam, AdamW):

Demonstrates both the scalar optimizers and the shared vector/matrix
optimizers in include/ml/optimizers.hpp.
*/

#include "optimizer.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

namespace {

double get_gradient(double x) {
    return 2.0 * x - 2.0; // derivative of (x - 1)^2
}

template <typename Opt>
void run_scalar(const char* name, Opt& opt, double tol = 1e-7, std::size_t max_iters = 10000) {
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

void run_vector_demo(const char* name, ml::Optimizer& opt, std::size_t iters = 1000) {
    // Minimize f(x, y) = (x - 1)^2 + (y + 2)^2
    std::vector<double> params = {4.0, -5.0};
    std::vector<double> grads(2, 0.0);
    for (std::size_t t = 0; t < iters; ++t) {
        grads[0] = 2.0 * (params[0] - 1.0);
        grads[1] = 2.0 * (params[1] + 2.0);
        opt.step(params, grads);
    }
    std::cout << name << " final params = {" << params[0] << ", " << params[1] << "}\n";
}

} // namespace

int main() {
    ml::AdamOptimizer adam_scalar(0.01);
    ml::SGDOptimizer sgd_scalar(0.01);
    run_scalar("AdamOptimizer", adam_scalar);
    run_scalar("SGDOptimizer", sgd_scalar);

    ml::SGD sgd(0.05, 0.9);
    ml::RMSProp rmsprop(0.05);
    ml::Adam adam(0.05);
    ml::AdamW adamw(0.05, 0.9, 0.999, 1e-8, 0.0);
    run_vector_demo("SGD", sgd);
    run_vector_demo("RMSProp", rmsprop);
    run_vector_demo("Adam", adam);
    run_vector_demo("AdamW", adamw);
    return 0;
}