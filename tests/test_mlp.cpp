#include "MLPWithBP/mlp.hpp"
#include "test_utils.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

int main() {
    return ml_test::run_tests({
        {"solves_xor", []() {
            const std::vector<std::vector<double>> X = {
                {0.0, 0.0}, {0.0, 1.0}, {1.0, 0.0}, {1.0, 1.0},
            };
            const std::vector<std::vector<double>> y = {
                {0.0}, {1.0}, {1.0}, {0.0},
            };

            ml::MLP net(2, 4, 1, 42);
            net.fit(X, y, 0.5, 5000);

            CHECK(net.predict(std::vector<double>{0.0, 0.0})[0] < 0.1);
            CHECK(net.predict(std::vector<double>{1.0, 1.0})[0] < 0.1);
            CHECK(net.predict(std::vector<double>{0.0, 1.0})[0] > 0.9);
            CHECK(net.predict(std::vector<double>{1.0, 0.0})[0] > 0.9);
        }},
        {"linearly_separable_and_deterministic_seed", []() {
            const std::vector<std::vector<double>> X = {
                {15.0, 11.0}, {11.0, 19.0}, {7.0, 15.0}, {11.0, 9.0},
                {-1.0, -2.0}, {-5.0, -12.0}, {-4.0, -1.0}, {-1.0, -11.0},
            };
            const std::vector<std::vector<double>> y = {
                {0.0}, {0.0}, {0.0}, {0.0}, {1.0}, {1.0}, {1.0}, {1.0},
            };

            ml::MLP a(2, 3, 1, 42);
            ml::MLP b(2, 3, 1, 42);
            a.fit(X, y, 0.5, 20);
            b.fit(X, y, 0.5, 20);

            const auto preds_a = a.predict(X);
            const auto preds_b = b.predict(X);
            for (std::size_t i = 0; i < 4; ++i) {
                CHECK(preds_a[i][0] < 0.25);
                CHECK_NEAR(preds_a[i][0], preds_b[i][0], 1e-12);
            }
            for (std::size_t i = 4; i < 8; ++i) {
                CHECK(preds_a[i][0] > 0.75);
                CHECK_NEAR(preds_a[i][0], preds_b[i][0], 1e-12);
            }
        }},
        {"deep_relu_softmax_crossentropy_with_adam", []() {
            const std::vector<std::vector<double>> X_train = {
                {-3.0, -3.0}, {-2.5, -2.8}, {-3.2, -2.4},
                {0.0, 3.0}, {0.2, 2.8}, {-0.3, 3.2},
                {3.0, -2.5}, {2.8, -3.0}, {3.3, -2.2},
            };
            const std::vector<std::vector<double>> y_train = {
                {1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 0.0, 0.0},
                {0.0, 1.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 1.0, 0.0},
                {0.0, 0.0, 1.0}, {0.0, 0.0, 1.0}, {0.0, 0.0, 1.0},
            };

            ml::MLP net({2, 8, 6, 3},
                        {ml::Activation::ReLU, ml::Activation::ReLU, ml::Activation::Softmax},
                        ml::Loss::CrossEntropy,
                        42);
            ml::Adam adam(0.02);
            net.fit(X_train, y_train, adam, 150, 3, true);
            CHECK(net.last_loss() < 0.1);
            CHECK(net.loss_history().size() == 150);
            CHECK_NEAR(net.loss_history().back(), net.last_loss(), 1e-12);
            CHECK(net.loss_history().back() < net.loss_history().front());

            const std::vector<std::vector<double>> X_test = {
                {-2.8, -2.6}, {0.1, 2.9}, {3.1, -2.7},
            };
            const auto preds = net.predict(X_test);
            for (std::size_t c = 0; c < 3; ++c) {
                double sum = 0.0;
                for (double p : preds[c]) {
                    sum += p;
                }
                CHECK_NEAR(sum, 1.0, 1e-9);
                const auto argmax = static_cast<std::size_t>(
                    std::max_element(preds[c].begin(), preds[c].end()) - preds[c].begin());
                CHECK(argmax == c);
            }
        }},
        {"tanh_linear_regression_mse", []() {
            const std::vector<std::vector<double>> X = {
                {-1.0}, {-0.5}, {0.0}, {0.5}, {1.0},
            };
            const std::vector<std::vector<double>> y = {
                {-1.0}, {0.5}, {2.0}, {3.5}, {5.0},
            };
            ml::MLP net({1, 8, 1}, {ml::Activation::Tanh, ml::Activation::Linear}, ml::Loss::MSE, 7);
            ml::Adam adam(0.05);
            net.fit(X, y, adam, 400, 5, false);
            CHECK(net.last_loss() < 0.05);
        }},
        {"validation_errors", []() {
            CHECK_THROWS(std::invalid_argument, ml::MLP(0, 3, 1));
            CHECK_THROWS(std::invalid_argument, ml::MLP(2, 0, 1));
            CHECK_THROWS(std::invalid_argument, ml::MLP(2, 3, 0));
            CHECK_THROWS(std::invalid_argument, ml::MLP({2}, {}));
            CHECK_THROWS(std::invalid_argument,
                         ml::MLP({2, 4, 2}, {ml::Activation::ReLU, ml::Activation::Sigmoid},
                                 ml::Loss::CrossEntropy));
            CHECK_THROWS(std::invalid_argument,
                         ml::MLP({2, 4, 2}, {ml::Activation::Softmax, ml::Activation::Softmax},
                                 ml::Loss::CrossEntropy));

            ml::MLP net(2, 3, 1);
            CHECK_THROWS(std::invalid_argument, net.fit({}, {}, 0.5, 10));
            CHECK_THROWS(std::invalid_argument, net.fit({{1.0, 2.0}}, {{0.0}, {1.0}}, 0.5, 10));
            CHECK_THROWS(std::invalid_argument, net.fit({{1.0, 2.0}}, {{0.0}}, 0.0, 10));
            CHECK_THROWS(std::invalid_argument, net.fit({{1.0, 2.0}}, {{0.0}}, 0.5, 0));
            CHECK_THROWS(std::invalid_argument, net.fit({{1.0, 2.0}}, {{0.0}}, 0.5, 10, 0));
            CHECK_THROWS(std::invalid_argument, net.fit({{1.0}}, {{0.0}}, 0.5, 10));
            CHECK_THROWS(std::invalid_argument, net.fit({{1.0, 2.0}}, {{0.0, 1.0}}, 0.5, 10));
            CHECK_THROWS(std::invalid_argument, (void)net.predict(std::vector<double>{1.0}));
        }},
    });
}
