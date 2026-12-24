#include "MLPWithBP/mlp.hpp"
#include "test_utils.hpp"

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
        {"validation_errors", []() {
            CHECK_THROWS(std::invalid_argument, ml::MLP(0, 3, 1));
            CHECK_THROWS(std::invalid_argument, ml::MLP(2, 0, 1));
            CHECK_THROWS(std::invalid_argument, ml::MLP(2, 3, 0));

            ml::MLP net(2, 3, 1);
            CHECK_THROWS(std::invalid_argument, net.fit({}, {}, 0.5, 10));
            CHECK_THROWS(std::invalid_argument, net.fit({{1.0, 2.0}}, {{0.0}, {1.0}}, 0.5, 10));
            CHECK_THROWS(std::invalid_argument, net.fit({{1.0, 2.0}}, {{0.0}}, 0.0, 10));
            CHECK_THROWS(std::invalid_argument, net.fit({{1.0, 2.0}}, {{0.0}}, 0.5, 0));
            CHECK_THROWS(std::invalid_argument, net.fit({{1.0}}, {{0.0}}, 0.5, 10));
            CHECK_THROWS(std::invalid_argument, net.fit({{1.0, 2.0}}, {{0.0, 1.0}}, 0.5, 10));
            CHECK_THROWS(std::invalid_argument, (void)net.predict(std::vector<double>{1.0}));
        }},
    });
}
