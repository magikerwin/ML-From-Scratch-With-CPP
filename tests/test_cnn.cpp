#include "CNN/cnn.hpp"
#include "test_utils.hpp"

#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

double dot_tensors(const ml::Tensor3D& a, const ml::Tensor3D& b) {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += a.data()[i] * b.data()[i];
    }
    return sum;
}

ml::Tensor3D make_pattern(std::size_t cls, std::size_t variant, double noise, std::mt19937& gen) {
    ml::Tensor3D img(1, 8, 8, 0.0);
    if (cls == 0) {
        const std::size_t r1 = (variant % 2 == 0) ? 1 : 2;
        const std::size_t r2 = r1 + 4;
        for (std::size_t c = 0; c < 8; ++c) {
            img(0, r1, c) = 1.0;
            img(0, r2, c) = 1.0;
        }
    } else if (cls == 1) {
        const std::size_t c1 = (variant % 2 == 0) ? 1 : 2;
        const std::size_t c2 = c1 + 4;
        for (std::size_t r = 0; r < 8; ++r) {
            img(0, r, c1) = 1.0;
            img(0, r, c2) = 1.0;
        }
    } else if (cls == 2) {
        const std::size_t mid = 3 + (variant % 2);
        for (std::size_t i = 0; i < 8; ++i) {
            img(0, mid, i) = 1.0;
            img(0, i, mid) = 1.0;
        }
    } else {
        const std::size_t lo = 1 + (variant % 2);
        const std::size_t hi = lo + 4;
        for (std::size_t i = lo; i <= hi; ++i) {
            img(0, lo, i) = 1.0;
            img(0, hi, i) = 1.0;
            img(0, i, lo) = 1.0;
            img(0, i, hi) = 1.0;
        }
    }
    if (noise > 0.0) {
        std::normal_distribution<double> nd(0.0, noise);
        for (double& v : img.data()) {
            v += nd(gen);
        }
    }
    return img;
}

} // namespace

int main() {
    return ml_test::run_tests({
        {"conv2d_finite_difference_gradient_check", []() {
            std::mt19937 gen(7);
            std::uniform_real_distribution<double> dist(-1.0, 1.0);

            ml::Conv2D conv(2, 3, 3, 1, 1, 11);
            ml::Tensor3D input(2, 4, 5, 0.0);
            for (double& v : input.data()) v = dist(gen);

            const ml::Tensor3D out_shape = conv.forward(input);
            ml::Tensor3D upstream(out_shape.channels(), out_shape.height(), out_shape.width(), 0.0);
            for (double& v : upstream.data()) v = dist(gen);

            conv.zero_grad();
            const ml::Tensor3D d_input = conv.backward(upstream);
            const ml::Matrix analytic_dw = conv.grad_w();
            const std::vector<double> analytic_db = conv.grad_b();

            constexpr double kEps = 1e-5;
            constexpr double kTol = 1e-5;

            // Check dInput
            for (std::size_t i = 0; i < input.size(); ++i) {
                const double orig = input.data()[i];
                input.data()[i] = orig + kEps;
                const double lp = dot_tensors(conv.forward_const(input), upstream);
                input.data()[i] = orig - kEps;
                const double lm = dot_tensors(conv.forward_const(input), upstream);
                input.data()[i] = orig;
                CHECK_NEAR(d_input.data()[i], (lp - lm) / (2.0 * kEps), kTol);
            }

            // Check dW
            for (std::size_t i = 0; i < conv.weights().size(); ++i) {
                const double orig = conv.weights().data()[i];
                conv.weights().data()[i] = orig + kEps;
                const double lp = dot_tensors(conv.forward_const(input), upstream);
                conv.weights().data()[i] = orig - kEps;
                const double lm = dot_tensors(conv.forward_const(input), upstream);
                conv.weights().data()[i] = orig;
                CHECK_NEAR(analytic_dw.data()[i], (lp - lm) / (2.0 * kEps), kTol);
            }

            // Check db
            for (std::size_t i = 0; i < conv.biases().size(); ++i) {
                const double orig = conv.biases()[i];
                conv.biases()[i] = orig + kEps;
                const double lp = dot_tensors(conv.forward_const(input), upstream);
                conv.biases()[i] = orig - kEps;
                const double lm = dot_tensors(conv.forward_const(input), upstream);
                conv.biases()[i] = orig;
                CHECK_NEAR(analytic_db[i], (lp - lm) / (2.0 * kEps), kTol);
            }
        }},
        {"maxpool2d_finite_difference_gradient_check", []() {
            std::mt19937 gen(19);
            std::uniform_real_distribution<double> dist(-2.0, 2.0);

            ml::MaxPool2D pool(2);
            ml::Tensor3D input(2, 4, 4, 0.0);
            for (std::size_t i = 0; i < input.size(); ++i) {
                // Keep values well separated so max argmax does not flip at +/- eps
                input.data()[i] = dist(gen) + static_cast<double>(i) * 0.05;
            }
            const ml::Tensor3D out = pool.forward(input);
            ml::Tensor3D upstream(out.channels(), out.height(), out.width(), 0.0);
            for (double& v : upstream.data()) v = dist(gen);
            const ml::Tensor3D d_input = pool.backward(upstream);

            constexpr double kEps = 1e-5;
            constexpr double kTol = 1e-5;
            for (std::size_t i = 0; i < input.size(); ++i) {
                const double orig = input.data()[i];
                input.data()[i] = orig + kEps;
                const double lp = dot_tensors(pool.forward_const(input), upstream);
                input.data()[i] = orig - kEps;
                const double lm = dot_tensors(pool.forward_const(input), upstream);
                input.data()[i] = orig;
                CHECK_NEAR(d_input.data()[i], (lp - lm) / (2.0 * kEps), kTol);
            }
        }},
        {"pattern_classification_held_out_accuracy", []() {
            std::mt19937 gen(42);
            std::vector<ml::Tensor3D> X_train;
            std::vector<std::size_t> y_train;
            std::vector<ml::Tensor3D> X_test;
            std::vector<std::size_t> y_test;

            for (std::size_t cls = 0; cls < 4; ++cls) {
                for (std::size_t i = 0; i < 8; ++i) {
                    X_train.push_back(make_pattern(cls, i, 0.05, gen));
                    y_train.push_back(cls);
                }
                for (std::size_t i = 0; i < 5; ++i) {
                    X_test.push_back(make_pattern(cls, i, 0.08, gen));
                    y_test.push_back(cls);
                }
            }

            ml::SimpleCNN cnn(1, 8, 8, 6, 3, 2, 4, 42);
            ml::Adam adam(0.02);
            cnn.fit(X_train, y_train, adam, 40, 4, true);
            CHECK(cnn.loss_history().size() == 40);
            CHECK(cnn.accuracy_history().size() == 40);
            CHECK_NEAR(cnn.loss_history().back(), cnn.last_loss(), 1e-12);
            CHECK(cnn.loss_history().back() < cnn.loss_history().front());
            CHECK(cnn.accuracy_history().back() >= 0.9);
            CHECK(cnn.conv().out_channels() == 6);
            CHECK(cnn.conv().kernel_size() == 3);

            const auto preds = cnn.predict(X_test);
            std::size_t correct = 0;
            for (std::size_t i = 0; i < y_test.size(); ++i) {
                if (preds[i] == y_test[i]) {
                    ++correct;
                }
            }
            const double acc = static_cast<double>(correct) / static_cast<double>(y_test.size());
            CHECK(acc >= 0.95);
        }},
        {"validation_errors", []() {
            CHECK_THROWS(std::invalid_argument, ml::Conv2D(0, 2, 3));
            CHECK_THROWS(std::invalid_argument, ml::MaxPool2D(0));
            CHECK_THROWS(std::invalid_argument, ml::SimpleCNN(1, 8, 8, 4, 3, 2, 0));
            CHECK_THROWS(std::invalid_argument, ml::SimpleCNN(1, 2, 2, 4, 3, 4, 2));

            ml::Tensor3D t(1, 2, 2);
            CHECK_THROWS(std::out_of_range, (void)t.at(1, 0, 0));
            CHECK_THROWS(std::out_of_range, (void)t.at(0, 2, 0));
        }},
    });
}
