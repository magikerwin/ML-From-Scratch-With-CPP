/*
Convolutional Neural Network (from scratch on ml::Matrix and ml::Optimizer):
    Conv2D (im2col + GEMM) -> ReLU -> MaxPool2D -> Flatten -> Dense -> Softmax
*/

#include "cnn.hpp"

#include <cstddef>
#include <iostream>
#include <vector>

namespace {

ml::Tensor3D make_pattern(std::size_t cls, std::size_t shift = 0) {
    ml::Tensor3D img(1, 8, 8, 0.0);
    if (cls == 0) {
        // Horizontal bars
        const std::size_t r1 = (1 + shift) % 8;
        const std::size_t r2 = (5 + shift) % 8;
        for (std::size_t c = 0; c < 8; ++c) {
            img(0, r1, c) = 1.0;
            img(0, r2, c) = 1.0;
        }
    } else if (cls == 1) {
        // Vertical bars
        const std::size_t c1 = (1 + shift) % 8;
        const std::size_t c2 = (5 + shift) % 8;
        for (std::size_t r = 0; r < 8; ++r) {
            img(0, r, c1) = 1.0;
            img(0, r, c2) = 1.0;
        }
    } else if (cls == 2) {
        // Cross
        const std::size_t mid = 3 + (shift % 2);
        for (std::size_t i = 0; i < 8; ++i) {
            img(0, mid, i) = 1.0;
            img(0, i, mid) = 1.0;
        }
    } else {
        // Hollow square
        const std::size_t off = shift % 2;
        const std::size_t lo = 1 + off;
        const std::size_t hi = 5 + off;
        for (std::size_t i = lo; i <= hi; ++i) {
            img(0, lo, i) = 1.0;
            img(0, hi, i) = 1.0;
            img(0, i, lo) = 1.0;
            img(0, i, hi) = 1.0;
        }
    }
    return img;
}

} // namespace

int main() {
    std::vector<ml::Tensor3D> X_train;
    std::vector<std::size_t> y_train;
    for (std::size_t cls = 0; cls < 4; ++cls) {
        for (std::size_t shift = 0; shift < 4; ++shift) {
            X_train.push_back(make_pattern(cls, shift));
            y_train.push_back(cls);
        }
    }

    ml::SimpleCNN cnn(1, 8, 8, 6, 3, 2, 4, 42);
    ml::Adam adam(0.02);
    cnn.fit(X_train, y_train, adam, 40, 4, true);

    std::size_t correct = 0;
    const auto preds = cnn.predict(X_train);
    for (std::size_t i = 0; i < y_train.size(); ++i) {
        if (preds[i] == y_train[i]) {
            ++correct;
        }
    }
    std::cout << "final loss = " << cnn.last_loss()
              << ", train accuracy = " << correct << '/' << y_train.size() << '\n';
    return 0;
}
