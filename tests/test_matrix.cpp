#include "ml/matrix.hpp"
#include "test_utils.hpp"

#include <stdexcept>
#include <vector>

int main() {
    return ml_test::run_tests({
        {"indexing_bounds_and_fill", []() {
            ml::Matrix m = ml::Matrix::zeros(2, 3);
            CHECK(m.rows() == 2 && m.cols() == 3 && m.size() == 6 && !m.empty());
            m(1, 2) = 4.5;
            CHECK_NEAR(m.at(1, 2), 4.5, 1e-12);
            CHECK_NEAR(m.row_ptr(1)[2], 4.5, 1e-12);
            CHECK_THROWS(std::out_of_range, (void)m.at(2, 0));
            CHECK_THROWS(std::out_of_range, (void)m.at(0, 3));
            CHECK_THROWS(std::invalid_argument, ml::Matrix(2, 2, {1.0, 2.0}));

            m.fill(-1.0);
            for (double v : m.data()) {
                CHECK_NEAR(v, -1.0, 1e-12);
            }
        }},
        {"transpose_matmul_and_matvec", []() {
            const ml::Matrix a(2, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
            const ml::Matrix at = a.transpose();
            CHECK(at.rows() == 3 && at.cols() == 2);
            CHECK_NEAR(at(2, 1), 6.0, 1e-12);

            const ml::Matrix b(3, 2, {7.0, 8.0, 9.0, 10.0, 11.0, 12.0});
            const ml::Matrix c = ml::Matrix::matmul(a, b);
            CHECK(c.rows() == 2 && c.cols() == 2);
            CHECK_NEAR(c(0, 0), 58.0, 1e-12);
            CHECK_NEAR(c(0, 1), 64.0, 1e-12);
            CHECK_NEAR(c(1, 0), 139.0, 1e-12);
            CHECK_NEAR(c(1, 1), 154.0, 1e-12);

            const auto y = ml::Matrix::matvec(a, {1.0, 0.0, -1.0});
            CHECK(y.size() == 2);
            CHECK_NEAR(y[0], -2.0, 1e-12);
            CHECK_NEAR(y[1], -2.0, 1e-12);

            CHECK_THROWS(std::invalid_argument, (void)ml::Matrix::matmul(a, a));
            CHECK_THROWS(std::invalid_argument, (void)ml::Matrix::matvec(a, {1.0, 2.0}));
        }},
        {"elementwise_ops", []() {
            const ml::Matrix a(2, 2, {1.0, 2.0, 3.0, 4.0});
            const ml::Matrix b(2, 2, {5.0, 6.0, 7.0, 8.0});
            const ml::Matrix sum = ml::Matrix::add(a, b);
            const ml::Matrix diff = ml::Matrix::sub(b, a);
            const ml::Matrix prod = ml::Matrix::hadamard(a, b);
            const ml::Matrix scaled = ml::Matrix::scale(a, 0.5);

            CHECK_NEAR(sum(0, 0), 6.0, 1e-12);
            CHECK_NEAR(sum(1, 1), 12.0, 1e-12);
            CHECK_NEAR(diff(0, 1), 4.0, 1e-12);
            CHECK_NEAR(prod(1, 0), 21.0, 1e-12);
            CHECK_NEAR(scaled(1, 1), 2.0, 1e-12);

            const ml::Matrix wrong(1, 4, 0.0);
            CHECK_THROWS(std::invalid_argument, (void)ml::Matrix::add(a, wrong));
            CHECK_THROWS(std::invalid_argument, (void)ml::Matrix::sub(a, wrong));
            CHECK_THROWS(std::invalid_argument, (void)ml::Matrix::hadamard(a, wrong));
        }},
    });
}
