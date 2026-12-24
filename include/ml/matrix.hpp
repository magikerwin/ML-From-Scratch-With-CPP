#ifndef ML_MATRIX_HPP
#define ML_MATRIX_HPP

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ml {

class Matrix {
public:
    Matrix() = default;

    Matrix(std::size_t rows, std::size_t cols, double value = 0.0)
        : rows_(rows), cols_(cols), data_(rows * cols, value) {}

    Matrix(std::size_t rows, std::size_t cols, std::vector<double> data)
        : rows_(rows), cols_(cols), data_(std::move(data)) {
        if (data_.size() != rows_ * cols_) {
            throw std::invalid_argument("Matrix data size does not match rows * cols");
        }
    }

    static Matrix zeros(std::size_t rows, std::size_t cols) {
        return Matrix(rows, cols, 0.0);
    }

    std::size_t rows() const { return rows_; }
    std::size_t cols() const { return cols_; }
    std::size_t size() const { return data_.size(); }
    bool empty() const { return data_.empty(); }

    std::vector<double>& data() { return data_; }
    const std::vector<double>& data() const { return data_; }

    double& operator()(std::size_t r, std::size_t c) {
        return data_[r * cols_ + c];
    }

    const double& operator()(std::size_t r, std::size_t c) const {
        return data_[r * cols_ + c];
    }

    double& at(std::size_t r, std::size_t c) {
        check_bounds(r, c);
        return data_[r * cols_ + c];
    }

    const double& at(std::size_t r, std::size_t c) const {
        check_bounds(r, c);
        return data_[r * cols_ + c];
    }

    double* row_ptr(std::size_t r) {
        return data_.data() + r * cols_;
    }

    const double* row_ptr(std::size_t r) const {
        return data_.data() + r * cols_;
    }

    void fill(double value) {
        std::fill(data_.begin(), data_.end(), value);
    }

    Matrix transpose() const {
        Matrix out(cols_, rows_, 0.0);
        for (std::size_t r = 0; r < rows_; ++r) {
            for (std::size_t c = 0; c < cols_; ++c) {
                out(c, r) = (*this)(r, c);
            }
        }
        return out;
    }

    static Matrix matmul(const Matrix& a, const Matrix& b) {
        if (a.cols_ != b.rows_) {
            throw std::invalid_argument("Matrix::matmul dimension mismatch");
        }
        Matrix out(a.rows_, b.cols_, 0.0);
        // i-k-j order keeps inner accesses contiguous for row-major storage
        for (std::size_t i = 0; i < a.rows_; ++i) {
            double* out_row = out.row_ptr(i);
            for (std::size_t k = 0; k < a.cols_; ++k) {
                const double aik = a(i, k);
                const double* b_row = b.row_ptr(k);
                for (std::size_t j = 0; j < b.cols_; ++j) {
                    out_row[j] += aik * b_row[j];
                }
            }
        }
        return out;
    }

    static std::vector<double> matvec(const Matrix& a, const std::vector<double>& x) {
        if (a.cols_ != x.size()) {
            throw std::invalid_argument("Matrix::matvec dimension mismatch");
        }
        std::vector<double> out(a.rows_, 0.0);
        for (std::size_t i = 0; i < a.rows_; ++i) {
            const double* row = a.row_ptr(i);
            double sum = 0.0;
            for (std::size_t j = 0; j < a.cols_; ++j) {
                sum += row[j] * x[j];
            }
            out[i] = sum;
        }
        return out;
    }

    static Matrix add(const Matrix& a, const Matrix& b) {
        check_same_shape(a, b, "Matrix::add");
        Matrix out(a.rows_, a.cols_);
        for (std::size_t i = 0; i < a.data_.size(); ++i) {
            out.data_[i] = a.data_[i] + b.data_[i];
        }
        return out;
    }

    static Matrix sub(const Matrix& a, const Matrix& b) {
        check_same_shape(a, b, "Matrix::sub");
        Matrix out(a.rows_, a.cols_);
        for (std::size_t i = 0; i < a.data_.size(); ++i) {
            out.data_[i] = a.data_[i] - b.data_[i];
        }
        return out;
    }

    static Matrix hadamard(const Matrix& a, const Matrix& b) {
        check_same_shape(a, b, "Matrix::hadamard");
        Matrix out(a.rows_, a.cols_);
        for (std::size_t i = 0; i < a.data_.size(); ++i) {
            out.data_[i] = a.data_[i] * b.data_[i];
        }
        return out;
    }

    static Matrix scale(const Matrix& a, double scalar) {
        Matrix out(a.rows_, a.cols_);
        for (std::size_t i = 0; i < a.data_.size(); ++i) {
            out.data_[i] = a.data_[i] * scalar;
        }
        return out;
    }

private:
    void check_bounds(std::size_t r, std::size_t c) const {
        if (r >= rows_ || c >= cols_) {
            throw std::out_of_range("Matrix index out of range");
        }
    }

    static void check_same_shape(const Matrix& a, const Matrix& b, const char* op) {
        if (a.rows_ != b.rows_ || a.cols_ != b.cols_) {
            throw std::invalid_argument(std::string(op) + " shape mismatch");
        }
    }

    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::vector<double> data_;
};

} // namespace ml

#endif // ML_MATRIX_HPP
