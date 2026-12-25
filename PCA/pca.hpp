#ifndef ML_PCA_HPP
#define ML_PCA_HPP

// Ensure <string> is visible before ml/matrix.hpp on libc++ toolchains.
#include <string>

#include "ml/matrix.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ml {

namespace detail {

inline void jacobi_symmetric_eigen(Matrix a,
                                   std::vector<double>& eigenvalues,
                                   Matrix& eigenvectors) {
    const std::size_t d = a.rows();
    if (d == 0 || a.cols() != d) {
        throw std::invalid_argument("jacobi_symmetric_eigen requires a non-empty square matrix");
    }

    Matrix v(d, d, 0.0);
    double diag_scale = 0.0;
    for (std::size_t i = 0; i < d; ++i) {
        v(i, i) = 1.0;
        diag_scale = std::max(diag_scale, std::abs(a(i, i)));
    }

    const std::size_t max_iters = std::max<std::size_t>(100, 50 * d * d);
    for (std::size_t iter = 0; iter < max_iters; ++iter) {
        std::size_t p = 0;
        std::size_t q = 0;
        double max_off = 0.0;
        for (std::size_t i = 0; i < d; ++i) {
            for (std::size_t j = i + 1; j < d; ++j) {
                const double val = std::abs(a(i, j));
                if (val > max_off) {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }

        if (max_off <= 1e-12 * std::max(1.0, diag_scale)) {
            break;
        }

        const double app = a(p, p);
        const double aqq = a(q, q);
        const double apq = a(p, q);
        if (apq == 0.0) {
            break;
        }

        const double tau = (aqq - app) / (2.0 * apq);
        const double t =
            (tau >= 0.0)
                ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;

        for (std::size_t k = 0; k < d; ++k) {
            if (k == p || k == q) {
                continue;
            }
            const double akp = a(k, p);
            const double akq = a(k, q);
            const double new_kp = c * akp - s * akq;
            const double new_kq = s * akp + c * akq;
            a(k, p) = new_kp;
            a(p, k) = new_kp;
            a(k, q) = new_kq;
            a(q, k) = new_kq;
        }

        a(p, p) = app - t * apq;
        a(q, q) = aqq + t * apq;
        a(p, q) = 0.0;
        a(q, p) = 0.0;

        for (std::size_t k = 0; k < d; ++k) {
            const double vkp = v(k, p);
            const double vkq = v(k, q);
            v(k, p) = c * vkp - s * vkq;
            v(k, q) = s * vkp + c * vkq;
        }

        diag_scale = std::max({diag_scale, std::abs(a(p, p)), std::abs(a(q, q))});
    }

    std::vector<double> raw_eigs(d, 0.0);
    double max_eig = 0.0;
    for (std::size_t i = 0; i < d; ++i) {
        raw_eigs[i] = a(i, i);
        max_eig = std::max(max_eig, std::abs(raw_eigs[i]));
    }
    const double neg_clamp = -1e-12 * std::max(1.0, max_eig);
    for (double& eig : raw_eigs) {
        if (eig < 0.0 && eig >= neg_clamp) {
            eig = 0.0;
        }
    }

    std::vector<std::size_t> order(d);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) {
        return raw_eigs[i] > raw_eigs[j];
    });

    eigenvalues.assign(d, 0.0);
    eigenvectors = Matrix(d, d, 0.0);
    for (std::size_t r = 0; r < d; ++r) {
        const std::size_t col = order[r];
        eigenvalues[r] = raw_eigs[col];

        double norm_sq = 0.0;
        std::size_t max_idx = 0;
        double max_abs = 0.0;
        for (std::size_t k = 0; k < d; ++k) {
            const double val = v(k, col);
            norm_sq += val * val;
            if (std::abs(val) > max_abs) {
                max_abs = std::abs(val);
                max_idx = k;
            }
        }
        const double inv_norm = (norm_sq > 0.0) ? (1.0 / std::sqrt(norm_sq)) : 0.0;
        const double sign = (v(max_idx, col) < 0.0) ? -1.0 : 1.0;
        for (std::size_t k = 0; k < d; ++k) {
            eigenvectors(r, k) = v(k, col) * inv_norm * sign;
        }
    }
}

} // namespace detail

class PCA {
public:
    explicit PCA(std::size_t n_components = 2) : n_components_(n_components) {
        if (n_components_ == 0) {
            throw std::invalid_argument("n_components must be greater than zero");
        }
    }

    void fit(const std::vector<std::vector<double>>& X) {
        if (X.size() < 2) {
            throw std::invalid_argument("PCA::fit requires at least 2 samples");
        }
        const std::size_t d = X[0].size();
        if (d == 0) {
            throw std::invalid_argument("PCA::fit feature vectors must be non-empty");
        }
        for (const auto& row : X) {
            if (row.size() != d) {
                throw std::invalid_argument("all rows in X must have the same number of features");
            }
        }
        if (n_components_ > d) {
            throw std::invalid_argument("n_components must not exceed the number of features");
        }

        const std::size_t n = X.size();
        mean_.assign(d, 0.0);
        for (const auto& row : X) {
            for (std::size_t j = 0; j < d; ++j) {
                mean_[j] += row[j];
            }
        }
        const double inv_n = 1.0 / static_cast<double>(n);
        for (std::size_t j = 0; j < d; ++j) {
            mean_[j] *= inv_n;
        }

        Matrix xc(n, d, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            double* dst = xc.row_ptr(i);
            for (std::size_t j = 0; j < d; ++j) {
                dst[j] = X[i][j] - mean_[j];
            }
        }

        Matrix cov = Matrix::matmul(xc.transpose(), xc);
        const double inv_dof = 1.0 / static_cast<double>(n - 1);
        for (std::size_t i = 0; i < d; ++i) {
            for (std::size_t j = i; j < d; ++j) {
                const double sym = 0.5 * (cov(i, j) + cov(j, i)) * inv_dof;
                cov(i, j) = sym;
                cov(j, i) = sym;
            }
        }

        std::vector<double> eigenvalues;
        Matrix eigenvectors;
        detail::jacobi_symmetric_eigen(std::move(cov), eigenvalues, eigenvectors);

        total_variance_ = 0.0;
        for (double eig : eigenvalues) {
            total_variance_ += eig;
        }

        components_ = Matrix(n_components_, d, 0.0);
        explained_variance_.assign(n_components_, 0.0);
        explained_variance_ratio_.assign(n_components_, 0.0);
        for (std::size_t r = 0; r < n_components_; ++r) {
            explained_variance_[r] = eigenvalues[r];
            explained_variance_ratio_[r] =
                (total_variance_ > 0.0) ? (eigenvalues[r] / total_variance_) : 0.0;
            for (std::size_t c = 0; c < d; ++c) {
                components_(r, c) = eigenvectors(r, c);
            }
        }

        n_features_ = d;
        fitted_ = true;
    }

    std::vector<double> transform(const std::vector<double>& x) const {
        ensure_fitted();
        if (x.size() != n_features_) {
            throw std::invalid_argument("input feature dimension does not match fitted PCA model");
        }
        std::vector<double> centered(n_features_, 0.0);
        for (std::size_t j = 0; j < n_features_; ++j) {
            centered[j] = x[j] - mean_[j];
        }
        return Matrix::matvec(components_, centered);
    }

    std::vector<std::vector<double>> transform(const std::vector<std::vector<double>>& X) const {
        ensure_fitted();
        if (X.empty()) {
            return {};
        }
        const std::size_t n = X.size();
        Matrix xc(n, n_features_, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            if (X[i].size() != n_features_) {
                throw std::invalid_argument("input feature dimension does not match fitted PCA model");
            }
            double* dst = xc.row_ptr(i);
            for (std::size_t j = 0; j < n_features_; ++j) {
                dst[j] = X[i][j] - mean_[j];
            }
        }

        const Matrix proj = Matrix::matmul(xc, components_.transpose());
        std::vector<std::vector<double>> out;
        out.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double* row = proj.row_ptr(i);
            out.emplace_back(row, row + n_components_);
        }
        return out;
    }

    std::vector<std::vector<double>> fit_transform(const std::vector<std::vector<double>>& X) {
        fit(X);
        return transform(X);
    }

    std::vector<double> inverse_transform(const std::vector<double>& z) const {
        ensure_fitted();
        if (z.size() != n_components_) {
            throw std::invalid_argument("latent dimension does not match n_components");
        }
        std::vector<double> out = mean_;
        for (std::size_t r = 0; r < n_components_; ++r) {
            const double zr = z[r];
            const double* comp_row = components_.row_ptr(r);
            for (std::size_t j = 0; j < n_features_; ++j) {
                out[j] += zr * comp_row[j];
            }
        }
        return out;
    }

    std::vector<std::vector<double>> inverse_transform(
        const std::vector<std::vector<double>>& Z) const {
        ensure_fitted();
        if (Z.empty()) {
            return {};
        }
        const std::size_t n = Z.size();
        Matrix z_mat(n, n_components_, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            if (Z[i].size() != n_components_) {
                throw std::invalid_argument("latent dimension does not match n_components");
            }
            double* dst = z_mat.row_ptr(i);
            for (std::size_t r = 0; r < n_components_; ++r) {
                dst[r] = Z[i][r];
            }
        }

        const Matrix recon = Matrix::matmul(z_mat, components_);
        std::vector<std::vector<double>> out;
        out.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double* row = recon.row_ptr(i);
            std::vector<double> sample(n_features_, 0.0);
            for (std::size_t j = 0; j < n_features_; ++j) {
                sample[j] = row[j] + mean_[j];
            }
            out.push_back(std::move(sample));
        }
        return out;
    }

    const std::vector<double>& mean() const {
        ensure_fitted();
        return mean_;
    }

    const Matrix& components() const {
        ensure_fitted();
        return components_;
    }

    const std::vector<double>& explained_variance() const {
        ensure_fitted();
        return explained_variance_;
    }

    const std::vector<double>& explained_variance_ratio() const {
        ensure_fitted();
        return explained_variance_ratio_;
    }

    double total_variance() const {
        ensure_fitted();
        return total_variance_;
    }

    std::size_t n_components() const { return n_components_; }

    std::size_t n_features() const {
        ensure_fitted();
        return n_features_;
    }

private:
    void ensure_fitted() const {
        if (!fitted_) {
            throw std::logic_error("PCA model has not been fitted");
        }
    }

    std::size_t n_components_;
    std::size_t n_features_ = 0;
    std::vector<double> mean_;
    Matrix components_;
    std::vector<double> explained_variance_;
    std::vector<double> explained_variance_ratio_;
    double total_variance_ = 0.0;
    bool fitted_ = false;
};

} // namespace ml

#endif // ML_PCA_HPP
