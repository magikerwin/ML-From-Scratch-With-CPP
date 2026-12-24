#ifndef ML_CNN_HPP
#define ML_CNN_HPP

#include "ml/matrix.hpp"
#include "ml/optimizers.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace ml {

class Tensor3D {
public:
    Tensor3D() = default;

    Tensor3D(std::size_t channels, std::size_t height, std::size_t width, double value = 0.0)
        : channels_(channels),
          height_(height),
          width_(width),
          data_(channels * height * width, value) {}

    std::size_t channels() const { return channels_; }
    std::size_t height() const { return height_; }
    std::size_t width() const { return width_; }
    std::size_t size() const { return data_.size(); }

    std::vector<double>& data() { return data_; }
    const std::vector<double>& data() const { return data_; }

    double& operator()(std::size_t c, std::size_t h, std::size_t w) {
        return data_[(c * height_ + h) * width_ + w];
    }

    const double& operator()(std::size_t c, std::size_t h, std::size_t w) const {
        return data_[(c * height_ + h) * width_ + w];
    }

    double& at(std::size_t c, std::size_t h, std::size_t w) {
        check_bounds(c, h, w);
        return (*this)(c, h, w);
    }

    const double& at(std::size_t c, std::size_t h, std::size_t w) const {
        check_bounds(c, h, w);
        return (*this)(c, h, w);
    }

    void fill(double value) { std::fill(data_.begin(), data_.end(), value); }

private:
    void check_bounds(std::size_t c, std::size_t h, std::size_t w) const {
        if (c >= channels_ || h >= height_ || w >= width_) {
            throw std::out_of_range("Tensor3D index out of range");
        }
    }

    std::size_t channels_ = 0;
    std::size_t height_ = 0;
    std::size_t width_ = 0;
    std::vector<double> data_;
};

class Conv2D {
public:
    Conv2D(std::size_t in_channels,
           std::size_t out_channels,
           std::size_t kernel_size,
           std::size_t stride = 1,
           std::size_t padding = 0,
           unsigned int seed = 42)
        : in_channels_(in_channels),
          out_channels_(out_channels),
          kernel_size_(kernel_size),
          stride_(stride),
          padding_(padding),
          patch_size_(in_channels * kernel_size * kernel_size),
          weights_(out_channels, patch_size_, 0.0),
          biases_(out_channels, 0.0),
          grad_w_(out_channels, patch_size_, 0.0),
          grad_b_(out_channels, 0.0) {
        if (in_channels_ == 0 || out_channels_ == 0 || kernel_size_ == 0 || stride_ == 0) {
            throw std::invalid_argument("Conv2D dimensions and stride must be greater than zero");
        }
        std::mt19937 gen(seed);
        const double stddev = std::sqrt(2.0 / static_cast<double>(patch_size_));
        std::normal_distribution<double> he_dist(0.0, stddev);
        for (double& w : weights_.data()) {
            w = he_dist(gen);
        }
    }

    Tensor3D forward_const(const Tensor3D& input) const {
        std::size_t out_h = 0;
        std::size_t out_w = 0;
        const Matrix x_col = im2col(input, out_h, out_w);
        return mat_to_output(Matrix::matmul(weights_, x_col), out_h, out_w);
    }

    Tensor3D forward(const Tensor3D& input) {
        cached_in_h_ = input.height();
        cached_in_w_ = input.width();
        cached_x_col_ = im2col(input, cached_out_h_, cached_out_w_);
        return mat_to_output(Matrix::matmul(weights_, cached_x_col_), cached_out_h_, cached_out_w_);
    }

    Tensor3D backward(const Tensor3D& d_out) {
        if (d_out.channels() != out_channels_ ||
            d_out.height() != cached_out_h_ ||
            d_out.width() != cached_out_w_) {
            throw std::invalid_argument("Conv2D::backward d_out shape mismatch");
        }
        const std::size_t num_patches = cached_out_h_ * cached_out_w_;
        Matrix dy_mat(out_channels_, num_patches, 0.0);
        for (std::size_t oc = 0; oc < out_channels_; ++oc) {
            double* dy_row = dy_mat.row_ptr(oc);
            double bias_sum = 0.0;
            for (std::size_t col = 0; col < num_patches; ++col) {
                const double g = d_out.data()[oc * num_patches + col];
                dy_row[col] = g;
                bias_sum += g;
            }
            grad_b_[oc] += bias_sum;
        }

        const Matrix dw = Matrix::matmul(dy_mat, cached_x_col_.transpose());
        for (std::size_t i = 0; i < grad_w_.size(); ++i) {
            grad_w_.data()[i] += dw.data()[i];
        }

        const Matrix dx_col = Matrix::matmul(weights_.transpose(), dy_mat);
        return col2im(dx_col, cached_in_h_, cached_in_w_, cached_out_h_, cached_out_w_);
    }

    void zero_grad() {
        grad_w_.fill(0.0);
        std::fill(grad_b_.begin(), grad_b_.end(), 0.0);
    }

    void scale_grads(double factor) {
        for (double& g : grad_w_.data()) {
            g *= factor;
        }
        for (double& g : grad_b_) {
            g *= factor;
        }
    }

    void step(Optimizer& w_opt, Optimizer& b_opt) {
        w_opt.step(weights_, grad_w_);
        b_opt.step(biases_, grad_b_);
    }

    Matrix& weights() { return weights_; }
    const Matrix& weights() const { return weights_; }
    std::vector<double>& biases() { return biases_; }
    const std::vector<double>& biases() const { return biases_; }
    const Matrix& grad_w() const { return grad_w_; }
    const std::vector<double>& grad_b() const { return grad_b_; }
    std::size_t out_channels() const { return out_channels_; }
    std::size_t kernel_size() const { return kernel_size_; }

private:
    Matrix im2col(const Tensor3D& input, std::size_t& out_h, std::size_t& out_w) const {
        if (input.channels() != in_channels_) {
            throw std::invalid_argument("Conv2D input channel mismatch");
        }
        const std::size_t padded_h = input.height() + 2 * padding_;
        const std::size_t padded_w = input.width() + 2 * padding_;
        if (padded_h < kernel_size_ || padded_w < kernel_size_) {
            throw std::invalid_argument("Conv2D input smaller than kernel");
        }
        out_h = (padded_h - kernel_size_) / stride_ + 1;
        out_w = (padded_w - kernel_size_) / stride_ + 1;

        const std::size_t num_patches = out_h * out_w;
        Matrix col(patch_size_, num_patches, 0.0);
        const auto in_h_s = static_cast<std::ptrdiff_t>(input.height());
        const auto in_w_s = static_cast<std::ptrdiff_t>(input.width());
        const auto pad_s = static_cast<std::ptrdiff_t>(padding_);

        for (std::size_t ic = 0; ic < in_channels_; ++ic) {
            for (std::size_t kh = 0; kh < kernel_size_; ++kh) {
                for (std::size_t kw = 0; kw < kernel_size_; ++kw) {
                    const std::size_t row = (ic * kernel_size_ + kh) * kernel_size_ + kw;
                    double* col_row = col.row_ptr(row);
                    for (std::size_t oh = 0; oh < out_h; ++oh) {
                        const auto ih = static_cast<std::ptrdiff_t>(oh * stride_ + kh) - pad_s;
                        for (std::size_t ow = 0; ow < out_w; ++ow) {
                            const auto iw = static_cast<std::ptrdiff_t>(ow * stride_ + kw) - pad_s;
                            if (ih >= 0 && ih < in_h_s && iw >= 0 && iw < in_w_s) {
                                col_row[oh * out_w + ow] =
                                    input(ic, static_cast<std::size_t>(ih), static_cast<std::size_t>(iw));
                            }
                        }
                    }
                }
            }
        }
        return col;
    }

    Tensor3D mat_to_output(const Matrix& y_mat, std::size_t out_h, std::size_t out_w) const {
        const std::size_t num_patches = out_h * out_w;
        Tensor3D out(out_channels_, out_h, out_w, 0.0);
        for (std::size_t oc = 0; oc < out_channels_; ++oc) {
            const double* y_row = y_mat.row_ptr(oc);
            const double b = biases_[oc];
            for (std::size_t col = 0; col < num_patches; ++col) {
                out.data()[oc * num_patches + col] = y_row[col] + b;
            }
        }
        return out;
    }

    Tensor3D col2im(const Matrix& col,
                    std::size_t in_h,
                    std::size_t in_w,
                    std::size_t out_h,
                    std::size_t out_w) const {
        Tensor3D d_in(in_channels_, in_h, in_w, 0.0);
        const auto in_h_s = static_cast<std::ptrdiff_t>(in_h);
        const auto in_w_s = static_cast<std::ptrdiff_t>(in_w);
        const auto pad_s = static_cast<std::ptrdiff_t>(padding_);

        for (std::size_t ic = 0; ic < in_channels_; ++ic) {
            for (std::size_t kh = 0; kh < kernel_size_; ++kh) {
                for (std::size_t kw = 0; kw < kernel_size_; ++kw) {
                    const std::size_t row = (ic * kernel_size_ + kh) * kernel_size_ + kw;
                    const double* col_row = col.row_ptr(row);
                    for (std::size_t oh = 0; oh < out_h; ++oh) {
                        const auto ih = static_cast<std::ptrdiff_t>(oh * stride_ + kh) - pad_s;
                        for (std::size_t ow = 0; ow < out_w; ++ow) {
                            const auto iw = static_cast<std::ptrdiff_t>(ow * stride_ + kw) - pad_s;
                            if (ih >= 0 && ih < in_h_s && iw >= 0 && iw < in_w_s) {
                                d_in(ic, static_cast<std::size_t>(ih), static_cast<std::size_t>(iw)) +=
                                    col_row[oh * out_w + ow];
                            }
                        }
                    }
                }
            }
        }
        return d_in;
    }

    std::size_t in_channels_;
    std::size_t out_channels_;
    std::size_t kernel_size_;
    std::size_t stride_;
    std::size_t padding_;
    std::size_t patch_size_;
    Matrix weights_;
    std::vector<double> biases_;
    Matrix grad_w_;
    std::vector<double> grad_b_;

    Matrix cached_x_col_;
    std::size_t cached_in_h_ = 0;
    std::size_t cached_in_w_ = 0;
    std::size_t cached_out_h_ = 0;
    std::size_t cached_out_w_ = 0;
};

class MaxPool2D {
public:
    explicit MaxPool2D(std::size_t pool_size = 2) : pool_size_(pool_size) {
        if (pool_size_ == 0) {
            throw std::invalid_argument("pool_size must be greater than zero");
        }
    }

    Tensor3D forward_const(const Tensor3D& input) const {
        if (input.height() < pool_size_ || input.width() < pool_size_) {
            throw std::invalid_argument("MaxPool2D input smaller than pool_size");
        }
        const std::size_t out_h = input.height() / pool_size_;
        const std::size_t out_w = input.width() / pool_size_;
        Tensor3D out(input.channels(), out_h, out_w, 0.0);

        for (std::size_t c = 0; c < input.channels(); ++c) {
            for (std::size_t oh = 0; oh < out_h; ++oh) {
                for (std::size_t ow = 0; ow < out_w; ++ow) {
                    double best = -std::numeric_limits<double>::infinity();
                    for (std::size_t ph = 0; ph < pool_size_; ++ph) {
                        for (std::size_t pw = 0; pw < pool_size_; ++pw) {
                            const double v = input(c, oh * pool_size_ + ph, ow * pool_size_ + pw);
                            if (v > best) {
                                best = v;
                            }
                        }
                    }
                    out(c, oh, ow) = best;
                }
            }
        }
        return out;
    }

    Tensor3D forward(const Tensor3D& input) {
        if (input.height() < pool_size_ || input.width() < pool_size_) {
            throw std::invalid_argument("MaxPool2D input smaller than pool_size");
        }
        cached_c_ = input.channels();
        cached_in_h_ = input.height();
        cached_in_w_ = input.width();
        const std::size_t out_h = cached_in_h_ / pool_size_;
        const std::size_t out_w = cached_in_w_ / pool_size_;

        Tensor3D out(cached_c_, out_h, out_w, 0.0);
        argmax_idx_.assign(out.size(), 0);

        for (std::size_t c = 0; c < cached_c_; ++c) {
            for (std::size_t oh = 0; oh < out_h; ++oh) {
                for (std::size_t ow = 0; ow < out_w; ++ow) {
                    double best = -std::numeric_limits<double>::infinity();
                    std::size_t best_flat = 0;
                    for (std::size_t ph = 0; ph < pool_size_; ++ph) {
                        for (std::size_t pw = 0; pw < pool_size_; ++pw) {
                            const std::size_t ih = oh * pool_size_ + ph;
                            const std::size_t iw = ow * pool_size_ + pw;
                            const std::size_t flat = (c * cached_in_h_ + ih) * cached_in_w_ + iw;
                            const double v = input.data()[flat];
                            if (v > best) {
                                best = v;
                                best_flat = flat;
                            }
                        }
                    }
                    const std::size_t out_flat = (c * out_h + oh) * out_w + ow;
                    out.data()[out_flat] = best;
                    argmax_idx_[out_flat] = best_flat;
                }
            }
        }
        return out;
    }

    Tensor3D backward(const Tensor3D& d_out) const {
        if (d_out.size() != argmax_idx_.size()) {
            throw std::invalid_argument("MaxPool2D::backward d_out shape mismatch");
        }
        Tensor3D d_in(cached_c_, cached_in_h_, cached_in_w_, 0.0);
        for (std::size_t i = 0; i < argmax_idx_.size(); ++i) {
            d_in.data()[argmax_idx_[i]] += d_out.data()[i];
        }
        return d_in;
    }

private:
    std::size_t pool_size_;
    std::size_t cached_c_ = 0;
    std::size_t cached_in_h_ = 0;
    std::size_t cached_in_w_ = 0;
    std::vector<std::size_t> argmax_idx_;
};

class SimpleCNN {
public:
    SimpleCNN(std::size_t in_channels,
              std::size_t in_height,
              std::size_t in_width,
              std::size_t num_filters,
              std::size_t kernel_size,
              std::size_t pool_size,
              std::size_t num_classes,
              unsigned int seed = 42)
        : in_channels_(in_channels),
          in_height_(in_height),
          in_width_(in_width),
          num_classes_(num_classes),
          seed_(seed),
          conv_(in_channels, num_filters, kernel_size, 1, kernel_size / 2, seed),
          pool_(pool_size) {
        if (num_classes_ == 0) {
            throw std::invalid_argument("num_classes must be greater than zero");
        }
        const std::size_t pad = kernel_size / 2;
        const std::size_t conv_h = in_height_ + 2 * pad - kernel_size + 1;
        const std::size_t conv_w = in_width_ + 2 * pad - kernel_size + 1;
        if (conv_h < pool_size || conv_w < pool_size) {
            throw std::invalid_argument("input spatial size too small for pool_size");
        }
        pool_h_ = conv_h / pool_size;
        pool_w_ = conv_w / pool_size;
        flat_size_ = num_filters * pool_h_ * pool_w_;

        dense_w_ = Matrix(num_classes_, flat_size_, 0.0);
        dense_b_.assign(num_classes_, 0.0);
        std::mt19937 gen(seed_ + 1);
        const double limit = std::sqrt(6.0 / static_cast<double>(flat_size_ + num_classes_));
        std::uniform_real_distribution<double> dist(-limit, limit);
        for (double& w : dense_w_.data()) {
            w = dist(gen);
        }
    }

    void fit(const std::vector<Tensor3D>& X,
             const std::vector<std::size_t>& y,
             const Optimizer& optimizer_template,
             std::size_t epochs,
             std::size_t batch_size = 4,
             bool shuffle = true) {
        if (X.empty() || X.size() != y.size()) {
            throw std::invalid_argument("X and y must be non-empty and have the same size");
        }
        if (epochs == 0 || batch_size == 0) {
            throw std::invalid_argument("epochs and batch_size must be greater than zero");
        }
        for (std::size_t i = 0; i < X.size(); ++i) {
            validate_input(X[i]);
            if (y[i] >= num_classes_) {
                throw std::out_of_range("label index out of range");
            }
        }

        auto conv_w_opt = optimizer_template.clone();
        auto conv_b_opt = optimizer_template.clone();
        auto dense_w_opt = optimizer_template.clone();
        auto dense_b_opt = optimizer_template.clone();

        Matrix grad_dw(num_classes_, flat_size_, 0.0);
        std::vector<double> grad_db(num_classes_, 0.0);
        std::vector<std::size_t> order(X.size());
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 gen(seed_);

        loss_history_.clear();
        loss_history_.reserve(epochs);
        accuracy_history_.clear();
        accuracy_history_.reserve(epochs);

        constexpr double kEps = 1e-15;
        for (std::size_t e = 0; e < epochs; ++e) {
            if (shuffle) {
                std::shuffle(order.begin(), order.end(), gen);
            }
            double total_loss = 0.0;
            std::size_t correct = 0;

            for (std::size_t start = 0; start < X.size(); start += batch_size) {
                const std::size_t end = std::min(start + batch_size, X.size());
                const double inv_batch = 1.0 / static_cast<double>(end - start);

                conv_.zero_grad();
                grad_dw.fill(0.0);
                std::fill(grad_db.begin(), grad_db.end(), 0.0);

                for (std::size_t p = start; p < end; ++p) {
                    const std::size_t idx = order[p];
                    const Tensor3D conv_out = conv_.forward(X[idx]);
                    Tensor3D relu_out = conv_out;
                    for (double& v : relu_out.data()) {
                        if (v < 0.0) {
                            v = 0.0;
                        }
                    }
                    const Tensor3D pool_out = pool_.forward(relu_out);

                    std::vector<double> logits = Matrix::matvec(dense_w_, pool_out.data());
                    for (std::size_t c = 0; c < num_classes_; ++c) {
                        logits[c] += dense_b_[c];
                    }
                    const std::vector<double> probs = softmax(logits);
                    const std::size_t label = y[idx];
                    const auto pred = static_cast<std::size_t>(
                        std::max_element(probs.begin(), probs.end()) - probs.begin());
                    if (pred == label) {
                        ++correct;
                    }
                    total_loss += -std::log(std::max(probs[label], kEps));

                    // Softmax + Cross-Entropy gradient
                    std::vector<double> d_logits = probs;
                    d_logits[label] -= 1.0;

                    for (std::size_t c = 0; c < num_classes_; ++c) {
                        grad_db[c] += d_logits[c];
                        double* gw_row = grad_dw.row_ptr(c);
                        for (std::size_t f = 0; f < flat_size_; ++f) {
                            gw_row[f] += d_logits[c] * pool_out.data()[f];
                        }
                    }

                    Tensor3D d_pool(pool_out.channels(), pool_h_, pool_w_, 0.0);
                    for (std::size_t c = 0; c < num_classes_; ++c) {
                        const double* w_row = dense_w_.row_ptr(c);
                        const double dl = d_logits[c];
                        for (std::size_t f = 0; f < flat_size_; ++f) {
                            d_pool.data()[f] += w_row[f] * dl;
                        }
                    }

                    Tensor3D d_relu = pool_.backward(d_pool);
                    for (std::size_t i = 0; i < d_relu.size(); ++i) {
                        if (conv_out.data()[i] <= 0.0) {
                            d_relu.data()[i] = 0.0;
                        }
                    }
                    (void)conv_.backward(d_relu);
                }

                conv_.scale_grads(inv_batch);
                for (double& g : grad_dw.data()) {
                    g *= inv_batch;
                }
                for (double& g : grad_db) {
                    g *= inv_batch;
                }
                conv_.step(*conv_w_opt, *conv_b_opt);
                dense_w_opt->step(dense_w_, grad_dw);
                dense_b_opt->step(dense_b_, grad_db);
            }
            last_loss_ = total_loss / static_cast<double>(X.size());
            loss_history_.push_back(last_loss_);
            accuracy_history_.push_back(static_cast<double>(correct) / static_cast<double>(X.size()));
        }
    }

    std::vector<double> predict_proba(const Tensor3D& input) const {
        validate_input(input);
        Tensor3D act = conv_.forward_const(input);
        for (double& v : act.data()) {
            if (v < 0.0) {
                v = 0.0;
            }
        }
        const Tensor3D pooled = pool_.forward_const(act);
        std::vector<double> logits = Matrix::matvec(dense_w_, pooled.data());
        for (std::size_t c = 0; c < num_classes_; ++c) {
            logits[c] += dense_b_[c];
        }
        return softmax(logits);
    }

    std::size_t predict(const Tensor3D& input) const {
        const auto probs = predict_proba(input);
        return static_cast<std::size_t>(std::max_element(probs.begin(), probs.end()) - probs.begin());
    }

    std::vector<std::size_t> predict(const std::vector<Tensor3D>& X) const {
        std::vector<std::size_t> preds;
        preds.reserve(X.size());
        for (const auto& img : X) {
            preds.push_back(predict(img));
        }
        return preds;
    }

    double last_loss() const { return last_loss_; }
    const std::vector<double>& loss_history() const { return loss_history_; }
    const std::vector<double>& accuracy_history() const { return accuracy_history_; }
    const Conv2D& conv() const { return conv_; }

private:
    void validate_input(const Tensor3D& input) const {
        if (input.channels() != in_channels_ ||
            input.height() != in_height_ ||
            input.width() != in_width_) {
            throw std::invalid_argument("SimpleCNN input shape mismatch");
        }
    }

    static std::vector<double> softmax(const std::vector<double>& logits) {
        double max_z = -std::numeric_limits<double>::infinity();
        for (double z : logits) {
            if (z > max_z) {
                max_z = z;
            }
        }
        std::vector<double> probs(logits.size(), 0.0);
        double sum = 0.0;
        for (std::size_t i = 0; i < logits.size(); ++i) {
            probs[i] = std::exp(logits[i] - max_z);
            sum += probs[i];
        }
        for (double& p : probs) {
            p /= sum;
        }
        return probs;
    }

    std::size_t in_channels_;
    std::size_t in_height_;
    std::size_t in_width_;
    std::size_t num_classes_;
    unsigned int seed_;
    Conv2D conv_;
    MaxPool2D pool_;
    std::size_t pool_h_ = 0;
    std::size_t pool_w_ = 0;
    std::size_t flat_size_ = 0;
    Matrix dense_w_;
    std::vector<double> dense_b_;
    double last_loss_ = 0.0;
    std::vector<double> loss_history_;
    std::vector<double> accuracy_history_;
};

} // namespace ml

#endif // ML_CNN_HPP
