#ifndef ML_MLP_HPP
#define ML_MLP_HPP

#include "ml/matrix.hpp"
#include "ml/optimizers.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ml {

enum class Activation {
    Sigmoid,
    ReLU,
    Tanh,
    Softmax,
    Linear,
};

enum class Loss {
    MSE,
    CrossEntropy,
};

class MLP {
public:
    // Backward-compatible 2-layer sigmoid MLP with uniform [-1, 1] init
    MLP(std::size_t num_inputs,
        std::size_t num_hidden,
        std::size_t num_outputs,
        unsigned int seed = 42)
        : seed_(seed), loss_(Loss::MSE) {
        if (num_inputs == 0 || num_hidden == 0 || num_outputs == 0) {
            throw std::invalid_argument("layer dimensions must be greater than zero");
        }
        std::mt19937 gen(seed_);
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        layers_.push_back(make_layer(num_inputs, num_hidden, Activation::Sigmoid, false, gen, dist));
        layers_.push_back(make_layer(num_hidden, num_outputs, Activation::Sigmoid, false, gen, dist));
    }

    MLP(const std::vector<std::size_t>& layer_sizes,
        const std::vector<Activation>& activations,
        Loss loss = Loss::MSE,
        unsigned int seed = 42)
        : seed_(seed), loss_(loss) {
        if (layer_sizes.size() < 2) {
            throw std::invalid_argument("layer_sizes must contain at least input and output sizes");
        }
        if (activations.size() != layer_sizes.size() - 1) {
            throw std::invalid_argument("activations size must equal layer_sizes.size() - 1");
        }
        for (std::size_t sz : layer_sizes) {
            if (sz == 0) {
                throw std::invalid_argument("all layer sizes must be greater than zero");
            }
        }
        if (loss_ == Loss::CrossEntropy && activations.back() != Activation::Softmax) {
            throw std::invalid_argument("CrossEntropy loss requires Softmax output activation");
        }
        for (std::size_t i = 0; i + 1 < activations.size(); ++i) {
            if (activations[i] == Activation::Softmax) {
                throw std::invalid_argument("Softmax is only supported on the output layer");
            }
        }

        std::mt19937 gen(seed_);
        std::uniform_real_distribution<double> unused_dist(-1.0, 1.0);
        layers_.reserve(activations.size());
        for (std::size_t i = 0; i < activations.size(); ++i) {
            layers_.push_back(
                make_layer(layer_sizes[i], layer_sizes[i + 1], activations[i], true, gen, unused_dist));
        }
    }

    void fit(const std::vector<std::vector<double>>& X,
             const std::vector<std::vector<double>>& y,
             double learning_rate,
             std::size_t epochs,
             std::size_t batch_size = 1,
             bool shuffle = true) {
        if (learning_rate <= 0.0) {
            throw std::invalid_argument("learning_rate must be positive");
        }
        SGD sgd(learning_rate, 0.0, 0.0);
        fit(X, y, sgd, epochs, batch_size, shuffle);
    }

    void fit(const std::vector<std::vector<double>>& X,
             const std::vector<std::vector<double>>& y,
             const Optimizer& optimizer_template,
             std::size_t epochs,
             std::size_t batch_size = 1,
             bool shuffle = true) {
        if (X.empty() || X.size() != y.size()) {
            throw std::invalid_argument("X and y must be non-empty and have the same size");
        }
        if (epochs == 0) {
            throw std::invalid_argument("epochs must be greater than zero");
        }
        if (batch_size == 0) {
            throw std::invalid_argument("batch_size must be greater than zero");
        }
        const std::size_t num_inputs = layers_.front().w.rows();
        const std::size_t num_outputs = layers_.back().w.cols();
        for (std::size_t s = 0; s < X.size(); ++s) {
            if (X[s].size() != num_inputs) {
                throw std::invalid_argument("input sample width does not match num_inputs");
            }
            if (y[s].size() != num_outputs) {
                throw std::invalid_argument("target sample width does not match num_outputs");
            }
        }

        const std::size_t num_layers = layers_.size();
        std::vector<std::unique_ptr<Optimizer>> w_opts;
        std::vector<std::unique_ptr<Optimizer>> b_opts;
        w_opts.reserve(num_layers);
        b_opts.reserve(num_layers);

        std::vector<Matrix> grad_w;
        std::vector<std::vector<double>> grad_b;
        std::vector<std::vector<double>> activations(num_layers + 1);
        std::vector<std::vector<double>> deltas(num_layers);
        grad_w.reserve(num_layers);
        grad_b.reserve(num_layers);
        for (std::size_t l = 0; l < num_layers; ++l) {
            w_opts.push_back(optimizer_template.clone());
            b_opts.push_back(optimizer_template.clone());
            grad_w.emplace_back(layers_[l].w.rows(), layers_[l].w.cols(), 0.0);
            grad_b.emplace_back(layers_[l].b.size(), 0.0);
            activations[l + 1].resize(layers_[l].b.size(), 0.0);
            deltas[l].resize(layers_[l].b.size(), 0.0);
        }

        std::vector<std::size_t> order(X.size());
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 gen(seed_);

        loss_history_.clear();
        loss_history_.reserve(epochs);
        constexpr double kEps = 1e-15;
        for (std::size_t e = 0; e < epochs; ++e) {
            if (shuffle) {
                std::shuffle(order.begin(), order.end(), gen);
            }
            double total_loss = 0.0;

            for (std::size_t start = 0; start < X.size(); start += batch_size) {
                const std::size_t end = std::min(start + batch_size, X.size());
                const auto cur_batch = static_cast<double>(end - start);

                for (std::size_t l = 0; l < num_layers; ++l) {
                    grad_w[l].fill(0.0);
                    std::fill(grad_b[l].begin(), grad_b[l].end(), 0.0);
                }

                for (std::size_t p = start; p < end; ++p) {
                    const std::size_t s = order[p];
                    activations[0] = X[s];
                    for (std::size_t l = 0; l < num_layers; ++l) {
                        forward_layer(layers_[l], activations[l], activations[l + 1]);
                    }

                    // Output layer loss and delta
                    const std::size_t last = num_layers - 1;
                    const auto& out = activations[num_layers];
                    if (loss_ == Loss::CrossEntropy) {
                        for (std::size_t k = 0; k < num_outputs; ++k) {
                            const double prob = std::max(out[k], kEps);
                            total_loss += -y[s][k] * std::log(prob);
                            // Simplified CrossEntropy + Softmax gradient
                            deltas[last][k] = out[k] - y[s][k];
                        }
                    } else {
                        for (std::size_t k = 0; k < num_outputs; ++k) {
                            const double diff = out[k] - y[s][k];
                            total_loss += diff * diff;
                            deltas[last][k] =
                                diff * activation_derivative(layers_[last].activation, out[k]);
                        }
                    }

                    // Backpropagate hidden layers
                    for (std::size_t l = last; l > 0; --l) {
                        const auto& next_w = layers_[l].w;
                        const auto& next_delta = deltas[l];
                        const auto& cur_act = activations[l];
                        const std::size_t cur_size = layers_[l - 1].b.size();
                        const std::size_t next_size = layers_[l].b.size();
                        for (std::size_t i = 0; i < cur_size; ++i) {
                            const double* w_row = next_w.row_ptr(i);
                            double err = 0.0;
                            for (std::size_t j = 0; j < next_size; ++j) {
                                err += w_row[j] * next_delta[j];
                            }
                            deltas[l - 1][i] =
                                err * activation_derivative(layers_[l - 1].activation, cur_act[i]);
                        }
                    }

                    // Accumulate gradients for this sample
                    for (std::size_t l = 0; l < num_layers; ++l) {
                        const std::size_t in_size = layers_[l].w.rows();
                        const std::size_t out_size = layers_[l].w.cols();
                        for (std::size_t j = 0; j < out_size; ++j) {
                            grad_b[l][j] += deltas[l][j];
                        }
                        for (std::size_t i = 0; i < in_size; ++i) {
                            double* gw_row = grad_w[l].row_ptr(i);
                            const double ai = activations[l][i];
                            for (std::size_t j = 0; j < out_size; ++j) {
                                gw_row[j] += ai * deltas[l][j];
                            }
                        }
                    }
                }

                // Average gradients over mini-batch and step each layer's optimizers
                const double inv_batch = 1.0 / cur_batch;
                for (std::size_t l = 0; l < num_layers; ++l) {
                    for (double& g : grad_w[l].data()) {
                        g *= inv_batch;
                    }
                    for (double& g : grad_b[l]) {
                        g *= inv_batch;
                    }
                    w_opts[l]->step(layers_[l].w, grad_w[l]);
                    b_opts[l]->step(layers_[l].b, grad_b[l]);
                }
            }

            if (loss_ == Loss::CrossEntropy) {
                last_loss_ = total_loss / static_cast<double>(X.size());
            } else {
                last_loss_ = total_loss / static_cast<double>(X.size() * num_outputs);
            }
            loss_history_.push_back(last_loss_);
        }
    }

    std::vector<double> predict(const std::vector<double>& x) const {
        if (x.size() != layers_.front().w.rows()) {
            throw std::invalid_argument("input feature dimension does not match num_inputs");
        }
        std::vector<double> current = x;
        std::vector<double> next;
        for (const auto& layer : layers_) {
            next.resize(layer.b.size());
            forward_layer(layer, current, next);
            current.swap(next);
        }
        return current;
    }

    std::vector<std::vector<double>> predict(const std::vector<std::vector<double>>& X) const {
        std::vector<std::vector<double>> preds;
        preds.reserve(X.size());
        for (const auto& row : X) {
            preds.push_back(predict(row));
        }
        return preds;
    }

    double last_loss() const { return last_loss_; }
    const std::vector<double>& loss_history() const { return loss_history_; }

    void print_weights(std::ostream& os = std::cout) const {
        for (std::size_t l = 0; l < layers_.size(); ++l) {
            const std::string name = "L" + std::to_string(l + 1);
            os << name << " weights:\n";
            for (std::size_t i = 0; i < layers_[l].w.rows(); ++i) {
                for (std::size_t j = 0; j < layers_[l].w.cols(); ++j) {
                    os << layers_[l].w(i, j) << ", ";
                }
                os << '\n';
            }
            os << name << " biases:\n";
            for (double v : layers_[l].b) {
                os << v << ", ";
            }
            os << '\n';
        }
    }

private:
    struct Layer {
        Matrix w;
        std::vector<double> b;
        Activation activation = Activation::Sigmoid;
    };

    static Layer make_layer(std::size_t fan_in,
                            std::size_t fan_out,
                            Activation activation,
                            bool smart_init,
                            std::mt19937& gen,
                            std::uniform_real_distribution<double>& legacy_dist) {
        Layer layer;
        layer.w = Matrix(fan_in, fan_out, 0.0);
        layer.b.assign(fan_out, 0.0);
        layer.activation = activation;

        if (!smart_init) {
            for (double& v : layer.w.data()) {
                v = legacy_dist(gen);
            }
        } else if (activation == Activation::ReLU) {
            // He normal initialization for ReLU
            const double stddev = std::sqrt(2.0 / static_cast<double>(fan_in));
            std::normal_distribution<double> he_dist(0.0, stddev);
            for (double& v : layer.w.data()) {
                v = he_dist(gen);
            }
        } else {
            // Xavier/Glorot uniform initialization
            const double limit = std::sqrt(6.0 / static_cast<double>(fan_in + fan_out));
            std::uniform_real_distribution<double> xavier_dist(-limit, limit);
            for (double& v : layer.w.data()) {
                v = xavier_dist(gen);
            }
        }
        return layer;
    }

    static double sigmoid(double x) {
        if (x >= 0.0) {
            return 1.0 / (1.0 + std::exp(-x));
        }
        const double e = std::exp(x);
        return e / (1.0 + e);
    }

    static void forward_layer(const Layer& layer,
                              const std::vector<double>& input,
                              std::vector<double>& output) {
        const std::size_t in_size = layer.w.rows();
        const std::size_t out_size = layer.w.cols();
        for (std::size_t j = 0; j < out_size; ++j) {
            output[j] = layer.b[j];
        }
        for (std::size_t i = 0; i < in_size; ++i) {
            const double xi = input[i];
            const double* w_row = layer.w.row_ptr(i);
            for (std::size_t j = 0; j < out_size; ++j) {
                output[j] += xi * w_row[j];
            }
        }

        if (layer.activation == Activation::Softmax) {
            double max_z = -std::numeric_limits<double>::infinity();
            for (double z : output) {
                if (z > max_z) {
                    max_z = z;
                }
            }
            double sum_exp = 0.0;
            for (double& z : output) {
                z = std::exp(z - max_z);
                sum_exp += z;
            }
            for (double& p : output) {
                p /= sum_exp;
            }
            return;
        }

        for (double& z : output) {
            switch (layer.activation) {
                case Activation::Sigmoid:
                    z = sigmoid(z);
                    break;
                case Activation::ReLU:
                    z = z > 0.0 ? z : 0.0;
                    break;
                case Activation::Tanh:
                    z = std::tanh(z);
                    break;
                case Activation::Linear:
                    break;
                case Activation::Softmax:
                    break;
            }
        }
    }

    static double activation_derivative(Activation activation, double activated) {
        switch (activation) {
            case Activation::Sigmoid:
                return activated * (1.0 - activated);
            case Activation::ReLU:
                return activated > 0.0 ? 1.0 : 0.0;
            case Activation::Tanh:
                return 1.0 - activated * activated;
            case Activation::Linear:
                return 1.0;
            case Activation::Softmax:
                return 1.0;
        }
        return 1.0;
    }

    unsigned int seed_;
    Loss loss_;
    std::vector<Layer> layers_;
    double last_loss_ = 0.0;
    std::vector<double> loss_history_;
};

} // namespace ml

#endif // ML_MLP_HPP
