#ifndef ML_MLP_HPP
#define ML_MLP_HPP

#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace ml {

class MLP {
public:
    MLP(std::size_t num_inputs,
        std::size_t num_hidden,
        std::size_t num_outputs,
        unsigned int seed = 42)
        : num_inputs_(num_inputs),
          num_hidden_(num_hidden),
          num_outputs_(num_outputs) {
        if (num_inputs_ == 0 || num_hidden_ == 0 || num_outputs_ == 0) {
            throw std::invalid_argument("layer dimensions must be greater than zero");
        }
        std::mt19937 gen(seed);
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        w1_ = random_matrix(num_inputs_, num_hidden_, gen, dist);
        b1_.assign(num_hidden_, 0.0);
        w2_ = random_matrix(num_hidden_, num_outputs_, gen, dist);
        b2_.assign(num_outputs_, 0.0);
    }

    void fit(const std::vector<std::vector<double>>& X,
             const std::vector<std::vector<double>>& y,
             double learning_rate,
             std::size_t epochs) {
        if (X.empty() || X.size() != y.size()) {
            throw std::invalid_argument("X and y must be non-empty and have the same size");
        }
        if (learning_rate <= 0.0) {
            throw std::invalid_argument("learning_rate must be positive");
        }
        if (epochs == 0) {
            throw std::invalid_argument("epochs must be greater than zero");
        }
        for (std::size_t s = 0; s < X.size(); ++s) {
            if (X[s].size() != num_inputs_) {
                throw std::invalid_argument("input sample width does not match num_inputs");
            }
            if (y[s].size() != num_outputs_) {
                throw std::invalid_argument("target sample width does not match num_outputs");
            }
        }

        std::vector<double> hidden(num_hidden_);
        std::vector<double> output(num_outputs_);
        std::vector<double> delta2(num_outputs_);
        std::vector<double> delta1(num_hidden_);

        for (std::size_t e = 0; e < epochs; ++e) {
            double total_sq_error = 0.0;
            for (std::size_t s = 0; s < X.size(); ++s) {
                forward(X[s], hidden, output);

                for (std::size_t k = 0; k < num_outputs_; ++k) {
                    const double diff = output[k] - y[s][k];
                    total_sq_error += diff * diff;
                    delta2[k] = diff * d_sigmoid(output[k]);
                }

                for (std::size_t j = 0; j < num_hidden_; ++j) {
                    double err = 0.0;
                    for (std::size_t k = 0; k < num_outputs_; ++k) {
                        err += delta2[k] * w2_[j][k];
                    }
                    delta1[j] = err * d_sigmoid(hidden[j]);
                }

                for (std::size_t k = 0; k < num_outputs_; ++k) {
                    b2_[k] -= learning_rate * delta2[k];
                }
                for (std::size_t j = 0; j < num_hidden_; ++j) {
                    for (std::size_t k = 0; k < num_outputs_; ++k) {
                        w2_[j][k] -= learning_rate * delta2[k] * hidden[j];
                    }
                }

                for (std::size_t j = 0; j < num_hidden_; ++j) {
                    b1_[j] -= learning_rate * delta1[j];
                }
                for (std::size_t i = 0; i < num_inputs_; ++i) {
                    for (std::size_t j = 0; j < num_hidden_; ++j) {
                        w1_[i][j] -= learning_rate * delta1[j] * X[s][i];
                    }
                }
            }
            last_loss_ = total_sq_error / static_cast<double>(X.size() * num_outputs_);
        }
    }

    std::vector<double> predict(const std::vector<double>& x) const {
        if (x.size() != num_inputs_) {
            throw std::invalid_argument("input feature dimension does not match num_inputs");
        }
        std::vector<double> hidden(num_hidden_);
        std::vector<double> output(num_outputs_);
        forward(x, hidden, output);
        return output;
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

    void print_weights(std::ostream& os = std::cout) const {
        print_layer("L1", w1_, b1_, os);
        print_layer("L2", w2_, b2_, os);
    }

private:
    using Matrix = std::vector<std::vector<double>>;

    static double sigmoid(double x) {
        if (x >= 0.0) {
            return 1.0 / (1.0 + std::exp(-x));
        }
        const double e = std::exp(x);
        return e / (1.0 + e);
    }

    static double d_sigmoid(double activated) {
        return activated * (1.0 - activated);
    }

    static Matrix random_matrix(std::size_t rows,
                                std::size_t cols,
                                std::mt19937& gen,
                                std::uniform_real_distribution<double>& dist) {
        Matrix mat(rows, std::vector<double>(cols));
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t j = 0; j < cols; ++j) {
                mat[i][j] = dist(gen);
            }
        }
        return mat;
    }

    void forward(const std::vector<double>& x,
                 std::vector<double>& hidden,
                 std::vector<double>& output) const {
        for (std::size_t j = 0; j < num_hidden_; ++j) {
            double z = b1_[j];
            for (std::size_t i = 0; i < num_inputs_; ++i) {
                z += w1_[i][j] * x[i];
            }
            hidden[j] = sigmoid(z);
        }
        for (std::size_t k = 0; k < num_outputs_; ++k) {
            double z = b2_[k];
            for (std::size_t j = 0; j < num_hidden_; ++j) {
                z += w2_[j][k] * hidden[j];
            }
            output[k] = sigmoid(z);
        }
    }

    static void print_layer(const char* name,
                            const Matrix& w,
                            const std::vector<double>& b,
                            std::ostream& os) {
        os << name << " weights:\n";
        for (const auto& row : w) {
            for (double v : row) {
                os << v << ", ";
            }
            os << '\n';
        }
        os << name << " biases:\n";
        for (double v : b) {
            os << v << ", ";
        }
        os << '\n';
    }

    std::size_t num_inputs_;
    std::size_t num_hidden_;
    std::size_t num_outputs_;
    Matrix w1_;
    std::vector<double> b1_;
    Matrix w2_;
    std::vector<double> b2_;
    double last_loss_ = 0.0;
};

} // namespace ml

#endif // ML_MLP_HPP
