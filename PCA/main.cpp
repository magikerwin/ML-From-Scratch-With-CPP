#include "PCA/pca.hpp"

#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(42);
    std::normal_distribution<double> z1_dist(0.0, 3.0);
    std::normal_distribution<double> z2_dist(0.0, 1.2);
    std::normal_distribution<double> noise_dist(0.0, 0.12);

    constexpr std::size_t kSamples = 120;
    std::vector<std::vector<double>> X;
    X.reserve(kSamples);
    for (std::size_t i = 0; i < kSamples; ++i) {
        const double z1 = z1_dist(rng);
        const double z2 = z2_dist(rng);
        X.push_back({
            1.2 * z1 + 0.3 * z2 + noise_dist(rng),
            -0.8 * z1 + 0.9 * z2 + noise_dist(rng),
            0.5 * z1 + 1.1 * z2 + noise_dist(rng),
            -1.0 * z1 - 0.4 * z2 + noise_dist(rng),
        });
    }

    ml::PCA pca(2);
    const auto Z = pca.fit_transform(X);
    const auto X_hat = pca.inverse_transform(Z);

    double mse = 0.0;
    for (std::size_t i = 0; i < X.size(); ++i) {
        for (std::size_t j = 0; j < X[i].size(); ++j) {
            const double diff = X[i][j] - X_hat[i][j];
            mse += diff * diff;
        }
    }
    mse /= static_cast<double>(X.size());

    const auto& ratios = pca.explained_variance_ratio();
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Explained variance ratio: PC1=" << ratios[0]
              << ", PC2=" << ratios[1]
              << " (cumulative=" << (ratios[0] + ratios[1]) * 100.0 << "%)\n";
    std::cout << "Mean squared reconstruction error per sample: " << mse << '\n';
    return 0;
}
