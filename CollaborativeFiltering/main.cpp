/*
Collaborative Filtering via Matrix Factorization with user/item biases,
shuffled SGD, and L2 regularization:
    r_hat(u, i) = mu + b_u + b_i + p_u^T q_i
*/

#include "collaborative_filtering.hpp"

#include <iostream>
#include <vector>

int main() {
    // Two clear user clusters (0..1 prefer items 0..1; 2..3 prefer items 2..3)
    const std::vector<ml::Rating> ratings = {
        {0, 0, 5.0}, {0, 1, 4.5}, {0, 2, 1.0},
        {1, 0, 4.8}, {1, 1, 5.0}, {1, 3, 1.2},
        {2, 0, 1.0}, {2, 2, 5.0}, {2, 3, 4.7},
        {3, 1, 1.2}, {3, 2, 4.8}, {3, 3, 5.0},
    };

    ml::MatrixFactorization model(4, 0.05, 0.02, 300, 42);
    model.fit(4, 4, ratings);

    std::cout << "train RMSE = " << model.rmse(ratings) << '\n';
    std::cout << "predicted rating (user 0, item 3) = " << model.predict(0, 3) << '\n';
    std::cout << "predicted rating (user 2, item 1) = " << model.predict(2, 1) << '\n';

    const auto recs = model.recommend_top_k(0, 1, {0, 1, 2});
    std::cout << "top unseen recommendation for user 0 = item " << recs[0] << '\n';
    return 0;
}
