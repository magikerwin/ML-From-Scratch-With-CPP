#include "CollaborativeFiltering/collaborative_filtering.hpp"
#include "test_utils.hpp"

#include <algorithm>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

int main() {
    return ml_test::run_tests({
        {"low_rank_recovery_held_out_rmse", []() {
            constexpr std::size_t kUsers = 16;
            constexpr std::size_t kItems = 12;
            constexpr std::size_t kRank = 2;

            std::mt19937 gen(123);
            std::normal_distribution<double> factor_dist(0.0, 0.8);
            std::normal_distribution<double> bias_dist(0.0, 0.3);

            ml::Matrix true_p(kUsers, kRank);
            ml::Matrix true_q(kItems, kRank);
            for (double& v : true_p.data()) v = factor_dist(gen);
            for (double& v : true_q.data()) v = factor_dist(gen);
            std::vector<double> bu(kUsers), bi(kItems);
            for (double& v : bu) v = bias_dist(gen);
            for (double& v : bi) v = bias_dist(gen);

            std::vector<ml::Rating> all;
            for (std::size_t u = 0; u < kUsers; ++u) {
                for (std::size_t i = 0; i < kItems; ++i) {
                    double score = 3.0 + bu[u] + bi[i];
                    for (std::size_t f = 0; f < kRank; ++f) {
                        score += true_p(u, f) * true_q(i, f);
                    }
                    all.push_back({u, i, score});
                }
            }
            std::shuffle(all.begin(), all.end(), gen);
            const std::size_t split = (all.size() * 4) / 5;
            const std::vector<ml::Rating> train(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(split));
            const std::vector<ml::Rating> test(all.begin() + static_cast<std::ptrdiff_t>(split), all.end());

            ml::MatrixFactorization a(4, 0.02, 0.01, 400, 42);
            ml::MatrixFactorization b(4, 0.02, 0.01, 400, 42);
            a.fit(kUsers, kItems, train);
            b.fit(kUsers, kItems, train);

            CHECK(a.rmse(test) < 0.35);
            CHECK_NEAR(a.predict(0, 0), b.predict(0, 0), 1e-12);
        }},
        {"recommend_top_k_excludes_seen_and_ranks_best", []() {
            // Users 0,1 like items 0,1; users 2,3 like items 2,3
            const std::vector<ml::Rating> ratings = {
                {0, 0, 5.0}, {0, 1, 4.9}, {0, 2, 1.0}, {0, 3, 1.1},
                {1, 0, 5.0}, {1, 2, 1.0}, {1, 3, 1.0},
                {2, 0, 1.0}, {2, 1, 1.1}, {2, 2, 5.0}, {2, 3, 4.9},
                {3, 0, 1.0}, {3, 1, 1.0}, {3, 2, 4.8}, {3, 3, 5.0},
            };
            ml::MatrixFactorization model(3, 0.05, 0.02, 300, 7);
            model.fit(4, 4, ratings);

            const auto recs = model.recommend_top_k(1, 2, {0});
            CHECK(recs.size() == 2);
            CHECK(recs[0] == 1);
            CHECK(std::find(recs.begin(), recs.end(), 0) == recs.end());
        }},
        {"validation_errors", []() {
            CHECK_THROWS(std::invalid_argument, ml::MatrixFactorization(0));
            CHECK_THROWS(std::invalid_argument, ml::MatrixFactorization(4, 0.0));
            CHECK_THROWS(std::invalid_argument, ml::MatrixFactorization(4, 0.01, -0.1));
            CHECK_THROWS(std::invalid_argument, ml::MatrixFactorization(4, 0.01, 0.01, 0));

            ml::MatrixFactorization model(2);
            CHECK_THROWS(std::logic_error, (void)model.predict(0, 0));
            CHECK_THROWS(std::logic_error, (void)model.last_loss());
            CHECK_THROWS(std::invalid_argument, model.fit(0, 2, {{0, 0, 1.0}}));
            CHECK_THROWS(std::invalid_argument, model.fit(2, 2, {}));
            CHECK_THROWS(std::out_of_range, model.fit(2, 2, {{2, 0, 1.0}}));

            model.fit(2, 2, {{0, 0, 3.0}, {1, 1, 4.0}});
            CHECK_THROWS(std::out_of_range, (void)model.predict(2, 0));
            CHECK_THROWS(std::out_of_range, (void)model.recommend_top_k(2, 1));
            CHECK_THROWS(std::invalid_argument, (void)model.rmse({}));
        }},
    });
}
