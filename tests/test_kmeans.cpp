#include "k-means/kmeans.hpp"
#include "test_utils.hpp"

#include <cstddef>
#include <stdexcept>
#include <vector>

#ifndef ML_KMEANS_CSV
#define ML_KMEANS_CSV "k-means/mall_customers.csv"
#endif

int main() {
    return ml_test::run_tests({
        {"synthetic_fractional_blobs_monotonic_wcss_and_predict", []() {
            std::vector<ml::Point> points = {
                ml::Point(0.10, 0.20), ml::Point(0.15, 0.25), ml::Point(0.12, 0.18),
                ml::Point(0.80, 0.90), ml::Point(0.85, 0.95), ml::Point(0.82, 0.88),
            };
            ml::KMeans kmeans(2, 50, 42);
            kmeans.fit(points);

            const auto& history = kmeans.wcss_history();
            CHECK(!history.empty());
            for (std::size_t i = 1; i < history.size(); ++i) {
                CHECK(history[i] <= history[i - 1] + 1e-9);
            }
            CHECK(points[0].cluster == points[1].cluster);
            CHECK(points[1].cluster == points[2].cluster);
            CHECK(points[3].cluster == points[4].cluster);
            CHECK(points[4].cluster == points[5].cluster);
            CHECK(points[0].cluster != points[3].cluster);

            CHECK(kmeans.predict(ml::Point(0.11, 0.21)) == points[0].cluster);
            CHECK(kmeans.predict(ml::Point(0.83, 0.91)) == points[3].cluster);
        }},
        {"mall_customers_monotonic_wcss", []() {
            auto points = ml::read_mall_customers_csv(ML_KMEANS_CSV);
            CHECK(points.size() == 200);
            ml::KMeans kmeans(6, 100, 42);
            kmeans.fit(points);

            const auto& history = kmeans.wcss_history();
            CHECK(!history.empty());
            for (std::size_t i = 1; i < history.size(); ++i) {
                CHECK(history[i] <= history[i - 1] + 1e-9);
            }
            CHECK(kmeans.centroids().size() == 6);
        }},
        {"edge_cases_and_validation", []() {
            CHECK_THROWS(std::invalid_argument, ml::KMeans(0));
            CHECK_THROWS(std::invalid_argument, ml::KMeans(3, 0));

            ml::KMeans unfitted(2);
            CHECK_THROWS(std::logic_error, (void)unfitted.predict(ml::Point(0.0, 0.0)));

            auto missing = ml::read_mall_customers_csv("/tmp/definitely_missing_ml_csv.csv");
            CHECK(missing.empty());
            unfitted.fit(missing);
            CHECK(unfitted.centroids().empty());

            std::vector<ml::Point> dups = {ml::Point(1.5, 2.5), ml::Point(1.5, 2.5)};
            ml::KMeans large_k(5, 20, 42);
            large_k.fit(dups);
            CHECK(large_k.centroids().size() == 2);
        }},
    });
}
