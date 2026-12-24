/*
k-means clustering minimizes total within-cluster squared variance:
    argmin sum((x_i - c_i)^2)

algorithm:
1. initialize centroids with k-means++
2. repeat until convergence:
   - assign each point to the nearest centroid
   - recompute each centroid as the mean of assigned points
*/

#include "kmeans.hpp"

#include <iostream>
#include <vector>

int main() {
    std::vector<ml::Point> points = ml::read_mall_customers_csv("./mall_customers.csv");

    ml::KMeans kmeans(6, 100, 42);
    kmeans.fit(points, ".");

    const auto& history = kmeans.wcss_history();
    if (!history.empty()) {
        std::cout << "converged in " << history.size() << " iterations, final WCSS = "
                  << history.back() << '\n';
    }
    for (const auto& c : kmeans.centroids()) {
        std::cout << "centroid " << c.cluster << ": (" << c.x << ", " << c.y << ")\n";
    }
    return 0;
}