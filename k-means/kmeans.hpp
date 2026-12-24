#ifndef ML_KMEANS_HPP
#define ML_KMEANS_HPP

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ml {

struct Point {
    double x = 0.0;
    double y = 0.0;
    int cluster = -1;
    double min_distance = std::numeric_limits<double>::max();

    Point() = default;
    Point(double x_val, double y_val) : x(x_val), y(y_val) {}

    double squared_distance(const Point& other) const {
        const double dx = x - other.x;
        const double dy = y - other.y;
        return dx * dx + dy * dy;
    }
};

inline std::vector<Point> read_mall_customers_csv(const std::string& path) {
    std::vector<Point> points;
    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << path << '\n';
        return points;
    }

    std::string line;
    std::getline(file, line); // pop header
    while (std::getline(file, line)) {
        if (line.empty()) {
            continue;
        }
        std::stringstream line_stream(line);
        std::string bit;
        std::getline(line_stream, bit, ',');
        std::getline(line_stream, bit, ',');
        std::getline(line_stream, bit, ',');
        std::getline(line_stream, bit, ',');
        const double x = std::stod(bit);
        std::getline(line_stream, bit, '\n');
        const double y = std::stod(bit);
        points.emplace_back(x, y);
    }
    return points;
}

class KMeans {
public:
    explicit KMeans(std::size_t k, std::size_t max_epochs = 100, unsigned int seed = 42)
        : k_(k), max_epochs_(max_epochs), seed_(seed) {
        if (k_ == 0) {
            throw std::invalid_argument("k must be greater than zero");
        }
        if (max_epochs_ == 0) {
            throw std::invalid_argument("max_epochs must be greater than zero");
        }
    }

    void fit(std::vector<Point>& points, const std::string& dump_dir = "") {
        centroids_.clear();
        wcss_history_.clear();
        fitted_ = false;

        if (points.empty()) {
            return;
        }

        const std::size_t num_points = points.size();
        const std::size_t effective_k = std::min(k_, num_points);

        // 1. Initialize centroids with k-means++
        std::mt19937 gen(seed_);
        std::uniform_int_distribution<std::size_t> uniform_idx(0, num_points - 1);
        centroids_.push_back(points[uniform_idx(gen)]);
        centroids_.back().cluster = 0;

        for (std::size_t i = 1; i < effective_k; ++i) {
            std::vector<double> dists(num_points, std::numeric_limits<double>::max());
            double total_dist = 0.0;
            for (std::size_t p = 0; p < num_points; ++p) {
                for (const auto& centroid : centroids_) {
                    const double d = points[p].squared_distance(centroid);
                    if (d < dists[p]) {
                        dists[p] = d;
                    }
                }
                total_dist += dists[p];
            }
            const std::size_t next_idx =
                (total_dist == 0.0)
                    ? uniform_idx(gen)
                    : std::discrete_distribution<std::size_t>(dists.begin(), dists.end())(gen);
            centroids_.push_back(points[next_idx]);
            centroids_.back().cluster = static_cast<int>(i);
        }

        for (auto& point : points) {
            point.cluster = -1;
            point.min_distance = std::numeric_limits<double>::max();
        }

        fitted_ = true;

        for (std::size_t e = 0; e < max_epochs_; ++e) {
            // 2. Assign each point to nearest centroid
            bool changed = false;
            double wcss = 0.0;
            for (auto& point : points) {
                const int prev_cluster = point.cluster;
                point.min_distance = std::numeric_limits<double>::max();
                for (std::size_t c = 0; c < centroids_.size(); ++c) {
                    const double dist = point.squared_distance(centroids_[c]);
                    if (dist < point.min_distance) {
                        point.min_distance = dist;
                        point.cluster = static_cast<int>(c);
                    }
                }
                wcss += point.min_distance;
                if (point.cluster != prev_cluster) {
                    changed = true;
                }
            }
            wcss_history_.push_back(wcss);

            if (!changed) {
                break;
            }

            // 3. Recompute centroids
            std::vector<std::size_t> counts(effective_k, 0);
            std::vector<double> sum_x(effective_k, 0.0);
            std::vector<double> sum_y(effective_k, 0.0);
            for (const auto& point : points) {
                const auto idx = static_cast<std::size_t>(point.cluster);
                ++counts[idx];
                sum_x[idx] += point.x;
                sum_y[idx] += point.y;
            }
            for (std::size_t i = 0; i < centroids_.size(); ++i) {
                if (counts[i] == 0) {
                    std::size_t farthest_idx = 0;
                    for (std::size_t p = 1; p < num_points; ++p) {
                        if (points[p].min_distance > points[farthest_idx].min_distance) {
                            farthest_idx = p;
                        }
                    }
                    centroids_[i].x = points[farthest_idx].x;
                    centroids_[i].y = points[farthest_idx].y;
                } else {
                    centroids_[i].x = sum_x[i] / static_cast<double>(counts[i]);
                    centroids_[i].y = sum_y[i] / static_cast<double>(counts[i]);
                }
            }

            if (!dump_dir.empty()) {
                write_iteration_csv(dump_dir, e, points);
            }
        }
    }

    int predict(const Point& p) const {
        if (!fitted_ || centroids_.empty()) {
            throw std::logic_error("KMeans model has not been fitted");
        }
        std::size_t best_cluster = 0;
        double best_dist = p.squared_distance(centroids_[0]);
        for (std::size_t c = 1; c < centroids_.size(); ++c) {
            const double dist = p.squared_distance(centroids_[c]);
            if (dist < best_dist) {
                best_dist = dist;
                best_cluster = c;
            }
        }
        return static_cast<int>(best_cluster);
    }

    const std::vector<Point>& centroids() const { return centroids_; }
    const std::vector<double>& wcss_history() const { return wcss_history_; }

private:
    void write_iteration_csv(const std::string& dump_dir, std::size_t epoch,
                             const std::vector<Point>& points) const {
        const std::string prefix = (dump_dir.back() == '/') ? dump_dir : (dump_dir + "/");

        std::ofstream points_file(prefix + "points_iter_" + std::to_string(epoch) + ".csv");
        points_file << "x,y,clusterIdx\n";
        for (const auto& point : points) {
            points_file << point.x << ',' << point.y << ',' << point.cluster << '\n';
        }

        std::ofstream centroids_file(prefix + "centroids_iter_" + std::to_string(epoch) + ".csv");
        centroids_file << "x,y,clusterIdx\n";
        for (const auto& centroid : centroids_) {
            centroids_file << centroid.x << ',' << centroid.y << ',' << centroid.cluster << '\n';
        }
    }

    std::size_t k_;
    std::size_t max_epochs_;
    unsigned int seed_;
    std::vector<Point> centroids_;
    std::vector<double> wcss_history_;
    bool fitted_ = false;
};

} // namespace ml

#endif // ML_KMEANS_HPP
