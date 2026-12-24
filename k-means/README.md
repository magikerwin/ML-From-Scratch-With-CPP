# K-Means Clustering

Lloyd's k-means clustering with `k-means++` initialization, floating-point centroids, empty-cluster re-seeding, and per-iteration WCSS tracking (`ml::KMeans`).

## Method

```text
Objective (WCSS):
J = ∑ ‖xᵢ − c(i)‖²

Algorithm:
1. Initialize K centroids using k-means++ (weighted by squared distance)
2. Assign each point xᵢ to the nearest centroid c(i)
3. Stop if no cluster assignments changed
4. Recompute each centroid as the mean of its assigned points
   (if a cluster is empty, re-seed it to the point with maximum distance)
```

## Complexity

| Operation | Time | Space |
| :--- | :--- | :--- |
| `fit(points)` | `O(E · N · K)` | `O(N + K)` |
| `predict(point)` | `O(K)` | `O(1)` |

## API (`kmeans.hpp`)

- `ml::Point` (`double x, y`, `int cluster`, `double min_distance`, `squared_distance`)
- `std::vector<Point> ml::read_mall_customers_csv(const std::string& path)`
- `KMeans(std::size_t k, std::size_t max_epochs = 100, unsigned int seed = 42)`
- `void fit(std::vector<Point>& points, const std::string& dump_dir = "")`
- `int predict(const Point& p) const`
- `const std::vector<Point>& centroids() const`
- `const std::vector<double>& wcss_history() const`

## Build, Run & Test

```bash
make -C k-means run
make -C k-means clean
ctest --test-dir build -R test_kmeans --output-on-failure
```

## Sample Output

```text
converged in 5 iterations, final WCSS = 37442.2
centroid 0: (54.6154, 50.0256)
centroid 1: (109.7, 22)
centroid 2: (86.5385, 82.1282)
centroid 3: (78.8929, 17.4286)
centroid 4: (26.3043, 20.913)
centroid 5: (25.7273, 79.3636)
```

## Introduction

Raw data

![Raw data](./images/RawData.JPG)

After clustering

![Result](./images/Result.JPG)

Final cluster centroids

![FinalClusterCentroids](./images/FinalClusterCentroids.JPG)

## Reference

* https://reasonabledeviations.com/2019/10/02/k-means-in-cpp/