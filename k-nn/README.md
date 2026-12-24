# k-NN (k-Nearest Neighbors)

Non-parametric classification and regression using squared Euclidean distance and `std::nth_element` neighbor selection (`ml::KNNClassifier`, `ml::KNNRegressor`).

## Method

```text
Squared distance:
d²(a, b) = ∑ (aⱼ − bⱼ)²

Select k smallest distances with std::nth_element:
- KNNClassifier: majority vote (deterministic tie-break via std::map)
- KNNRegressor:  ŷ = (1 / k) · ∑ yᵢ  for i ∈ Nₖ(x)
```

Because squared distance preserves ordering, no `sqrt` is needed when selecting neighbors.

## Complexity

| Operation | Time | Space |
| :--- | :--- | :--- |
| `fit(X, y)` | `O(N · F)` | `O(N · F)` |
| `predict(x)` | `O(N · F + N)` average | `O(N)` |

## API (`knn.hpp`)

- `KNNClassifier(std::size_t k = 3)`: `fit(X, y)`, `predict(x)`, `predict(X)`
- `KNNRegressor(std::size_t k = 3)`: `fit(X, y)`, `predict(x)`, `predict(X)`

## Build, Run & Test

```bash
make -C k-nn run
ctest --test-dir build -R test_knn --output-on-failure
```

## Sample Output

```text
classification input: {2.78108, 2.55054}, prediction: 0
regression input: {1.5}, prediction: 3
```

## Visualizations

![Decision boundaries on moons.csv](../docs/images/moons_decision_boundaries.png)

![3-class decision boundaries on blobs_3class.csv](../docs/images/blobs_decision_boundaries.png)

![Linear and non-linear regression comparisons](../docs/images/regression_fits.png)
