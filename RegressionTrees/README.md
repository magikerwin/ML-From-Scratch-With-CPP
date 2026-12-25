# CART Decision Trees

Classification and Regression Trees with `O(F · N log N)` sorted-sweep split search (`ml::DecisionTreeClassifier`, `ml::DecisionTreeRegressor`).

## Method

```text
Classification (Gini impurity):
G(S) = 1 − ∑ pᵢ²
cost = (|L| · G(L) + |R| · G(R)) / |S|

Regression (mean-centered SSE variance reduction):
dᵢ   = yᵢ − ȳ
SSE  = ∑ dᵢ² − (∑ dᵢ)² / |S|
cost = SSE(L) + SSE(R)
```

At each node, candidate features are sorted once and swept incrementally with `O(1)` impurity updates per split threshold (skipping equal adjacent feature values). Optional `max_features` subsampling supports ensemble use in `RandomForest`.

## Complexity

| Operation | Time | Space |
| :--- | :--- | :--- |
| `fit(X, y)` | `O(D · F · N log N)` | `O(N + nodes)` |
| `predict(x)` | `O(D)` | `O(1)` |

Where `D` is `max_depth`, `F` is `max_features` (or all features when `0`), and `N` is sample count.

## API (`decision_tree.hpp`)

- `DecisionTreeClassifier(std::size_t max_depth = 3, std::size_t min_size = 1, std::size_t max_features = 0, unsigned int seed = 42)`
- `DecisionTreeRegressor(std::size_t max_depth = 5, std::size_t min_size = 2, std::size_t max_features = 0, unsigned int seed = 42)`
- Both expose: `fit(X, y)`, `predict(x)`, `predict(X)`, `print(os)`

## Build, Run & Test

```bash
make -C RegressionTrees run
ctest --test-dir build -R test_decision_tree --output-on-failure
```

## Sample Output

```text
Classification tree:
depth: 0, featureIdx: 0, threshold: 5.30167
depth: 1, label: 0
depth: 1, label: 1
Regression tree (x^2):
depth: 0, featureIdx: 0, threshold: 3.5
depth: 1, featureIdx: 0, threshold: 2.5
depth: 2, featureIdx: 0, threshold: 1.5
depth: 3, featureIdx: 0, threshold: 0.5
depth: 4, value: 0
depth: 4, value: 1
depth: 3, value: 4
depth: 2, value: 9
depth: 1, featureIdx: 0, threshold: 4.5
depth: 2, value: 16
depth: 2, value: 25
```

## Visualizations

![Sorted-sweep CART splits and Random Forest bagging](../docs/images/cart_rf_pipeline.png)

![Decision boundaries on moons.csv](../docs/images/moons_decision_boundaries.png)

![3-class decision boundaries on blobs_3class.csv](../docs/images/blobs_decision_boundaries.png)

![Linear and non-linear regression comparisons](../docs/images/regression_fits.png)
