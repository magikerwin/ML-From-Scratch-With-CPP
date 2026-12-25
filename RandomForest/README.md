# Random Forest

Bagged ensemble of CART decision trees with random feature subsampling (`ml::RandomForestClassifier`, `ml::RandomForestRegressor`).

## Method

```text
For each tree t = 1 ... T:
1. Draw N bootstrap samples with replacement from (X, y)
2. Fit a CART tree considering only m random features per split:
   - Classification: m = max(1, ⌊√F⌋)   (default when max_features = 0)
   - Regression:     m = max(1, ⌊F / 3⌋)

Prediction:
- RandomForestClassifier: majority vote (deterministic tie-break via std::map)
- RandomForestRegressor:  ŷ = (1 / T) · ∑ ŷₜ(x)
```

Built directly on [`RegressionTrees/decision_tree.hpp`](../RegressionTrees/decision_tree.hpp).

## Complexity

| Operation | Time | Space |
| :--- | :--- | :--- |
| `fit(X, y)` | `O(T · D · m · N log N)` | `O(T · nodes)` |
| `predict(x)` | `O(T · D)` | `O(1)` |

## API (`random_forest.hpp`)

- `RandomForestClassifier(std::size_t n_estimators = 15, std::size_t max_depth = 6, std::size_t min_size = 2, std::size_t max_features = 0, unsigned int seed = 42)`
- `RandomForestRegressor(std::size_t n_estimators = 15, std::size_t max_depth = 6, std::size_t min_size = 2, std::size_t max_features = 0, unsigned int seed = 42)`
- Both expose: `fit(X, y)`, `predict(x)`, `predict(X)`, `size()`

## Build, Run & Test

```bash
make -C RandomForest run
ctest --test-dir build -R test_random_forest --output-on-failure
```

## Sample Output

```text
RandomForestClassifier test pred = 1 (expected 1)
RandomForestRegressor pred(3, 1.5) = 9.15 (expected ~9)
```

## Visualizations

![Sorted-sweep CART splits and Random Forest bagging](../docs/images/cart_rf_pipeline.png)

![Decision boundaries on moons.csv](../docs/images/moons_decision_boundaries.png)

![3-class decision boundaries on blobs_3class.csv](../docs/images/blobs_decision_boundaries.png)

![Linear and non-linear regression comparisons](../docs/images/regression_fits.png)
