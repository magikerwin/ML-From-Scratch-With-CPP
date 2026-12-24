# Multivariate Linear Regression with SGD

Multiple linear regression trained via shuffled stochastic gradient descent or any shared `ml::Optimizer` (`ml::MultiVarLinearRegressionSGD`).

## Method

```text
ŷ = b + ∑ wⱼ · xⱼ
e = ŷ − y
L = ∑ e²

SGD update per sample:
b  ← b − η · e
wⱼ ← wⱼ − η · e · xⱼ
```

Supports deterministic per-epoch shuffling and a pluggable `ml::Optimizer` overload (e.g., `ml::Adam`, `ml::RMSProp`, `ml::AdamW` from `include/ml/optimizers.hpp`).

## Complexity

| Operation | Time | Space |
| :--- | :--- | :--- |
| `fit(X, y)` | `O(E · N · F)` | `O(F + N)` |
| `predict(x)` | `O(F)` | `O(1)` |

Where `E` is epochs, `N` is sample count, and `F` is feature dimension.

## API (`multivar_linear_regression.hpp`)

- `MultiVarLinearRegressionSGD(double learning_rate = 0.01, std::size_t epochs = 1000)`
- `void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y, bool shuffle = true, unsigned int seed = 42)`
- `void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y, Optimizer& optimizer, bool shuffle = true, unsigned int seed = 42)`
- `double predict(const std::vector<double>& x) const`
- `std::vector<double> predict(const std::vector<std::vector<double>>& X) const`
- `double bias() const`, `const std::vector<double>& weights() const`, `double last_loss() const`
- `static double rmse(const std::vector<double>& y_true, const std::vector<double>& y_pred)`

## Build, Run & Test

```bash
make -C MultiVarLinearRegWithSGD run
ctest --test-dir build -R test_multivar_linear_reg --output-on-failure
```

## Sample Output

```text
loss = 2.84177e-06
coefficients = {1.00231, 1.99942, 2.99942}
pred: 6.00115, gt: 6
pred: 8.00057, gt: 8
pred: 9.00057, gt: 9
pred: 13.9994, gt: 14
pred: 12.9994, gt: 13
```

## Visualizations

![Linear and non-linear regression comparisons](../docs/images/regression_fits.png)
