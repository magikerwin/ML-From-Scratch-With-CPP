# Logistic Regression with SGD

Binary classification using numerically stable sigmoid activation and clamped binary cross-entropy loss (`ml::LogisticRegressionSGD`).

## Method

```text
z    = b + ∑ wⱼ · xⱼ
σ(z) = 1 / (1 + e⁻ᶻ)          for z ≥ 0
σ(z) = eᶻ / (1 + eᶻ)          for z < 0
p    = clamp(σ(z), ε, 1 − ε)
L    = −[y · log(p) + (1 − y) · log(1 − p)]

Simplified gradient (BCE + sigmoid):
∂L / ∂b  = σ(z) − y
∂L / ∂wⱼ = (σ(z) − y) · xⱼ
```

Supports shuffled SGD or any shared `ml::Optimizer` from `include/ml/optimizers.hpp`.

## Complexity

| Operation | Time | Space |
| :--- | :--- | :--- |
| `fit(X, y)` | `O(E · N · F)` | `O(F + N)` |
| `predict_proba(x)` / `predict(x)` | `O(F)` | `O(1)` |

## API (`logistic_regression.hpp`)

- `double ml::sigmoid(double x)`
- `LogisticRegressionSGD(double learning_rate = 0.3, std::size_t epochs = 100)`
- `void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y, bool shuffle = true, unsigned int seed = 42)`
- `void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y, Optimizer& optimizer, bool shuffle = true, unsigned int seed = 42)`
- `double predict_proba(const std::vector<double>& x) const`
- `int predict(const std::vector<double>& x, double threshold = 0.5) const`
- `std::vector<int> predict(const std::vector<std::vector<double>>& X, double threshold = 0.5) const`
- `double bias() const`, `const std::vector<double>& weights() const`, `double last_loss() const`

## Build, Run & Test

```bash
make -C LogisticRegWithSGD run
ctest --test-dir build -R test_logistic_reg --output-on-failure
```

## Sample Output

```text
loss = 0.0344531
coeff = {-1.46667, 2.86225, -4.26187}
prob: 0.0124122, pred: 0, gt: 0
prob: 0.00064918, pred: 0, gt: 0
prob: 2.7581e-05, pred: 0, gt: 0
prob: 0.00459092, pred: 0, gt: 0
prob: 0.00405086, pred: 0, gt: 0
prob: 0.999817, pred: 1, gt: 1
prob: 0.992569, pred: 1, gt: 1
prob: 0.99998, pred: 1, gt: 1
prob: 1, pred: 1, gt: 1
prob: 0.996106, pred: 1, gt: 1
```

## Visualizations

![Decision boundaries on moons.csv](../docs/images/moons_decision_boundaries.png)
