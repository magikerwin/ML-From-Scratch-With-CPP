# Perceptron

Classic Rosenblatt Perceptron binary linear classifier with step activation and early stopping (`ml::Perceptron`).

## Method

```text
z = b + ∑ wⱼ · xⱼ
ŷ = 1  if z ≥ 0  else  0

Update rule (only when y ≠ ŷ):
b  ← b + η · (y − ŷ)
wⱼ ← wⱼ + η · (y − ŷ) · xⱼ
```

Stops early as soon as an epoch finishes with zero misclassifications. Requires labels in `{0, 1}`.

## Complexity

| Operation | Time | Space |
| :--- | :--- | :--- |
| `fit(X, y)` | `O(E · N · F)` | `O(F)` |
| `predict(x)` | `O(F)` | `O(1)` |

## API (`perceptron.hpp`)

- `Perceptron(double learning_rate = 0.1, std::size_t epochs = 50)`
- `void fit(const std::vector<std::vector<double>>& X, const std::vector<int>& y)`
- `int predict(const std::vector<double>& x) const`
- `std::vector<int> predict(const std::vector<std::vector<double>>& X) const`
- `double bias() const`, `const std::vector<double>& weights() const`, `std::size_t epochs_trained() const`

## Build, Run & Test

```bash
make -C Perceptron run
ctest --test-dir build -R test_perceptron --output-on-failure
```

## Sample Output

```text
converged in 3 epochs
weights = {-0.1, 0.206536, -0.234181}
pred: 0, gt: 0
pred: 0, gt: 0
pred: 0, gt: 0
pred: 0, gt: 0
pred: 0, gt: 0
pred: 1, gt: 1
pred: 1, gt: 1
pred: 1, gt: 1
pred: 1, gt: 1
pred: 1, gt: 1
```

## Visualizations

![Decision boundaries on moons.csv](../docs/images/moons_decision_boundaries.png)
