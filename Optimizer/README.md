# Optimizers (SGD, RMSProp, Adam, AdamW)

Polymorphic vector/matrix optimizers (`include/ml/optimizers.hpp`) alongside scalar educational optimizers (`Optimizer/optimizer.hpp`).

## Update Rules

```text
SGD (with momentum β and weight decay λ):
g ← g + λ · θ
v ← β · v + g
θ ← θ − η · v

RMSProp (smoothing α, epsilon ε):
s ← α · s + (1 − α) · g²
θ ← θ − η · g / (√s + ε)

Adam (β₁, β₂, ε, step t ≥ 1):
m ← β₁ · m + (1 − β₁) · g
v ← β₂ · v + (1 − β₂) · g²
m̂ = m / (1 − β₁ᵗ)
v̂ = v / (1 − β₂ᵗ)
θ ← θ − η · m̂ / (√v̂ + ε)

AdamW (decoupled weight decay λ):
θ ← θ · (1 − η · λ)
then apply the Adam step above using unregularized g
```

## API

### Shared Vector / Matrix API (`include/ml/optimizers.hpp`)

All inherit from `ml::Optimizer` (`step(vector&)`, `step(Matrix&)`, `reset()`, `clone()`):
- `ml::SGD(double lr = 0.01, double momentum = 0.0, double weight_decay = 0.0)`
- `ml::RMSProp(double lr = 0.01, double alpha = 0.99, double epsilon = 1e-8)`
- `ml::Adam(double lr = 0.01, double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8)`
- `ml::AdamW(double lr = 0.01, double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8, double weight_decay = 0.01)`

### Scalar API (`Optimizer/optimizer.hpp`)

- `ml::SGDOptimizer(double lr = 0.01, double momentum = 0.9)` — `update(t, weight, grad)` (bias-corrected momentum)
- `ml::AdamOptimizer(double lr = 0.01, double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8)` — `update(t, weight, grad)`

## Build, Run & Test

```bash
make -C Optimizer run
ctest --test-dir build -R test_optimizer --output-on-failure
```

## Sample Output

```text
AdamOptimizer converged at iter 363, weight = 1
SGDOptimizer converged at iter 473, weight = 0.999996
SGD final params = {1, -2}
RMSProp final params = {1, -2}
Adam final params = {1, -2}
AdamW final params = {1, -2}
```

## Visualizations

![Optimizer trajectories and loss curves](../docs/images/optimizer_curves.png)

## Reference

* https://towardsdatascience.com/how-to-implement-an-adam-optimizer-from-scratch-76e7b217f1cc