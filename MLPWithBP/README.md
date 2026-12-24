# MLP with Backpropagation

Arbitrary-depth Multi-Layer Perceptron backed by `ml::Matrix` with pluggable activations, losses, Xavier/He initialization, and mini-batch `ml::Optimizer` training (`ml::MLP`).

## Method

```text
Forward pass (layer l = 1 ... L):
z⁽ˡ⁾ = W⁽ˡ⁾ · a⁽ˡ⁻¹⁾ + b⁽ˡ⁾
a⁽ˡ⁾ = φ⁽ˡ⁾(z⁽ˡ⁾)

Output gradient:
- CrossEntropy + Softmax: δ⁽ᴸ⁾ = p − y
- MSE:                    δ⁽ᴸ⁾ = (a⁽ᴸ⁾ − y) ⊙ φ'(a⁽ᴸ⁾)

Backpropagation (l = L − 1 ... 1):
δ⁽ˡ⁾   = ((W⁽ˡ⁺¹⁾)ᵀ · δ⁽ˡ⁺¹⁾) ⊙ φ'(a⁽ˡ⁾)
∂L/∂W⁽ˡ⁾ = a⁽ˡ⁻¹⁾ · (δ⁽ˡ⁾)ᵀ   (averaged per mini-batch)
∂L/∂b⁽ˡ⁾ = δ⁽ˡ⁾
```

Supported components:
- **Activations:** `Sigmoid`, `ReLU`, `Tanh`, `Softmax` (output layer), `Linear`
- **Losses:** `MSE`, `CrossEntropy` (requires `Softmax` output)
- **Initialization:** He normal (`√(2 / fan_in)`) for `ReLU`; Xavier/Glorot uniform (`±√(6 / (fan_in + fan_out))`) otherwise; uniform `[-1, 1]` on the backward-compatible 2-layer constructor

## Complexity

For a single sample across layers with sizes `s₀, s₁, ..., s_L`:

| Operation | Time | Space |
| :--- | :--- | :--- |
| Forward / backward pass | `O(∑ sₗ₋₁ · sₗ)` | `O(∑ sₗ₋₁ · sₗ)` |
| `fit` (`E` epochs, `N` samples) | `O(E · N · ∑ sₗ₋₁ · sₗ)` | `O(∑ sₗ₋₁ · sₗ)` |

## API (`mlp.hpp`)

- `MLP(std::size_t num_inputs, std::size_t num_hidden, std::size_t num_outputs, unsigned int seed = 42)`
- `MLP(const std::vector<std::size_t>& layer_sizes, const std::vector<Activation>& activations, Loss loss = Loss::MSE, unsigned int seed = 42)`
- `void fit(const std::vector<std::vector<double>>& X, const std::vector<std::vector<double>>& y, double learning_rate, std::size_t epochs, std::size_t batch_size = 1, bool shuffle = true)`
- `void fit(const std::vector<std::vector<double>>& X, const std::vector<std::vector<double>>& y, const Optimizer& optimizer_template, std::size_t epochs, std::size_t batch_size = 1, bool shuffle = true)`
- `std::vector<double> predict(const std::vector<double>& x) const`
- `std::vector<std::vector<double>> predict(const std::vector<std::vector<double>>& X) const`
- `double last_loss() const`, `const std::vector<double>& loss_history() const`, `void print_weights(std::ostream& os = std::cout) const`

## Build, Run & Test

```bash
make -C MLPWithBP run
ctest --test-dir build -R test_mlp --output-on-failure
```

Tests verify classic non-linear **XOR**, deterministic seeding, deep `ReLU` + `Softmax` + `CrossEntropy` classification with mini-batch `ml::Adam`, and `Tanh` + `Linear` MSE regression.

## Sample Output

```text
L1 weights:
0.593086, -0.63313, 0.559382,
0.1937, -0.108334, -0.80005,
L1 biases:
0, 0, 0,
L2 weights:
-0.0815022,
-0.332583,
-0.714266,
L2 biases:
0,
final MSE = 0.0168599
predictions:
pred: 0.11606, gt: 0
pred: 0.11606, gt: 0
pred: 0.116068, gt: 0
pred: 0.116062, gt: 0
pred: 0.811427, gt: 1
pred: 0.891429, gt: 1
pred: 0.8821, gt: 1
pred: 0.885701, gt: 1
```

## Visualizations

![Decision boundaries on moons.csv](../docs/images/moons_decision_boundaries.png)

![3-class decision boundaries on blobs_3class.csv](../docs/images/blobs_decision_boundaries.png)
