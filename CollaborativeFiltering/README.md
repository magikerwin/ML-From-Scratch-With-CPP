# Collaborative Filtering (Matrix Factorization)

Biased latent-factor recommender system trained with shuffled SGD and L2 regularization (`ml::MatrixFactorization`).

## Method

```text
Prediction:
r̂(u, i) = μ + bᵤ + bᵢ + pᵤ · qᵢ

Error & regularized objective:
e(u, i) = r(u, i) − r̂(u, i)
L       = ∑ [e(u, i)² + λ · (bᵤ² + bᵢ² + ‖pᵤ‖² + ‖qᵢ‖²)]

SGD updates per observed rating (u, i, r):
bᵤ ← bᵤ + η · (e − λ · bᵤ)
bᵢ ← bᵢ + η · (e − λ · bᵢ)
pᵤ ← pᵤ + η · (e · qᵢ − λ · pᵤ)
qᵢ ← qᵢ + η · (e · pᵤ − λ · qᵢ)
```

User and item factor matrices `P (U × K)` and `Q (I × K)` are stored in contiguous `ml::Matrix` instances and initialized from `N(0, 0.1)`.

## Complexity

| Operation | Time | Space |
| :--- | :--- | :--- |
| `fit(U, I, ratings)` | `O(E · |R| · K)` | `O((U + I) · K)` |
| `predict(u, i)` | `O(K)` | `O(1)` |
| `recommend_top_k(u, k)` | `O(I · K + I log I)` | `O(I)` |

Where `U` is users, `I` is items, `K` is latent factors, `|R|` is rating count, and `E` is epochs.

## API (`collaborative_filtering.hpp`)

- `ml::Rating { std::size_t user; std::size_t item; double rating; }`
- `MatrixFactorization(std::size_t num_factors = 8, double learning_rate = 0.02, double reg = 0.02, std::size_t epochs = 200, unsigned int seed = 42)`
- `void fit(std::size_t num_users, std::size_t num_items, const std::vector<Rating>& ratings)`
- `double predict(std::size_t user, std::size_t item) const`
- `double rmse(const std::vector<Rating>& ratings) const`
- `std::vector<std::size_t> recommend_top_k(std::size_t user, std::size_t k, const std::vector<std::size_t>& exclude_items = {}) const`
- `double last_loss() const`

## Build, Run & Test

```bash
make -C CollaborativeFiltering run
ctest --test-dir build -R test_collaborative_filtering --output-on-failure
```

## Sample Output

```text
train RMSE = 0.0229135
predicted rating (user 0, item 3) = 1.48759
predicted rating (user 2, item 1) = 1.31526
top unseen recommendation for user 0 = item 3
```
