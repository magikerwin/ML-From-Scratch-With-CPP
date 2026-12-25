# PCA (Principal Component Analysis)

Linear dimensionality reduction via sample covariance and symmetric Jacobi eigendecomposition (`ml::PCA`).

## Method

```text
1. Mean-center X (N × d):    X_c = X − μ
2. Sample covariance matrix: Σ = (1 / (N − 1)) · X_cᵀ · X_c
3. Symmetric Jacobi eigen:   Σ · vᵢ = λᵢ · vᵢ,   λ₁ ≥ λ₂ ≥ ... ≥ λ_d ≥ 0
4. Take top k unit vectors:  V_k ∈ R^(k × d)   (deterministic sign per component)
5. Project / reconstruct:    Z = X_c · V_kᵀ,    X̂ = Z · V_k + μ
```

Explained variance ratio for component `i`:

```text
rᵢ = λᵢ / ∑ λⱼ    (0 when total variance is zero)
```

Built directly on [`include/ml/matrix.hpp`](../include/ml/matrix.hpp) with zero external dependencies.

## Complexity

| Operation | Time | Space |
| :--- | :--- | :--- |
| `fit(X)` | `O(N · d² + d³ · sweeps)` | `O(N · d + d²)` |
| `transform(X)` | `O(N · d · k)` | `O(N · k)` |
| `inverse_transform(Z)` | `O(N · k · d)` | `O(N · d)` |

## API (`pca.hpp`)

- `PCA(std::size_t n_components = 2)`
- `fit(X)`, `transform(x)`, `transform(X)`, `fit_transform(X)`
- `inverse_transform(z)`, `inverse_transform(Z)`
- Getters: `mean()`, `components()`, `explained_variance()`, `explained_variance_ratio()`, `total_variance()`, `n_components()`, `n_features()`

## Build, Run & Test

```bash
make -C PCA run
ctest --test-dir build -R test_pca --output-on-failure
```

## Sample Output

```text
Explained variance ratio: PC1=0.9188, PC2=0.0803 (cumulative=99.9067%)
Mean squared reconstruction error per sample: 0.0305
```

## Visualizations

![PCA axes, 4D-to-2D projection, and scree plot](../docs/images/pca_analysis.png)
