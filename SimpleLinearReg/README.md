# Simple Linear Regression

Closed-form ordinary least squares (OLS) regression for a single input variable in header-only C++17 (`ml::SimpleLinearRegression`).

## Method

```text
x̄  = (1 / N) · ∑ xᵢ
ȳ  = (1 / N) · ∑ yᵢ
β₁ = ∑ (xᵢ − x̄)(yᵢ − ȳ) / ∑ (xᵢ − x̄)²
β₀ = ȳ − β₁ · x̄
ŷ  = β₀ + β₁ · x
```

Raises `std::invalid_argument` on empty inputs, mismatched sizes, or zero variance in `x`, and `std::logic_error` if queried before `fit`.

## Complexity

| Operation | Time | Space |
| :--- | :--- | :--- |
| `fit(x, y)` | `O(N)` | `O(1)` |
| `predict(x)` | `O(1)` | `O(1)` |

## API (`simple_linear_regression.hpp`)

- `void fit(const std::vector<double>& x, const std::vector<double>& y)`
- `double predict(double x) const`
- `std::vector<double> predict(const std::vector<double>& xs) const`
- `double intercept() const`
- `double slope() const`
- `static double rmse(const std::vector<double>& y_true, const std::vector<double>& y_pred)`

## Build, Run & Test

```bash
make -C SimpleLinearReg run
ctest --test-dir build -R test_simple_linear_reg --output-on-failure
```

## Sample Output

```text
coefficients = {0.4, 0.8}
rmse = 0.69282
```

## Visualizations

![Linear and non-linear regression comparisons](../docs/images/regression_fits.png)
