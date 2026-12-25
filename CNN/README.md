# 2D Convolutional Neural Network (CNN)

From-scratch 2D CNN built on `ml::Matrix` and `ml::Optimizer`, implementing `Conv2D` via `im2col` + GEMM forward and `col2im` backward passes (`ml::Tensor3D`, `ml::Conv2D`, `ml::MaxPool2D`, `ml::SimpleCNN`).

## Architecture

![Conv2D im2col and GEMM forward and backward flow](../docs/images/cnn_im2col_flow.png)

```text
Input (C × H × W)
  → Conv2D (im2col + GEMM, padding = kernel_size / 2, He init)
  → ReLU
  → MaxPool2D (records argmax indices)
  → Flatten
  → Dense (ml::Matrix, Xavier init)
  → Softmax + Cross-Entropy loss
```

## Math (im2col / col2im)

```text
Forward Conv2D:
X_col = im2col(X)                  # shape: (C_in · K²) × (H_out · W_out)
Y_mat = W · X_col + b              # shape: C_out × (H_out · W_out)

Backward Conv2D:
dW    += dY_mat · (X_col)ᵀ
db    += ∑_col dY_mat(:, col)
dX_col = Wᵀ · dY_mat
dX     = col2im(dX_col)

Backward MaxPool2D:
Routes each upstream gradient strictly to the argmax flat index recorded in forward().
```

All backward gradients (`Conv2D` `dW`, `db`, `dInput` and `MaxPool2D` `dInput`) are verified against central finite-difference numerical gradients (`ε = 1e-5`, `tol = 1e-5`) in [`tests/test_cnn.cpp`](../tests/test_cnn.cpp).

## Complexity

| Layer | Forward / Backward Time |
| :--- | :--- |
| `Conv2D` | `O(C_out · C_in · K² · H_out · W_out)` |
| `MaxPool2D` | `O(C · H · W)` |
| `Dense` | `O(num_classes · flat_size)` |

## API (`cnn.hpp`)

- `ml::Tensor3D(channels, height, width, value = 0.0)`
- `ml::Conv2D(in_channels, out_channels, kernel_size, stride = 1, padding = 0, seed = 42)`
- `ml::MaxPool2D(pool_size = 2)`
- `ml::SimpleCNN(in_channels, in_height, in_width, num_filters, kernel_size, pool_size, num_classes, seed = 42)`:
  - `fit(X, y, optimizer_template, epochs, batch_size = 4, shuffle = true)`
  - `predict_proba(input)`, `predict(input)`, `predict(X)`, `last_loss()`
  - `loss_history()`, `accuracy_history()`, `conv()` (exposes `out_channels()`, `kernel_size()`, `weights()`)

## Build, Run & Test

```bash
make -C CNN run
ctest --test-dir build -R test_cnn --output-on-failure
```

## Sample Output

```text
final loss = 0.001709, train accuracy = 16/16
```

## Visualizations

![2D CNN training curves and learned 3x3 filters](../docs/images/cnn_training_and_filters.png)
