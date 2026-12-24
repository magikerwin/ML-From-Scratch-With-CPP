# Machine Learning From Scratch with C++

Implementations of Classic Machine Learning Algorithm with C++
(some visualization works are implemented with python)

Most of the machine learning implementations are based on python, and I hope to provide some reference for C++ enthusiasts through this repository.

### ToDo List
- [X] [k-means](./k-means)
- [X] [k-NN (k nearest neighbors)](./k-nn)
- [X] [regression trees](./RegressionTrees)
- [X] [simple linear regression](./SimpleLinearReg)
- [X] [multiple variable linear regression with SGD](./MultiVarLinearRegWithSGD)
- [X] [logistic regression with SGD](./LogisticRegWithSGD)
- [X] [perceptron](./Perceptron)
- [X] [MLP with backpropagation](./MLPWithBP)
- [X] [optimizer (SGD, Adam)](./Optimizer)
- [X] [random forest](./RandomForest)
- [X] [convolutional neural network](./CNN)
- [X] [collaborative filtering](./CollaborativeFiltering)

## Structure
* `include/ml/` — shared header-only core utilities (`Matrix`, CSV loader, `train_test_split`, `StandardScaler`, metrics, and vector/matrix optimizers)
* `data/` — small deterministic benchmark CSV datasets (`moons.csv`, `blobs_3class.csv`, `ratings.csv`)
* `tests/` — unit, gradient-check, convergence, and held-out evaluation tests run via CTest

## Build & Test

Using CMake (C++17) and CTest:

```bash
cmake -B build -DML_WERROR=ON -DML_ENABLE_SANITIZERS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

To build and run an individual algorithm demo via its Makefile:

```bash
make -C k-means run
```

## Reference
* https://machinelearningmastery.com/machine-learning-algorithms-from-scratch/
* https://github.com/eriklindernoren/ML-From-Scratch