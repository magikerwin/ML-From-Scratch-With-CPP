#include "CollaborativeFiltering/collaborative_filtering.hpp"
#include "MLPWithBP/mlp.hpp"
#include "RandomForest/random_forest.hpp"
#include "RegressionTrees/decision_tree.hpp"
#include "k-nn/knn.hpp"
#include "ml/csv.hpp"
#include "ml/metrics.hpp"
#include "ml/optimizers.hpp"
#include "ml/preprocessing.hpp"
#include "test_utils.hpp"

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <string>
#include <vector>

#ifndef ML_DATA_DIR
#define ML_DATA_DIR "data"
#endif

namespace {

std::vector<std::vector<double>> one_hot(const std::vector<int>& labels, std::size_t num_classes) {
    std::vector<std::vector<double>> out;
    out.reserve(labels.size());
    for (int label : labels) {
        std::vector<double> row(num_classes, 0.0);
        row[static_cast<std::size_t>(label)] = 1.0;
        out.push_back(std::move(row));
    }
    return out;
}

std::vector<int> argmax_labels(const std::vector<std::vector<double>>& probs) {
    std::vector<int> preds;
    preds.reserve(probs.size());
    for (const auto& row : probs) {
        preds.push_back(static_cast<int>(std::max_element(row.begin(), row.end()) - row.begin()));
    }
    return preds;
}

std::vector<double> to_doubles(const std::vector<int>& vals) {
    std::vector<double> out;
    out.reserve(vals.size());
    for (int v : vals) {
        out.push_back(static_cast<double>(v));
    }
    return out;
}

void evaluate_classification_dataset(const std::string& filename,
                                     std::size_t num_classes,
                                     double min_tree_acc,
                                     double min_other_acc) {
    const auto rows = ml::load_numeric_csv(std::string(ML_DATA_DIR) + "/" + filename, true);
    CHECK(!rows.empty());

    std::vector<std::vector<double>> X;
    std::vector<int> y;
    X.reserve(rows.size());
    y.reserve(rows.size());
    for (const auto& row : rows) {
        X.emplace_back(row.begin(), row.end() - 1);
        y.push_back(static_cast<int>(row.back()));
    }

    const auto split = ml::train_test_split(X, y, 0.2, 42, true);
    ml::StandardScaler scaler;
    const auto X_train = scaler.fit_transform(split.X_train);
    const auto X_test = scaler.transform(split.X_test);
    const auto y_train_d = to_doubles(split.y_train);
    const auto y_test_d = to_doubles(split.y_test);

    ml::KNNClassifier knn(5);
    knn.fit(X_train, y_train_d);
    const double knn_acc = ml::metrics::accuracy(y_test_d, knn.predict(X_test));

    ml::DecisionTreeClassifier tree(6, 2);
    tree.fit(X_train, y_train_d);
    const double tree_acc = ml::metrics::accuracy(y_test_d, tree.predict(X_test));

    ml::RandomForestClassifier rf(25, 6, 2, 0, 42);
    rf.fit(X_train, y_train_d);
    const double rf_acc = ml::metrics::accuracy(y_test_d, rf.predict(X_test));

    ml::MLP mlp({X_train[0].size(), 16, 8, num_classes},
                {ml::Activation::ReLU, ml::Activation::ReLU, ml::Activation::Softmax},
                ml::Loss::CrossEntropy,
                42);
    ml::Adam adam(0.01);
    mlp.fit(X_train, one_hot(split.y_train, num_classes), adam, 150, 16, true);
    const double mlp_acc = ml::metrics::accuracy(split.y_test, argmax_labels(mlp.predict(X_test)));

    std::cout << filename << " held-out accuracy: KNN=" << knn_acc << " Tree=" << tree_acc
              << " RF=" << rf_acc << " MLP=" << mlp_acc << '\n';

    CHECK(knn_acc >= min_other_acc);
    CHECK(tree_acc >= min_tree_acc);
    CHECK(rf_acc >= min_other_acc);
    CHECK(rf_acc >= tree_acc);
    CHECK(mlp_acc >= min_other_acc);
}

} // namespace

int main() {
    return ml_test::run_tests({
        {"moons_held_out_eval", []() {
            evaluate_classification_dataset("moons.csv", 2, 0.90, 0.90);
        }},
        {"blobs_3class_held_out_eval", []() {
            evaluate_classification_dataset("blobs_3class.csv", 3, 0.90, 0.95);
        }},
        {"ratings_held_out_eval", []() {
            const auto rows = ml::load_numeric_csv(std::string(ML_DATA_DIR) + "/ratings.csv", true);
            CHECK(rows.size() == 240);

            std::vector<std::vector<double>> X;
            std::vector<double> y;
            std::size_t num_users = 0;
            std::size_t num_items = 0;
            for (const auto& row : rows) {
                const auto u = static_cast<std::size_t>(row[0]);
                const auto i = static_cast<std::size_t>(row[1]);
                num_users = std::max(num_users, u + 1);
                num_items = std::max(num_items, i + 1);
                X.push_back({row[0], row[1]});
                y.push_back(row[2]);
            }

            const auto split = ml::train_test_split(X, y, 0.2, 42, true);
            std::vector<ml::Rating> train_ratings;
            std::vector<ml::Rating> test_ratings;
            for (std::size_t idx = 0; idx < split.X_train.size(); ++idx) {
                train_ratings.push_back({static_cast<std::size_t>(split.X_train[idx][0]),
                                         static_cast<std::size_t>(split.X_train[idx][1]),
                                         split.y_train[idx]});
            }
            for (std::size_t idx = 0; idx < split.X_test.size(); ++idx) {
                test_ratings.push_back({static_cast<std::size_t>(split.X_test[idx][0]),
                                        static_cast<std::size_t>(split.X_test[idx][1]),
                                        split.y_test[idx]});
            }

            ml::MatrixFactorization mf(4, 0.02, 0.02, 500, 42);
            mf.fit(num_users, num_items, train_ratings);
            const double test_rmse = mf.rmse(test_ratings);
            std::cout << "ratings.csv held-out RMSE=" << test_rmse << '\n';
            CHECK(test_rmse < 0.5);
        }},
    });
}
