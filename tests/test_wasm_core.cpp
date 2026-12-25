#include "test_utils.hpp"
#include "wasm/ml_wasm_core.hpp"

#include <cmath>

int main() {
    return ml_test::run_tests({
        {"dataset_generators_bounds_and_shapes", [] {
            for (int id = 0; id < 3; ++id) {
                const auto ds = ml::wasm::make_classify_dataset(id, 42);
                CHECK(!ds.xs.empty() && ds.xs.size() == ds.ys.size());
                CHECK(ds.xs.size() == ds.labels.size());
                for (std::size_t i = 0; i < ds.xs.size(); ++i) {
                    CHECK(std::abs(ds.xs[i]) <= 1.0501 && std::abs(ds.ys[i]) <= 1.0501);
                    CHECK(ds.labels[i] >= 0 && ds.labels[i] < ds.num_classes);
                }
            }
            for (int id = 0; id < 3; ++id) {
                const auto ds = ml::wasm::make_kmeans_dataset(id, 42);
                CHECK(ds.xs.size() >= 150 && ds.xs.size() == ds.ys.size());
                for (std::size_t i = 0; i < ds.xs.size(); ++i) {
                    CHECK(std::abs(ds.xs[i]) <= 1.0501 && std::abs(ds.ys[i]) <= 1.0501);
                }
            }
        }},
        {"all_five_classifiers_on_moons_and_blobs", [] {
            const auto moons = ml::wasm::make_classify_dataset(0, 42);
            const auto knn =
                ml::wasm::run_classify(moons.xs, moons.ys, moons.labels, moons.num_classes, 0, 5, 0, 24);
            CHECK(knn.train_accuracy >= 0.90);
            CHECK(knn.grid_class.size() == 24 * 24);

            const auto cart =
                ml::wasm::run_classify(moons.xs, moons.ys, moons.labels, moons.num_classes, 1, 6, 0, 24);
            CHECK(cart.train_accuracy >= 0.90);

            const auto rf =
                ml::wasm::run_classify(moons.xs, moons.ys, moons.labels, moons.num_classes, 2, 15, 6, 24);
            CHECK(rf.train_accuracy >= 0.92);

            const auto mlp =
                ml::wasm::run_classify(moons.xs, moons.ys, moons.labels, moons.num_classes, 3, 12, 120, 24);
            CHECK(mlp.train_accuracy >= 0.90);
            CHECK(mlp.loss_history.size() == 120);

            const auto logreg =
                ml::wasm::run_classify(moons.xs, moons.ys, moons.labels, moons.num_classes, 4, 25, 80, 24);
            CHECK(logreg.train_accuracy >= 0.80);

            const auto blobs = ml::wasm::make_classify_dataset(1, 42);
            const auto log_ovr =
                ml::wasm::run_classify(blobs.xs, blobs.ys, blobs.labels, blobs.num_classes, 4, 20, 60, 20);
            CHECK(log_ovr.train_accuracy >= 0.90);
            for (int cls : log_ovr.grid_class) {
                CHECK(cls >= 0 && cls < 3);
            }
        }},
        {"kmeans_steps_monotonic_wcss", [] {
            const auto ds = ml::wasm::make_kmeans_dataset(0, 42);
            const auto res = ml::wasm::run_kmeans_steps(ds.xs, ds.ys, 5, 20, 42);
            CHECK(res.num_steps >= 1);
            CHECK(res.wcss.size() == static_cast<std::size_t>(res.num_steps));
            CHECK(res.centroids_xy.size() == static_cast<std::size_t>(res.num_steps * 5 * 2));
            CHECK(res.assignments.size() == static_cast<std::size_t>(res.num_steps) * ds.xs.size());
            for (std::size_t i = 1; i < res.wcss.size(); ++i) {
                CHECK(res.wcss[i] <= res.wcss[i - 1] + 1e-9);
            }
        }},
        {"optimizer_race_rosenbrock_and_divergence_guard", [] {
            const auto race = ml::wasm::run_optimizer_race(0, -1.2, 1.5, 0.02, 200);
            const std::size_t stride = static_cast<std::size_t>(race.steps + 1) * 3;
            const double adam_final =
                race.traj[3 * stride + static_cast<std::size_t>(race.steps) * 3 + 2];
            CHECK(race.diverged[3] == 0);
            CHECK(adam_final < 2.0);

            const auto boom = ml::wasm::run_optimizer_race(0, -1.2, 1.5, 0.2, 80);
            CHECK(boom.diverged[0] == 1);
            for (double v : boom.traj) {
                CHECK(std::isfinite(v));
            }
        }},
        {"cnn_workbench_trains_and_predicts", [] {
            ml::wasm::CNNWorkbench wb;
            const auto tr = wb.train(40, 42);
            CHECK(tr.train_accuracy >= 0.90);
            CHECK(tr.conv_weights.size() == 6 * 9);
            CHECK(tr.loss_history.size() == 40);

            for (int cls = 0; cls < 4; ++cls) {
                const auto pat = ml::wasm::CNNWorkbench::make_preset_pattern(cls, 0);
                const auto pred = wb.predict(pat.data());
                CHECK(pred.feature_maps.size() == 6 * 8 * 8);
                double sum = 0.0;
                for (double p : pred.probs) {
                    CHECK(p >= 0.0 && p <= 1.0 && std::isfinite(p));
                    sum += p;
                }
                CHECK_NEAR(sum, 1.0, 1e-6);
                for (double v : pred.feature_maps) {
                    CHECK(v >= 0.0);
                }
            }
        }},
    });
}
