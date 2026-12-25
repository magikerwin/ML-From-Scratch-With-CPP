#include "wasm/ml_wasm_core.hpp"

#include <emscripten/emscripten.h>

#include <cstddef>
#include <memory>
#include <vector>

namespace {

std::vector<double> g_in;
std::vector<double> g_out;
std::unique_ptr<ml::wasm::CNNWorkbench> g_cnn;

} // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE
double* ml_in_ptr(int size) {
    if (size < 0) {
        size = 0;
    }
    g_in.resize(static_cast<std::size_t>(size));
    return g_in.data();
}

EMSCRIPTEN_KEEPALIVE
const double* ml_out_ptr() {
    return g_out.data();
}

EMSCRIPTEN_KEEPALIVE
int ml_out_len() {
    return static_cast<int>(g_out.size());
}

EMSCRIPTEN_KEEPALIVE
int ml_gen_classify_dataset(int dataset_id, int seed) {
    try {
        const auto ds = ml::wasm::make_classify_dataset(dataset_id, static_cast<unsigned int>(seed));
        const std::size_t n = ds.xs.size();
        g_out.clear();
        g_out.reserve(2 + n * 3);
        g_out.push_back(static_cast<double>(ds.num_classes));
        g_out.push_back(static_cast<double>(n));
        for (std::size_t i = 0; i < n; ++i) {
            g_out.push_back(ds.xs[i]);
            g_out.push_back(ds.ys[i]);
            g_out.push_back(static_cast<double>(ds.labels[i]));
        }
        return static_cast<int>(g_out.size());
    } catch (...) {
        g_out.clear();
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE
int ml_gen_kmeans_dataset(int dataset_id, int seed) {
    try {
        const auto ds = ml::wasm::make_kmeans_dataset(dataset_id, static_cast<unsigned int>(seed));
        const std::size_t n = ds.xs.size();
        g_out.clear();
        g_out.reserve(1 + n * 2);
        g_out.push_back(static_cast<double>(n));
        for (std::size_t i = 0; i < n; ++i) {
            g_out.push_back(ds.xs[i]);
            g_out.push_back(ds.ys[i]);
        }
        return static_cast<int>(g_out.size());
    } catch (...) {
        g_out.clear();
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE
int ml_run_classify(int n,
                    int num_classes,
                    int model_id,
                    double param1,
                    double param2,
                    int grid_res,
                    int seed) {
    try {
        if (n <= 0 || g_in.size() < static_cast<std::size_t>(n) * 3) {
            return -1;
        }
        const auto nu = static_cast<std::size_t>(n);
        std::vector<double> xs(nu);
        std::vector<double> ys(nu);
        std::vector<int> labels(nu);
        for (std::size_t i = 0; i < nu; ++i) {
            xs[i] = g_in[i * 3];
            ys[i] = g_in[i * 3 + 1];
            labels[i] = static_cast<int>(g_in[i * 3 + 2]);
        }

        const auto res = ml::wasm::run_classify(xs,
                                                ys,
                                                labels,
                                                num_classes,
                                                model_id,
                                                param1,
                                                param2,
                                                grid_res,
                                                ml::wasm::kDefaultDomainMin,
                                                ml::wasm::kDefaultDomainMax,
                                                static_cast<unsigned int>(seed));
        const std::size_t grid_n = res.grid_class.size();
        const std::size_t loss_n = res.loss_history.size();
        g_out.clear();
        g_out.reserve(3 + grid_n * 2 + loss_n);
        g_out.push_back(res.train_accuracy);
        g_out.push_back(static_cast<double>(res.grid_res));
        g_out.push_back(static_cast<double>(loss_n));
        for (int cls : res.grid_class) {
            g_out.push_back(static_cast<double>(cls));
        }
        for (double conf : res.grid_conf) {
            g_out.push_back(conf);
        }
        for (double loss : res.loss_history) {
            g_out.push_back(loss);
        }
        return static_cast<int>(g_out.size());
    } catch (...) {
        g_out.clear();
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE
int ml_run_kmeans(int n, int k, int max_iter, int seed) {
    try {
        if (n <= 0 || g_in.size() < static_cast<std::size_t>(n) * 2) {
            return -1;
        }
        const auto nu = static_cast<std::size_t>(n);
        std::vector<double> xs(nu);
        std::vector<double> ys(nu);
        for (std::size_t i = 0; i < nu; ++i) {
            xs[i] = g_in[i * 2];
            ys[i] = g_in[i * 2 + 1];
        }
        const auto res =
            ml::wasm::run_kmeans_steps(xs, ys, k, max_iter, static_cast<unsigned int>(seed));

        g_out.clear();
        g_out.reserve(3 + res.wcss.size() + res.centroids_xy.size() + res.assignments.size());
        g_out.push_back(static_cast<double>(res.num_steps));
        g_out.push_back(static_cast<double>(res.k));
        g_out.push_back(static_cast<double>(nu));
        for (double w : res.wcss) {
            g_out.push_back(w);
        }
        for (double c : res.centroids_xy) {
            g_out.push_back(c);
        }
        for (int a : res.assignments) {
            g_out.push_back(static_cast<double>(a));
        }
        return static_cast<int>(g_out.size());
    } catch (...) {
        g_out.clear();
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE
int ml_run_optimizers(int surface_id, double start_x, double start_y, double lr, int steps) {
    try {
        const auto res = ml::wasm::run_optimizer_race(surface_id, start_x, start_y, lr, steps);
        g_out.clear();
        g_out.reserve(6 + res.traj.size());
        g_out.push_back(static_cast<double>(res.steps));
        for (int d : res.diverged) {
            g_out.push_back(static_cast<double>(d));
        }
        for (double v : res.traj) {
            g_out.push_back(v);
        }
        return static_cast<int>(g_out.size());
    } catch (...) {
        g_out.clear();
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE
int ml_cnn_train(int epochs, int seed) {
    try {
        g_cnn = std::make_unique<ml::wasm::CNNWorkbench>();
        const auto tr = g_cnn->train(epochs, static_cast<unsigned int>(seed));
        const std::size_t hist_n = tr.loss_history.size();
        g_out.clear();
        g_out.reserve(2 + hist_n * 2 + tr.conv_weights.size());
        g_out.push_back(tr.train_accuracy);
        g_out.push_back(static_cast<double>(hist_n));
        for (double v : tr.loss_history) {
            g_out.push_back(v);
        }
        for (double v : tr.accuracy_history) {
            g_out.push_back(v);
        }
        for (double w : tr.conv_weights) {
            g_out.push_back(w);
        }
        return static_cast<int>(g_out.size());
    } catch (...) {
        g_out.clear();
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE
int ml_cnn_predict() {
    try {
        if (!g_cnn || g_in.size() < 64) {
            return -1;
        }
        const auto pred = g_cnn->predict(g_in.data());
        g_out.clear();
        g_out.reserve(4 + pred.feature_maps.size());
        for (double p : pred.probs) {
            g_out.push_back(p);
        }
        for (double f : pred.feature_maps) {
            g_out.push_back(f);
        }
        return static_cast<int>(g_out.size());
    } catch (...) {
        g_out.clear();
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE
int ml_cnn_preset(int cls, int shift) {
    try {
        g_out = ml::wasm::CNNWorkbench::make_preset_pattern(cls, shift);
        return static_cast<int>(g_out.size());
    } catch (...) {
        g_out.clear();
        return -1;
    }
}

} // extern "C"
