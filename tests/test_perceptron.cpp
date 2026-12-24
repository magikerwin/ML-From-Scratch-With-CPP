#include "Perceptron/perceptron.hpp"
#include "test_utils.hpp"

#include <cstddef>
#include <stdexcept>
#include <vector>

int main() {
    return ml_test::run_tests({
        {"early_stops_and_generalizes", []() {
            const std::vector<std::vector<double>> X_train = {
                {2.7810836, 2.550537003},
                {1.465489372, 2.362125076},
                {3.396561688, 4.400293529},
                {1.38807019, 1.850220317},
                {3.06407232, 3.005305973},
                {7.627531214, 2.759262235},
                {5.332441248, 2.088626775},
                {6.922596716, 1.77106367},
                {8.675418651, -0.242068655},
                {7.673756466, 3.508563011},
            };
            const std::vector<int> y_train = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1};

            constexpr std::size_t kMaxEpochs = 50;
            ml::Perceptron model(0.1, kMaxEpochs);
            model.fit(X_train, y_train);

            CHECK(model.epochs_trained() < kMaxEpochs);
            CHECK(model.predict(X_train) == y_train);

            const std::vector<std::vector<double>> X_test = {
                {1.0, 3.0}, {2.2, 2.5}, {7.5, 1.0}, {8.5, 2.0},
            };
            const std::vector<int> y_test = {0, 0, 1, 1};
            CHECK(model.predict(X_test) == y_test);
        }},
        {"validation_errors", []() {
            CHECK_THROWS(std::invalid_argument, ml::Perceptron(0.0, 10));
            CHECK_THROWS(std::invalid_argument, ml::Perceptron(0.1, 0));

            ml::Perceptron model;
            CHECK_THROWS(std::logic_error, (void)model.predict(std::vector<double>{1.0}));
            CHECK_THROWS(std::logic_error, (void)model.epochs_trained());
            CHECK_THROWS(std::invalid_argument, model.fit({}, {}));
            CHECK_THROWS(std::invalid_argument, model.fit({{1.0}}, {0, 1}));
            CHECK_THROWS(std::invalid_argument, model.fit({{}}, {0}));
            CHECK_THROWS(std::invalid_argument, model.fit({{1.0}, {1.0, 2.0}}, {0, 1}));
            CHECK_THROWS(std::invalid_argument, model.fit({{1.0}}, {2}));

            model.fit({{1.0, 2.0}, {3.0, 4.0}}, {0, 1});
            CHECK_THROWS(std::invalid_argument, (void)model.predict(std::vector<double>{1.0}));
        }},
    });
}
