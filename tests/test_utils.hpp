#ifndef ML_TEST_UTILS_HPP
#define ML_TEST_UTILS_HPP

#include <cmath>
#include <exception>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace ml_test {

struct TestCase {
    std::string name;
    std::function<void()> fn;
};

inline int g_failures = 0;

inline void check(bool condition, const char* expr, const char* file, int line) {
    if (!condition) {
        std::cerr << file << ':' << line << ": CHECK failed: " << expr << '\n';
        ++g_failures;
    }
}

inline void check_near(double actual,
                       double expected,
                       double tol,
                       const char* actual_expr,
                       const char* expected_expr,
                       const char* file,
                       int line) {
    if (std::isnan(actual) || std::isnan(expected) || std::fabs(actual - expected) > tol) {
        std::cerr << file << ':' << line << ": CHECK_NEAR failed: " << actual_expr << " ("
                  << actual << ") vs " << expected_expr << " (" << expected << "), tol=" << tol
                  << '\n';
        ++g_failures;
    }
}

template <typename ExceptionType, typename Fn>
void check_throws(Fn&& fn, const char* expr, const char* file, int line) {
    try {
        fn();
    } catch (const ExceptionType&) {
        return;
    } catch (const std::exception& e) {
        std::cerr << file << ':' << line << ": CHECK_THROWS(" << expr
                  << ") caught unexpected exception: " << e.what() << '\n';
        ++g_failures;
        return;
    } catch (...) {
        std::cerr << file << ':' << line << ": CHECK_THROWS(" << expr
                  << ") caught unknown exception\n";
        ++g_failures;
        return;
    }
    std::cerr << file << ':' << line << ": CHECK_THROWS failed (no exception): " << expr << '\n';
    ++g_failures;
}

inline int run_tests(const std::vector<TestCase>& tests) {
    int passed = 0;
    for (const auto& test : tests) {
        const int before = g_failures;
        try {
            test.fn();
        } catch (const std::exception& e) {
            std::cerr << "[FAIL] " << test.name << ": uncaught exception: " << e.what() << '\n';
            ++g_failures;
        } catch (...) {
            std::cerr << "[FAIL] " << test.name << ": uncaught unknown exception\n";
            ++g_failures;
        }
        if (g_failures == before) {
            std::cout << "[PASS] " << test.name << '\n';
            ++passed;
        } else {
            std::cout << "[FAIL] " << test.name << '\n';
        }
    }
    std::cout << passed << '/' << tests.size() << " tests passed\n";
    return g_failures == 0 ? 0 : 1;
}

} // namespace ml_test

#define CHECK(expr) ::ml_test::check((expr), #expr, __FILE__, __LINE__)
#define CHECK_NEAR(actual, expected, tol) \
    ::ml_test::check_near((actual), (expected), (tol), #actual, #expected, __FILE__, __LINE__)
#define CHECK_THROWS(exception_type, stmt) \
    ::ml_test::check_throws<exception_type>([&]() { stmt; }, #stmt, __FILE__, __LINE__)

#endif // ML_TEST_UTILS_HPP
