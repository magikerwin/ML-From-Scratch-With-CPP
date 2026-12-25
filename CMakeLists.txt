cmake_minimum_required(VERSION 3.16)
project(MLFromScratchWithCPP LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ML_WERROR "Treat compiler warnings as errors" OFF)
option(ML_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(ML_ENABLE_NATIVE_ARCH "Enable -march=native for local SIMD/AVX2 optimization" OFF)

add_library(ml_compile_options INTERFACE)
target_include_directories(
    ml_compile_options
    INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(ml_compile_options INTERFACE -Wall -Wextra -Wpedantic)
    if(ML_WERROR)
        target_compile_options(ml_compile_options INTERFACE -Werror)
    endif()
    if(ML_ENABLE_NATIVE_ARCH)
        target_compile_options(ml_compile_options INTERFACE -march=native)
    endif()
    if(ML_ENABLE_SANITIZERS)
        target_compile_options(ml_compile_options INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(ml_compile_options INTERFACE -fsanitize=address,undefined)
    endif()
endif()

add_executable(simple_linear_reg SimpleLinearReg/main.cpp)
target_link_libraries(simple_linear_reg PRIVATE ml_compile_options)

add_executable(multivar_linear_reg MultiVarLinearRegWithSGD/main.cpp)
target_link_libraries(multivar_linear_reg PRIVATE ml_compile_options)

add_executable(logistic_reg LogisticRegWithSGD/main.cpp)
target_link_libraries(logistic_reg PRIVATE ml_compile_options)

add_executable(perceptron Perceptron/main.cpp)
target_link_libraries(perceptron PRIVATE ml_compile_options)

add_executable(knn k-nn/main.cpp)
target_link_libraries(knn PRIVATE ml_compile_options)

add_executable(kmeans k-means/main.cpp)
target_link_libraries(kmeans PRIVATE ml_compile_options)

add_executable(decision_tree RegressionTrees/main.cpp)
target_link_libraries(decision_tree PRIVATE ml_compile_options)

add_executable(mlp MLPWithBP/main.cpp)
target_link_libraries(mlp PRIVATE ml_compile_options)

add_executable(optimizer Optimizer/main.cpp)
target_link_libraries(optimizer PRIVATE ml_compile_options)

add_executable(random_forest RandomForest/main.cpp)
target_link_libraries(random_forest PRIVATE ml_compile_options)

add_executable(collaborative_filtering CollaborativeFiltering/main.cpp)
target_link_libraries(collaborative_filtering PRIVATE ml_compile_options)

add_executable(cnn CNN/main.cpp)
target_link_libraries(cnn PRIVATE ml_compile_options)

add_executable(pca PCA/main.cpp)
target_link_libraries(pca PRIVATE ml_compile_options)

add_executable(export_plot_data scripts/export_plot_data.cpp)
target_link_libraries(export_plot_data PRIVATE ml_compile_options)
target_compile_definitions(
    export_plot_data
    PRIVATE ML_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
)

add_executable(bench_cpp benchmarks/bench_cpp.cpp)
target_link_libraries(bench_cpp PRIVATE ml_compile_options)

include(CTest)

if(BUILD_TESTING)
    foreach(test_name
        test_matrix
        test_csv_metrics
        test_preprocessing
        test_simple_linear_reg
        test_multivar_linear_reg
        test_logistic_reg
        test_optimizer
        test_knn
        test_kmeans
        test_decision_tree
        test_perceptron
        test_mlp
        test_random_forest
        test_collaborative_filtering
        test_cnn
        test_datasets_eval
        test_wasm_core
        test_pca
    )
        add_executable(${test_name} tests/${test_name}.cpp)
        target_link_libraries(${test_name} PRIVATE ml_compile_options)
        add_test(NAME ${test_name} COMMAND ${test_name})
    endforeach()

    target_compile_definitions(
        test_kmeans
        PRIVATE ML_KMEANS_CSV="${CMAKE_CURRENT_SOURCE_DIR}/k-means/mall_customers.csv"
    )
    target_compile_definitions(
        test_csv_metrics
        PRIVATE ML_KMEANS_CSV="${CMAKE_CURRENT_SOURCE_DIR}/k-means/mall_customers.csv"
    )
    target_compile_definitions(
        test_datasets_eval
        PRIVATE ML_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
    )
    target_compile_definitions(
        test_pca
        PRIVATE ML_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
    )
endif()
