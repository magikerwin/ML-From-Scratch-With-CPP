#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${REPO_ROOT}/web/pkg"

mkdir -p "${OUT_DIR}"

EXPORTED_FUNCS='["_ml_in_ptr","_ml_out_ptr","_ml_out_len","_ml_gen_classify_dataset","_ml_gen_kmeans_dataset","_ml_run_classify","_ml_run_kmeans","_ml_run_optimizers","_ml_cnn_train","_ml_cnn_predict","_ml_cnn_preset"]'

em++ -std=c++17 -O3 -msimd128 -fno-rtti \
  -Wall -Wextra \
  -I"${REPO_ROOT}" -I"${REPO_ROOT}/include" \
  "${REPO_ROOT}/wasm/ml_wasm.cpp" \
  -o "${OUT_DIR}/ml_wasm.js" \
  -s MODULARIZE=1 \
  -s EXPORT_ES6=1 \
  -s ENVIRONMENT=web \
  -s ALLOW_MEMORY_GROWTH=1 \
  -s FILESYSTEM=0 \
  -s EXPORTED_FUNCTIONS="${EXPORTED_FUNCS}" \
  -s EXPORTED_RUNTIME_METHODS='["HEAPF64"]'

WASM_RAW=$(wc -c < "${OUT_DIR}/ml_wasm.wasm")
WASM_GZ=$(gzip -c "${OUT_DIR}/ml_wasm.wasm" | wc -c)
JS_RAW=$(wc -c < "${OUT_DIR}/ml_wasm.js")
JS_GZ=$(gzip -c "${OUT_DIR}/ml_wasm.js" | wc -c)

echo "Built web/pkg/ml_wasm.wasm: ${WASM_RAW} bytes raw (${WASM_GZ} bytes gzip)"
echo "Built web/pkg/ml_wasm.js:   ${JS_RAW} bytes raw (${JS_GZ} bytes gzip)"
