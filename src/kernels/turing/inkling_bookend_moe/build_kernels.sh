#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source="$script_dir/csrc"
out="${1:-$script_dir/hutter_grouped.so}"
nvcc="${CUDA_HOME:-/usr/local/cuda-12.6}/bin/nvcc"
include="${CUTLASS_INCLUDE:-/tmp/hutter-cutlass-5XWkMe/cutlass-3.8.0/include}"
if [[ ! -r "$include/cutlass/cutlass.h" ]]; then
    echo "Set CUTLASS_INCLUDE to the CUTLASS 3.8 include directory." >&2
    exit 1
fi

mkdir -p "$(dirname -- "$out")"
build="$(mktemp -d "$(dirname -- "$out")/.build-XXXXXX")"
trap 'rm -rf -- "$build"' EXIT
options=(--threads 4 "-I$include" -Xcompiler=-fPIC -O3 -std=c++17 -arch=sm_75)
"$nvcc" "${options[@]}" -c "$source/turing_grouped_gemm.cu" -o "$build/grouped.o"
"$nvcc" "${options[@]}" -c "$source/turing_swiglu_epilogue.cu" -o "$build/swiglu.o"
"$nvcc" "${options[@]}" -c "$source/turing_batch_anvil.cu" -o "$build/anvil.o"
"$nvcc" -shared -arch=sm_75 -o "$build/hutter_grouped.so" "$build"/{grouped,swiglu,anvil}.o
mv -- "$build/hutter_grouped.so" "$out"
