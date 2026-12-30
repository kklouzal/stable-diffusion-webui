#!/bin/bash
# Compiles kernels/*.cu for the GB10 into one library: build.sh OUTPUT.so  (run inside the image; needs no GPU)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); out=$1; work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
torch=$(python -c 'import importlib.util as u; print(u.find_spec("torch").submodule_search_locations[0])')
flags=(-std=c++20 -O3 -arch=sm_121 -Xcompiler -fPIC -DNDEBUG --expt-relaxed-constexpr --expt-extended-lambda -Xcudafe --diag_suppress=20012
  -I/opt/pytorch/pytorch/third_party/flash-attention/csrc/flash_attn/src -I/opt/pytorch/ao/third_party/cutlass/include -I"$torch/include")
pids=()
for f in "$here"/kernels/*.cu; do
  math=--use_fast_math; [ "$(basename "$f")" = snake.cu ] && math=--ftz=true  # the only kernel with fp32 results: exact sine, exponential and division
  nvcc "${flags[@]}" $math -c -o "$work/$(basename "$f" .cu).o" "$f" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
nvcc -arch=sm_121 -shared -Xcompiler -fPIC -o "$work/kernels.so" "$work"/*.o
mv "$work/kernels.so" "$out"
