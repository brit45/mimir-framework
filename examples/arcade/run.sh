#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
build_dir="${MIMIR_ARCADE_BUILD_DIR:-$root/build-evolution}"
cmake -S "$root" -B "$build_dir" \
  -DCMAKE_BUILD_TYPE=Release -DMIMIR_BUILD_ARCADE_GAME=ON \
  -DMIMIR_VIZ_BACKEND=SFML -DENABLE_SFML=ON \
  -DENABLE_VULKAN=OFF -DENABLE_OPENCL=OFF -DENABLE_CUDA=OFF -DENABLE_ROCM=OFF \
  -DMIMIR_AUTO_DETECT_GPU_BACKENDS=OFF -DENABLE_SCRIPTING_CSHARP=OFF \
  -DMIMIR_RUNTIME_OUTPUT_DIRECTORY="$build_dir/bin"
cmake --build "$build_dir" --target mimir_arcade -j "${MIMIR_BUILD_JOBS:-2}"
export OMP_NUM_THREADS=1
export MIMIR_RUNTIME_AUTOTUNE=0
export MIMIR_DISABLE_VULKAN=1 MIMIR_DISABLE_OPENCL=1 MIMIR_DISABLE_CUDA=1 MIMIR_DISABLE_ROCM=1
exec "$build_dir/bin/mimir_arcade" "$@"
