#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
build_dir="$root/build-evolution"
cmake -S "$root" -B "$build_dir" \
  -DCMAKE_BUILD_TYPE=Release -DMIMIR_BUILD_EVOLUTION_GAME=ON \
  -DMIMIR_VIZ_BACKEND=SFML -DENABLE_SFML=ON \
  -DENABLE_VULKAN=OFF -DENABLE_OPENCL=OFF -DENABLE_CUDA=OFF -DENABLE_ROCM=OFF \
  -DMIMIR_AUTO_DETECT_GPU_BACKENDS=OFF -DENABLE_SCRIPTING_CSHARP=OFF \
  -DMIMIR_RUNTIME_OUTPUT_DIRECTORY="$build_dir/bin"
cmake --build "$build_dir" --target mimir_evolution -j "${MIMIR_BUILD_JOBS:-2}"
use_human=1
for argument in "$@"; do
  case "$argument" in --file|--sequence|--self-test|--help|--knowledge) use_human=0;; esac
 done
if [[ $use_human == 1 ]]; then
  set -- --file "$root/examples/evolution/sequences/human_program_demo.fasta" \
    --genetic-config "$root/examples/evolution/genetics/human_reference_testicular.json" "$@"
fi
exec "$build_dir/bin/mimir_evolution" "$@"
