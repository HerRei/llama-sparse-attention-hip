#!/usr/bin/env bash
# Clone llama.cpp at the base commit, apply the patch series and build the HIP backend.
# Usage: scripts/build.sh <work dir> [AMDGPU targets]
#   e.g. scripts/build.sh ~/build/llama-sparse "gfx906;gfx1200"
# JOBS (default 8) sets the number of compile jobs.
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
work=${1:?usage: build.sh <work dir> [AMDGPU targets]}
targets=${2:-gfx906;gfx1200}
base=$(cat "$repo/patches/BASE")

mkdir -p "$work"
if [ ! -d "$work/llama.cpp/.git" ]; then
    git clone https://github.com/ggml-org/llama.cpp.git "$work/llama.cpp"
fi
cd "$work/llama.cpp"
git fetch origin
git checkout -B hip-sparse-fa "$base"
git am "$repo"/patches/0*.patch

HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" cmake -S . -B build \
    -DGGML_HIP=ON -DAMDGPU_TARGETS="$targets" \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON
cmake --build build --config Release -j "${JOBS:-8}" --target test-backend-ops llama-bench llama-server
echo "built: $work/llama.cpp/build/bin"
