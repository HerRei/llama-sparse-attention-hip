#!/usr/bin/env bash
# Correctness: test-backend-ops compares FLASH_ATTN_EXT on one GPU with the CPU backend,
# with the patches on and off (off = the kernel choice of the base commit).
# Usage: scripts/test.sh <build/bin dir> <backend, e.g. ROCm0> [params regex] [log dir]
# The default regex selects every case with the sparse hint (n_kv_max > 0). Use '.*' for all FLASH_ATTN_EXT cases.
set -u

bin=${1:?usage: test.sh <build/bin dir> <backend> [params regex] [log dir]}
dev=${2:?backend}
filter=${3:-n_kv_max=[1-9]}
logs=${4:-results}
mkdir -p "$logs"

for sw in 1 0; do
    log="$logs/test_${dev}_sparse${sw}.log"
    GGML_CUDA_VEC_SPARSE=$sw GGML_CUDA_WMMA_SPARSE=$sw \
        "$bin/test-backend-ops" test -o FLASH_ATTN_EXT -b "$dev" -p "$filter" > "$log" 2>&1
    rc=$?
    echo "$dev sparse=$sw rc=$rc: $(grep -a -E 'tests passed' "$log" | tr -s ' ') failures=$(grep -a -c 'FAIL' "$log")"
done
