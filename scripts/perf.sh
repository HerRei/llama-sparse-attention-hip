#!/usr/bin/env bash
# Speed of the FLASH_ATTN_EXT op alone (test-backend-ops perf) at the Qwen4-35B-A3B attention shape:
# 256/256 head size, 2 K/V heads, GQA 8, 2560 selected cells per token, 1, 3 and 256 tokens, 8k to 128k cells.
# Prints microseconds per call with the patches on and off.
# Usage: scripts/perf.sh <build/bin dir> <backend, e.g. ROCm0> [log dir]
set -u

bin=${1:?usage: perf.sh <build/bin dir> <backend> [log dir]}
dev=${2:?backend}
logs=${3:-results}
filter='nr23=.8,1.,kv=[0-9]+,nb=(1|3|256),.*n_kv_max=2560'
mkdir -p "$logs"

for sw in 1 0; do
    GGML_CUDA_VEC_SPARSE=$sw GGML_CUDA_WMMA_SPARSE=$sw \
        "$bin/test-backend-ops" perf -o FLASH_ATTN_EXT -b "$dev" -p "$filter" > "$logs/perf_${dev}_sparse${sw}.log" 2>&1
done

summ() {
    grep -a 'us/run' "$1" | sed -E 's/.*nr23=\[8,1\],kv=([0-9]+),nb=([0-9]+),.*type_K=([a-z0-9_]+).*- *([0-9.]+) us\/run.*/\3 \1 \2 \4/'
}
echo "type kv tokens us_off us_on off/on"
join -j1 <(summ "$logs/perf_${dev}_sparse0.log" | awk '{print $1"_"$2"_"$3, $4}' | sort) \
         <(summ "$logs/perf_${dev}_sparse1.log" | awk '{print $1"_"$2"_"$3, $4}' | sort) |
    awk '{split($1, k, "_"); if (k[1] == "q8") { t = "q8_0"; kv = k[3]; nb = k[4] } else { t = k[1]; kv = k[2]; nb = k[3] }
          printf "%s %s %s %s %s %.2f\n", t, kv, nb, $2, $3, $2/$3}' | sort -k1,1 -k3,3n -k2,2n
