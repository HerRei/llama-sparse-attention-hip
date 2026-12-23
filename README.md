# llama-sparse-attention-hip

Two patches for the HIP (ROCm) backend of [llama.cpp](https://github.com/ggml-org/llama.cpp) that make flash
attention read only the key/value cells a sparse-attention model selected, instead of the whole cache. They help
Qwen4-35B-A3B (QSA layers) at long context on AMD GPUs:

| Patch | What | GPUs | Switch |
|---|---|---|---|
| `0002` | Decode and speculative verify (1 to 4 tokens) with a quantized K/V cache: the vec kernel reads only the selected cells. | all HIP GPUs; measured on gfx906 and gfx1200 | `GGML_CUDA_VEC_SPARSE=0` turns it off |
| `0003` | Prompt batches on RDNA3/4: the existing sparse MMA kernel is allowed on WMMA, for head size 256 with GQA 8. | RDNA3/4 (WMMA); measured on gfx1200 | `GGML_CUDA_WMMA_SPARSE=0` turns it off |

`0001` adds `test-backend-ops` cases for the Qwen4-35B-A3B attention shape. With both switches at 0 the kernel choice
is the same as on the base commit. The new code paths are compiled for HIP only; CUDA and MUSA keep their behaviour
(not compile-tested there).

Written with the help of Claude Code.

## Why

QSA layers select about 2,560 cells per token from the whole cache and pass that selection to `FLASH_ATTN_EXT` as a
dense -inf/0 mask plus the hint `n_kv_max` (the most cells any query can see). On the base commit, with a q8_0 cache:

- **Decode** (1 token) takes the quantized tile kernel on RDNA3/4 and the vec kernel on gfx906
  (`ggml/src/ggml-cuda/fattn.cu:1063-1066` and `:1169-1180` at the base commit). Both read every cell, so the time per
  token grows with the context. The sparse tile kernel that HIP uses for f16 caches is skipped for a quantized cache at
  GQA 8 with 1 or 2 tokens (`fattn.cu:1133-1137`: it needs more than 2 tokens or GQA >= 12). With 3 or 4 tokens
  (speculative verify) gfx906 does take the sparse tile kernel; RDNA3/4 keep the quantized tile kernel.
- **Prompt batches** on RDNA4 take the sparse tile kernel from 32k cells on, and the dense WMMA kernel below that
  (for the shape measured below: 256 tokens, 2,560 cells each).
  The sparse MMA kernel, which gathers the union of the selected cells of 8 tokens, is enabled on NVIDIA Turing+ and
  AMD CDNA only (`fattn.cu:476`).

On 2026-12-06 a profile of Qwen4-35B-A3B at 150k context on this machine showed attention at 28 % of decode time
(1.5 % at short context), and prefill attention at 46 % of the RX 9060 XT's time at 100k.

## How it works

**Decode (`0002`).** When the hint makes the selection small enough (cache >= 8192 cells and the list of a Q tile at
most a quarter of the cache), `ggml_cuda_flash_attn_ext_compact_mask` (the kernel the sparse MMA and tile paths already
use) compacts the mask into one list of selected cells per tile of 1 or 2 queries. The vec kernel then walks that list:
it reads the K/V rows and the mask values at the listed cells only. Cells past the end of a list get -inf, so the result
is the same as the dense kernel's up to rounding. The compaction kernel gains a 2-query variant (the vec kernel's
`cols_per_block = 2`). Kernel choice: on HIP, a quantized K/V with 1 to 4 tokens and a usable hint goes to the vec kernel
before the tile kernels are considered. f16 caches keep the upstream choice.

**Prompt batches (`0003`).** `ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse` also returns true on WMMA for tiles of
16 or more columns; the only sparse MMA variant WMMA compiles for this shape is (DKQ, DV, ncols1, ncols2) =
(256, 256, 8, 8). For head size 256, GQA 8 and more than 4 tokens, this path is taken before the sparse tile kernel.
The sparse MMA kernel and its thresholds are upstream code; the patch only enables it on another architecture.

## Correctness

`test-backend-ops` compares each GPU result with the CPU backend (normalized mean squared error below the per-op
limit). Run on 2026-12-23 with the patches on, ROCm 7.1.1:

| Cases | RX 9060 XT (gfx1200) | Radeon VII (gfx906) |
|---|---|---|
| New Qwen4-35B-A3B cases plus every other `nr23=[8,1]` sparse case (q8_0, q4_0, f16; 1 to 4 tokens at 16k, 64 and 67 tokens at 32k) | 35/35 | 35/35 |
| Every `FLASH_ATTN_EXT` case with the sparse hint (`-p 'n_kv_max=[1-9]'`) | 74/74 | 74/74 |
| All `FLASH_ATTN_EXT` cases (`-p '.*'`) | 4760/4760 | 4760/4760 |

The same 35 cases also pass with both switches at 0. These runs used the patched tree before one code comment was
reworded; the sparse-hint set (74 cases) was run again on the final commits and passed on both cards. Logs:
[`results/`](results/) (`test_*`: `test-backend-ops test`, `perf_*`: `test-backend-ops perf`; `sparse1` = patches on,
`sparse0` = off; the first line of each log is the filter used).

On 2026-12-06 the earlier version of these patches (on llama.cpp `845648f`) was also checked end to end with
Qwen4-35B-A3B: on a Qwen4 decode case (256/256, q8_0, 32k cells, 2048 selected) the error against the CPU was the same
with the patch on and off (1.53e-6 vs 1.50e-6 on the 9060, 2.20e-6 vs 2.45e-6 on the VII); greedy outputs on and off
matched for 61 tokens and then split at a near-tie; needle-in-a-haystack tests passed at 100k and 300k. This was not
repeated on the new base.

## Speed

### The attention op alone, measured 2026-12-23

`test-backend-ops perf` (`scripts/perf.sh`), shape of Qwen4-35B-A3B: head size 256, 2 K/V heads, GQA 8, 2,560
selected cells per token at random positions. Microseconds per call, base commit / patched. Hardware: AMD Radeon
RX 9060 XT 16 GB (gfx1200) and AMD Radeon VII 16 GB (gfx906, up to 1801 MHz core, 1000 MHz memory), Linux 7.3,
Fedora 44 ROCm 7.1.1 packages, llama.cpp `532f04bf6`.

q8_0 cache, decode (1 token):

| Cells | 9060 XT | Radeon VII |
|---|---|---|
| 8,192 | 76 / 76 | 161 / 161 |
| 16,384 | 192 / 54 | 356 / 85 |
| 32,768 | 272 / 53 | 574 / 89 |
| 65,536 | 568 / 55 | 1,140 / 100 |
| 131,072 | 1,090 / 57 | 2,284 / 104 |

q8_0 cache, speculative verify (3 tokens):

| Cells | 9060 XT | Radeon VII |
|---|---|---|
| 16,384 | 271 / 278 | 171 / 162 |
| 32,768 | 502 / 223 | 526 / 248 |
| 65,536 | 937 / 239 | 989 / 261 |
| 131,072 | 1,606 / 240 | 1,108 / 283 |

Prompt batch of 256 tokens on the 9060 XT (`0003`):

| Cells | q8_0 | f16 |
|---|---|---|
| 8,192 | 1,399 / 1,277 | 1,653 / 1,188 |
| 16,384 | 3,588 / 2,036 | 2,943 / 1,811 |
| 32,768 | 3,230 / 2,894 | 2,805 / 2,478 |
| 65,536 | 4,010 / 3,853 | 3,113 / 2,973 |
| 131,072 | 5,702 / 5,005 | 3,945 / 3,490 |

f16 decode and verify are unchanged (the upstream sparse tile kernel handles them: 31 to 47 us at every depth on
both cards). The Radeon VII prompt-batch path is not touched by either patch. Each number is one `test-backend-ops perf`
run; run-to-run differences of a few percent are noise (for example the 3-token case at 16k, where the patched build
takes the same kernel as the base). The random masks select different cells for each token, so the union over 8 tokens
is close to 8 x 2,560 cells; real QSA selections of neighbouring tokens overlap more, which favours the sparse paths.

### The whole model, measured 2026-12-06 (earlier version, not re-measured)

Qwen4-35B-A3B UD-IQ4_XS on both cards (tensor split 45/55, q8_0 K/V cache, MTP draft on the VII), llama.cpp `845648f`
plus other local patches, greedy benchmark through llama-server. These numbers come from the earlier version of the
patches on an older base and are given for context only:

| | Without the patches | With both patches |
|---|---|---|
| Writing, short chat | 71 tok/s (older build) | 78 tok/s |
| Writing at 100k depth | about 40 to 48 tok/s | 50 to 53 tok/s |
| Writing at 300k depth | 32.5 tok/s (decode patch off) | 37 tok/s |
| Reading a 300k prompt | 710 tok/s (prefill patch off) | 910 tok/s |

The whole-model numbers were not re-measured on the new base: both GPUs belong to a chat service that loads this model
on demand, and a benchmark load of the 19 GB model would have blocked it or made it fail to load.

## Use

```sh
scripts/build.sh ~/build/llama-sparse "gfx906;gfx1200"   # clone, apply, build (needs ROCm, hipconfig, cmake)
scripts/test.sh  ~/build/llama-sparse/llama.cpp/build/bin ROCm0
scripts/perf.sh  ~/build/llama-sparse/llama.cpp/build/bin ROCm0
```

Or by hand, on llama.cpp at the commit in [`patches/BASE`](patches/BASE):

```sh
git checkout -b hip-sparse-fa "$(cat /path/to/this/repo/patches/BASE)"
git am /path/to/this/repo/patches/0*.patch
cmake -S . -B build -DGGML_HIP=ON -DAMDGPU_TARGETS="gfx906;gfx1200" -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
```

Both paths are on by default. `GGML_CUDA_VEC_SPARSE=0` or `GGML_CUDA_WMMA_SPARSE=0` in the environment of
`llama-server` turns one off; they are read once per process.

The measurements above were built in a rootless Fedora 44 container with Fedora's ROCm 7.1.1 packages
(`rocm-hip-devel`, `hipblas-devel`, `rocblas-devel`) and run in a runtime container with `/dev/kfd` and the render nodes
passed through.

## Limits

- Only the mask-plus-hint path is changed. When the model passes K/V row lists (`ggml_flash_attn_ext_rows`, used by
  qwen4exp when every device supports it), these patches do nothing. On the base commit HIP does not support row lists
  for this op (`fattn.cu:1044-1047`), so Qwen4 on AMD uses the mask path.
- The decode thresholds (cache >= 8192 cells, list <= 1/4 of the cache) were not tuned per GPU. Below them the base
  kernel choice is kept.
- f16 caches keep the upstream kernel choice at decode. A q8_0 cache with the patch (53 to 57 us per call on the
  9060 XT) is still slower than an f16 cache through the sparse tile kernel (31 to 35 us); a sparse tile path with row
  conversion for quantized caches at GQA 8 was not tried.
- `0003` only covers head size 256 with GQA 8 (the Qwen4-35B-A3B shape) and was measured on gfx1200 only, not on RDNA3.
- No tuning of the sparse MMA thresholds for WMMA: they are the ones upstream uses for CDNA.
- Tested on Linux with ROCm 7.1.1 only.

## Upstream status (checked 2026-12-23)

- llama.cpp master `532f04bf6` (2026-12-23) has no sparse vec decode on HIP and does not enable the sparse MMA kernel on
  WMMA. Related work that is merged: sparse tile flash attention on GCN
  ([#30370](https://github.com/ggml-org/llama.cpp/pull/30370)) and on RDNA2/3/4 and CDNA
  ([#32741](https://github.com/ggml-org/llama.cpp/pull/32741), 2026-12-18), sparse decode for a q8_0 cache in the
  CUDA MMA kernel ([#33682](https://github.com/ggml-org/llama.cpp/pull/33682)), K/V row lists for QSA
  ([#33007](https://github.com/ggml-org/llama.cpp/pull/33007)), and the same idea as `0002` for the Metal vec kernel
  (commit `826fad959`).
- Open pull requests [#33992](https://github.com/ggml-org/llama.cpp/pull/33992) and
  [#35400](https://github.com/ggml-org/llama.cpp/pull/35400) add K/V row list support on RDNA3/4. If one is merged,
  Qwen4 on RDNA3/4-only setups would take the row-list path and these patches would no longer apply there. Neither
  covers gfx906; with a gfx906 card holding layers, the row-list probe fails for the whole model
  (`src/llama-context.cpp:744-790`) and the mask path stays in use.
- These patches have not been submitted upstream.

## License

MIT, the same as llama.cpp; see [`LICENSE`](LICENSE). The patches modify llama.cpp files, which are
Copyright (c) 2023-2026 The ggml authors.
