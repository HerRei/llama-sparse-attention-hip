# Logs

Measured 2026-12-23 on an AMD Radeon RX 9060 XT (gfx1200, `ROCm0`) and an AMD Radeon VII (gfx906, `ROCm1`),
ROCm 7.1.1, llama.cpp `532f04bf6` plus the patches in `../patches`. ANSI colour codes were removed.

| File | Command |
|---|---|
| `test_new-cases_*` | `test-backend-ops test -o FLASH_ATTN_EXT -b <dev> -p 'nr23=.8,1.,.*n_kv_max=[1-9]'` |
| `test_all-sparse_*` | `test-backend-ops test -o FLASH_ATTN_EXT -b <dev> -p 'n_kv_max=[1-9]'` |
| `test_all-fa_*.log.gz` | `test-backend-ops test -o FLASH_ATTN_EXT -b <dev> -p '.*'` |
| `perf_*` | `test-backend-ops perf -o FLASH_ATTN_EXT -b <dev> -p 'nr23=.8,1.,kv=[0-9]+,nb=(1\|3\|256),.*n_kv_max=2560'` |

`sparse1`: `GGML_CUDA_VEC_SPARSE=1 GGML_CUDA_WMMA_SPARSE=1`; `sparse0`: both 0 (the kernel choice of the base commit).
`final-build`: run again on the final commits (the other runs used the same code with one comment worded differently).
