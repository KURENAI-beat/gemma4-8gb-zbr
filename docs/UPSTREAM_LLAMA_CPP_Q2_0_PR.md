# PR Draft: `ggml: fix Q2_0 zero-collapse (d = amax) and enable imatrix weights via signed-d ALS`

> Ready-to-submit upstream PR description for **`ggml-org/llama.cpp`** (addresses **Issue #34834**).
> Accompanying patch: [`patches/llama_cpp_q2_0_signed_als.patch`](../patches/llama_cpp_q2_0_signed_als.patch) (verified with `git apply --check -p1` against `master`).
> Standalone C11 test & benchmark: [`patches/test_q2_0_signed_als.c`](../patches/test_q2_0_signed_als.c).

---

## Suggested PR Title

```text
ggml : fix Q2_0 zero-collapse and enable imatrix weighting with signed-d ALS
```

## Summary

`GGML_TYPE_Q2_0` (block size `QK2_0 = 64`, 2.25 bpw) is currently the smallest native 2-bit format that cleanly divides non-256-multiple tensor rows such as `Gemma-4-26B-A4B` `ffn_down_exps` (`ne[0] = 704`, where `704 % 256 = 192` forces K/IQ 256-block quants to fall back to 4.50 bpw `Q4_0`/`IQ4_NL`, adding `+1.99 GiB` bloat).

However, two bugs in `ggml/src/ggml-quants.c` severely degrade `Q2_0` quality today:

1. **`quantize_row_q2_0_ref` sets `d = amax` (zero-collapse & wasted level):**
   Because `dequantize_row_q2_0` decodes `((int)q - 1) * d` (`q ∈ {0, 1, 2, 3}` → `{-1, 0, +1, +2} * d`), setting `d = amax` means:
   - Any weight with `|w| < 0.5 * amax` rounds to `q = 1` (**zero**): **`79.46%` of Gaussian weights collapse to `0.0`**!
   - Code `q = 3` (`+2 * d`) is **never emitted** (`0.00%` usage).
   - Negative scales (`d < 0`), which mirror the asymmetric grid to `{-2, -1, 0, +1} * |d|`, are **never used** (`0.00%` of blocks).
2. **`quantize_q2_0` silently ignores `quant_weights` (`imatrix`):**
   Even when `quant_weights != NULL`, lines 2130–2134 call `quantize_row_q2_0_ref(...)`, dropping the importance matrix completely.

## Proposed Fix

This patch adds a minimal, self-contained helper `quantize_block_q2_0_signed_als` and wires `quantize_row_q2_0_ref` (`qw = NULL`) and a new `quantize_row_q2_0_impl` (`quant_weights != NULL`) to it:

- Handles all-zero blocks cleanly (`d = 0.0f`, `qs = 0x55`, i.e., `q = 1` everywhere so `(1 - 1) * 0 == 0`).
- Evaluates 12 signed multi-start seeds `{-0.74, -0.60, -0.50, -0.42, -0.34, -0.27, +0.27, +0.34, +0.42, +0.50, +0.60, +0.74} * amax`, running 4 weighted Alternating Least Squares (ALS) iterations per seed over `c = clamp(roundf(w / d), -1, 2)`.
- Clamps `d` to `[-65500.0f, 65500.0f]`, converts through exact `GGML_FP32_TO_FP16` / `GGML_FP16_TO_FP32`, and selects the minimum post-FP16 weighted reconstruction error across all 12 candidates.

### Compatibility Guarantee (Zero Format / Kernel Churn)

- **On-disk GGUF format:** unchanged (`block_q2_0`, 18 bytes / 64 weights, signed FP16 `d` + 2-bit packed `qs`).
- **Dequantization (`dequantize_row_q2_0`):** unchanged.
- **CPU / CUDA / Metal / Vulkan inference kernels (`vec_dot_q2_0_q8_1`, `mmq_load_tiles_q2_0`, etc.):** unchanged.
- Uses existing `FLT_MAX`, `fabsf`, `roundf`, `memset`, `memcpy` conventions in `ggml-quants.c`.

## Verification & Benchmark (`results/llama_cpp_q2_0_c_patch_bench.json`)

Measured with `patches/test_q2_0_signed_als.c` compiled with `cc -O3 -std=c11 -Wall -Wextra -Werror` on a single `Gemma-4-26B-A4B` `ffn_down_exps` expert shape (`[2816, 704]`, `1,982,464` Gaussian weights, `30,976` `Q2_0` blocks) with log-normal channel importance `qw[j] = exp(1.2 * N(0, 1))`:

| Encoder | Weight NMSE | SQNR (dB) | `imatrix`-Weighted NMSE | `d < 0` Share | Zero Share | Code Histogram `[q=0, q=1, q=2, q=3]` | Encode Time (ms) | Throughput (MB/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Upstream `quantize_row_q2_0_ref` (`d = amax`) | `0.512903` | `2.8996` | `0.513495` | `0.0000` | `0.7946` | `[0.1030, 0.7946, 0.1024, 0.0000]` | `3.227` | `2343.51` |
| **Patched Signed-`d` ALS (unweighted)** | **`0.123037`** (`-76.01%`) | **`9.0996`** (`+6.20 dB`) | `0.123260` | `0.5054` | `0.3856` | `[0.2932, 0.3856, 0.2391, 0.0821]` | `94.727` | `79.83` |
| **Patched Signed-`d` ALS (`imatrix`-weighted)** | `0.137104` | `8.6295` | **`0.103160`** (`-79.91%` vs upstream, `-16.31%` vs unweighted) | `0.5058` | `0.3718` | `[0.3028, 0.3718, 0.2354, 0.0899]` | `118.746` | `63.69` |

Zero-block unit test: `PASSED`.

## How to Reproduce

```bash
git apply --check -p1 patches/llama_cpp_q2_0_signed_als.patch
cc -O3 -std=c11 -Wall -Wextra -Werror patches/test_q2_0_signed_als.c -lm -o /tmp/test_q2_0_signed_als
/tmp/test_q2_0_signed_als
```

## Notes for Reviewers

- For `quantize_q2_0` on very large tensors, the 12-seed × 4-iter scalar loop runs at ~64–80 MB/s single-threaded on Apple M4 (~1.2–1.5 s per `128 × 2816 × 704` layer across threads), which is negligible compared to a full `llama-quantize` pass and strictly one-time offline quantization cost.
- Once merged, downstream tools (including our `refit_gguf_scales.py` Pass 0 workaround) will no longer need to re-encode `Q2_0` blocks after `llama-quantize`.

## Checklist Before Submitting Live PR

- [ ] Populate end-to-end `llama-perplexity --kl-divergence` delta on a real `Gemma-4-26B-A4B` or `E2B` checkpoint (`results/e2b_gate_report.json` / `results/colab_26b_kld.json`).
- [ ] Run upstream `test-quantize-fns` and `test-backend-ops` on target llama.cpp checkout after applying the patch.
- [ ] Link Issue `#34834` in the GitHub PR body (`Fixes #34834` or `Addresses #34834`).
