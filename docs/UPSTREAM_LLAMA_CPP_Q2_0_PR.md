# PR Draft: `ggml: improve Q2_0 dense-PTQ quantization and enable imatrix weights via signed-d ALS`

> Ready-to-submit upstream PR description for **`ggml-org/llama.cpp`** (related to **Issue #34834**).
> Accompanying patch: [`patches/llama_cpp_q2_0_signed_als.patch`](../patches/llama_cpp_q2_0_signed_als.patch) (verified with `git apply --check -p1` against `master`).
> Standalone C11 test & benchmark: [`patches/test_q2_0_signed_als.c`](../patches/test_q2_0_signed_als.c).

---

## Suggested PR Title

```text
ggml : improve Q2_0 PTQ quality and enable imatrix weighting with signed-d ALS
```

## Summary

`GGML_TYPE_Q2_0` (block size `QK2_0 = 64`, 2.25 bpw) is currently the smallest native 2-bit format that cleanly divides non-256-multiple tensor rows such as `Gemma-4-26B-A4B` `ffn_down_exps` (`ne[0] = 704`, where `704 % 256 = 192` forces K/IQ 256-block quants to fall back to 4.50 bpw `Q4_0`/`IQ4_NL`, adding `+1.99 GiB` bloat).

While `quantize_row_q2_0_ref`'s `d = amax` heuristic is exact for **ternary QAT models** (`{-a, 0, +a}`, where NMSE ≈ 0), two limitations appear when `Q2_0` is used for **dense-model post-training quantization (PTQ)**:

1. **`d = amax` collapses dense Gaussian weights to zero and never uses `q = 3` or `d < 0`:**
   Because `dequantize_row_q2_0` decodes `((int)q - 1) * d` (`q ∈ {0, 1, 2, 3}` → `{-1, 0, +1, +2} * d`), setting `d = amax` on non-ternary weights causes:
   - Any weight with `|w| < 0.5 * amax` to round to `q = 1` (**zero**, ~`79.5%` on iid Gaussian weights).
   - Code `q = 3` (`+2 * d`) to be unused (`0.00%`).
   - Negative scales (`d < 0`), which mirror the asymmetric grid to `{-2, -1, 0, +1} * |d|`, to be unused (`0.00%`).
2. **`quantize_q2_0` ignores `quant_weights` (`imatrix`):**
   Even when `quant_weights != NULL`, lines 2130–2134 call `quantize_row_q2_0_ref(...)`, dropping the importance matrix completely.

*(Credit: prior work by **Myric** on Nemotron-3.5-Lightning demonstrated that improving the `Q2_0` encoder + enabling `imatrix` yields substantial real-model PPL gains, `12.65 -> 7.84`. This patch builds on that insight with a 12-seed signed-`d` ALS solver that preserves exact reconstruction on ternary blocks as well.)*

## Proposed Fix

This patch adds a minimal, self-contained helper `quantize_block_q2_0_signed_als` and wires `quantize_row_q2_0_ref` (`qw = NULL`) and a new `quantize_row_q2_0_impl` (`quant_weights != NULL`) to it:

- Handles all-zero blocks cleanly (`d = 0.0f`, `qs = 0x55`, i.e., `q = 1` everywhere so `(1 - 1) * 0 == 0`).
- Evaluates 12 signed multi-start seeds `{-0.74, -0.60, -0.50, -0.42, -0.34, -0.27, +0.27, +0.34, +0.42, +0.50, +0.60, +0.74} * amax`, running 4 weighted Alternating Least Squares (ALS) iterations per seed over `c = clamp(roundf(w / d), -1, 2)`.
- Clamps `d` to `[-65500.0f, 65500.0f]`, converts through exact `GGML_FP32_TO_FP16` / `GGML_FP16_TO_FP32`, and selects the minimum post-FP16 weighted reconstruction error across all 12 candidates.

### Compatibility Guarantee (Zero Format / Kernel Churn)

- **On-disk GGUF format:** unchanged (`block_q2_0`, 18 bytes / 64 weights, signed FP16 `d` + 2-bit packed `qs`).
- **Dequantization (`dequantize_row_q2_0`):** unchanged.
- **CPU / CUDA / Metal / Vulkan inference kernels (`vec_dot_q2_0_q8_1`, `ggml_cuda_mmq_load_tiles_q2_0`, `dequantize_q2_0`, `ggml_vec_dot_q2_0_q8_0_generic`):** unchanged (all verified in upstream source to load `block_q2_0.d` as signed FP16 -> float without sign assumptions).
- **Synthetic benchmark note:** On iid Gaussian synthetic weights below, ~67 percentage points of the `-76.01%` NMSE drop come from moving off `d = amax` (e.g. `d = amax/2`), while Signed-`d` ALS adds `-18–33%` over `d = amax/2` (and heavy-tailed real weights show smaller relative drops than iid Gaussian). Real-model CUDA `E2B` and `26B-A4B` measurements are reported in **Real-Model Verification** below.
- Uses existing `FLT_MAX`, `fabsf`, `roundf`, `memset`, `memcpy` conventions in `ggml-quants.c`.

## Verification & Benchmark (`results/llama_cpp_q2_0_c_patch_bench.json`)

Measured with `patches/test_q2_0_signed_als.c` compiled with `cc -O3 -std=c11 -Wall -Wextra -Werror` on a single `Gemma-4-26B-A4B` `ffn_down_exps` expert shape (`[2816, 704]`, `1,982,464` Gaussian weights, `30,976` `Q2_0` blocks) with log-normal channel importance `qw[j] = exp(1.2 * N(0, 1))`:

| Encoder | Weight NMSE | SQNR (dB) | `imatrix`-Weighted NMSE | `d < 0` Share | Zero Share | Code Histogram `[q=0, q=1, q=2, q=3]` | Encode Time (ms) | Throughput (MB/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Upstream `quantize_row_q2_0_ref` (`d = amax`) | `0.512903` | `2.8996` | `0.513495` | `0.0000` | `0.7946` | `[0.1030, 0.7946, 0.1024, 0.0000]` | `3.227` | `2343.51` |
| **Patched Signed-`d` ALS (unweighted)** | **`0.123037`** (`-76.01%`) | **`9.0996`** (`+6.20 dB`) | `0.123260` | `0.5054` | `0.3856` | `[0.2932, 0.3856, 0.2391, 0.0821]` | `94.727` | `79.83` |
| **Patched Signed-`d` ALS (`imatrix`-weighted)** | `0.137104` | `8.6295` | **`0.103160`** (`-79.91%` vs upstream, `-16.31%` vs unweighted) | `0.5058` | `0.3718` | `[0.3028, 0.3718, 0.2354, 0.0899]` | `118.746` | `63.69` |

Zero-block unit test: `PASSED`.

### Real-Model Verification (Live CUDA `sm_75` & `sm_89`)

Measured end-to-end with `refit_gguf_scales.py` Pass 0 (identical signed-`d` 4-level `imatrix` ALS algorithm, `+0 B` delta):

| Checkpoint | GPU | Metric | Upstream `Q2_0` (`d = amax`) | Patched Signed-`d` `Q2_0` ALS | Delta / Notes |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **`Gemma-4-E2B` Proxy** (`results/e2b_gate_report.md`, Run 3 `72a74d1`) | T4 (`sm_75`) | Holdout Mean KLD | `7.2498` *(Run 1: `8.6251`, corrupt UTF-8 `0xc2`, `0/8` tool-call)* | **`0.7751`** | **`-89.31%`**, `neg_d_share = 0.537..0.576`, `93.34 tok/s` |
| **`Gemma-4-26B-A4B`** (`results/colab_26b_moe.json`, `results/colab_26b_moe_refit_summary.json`) | L4 (`sm_89`) | `30/30` `ffn_down_exps` Weight MSE (`7.61B`, `ne[0]=704`) | Baseline | **`-71.85%` to `-75.69%`** (mean **`-74.96%`**) | `neg_d_share = 0.507..0.509`, `0 B` delta |
| **`Gemma-4-26B-A4B`** (`6.6797 GiB` Legacy v1) | L4 (`sm_89`) / RTX 4060 | Holdout PPL / Median KLD / `<\|tool_call>` / Decode | — | **`PPL 16.5029 ± 0.75377`** / **`0.3430`** / **`8/8`** / **`113.59 tok/s`** L4 (`104.2 tok/s` RTX 4060) | Native CUDA `Q2_0` kernels, zero padding |
| **`Gemma-4-26B-A4B`** (`6.4435 GiB` **`ThinkA-6600M`**, `results/gcp_26b_think_sweep_summary.json`) | L4 (`sm_89`) | KLD (`med`/`mean`) / VRAM `16K q8_0` / `<\|tool_call>` / Think ON | — | **`0.1264` / `0.5092`** / **`7,716 MiB` PASS** / **`8/8`** / **`10/10 & 6/6`** (`100.69 tok/s`) | Protecting `attn_*`=`Q4_K` & shared `ffn_*`=`IQ4_NL` + Signed-`Q2_0` ALS |

### Upstream `llama.cpp` Test Suite Verification (`533fce6`, Apple Silicon CPU)

- `git apply --check -p1` & `git apply -p1` on `ggml-org/llama.cpp` `533fce6`: **clean** (`ggml/src/ggml-quants.c`, `108 insertions(+), 24 deletions(-)`).
- `./build/bin/test-quantize-fns` (including `Testing q2_0`): **PASSED (exit `0`)**.
- `./build/bin/test-backend-ops test -b CPU -o MUL_MAT -p "type_a=q2_0"`: **`85/85 tests passed` | `Backend CPU: OK` | `2/2 backends passed` | `OK`**.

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

- [x] Populate end-to-end `llama-perplexity --kl-divergence` delta on a real `Gemma-4-26B-A4B` or `E2B` checkpoint (`results/e2b_gate_report.md` / `results/colab_26b_moe.json` / `results/colab_26b_moe_refit_summary.json`).
- [x] Run upstream `test-quantize-fns` and `test-backend-ops` on target llama.cpp checkout (`533fce6`) after applying the patch (`test-quantize-fns` exit `0` incl. `q2_0`; `test-backend-ops -b CPU -o MUL_MAT -p "type_a=q2_0"` **`85/85 tests passed`**, `Backend CPU: OK`).
- [ ] Link Issue `#34834` in the GitHub PR body (`Fixes #34834` or `Addresses #34834`).
