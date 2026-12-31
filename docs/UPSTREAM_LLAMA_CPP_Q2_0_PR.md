# Upstream Validation Report for `ggml-org/llama.cpp` Issue `#34834` & PR `#33935`

> **Submission Strategy (`2026-12-30`):** Do **NOT** open a duplicate PR. Upstream already has open **PR `#33935`** and **Issue `#34834`** (`@saim-x`, branch `fix/q2-0-signed-4level`). Under identical conditions on `Gemma-4-26B-A4B`, **`PR #33935`** showed the best Mean KLD (`1.1386`), Full PPL (`1,312.96`), Top-1 (`50.52%`), and was **fastest among the 3 improved encoders (`563 s` vs `master` `511 s`, `saim-x` `610 s`, `ours` `927 s`)**, while **`@saim-x / #34834`** was close (`1.1490`) and preserves ternary QAT fast-path + non-imatrix support; our experimental 12-seed `amax` ALS had the lowest `P99 KLD` (`5.1731`) but was slower (`927 s`) with no Mean KLD / PPL gain.
>
> Post the section below directly as a supporting third-party validation comment on **Issue `#34834`** (and cross-link **PR `#33935`**).

---

## Ready-to-Post Comment for `ggml-org/llama.cpp#34834` (and `#33935`)

### Real-Model `Gemma-4-26B-A4B` (`ne[0]=704`, 30× `ffn_down_exps`) 4-Way `Q2_0` Benchmark + `CUDA0` Backend Verification

We ran an end-to-end single-command comparison of four `Q2_0` encoders on **non-abliterated `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized`** — a real production workload where `ffn_down_exps` (`7.61B` weights, 30 layers × 128 experts, `ne[0] = 704`) is indivisible by `QK_K = 256` (`704 % 256 = 192`), making standard `GGML_TYPE_Q2_0` (`QK2_0 = 64`, `704 = 64 × 11`) the only zero-padding 2-bit format that fits the full 26B MoE into an **8GB VRAM GPU (`6.4435 GiB`)**.

#### Test Setup (Apples-to-Apples)
- **Model & Pin Layout:** `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` -> single-command `llama-quantize` with identical `imatrix` (`clean_26b_moe.imatrix`, `109 MB`, `SHA256=b53a571c...`), identical explicit pins (`attn_*=q4_k`, shared `ffn_*=iq4_nl`, `ffn_down_exps=q2_0`, `token_embd=iq4_xs`, fixed per-layer `ffn_gate_up_exps` mix), producing ~**`6.4435 GiB`** GGUFs (`6,918,616,288 B` for `PR #33935`; `6,918,629,248 B` for `master`, `saim-x`, and `ours`, a `12,960 B` difference).
- **Commits Tested:**
  - `master`: `e5a20b0c0a5a891c64dcd2b03514d39d8821fbe6`
  - `PR #33935`: `84cbfa45232627dab846824db773d50e92e7da25`
  - `@saim-x / #34834` (`fix/q2-0-signed-4level`): `b6a1e05bd35c96cf5c5f3f984d417dea0a1f18ed`
  - `ours` (12-seed `amax` signed-`d` ALS): `patches/llama_cpp_q2_0_signed_als.patch` applied to `e5a20b0c`
- **Evaluator & Exact Commands:** Unmodified stock `master` (`e5a20b0c`) `llama-perplexity` on raw `Salesforce/wikitext` `wikitext-2-raw-v1` `test` split (no chat-template wrapping, default tokenizer BOS/EOS), running on NVIDIA L4 (`sm_89`):
  - Full PPL (`570` chunks): `llama-perplexity -m <out.gguf> -f data/wikitext2_test.raw -c 512 -ngl 99`
  - KLD vs Stock BF16 (`48` chunks / `24,576` tokens): `llama-perplexity -m <out.gguf> -f data/wikitext2_test.raw -c 512 --chunks 48 -ngl 99 --kl-divergence --kl-divergence-base stock_wt2.logits` (same `-c 512 --chunks 48 --save-all-logits` on Stock BF16).

#### 1. `wikitext-2-raw` PPL, KLD & Quantization Time (Single-Command `llama-quantize`)

| Encoder | Quant Time | Size (GiB) | WT2 Full PPL (`570c`) | WT2 Mean KLD (`48c`) | Median KLD | P99 KLD | Top-1 Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `master` (`d = amax`, ignores `imatrix`) | `511 s` | `6.4435` | `1,832.52` | `1.8416` | `1.5283` | `7.9696` | `39.86%` |
| **`PR #33935` (`make_qx_quants` `imatrix`)** | **`563 s`** | `6.4435` | **`1,312.96`** (`-28.4%`) | **`1.1386`** (`-38.2%`) | **`0.9166`** | `5.1961` | **`50.52%`** |
| **`@saim-x / #34834` (6-seed RMS ALS + ternary-safe)** | `610 s` | `6.4435` | `1,358.82` (`-25.8%`) | `1.1490` (`-37.6%`) | `0.9199` | `5.2316` | `50.38%` |
| `ours` (12-seed `amax` ALS) | `927 s` | `6.4435` | `1,411.41` (`-23.0%`) | `1.1529` (`-37.4%`) | `0.9226` | **`5.1731`** | `50.17%` |

*(Note: High absolute raw-WT2 PPL was observed under this `-c 512` raw-text setup even on unmodified Stock BF16 — `730.62` — and the exact cause is not yet proven; relative deltas and KLD are evaluated under identical evaluator/tokenizer conditions against same-condition Stock BF16.)*

#### 2. `CUDA0` (`sm_89`) & `CPU` Backend Compatibility Tests (`test-quantize-fns` + `test-backend-ops`)

Verified that signed FP16 `d` (`d < 0` on ~50.8% of blocks) passes all CUDA and CPU `Q2_0` kernels with zero inference-kernel changes:

- **`@saim-x / #34834` (`b6a1e05b`):**
  - `test-quantize-fns` (incl. `Testing q2_0` and `Testing degenerate imatrix: - q2_0`): **PASS (exit `0`)**
  - `test-backend-ops test -b CUDA0 -o MUL_MAT -p "type_a=q2_0"`: **`85/85 tests passed | Backend CUDA0: OK`**
  - `test-backend-ops test -b CPU -o MUL_MAT -p "type_a=q2_0"`: **`85/85 tests passed | Backend CPU: OK`**
- **`ours` (12-seed ALS on `e5a20b0c`):**
  - `test-quantize-fns`: **PASS (exit `0`)**
  - `test-backend-ops` `CUDA0` & `CPU` (`MUL_MAT type_a=q2_0`): **`85/85 tests passed | OK`** on both.

#### 3. Downstream Task & Stock-Runtime Verification (6.4435 GiB `Q2_0` Build)

- **External Benchmarks (`seed=42`, unmodified `llama-server`):**
  - Clean `26B ThinkA-6600M` (`@saim-x` build, `6.4435 GiB`): **`GSM8K Direct 86/100 (86.0%)`**, **`GSM8K Think512 85/100 (85.0%)`**, **`HumanEval FULL 120/164 (73.2%)`**, native `<|tool_call>` syntax **`8/8`**.
  - Compare `15.64 GiB` `Q4_K_M`: `GSM8K 92.0% / 92.0%`, `HumanEval 89.6%`.
- **Unmodified Stock Binary Real-Silicon Check (Dell G15 RTX 4060 Laptop `8,188 MiB`, Linux, stock `llama.cpp b13559` + Ollama):**
  - Loads and runs `16K q8_0` at **`7,549–7,589 MiB` GPU-wide peak (`Offload=0`, `-ub 64`)** and **`94.1 tok/s` (`tg128`) / `1,120 tok/s` (`pp512`)** in performance profile, confirming 100% binary compatibility with existing inference kernels.

#### Summary for Maintainers (Single-Model Observation on `Gemma-4-26B-A4B`)
1. On this `Gemma-4-26B-A4B` `ne[0]=704` workload, both **`PR #33935`** and **`@saim-x / #34834`** deliver large gains over `master` (`-37.6–38.2%` Mean KLD, `+10.5 pp` Top-1, `-25.8–28.4%` PPL) with minimal quantization overhead (`+52–99 s` vs `master`) and `85/85` `CUDA0` + `CPU` backend test passes.
2. Under identical conditions here, **`PR #33935`** achieved the best Mean KLD (`1.1386`), Full PPL (`1,312.96`), Top-1 (`50.52%`), and was **fastest among the 3 improved encoders (`563 s` vs `master` `511 s`)**, while **`@saim-x / #34834`** was close (`1.1490`), adds `q2_0` degenerate-imatrix testing, and preserves the exact ternary-QAT fast path + non-imatrix PTQ improvement. Our 12-seed `amax` ALS achieved the lowest `P99 KLD` (`5.1731`) but was substantially slower (`927 s`) with no Mean KLD / PPL improvement. *(This is a single-model comparison and does not claim universal optimality across other architectures.)*

Full reproduction scripts and raw logs: `KURENAI-beat/gemma4-8gb-zbr` (`results/wave1_validation_summary.md`, `results/q2_0_4way_wt2_runs.tsv`, `results/cuda_q2_0_backend_tests.txt`).
