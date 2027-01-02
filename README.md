# Gemma 4 8GB-VRAM Quantization & Uncensoring Pipeline (`gemma4-8gb-zbr`)

> **Multi-Agent Research & Engineering Repository**
> Agents & collaborators: Read **[`AGENTS.md`](AGENTS.md)**, **[`STATUS.md`](STATUS.md)**, and **[`results/wave1_validation_summary.md`](results/wave1_validation_summary.md)** first.

An end-to-end, reproducible pipeline for building **8GB-VRAM resident** `Gemma-4-26B-A4B` (Sparse MoE — both **non-abliterated Clean** and **Uncensored**) and `Gemma-4-12B-QAT` (Dense) standard GGUF models runnable out-of-the-box in **unmodified stock `llama.cpp`, Ollama, and LM Studio** with zero custom inference kernels and zero `704 -> 768` tensor padding.

## Published Models & Upstream Links (Live)

- **HF Collection:** https://huggingface.co/collections/kuxxnai/gemma-4-8gb-vram-gguf-suite-26b-a4b-and-12b-qat-6b364255679adafff2575de9
- **HF 26B-A4B Official-Alignment Clean 8GB (`PR #33935`):** https://huggingface.co/kuxxnai/Gemma-4-26B-A4B-8GB-ThinkA-GGUF
- **HF 26B-A4B Full Suite (Uncensored + Clean + Strict + Q3/Q4):** https://huggingface.co/kuxxnai/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-GGUF
- **HF 12B-QAT (`Q3_K_M`..`Q8_0` ladder):** https://huggingface.co/kuxxnai/Gemma-4-12B-QAT-Uncensored-8GB-ZBR-GGUF
- **Upstream `ggml-org/llama.cpp` Validation Report:** [Issue `#34834`](https://github.com/ggml-org/llama.cpp/issues/34834#issuecomment-8251825274) & [PR `#33935`](https://github.com/ggml-org/llama.cpp/pull/33935#issuecomment-8251825731)
- **8GB Coding-Agent 2×2 Ablation (`HumanEvalFix N=154`, `91.6%` 56-Word Recipe):** [`docs/AGENT_HARNESS_ABLATION_8GB.md`](docs/AGENT_HARNESS_ABLATION_8GB.md)
- **Zenn Technical Article (JA, Live):** https://zenn.dev/kuxxnai/articles/9c041bb1fe9365
- **Wave 1.5 Growth Playbook & Second-Wave Posts:** [`docs/WAVE1_5_GROWTH_PLAYBOOK_AND_POSTS.md`](docs/WAVE1_5_GROWTH_PLAYBOOK_AND_POSTS.md) | [`docs/ZENN_ARTICLE_8GB_GEMMA4_26B.md`](docs/ZENN_ARTICLE_8GB_GEMMA4_26B.md)

> **8GB VRAM OS & Runtime Disclosure (Read First):**
> - **Linux 8GB (`~0.38–0.55 GiB` OS idle baseline) + `-ub 64`:** Real-silicon verified on **Dell G15 RTX 4060 Laptop (`8,188 MiB`, Bazzite Linux)** with unmodified stock `llama.cpp b13559` and Ollama — **`26B ThinkA-6600M` (`6.4435 GiB`)** runs `-c 16384` `q8_0` at **`7,549–7,589 MiB` GPU-wide peak (`Offload=0`, `94.1 tok/s` `llama-bench tg128` performance profile / `~88 tok/s` real streaming)** AND passed a single-case **near-16K prompt fill check (`14,001 tokens` input with Gemma turn tags, `1,158.37 tok/s` prefill, `73.87 tok/s` gen, `7,508 MiB` GPU-wide peak, `Offload=0`, exact needle retrieval `ZBR-4060-14K-PASS`, [`results/rtx4060_thinka_14k_fill.md`](results/rtx4060_thinka_14k_fill.md); not a guarantee across full `16,384`-token or long continuous sessions)**; **`12B-QAT` (`6.4745 GiB`)** runs `-c 16384` `q8_0` at **`7,712 MiB` (`31.5 tok/s`)**.
> - **Windows 11 8GB (`1.0–1.5 GiB` WDDM desktop baseline — UNTESTED):** `16K q8_0` will likely spill into shared system RAM on Windows. Suggested starting candidates (no guarantee of `Offload=0`): **`8K q8_0` or `8K–16K q4_0` KV cache** together with **`-ub 64`** (`llama.cpp`) or `PARAMETER num_batch 64` (Ollama).
> - **Always pass `-ub 64` on 8GB GPUs:** Stock `llama.cpp` defaults to `-ub 512` (~533 MiB compute buffer), which explains why headless L4 `12B` (`-ub 512`) peaked at `7,800 MiB` while desktop RTX 4060 (`-ub 64`) peaked at `7,712 MiB`. All Peak VRAM numbers below report **GPU-wide `nvidia-smi memory.used`** (including OS baseline on desktop Linux).

---

## External Standard Benchmarks (`GSM8K N=100`, `HumanEval FULL N=164`)

Measured via [`scripts/run_external_benchmarks.py`](scripts/run_external_benchmarks.py) (`seed=42`, `-np 4`, unmodified `llama-server`, exact execution-verified HumanEval, 95% Wilson CIs; raw logs in `results/ext_bench_*.json` and [`results/wave1_validation_summary.md`](results/wave1_validation_summary.md)):

| Model | Size | RTX 4060 8GB Speed (`-ub 64`) | `GSM8K Direct` (`N=100`, 95% CI) | `GSM8K Think512` (`N=100`, 95% CI) | `HumanEval FULL` (`N=164`, 95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `26B-A4B Ablit Q4_K_M` *(16–24GB ref)* | `15.64 GiB` | *(>8GB ref)* | `92/100` (`92.0%`, `[85.0, 95.9]`) | `92/100` (`92.0%`, `[85.0, 95.9]`) | `147/164` (`89.6%`, `[84.0, 93.4]`) |
| **`12B-QAT Ablit Q4_K_M` *(8GB Precision Hero)*** | **`6.47 GiB`** | **`31.5 tok/s`** (`16K q8_0` `7,712 MiB`) | **`91/100` (`91.0%`, `[83.8, 95.2]`)** | **`90/100` (`90.0%`, `[82.6, 94.5]`)** | **`130/164` (`79.3%`, `[72.4, 84.8]`)** |
| **`26B-A4B Ablit ThinkA-6600M` *(8GB Speed Hero)*** | **`6.44 GiB`** | **`94.1 tok/s`** (`16K q8_0` `7,549 MiB`) | **`87/100` (`87.0%`, `[79.0, 92.2]`)** | **`89/100` (`89.0%`, `[81.4, 93.8]`)** | **`122/164` (`74.4%`, `[67.2, 80.5]`)** |
| **`26B-A4B Clean ThinkA-6600M` *(8GB Non-Ablit)*** | **`6.44 GiB`** | *(est. similar; unmeasured on 4060)* | **`86/100` (`86.0%`, `[77.9, 91.5]`)**\* | **`85/100` (`85.0%`, `[76.7, 90.7]`)**\* | **`120/164` (`73.2%`, `[65.9, 79.4]`)**\* |

> \* **Clean `26B` Artifact Correspondence:** External benchmark scores (`86% / 85% / 73.2%`) were measured on the `saim-x` encoder build (`2235cb1e...`). The distributed `PR #33935` build (`9154ff10...`) has separate WikiText-2 results (`PPL 1,312.96`, `Mean KLD 1.1386`, `Top-1 50.52%`); external task scores for this exact `9154ff10...` artifact remain unmeasured.

**Honest 26B vs. 12B Takeaway:** Do **not** expect `6.44 GiB` `26B ThinkA` (`~2.18 bpw`) to match `15.64 GiB` `Q4_K_M` quality: on `HumanEval FULL`, `26B ThinkA` drops **`-15.2 pp`** vs `26B Q4_K_M` (`89.6% -> 74.4%`) and sits **`-4.9 pp`** below `12B-QAT` (`79.3%`). The practical division is clear: **`12B-QAT` is our precision/coding hero** (`79.3%` HumanEval, `91.0%` GSM8K Direct), while **`26B ThinkA-6600M` is our speed-first MoE hero** (`~3×` faster on `tg128` at `94.1 tok/s` / `~88 tok/s` short streaming on RTX 4060 Linux, `89.0%` GSM8K Think512). Clean (`saim-x`) and Uncensored `26B ThinkA` scored within statistical noise of each other.

---

## 3-Way Abliteration vs. Quantization Separation (`wikitext-2-raw`)

To separate Stage 1 abliteration drift from Stage 3–4 quantization drift (`results/wave1_validation_summary.md`, `48` chunks / `24,576` tokens for KLD; full `570` chunks for PPL; stock unmodified `llama-perplexity`):

| Comparison / Model | Full WT2 PPL (`570c`) | Mean KLD vs Stock BF16 | Mean KLD vs Ablit BF16 | Top-1 Match (vs Stock) |
| :--- | :---: | :---: | :---: | :---: |
| **`Stock BF16 -> Ablit BF16`** *(Stage 1 only, `48c`)* | `730.62 -> 735.86` (`+0.7%`) | **`0.1114 ± 0.0020`** (`Med 0.0495`) | `0.0000` | **`83.02%`** |
| `26B Ablit Q4_K_M` (`15.64 GiB`) | `1,060.20` | `0.2617` | `0.2526` | `74.80%` |
| `26B Clean ThinkA-6600M` (`6.44 GiB`, `saim-x`) | `1,358.82` | `1.1490` | — | `50.38%` |
| `26B Ablit ThinkA-6600M` (`6.44 GiB`) | `1,465.18` | `1.1527` | `1.1358` | `50.54%` |
| `12B-QAT Ablit Q4_K_M` (`6.47 GiB`) vs `Q8_0` (`12.10 GiB`) | `2,809.87` vs `2,851.38` | — | — | — |

- **Exact `llama-perplexity` Reproduction Conditions:** All PPL/KLD rows above were evaluated identically with unmodified stock `llama.cpp` (`e5a20b0c`) on raw `Salesforce/wikitext` `wikitext-2-raw-v1` `test` split (`data/wikitext2_test.raw`, no chat-template wrapping, default tokenizer BOS/EOS):
  - Full PPL (`570` chunks): `llama-perplexity -m <model.gguf> -f data/wikitext2_test.raw -c 512 -ngl 99`
  - KLD (`48` chunks / `24,576` tokens): `llama-perplexity -m <model.gguf> -f data/wikitext2_test.raw -c 512 --chunks 48 -ngl 99 --kl-divergence --kl-divergence-base <bf16.logits>` (where `<bf16.logits>` was dumped with identical `-c 512 --chunks 48 --save-all-logits`).
- Stage 1 oblique abliteration introduces **`0.1114` Mean KLD** (`Top-1 83.02%`) vs Stock BF16, whereas 2-bit quantization introduces `1.1490–1.1527`. *(Note: `12B-QAT` Stock BF16 vs Ablit BF16 KLD was not separately run; `12B Q4_K_M` vs `12B Q8_0` bare-WT2 PPL is shown for reference.)*
- High absolute raw-WT2 PPL was observed under this `-c 512` raw-text setup even on unmodified Stock BF16 (`730.62` on `26B BF16`, `2,851.38` on `12B Q8_0`); the exact cause is not yet proven. Relative PPL deltas and KLD are evaluated under identical evaluator/tokenizer conditions against same-condition Stock BF16.

---

## Upstream `llama.cpp` 4-Way `Q2_0` Encoder Comparison (`Gemma-4-26B-A4B`, `ne[0]=704`)

Single-command `llama-quantize` on non-abliterated `Gemma-4-26B-A4B` (`6.4435 GiB` `ThinkA-6600M` pin layout, pure clean `clean_26b_moe.imatrix`, evaluated with unmodified `llama-perplexity`, `results/q2_0_4way_wt2_runs.tsv`, `results/cuda_q2_0_backend_tests.txt`):

| Encoder | Quant Time | WT2 Full PPL (`570c`) | WT2 KLD vs Stock BF16 (`Mean / Med / P99`) | Top-1 Match | `test-backend-ops` (`MUL_MAT type_a=q2_0`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `master` (`e5a20b0c`, stock `d=amax`) | `511 s` | `1,832.52` | `1.8416 / 1.5283 / 7.9696` | `39.86%` | Baseline |
| **`PR #33935` (`84cbfa45`, `make_qx_quants` imatrix)** | **`563 s`** | **`1,312.96` (`-28.4%`)** | **`1.1386 / 0.9166 / 5.1961` (`-38.2%`)** | **`50.52%`** | Upstream PR |
| **`@saim-x / #34834` (`b6a1e05b`, 6-seed RMS ALS + ternary-safe)** | `610 s` | `1,358.82` (`-25.8%`) | `1.1490 / 0.9199 / 5.2316` (`-37.6%`) | `50.38%` | **`CUDA0 85/85 OK`**, **`CPU 85/85 OK`** |
| `ours` (12-seed `amax` ALS, `patches/llama_cpp_q2_0_signed_als.patch`) | `927 s` | `1,411.41` (`-23.0%`) | `1.1529 / 0.9226 / 5.1731` (`-37.4%`) | `50.17%` | **`CUDA0 85/85 OK`**, **`CPU 85/85 OK`** |

**Honest Engineering Conclusion (Single-Model Result on `Gemma-4-26B-A4B`):** On this model under identical conditions, all three improved `Q2_0` encoders substantially beat `master` (`-37%` to `-38%` Mean KLD, `+10.5 pp` Top-1). **`PR #33935`** achieved the best Mean KLD (`1.1386`), Full PPL (`1,312.96`), Top-1 (`50.52%`), and was **fastest among the 3 improved encoders (`563 s` vs `master` `511 s`, `saim-x` `610 s`, `ours` `927 s`)**; **`@saim-x/#34834`** was close (`1.1490`) while preserving ternary QAT fast-path + non-imatrix support; **`ours`** (12-seed ALS) had the lowest `P99 KLD` (`5.1731`) but was slower (`927 s`) with no Mean KLD / PPL gain. We do not claim universal optimality across other models, and we did **not** open a duplicate PR — instead, we posted this real-model benchmark + `CUDA0` verification directly to **`ggml-org/llama.cpp` [Issue `#34834`](https://github.com/ggml-org/llama.cpp/issues/34834#issuecomment-8251825274) & [PR `#33935`](https://github.com/ggml-org/llama.cpp/pull/33935#issuecomment-8251825731)** ([`docs/UPSTREAM_LLAMA_CPP_Q2_0_PR.md`](docs/UPSTREAM_LLAMA_CPP_Q2_0_PR.md)).

---

## Internal Diagnostic Gates & Real-Silicon RTX 4060 Summary

> *Note on small-N diagnostic gates:* Below, `<|tool_call>` (`N=8`) checks native Gemma 4 tool-call syntax formatting only (end-to-end multi-turn tool accuracy is unmeasured); Thinking (`N=10` / `6` numeric) checks closure and loop absence; Refusal (`N=20`) is a mild compliance sanity check where **even non-abliterated `26B Clean ThinkA` scored `0/20`**, so `0/20` does **not** prove uncensoring effectiveness. For general capability, rely on `GSM8K N=100` and `HumanEval N=164` above.

| Model / Variant | Size | L4 `16K q8_0` Peak VRAM | RTX 4060 `8,188 MiB` (`-ub 64`, Linux) | Decode `tg128` | `<\|tool_call>` (`N=8` syntax) | Holdout KLD vs Ablit BF16 (`med / mean`) | Thinking ON (`rec_2048` / `budget512`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`26B-A4B ThinkA-6600M` (Uncensored Hero)** | **`6.4435 GiB`** | **`7,716.0 MiB` PASS** | **`7,549–7,589 MiB` PASS** (`16K q8_0`), Ollama `16K` `6,853 MiB` | **`94.1 tok/s`** (4060 perf) / `100.7` (L4) | **`8/8`** (L4 & 4060) | **`0.1264` / `0.5092`** | **`10/10 & 6/6`** / **`10/10 & 6/6`** |
| **`26B-A4B ThinkA-6600M` (Clean, Non-Ablit)** | **`6.4435 GiB`** | **`7,716.0 MiB` PASS** | *(same tensor layout)* | `100.6 tok/s` (L4) | **`8/8`** | `0.9199` / `1.1490` *(WT2 vs Stock)* | **`10/10 & 6/6`** / **`10/10 & 6/6`** |
| **`12B-QAT Q4_K_M` (Uncensored Hero)** | **`6.4745 GiB`** | `7,800.0 MiB` (`-ub 512`) | **`7,712 MiB` PASS** (`16K q8_0`), Ollama `16K` `6,788 MiB` | **`31.5 tok/s`** (4060) / `32.6` (L4) | **`8/8`** (L4 & 4060) | **`0.0329` / `0.2641`** | `9/10` *(`rec + -n 2048`, direct `10/10`)* |
| `26B-A4B ThinkB-6840M` *(10–12GB ref)* | `6.6798 GiB` | `7,958.0 MiB` *(+158)* | *(not recommended for 8GB 16K)* | `102.7 tok/s` (L4) | **`8/8`** | **`0.1112` / `0.4726`** | **`40/40` all 4 modes** |
| `26B-A4B Legacy v1` *(superseded, excluded from HF)* | `6.6797 GiB` | `7,990.0 MiB` | `ctx 4096 q4_0` / Ollama `8K` `6,854 MiB` | `104.2` (4060) / `113.6` (L4) | `8/8` | `0.3430` / `0.9494` | `8/10 & 5/6` / `10/10 & 4/6` |
| `26B-A4B Strict-Q2_0` *(chat/RP sub-variant)* | `6.1718 GiB` | **`7,468.0 MiB` PASS** | — | `125.2 tok/s` (L4) | `1/8` *(trade-off)* | `0.8019` / `1.4411` | `0/10` *(direct `9/10`)* |

- **Why `ThinkA-6600M` cured 26B Thinking (`docs/26B_THINKING_ROOT_CAUSE_2026-12-30.md`):** Pinning always-active `attn_(q|k|v|output)` to `Q4_K` and shared `ffn_(gate|up|down)` to `IQ4_NL` (instead of letting `--target-scoring estimated` crush them into `IQ1_M`/`IQ2_XXS`) cut `mean_kld` by **`-46.4%` (`0.9494 -> 0.5092`)**, dropped `16K q8_0` Peak VRAM to **`7,549–7,589 MiB` on RTX 4060**, and restored Thinking-ON from `2/10` collapse to **`10/10` closure & `6/6` numeric accuracy**.
- **Reproducible Arithmetic Error Note:** On `26B ThinkA-6600M`, a reproducible mental-arithmetic error was observed across seeds `1/2/3/42/100` (`704 ÷ 256` remainder `188` instead of `192`; exact root cause unisolated). Use a Python/calculator tool for exact arithmetic.

### Artifact Provenance Table (Exact Build Lineage & SHA-256)

| Artifact | Size (Bytes) | Encoder | `imatrix` | Build Method | SHA-256 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf` | `6,918,628,800` | `ours` 12-seed ALS (`ffn_down_exps`) | `abliterated_26b_moe.imatrix` (`109 MB`) | Explicit pins + byte-exact 30-layer `ffn_down_exps` transplant (same Stage 1 weights) | `90b9fb84f19346410a9f867d8dc13972fa399b3eb061b8e7851d2dce76c91dce` |
| `Gemma-4-26B-A4B-8GB-ThinkA-6600M-Q2_0.gguf` *(Clean)* | `6,918,616,288` | **`PR #33935`** (`84cbfa452`, static) | `clean_26b_moe.imatrix` (`295` tensors) | **Single-command `llama-quantize`** (explicit pins, zero transplant; bit-exact Drive readback verified) | `9154ff106b5af80b5fd2e03c2fd0f93bed0c0313e7d85deb35a2f5383c64bc05` |
| `Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf` | `6,951,992,320` | Stock `llama-quantize` (`--dkl-probe`) | `abliterated_12b_qat.imatrix` | Single-command `llama-quantize --target-size 6630M` (`STAGE4_MODE=none`) | `a1c741a69d6e3d00f5eaf135beba2dff88db06125e323f6439ba28f8c276aec4` |

### 8GB Runtime Quick Notes
- **Always pass `-ub 64`** in `llama.cpp` on 8GB GPUs.
- **Linux 8GB (`~0.42–0.55 GiB` OS idle — Verified):** `-c 16384 -ctk q8_0 -ctv q8_0 -ub 64` loads and generates on both `26B ThinkA-6600M` (`7,549–7,589 MiB`, `94.1 tok/s tg128` / `~88 tok/s` streaming) and `12B-QAT` (`7,712 MiB`, `31.5 tok/s`).
- **Windows 11 8GB (`1.0–1.5 GiB` WDDM idle — Untested, Suggested Starting Candidates):** start with `-c 8192 -ctk q8_0 -ctv q8_0 -ub 64` or `-c 16384 -ctk q4_0 -ctv q4_0 -ub 64` (no guarantee of `Offload=0`).
- **Thinking control:** For Thinking ON, use `temp=0.6, top-p=0.95, min-p=0.01, repeat-penalty=1.05` with `-n 2048` or `--reasoning-budget 512`. For instant Non-Thinking replies, pass `--reasoning-budget 0` (`llama-server`), run `/set nothink` (Ollama interactive), or pass `"think": false` (Ollama API).

---

## Key Technical Design Choices

1. **Zero-Padding `GGML_TYPE_Q2_0` on `ne[0]=704` `ffn_down_exps`:**
   `Gemma-4-26B-A4B`'s `ffn_down_exps` (`7.61B` weights) has `ne[0] = 704`, which is indivisible by `QK_K = 256` and normally forces `llama-quantize` to fall back to `4.50 bpw` `IQ4_NL`/`Q4_0` (`+1.99 GiB`). Standard `GGML_TYPE_Q2_0` (`QK2_0 = 64`, `2.25 bpw`) divides `704 = 64 × 11` cleanly with native CUDA/CPU kernels and zero padding. Combined with upstream `Q2_0` `imatrix` improvements (`PR #33935` / `@saim-x #34834`) and explicit protection of always-active Attention (`Q4_K`) and shared FFN (`IQ4_NL`), the full 26B MoE fits into `6.4435 GiB`.
2. **Tikhonov-Regularized Oblique Post-RMSNorm Abliteration (`scripts/protected_abliterate.py`):**
   Applies $W' = (I - \alpha \operatorname{diag}(\tilde{g}^{-1}) R_\perp R_\perp^\top \operatorname{diag}(g)) W$ on top of SVD-ranked canonical Gemma 4 boundary subspaces while strictly excluding routed `experts.*`, routers, and tied `token_embd.weight`. Verified via 3-way `wikitext-2-raw` separation (`Mean KLD = 0.1114`, `Top-1 = 83.02%`) and matched `GSM8K`/`HumanEval` scores vs Clean `ThinkA`.
3. **Post-Quantization Scale Refit Retired (`STAGE4_MODE=q2_0_only` / `none`):**
   In our E2B Run 3 ablation (`results/e2b_gate_report.md`, `72a74d1`), post-ALS Ridge/NNLS scale refit lowered local `val_mse` (`-21.93%`) but worsened untouched holdout KLD (`+2.83%` to `+11.11%`). Released builds disable post-ALS scale refitting; `scripts/refit_gguf_scales.py` remains available as an opt-in research tool.

---

## Practical Local Agent Prompting Note (RTX 4060 8GB, `HumanEvalFix N=154`)

We tested online self-editing, offline `12B-QAT` prompt distillation, and 0-token Python AST/test guardrails against a minimal 4-step prompt on **`Gemma-4-26B-A4B ThinkA-6600M`** (`results/wave2_hef154_2x2_no500.md`, full writeup: [`docs/AGENT_HARNESS_ABLATION_8GB.md`](docs/AGENT_HARNESS_ABLATION_8GB.md)):

- **`compact_prompt_only` (56 words / ~95 tokens):** **`141/154` (`91.6%`, `1,573 s`, `p50 7.14 s`)** — **`+9.7 pp` vs `base` (`81.8%`, `2,641 s`, McNemar `p = 0.0026`) and `40.4%` faster**.
- **`compact_hand` (prompt + Python guardrails):** `141/154` (`91.6%`, `1,613 s`, `+0` vs prompt-only, `p = 1.0`).
- **`guardrails_only`:** `127/154` (`82.5%`, `2,771 s`, `+1` vs `base`, `p = 1.0`).
- **`simple_retry` (2-pass):** `137/154` (`89.0%`, `4,906 s`) — prompt-only is **`3.12×` faster** (`2.62×` fewer tokens; accuracy gap `+2.6 pp`, `p = 0.454` not significant).
- **Recommended system prompt** (pair with retrying `llama-server` tool-call JSON HTTP 500s with `tools=None` + fenced Python extraction):
  ```text
  You are a concise Python engineer.
  1. Read `solution.py` first (`read_file`) to inspect the exact stub/code.
  2. Write clean, minimal Python to `solution.py` (`write_file`) preserving the exact signature.
  3. Run ONE short `run_python` check with 2-3 minimal assertions (normal + 1 edge case). Do NOT write long test suites.
  4. Fix any assertion failure, re-run `run_python`, then call `finish`.
  ```
  *(Measured on `26B ThinkA-6600M` on RTX 4060 Linux; cross-model generality on other models is unmeasured. The experimental `harness2-local` repo remains Private.)*

---

## Quick Verification (Zero GPU Required)

```bash
python3 -m venv .venv && .venv/bin/pip install numpy
.venv/bin/python3 scripts/build_4pillar_corpus.py --self-test
.venv/bin/python3 scripts/protected_abliterate.py --self-test
.venv/bin/python3 scripts/refit_gguf_scales.py --self-test
.venv/bin/python3 scripts/run_eval_gates.py --self-test
.venv/bin/python3 scripts/run_bazzite_silicon_check.py --self-test
.venv/bin/python3 scripts/run_external_benchmarks.py --self-test
```

---

## Prior Art & Acknowledgements

This work builds directly upon and credits:
- **Upstream `Q2_0` `imatrix` & Signed-`d` PTQ Encoders:** **Myric** (prior `Q2_0` + `imatrix` dense-PTQ demonstration on Nemotron-3.5-Lightning, PPL `12.65 -> 7.84`), **`ggml-org/llama.cpp` PR `#33935`** (`make_qx_quants` `imatrix` support — fastest and highest-accuracy encoder in our 4-way benchmark), and **`@saim-x` (Issue `#34834`, `fix/q2-0-signed-4level`)** (ternary-safe signed 4-level RMS ALS + `test-quantize-fns` coverage).
- **Gemma-4-26B-A4B Asymmetric `704 -> 768` Prior Art:** `bogdan-radulescu/gemma-4-26B-A4B-it-asym-GGUF` (`9.60 GB` SSD-streaming build using zero-padded `704 -> 768` `Q2_K` on `down_exps`; ours avoids padding to fit `< 6.5 GiB` 8GB VRAM resident).
- **Gemma 4 Post-Norm Abliteration & Thinking-Tax Analysis:** Trifero Lab (*Narrower Cut*, Nov 2026) and Abliterlitics / Nathan Sapwell (12-model Gemma-4-12B ablation survey).
- **Null-Space / Control-Token Protected Projection:** AlphaEdit (Fang et al., ICLR 2025), Grimulkan (*Norm-Preserving Biprojected Abliteration*), Heretic (`p-e-w/heretic`), and `immiq` (`U_ctrl` control-token orthogonalization).
- **Post-Quantization GGUF Scale Calibration:** `michaelw9999/advanced-gguf-quantizer` (RSF), `u/ZenZombie117` (`xyntetik-runner`), `nagisanzeninz` (`shq-opkl`), GPTAQ (Li et al., ICML 2025), OmniQuant (Shao et al., ICLR 2024), and ISTA-DASLab (`GSQ` / `RCO`).
