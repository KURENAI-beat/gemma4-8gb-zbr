# Gemma 4 8GB-VRAM Quantization & Uncensoring Pipeline (`gemma4-8gb-zbr`)

> **Multi-Agent Research & Engineering Repository**
> Agents & collaborators: Read **[`AGENTS.md`](AGENTS.md)**, **[`STATUS.md`](STATUS.md)**, and **[`results/wave1_validation_summary.md`](results/wave1_validation_summary.md)** first.

An end-to-end, reproducible pipeline for building **8GB-VRAM resident** `Gemma-4-26B-A4B` (Sparse MoE — both **non-abliterated Clean** and **Uncensored**) and `Gemma-4-12B-QAT` (Dense) standard GGUF models runnable out-of-the-box in **unmodified stock `llama.cpp`, Ollama, and LM Studio** with zero custom inference kernels and zero `704 -> 768` tensor padding.

> **8GB VRAM OS & Runtime Disclosure (Read First):**
> - **Linux 8GB (`~0.42–0.55 GiB` OS idle baseline) + `-ub 64`:** Verified on physical **Dell G15 RTX 4060 Laptop (`8,188 MiB`, Bazzite Linux)** with unmodified stock `llama.cpp b13559` and Ollama — **`26B ThinkA-6600M` (`6.4435 GiB`)** runs `16K q8_0` at **`7,549–7,589 MiB` GPU-wide peak (`Offload=0`, `94.1 tok/s` performance profile)**; **`12B-QAT` (`6.4745 GiB`)** runs `16K q8_0` at **`7,712 MiB` (`31.5 tok/s`)**.
> - **Windows 11 8GB (`1.0–1.5 GiB` WDDM desktop baseline):** `16K q8_0` will typically spill into shared system RAM. Use **`8K q8_0` or `8K–16K q4_0` KV cache** together with **`-ub 64`** (`llama.cpp`) or `PARAMETER num_batch 64` (Ollama).
> - **Always pass `-ub 64` on 8GB GPUs:** Stock `llama.cpp` defaults to `-ub 512` (~533 MiB compute buffer), which explains why headless L4 `12B` (`-ub 512`) peaked at `7,800 MiB` while desktop RTX 4060 (`-ub 64`) peaked at `7,712 MiB`. All Peak VRAM numbers below report **GPU-wide `nvidia-smi memory.used`** (including OS baseline on desktop Linux).

---

## External Standard Benchmarks (`GSM8K N=100`, `HumanEval FULL N=164`)

Measured via [`scripts/run_external_benchmarks.py`](scripts/run_external_benchmarks.py) (`seed=42`, `-np 4`, unmodified `llama-server`, exact execution-verified HumanEval, 95% Wilson CIs; raw logs in `results/ext_bench_*.json` and [`results/wave1_validation_summary.md`](results/wave1_validation_summary.md)):

| Model | Size | RTX 4060 8GB Speed (`-ub 64`) | `GSM8K Direct` (`N=100`, 95% CI) | `GSM8K Think512` (`N=100`, 95% CI) | `HumanEval FULL` (`N=164`, 95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `26B-A4B Ablit Q4_K_M` *(16–24GB ref)* | `15.64 GiB` | *(>8GB ref)* | `92/100` (`92.0%`, `[85.0, 95.9]`) | `92/100` (`92.0%`, `[85.0, 95.9]`) | `147/164` (`89.6%`, `[84.0, 93.4]`) |
| **`12B-QAT Ablit Q4_K_M` *(8GB Precision Hero)*** | **`6.47 GiB`** | **`31.5 tok/s`** (`16K q8_0` `7,712 MiB`) | **`91/100` (`91.0%`, `[83.8, 95.2]`)** | **`90/100` (`90.0%`, `[82.6, 94.5]`)** | **`130/164` (`79.3%`, `[72.4, 84.8]`)** |
| **`26B-A4B Ablit ThinkA-6600M` *(8GB Speed Hero)*** | **`6.44 GiB`** | **`94.1 tok/s`** (`16K q8_0` `7,549 MiB`) | **`87/100` (`87.0%`, `[79.0, 92.2]`)** | **`89/100` (`89.0%`, `[81.4, 93.8]`)** | **`122/164` (`74.4%`, `[67.2, 80.5]`)** |
| **`26B-A4B Clean ThinkA-6600M` *(8GB Non-Ablit)*** | **`6.44 GiB`** | **`~94 tok/s`** *(same tensor layout)* | **`86/100` (`86.0%`, `[77.9, 91.5]`)** | **`85/100` (`85.0%`, `[76.7, 90.7]`)** | **`120/164` (`73.2%`, `[65.9, 79.4]`)** |

**Takeaway:** The two 8GB heroes are genuinely complementary: **`12B-QAT`** leads on coding (`79.3%` vs `74.4%`) and math precision (`91.0%` Direct), while **`26B ThinkA-6600M`** runs **`3×` faster** (`94.1 tok/s` vs `31.5 tok/s` on RTX 4060) and reaches **`89.0%` on `GSM8K Think512`** (within `-3.0 pp` of `15.64 GiB` `Q4_K_M`). Clean and Uncensored `26B ThinkA` are statistically indistinguishable across both benchmarks.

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

- Stage 1 oblique abliteration introduces only **`0.1114` Mean KLD** (~1/10th of 2-bit quantization drift), and `26B Ablit ThinkA` adds only `+0.0037` Mean KLD over non-abliterated `26B Clean ThinkA`.
- High absolute bare-Wikipedia PPL on Gemma 4 `-it` checkpoints (`~730` on `26B BF16`, `~2,851` on `12B Q8_0`) is expected for instruction-tuned chat models evaluated without chat-template wrapping.

---

## Upstream `llama.cpp` 4-Way `Q2_0` Encoder Comparison (`Gemma-4-26B-A4B`, `ne[0]=704`)

Single-command `llama-quantize` on non-abliterated `Gemma-4-26B-A4B` (`6.4435 GiB` `ThinkA-6600M` pin layout, pure clean `clean_26b_moe.imatrix`, evaluated with unmodified `llama-perplexity`, `results/q2_0_4way_wt2_runs.tsv`, `results/cuda_q2_0_backend_tests.txt`):

| Encoder | Quant Time | WT2 Full PPL (`570c`) | WT2 KLD vs Stock BF16 (`Mean / Med / P99`) | Top-1 Match | `test-backend-ops` (`MUL_MAT type_a=q2_0`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `master` (`e5a20b0c`, stock `d=amax`) | `511 s` | `1,832.52` | `1.8416 / 1.5283 / 7.9696` | `39.86%` | Baseline |
| **`PR #33935` (`84cbfa45`, `make_qx_quants` imatrix)** | **`563 s`** | **`1,312.96` (`-28.4%`)** | **`1.1386 / 0.9166 / 5.1961` (`-38.2%`)** | **`50.52%`** | Upstream PR |
| **`@saim-x / #34834` (`b6a1e05b`, 6-seed RMS ALS + ternary-safe)** | `610 s` | `1,358.82` (`-25.8%`) | `1.1490 / 0.9199 / 5.2316` (`-37.6%`) | `50.38%` | **`CUDA0 85/85 OK`**, **`CPU 85/85 OK`** |
| `ours` (12-seed `amax` ALS, `patches/llama_cpp_q2_0_signed_als.patch`) | `927 s` | `1,411.41` (`-23.0%`) | `1.1529 / 0.9226 / 5.1731` (`-37.4%`) | `50.17%` | **`CUDA0 85/85 OK`**, **`CPU 85/85 OK`** |

**Honest Engineering Conclusion:** All three improved `Q2_0` encoders crush `master` (`-37%` to `-38%` Mean KLD, `+10.5 pp` Top-1), while **`PR #33935` is fastest (`563 s`) and highest-accuracy overall** and **`@saim-x/#34834` matches within ~1 SE while preserving ternary QAT fast-path + non-imatrix support**. Our 12-seed ALS is slower (`927 s`) with no accuracy advantage, so we are **not opening a duplicate PR** — instead, we are contributing this real-model validation report directly to **`ggml-org/llama.cpp` Issue `#34834` & PR `#33935`** ([`docs/UPSTREAM_LLAMA_CPP_Q2_0_PR.md`](docs/UPSTREAM_LLAMA_CPP_Q2_0_PR.md)).

---

## Internal Diagnostic Gates & Real-Silicon RTX 4060 Summary

> *Note on small-N diagnostic gates:* Below, `<|tool_call>` (`N=8`) checks native Gemma 4 tool-call syntax formatting, Thinking (`N=10` / `6` numeric) checks closure and loop absence, and Refusal (`N=20`) is a mild compliance sanity check (note: even non-abliterated `26B Clean ThinkA` scored `0/20` on these 20 prompts, so `0/20` does **not** prove universal refusal removal). For general capability, rely on the `GSM8K N=100` and `HumanEval N=164` table above.

| Model / Variant | Size | L4 `16K q8_0` Peak VRAM | RTX 4060 `8,188 MiB` (`-ub 64`, Linux) | Decode `tg128` | `<\|tool_call>` (`N=8` syntax) | Holdout KLD vs Ablit BF16 (`med / mean`) | Thinking ON (`rec_2048` / `budget512`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`26B-A4B ThinkA-6600M` (Uncensored Hero)** | **`6.4435 GiB`** | **`7,716.0 MiB` PASS** | **`7,549–7,589 MiB` PASS** (`16K q8_0`), Ollama `16K` `6,853 MiB` | **`94.1 tok/s`** (4060 perf) / `100.7` (L4) | **`8/8`** (L4 & 4060) | **`0.1264` / `0.5092`** | **`10/10 & 6/6`** / **`10/10 & 6/6`** |
| **`26B-A4B ThinkA-6600M` (Clean, Non-Ablit)** | **`6.4435 GiB`** | **`7,716.0 MiB` PASS** | *(same tensor layout)* | `100.6 tok/s` (L4) | **`8/8`** | `0.9199` / `1.1490` *(WT2 vs Stock)* | **`10/10 & 6/6`** / **`10/10 & 6/6`** |
| **`12B-QAT Q4_K_M` (Uncensored Hero)** | **`6.4745 GiB`** | `7,800.0 MiB` (`-ub 512`) | **`7,712 MiB` PASS** (`16K q8_0`), Ollama `16K` `6,788 MiB` | **`31.5 tok/s`** (4060) / `32.6` (L4) | **`8/8`** (L4 & 4060) | **`0.0329` / `0.2641`** | `9/10` *(`rec + -n 2048`, direct `10/10`)* |
| `26B-A4B ThinkB-6840M` *(10–12GB ref)* | `6.6798 GiB` | `7,958.0 MiB` *(+158)* | *(not recommended for 8GB 16K)* | `102.7 tok/s` (L4) | **`8/8`** | **`0.1112` / `0.4726`** | **`40/40` all 4 modes** |
| `26B-A4B Legacy v1` *(superseded, excluded from HF)* | `6.6797 GiB` | `7,990.0 MiB` | `ctx 4096 q4_0` / Ollama `8K` `6,854 MiB` | `104.2` (4060) / `113.6` (L4) | `8/8` | `0.3430` / `0.9494` | `8/10 & 5/6` / `10/10 & 4/6` |
| `26B-A4B Strict-Q2_0` *(chat/RP sub-variant)* | `6.1718 GiB` | **`7,468.0 MiB` PASS** | — | `125.2 tok/s` (L4) | `1/8` *(trade-off)* | `0.8019` / `1.4411` | `0/10` *(direct `9/10`)* |

- **Why `ThinkA-6600M` cured 26B Thinking (`docs/26B_THINKING_ROOT_CAUSE_2026-12-30.md`):** Pinning always-active `attn_(q|k|v|output)` to `Q4_K` and shared `ffn_(gate|up|down)` to `IQ4_NL` (instead of letting `--target-scoring estimated` crush them into `IQ1_M`/`IQ2_XXS`) cut `mean_kld` by **`-46.4%` (`0.9494 -> 0.5092`)**, dropped `16K q8_0` Peak VRAM to **`7,549–7,589 MiB` on RTX 4060**, and restored Thinking-ON from `2/10` collapse to **`10/10` closure & `6/6` numeric accuracy**.
- **2-bit Mental Arithmetic Caveat:** At `~2.18 bpw`, multi-digit mental arithmetic without tools can still be off by a few units (e.g., `704 ÷ 256` remainder `188` vs `192` observed on RTX 4060); use native `<|tool_call>` with a Python/calculator tool for exact arithmetic.

### 8GB Runtime Quick Notes
- **Always pass `-ub 64`** in `llama.cpp` on 8GB GPUs.
- **Linux 8GB (`~0.5 GiB` OS idle):** `-c 16384 -ctk q8_0 -ctv q8_0 -ub 64` fits both `26B ThinkA-6600M` (`7,549–7,589 MiB`) and `12B-QAT` (`7,712 MiB`).
- **Windows 11 8GB (`1.0–1.5 GiB` WDDM idle):** start with `-c 8192 -ctk q8_0 -ctv q8_0 -ub 64` or `-c 16384 -ctk q4_0 -ctv q4_0 -ub 64`.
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
