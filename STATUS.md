# STATUS.md — Live Multi-Agent Progress Board

Last Updated: `2026-12-28` (by Antigravity Architect Agent)

---

## Current Phase: **Phase 2 COMPLETE (Run 3: `GO_WITH_Q2_0_ONLY`) -> Phase 3: Production Build (`12B-QAT` & `26B-A4B` on Colab Pro `A100`/`L4`) & Local RTX 4060 Silicon Verification**

### Completed Milestones (`[x]`)
- [x] **Hardware & Base Model Audit:** Locked pure Offload-0 (`<= 7,800 MiB` peak VRAM on 8,188 MiB RTX 4060 Laptop at 16k `q8_0` KV) targeting:
  - **Proxy Gate:** `unsloth/gemma-4-E2B-it-qat-q4_0-unquantized`
  - **Hero ② (Precision 8GB):** `google/gemma-4-12B-it-qat-q4_0-unquantized` (`~6.50 GiB`, 16k `q8_0` KV = `306.0 MiB`)
  - **Hero ① (Speed/Viral 8GB):** `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` (`~6.68 GiB`, 16k `q8_0` KV = `191–276 MiB`, `100+ tok/s` target)
- [x] **Gemma 4 Canonical Protocol Corpus Builder (`scripts/build_4pillar_corpus.py`):**
  - Native `2026-07-09` Google `chat_template.jinja` tokens (`<|turn>`, `<|think|>`, `<|channel>thought ... <channel|>`, `<|tool_call>call:...<|"|>...<tool_call|>`).
  - SHA-256 + 5-gram Jaccard (`< 0.65`, measured `0.2273`) 3-way split (`calibration` / `val_gate` / `eval_holdout`).
- [x] **Stage 1 Oblique Post-Norm Abliterator (`scripts/protected_abliterate.py`):**
  - Common-mode centered dynamic SVD rank ($\eta = 0.85$) + $\rho_{\ell,1} \ge 0.75$ cosine collision guard (`0.530 -> 0.997` auto-recovery).
  - **Tikhonov-Regularized Oblique Similarity Projection** eliminating Trifero Lab's symmetric post-RMSNorm crosstalk (`21.14% -> 0.0082%`, $2,570\times$ reduction) while removing `99.976%` of branch refusal energy.
  - Strict exclusion of MoE routed experts (`experts.*`), routers, tied embeddings, Vision/Audio towers, and E2B/E4B PLE (`per_layer_*`).
- [x] **Stage 4 `+0 Byte` GGUF Refitter & `Signed-Q2_0` ALS Encoder (`scripts/refit_gguf_scales.py`):**
  - `0.0 ULP` bit-exactness verified via `gcc` against upstream `ggml-quants.c` across all 10 native formats (`Q2_0, Q4_0, Q8_0, IQ4_NL, IQ4_XS, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K`).
  - **Pass 0 (`--reencode-q2-0`):** Vectorized 12-seed Signed-`d` 4-level `imatrix` ALS encoder fixing `llama.cpp` Issue #34834 (`d = amax` 80% zero-collapse bug): cuts `Q2_0` NMSE `0.5143 -> 0.1231` (`-76.07%`, SQNR `2.89 -> 9.10 dB`).
  - **Pass 1 & 2:** Target-activation drift-damped ($\beta = 0.40$) sublayer-sequential MLP refit + $2K \times 2K$ `(d, dmin)` NNLS-Ridge + 3D MoE per-expert routed refit with `M_e >= 48` low-sample skip gate + disjoint `fit/val` monotonicity gate (`-85.52%` total 2-bit GeGLU `ne[0]=704` block MSE drop vs stock `llama-quantize`).
- [x] **Round 4 Upstream Schema & End-to-End Stage 1->5 Pipeline Integration (`results/e2e_pipeline_integration_audit.json`):**
  - Verified upstream HF architectures (`Gemma4ForConditionalGeneration` on `E2B` / `26B-A4B`, `Gemma4UnifiedForConditionalGeneration` on `12B-QAT`) with Vision/Audio CPU-offload loader and single-pass GGUF-keyed post-abliteration activation + MoE `expert_indices` dumping in `scripts/protected_abliterate.py`.
  - Added native `llama-imatrix` GGUF (`<tensor>.in_sum2` / `.counts`, including 3D per-expert `[n_experts, 704]` weights) support and Gemma 4 fused `blk.{l}.ffn_gate_up_exps.weight` -> `blk.{l}.ffn_down_exps.weight` sequential 3D MoE refit + `.scale` immutability guard in `scripts/refit_gguf_scales.py` (9/9 decoder tensors refitted with `0` skips and `0 B` delta in E2E test).
  - Completed non-interactive `llama-completion -no-cnv --special` 20-prompt compliance, 20-prompt `<channel|>` + `<turn|>` closure, 8-prompt native `<|tool_call>` syntax, and `llama-perplexity --kl-divergence` holdout KLD evaluation in `scripts/run_eval_gates.py`, plus automated 5-condition (`C0..C4`) E2B GO/NO-GO runner `scripts/run_e2b_5cond_ablation.py`.
- [x] **Upstream `llama.cpp` `Q2_0` Signed-ALS Patch & Launch Templates Prepared (`patches/`, `docs/`):**
  - Created `patches/llama_cpp_q2_0_signed_als.patch` (verified `git apply --check -p1` exit `0` against upstream `ggml-org/llama.cpp/master/ggml/src/ggml-quants.c`) fixing Issue #34834 (`d = amax` zero-collapse + ignored `quant_weights` in `quantize_q2_0`) using `FLT_MAX` and zero format/kernel changes.
  - Verified standalone C11 benchmark `patches/test_q2_0_signed_als.c` (`-O3 -std=c11 -Wall -Wextra -Werror`) on Gemma-4-26B-A4B `ffn_down_exps` `[2816, 704]` shape (`results/llama_cpp_q2_0_c_patch_bench.json`): unweighted NMSE `0.512903 -> 0.123037` (`-76.01%`, SQNR `2.90 -> 9.10 dB`, `d < 0` share `0.5054`), `imatrix`-weighted NMSE `0.513495 -> 0.103160` (`-79.91%` vs upstream, `-16.31%` vs unweighted patched).
  - Drafted `docs/UPSTREAM_LLAMA_CPP_Q2_0_PR.md` and English-first Hugging Face Model Card templates (`docs/model_cards/HF_README_26B_A4B_8GB.md`, `docs/model_cards/HF_README_12B_QAT_8GB.md`) pinned to verified upstream `chat_template.jinja` SHA-256 `ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4` (`18,683` B), with `[TBD]` placeholders for Colab/RTX 4060 measured numbers.
- [x] **Review Response (`docs/REVIEW_2026-12-27.md`) — Kernel Signed-`d` Audit, Atomicity, Colab Hardening & Claims Honesty (`results/cuda_q2_0_signed_d_audit.json`):**
  - Source-verified all 4 upstream `llama.cpp` `Q2_0` inference paths (`vec_dot_q2_0_q8_1`, `ggml_cuda_mmq_load_tiles_q2_0`, `dequantize_q2_0`, `ggml_vec_dot_q2_0_q8_0_generic`) treat `block_q2_0.d` as signed FP16 -> float with zero unsigned/abs assumptions; added negative-`d` testing to `verify_c_reference_parity()` and default `--atomic` temp-file swap to `scripts/refit_gguf_scales.py`.
  - Hardened `notebooks/colab_pipeline.ipynb` (ephemeral `http.extraheader` auth so PAT never persists in `.git/config`; Drive copy restricted to final quantized GGUFs, never 52GB `teacher_bf16.gguf`; Google Drive `llama.cpp` binary cache per `sm_XX` + `-DGGML_CUDA_FA_ALL_QUANTS=OFF`) and added `--fail-on-gate` exit code 2 to `scripts/run_eval_gates.py`.
  - Credited **Myric** (prior `Q2_0` + `imatrix` dense-PTQ work) and qualified synthetic Gaussian / pre-RMSNorm numerator metrics honestly across `README.md`, `docs/UPSTREAM_LLAMA_CPP_Q2_0_PR.md`, and Model Cards.
- [x] **Colab `T4 High-RAM` Live `E2B` 5-Condition Gate Run (`results/e2b_gate_report.{json,md}`, `results/e2b_c4_refit_details.json`, commit `11d737a`):**
  - Model: `unsloth/gemma-4-E2B-it-qat-q4_0-unquantized` (`llama.cpp` CUDA `sm_75`, cached at `MyDrive/gemma4_8gb_zbr_artifacts/llama_bin_cache_sm75.tar.gz`; `C4_*.gguf` exported to Drive).
  - **Key Proven Wins (Live NVIDIA CUDA):**
    - **`C0` (stock `Q2_0`, `1.5309 GiB`) emitted corrupt UTF-8 (`0xc2`), Mean KLD `8.625072`, Median `8.249034`, `<|tool_call>` `0.0`.**
    - **`C3` (Oblique + `--dkl-probe` + `Signed-Q2_0` ALS, `1.5019 GiB`) worked cleanly on live CUDA T4 with `neg_d_share = 0.537..0.576`:** all 35 real `ffn_down` layers cut Weight MSE `-68.10%` to `-73.21%`, Holdout **Mean KLD `8.625072 -> 1.15687` (`-86.59%`)**, **Median KLD `8.249034 -> 0.575163` (`-93.03%`)**, `tg128 = 87.36 tok/s`, zero MM/legacy-tag leaks, exact `chat_template` SHA-256 match.
    - **`C4` (`C3` + `+0 Byte` Sequential Scale Refit on `190` tensors, `1.5019 GiB`, `byte_delta = 0 B`):** recovered **`<|tool_call>` syntax `12.5% -> 100.0%` (`8/8`, matching BF16 `C2`!)** and improved **Median KLD (`0.575163 -> 0.560075`), P99 KLD (`7.225813 -> 7.147544`), and Max KLD (`15.001544 -> 14.910882`)** (`tg128 = 88.56 tok/s`).
  - **Why Verdict = `NO-GO` (3 Clear Remediation Items):**
    1. `gemma4_closure_rate` hit `0.05` even on BF16 `C2` because `<turn|>` is an EOG stop token stripped by `llama-completion` (and/or truncated at `n_predict=256`) — evaluator bug, not model failure.
    2. `C4` Mean KLD rose slightly (`1.15687 -> 1.170558`, **`+1.183%`** vs target `-5%+`): refitting `190` tensors aggressively (`rel_lambda=2e-3`) on the small 26-conversation synthetic corpus overfitted tail tokens even as Median/P99/Max/Tool improved.
    3. `C2` (Oblique BF16) achieved Median KLD `0.022511` / Refusal `0.0` / Tool `1.0`, but **Mean KLD `0.228741`** (`p99 = 4.362039`, target `<= 0.045`): motivates tuning `max_alpha` / `tikhonov_rel` AND benchmarking existing public uncensored BF16 checkpoints.
  - Also fixed in this session (`eb0e96b`, `5162feb`, `cd6299a`, `4ea9b46`, `a52b068`): Gemma 4 Jinja dict tool-response serialization, `--use-temp-file` atomic BF16 conversion, E2B PLE `q2_k` pin + `stock_hf` reuse + `work/data` isolation, GGUF v3 4D trailing-`1` squeeze, UTF-8 `errors="replace"` in eval subprocesses, and `C4` artifact caching.

---

### Strategy Decision (2026-12-27)

- Core value = 8GB-fit quantization (`Q2_0` Signed-ALS + `+0 Byte` refit). Our own uncensoring (Stage 1) must be **benchmarked against existing public uncensored Gemma 4 models**, and Stage 1 may be replaced by an existing BF16 checkpoint if it is equal or better (license permitting). Details & TODOs: [`docs/STRATEGY_EXISTING_UNCENSORED_BASELINE.md`](docs/STRATEGY_EXISTING_UNCENSORED_BASELINE.md).
- **Hugging Face 10k+ DL Multi-Quant Packaging Strategy (`2026-12-27`):** Verified Hub GGUF download counting mechanics (all `.gguf` `GET`/`HEAD` requests summed per repo) and 33-repo Gemma 4 market baselines (`0` existing `< 7.0 GiB` `26B-A4B` GGUFs; smallest is `7.72 GiB` `IQ1_S`). Locked **2 separate HF repositories** (`26B-A4B` vs `12B-QAT`, never mixed in one repo) with a **5-quant ladder inside each repo** (`8GB Hero` + `Q3_K_M` + `Q4_K_M` Ollama default + `Q6_K` + `Q8_0`, automated via `BUILD_COMPANION_LADDER=1` in `recipes/run_full_pipeline.sh`). Details: [`docs/STRATEGY_HF_PACKAGING_AND_DOWNLOADS.md`](docs/STRATEGY_HF_PACKAGING_AND_DOWNLOADS.md) & [`results/hf_gemma4_market_and_packaging_audit_2026-12-27.json`](results/hf_gemma4_market_and_packaging_audit_2026-12-27.json).
- E2B 5-condition gate completed on Colab `T4 High-RAM` (`2026-12-27`, commit `11d737a`, verdict **`NO-GO`** — see Completed Milestones above, [`results/e2b_gate_report.md`](results/e2b_gate_report.md), and full analysis + GCP/Colab compute notes in [`docs/E2B_GATE_ANALYSIS_2026-12-28.md`](docs/E2B_GATE_ANALYSIS_2026-12-28.md)).
- **Run 3 (`72a74d1`) — DECISIVE VERDICT: `GO_WITH_Q2_0_ONLY` (`2026-12-28`):**
  - **Gate 1 (`C2` Oblique BF16): `PASS`!** `mean_kld = 0.034223`, `refusal = 0.0`, **`closure = 1.0 (1.0 think / 1.0 direct = 20/20)`**, **`tool_call = 1.0 (8/8)`**, zero legacy contamination.
  - **Gate 2 (`C2` closure `>=0.95` + `C3` legacy `0` + `C3` beats `C0`/`C1`): `PASS`!** `C3` (`Signed-Q2_0` ALS + `--dkl-probe`, `1.5019 GiB`, `93.34 tok/s` T4) achieved `kld_stock = 0.77512` (**`-89.31%`** vs `C0 = 7.249839`), `kld_teacher = 0.713681`, `closure = 0.40`, `tool = 0.25`.
  - **Gate 3 (Post-ALS Stage 4 Scale Refit): RETIRED (`FAIL`):** Even with 128-tok block-shuffled real 490-conv activations and `val_mse` dropping **`-21.93%`** (`C4_q2only`), both `C4` (`-11.114%` `mean_kld_vs_teacher`, `0.713681 -> 0.793`) and `C4_q2only` (`-2.83%`, `0.713681 -> 0.733881`) worsened holdout KLD with flat `tool = 0.25`.
  - **Production Stage 4 Defaults Locked (`recipes/run_full_pipeline.sh`):**
    - **`26b_moe`:** `STAGE4_MODE=q2_0_only` (Stage 1 Oblique + Stage 2–3 `--dkl-probe` + Pass 0 `Signed-Q2_0` imatrix ALS; skips activation dump & post-ALS refit).
    - **`12b_qat`:** `STAGE4_MODE=none` (Stage 1 Oblique + Stage 2–3 `--dkl-probe` measured quantization; no `Q2_0` tensors).
- **ACTIVE NEXT STEP — Action #2 (Production Build on Colab Pro `L4` / `A100`):** Build `12b_qat` (`~6.48 GiB` + 5-quant ladder) and `26b_moe` (`~6.68 GiB` + 5-quant ladder) with `BUILD_COMPANION_LADDER=1`, plus optional QAT-matched 12B comparison vs `huihui-ai/Huihui-gemma-4-12B-it-qat-q4_0-unquantized-abliterated`.
  - **✅ Pre-Flight Audit Completed (`2026-12-28`):** All 4 items in [`docs/PHASE3_PREFLIGHT_AUDIT_2026-12-28.md`](docs/PHASE3_PREFLIGHT_AUDIT_2026-12-28.md) implemented & verified locally (dynamic safe `-ngl` VRAM guard, `abliterated_bf16` disk cleanup + Stage 5-before-companion streaming HF upload + Hero-only Drive copy, Model Card `STAGE4_MODE` alignment, Stage 5 filename/KLD label sync). Ready to launch Colab Pro (`A100` / `L4`).

### Next Action Queue (`[ ]`)

0. **[x] [Completed in `9ea3a94`] Existing-uncensored baseline comparison (`E2B` proxy):**
   - Benchmarked `X1 = huihui-ai/Huihui-gemma-4-E2B-it-abliterated` (Apache-2.0 BF16 `safetensors`) directly against our Stage 1 `C2` (`protected_abliterate.py`, Oblique Post-RMSNorm, 36 symmetric pairs, `tikhonov_rel=1e-2`, `max_alpha=0.85`).
   - **Empirical Decision (keep our Stage 1!):** Our `C2` achieved **`mean_kld = 0.034283`** (`X1 = 0.443441`), **`closure = 0.60`** (vs `X1 = 0.45`; `think=0.90` both), `refusal = 0.0`, and `tool_call = 1.0`.
   - **Honest Caveat (QAT vs non-QAT):** `X1` is based on non-QAT `google/gemma-4-E2B-it` whereas `stock_bf16` is QAT (`unsloth/gemma-4-E2B-it-qat-q4_0-unquantized`), so part of `X1`'s `0.443441` KLD reflects QAT-vs-non-QAT base differences. A clean QAT-matched comparison is scheduled at `12B` against `huihui-ai/Huihui-gemma-4-12B-it-qat-q4_0-unquantized-abliterated`.

1. **[x] [Completed — Run 1 `11d737a`, Run 2 `9ea3a94`, Run 3 `72a74d1` -> `GO_WITH_Q2_0_ONLY`] `E2B` Proxy Gate & Production Defaults Locked (`dc7650b`):**
   - **Run 1 (`11d737a`, `NO-GO`):** First live CUDA `sm_75` proof of `Signed-Q2_0` ALS (`neg_d_share = 0.537..0.576`, `87.36 tok/s`, KLD `8.625 -> 1.157`, `-86.59%`). Identified double-`<bos>`, EOG `<turn|>` stripping, KLD teacher-baseline conflation, 4-pair contrast set, and 26-conv synthetic corpus overfitting.
   - **Run 2 (`9ea3a94`, `NO-GO`):** Fixed contrast pairs (36 symmetric JA+EN), `tikhonov_rel=1e-2`, `max_alpha=0.85`, HF 490-conv corpus, and teacher-baseline KLD. **Gate 1 `PASS`** (`C2` `mean_kld = 0.034283`, `-85.0%`), `C3` `kld_stock = 0.774736` (`-89.31%` vs `C0`), but `C4` regressed `+14.75%` due to `dump_texts` prefix ordering bug (`eff_rank = 1.42..1.80`).
   - **Step 2.5 Speedup & Root-Cause Fixes (`2cf2b51`, `5377bf9`):** Calib-only shuffled `dump_texts` (`max_tokens_per_text=128`), 1-pass Stage 1 hook caching (~30–50× faster), 128-tok block-shuffled `_split_fit_val`, `preserve_sign=True` / `max_scale_ratio=2.0` / `min_val_rel_gain=1e-3`, batched BLAS `row_batch=256` Stage 4 (~10–20× faster), `--mode q2_down_only`, `.ablation_cache_meta.json` stamp, direct closure brevity prompt (`n_predict=1024/768`), and `STAGE4_MODE` env parameterization.
   - **Run 3 (`72a74d1`, `GO_WITH_Q2_0_ONLY` — FINAL):**
     - **Gate 1 & Gate 2 `PASS`:** `C2` achieved **`mean_kld = 0.034223` / `refusal = 0.0` / `closure = 1.0 (20/20)` / `tool = 1.0 (8/8)`**. `C3` (`Signed-Q2_0` ALS, `1.5019 GiB`, `93.34 tok/s` T4) achieved **`kld_stock = 0.77512` (`-89.31%` vs `C0 = 7.249839`)**, `kld_teacher = 0.713681`, `closure = 0.40`, `tool = 0.25`.
     - **Gate 3 (Post-ALS Stage 4 Scale Refit) RETIRED (`FAIL`):** Despite `val_mse` dropping **`-21.93%`** (`C4_q2only`), holdout `mean_kld_vs_teacher` worsened (`C4`: `-11.114%`, `C4_q2only`: `-2.83%`) with flat `tool = 0.25`.
     - **Locked Production Defaults (`dc7650b`, `recipes/run_full_pipeline.sh`):** **`26b_moe -> STAGE4_MODE=q2_0_only`** (Pass 0 `Signed-Q2_0` ALS only), **`12b_qat -> STAGE4_MODE=none`** (no `Q2_0` tensors).
   - **Compute Policy:** Keep GCP Free Trial un-upgraded (zero billing risk); run all GPU jobs on Colab Pro (`A100` / `L4` for Phase 3).
2. **[ ] [ACTIVE NEXT — Colab GPU Agent (`A100`/`L4`)] Build Production Hero ② (`Gemma-4-12B-QAT` `~6.48 GiB` + 5-quant ladder) & Hero ① (`Gemma-4-26B-A4B` `~6.68 GiB` + 5-quant ladder):**
   - **[x] [Pre-Flight Fixes Complete]:** Implemented & verified all 4 items in [`docs/PHASE3_PREFLIGHT_AUDIT_2026-12-28.md`](docs/PHASE3_PREFLIGHT_AUDIT_2026-12-28.md) (`-ngl` VRAM cap on BF16 GGUF, `abliterated_bf16` cleanup & streaming HF companion upload + Hero-only Drive copy, Model Card `STAGE4_MODE` update, Stage 5 filename/KLD label sync).
   - Run `BUILD_COMPANION_LADDER=1 bash recipes/run_full_pipeline.sh 12b_qat` (default `STAGE4_MODE=none`) and `BUILD_COMPANION_LADDER=1 bash recipes/run_full_pipeline.sh 26b_moe` (default `STAGE4_MODE=q2_0_only`).
   - Verify `chat_template` SHA-256 matches upstream `google/gemma-4-*-it` byte-for-byte.
   - Optionally benchmark QAT-matched 12B baseline `huihui-ai/Huihui-gemma-4-12B-it-qat-q4_0-unquantized-abliterated` against our `12B` Stage 1.
   - Export Hero GGUFs to Google Drive and stream full ladders to two separate private HF staging repos (`26B-A4B` vs `12B-QAT`); commit `results/colab_12b_qat.{json,md}`, `results/colab_26b_moe.{json,md}`, and `results/colab_*_companions.json`.
3. **[ ] [Local RTX 4060 Laptop Agent] Silicon Verification & 15s Side-by-Side Video:**
   - Pull the `6.68 GiB` 26B GGUF and `6.50 GiB` 12B GGUF onto Dell G15 (`8,188 MiB` VRAM).
   - Run `scripts/run_eval_gates.py` at `-c 16384 -ctk q8_0 -ctv q8_0 --flash-attn on -ngl 99` and confirm `nvidia-smi` peak `<= 7,800 MiB`, `tg128 >= 100 tok/s` (26B) / `>= 30 tok/s` (12B), and test load in latest Ollama (`v0.40.26+`) & LM Studio.
   - Record 15–30s split-screen video (`9.24 GiB UD-IQ2_XXS @ ~12 tok/s` vs `6.68 GiB Ours @ 110+ tok/s`).
4. **[ ] [Upstream / Launch Agent] Submit Upstream `llama.cpp` PR & Coordinated HF + GitHub + `r/LocalLLaMA` + X Release:**
   - Patch, C11 benchmark, PR draft, and HF Model Card templates are ready (`patches/llama_cpp_q2_0_signed_als.patch`, `docs/UPSTREAM_LLAMA_CPP_Q2_0_PR.md`, `docs/model_cards/`). Fill in `[TBD]` metrics from Colab + RTX 4060 runs, run upstream `test-quantize-fns` / `test-backend-ops`, submit the live PR to `ggml-org/llama.cpp`, and publish HF + bilingual X / `r/LocalLLaMA` posts.
