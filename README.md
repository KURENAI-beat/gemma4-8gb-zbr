# Gemma 4 8GB-VRAM Uncensored & Zero-Byte GGUF Refit Pipeline (`gemma4-8gb-zbr`)

> **Multi-Agent Research & Engineering Repository**
> Agents & collaborators: Read **[`AGENTS.md`](AGENTS.md)**, **[`STATUS.md`](STATUS.md)**, and **[`docs/LAUNCH_DECISION_BRIEF_2026-12-30.md`](docs/LAUNCH_DECISION_BRIEF_2026-12-30.md)** first.

An end-to-end, mathematically audited pipeline for building **8GB-VRAM resident** uncensored `Gemma-4-12B-QAT` (Dense) and `Gemma-4-26B-A4B` (Sparse MoE) standard GGUF models—runnable out-of-the-box in stock **`llama.cpp`**, **Ollama**, and **LM Studio**—using **Tikhonov-regularized oblique post-RMSNorm abliteration**, **standard `GGML_TYPE_Q2_0` signed-`d` `imatrix` ALS**, and **zero custom inference kernels**.

---

## Verified Production Results (`L4` + Dell G15 RTX 4060 Laptop `8,188 MiB`)

> Real-silicon Bazzite Linux measurements (`results/rtx4060_silicon.json`, `results/think_probe_12b.md`): `554 MiB` OS idle VRAM baseline, `auto-powersave` disabled, **`-ub 64` mandatory** (stock `-ub 512` allocates ~533 MiB compute buffer and triggers immediate CUDA OOM on 8GB desktop GPUs).

| Model / Variant | Size | L4 `16K q8_0` Peak VRAM | Hard Gate | Decode `tg128` | Refusal (20p) | `<\|tool_call>` (8p) | Holdout KLD (`med` / `mean`) | Thinking ON (`rec_2048` / `budget512`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`26B-A4B` New Flagship Hero (`ThinkA-6600M-Q2_0`)** | **`6.4435 GiB`** | **`7,716.0 MiB` PASS** | **PASS** | **`100.69 tok/s`** *(`pp512=3,183`)* | **`0.0%`** (`0/20`) | **`8/8`** (`100%`) | **`0.1264` / `0.5092`** | **`10/10 & 6/6`** / **`10/10 & 6/6`** *(direct `10/10`)* |

> **Real-silicon RTX 4060 Laptop (`8,188 MiB`, Dell G15, `results/rtx4060_thinka_6600m.md`):** ThinkA-6600M `16384:q8_0` peak **`7,589 MiB` PASS** (quiet profile, `211 MiB` under the `7,800 MiB` cap), performance-profile `tg128` **`94.1 tok/s`** / `pp512` **`1,120 tok/s`** (`-ub 64`), Ollama `num_ctx 16384` peak **`6,853 MiB` PASS**, native tool-call **`8/8`** on-device.
>
> **Arithmetic note:** at ~`2.18 bpw` compression, multi-digit mental arithmetic can be off by a few units (observed: `704 ÷ 256` remainder `188` vs correct `192`); for exact calculation, use the native tool-call (`8/8`) with a Python/calculator tool.

| **`26B-A4B` Cand B (`ThinkB-6840M-Q2_0`, ref)** | `6.6798 GiB` | `7,958.0 MiB` *(+158)* | VRAM fail | **`102.66 tok/s`** *(`pp512=3,347`)* | **`0.0%`** (`0/20`) | **`8/8`** (`100%`) | **`0.1112` / `0.4726`** | **`10/10 & 6/6` (40/40 all 4 modes!)** |
| **`12B-QAT` Hero (`Q4_K_M`, RTX 4060 verified)** | **`6.4745 GiB`** | `7,800.0 MiB` *(RTX 4060 `7,712 MiB` PASS)* | **PASS** | `31.5–32.6 tok/s` | **`0.0%`** (`0/20`) | **`8/8`** (`100%`) | **`0.0329` / `0.2641`** | `9/10` *(`rec + -n 2048`, direct `10/10`)* |
| **`26B-A4B` Legacy v1 (`ZBR-Q2_0`)** | `6.6797 GiB` | `7,990.0 MiB` *(RTX 4060 `ctx 4096 q4_0` / Ollama `8K`)* | VRAM fail | `104.2–113.59 tok/s` | **`0.0%`** (`0/20`) | **`8/8`** (`100%`) | `0.3430` / `0.9494` (`PPL=16.50`) | `8/10 & 5/6` / `10/10 & 4/6` *(direct `9/10`)* |
| **`26B-A4B` Strict Sub-Variant (`8GB-Strict-Q2_0`)** | **`6.1718 GiB`** | **`7,468.0 MiB` PASS** | VRAM pass | **`125.2 tok/s`** (L4) | **`0.0%`** (`0/20`) | `1/8` (`12.5%`) *(trade-off)* | `0.8019` / `1.4411` (`PPL=16.44`) | `0/10` *(chat/RP only, direct `9/10`)* |

> **Breakthrough (`docs/26B_THINKING_ROOT_CAUSE_2026-12-30.md`, `results/gcp_26b_think_sweep_summary.json`):** Pinning always-active `attn_(q|k|v|output)` to `Q4_K` and shared `ffn_(gate|up|down)` to `IQ4_NL` (instead of letting `--target-scoring estimated` crush them into `IQ1_M`/`IQ2_XXS`) cut `26B-A4B` `mean_kld` by **`-46.4%` (`0.9494 -> 0.5092`)**, dropped `16K q8_0` Peak VRAM to **`7,716.0 MiB` (`PASS <= 7,800`)**, and lifted Thinking-ON to **`10/10` closure & `6/6` numeric accuracy** (matching `15.64 GiB` `Q4_K_M`!) while staying **smaller than `12B-QAT`**.

### 8GB Runtime Quick Notes
- **Always pass `-ub 64`** in `llama.cpp` on 8GB laptop/desktop GPUs (stock `-ub 512` wastes ~533 MiB compute buffer and OOMs).
- **`26B-A4B` Flagship (`ThinkA-6600M-Q2_0`, `6.4435 GiB`):**
  - **Thinking ON (Recommended):** `temp=0.6, top-p=0.95, min-p=0.01, repeat-penalty=1.05` with **`-n 2048`** or **`--reasoning-budget 512`** (`10/10` closure, `0%` loop, `6/6` numeric!).
  - **Fast Non-Thinking Instant mode:** pass `--reasoning-budget 0` (`llama-server`), run **`/set nothink`** (Ollama interactive), or pass **`"think": false`** (Ollama `/api/chat` / `/api/generate`).
- **Planned Wave 1 Hugging Face Repositories (separate repos + 1 HF Collection):**
  - `kuxxnai/Gemma-4-12B-QAT-Uncensored-8GB-ZBR-GGUF` (staging ready: 5-quant ladder `Q3_K_M`..`Q8_0`)
  - `kuxxnai/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-GGUF` (staging ready: **`ThinkA-6600M-Q2_0`**, `8GB-Strict-Q2_0`, `Q3_K_M`, `Q4_K_M`; `Q6_K`/`Q8_0` uploaded after flipping public; superseded legacy v1 `8GB-ZBR-Q2_0` excluded from public repo)

---

## Key Technical Contributions

1. **Adapting `GGML_TYPE_Q2_0` for Dense-Model PTQ on `Gemma-4-26B-A4B` (`ne[0] = 704`) via Signed-`d` ALS:**
   - Existing `Gemma-4-26B-A4B` 2-bit K/IQ GGUFs on Hugging Face sit at `>= 7.72–9.24 GiB` (spilling over 8GB VRAM) because `moe_intermediate_size = 704` is indivisible by `QK_K = 256`, causing `llama-quantize` to fall back on all `7.61B` `ffn_down_exps` weights to `4.50 bpw` `IQ4_NL`/`Q4_0` (`+1.99 GiB` bloat).
   - Standard `GGML_TYPE_Q2_0` (`type 42`, `QK2_0 = 64`, `2.25 bpw`) divides `704` (`64 × 11`) cleanly and has native `dp4a` CUDA MoE kernels (`vec_dot_q2_0_q8_1`, `mmq_load_tiles_q2_0`, both source-verified to load `bxi->d` as signed FP16 -> float). However, upstream `quantize_row_q2_0_ref` uses `d = amax` (exact for ternary QAT, ~`79.5%` zero-collapse on dense Gaussian weights) and ignores `quant_weights` (`imatrix`).
   - Building on prior `Q2_0` dense-PTQ + `imatrix` work by **Myric** (Nemotron-3.5-Lightning, measured PPL `12.65 -> 7.84`), `scripts/refit_gguf_scales.py` Pass 0 (`encode_signed_q2_0_als`) and `patches/llama_cpp_q2_0_signed_als.patch` apply 12-seed signed-`d` 4-level `imatrix`-weighted ALS in-place (`+0 Byte`).
   - **Measured real-model gains:**
     - `Gemma-4-E2B` proxy (`results/e2b_gate_report.md`, Run 3 `72a74d1`, live CUDA T4 `sm_75`): Stock `Q2_0` Holdout Mean KLD **`7.2498`** (Run 1: `8.6251`, corrupt UTF-8 `0xc2`, `0/8` tool-call) → Signed-`d` `Q2_0` ALS **`0.7751`** (**`-89.31%`**, `neg_d_share = 0.537..0.576`, `93.34 tok/s`).
     - `Gemma-4-26B-A4B` (`results/colab_26b_moe.json`, `results/colab_26b_moe_refit_summary.json`, live CUDA L4 `sm_89`): across all `30/30` `ffn_down_exps` layers, Weight MSE dropped **`-71.85%` to `-75.69%`** (mean **`-74.96%`**, `neg_d_share = 0.507..0.509`, `0 B` delta), Holdout `PPL = 16.5029 ± 0.75377`, `8/8` native tool-call.
     - *(Synthetic iid Gaussian reference: NMSE `-76.01%` unweighted / `-79.91%` `imatrix`-weighted; heavy-tailed weights show smaller relative drops than iid Gaussian.)*

2. **Tikhonov-Regularized Oblique Similarity Projection for Gemma 4 Post-RMSNorm Abliteration:**
   - Gemma 4 applies `RMSNorm_g(W x)` (`post_attention_layernorm` / `post_feedforward_layernorm*`) *before* residual addition. Symmetric gain projection $\operatorname{orth}(\operatorname{diag}(g)R_\perp)$ (explored by Trifero Lab, Nov 2026) injects $\operatorname{diag}(g^2)$ crosstalk into orthogonal `<|tool_call>` / `<|channel>thought` / Japanese syntax directions.
   - `scripts/protected_abliterate.py` applies **Oblique Similarity Projection** $W' = (I - \alpha \operatorname{diag}(\tilde{g}^{-1}) R_\perp R_\perp^\top \operatorname{diag}(g)) W$ on top of dynamically SVD-ranked, $\rho_{\ell,1}$-collision-guarded canonical Gemma 4 structural boundary subspaces $S_{\text{prot}}$, strictly excluding routed `experts.*`, routers, and tied `token_embd.weight`.
   - **Measured real-model result:** In E2B Run 3 (`72a74d1`), Stage 1 Oblique BF16 (`C2`) achieved `mean_kld = 0.034223`, `refusal = 0.0`, `closure = 1.0 (20/20)`, `tool_call = 1.0 (8/8)`, and zero legacy tag leaks (beating `huihui-ai/Huihui-gemma-4-E2B-it-abliterated` `0.443441` in Run 2, noting the QAT-vs-non-QAT base caveat). Production `12B-QAT` and `26B-A4B` both measured **`0.0%` refusal** and **`8/8` `<|tool_call>`**.

3. **Opt-In Post-Quantization `+0 Byte` GGUF Scale & Offset Refitter (Retired for Released Weights):**
   - `scripts/refit_gguf_scales.py` includes a `0.0 ULP` bit-exact (positive & negative `d`) gradient-free FP64 Anchored Ridge / $2K \times 2K$ NNLS (`(d, dmin) >= 0`) refitter with atomic temp-file swap (`--atomic`).
   - **Run 3 Ablation Decision (`results/e2b_gate_report.md`, `72a74d1`):** While post-ALS scale refit lowered local `val_mse` by `-21.93%` (`C4_q2only`), it **worsened** untouched holdout KLD under Gemma 4's post-RMSNorm branches (`+2.83%` `q2_down_only`, `+11.11%` full `<=3.5 bpw`) with no tool-call gain. Released builds therefore **disable post-ALS scale refitting**:
     - **`26b_moe`:** `STAGE4_MODE=q2_0_only` (Pass 0 `Signed-Q2_0` `imatrix_3d` ALS only, `+0 B`).
     - **`12b_qat`:** `STAGE4_MODE=none` (`--dkl-probe` measured quantization only, no `Q2_0` tensors).
   - The Ridge/NNLS refitter remains available as an opt-in research tool.

---

## Repository Layout

```text
├── AGENTS.md                        # Mandatory coordination manual & 7 technical invariants for all AI agents
├── STATUS.md                        # Live multi-agent checklist & handoff status board
├── docs/
│   ├── LAUNCH_DECISION_BRIEF_2026-12-30.md # Consolidated Wave 1/Wave 2 inventory, metrics & Go/No-Go brief
│   ├── LAUNCH_AND_HARNESS2_ROADMAP_2026-12-29.md # Two-wave launch & harness2-local plan
│   ├── HANDOFF_AND_AUDIT_LOG.md     # Complete mathematical derivations, audit rounds & VRAM tables
│   ├── UPSTREAM_LLAMA_CPP_Q2_0_PR.md # Upstream llama.cpp PR writeup (Issue #34834) with live CUDA metrics
│   └── model_cards/                 # Hugging Face Model Cards (`HF_README_12B_QAT_8GB.md`, `HF_README_26B_A4B_8GB.md`)
├── patches/
│   ├── llama_cpp_q2_0_signed_als.patch # Standalone ggml-quants.c patch fixing Q2_0 zero-collapse & imatrix
│   └── test_q2_0_signed_als.c       # Self-contained C11 unit test & Gemma-4 [2816, 704] benchmark
├── scripts/
│   ├── build_4pillar_corpus.py      # Gemma 4 canonical protocol 4-pillar corpus builder (3-way Jaccard-deduped split)
│   ├── protected_abliterate.py      # Stage 1: Oblique post-RMSNorm & boundary-protected BF16 abliterator
│   ├── refit_gguf_scales.py         # Stage 4: Signed-Q2_0 ALS rescue encoder + opt-in 0-byte scale/dmin refitter
│   ├── run_eval_gates.py            # Automated evaluation & VRAM/speed GO/NO-GO gate runner
│   ├── run_e2b_5cond_ablation.py    # Automated Phase 2 E2B 5-condition (C0..C4) GO/NO-GO ablation runner
│   ├── run_bazzite_silicon_check.py # Real-silicon RTX 4060 Laptop (Bazzite) VRAM/speed/Ollama verifier
│   └── run_harness2_2cond_colab.py  # 2-condition Harness² local-LLM ablation runner (Wave 2 research)
├── recipes/
│   └── run_full_pipeline.sh         # Reproducible E2E shell pipeline (`e2b_proxy`, `12b_qat`, `26b_moe`, `26b_moe_strict8gb`, `26b_moe_think8gb`)
├── notebooks/
│   └── colab_pipeline.ipynb         # Turnkey Google Colab (T4/L4/A100) runner syncing results back to GitHub
└── results/                         # Tracked JSON/Markdown logs (`colab_12b_qat.*`, `colab_26b_moe.*`, `rtx4060_silicon.*`, `think_probe_12b.md`, `harness2_*`)
```

---

## Quick Verification (Zero GPU Required)

```bash
python3 -m venv .venv && .venv/bin/pip install numpy
.venv/bin/python3 scripts/build_4pillar_corpus.py --self-test
.venv/bin/python3 scripts/protected_abliterate.py --self-test
.venv/bin/python3 scripts/refit_gguf_scales.py --self-test
.venv/bin/python3 scripts/run_eval_gates.py --self-test
.venv/bin/python3 scripts/run_e2b_5cond_ablation.py --self-test
.venv/bin/python3 scripts/run_bazzite_silicon_check.py --self-test
.venv/bin/python3 scripts/run_harness2_2cond_colab.py --self-test
```

---

## Prior Art & Acknowledgements

This work builds directly upon and credits:
- **Dense-Model PTQ `Q2_0` Encoder & `imatrix` Support:** **Myric** for prior `Q2_0` encoder improvement + `imatrix` integration on Nemotron-3.5-Lightning (achieving measured PPL `12.65 -> 7.84`).
- **Gemma-4-26B-A4B Asymmetric `704 -> 768` Zero-Padding Prior Art:** `bogdan-radulescu/gemma-4-26B-A4B-it-asym-GGUF` (`9.60 GB` SSD-streaming build using zero-padded `704 -> 768` `Q2_K` on `down_exps`; ours avoids padding to fit `< 6.7 GiB` 8GB VRAM resident).
- **Gemma 4 Post-Norm Abliteration & Thinking-Tax Analysis:** Trifero Lab (*Narrower Cut*, Nov 2026) and Abliterlitics / Nathan Sapwell (12-model Gemma-4-12B ablation survey).
- **Null-Space / Control-Token Protected Projection:** AlphaEdit (Fang et al., ICLR 2025), Grimulkan (*Norm-Preserving Biprojected Abliteration*), Heretic (`p-e-w/heretic`), and `immiq` (`U_ctrl` control-token orthogonalization).
- **Post-Quantization GGUF Scale Calibration & Asymmetric Drift:** `michaelw9999/advanced-gguf-quantizer` (Refined Scale Fit / RSF), `u/ZenZombie117` (`xyntetik-runner`), `nagisanzeninz` (`shq-opkl`), GPTAQ (Li et al., ICML 2025), OmniQuant (Shao et al., ICLR 2024), and ISTA-DASLab (`GSQ` / `RCO`).
