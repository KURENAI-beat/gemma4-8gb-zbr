# Gemma 4 8GB-VRAM Uncensored & Zero-Byte GGUF Refit Pipeline (`gemma4-8gb-zbr`)

> **Multi-Agent Research & Engineering Repository**
> Agents & collaborators: Read **[`AGENTS.md`](AGENTS.md)**, **[`STATUS.md`](STATUS.md)**, and **[`docs/HANDOFF_AND_AUDIT_LOG.md`](docs/HANDOFF_AND_AUDIT_LOG.md)** first.

An end-to-end, mathematically audited pipeline for building **100% 8GB-VRAM resident (CPU Offload 0, `<= 7,800 MiB` peak at 16k context)** uncensored `Gemma-4-26B-A4B` (Sparse MoE) and `Gemma-4-12B-QAT` (Dense) standard GGUF models—runnable out-of-the-box in stock **`llama.cpp`**, **Ollama (`v0.40.6+`)**, and **LM Studio**—paired with a **gradient-free, closed-form `+0 Byte` GGUF post-quantization refitter & `Signed-Q2_0` rescue encoder**.

---

## Key Technical Contributions

1. **Adapting `GGML_TYPE_Q2_0` for Dense-Model PTQ on `Gemma-4-26B-A4B` (`ne[0] = 704`) via Signed-`d` ALS:**
   - Existing `Gemma-4-26B-A4B` 2-bit K/IQ GGUFs on Hugging Face sit at `>= 8.29–9.66 GiB` (spilling over 8GB VRAM) because `moe_intermediate_size = 704` is indivisible by `QK_K = 256`, causing `llama-quantize` to fall back on all `7.61B` `ffn_down_exps` weights to `4.50 bpw` `IQ4_NL`/`Q4_0` (`+1.99 GiB` bloat).
   - Standard `GGML_TYPE_Q2_0` (`type 42`, `QK2_0 = 64`, `2.25 bpw`) divides `704` (`64 × 11`) cleanly and has native `dp4a` CUDA MoE kernels (`vec_dot_q2_0_q8_1`, `mmq_load_tiles_q2_0`, both source-verified to load `bxi->d` as signed FP16 -> float). However, upstream `quantize_row_q2_0_ref` was written for **ternary QAT models** (`d = amax`, exact for ternary weights) and ignores `quant_weights` (`imatrix`)—when applied to dense-model PTQ it collapses ~`79.5%` of Gaussian weights to zero (`SQNR ~2.90 dB`).
   - Building on prior `Q2_0` dense-PTQ + `imatrix` work by **Myric** (Nemotron-3.5-Lightning, measured PPL `12.65 -> 7.84`), `scripts/refit_gguf_scales.py` Pass 0 (`encode_signed_q2_0_als`) and `patches/llama_cpp_q2_0_signed_als.patch` apply 12-seed signed-`d` (`{-1,0,1,2}|d|` and `{-2,-1,0,1}|d|`) 4-level `imatrix`-weighted ALS in-place (`+0 Byte`).
   - *Synthetic upper-bound note:* On unweighted iid Gaussian synthetic weights, NMSE drops `-76.0%` (`SQNR 2.90 -> 9.10 dB`; ~67 percentage points come from `d = amax/2` alone, with Signed-ALS adding `-18–33%` over `d = amax/2` and `-14%` from negative `d`). Heavy-tailed real weights yield smaller relative reductions (e.g. Laplace `-69.5%`, outlier-mixed `-44%`); real Gemma 4 holdout KLD/PPL is pending Phase 2/3 measurements.

2. **Tikhonov-Regularized Oblique Similarity Projection for Gemma 4 Post-RMSNorm Abliteration:**
   - Gemma 4 applies `RMSNorm_g(W x)` (`post_attention_layernorm` / `post_feedforward_layernorm*`) *before* residual addition. Symmetric gain projection $\operatorname{orth}(\operatorname{diag}(g)R_\perp)$ (explored by Trifero Lab, Nov 2026) injects $\operatorname{diag}(g^2)$ crosstalk into orthogonal `<|tool_call>` / `<|channel>thought` / Japanese syntax directions.
   - `scripts/protected_abliterate.py` applies **Oblique Similarity Projection** $W' = (I - \alpha \operatorname{diag}(\tilde{g}^{-1}) R_\perp R_\perp^\top \operatorname{diag}(g)) W$ on top of dynamically SVD-ranked, $\rho_{\ell,1}$-collision-guarded canonical Gemma 4 structural boundary subspaces $S_{\text{prot}}$.
   - *Synthetic measurement caveats:* In unit tests (`sigma(log g) = 0.75`, `alpha = 1.0`), pre-RMSNorm numerator crosstalk drops to `0.0082%` (vs `21.14%` symmetric), while **post-RMSNorm residual crosstalk** is `~4.16%` vs `~21.3%` (~5× lower), with a ~2.8× larger weight perturbation norm on small-`|g|` rows. Real Gemma 4 `g`-distribution & holdout KLD impact are being evaluated in Phase 2 (`E2B` 5-condition gate) and benchmarked against existing community uncensored models (`docs/STRATEGY_EXISTING_UNCENSORED_BASELINE.md`).

3. **Gradient-Free Closed-Form `+0 Byte` In-Place GGUF Scale & Offset Refitter:**
   - Verified `0.0 ULP` bit-exact (for both `d > 0` and `d < 0`) against a C reference transcribed from upstream `ggml-quants.c` across 10 formats (`Q2_0, Q4_0, Q8_0, IQ4_NL, IQ4_XS, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K`), with atomic temp-file swap (`--atomic`) by default so crashes never corrupt the source GGUF.
   - Solves FP64 $K \times K$ Anchored Ridge for symmetric formats and **$2K \times 2K$ Non-Negative Anchored Ridge (`(d, dmin) >= 0` NNLS)** for affine formats (`Q2_K, Q4_K, Q5_K`), with target-activation drift-damped ($\beta = 0.40$) sublayer-sequential MLP compensation, fused 3D MoE per-expert routed refitting (`M_e >= 48` skip gate), and a disjoint `fit/val` post-FP16-rounding acceptance gate.

---

## Repository Layout

```text
├── AGENTS.md                        # Mandatory coordination manual & 7 technical invariants for all AI agents
├── STATUS.md                        # Live multi-agent checklist & handoff status board
├── docs/
│   ├── HANDOFF_AND_AUDIT_LOG.md     # Complete mathematical derivations, 3 audit rounds, VRAM tables & launch plan
│   ├── UPSTREAM_LLAMA_CPP_Q2_0_PR.md # Ready-to-submit upstream llama.cpp PR writeup (Issue #34834)
│   └── model_cards/                 # English-first Hugging Face Model Card templates (26B-A4B & 12B-QAT)
├── patches/
│   ├── llama_cpp_q2_0_signed_als.patch # Standalone ggml-quants.c patch fixing Q2_0 zero-collapse & imatrix
│   └── test_q2_0_signed_als.c       # Self-contained C11 unit test & Gemma-4 [2816, 704] benchmark
├── scripts/
│   ├── build_4pillar_corpus.py      # Gemma 4 canonical protocol 4-pillar corpus builder (3-way Jaccard-deduped split)
│   ├── protected_abliterate.py      # Stage 1: Oblique post-RMSNorm & boundary-protected BF16 abliterator
│   ├── refit_gguf_scales.py         # Stage 4: Signed-Q2_0 ALS rescue encoder + 0-byte GGUF scale/dmin refitter
│   ├── run_eval_gates.py            # Automated 5-column evaluation & RTX 4060 VRAM/speed GO/NO-GO gate runner
│   └── run_e2b_5cond_ablation.py    # Automated Phase 2 E2B 5-condition (C0..C4) GO/NO-GO ablation runner
├── recipes/
│   └── run_full_pipeline.sh         # Reproducible E2E shell pipeline (`e2b_proxy`, `12b_qat`, `26b_moe`)
├── notebooks/
│   └── colab_pipeline.ipynb         # Turnkey Google Colab (T4/L4/A100) runner syncing results back to GitHub
└── results/                         # Tracked JSON/Markdown benchmark logs shared across Colab & Local agents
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
```

---

## Prior Art & Acknowledgements

This work builds directly upon and credits:
- **Dense-Model PTQ `Q2_0` Encoder & `imatrix` Support:** **Myric** for prior `Q2_0` encoder improvement + `imatrix` integration on Nemotron-3.5-Lightning (achieving measured PPL `12.65 -> 7.84`).
- **Gemma 4 Post-Norm Abliteration Analysis:** Trifero Lab (*Narrower Cut*, Nov 2026) for identifying `post_attention_layernorm` gain interactions on Gemma 4.
- **Null-Space / Control-Token Protected Projection:** AlphaEdit (Fang et al., ICLR 2025), Grimulkan (*Norm-Preserving Biprojected Abliteration*), Heretic (`p-e-w/heretic`), and `immiq` (`U_ctrl` control-token orthogonalization).
- **Post-Quantization GGUF Scale Calibration & Asymmetric Drift:** `michaelw9999/advanced-gguf-quantizer` (Refined Scale Fit / RSF), `u/ZenZombie117` (`xyntetik-runner`), `nagisanzeninz` (`shq-opkl`), GPTAQ (Li et al., ICML 2025), OmniQuant (Shao et al., ICLR 2024), and ISTA-DASLab (`GSQ` / `RCO`).
