# Gemma 4 8GB-VRAM Uncensored & Zero-Byte GGUF Refit Pipeline (`gemma4-8gb-zbr`)

> **Multi-Agent Research & Engineering Repository**
> Agents & collaborators: Read **[`AGENTS.md`](AGENTS.md)**, **[`STATUS.md`](STATUS.md)**, and **[`docs/HANDOFF_AND_AUDIT_LOG.md`](docs/HANDOFF_AND_AUDIT_LOG.md)** first.

An end-to-end, mathematically audited pipeline for building **100% 8GB-VRAM resident (CPU Offload 0, `<= 7,800 MiB` peak at 16k context)** uncensored `Gemma-4-26B-A4B` (Sparse MoE) and `Gemma-4-12B-QAT` (Dense) standard GGUF models—runnable out-of-the-box in stock **`llama.cpp`**, **Ollama (`v0.40.6+`)**, and **LM Studio**—paired with a **gradient-free, closed-form `+0 Byte` GGUF post-quantization refitter & `Signed-Q2_0` rescue encoder**.

---

## Key Technical Contributions

1. **Rescuing `Gemma-4-26B-A4B` (`ne[0] = 704`) Below the `9.24 GiB` Wall via `Signed-Q2_0` `imatrix` ALS:**
   - Every existing `Gemma-4-26B-A4B` 2-bit K/IQ GGUF on Hugging Face was stuck at `>= 7.72–9.24 GiB` (spilling over 8GB VRAM to `~12 tok/s` PCIe thrashing) because `moe_intermediate_size = 704` is indivisible by `QK_K = 256`, causing `llama-quantize` to fall back on all `7.61B` `ffn_down_exps` weights to `4.50 bpw` `IQ4_NL`/`Q4_0` (`+1.99 GiB` bloat).
   - Standard `GGML_TYPE_Q2_0` (`type 42`, `QK2_0 = 64`, `2.25 bpw`) divides `704` (`64 × 11`) cleanly and has fast native `dp4a` CUDA MoE kernels (`vec_dot_q2_0_q8_1`, `mmq_load_tiles_q2_0`) plus stable Ollama & LM Studio support—**but upstream `llama.cpp`'s `quantize_row_q2_0_ref` (Issue #34834) sets `d = amax`, ignores `imatrix`, never emits `q = 3` or `d < 0`, and crushes ~80% of weights to zero (`SQNR = 2.89 dB`)**.
   - `scripts/refit_gguf_scales.py` Pass 0 (`encode_signed_q2_0_als`) replaces broken `Q2_0` blocks **in-place (`+0 Byte`, 100% stock GGUF format)** using 12-seed signed `FP16 d` (`{-1,0,1,2}|d|` and `{-2,-1,0,1}|d|`) `imatrix`-weighted Alternating Least Squares, cutting `Q2_0` weight NMSE by **`-76.07%` (`SQNR 2.89 -> 9.10 dB`)**.

2. **Tikhonov-Regularized Oblique Similarity Projection for Gemma 4 Post-RMSNorm Abliteration:**
   - Gemma 4 applies `RMSNorm_g(W x)` (`post_attention_layernorm` / `post_feedforward_layernorm*`) *before* residual addition. Naive gain-blind projection leaks `54.4%` of refusal energy, while symmetric gain projection $\operatorname{orth}(\operatorname{diag}(g)R_\perp)$ (explored by Trifero Lab, Nov 2026) injects $\operatorname{diag}(g^2)$ crosstalk (`21.1%` distortion) into orthogonal `<|tool_call>` / `<|channel>thought` / Japanese syntax directions.
   - `scripts/protected_abliterate.py` applies **Oblique Similarity Projection** $W' = (I - \alpha \operatorname{diag}(\tilde{g}^{-1}) R_\perp R_\perp^\top \operatorname{diag}(g)) W$ on top of dynamically SVD-ranked, $\rho_{\ell,1}$-collision-guarded canonical Gemma 4 structural boundary subspaces $S_{\text{prot}}$, reducing refusal leakage to **`0.024%`** and orthogonal $S_{\text{prot}}$ crosstalk to **`0.0082%` ($2,570\times$ lower than symmetric gain projection)**.

3. **Gradient-Free Closed-Form `+0 Byte` In-Place GGUF Scale & Offset Refitter:**
   - Verified `0.0 ULP` bit-exact against compiled upstream `ggml-quants.c` across 10 formats (`Q2_0, Q4_0, Q8_0, IQ4_NL, IQ4_XS, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K`).
   - Solves FP64 $K \times K$ Anchored Ridge for symmetric formats and **$2K \times 2K$ Non-Negative Anchored Ridge (`(d, dmin) >= 0` NNLS)** for affine formats (`Q2_K, Q4_K, Q5_K`), with target-activation drift-damped ($\beta = 0.40$) sublayer-sequential MLP compensation, 3D MoE per-expert routed refitting (`M_e >= 48` skip gate), and a disjoint `fit/val` post-FP16-rounding acceptance gate.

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
- **Gemma 4 Post-Norm Abliteration Analysis:** Trifero Lab (*Narrower Cut*, Nov 2026) for identifying `post_attention_layernorm` gain interactions on Gemma 4.
- **Null-Space / Control-Token Protected Projection:** AlphaEdit (Fang et al., ICLR 2025), Grimulkan (*Norm-Preserving Biprojected Abliteration*), Heretic (`p-e-w/heretic`), and `immiq` (`U_ctrl` control-token orthogonalization).
- **Post-Quantization GGUF Scale Calibration & Asymmetric Drift:** `michaelw9999/advanced-gguf-quantizer` (Refined Scale Fit / RSF), `u/ZenZombie117` (`xyntetik-runner`), `nagisanzeninz` (`shq-opkl`), GPTAQ (Li et al., ICML 2025), OmniQuant (Shao et al., ICLR 2024), and ISTA-DASLab (`GSQ` / `RCO`).
