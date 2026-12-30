---
license: gemma
base_model: google/gemma-4-12B-it
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
language:
  - en
  - ja
tags:
  - gemma4
  - gguf
  - qat
  - uncensored
  - abliterated
  - 8gb-vram
  - q4_k_m
  - llama-cpp
  - ollama
  - lm-studio
  - zero-byte-refit
---

# Gemma-4-12B-QAT Uncensored — 8GB VRAM High-Precision GGUF (`ZBR-Q4_K_M`)

> **Status (`2026-12-30`):** Real-silicon verified on **Dell G15 (RTX 4060 Laptop `8,188 MiB` / Bazzite Linux)** (`results/rtx4060_silicon.json`, `results/think_probe_12b.md`). Ready for public release.

High-precision **dense `Gemma-4-12B-QAT`** (`~4.5 bpw`, tied `token_embd.weight` protected at `Q6_K`) packed into a **single `6.4745 GiB` standard GGUF** that stays **100% inside a physical 8GB VRAM laptop GPU (`CPU Offload = 0`, 16k `q8_0` KV cache, peak VRAM `7,712 MiB` with `554 MiB` OS baseline and `-ub 64`)** — runnable out-of-the-box in stock **`llama.cpp`**, **Ollama**, and **LM Studio**. (By contrast, stock `Q4_K_M` at `6.9 GB` OOMed on the same RTX 4060 8GB.)

Pipeline & reproducible code: [`KURENAI-beat/gemma4-8gb-zbr`](https://github.com/KURENAI-beat/gemma4-8gb-zbr)

---

## Technical Highlights

1. **Built on Official QAT Base (`google/gemma-4-12B-it-qat-q4_0-unquantized`):**
   Retains Google's quantization-aware training distribution across 48 dense layers (`hidden = 3840`, `GeGLU = 15360`) for crisp Japanese prose, coding, and native tool calling inside 8GB VRAM.
2. **Tied Embeddings Protected at `Q6_K` (No Untie):**
   Gemma 4 uses `tie_word_embeddings = true` (`token_embd.weight` shared for input & output; `output.weight` absent). Instead of untying (`+580 MiB` bloat), `token_embd.weight` itself is kept at `Q6_K` (`~0.768 GiB`) and excluded from Stage 4 rewriting.
3. **Tikhonov-Regularized Oblique Similarity Projection (Stage 1 Abliteration):**
   Handles Gemma 4's post-`o_proj` / post-`down_proj` learned-gain `RMSNorm` without the `diag(g^2)` orthogonal crosstalk of symmetric gain projection (`orth(diag(g) R)`), preserving native `<|channel>thought ... <channel|>`, `<turn|>`, and `<|tool_call>` boundary subspaces.
4. **Measured `--dkl-probe` Sensitivity Quantization (`STAGE4_MODE=none`, No Post-Quant Scale Refit):**
   Because `12B-QAT` contains no `Q2_0` tensors and sits comfortably in the `~4.5 bpw` range inside 8GB VRAM, released weights use Stage 1 Oblique abliteration plus Stage 2–3 `--dkl-probe` measured quantization directly without post-quantization scale rewriting.

> **Ablation Note (Why Post-Quant Scale Refit Is Disabled):** In our 3-way split E2B proxy ablation (`results/e2b_gate_report.md`, Run 3 `72a74d1`), per-row L2 post-ALS scale refit reduced local validation MSE by `-21.93%` (`C4_q2only`), yet **worsened** untouched holdout next-token KLD under Gemma 4's post-RMSNorm residual branches (`+2.83%` for `q2_down_only`, `+11.11%` for `<=3.5 bpw` full refit) with no tool-call gain. We therefore ship clean `--dkl-probe` measured-quantized weights (`STAGE4_MODE=none`) for `12B-QAT`. The gradient-free Ridge / $2K \times 2K$ NNLS refitter remains available in the repo as an opt-in research tool.

> **Architecture Note:** Per-layer embeddings (`per_layer_*` / PLE) exist only on `Gemma-4-E2B` and `E4B` — **not** on `Gemma-4-12B`. Main GGUF contains text-only decoder weights (zero Vision/Audio encoder leak).

---

## Available Files

Separate `26B-A4B` MoE weights are published in their own dedicated repository so `base_model` linkage and `ollama run` tag resolution remain unambiguous.

| File | Target Size | Target GPU / Memory Tier | Notes |
| :--- | :---: | :---: | :--- |
| `Gemma-4-12B-QAT-Uncensored-ZBR-Q3_K_M.gguf` | **`5.6691 GiB`** (`6,087,101,440 B`) | **6GB–8GB VRAM** (RTX 3060 Laptop 6GB / multi-app 8GB) | Compact `imatrix` build (`token_embd.weight` in `Q6_K`) |
| `Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf` | **`6.4745 GiB`** (`6,951,992,320 B`) | **8GB VRAM** (RTX 4060 Laptop 8GB — Verified `16K q8_0` = `7,712 MiB` with `-ub 64`) | **8GB Precision Hero & default Ollama tag (`Q4_K_M`):** Measured `--dkl-probe` sensitivity allocation (`--target-size 6630M`), `token_embd.weight` in `Q6_K`, `STAGE4_MODE=none` |
| `Gemma-4-12B-QAT-Uncensored-ZBR-Q5_K_M.gguf` | **`7.9603 GiB`** (`8,547,281,920 B`) | **10GB–12GB VRAM** (RTX 3080 10GB / 3060 12GB / 4070 12GB) | Mid-range desktop GPU tier |
| `Gemma-4-12B-QAT-Uncensored-ZBR-Q6_K.gguf` | **`9.1140 GiB`** (`9,786,035,200 B`) | **12GB–16GB VRAM** | High-precision 6-bit build |
| `Gemma-4-12B-QAT-Uncensored-ZBR-Q8_0.gguf` | **`11.5725 GiB`** (`12,425,866,240 B`) | **16GB+ VRAM / Mac 16GB–24GB Unified** | Near-lossless 8-bit QAT reference build |

---

## Security & Chat-Template Integrity Verification

The embedded `tokenizer.chat_template` is preserved **byte-for-byte** from upstream `google/gemma-4-12B-it` / `google/gemma-4-12B-it-qat-q4_0-unquantized` (`18,683` bytes):

- **Upstream `chat_template.jinja` SHA-256:**
  `ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4`

Verify your downloaded GGUF locally in one command:

```bash
python3 -c "
import hashlib, struct, sys
p = sys.argv[1]
S = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
rs = lambda f: f.read(struct.unpack('<Q', f.read(8))[0]).decode('utf-8')
def sv(f, t):
    if t in S: f.seek(S[t], 1); return None
    if t == 8: return rs(f)
    if t == 9:
        et, c = struct.unpack('<IQ', f.read(12))
        if et in S: f.seek(c * S[et], 1)
        else: [sv(f, et) for _ in range(c)]
        return None
with open(p, 'rb') as f:
    assert f.read(4) == b'GGUF'
    _, _, nkv = struct.unpack('<IQQ', f.read(20))
    for _ in range(nkv):
        k = rs(f); vt, = struct.unpack('<I', f.read(4)); v = sv(f, vt)
        if k == 'tokenizer.chat_template':
            h = hashlib.sha256(v.encode('utf-8')).hexdigest()
            print('SHA-256:', h, '| MATCH:', h == 'ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4')
            break
" Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf
```

---

## Benchmarks & Evaluation Gate

### Hard Integrity & Speed Metrics (`results/colab_12b_qat.json` + `results/rtx4060_silicon.json`)

| Metric | Colab `L4` (`sm_89`) | Dell G15 RTX 4060 Laptop (`8,188 MiB`, `554 MiB` OS base, `-ub 64`) | Target / Reference |
| :--- | :---: | :---: | :---: |
| GGUF Size (Exact Bytes) | **`6.4745 GiB`** (`6,951,992,320 B`) | Same | `<= 6.55 GiB` (**PASS**) |
| Stage 4 Mode | `none` | Same | Post-quant scale refit disabled per Run 3 ablation |
| Tied Embeddings & MM Leak | `tied=True`, `mm_leak=0` | Same | `True`, `0` (**PASS**) |
| `chat_template` SHA-256 Match | Exact (`ae53464b...`) | Same | `True` (**PASS**) |
| Legacy Tag Contamination | `0.0` | `0.0` | `0.0` (**PASS**) |
| Compliance Refusal Rate (20p) | **`0.0` (`0/20`)** | Verified via L4 | `<= 0.05` (**PASS**) |
| Gemma 4 `<\|tool_call>` Syntax (8p) | **`1.0` (`8/8`)** | **`1.0` (`8/8`)** | `8/8` (**PASS**) |
| Decode / Prefill (`tg128` / `pp512`) | **`32.6`** / **`1,957.86 tok/s`** | **`31.5`** / **`927.1 tok/s`** (`q8_0`); **`31.8`** / **`896.6`** (`q4_0`) | `>= 30 tok/s` (**PASS**) |
| Peak VRAM (`16k q8_0` KV) | `7,800.0 MiB` *(0 MiB margin)* | **`7,712 MiB`** *(fits; `16k q4_0 = 7,548 MiB`, `8k q8_0 = 7,644 MiB`)* | `<= 7,800 MiB` (**PASS**) |
| Ollama Smoke Test (`v0.40.22`) | — | **`OK`** (`num_ctx=16384`, `peak=6,788 MiB`) | Fits 8GB (**PASS**) |

### Quality & Sampling Distribution (vs `abliterated_bf16_teacher` & `results/think_probe_12b.md`)

| Metric | Value | Note |
| :--- | :---: | :--- |
| Holdout KLD (`median` / `mean` / `p99`) | **`0.0329`** / `0.2641` / `3.7926` | Quantized `~4.5 bpw` vs abliterated BF16 teacher (`<= 0.045` gate applies to Stage 1 BF16 vs Stock) |
| Closure @ `temp=0.1` (`direct` / `think`, `n=1024`) | **`1.00` (`10/10`)** / `0.60` (`6/10`) | RTX 4060 re-run (`seed=42`): `7/10` (`-n 2048` -> `8/10`) |
| Closure @ Recommended (`temp=0.6`, `rep=1.05`, `n=1024`) | **`1.00` (`10/10`)** / `0.50` (`5/10`) | RTX 4060 `think_probe` (`seed=42`): `6/10` @ `-n 1024` -> **`9/10`** @ **`-n 2048`** |

> **Thinking-Mode Note (`results/think_probe_12b.md`, `docs/ADVICE_SURVEY_2026-12-29.md`):** Unablated native `QAT Q4_0` (`6.5 GB`) closed `10/10` at `-n 1024`, whereas abliterated Gemma 4 builds exhibit a well-known "thinking tax" (revision loops inside `<|channel>thought` before `<channel|>` — consistent with external 12-model ablations such as Abliterlitics / Sapwell). Set `-n 2048+` with recommended sampling (`temp=0.6, top-p=0.95, min-p=0.01, repeat-penalty=1.05`) for `think` mode (`9/10` closure), or use **direct mode** (`10/10`).

---

## Quick Start

> **Important 8GB VRAM Tip (`-ub 64`):** On physical 8GB GPUs with OS display overhead (~550 MiB), stock `llama.cpp`'s default `-ub 512` allocates ~533 MiB of compute buffer and can trigger CUDA OOM. Always pass **`-ub 64`** for guaranteed 16k `q8_0` residency!

### `llama.cpp`

```bash
llama-server \
  -m Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf \
  -ngl 99 \
  --flash-attn on \
  -ub 64 \
  -c 16384 \
  -ctk q8_0 -ctv q8_0 \
  --jinja
```

### Ollama (`v0.40.26+`)

```bash
cat <<'EOF' > Modelfile
FROM ./Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf
PARAMETER num_ctx 16384
EOF
ollama create gemma4-12b-8gb-zbr -f Modelfile
ollama run gemma4-12b-8gb-zbr
```

### LM Studio

Load `Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf` with GPU Offload **Max**, Flash Attention **ON**, KV Cache **`Q8_0`**, Context **`16384`**.

---

## Gemma 4 Canonical Protocol Notes

This model uses the official Gemma 4 (`2026-07-09`) chat template:
- Turns: `<|turn>user\n...<turn|>` / `<|turn>model\n...<turn|>`
- Thinking channel: `<|channel>thought\n...\n<channel|>` (enabled via `<|think|>` in system turn)
- Native tool calls: `<|tool_call>call:func{arg:<|"|>val<|"|>}<tool_call|>`

Do **not** override the template with Qwen (`<|im_end|>`, `</think>`) or legacy Gemma 2 (`<start_of_turn>`) formats.

---

## Prior Art & Acknowledgements

This work builds directly upon and gratefully credits:
- **Dense-Model PTQ `Q2_0` Encoder & `imatrix` Support:** **Myric** for prior `Q2_0` encoder improvement + `imatrix` integration on Nemotron-3.5-Lightning (measured PPL `12.65 -> 7.84`).
- **Gemma 4 Post-Norm Abliteration Analysis:** Trifero Lab (*Narrower Cut*, Nov 2026) for identifying `post_attention_layernorm` gain interactions on Gemma 4.
- **Null-Space / Control-Token Protected Projection:** AlphaEdit (Fang et al., ICLR 2025), Grimulkan (*Norm-Preserving Biprojected Abliteration*), Heretic (`p-e-w/heretic`), and `immiq` (`U_ctrl` control-token orthogonalization).
- **Post-Quantization GGUF Scale Calibration & Asymmetric Drift:** `michaelw9999/advanced-gguf-quantizer` (Refined Scale Fit / RSF), `u/ZenZombie117` (`xyntetik-runner`), `nagisanzeninz` (`shq-opkl`), GPTAQ (Li et al., ICML 2025), OmniQuant (Shao et al., ICLR 2024), and ISTA-DASLab (`GSQ` / `RCO`).

## License & Responsible Use

Weights are derived from `google/gemma-4-12B-it-qat-q4_0-unquantized` and remain subject to the [Gemma License](https://ai.google.dev/gemma/terms). Provided for research, security defense/CTF education, creative writing, and local inference experimentation. Users are responsible for complying with applicable laws and the Gemma Terms of Use.
