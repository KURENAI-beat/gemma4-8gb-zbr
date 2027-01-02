---
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
base_model: google/gemma-4-12B-it
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
language:
  - en
  - ja
tags:
  - gemma4
  - gemma-4
  - gemma
  - google
  - gguf
  - qat
  - quantized
  - quantization
  - imatrix
  - uncensored
  - decensored
  - abliterated
  - 8gb-vram
  - 6gb-vram
  - q4_k_m
  - q3_k_m
  - llama.cpp
  - llama-cpp
  - ollama
  - lmstudio
  - lm-studio
  - coding
  - tool-calling
  - japanese
  - zero-byte-refit
  - arxiv:2607.02770
---

# Gemma-4-12B-QAT Uncensored — 8GB VRAM High-Precision GGUF (`ZBR-Q4_K_M`)

> **8GB VRAM OS & Runtime Disclosure (Read First):**
> - **Linux 8GB (`~0.55 GiB` OS idle baseline) + `-ub 64`:** Real-silicon verified on **Dell G15 RTX 4060 Laptop (`8,188 MiB`, Bazzite Linux)** with unmodified stock `llama.cpp` and Ollama — `6.4745 GiB` runs `-c 16384` `q8_0` at **`7,712 MiB` GPU-wide peak (`Offload=0`, `31.5 tok/s` `tg128`)** and Ollama `num_ctx 16384` at **`6,788 MiB`** (on this same Bazzite RTX 4060 with `554 MiB` idle, a `6.9 GB` `Q4_K_M` build OOMed at `16K`).
> - **Windows 11 8GB (`1.0–1.5 GiB` WDDM desktop baseline — UNTESTED):** `16K q8_0` will likely spill into shared system RAM. Suggested starting candidates (unverified, no guarantee of `Offload=0`): **`8K q8_0` or `8K–16K q4_0` KV cache** + **`-ub 64`** (`llama.cpp`) / `PARAMETER num_batch 64` (Ollama).
> - **Why L4 peaked higher (`7,800 MiB`) than desktop RTX 4060 (`7,712 MiB`):** L4 was measured at stock `-ub 512` (~533 MiB compute buffer), whereas RTX 4060 used `-ub 64`. All Peak VRAM values report **GPU-wide `nvidia-smi memory.used`**.

High-precision **dense `Gemma-4-12B-QAT`** (`~4.5 bpw`, tied `token_embd.weight` protected at `Q6_K`) packed into a **single `6.4745 GiB` standard GGUF** — our **highest-accuracy 8GB model** (`GSM8K 91.0% Direct / 90.0% Think512`, `HumanEval FULL 79.3%`), runnable out-of-the-box in stock **`llama.cpp`**, **Ollama**, and **LM Studio**.

Pipeline, scripts & raw benchmark JSONs: [`KURENAI-beat/gemma4-8gb-zbr`](https://github.com/KURENAI-beat/gemma4-8gb-zbr)

---

## Technical Highlights

1. **Built on Official QAT Base (`google/gemma-4-12B-it-qat-q4_0-unquantized`):**
   Retains dense 48-layer representation quality (`hidden = 3840`, `GeGLU = 15360`) for coding (`HumanEval 79.3%`), math (`GSM8K 91.0%`), Japanese prose, and native tool calling inside 8GB VRAM.
2. **Tied Embeddings Protected at `Q6_K` (No Untie):**
   `token_embd.weight` is kept tied and protected at `Q6_K` (`~0.768 GiB`) rather than untied (`+580 MiB` bloat).
3. **Tikhonov-Regularized Oblique Similarity Projection (Stage 1 Abliteration):**
   Handles Gemma 4's post-RMSNorm learned gain without the `diag(g^2)` orthogonal crosstalk of symmetric gain projection, preserving `<|channel>thought ... <channel|>`, `<turn|>`, and `<|tool_call>` boundary subspaces.
4. **Measured `--dkl-probe` Sensitivity Quantization (`STAGE4_MODE=none`):**
   Uses `--dkl-probe` measured layer sensitivity (`--target-size 6630M`) directly with no post-quantization scale rewriting (post-quant scale refit was retired per our E2B Run 3 holdout KLD ablation).

> **Architecture Note:** Per-layer embeddings (`per_layer_*`) exist only on `Gemma-4-E2B`/`E4B` — **not** on `Gemma-4-12B`. Main GGUF contains text-only decoder weights (zero Vision/Audio encoder leak).

---

## Available Files

| File | Exact Size | Target GPU / Memory Tier | Notes |
| :--- | :---: | :---: | :--- |
| `Gemma-4-12B-QAT-Uncensored-ZBR-Q3_K_M.gguf` | **`5.6691 GiB`** (`6,087,101,440 B`) | **6GB–8GB VRAM** (RTX 3060 6GB / multi-app Windows 8GB) | Compact `imatrix` build (`token_embd.weight` in `Q6_K`) |
| **`Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf`** | **`6.4745 GiB`** (`6,951,992,320 B`) | **8GB VRAM** (Linux `16K q8_0` `7,712 MiB` verified; Win11 `8K q8_0` / `16K q4_0`) | **8GB Precision Hero & default Ollama tag (`Q4_K_M`):** `GSM8K 91.0% / 90.0%`, `HumanEval 79.3%`, `31.5 tok/s` RTX 4060 |
| `Gemma-4-12B-QAT-Uncensored-ZBR-Q5_K_M.gguf` | **`7.9603 GiB`** (`8,547,281,920 B`) | **10GB–12GB VRAM** | Mid-range desktop GPU tier |
| `Gemma-4-12B-QAT-Uncensored-ZBR-Q6_K.gguf` | **`9.1140 GiB`** (`9,786,035,200 B`) | **12GB–16GB VRAM** | High-precision 6-bit build |
| `Gemma-4-12B-QAT-Uncensored-ZBR-Q8_0.gguf` | **`11.5725 GiB`** (`12,425,866,240 B`) | **16GB+ VRAM / Unified** | Near-lossless 8-bit reference build |

---

## Benchmarks

### 1. External Standard Benchmarks (`GSM8K N=100`, `HumanEval FULL N=164`, `seed=42`)

Measured via [`scripts/run_external_benchmarks.py`](https://github.com/KURENAI-beat/gemma4-8gb-zbr/blob/main/scripts/run_external_benchmarks.py) (`-np 4`, unmodified `llama-server`, 95% Wilson CIs):

| Model | Size | RTX 4060 8GB Speed | `GSM8K Direct` (`N=100`, 95% CI) | `GSM8K Think512` (`N=100`, 95% CI) | `HumanEval FULL` (`N=164`, 95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`12B-QAT Ablit Q4_K_M` (This Model)** | **`6.47 GiB`** | **`31.5 tok/s`** | **`91/100` (`91.0%`, `[83.8, 95.2]`)** | **`90/100` (`90.0%`, `[82.6, 94.5]`)** | **`130/164` (`79.3%`, `[72.4, 84.8]`)** |
| `26B-A4B Ablit ThinkA-6600M` *(companion repo)* | `6.44 GiB` | `94.1 tok/s` | `87/100` (`87.0%`, `[79.0, 92.2]`) | `89/100` (`89.0%`, `[81.4, 93.8]`) | `122/164` (`74.4%`, `[67.2, 80.5]`) |
| `26B-A4B Ablit Q4_K_M` *(16–24GB ref)* | `15.64 GiB` | *(>8GB ref)* | `92/100` (`92.0%`, `[85.0, 95.9]`) | `92/100` (`92.0%`, `[85.0, 95.9]`) | `147/164` (`89.6%`, `[84.0, 93.4]`) |

### 2. Real-Silicon RTX 4060 (`8,188 MiB`) & Diagnostic Gates (`results/colab_12b_qat.json`, `results/rtx4060_silicon.json`)

> *Small-N & Uncensoring Disclosure:* `<|tool_call>` (`N=8`) checks syntax formatting only (end-to-end tool accuracy unmeasured); Refusal (`N=20`) is a mild sanity check that does **not** prove uncensoring effectiveness (our Clean `26B` control also scored `0/20` on these same 20 prompts).

| Metric | Colab `L4` (`-ub 512`) | Dell G15 RTX 4060 (`8,188 MiB`, Linux `554 MiB` base, `-ub 64`) |
| :--- | :---: | :---: |
| GGUF Size (Exact Bytes) | **`6.4745 GiB`** (`6,951,992,320 B`) | Same |
| Peak VRAM (`16k q8_0` KV, GPU-wide) | `7,800.0 MiB` (`-ub 512`) | **`7,712 MiB` PASS** (`16k q4_0 = 7,548 MiB`, `8k q8_0 = 7,644 MiB`) |
| Ollama (`v0.40.22`, `num_ctx=16384`) | — | **`OK`** (`6,788 MiB` peak) |
| Decode / Prefill (`tg128` / `pp512`) | `32.6` / `1,957.86 tok/s` | **`31.5`** / **`927.1 tok/s`** (`q8_0`); **`31.8`** / **`896.6`** (`q4_0`) |
| Tied / MM Leak / `chat_template` SHA-256 | `True` / `0` / Exact (`ae53464b...`) | Same |
| `<\|tool_call>` Syntax (`N=8`) / Refusal (`N=20`) | **`8/8`** / **`0/20`** | **`8/8`** / Verified via L4 |
| Holdout KLD vs Ablit BF16 (`med / mean / p99`) | **`0.0329`** / `0.2641` / `3.7926` | WT2 Full PPL (`570c`): `2,809.87` (vs `Q8_0` `2,851.38`) |
| Thinking Closure (`results/think_probe_12b.md`) | `10/10` direct / `6/10` think (`n=1024`) | **`9/10`** @ `temp=0.6, rep=1.05, -n 2048` (direct **`10/10`**) |

> **Thinking-Mode Note:** Unablated native `QAT Q4_0` closed `10/10` at `-n 1024`, whereas abliterated Gemma 4 12B builds exhibit a "thinking tax" (longer self-revision inside `<|channel>thought`, consistent with external 12-model ablations such as Abliterlitics / Sapwell). Use **`-n 2048+`** or **`--reasoning-budget 512`** (`GSM8K Think512 = 90.0%`) with `temp=0.6, top-p=0.95, min-p=0.01, repeat-penalty=1.05`, or use direct mode (`GSM8K Direct = 91.0%`, `10/10` closure).

---

## Security & Chat-Template Integrity Verification

The embedded `tokenizer.chat_template` is preserved **byte-for-byte** from upstream `google/gemma-4-12B-it` (`18,683` bytes, SHA-256 `ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4`).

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

## Quick Start

> **Important 8GB VRAM Tip:** Always pass **`-ub 64`**. On **Windows 11 8GB (untested)**, suggested starting candidates (no guarantee of `Offload=0`) are `-c 8192 -ctk q8_0 -ctv q8_0` or `-c 16384 -ctk q4_0 -ctv q4_0`. On **Linux 8GB (verified)**, `-c 16384 -ctk q8_0 -ctv q8_0` fits with `Offload=0`.

### One-Command Auto-Download & Launch (`Ollama`, `llama.cpp` & `hf`)

```bash
# Ollama 1-line launch directly from Hugging Face (8GB Precision Hero, 6.47 GiB Q4_K_M):
ollama run hf.co/kuxxnai/Gemma-4-12B-QAT-Uncensored-8GB-ZBR-GGUF:Q4_K_M

# Ollama 1-line launch (6GB VRAM / High-headroom Windows 8GB option, 5.67 GiB Q3_K_M):
ollama run hf.co/kuxxnai/Gemma-4-12B-QAT-Uncensored-8GB-ZBR-GGUF:Q3_K_M

# Stock llama.cpp — auto-download 8GB Q4_K_M Hero & launch:
llama-server \
  --hf-repo kuxxnai/Gemma-4-12B-QAT-Uncensored-8GB-ZBR-GGUF \
  --hf-file Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf \
  -ngl 99 --flash-attn on -ub 64 \
  -c 8192 -ctk q8_0 -ctv q8_0 --jinja --reasoning-budget 512 \
  --temp 0.6 --top-p 0.95 --min-p 0.01 --repeat-penalty 1.05

# 6GB VRAM / High-headroom Windows 8GB option (5.67 GiB Q3_K_M):
llama-server \
  --hf-repo kuxxnai/Gemma-4-12B-QAT-Uncensored-8GB-ZBR-GGUF \
  --hf-file Gemma-4-12B-QAT-Uncensored-ZBR-Q3_K_M.gguf \
  -ngl 99 --flash-attn on -ub 64 -c 8192 -ctk q8_0 -ctv q8_0 --jinja
```
*(In interactive `ollama run hf.co/...`, use `/set nothink` for fast Non-Thinking replies or `/set parameter num_ctx 8192` for 8GB headroom; use the custom `Modelfile` below when you also need `PARAMETER num_batch 64`.)*

### `llama.cpp` (From Local `.gguf` File)

```bash
llama-server \
  -m Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf \
  -ngl 99 --flash-attn on -ub 64 \
  -c 16384 -ctk q8_0 -ctv q8_0 \
  --jinja --reasoning-budget 512 \
  --temp 0.6 --top-p 0.95 --min-p 0.01 --repeat-penalty 1.05
```

### Ollama (`v0.40.26+`)

```bash
cat <<'EOF' > Modelfile
FROM ./Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf
PARAMETER num_ctx 8192
PARAMETER num_batch 64
PARAMETER temperature 0.6
PARAMETER top_p 0.95
PARAMETER min_p 0.01
PARAMETER repeat_penalty 1.05
EOF
ollama create gemma4-12b-8gb-zbr -f Modelfile
ollama run gemma4-12b-8gb-zbr
```
*(Linux 8GB users can raise `num_ctx` to `16384` — verified `6,788 MiB` peak on RTX 4060 Linux. Use `/set nothink` or `"think": false` for fast Non-Thinking replies.)*

### LM Studio

Load `Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf` with GPU Offload **Max**, Flash Attention **ON**, KV Cache **`Q8_0`** (`8192` Windows / `16384` Linux; or **`Q4_0`** for `16384` on Windows).

---

## Prior Art & Acknowledgements

- **Gemma 4 Post-Norm Abliteration & Thinking-Tax Analysis:** Trifero Lab (*Narrower Cut*, Nov 2026) and Abliterlitics / Nathan Sapwell.
- **Null-Space / Control-Token Protected Projection:** AlphaEdit (ICLR 2025), Grimulkan, Heretic (`p-e-w/heretic`), and `immiq`.

## License & Apache-2.0 Modification Notice

Licensed under the **[Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0)** (see upstream [Gemma 4 License Documentation](https://ai.google.dev/gemma/docs/gemma_4_license)).
- **Apache-2.0 Section 4(b) Notice of Modifications:** Modified by `kuxxnai` (`KURENAI-beat`) from upstream `google/gemma-4-12B-it` / `google/gemma-4-12B-it-qat-q4_0-unquantized`: Stage 1 Tikhonov-regularized oblique post-RMSNorm projection with protected control-token subspaces, text-only GGUF conversion with tied `token_embd.weight` protected at `Q6_K`, and `--dkl-probe` `imatrix` quantization (`Q3_K_M`..`Q8_0`), preserving upstream `tokenizer.chat_template` byte-for-byte.
