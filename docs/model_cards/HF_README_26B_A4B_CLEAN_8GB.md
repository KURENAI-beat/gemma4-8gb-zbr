---
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
base_model: google/gemma-4-26B-A4B-it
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
  - moe
  - gguf
  - quantized
  - quantization
  - imatrix
  - 8gb-vram
  - q2_0
  - llama.cpp
  - llama-cpp
  - ollama
  - lmstudio
  - lm-studio
  - coding
  - tool-calling
  - japanese
  - arxiv:2607.02770
---

# Gemma-4-26B-A4B — 8GB VRAM Official-Alignment GGUF (`ThinkA-6600M-Q2_0`, `6.44 GiB`)

> **Official Alignment Intact (Non-Abliterated Clean Build):**
> Single-command `llama-quantize` build of **`google/gemma-4-26B-A4B-it`** (`google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` weights) produced with **`ggml-org/llama.cpp` PR `#33935` (`84cbfa45`)** + pure clean `clean_26b_moe.imatrix` (`SHA-256: 9154ff106b5af80b5fd2e03c2fd0f93bed0c0313e7d85deb35a2f5383c64bc05`). **Zero weight abliteration**, **zero custom inference kernels**, and **zero `704 -> 768` tensor padding** — runs out-of-the-box in unmodified stock `llama.cpp`, Ollama, and LM Studio.
>
> - **8GB VRAM Footprint & Caveats:** Same `6.4435 GiB` (`6,918,616,288 B`) `ThinkA-6600M` tensor layout verified on headless L4 (`16K q8_0` Peak VRAM **`7,716.0 MiB`**, `100.62 tok/s tg128`, `<|tool_call>` syntax `8/8`, Thinking-ON closure `10/10 & 6/6`). Its identical-layout sibling achieved **`7,549–7,589 MiB` GPU-wide peak (`Offload=0`, `94.1 tok/s tg128`)** on a **Dell G15 RTX 4060 Laptop (`8,188 MiB`, Bazzite Linux, `-ub 64`)**. Always pass **`-ub 64`** on 8GB GPUs; Windows 11 8GB (`1.0–1.5 GiB` WDDM baseline) is untested (start with `8K q8_0` or `16K q4_0`).
> - **2-Bit Speed vs. 4-Bit Precision Trade-off:** At `~2.18 bpw`, Clean `26B ThinkA` (`saim-x` encoder sibling) scored `GSM8K Direct 86.0%`, `Think512 85.0%`, and `HumanEval FULL 73.2%` (`-16.4 pp` below `15.64 GiB` `26B Q4_K_M` at `89.6%`). Use this model for **`~94–100 tok/s` 8GB MoE inference**; use standard `12B-QAT Q4` (`~6.5 GiB`) when single-shot coding precision outweighs 3× decode speed.

Pipeline, 4-way `Q2_0` encoder benchmarks & raw JSON logs: [`KURENAI-beat/gemma4-8gb-zbr`](https://github.com/KURENAI-beat/gemma4-8gb-zbr)
*(Looking for the Stage 1 Oblique Uncensored companion + `Q3_K_M`/`Q4_K_M` tiers? See [`kuxxnai/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-GGUF`](https://huggingface.co/kuxxnai/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-GGUF).)*

---

## Why Previous `Gemma-4-26B-A4B` GGUFs Exceeded 8GB

`Gemma-4-26B-A4B`'s `ffn_down_exps` (`7.61B` weights, ~30% of parameters) has `ne[0] = 704`, which is not divisible by `QK_K = 256` and normally forces `llama-quantize` to fall back to `4.50 bpw` `Q4_0`/`IQ4_NL` (`+1.99 GiB` bloat).

1. **Zero-Padding `GGML_TYPE_Q2_0` (`QK2_0 = 64`, `704 = 64 × 11`) via `PR #33935`:** Maps `ffn_down_exps` cleanly to standard `Q2_0` with `imatrix`-weighted encoding, cutting WikiText-2 Mean KLD by **`-38.2%`** (`1.8416 -> 1.1386`) and Full PPL by **`-28.4%`** (`1,832.52 -> 1,312.96`) vs stock `master` (`d = amax`).
2. **Always-Active Layer Protection (`ThinkA-6600M`):** Pins always-active `attn_(q|k|v|output)` to `Q4_K`, shared `ffn_(gate|up|down)` to `IQ4_NL`, and tied `token_embd.weight` to `IQ4_XS`, preserving `10/10` Thinking-ON closure inside **`6.4435 GiB`**.
3. **8GB Coding-Agent Recipe (`91.6%` on Unseen `HumanEvalFix N=154`):** On RTX 4060 8GB Linux, pairing `ThinkA-6600M` (measured on the identical-layout sibling) with a 56-word 4-step system prompt + `llama-server` HTTP 500 `tools=None` recovery achieved **`141/154` (`91.6%`, `p50 7.14 s`)**, running `40.4%` faster than default and `3.12×` faster than 2-pass retry ([ablation & prompt](https://github.com/KURENAI-beat/gemma4-8gb-zbr/blob/main/docs/AGENT_HARNESS_ABLATION_8GB.md)).

---

## Available Files

| File | Exact Size | SHA-256 | Notes |
| :--- | :---: | :--- | :--- |
| **`Gemma-4-26B-A4B-8GB-ThinkA-6600M-Q2_0.gguf`** | **`6.4435 GiB`** (`6,918,616,288 B`) | `9154ff106b5af80b5fd2e03c2fd0f93bed0c0313e7d85deb35a2f5383c64bc05` | Single-command `PR #33935` (`84cbfa45`) build + `clean_26b_moe.imatrix`; official alignment intact |
| `clean_26b_moe.imatrix` | `108.6 MiB` (`113,889,536 B`) | `d636feeb5e6374a4a1c9bb1bcde709a04727f87dd6eb9e894cc36f83f3b48774` | Pure non-abliterated `imatrix` (`295` tensors) used to quantize this artifact |

---

## 4-Way Upstream `llama.cpp` `Q2_0` Encoder Benchmark (Clean `26B-A4B`, `wikitext-2-raw`)

Evaluated identically with unmodified `llama-perplexity` (`e5a20b0c`, `-c 512`, `570` chunks Full PPL, `48` chunks KLD vs Stock BF16; posted to [`ggml-org/llama.cpp#34834`](https://github.com/ggml-org/llama.cpp/issues/34834#issuecomment-8251825274) & [`PR #33935`](https://github.com/ggml-org/llama.cpp/pull/33935#issuecomment-8251825731)):

| Encoder | Quant Time | WT2 Full PPL (`570c`) | WT2 Mean / Med / P99 KLD vs Stock BF16 | Top-1 Match |
| :--- | :---: | :---: | :---: | :---: |
| `master` (`e5a20b0c`, stock `d=amax`) | `511 s` | `1,832.52` | `1.8416 / 1.5283 / 7.9696` | `39.86%` |
| **`PR #33935` (`84cbfa45`, this artifact)** | **`563 s`** | **`1,312.96` (`-28.4%`)** | **`1.1386 / 0.9166 / 5.1961` (`-38.2%`)** | **`50.52%`** |
| `@saim-x / #34834` (`b6a1e05b`, 6-seed RMS ALS) | `610 s` | `1,358.82` (`-25.8%`) | `1.1490 / 0.9199 / 5.2316` (`-37.6%`) | `50.38%` |
| `ours` (12-seed `amax` ALS) | `927 s` | `1,411.41` (`-23.0%`) | `1.1529 / 0.9226 / 5.1731` (`-37.4%`) | `50.17%` |

---

## Quick Start (Unmodified Stock `llama.cpp` & Ollama)

> **Important 8GB VRAM Flag:** Always pass **`-ub 64`** (`llama.cpp`) or `PARAMETER num_batch 64` (Ollama) to avoid the stock `-ub 512` (~533 MiB) compute-buffer spike.

```bash
# 1-line launch in Ollama (no Modelfile needed; inside chat run `/set nothink` for instant replies
# or `/set parameter num_ctx 8192` on 8GB GPUs; use a Modelfile with `PARAMETER num_batch 64` for tight VRAM):
ollama run hf.co/kuxxnai/Gemma-4-26B-A4B-8GB-ThinkA-GGUF

# 1-command auto-download & launch in stock llama.cpp (Fast Non-Thinking mode):
llama-server \
  --hf-repo kuxxnai/Gemma-4-26B-A4B-8GB-ThinkA-GGUF \
  --hf-file Gemma-4-26B-A4B-8GB-ThinkA-6600M-Q2_0.gguf \
  -ngl 99 --flash-attn on -ub 64 \
  -c 8192 -ctk q8_0 -ctv q8_0 --jinja --reasoning-budget 0

# Thinking-ON mode (Linux 8GB 16K q8_0):
llama-server \
  -m Gemma-4-26B-A4B-8GB-ThinkA-6600M-Q2_0.gguf \
  -ngl 99 --flash-attn on -ub 64 \
  -c 16384 -ctk q8_0 -ctv q8_0 --jinja --reasoning-budget 512 \
  --temp 0.6 --top-p 0.95 --min-p 0.01 --repeat-penalty 1.05
```

Embedded `tokenizer.chat_template` is preserved byte-for-byte from `google/gemma-4-26B-A4B-it` (`SHA-256: ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4`).

## Acknowledgements & License

Credits **Myric**, **`ggml-org/llama.cpp` PR `#33935`**, **`@saim-x` (Issue `#34834`)**, and `bogdan-radulescu/gemma-4-26B-A4B-it-asym-GGUF`.
Licensed under **[Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0)** ([Gemma 4 License](https://ai.google.dev/gemma/docs/gemma_4_license)). Apache-2.0 Section 4(b) modification notice: converted to text-only GGUF and quantized with `ThinkA-6600M` explicit tensor pins + `clean_26b_moe.imatrix` via `PR #33935`.
