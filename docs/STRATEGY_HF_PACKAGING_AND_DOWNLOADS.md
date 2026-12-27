# Strategy: Hugging Face Multi-Quant Packaging & 10,000+ Download Multiplier Rules

Date: 2026-12-27
Related empirical ledger: [`results/hf_gemma4_market_and_packaging_audit_2026-12-27.json`](../results/hf_gemma4_market_and_packaging_audit_2026-12-27.json)

---

## 1. How Hugging Face Counts GGUF Downloads (Why Multi-Quant Repos Multiply Traffic)

Per the official Hugging Face Hub specification ([Models Download Stats](https://huggingface.co/docs/hub/models-download-stats)):

1. **Every `.gguf` file in a repository is counted individually and summed into the repository's download total.**
   - Standard `transformers` / `safetensors` repositories count downloads **only** via a designated query file (`config.json`) so sharded weights are not double-counted.
   - By contrast, **GGUF files are self-contained**, so Hugging Face counts **every HTTP `GET` and `HEAD` request to every `*.gguf` file** (including multimodal `mmproj-*.gguf` projectors) toward the repository's 30-day and all-time download counter.
2. **Capturing All Hardware Tiers in One Repo Aggregates Momentum (Trending Velocity):**
   - If a repository hosts *only* an 8GB-specific `~6.68 GiB` GGUF, visitors with 12GB, 16GB, 24GB, or 32GB+ GPUs / Apple Silicon Macs bounce to another quantizer's repo.
   - Including standard companion quants (`Q3_K_M`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`) alongside our 8GB Hero GGUF funnels **every VRAM tier into the same repository**, multiplying total downloads and pushing the repo onto Hugging Face Trending (`Models -> Trending`).
3. **Default `ollama run` Resolution Requires `Q4_K_M`:**
   - When a user runs `ollama run hf.co/<user>/<repo>` without specifying a `:quant` tag, Ollama automatically resolves **`Q4_K_M`** first ([Use Ollama with any GGUF Model](https://huggingface.co/docs/hub/ollama)). Having a `Q4_K_M` file present captures one-command casual users out of the box.
4. **Full-Repo Clones & Client Metadata Checks:**
   - Repository mirrors, `git clone` / `hf download` full-repo pulls, and client metadata checks (`HEAD` requests) hit each `.gguf` in the repo.

---

## 2. Live Gemma 4 Uncensored GGUF Market Baseline (Queried 2026-12-27)

Across **33 scanned `Gemma-4-26B-A4B` GGUF repositories** on Hugging Face as of 2026-12-27:
- **Sub-`7.0 GiB` single-file `Gemma-4-26B-A4B` GGUFs currently on Hugging Face:** **`0` repositories** (the smallest existing file anywhere on the Hub is `i1-IQ1_S.gguf` at **`7.72 GiB / 8.29 GB`**, which still overflows 8GB VRAM once 16k KV cache and CUDA compute buffers are allocated).
- **Verified 30-Day / All-Time Download Baselines (Multi-Quant Repos):**
  - `unsloth/gemma-4-26B-A4B-it-GGUF` (standard multi-quant, floor `9.24 GiB` `UD-IQ2_XXS`): **4,825,950 (30d)** / **21,540,349 (all-time)**
  - `llmfan46/gemma-4-26B-A4B-it-ultra-uncensored-heretic-GGUF` (floor `12.37 GiB` `Q3_K_M`): **368,676 (30d)** / **899,183 (all-time)**
  - `HauhauCS/Gemma4-26B-A4B-Uncensored-HauhauCS-Balanced` (floor `9.67 GiB` `IQ2_M`): **210,078 (30d)** / **998,717 (all-time)**
  - `mradermacher/gemma-4-26B-A4B-it-ultra-uncensored-heretic-i1-GGUF` (full imatrix suite, floor `7.72 GiB` `IQ1_S`): **144,839 (30d)** / **1,143,689 (all-time)**
  - `SC117/gemma-4-26B-A4B-it-qat-heretic-GGUF` (floor `13.27 GiB`): **125,734 (30d)** / **224,792 (all-time)**
  - `groxaxo/Huihui-gemma-4-26B-A4B-it-abliterated-GGUF` (floor `9.20 GiB`): **76,706 (30d)** / **346,281 (all-time)**
  - `zaakirio/gemma-4-12b-it-uncensored-GGUF` (12B multi-quant): **109,442 (30d)** / **577,790 (all-time)**
  - `HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive` (8GB-fit multi-quant): **811,793 (30d)** / **9,540,474 (all-time)**

**Conclusion:** Reaching **10,000+ downloads** is highly achievable once silicon & KLD gates pass, *provided* we ship English-first Model Cards linked via `base_model:` and bundle full multi-quant ladders in each repository.

---

## 3. Golden Rule: Separate Repos per Base Model, Multi-Quant Ladder Inside Each Repo

### What NOT to Do (Anti-Pattern)
- **NEVER mix `26B-A4B` and `12B-QAT` (or `E2B` / `E4B`) inside the same Hugging Face repository.**
  - Mixing distinct parameter sizes in one repo breaks Hugging Face's `base_model:` Model Tree → *Quantizations* linkage (which drives organic search traffic from `google/gemma-4-26B-A4B-it` and `google/gemma-4-12B-it`), breaks `ollama run hf.co/<user>/<repo>:Q4_K_M` tag disambiguation, and confuses LM Studio's model-size parser.

### Recommended 2-Repository Packaging Matrix

#### Repository 1: `kuxxnai/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-GGUF`
- YAML `base_model: google/gemma-4-26B-A4B-it` (`base_model_relation: quantized`, `library_name: gguf`)

| File Name | Est. Size | Target Hardware Tier | Role in Download Strategy |
| :--- | :---: | :---: | :--- |
| `Gemma-4-26B-A4B-Uncensored-8GB-ZBR-Q2_0.gguf` | `~6.68 GiB` | **8GB VRAM** (RTX 4060 / 3070 / 3060 8GB, Offload 0 @ 16k) | **Hero ① (Viral Hook):** First `< 6.75 GiB` 100%-VRAM 26B-A4B GGUF (`Signed-Q2_0` ALS + Stage 4 `+0 Byte` refit) |
| `Gemma-4-26B-A4B-Uncensored-ZBR-Q3_K_M.gguf` | `~12.4 GiB` | **16GB VRAM** (RTX 4060 Ti 16GB / 4070 Ti Super / Mac 16GB) | Mid-tier bridge (`token_embd` protected + Stage 4 `+0 Byte` refit) |
| `Gemma-4-26B-A4B-Uncensored-ZBR-Q4_K_M.gguf` | `~15.6 GiB` | **16GB–24GB VRAM** | **Mandatory Ollama Default (`Q4_K_M`):** Auto-selected by `ollama run hf.co/...` without `:tag` |
| `Gemma-4-26B-A4B-Uncensored-ZBR-Q6_K.gguf` | `~20.9 GiB` | **24GB VRAM** (RTX 3090 / 4090) | Enthusiast desktop GPU tier (`r/LocalLLaMA` heavy downloaders) |
| `Gemma-4-26B-A4B-Uncensored-ZBR-Q8_0.gguf` | `~26.8 GiB` | **32GB+ VRAM / Mac 36GB+ Unified** | Near-lossless reference tier |

*(Optional companion in the same repo if multimodal tests pass: `mmproj-Gemma-4-26B-A4B-F16.gguf` — kept strictly separate from the main decoder GGUFs so 8GB text-only VRAM stays under `7,800 MiB`, while adding an extra counted `.gguf` download for Vision users.)*

#### Repository 2: `kuxxnai/Gemma-4-12B-QAT-Uncensored-8GB-ZBR-GGUF`
- YAML `base_model: google/gemma-4-12B-it` (`base_model_relation: quantized`, `library_name: gguf`)

| File Name | Est. Size | Target Hardware Tier | Role in Download Strategy |
| :--- | :---: | :---: | :--- |
| `Gemma-4-12B-QAT-Uncensored-ZBR-Q3_K_M.gguf` | `~5.7 GiB` | **6GB–8GB VRAM** (RTX 3060 Laptop 6GB / ultra-long context 8GB) | Captures 6GB laptop GPU users and multi-app 8GB users |
| `Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf` | `~6.48 GiB` | **8GB VRAM** (RTX 4060 / 3070, Offload 0 @ 16k `q8_0` KV) | **Hero ② (Precision Daily Driver) + Ollama Default (`Q4_K_M`):** QAT-aligned ~4.5 bpw + `Q6_K` tied embeddings + `+0 Byte` refit |
| `Gemma-4-12B-QAT-Uncensored-ZBR-Q5_K_M.gguf` | `~8.4 GiB` | **10GB–12GB VRAM** (RTX 3080 10GB / 3060 12GB / 4070 12GB) | Sweet-spot desktop mid-range card tier |
| `Gemma-4-12B-QAT-Uncensored-ZBR-Q6_K.gguf` | `~9.8 GiB` | **12GB–16GB VRAM** | High-precision 12GB/16GB tier |
| `Gemma-4-12B-QAT-Uncensored-ZBR-Q8_0.gguf` | `~12.6 GiB` | **16GB+ VRAM / Mac 16GB–24GB Unified** | Near-lossless dense QAT tier |

---

## 4. Compatibility & Trust Checklist for Maximum Conversion

1. **Keep Canonical Quant Suffixes Last (`...-Q2_0.gguf`, `...-Q4_K_M.gguf`, etc.):**
   - Both Ollama (`ollama run hf.co/<user>/<repo>:<QUANT>`) and LM Studio parse the trailing quant token from the filename. Do not append trailing tags *after* the quant token (avoid `...-Q4_K_M-v2-final.gguf`; use `...-ZBR-Q4_K_M.gguf`).
2. **Ban Non-Standard / Incompatible Tensor Types (`AGENTS.md` Invariant #4):**
   - Never place `PQ2_0` (`type 142`, triggers Ollama `:Q2_0` substring collision — `ollama/ollama#19976`), `F8_E4M3` (`type 43`), or `PTQ1_0` (`type 143`, unsupported in Ollama `fs/gguf/tensor.go` — `ollama/ollama#20636`) in the public repositories.
3. **No Stray Jinja `template` File in Repo Root:**
   - Ollama reads `tokenizer.chat_template` directly from inside the GGUF header. Adding a standalone `template` file to the HF repo forces Ollama to parse it as a **Go template** rather than Jinja2, breaking chat formatting unless written specifically in Go template syntax. Rely on the clean embedded GGUF `tokenizer.chat_template` instead.
4. **Anti-"Agent Takeout" Template Integrity Proof:**
   - Following the Dec 2026 GGUF `chat_template` prompt-injection disclosures, prominently display the one-line SHA-256 verification snippet (`ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4`) at the top of both Model Cards.
