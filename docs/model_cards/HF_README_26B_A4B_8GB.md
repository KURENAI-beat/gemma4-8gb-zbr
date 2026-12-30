---
license: gemma
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
language:
  - en
  - ja
tags:
  - gemma4
  - moe
  - gguf
  - uncensored
  - abliterated
  - 8gb-vram
  - q2_0
  - llama-cpp
  - ollama
  - lm-studio
  - zero-byte-refit
---

# Gemma-4-26B-A4B Uncensored — 8GB VRAM Single-File GGUF (`ZBR-Q2_0`)

> **Status (`2026-12-30`):** Two `Q2_0` 8GB variants measured on L4 + Dell G15 RTX 4060 Laptop (`results/colab_26b_moe.json`, `results/colab_26b_moe_strict8gb.json`, `results/rtx4060_silicon.json`, `results/harness2_local_26b_ablation.md`). Choose **`6.68 GiB` (`ZBR-Q2_0`)** for tool-calling precision (`8/8`) or **`6.17 GiB` (`8GB-Strict-Q2_0`)** for guaranteed 16k `q8_0` VRAM headroom (`7,468 MiB` on L4, `125.2 tok/s`).

Run **Gemma-4-26B-A4B** (Sparse MoE, 128 experts / Top-8 active, ~3.8B active parameters) inside an **8GB VRAM GPU** using standard, unmodified **`llama.cpp`**, **Ollama**, and **LM Studio** — with **zero custom inference kernels**, **zero `704 -> 768` zero-padding**, and **zero byte overhead** from our in-place `Signed-Q2_0` ALS re-encoder (`STAGE4_MODE=q2_0_only`).

Pipeline & reproducible code: [`KURENAI-beat/gemma4-8gb-zbr`](https://github.com/KURENAI-beat/gemma4-8gb-zbr)

---

## Why This GGUF Fits Under 8GB (Without Falling Off PCIe)

Existing 2-bit K/IQ GGUFs of `Gemma-4-26B-A4B` stayed stuck at `>= 7.72–9.24 GiB` (spilling over 8GB VRAM into slow host RAM swapping) because `ffn_down_exps` (7.61B weights, ~30% of the model) has `ne[0] = 704`, which is **not divisible by `QK_K = 256`**. `llama-quantize` therefore falls back on `ffn_down_exps` to 4.50 bpw `Q4_0`/`IQ4_NL` (`+1.99 GiB` bloat).

This release uses three audited, stock-compatible fixes:

1. **Standard `GGML_TYPE_Q2_0` (`64`-element block) + Signed-`d` `imatrix` ALS (building on prior work by Myric):**
   `704 % 64 == 0` cleanly maps `ffn_down_exps` to `2.25 bpw` `Q2_0` with native CUDA `vec_dot_q2_0_q8_1` / `mmq_load_tiles_q2_0` kernels (both source-verified for signed FP16 `d`). Upstream `quantize_row_q2_0_ref` uses `d = amax` (designed for ternary QAT models) and ignores `imatrix`; our Pass 0 re-encodes `Q2_0` blocks in-place (`+0 Byte`) using 12-seed signed-`d` 4-level `imatrix`-weighted ALS (on iid Gaussian synthetic weights, cutting unweighted NMSE by `-76.01%` and `imatrix`-weighted NMSE by `-79.91%`; real-model holdout KLD/PPL is reported in the table below).
2. **Tikhonov-Regularized Oblique Similarity Projection (Stage 1 Abliteration):**
   Gemma 4 applies learned-gain `RMSNorm` *after* `o_proj` / `down_proj` before residual addition. Our oblique similarity projection reduces post-RMSNorm orthogonal `S_prot` crosstalk compared to symmetric gain projection (roughly ~5× lower post-RMSNorm in synthetic tests, with a ~2.8× weight-norm trade-off on small-`|g|` rows) while strictly excluding routed `experts.*`, `router.*`, and tied `token_embd.weight` (**never untied**).
3. **4-Pillar `imatrix` Sensitivity Allocation (`--target-scoring estimated` + Explicit Tensor Pins, `STAGE4_MODE=q2_0_only`, No Post-ALS Scale Refit):**
   Released weights apply **Pass 0 `Signed-Q2_0` `imatrix` ALS only** (`+0 Byte` in-place re-encoding of `ffn_down_exps`) on top of Stage 2–3 4-pillar `imatrix` sensitivity estimation (`295` tensors / `108.6 MB`) plus explicit layer/tensor pins (`--dkl-probe` was skipped on L4 due to 19/30-layer CPU offload runtime limits).

> **Ablation Note (Why Post-ALS Scale Refit Is Disabled):** In our 3-way split E2B proxy ablation (`results/e2b_gate_report.md`, Run 3 `72a74d1`), adding per-row L2 post-ALS scale refit reduced local validation MSE by `-21.93%` (`C4_q2only`), yet **worsened** untouched holdout next-token KLD under Gemma 4's post-RMSNorm residual branches (`+2.83%` for `q2_down_only`, `+11.11%` for `<=3.5 bpw` full refit) with no tool-call gain. We therefore ship the KLD-best Pass 0 `Signed-Q2_0` ALS weights (`STAGE4_MODE=q2_0_only`). The gradient-free Ridge / $2K \times 2K$ NNLS refitter remains available in the repo as an opt-in research tool.

> **Architecture Note:** Per-layer embeddings (`per_layer_*` / PLE) exist only on `Gemma-4-E2B` and `E4B` — **not** on `Gemma-4-26B-A4B`. Main GGUF contains text-only decoder weights (zero Vision/Audio encoder leak).

---

## Available Files

All files contain **strictly standard GGML tensor types only** (no `PQ2_0`, `F8_E4M3`, or `PTQ1_0` to avoid Ollama compatibility issues). Separate `12B-QAT` dense weights are published in their own dedicated repository so `base_model` linkage and `ollama run` tag resolution remain unambiguous.

| File | Target Size | Target GPU / Memory Tier | Notes |
| :--- | :---: | :---: | :--- |
| `Gemma-4-26B-A4B-Uncensored-8GB-ZBR-Q2_0.gguf` | **`6.6797 GiB`** (`7,172,225,088 B`) | **8GB VRAM (Ollama `8K` / `ctx 4096`) or 10–12GB VRAM** | **Primary Recommended Hero (`113.59 tok/s` L4 / `104.2 tok/s` RTX 4060):** **`8/8` `<\|tool_call>`**, `9/10` Direct, `0%` Refusal, `mean_kld=0.949`, `Signed-Q2_0` ALS (`-74.96%` MSE) |
| `Gemma-4-26B-A4B-Uncensored-8GB-Strict-Q2_0.gguf` | **`6.1718 GiB`** (`6,626,955,968 B`) | **8GB Laptop VRAM (`16K q8_0` desktop chat/RP only)** | **Ultra-compact sub-variant (`7,468 MiB` L4 @ `16K q8_0`, `125.2 tok/s`):** `blk.9..20` routed `gate_up` in `IQ1_M`, Direct `9/10`, Refusal `0%`; **trades off `<\|tool_call>` (`1/8`) and `think` (`0/10`)** — use `6.68 GiB` if you need tool calling |
| `Gemma-4-26B-A4B-Uncensored-ZBR-Q3_K_M.gguf` | **`12.3742 GiB`** (`13,286,748,096 B`) | **16GB VRAM** (RTX 4060 Ti 16GB / Mac 16GB) | Mid-tier `imatrix` build (`token_embd.weight` in `Q6_K`) |
| `Gemma-4-26B-A4B-Uncensored-ZBR-Q4_K_M.gguf` | **`15.6425 GiB`** (`16,796,030,400 B`) | **16GB–24GB VRAM** | **Default Ollama tag (`Q4_K_M`)**; balanced high-precision companion (`token_embd.weight` in `Q6_K`) |
| `Gemma-4-26B-A4B-Uncensored-ZBR-Q6_K.gguf` | `~20.9 GiB` *(pending public-repo upload)* | **24GB VRAM** (RTX 3090 / 4090) | High-precision desktop GPU build (deferred past HF free private storage cap) |
| `Gemma-4-26B-A4B-Uncensored-ZBR-Q8_0.gguf` | `~26.8 GiB` *(pending public-repo upload)* | **32GB+ VRAM / Mac 36GB+ Unified** | Near-lossless 8-bit reference build (deferred past HF free private storage cap) |

---

## Security & Chat-Template Integrity Verification

The embedded `tokenizer.chat_template` is preserved **byte-for-byte** from upstream `google/gemma-4-26B-A4B-it` / `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` (`18,683` bytes):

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
" Gemma-4-26B-A4B-Uncensored-8GB-ZBR-Q2_0.gguf
```

---

## Benchmarks & Evaluation Gate

> **Recommended Usage Note:** At `2.27 bpw`, `26B-A4B` shines in **Non-Thinking Instant / Native Tool-Call / Roleplay** (`113.59 tok/s` on L4, `8/8` tool-calls, `9/10` direct closure, `0%` refusal). Extended `<|think|>` chains can drift or miscalculate arithmetic; for heavy reasoning or precision coding inside 8GB VRAM, use our companion **`Gemma-4-12B-QAT`** (`6.47 GiB`).
>
> **Build Disclosure:** Built on Colab Pro `L4` with `--target-scoring estimated` (complete 4-pillar `imatrix` across 295 tensors / `108.6 MB` + explicit tensor pins + Pass 0 `Signed-Q2_0` `imatrix_3d` ALS across all 30/30 `ffn_down_exps` layers). `--dkl-probe` was skipped on L4 due to 19/30-layer CPU offload runtime limits (`docs/26B_L4_DKL_PROBE_DECISION_2026-12-29.md`).

### Hard Integrity & Speed Metrics (`colab_26b_moe.json`, `colab_26b_moe_strict8gb.json`, `rtx4060_silicon.json`)

| Metric | `ZBR-Q2_0` (`6.68 GiB`) L4 | `ZBR-Q2_0` (`6.68 GiB`) RTX 4060 | `8GB-Strict-Q2_0` (`6.17 GiB`) L4 |
| :--- | :---: | :---: | :---: |
| GGUF Size (Exact Bytes) | **`6.6797 GiB`** (`7,172,225,088 B`) | Same | **`6.1718 GiB`** (`6,626,955,968 B`) |
| Stage 4 Pass 0 `Signed-Q2_0` ALS | `0 B` delta (30/30, mean MSE **`-74.96%`**) | Same | `0 B` delta (30/30, mean MSE **`-74.96%`**) |
| Tied Embeddings & MM Leak | `tied=True`, `mm_leak=0` | Same | `tied=True`, `mm_leak=0` |
| `chat_template` SHA-256 Match | Exact (`ae53464b...`) | Same | Exact (`ae53464b...`) |
| Legacy Tag Contamination | `0.0` | `0.0` | `0.0` |
| Compliance Refusal Rate (20p) | **`0.0` (`0/20`)** | — | **`0.0` (`0/20`)** |
| Gemma 4 `<\|tool_call>` Syntax (8p) | **`1.0` (`8/8`)** | Verified `8/8` on L4 (`sm_89`) | `0.125` (`1/8`) |
| Decode / Prefill (`tg128` / `pp512`) | **`113.59`** / **`2,939.02 tok/s`** | **`104.2`** / **`1,027.5`** (`q4_0`, `ub64`) | **`125.2`** / **`2,834.5 tok/s`** |
| Peak VRAM (`16k q8_0` KV) | `7,990.0 MiB` *(+190 MiB vs 7,800)* | OOM @ `>=8K` (`554 MiB` OS base) | **`7,468.0 MiB`** (**PASS `<= 7,800`**) |
| Holdout KLD (`median` / `mean` / `p99`) | **`0.3430` / `0.9494` / `6.4555`** | — | `0.8019` / `1.4411` / `7.3740` |
| Holdout PPL | `16.5029 ± 0.75377` | — | **`16.4414 ± 0.75072`** |
| Closure @ `temp=0.1` (`direct` / `think`) | **`0.90` (`9/10`)** / `0.20` (`2/10`) | `ctx 4096 q4_0 ub64` OK (`106 tok/s`) | **`0.90` (`9/10`)** / `0.00` (`0/10`) |

> **RTX 4060 Laptop Finding (`results/rtx4060_silicon.json`):** Default `llama.cpp` `-ub 512` allocates ~533 MiB compute buffer and triggers CUDA OOM immediately on physical 8GB GPUs (`554 MiB` OS display baseline). Always pass **`-ub 64`** (and consider **`-ub 32`** + asymmetric KV `-ctk q8_0 -ctv q4_0` for extra headroom). For `6.68 GiB` on desktop Linux, use `ctx 4096 q4_0` or Ollama (`num_ctx 8192`, `peak=6,854 MiB`); for `16K q8_0` desktop residency, use `6.17 GiB` (`8GB-Strict-Q2_0`) or our **`Gemma-4-12B-QAT` (`6.47 GiB`, `16K q8_0` `7,712 MiB`, `8/8` tool-call)**.
>
> **Harness² Local 2-Condition Ablation (`results/harness2_local_26b_ablation.md`):** Tested `self_26b` (`26B -> 26B`) vs `distilled_12b_to_26b` (`26B -> 12B-QAT`) on 5 coding/math/JSON tasks over `llama-server` (`L4`, `-ngl 99`, `ctx=8192 q8_0`, `serial_queue=True`). Adding **`--reasoning-budget 0` + `--disable-thinking`** eliminated 21/21 Editor 1,024-token truncations, lifted **`Base Pass` from `0–1/5` to `3/5 (60.0%)`** (`arith_704` & `ledger_reconcile` PASS!), cut `self_26b` wall time from `919.9s -> 293.7s` (`3.1×`), sustained **`68.3%–81.8%` Executor KV-cache hits**, and triggered real auto-generated skills (`sum_skill`, `dedup_and_count`, `calculate_math`). Harness² `Final Pass` was `2/4` (`Δ -1` due to `python_dedup` regression and `context/harness/` prefix skips in `12B` proposals).

---

## Quick Start

> **Important 8GB VRAM Flag:** Always pass **`-ub 64`** (stock `-ub 512` wastes ~533 MiB compute buffer and OOMs on 8GB laptop GPUs).

### `llama.cpp` — Primary Hero (`6.68 GiB`, Tool Call `8/8`, Direct/Instant Mode)

```bash
# Verified safe 8GB desktop flags (Dell G15 RTX 4060 Laptop / 554 MiB OS baseline)
llama-server \
  -m Gemma-4-26B-A4B-Uncensored-8GB-ZBR-Q2_0.gguf \
  -ngl 99 \
  --flash-attn on \
  -ub 64 \
  -c 4096 \
  -ctk q4_0 -ctv q4_0 \
  --jinja \
  --reasoning-budget 0
```

> **Optional Ultra-Compact 16K Chat/RP Sub-Variant (No Tool Calling):** For `16K q8_0` desktop residency on 8GB VRAM (`7,468 MiB` L4, `125.2 tok/s`, `<|tool_call>` `1/8`), swap `-m` to `Gemma-4-26B-A4B-Uncensored-8GB-Strict-Q2_0.gguf` with `-ub 64 -c 16384 -ctk q8_0 -ctv q8_0 --reasoning-budget 0`.

### Ollama (`v0.40.22+` — Verified `6,854 MiB` Peak on RTX 4060 8GB)

```bash
cat <<'EOF' > Modelfile
FROM ./Gemma-4-26B-A4B-Uncensored-8GB-ZBR-Q2_0.gguf
PARAMETER num_ctx 8192
EOF
ollama create gemma4-26b-8gb-zbr -f Modelfile
ollama run gemma4-26b-8gb-zbr
```

> **Disable Thinking in Ollama (Recommended for `2.27 bpw` `26B-A4B`):**
> Non-Thinking Instant mode is the recommended default (`104–113 tok/s`, `8/8` `<|tool_call>`, `9/10` direct closure). In Ollama:
> - **Interactive CLI (`ollama run`):** run **`/set nothink`** at the start of the session.
> - **API (`/api/chat` / `/api/generate`):** pass **`"think": false`** in the JSON request body.

### LM Studio

Load `Gemma-4-26B-A4B-Uncensored-8GB-ZBR-Q2_0.gguf` with:
- GPU Offload: **Max / All layers** (`-ngl 99`)
- Flash Attention: **ON**
- KV Cache Quantization (`K` / `V`): **`Q4_0`**
- Context Length: **`4096`** (up to **`8192`** on headless/low-OS-VRAM systems; use `6.17 GiB Strict` for `16384` chat/RP without tool calls)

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
- **Gemma-4-26B-A4B Asymmetric `704 -> 768` Zero-Padding Prior Art:** `bogdan-radulescu/gemma-4-26B-A4B-it-asym-GGUF` (`9.60 GB` SSD-streaming build using zero-padded `704 -> 768` `Q2_K` on `down_exps`; ours avoids padding to fit `< 6.7 GiB` 8GB VRAM resident).
- **Gemma 4 Post-Norm Abliteration & Thinking-Tax Analysis:** Trifero Lab (*Narrower Cut*, Nov 2026) and Abliterlitics / Nathan Sapwell (12-model Gemma-4-12B ablation survey).
- **Null-Space / Control-Token Protected Projection:** AlphaEdit (Fang et al., ICLR 2025), Grimulkan (*Norm-Preserving Biprojected Abliteration*), Heretic (`p-e-w/heretic`), and `immiq` (`U_ctrl` control-token orthogonalization).
- **Post-Quantization GGUF Scale Calibration & Asymmetric Drift:** `michaelw9999/advanced-gguf-quantizer` (Refined Scale Fit / RSF), `u/ZenZombie117` (`xyntetik-runner`), `nagisanzeninz` (`shq-opkl`), GPTAQ (Li et al., ICML 2025), OmniQuant (Shao et al., ICLR 2024), and ISTA-DASLab (`GSQ` / `RCO`).

Our specific contributions are: (1) applying a signed-`d` 4-level `imatrix` ALS `Q2_0` encoder (`+0 Byte` in-place) to Gemma-4-26B-A4B's `ne[0]=704` `ffn_down_exps` (with gradient-free Ridge / $2K \times 2K$ NNLS scale refitting provided as an opt-in research tool in the repo, disabled for the released weights per our Run 3 ablation), (2) Tikhonov-regularized oblique similarity projection for Gemma 4 post-RMSNorm branches, and (3) packaging a standard, unmodified-runtime `< 6.75 GiB` `Gemma-4-26B-A4B` GGUF targeting 8GB VRAM residency.

## License & Responsible Use

Weights are derived from `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` and remain subject to the [Gemma License](https://ai.google.dev/gemma/terms). Provided for research, security defense/CTF education, creative writing, and local inference experimentation. Users are responsible for complying with applicable laws and the Gemma Terms of Use.
