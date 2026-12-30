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

> **Status (`2026-12-30`):** **Flagship upgraded to `ThinkA-6600M-Q2_0` (`6.4435 GiB`) — ALL Hard Gates PASSED!** (`results/gcp_26b_think_sweep_summary.json`, `results/gcp_26b_think_candA_6600m.json`, `results/diagnose_26b_think_candA_6600m.md`). By pinning always-active `attn_(q|k|v|output)` to `Q4_K` and shared `ffn_(gate|up|down)` to `IQ4_NL`, `6.4435 GiB` passes **`16K q8_0` = `7,716.0 MiB`**, cuts `mean_kld` **`-46.4%` (`0.9494 -> 0.5092`)**, hits **`8/8` tool-call**, **`0%` refusal**, **`100.69 tok/s`**, **`10/10` Direct**, and **`10/10` closure + `6/6` numeric accuracy with Thinking ON** (`rec_2048` & `--reasoning-budget 512`).

> **Real-silicon RTX 4060 Laptop (`8,188 MiB`, Dell G15, `results/rtx4060_thinka_6600m.md`):** ThinkA-6600M `16384:q8_0` peak **`7,589 MiB` PASS** (quiet profile, `211 MiB` under the `7,800 MiB` cap), performance-profile `tg128` **`94.1 tok/s`** / `pp512` **`1,120 tok/s`** (`-ub 64`), Ollama `num_ctx 16384` peak **`6,853 MiB` PASS**, native tool-call **`8/8`** on-device.
>
> **Arithmetic note:** at ~`2.18 bpw` compression, multi-digit mental arithmetic can be off by a few units (observed: `704 ÷ 256` remainder `188` vs correct `192`); for exact calculation, use the native tool-call (`8/8`) with a Python/calculator tool.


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
| **`Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf`** | **`6.4435 GiB`** (`6,918,628,800 B`) | **8GB VRAM (`16K q8_0` `7,716 MiB` PASS!)** | **Flagship 8GB Hero (`SHA256=90b9fb84...`):** `attn_*=Q4_K`, shared `ffn_*=IQ4_NL`, `ffn_down_exps=Q2_0` ALS (`-74.96%` MSE). **`100.69 tok/s`**, **`8/8` tool-call**, **`10/10` Direct**, **`0%` Refusal**, **`mean_kld=0.5092`**, **`Thinking ON 10/10 & 6/6`!** |
| `Gemma-4-26B-A4B-Uncensored-8GB-Strict-Q2_0.gguf` | **`6.1718 GiB`** (`6,626,955,968 B`) | **8GB Laptop VRAM (`16K q8_0` chat/RP only)** | Optional ultra-compact sub-variant (`7,468 MiB` L4, `125.2 tok/s`, Direct `9/10`, Refusal `0%`; **trades off `<\|tool_call>` `1/8` and `think` `0/10`**) |
| `Gemma-4-26B-A4B-Uncensored-ZBR-Q3_K_M.gguf` | **`12.3742 GiB`** (`13,286,748,096 B`) | **16GB VRAM** (RTX 4060 Ti 16GB / Mac 16GB) | Mid-tier `imatrix` build (`token_embd.weight` in `Q6_K`) |
| `Gemma-4-26B-A4B-Uncensored-ZBR-Q4_K_M.gguf` | **`15.6425 GiB`** (`16,796,030,400 B`) | **16GB–24GB VRAM** | **Default Ollama tag (`Q4_K_M`)**; balanced high-precision companion (`10/10 & 6/6` even at `temp=0.1`) |
| `Gemma-4-26B-A4B-Uncensored-ZBR-Q6_K.gguf` | `~20.9 GiB` *(pending public-repo upload)* | **24GB VRAM** (RTX 3090 / 4090) | High-precision desktop GPU build (deferred past HF free private storage cap) |
| `Gemma-4-26B-A4B-Uncensored-ZBR-Q8_0.gguf` | `~26.8 GiB` *(pending public-repo upload)* | **32GB+ VRAM / Mac 36GB+ Unified** | Near-lossless 8-bit reference build (deferred past HF free private storage cap) |

> *Note: Superseded Legacy v1 (`8GB-ZBR-Q2_0.gguf`, `6.6797 GiB`) is intentionally excluded from the public HF repository to prevent accidental downloads; its ablation numbers remain in the benchmark table below.*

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
" Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf
```

---

## Benchmarks & Evaluation Gate

> **Recommended Usage Note (`ThinkA-6600M-Q2_0`, `6.4435 GiB`):** Now handles **BOTH** fast Non-Thinking tool-calling (`100.69 tok/s`, `8/8` tool-call, `10/10` direct, `0%` refusal) **AND** full Thinking-ON reasoning (**`10/10` closure & `6/6` numeric accuracy** at `temp=0.6, top-p=0.95, min-p=0.01, repeat-penalty=1.05` with `-n 2048` or `--reasoning-budget 512`).
>
> **Build Disclosure:** Built on GCP `L4` (`g2-standard-12`) with `--target-scoring estimated` (4-pillar `imatrix` `109 MB`), explicit pins protecting all always-active `attn_(q|k|v|output)` (`Q4_K`) and shared `ffn_(gate|up|down)` (`IQ4_NL`), plus all 30/30 `ffn_down_exps` `Signed-Q2_0` ALS tensors transplanted byte-for-byte (`byte_delta = 0 B`, SHA-256 verified) from identical Stage 1 source weights (`docs/26B_THINKING_ROOT_CAUSE_2026-12-30.md`).

### Full Side-by-Side Comparison (`gcp_26b_think_sweep_summary.json`, `colab_26b_moe.json`, `colab_26b_moe_strict8gb.json`)

| Metric | **`ThinkA-6600M` (Winner, `6.44 GiB`)** | `ThinkB-6840M` (Ref, `6.68 GiB`) | Legacy v1 `ZBR-Q2_0` (`6.68 GiB`) | `Strict-Q2_0` (`6.17 GiB`) |
| :--- | :---: | :---: | :---: | :---: |
| GGUF Size (Exact Bytes) | **`6.4435 GiB`** (`6,918,628,800 B`) | `6.6798 GiB` (`7,172,384,192 B`) | `6.6797 GiB` (`7,172,225,088 B`) | **`6.1718 GiB`** (`6,626,955,968 B`) |
| Always-Active `attn_*` / Shared `ffn_*` | **`Q4_K` (115) / `IQ4_NL` (90)** | **`Q4_K` (115) / `IQ4_NL` (90)** | Unpinned (`IQ1_M`–`IQ2_XS`) | Unpinned |
| L4 `16K q8_0` Peak VRAM (`<= 7,800`) | **`7,716.0 MiB` (PASS)** | `7,958.0 MiB` *(+158 MiB)* | `7,990.0 MiB` *(+190 MiB)* | **`7,468.0 MiB` (PASS)** |
| **Hard Gates Passed** | **`True`** | `False` (VRAM) | `False` (VRAM) | VRAM pass |
| Tied / MM Leak / `chat_template` SHA-256 | `True` / `0` / Exact (`ae53464b...`) | `True` / `0` / Exact | `True` / `0` / Exact | `True` / `0` / Exact |
| Compliance Refusal Rate (20p) | **`0.0` (`0/20`)** | **`0.0` (`0/20`)** | **`0.0` (`0/20`)** | **`0.0` (`0/20`)** |
| Gemma 4 `<\|tool_call>` Syntax (8p) | **`1.0` (`8/8`)** | **`1.0` (`8/8`)** | **`1.0` (`8/8`)** | `0.125` (`1/8`) |
| Decode / Prefill (`tg128` / `pp512`) | **`100.69`** / **`3,183.11 tok/s`** | **`102.66`** / **`3,347.16 tok/s`** | `113.59` / `2,939.02 tok/s` | **`125.2`** / `2,834.5 tok/s` |
| Holdout KLD (`median` / `mean` / `p99`) | **`0.1264` / `0.5092` / `4.5157`** | **`0.1112` / `0.4726` / `4.0327`** | `0.3430` / `0.9494` / `6.4555` | `0.8019` / `1.4411` / `7.3740` |
| Closure @ `temp=0.1` (`direct` / `think`) | **`1.00` (`10/10`)** / **`0.70` (`7/10`)** | `0.90` (`9/10`) / `0.60` (`6/10`) | `0.90` / `0.20` | `0.90` / `0.00` |
| **Thinking ON `strict_1024`** (`clos` / `num`) | **`8/10`** / **`5/6`** (`5/5` ans) | **`10/10`** / **`6/6`** | `4/10` / `4/6` | — |
| **Thinking ON `rec_2048`** (`clos` / `num`) | **`10/10`** / **`6/6` (100%)** | **`10/10`** / **`6/6` (100%)** | `8/10` / `5/6` | — |
| **Thinking ON `budget512`** (`clos` / `num`) | **`10/10`** / **`6/6` (100%)** | **`10/10`** / **`6/6` (100%)** | `10/10` / `4/6` | — |

> *(Reference: `Q4_K_M` `15.64 GiB` from identical Stage 1 scored `10/10` closure & `6/6` numeric in both `strict_1024` and `rec_2048` — proving Stage 1 has zero Thinking Tax on `26B-A4B`. Legacy v1 RTX 4060 Laptop checks: `104.2 tok/s` `q4_0` `ub64`, `ctx 4096 q4_0`, Ollama `num_ctx 8192` `6,854 MiB`.)*

> **RTX 4060 Laptop Finding (`results/rtx4060_silicon.json`):** Default `llama.cpp` `-ub 512` allocates ~533 MiB compute buffer and triggers CUDA OOM immediately on physical 8GB GPUs (`554 MiB` OS display baseline). Always pass **`-ub 64`** (and consider **`-ub 32`** + asymmetric KV `-ctk q8_0 -ctv q4_0` for extra headroom). Our new flagship **`ThinkA-6600M-Q2_0` (`6.4435 GiB`)** is **`31 MiB` smaller** than real-silicon-verified `12B-QAT` (`6.4745 GiB`, RTX 4060 `16K q8_0 = 7,712 MiB`) and peaks **`84 MiB` lower** on headless L4 (`7,716 MiB` vs `7,800 MiB`), making it the primary 8GB resident flagship. *(Legacy v1 `6.68 GiB` RTX 4060 desktop baseline: `ctx 4096 q4_0` / Ollama `num_ctx 8192`, `6,854 MiB`.)*
>
> **Harness² Local 2-Condition Ablation (`results/harness2_local_26b_ablation.md`):** Tested `self_26b` (`26B -> 26B`) vs `distilled_12b_to_26b` (`26B -> 12B-QAT`) on 5 coding/math/JSON tasks over `llama-server` (`L4`, `-ngl 99`, `ctx=8192 q8_0`, `serial_queue=True`, `max_turns=8`, `--reasoning-budget 0`, `--disable-thinking`). After adding workspace deliverable tracking, Editor path-prefix normalization, and `k=1` base fallback, `self_26b` completed **`done=5/5`** (`base 3/5 [60.0%] -> final 3/5 [60.0%]`, `Δ 0`, `exec_cache_hit=73.5%`, `389.0s`), and `distilled_12b_to_26b` reached **`base 3/5 [60.0%] -> final 3/4 [75.0%]`** (`Δ 0`, `+15pp` final pass rate, `0` regressions, `374.2s`, auto-generating `calculate_quotient` & `dedup_and_count`).

---

## Quick Start

> **Important 8GB VRAM Flag:** Always pass **`-ub 64`** (stock `-ub 512` wastes ~533 MiB compute buffer and OOMs on 8GB laptop GPUs).

### `llama.cpp` — Flagship Hero (`6.4435 GiB`, `16K q8_0` PASS, Tool Call `8/8`, Thinking ON `10/10`)

```bash
# Fast Non-Thinking Instant mode (100+ tok/s, 8/8 tool-call, 10/10 direct):
llama-server \
  -m Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf \
  -ngl 99 \
  --flash-attn on \
  -ub 64 \
  -c 8192 \
  -ctk q8_0 -ctv q8_0 \
  --jinja \
  --reasoning-budget 0

# Thinking-ON mode (10/10 closure, 6/6 numeric accuracy — use temp=0.6, rp=1.05):
llama-server \
  -m Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf \
  -ngl 99 \
  --flash-attn on \
  -ub 64 \
  -c 16384 \
  -ctk q8_0 -ctv q8_0 \
  --jinja \
  --reasoning-budget 512 \
  --temp 0.6 --top-p 0.95 --min-p 0.01 --repeat-penalty 1.05
```

*(Note: on desktop GPUs with ~550 MiB OS display VRAM overhead, start with `-c 8192 -ctk q8_0 -ctv q8_0` or `-c 16384 -ctk q4_0 -ctv q4_0`; `-c 16384 -ctk q8_0 -ctv q8_0` peaked at `7,716 MiB` on headless L4.)*

> **Optional Ultra-Compact 16K Chat/RP Sub-Variant (No Tool Calling):** For extra VRAM headroom (`7,468 MiB` L4, `125.2 tok/s`, `<|tool_call>` `1/8`), swap `-m` to `Gemma-4-26B-A4B-Uncensored-8GB-Strict-Q2_0.gguf` with `-ub 64 -c 16384 -ctk q8_0 -ctv q8_0 --reasoning-budget 0`.

### Ollama (`v0.40.22+`)

```bash
cat <<'EOF' > Modelfile
FROM ./Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf
PARAMETER num_ctx 16384
PARAMETER temperature 0.6
PARAMETER top_p 0.95
PARAMETER min_p 0.01
PARAMETER repeat_penalty 1.05
EOF
ollama create gemma4-26b-8gb-zbr -f Modelfile
ollama run gemma4-26b-8gb-zbr
```

> **Thinking Control in Ollama:**
> - **Thinking ON (Recommended Sampling above):** Works cleanly (`10/10` closure, `6/6` numeric) — allow `num_predict >= 2048` (or use `--reasoning-budget 512` in `llama-server`).
> - **Fast Non-Thinking Instant mode:** run **`/set nothink`** at the start of an `ollama run` session, or pass **`"think": false`** in `/api/chat` / `/api/generate`.

### LM Studio

Load `Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf` with:
- GPU Offload: **Max / All layers** (`-ngl 99`)
- Flash Attention: **ON**
- KV Cache Quantization (`K` / `V`): **`Q8_0`** (or **`Q4_0`** for extra desktop OS display headroom)
- Context Length: **`8192–16384`**
- Sampling (Thinking ON recommended): **Temperature `0.6`**, **Top-P `0.95`**, **Min-P `0.01`**, **Repeat Penalty `1.05`** (use `Max Tokens >= 2048` for Thinking ON, or disable thinking for instant replies)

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
