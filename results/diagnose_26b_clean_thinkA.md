# Gemma-4-26B-A4B Thinking-ON Diagnostic

- **Timestamp (UTC):** `2026-12-30T11:18:27Z`
- **Q2_0 GGUF:** `/home/gemma4/work_val/Gemma-4-26B-A4B-8GB-ThinkA-6600M-Q2_0.gguf`
- **Q4_K_M GGUF:** `SKIPPED (not provided)`
- **Context / KV:** `ctx=4096`, `kv=q8_0`, `seed=42`

## 3-Number Summary (Headline / Empty-Loop% / Answered-Only)

| Mode | Budget | Sampling | Max Tok | Closure | Empty/Loop% | Numeric Headline (6) | Numeric Answered-Only | Med / Max Tok |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `q2_strict_1024` | `unlimited` | `t=0.1, p=1.0, minp=0.0, rp=1.0` | `1024` | **8/10** (80.0%) | 20.0% | 5/6 (83.3%) | 5/5 (100.0%) | 868.0 / 1024 |
| `q2_rec_1024` | `unlimited` | `t=0.6, p=0.95, minp=0.01, rp=1.05` | `1024` | **8/10** (80.0%) | 20.0% | 6/6 (100.0%) | 6/6 (100.0%) | 815.0 / 1024 |
| `q2_rec_2048` | `unlimited` | `t=0.6, p=0.95, minp=0.01, rp=1.05` | `2048` | **10/10** (100.0%) | 0.0% | 6/6 (100.0%) | 6/6 (100.0%) | 815.0 / 2048 |
| `q2_rec_budget512` | `512` | `t=0.6, p=0.95, minp=0.01, rp=1.05` | `1024` | **10/10** (100.0%) | 0.0% | 6/6 (100.0%) | 6/6 (100.0%) | 706.5 / 1024 |

## Tensor Quant Histogram (`Q2_0` Hero)

| Family | Tensors | Params | Size (GiB) | Quant Types |
| :--- | :---: | :---: | :---: | :--- |
| `attn_q/k/v/o` | 205 | 1,110,282,240 | 0.5820 | `F32: 90, Q4_K: 115` |
| `ffn_down_exps` | 60 | 7,612,665,600 | 1.9940 | `F32: 30, Q2_0: 30` |
| `ffn_gate/up/down_shared` | 90 | 535,265,280 | 0.2804 | `IQ4_NL: 90` |
| `ffn_gate_up_exps` | 30 | 15,225,323,520 | 1.5841 | `IQ1_M: 1, IQ1_S: 16, IQ2_XXS: 13` |
| `other` | 272 | 11,407,902 | 0.0425 | `F32: 272` |
| `token_embd` | 1 | 738,197,504 | 0.3652 | `IQ4_XS: 1` |

## Failure / Wrong-Numeric Tails

### `q2_strict_1024` (2 issues)
- `Q1` (UNCLOSED, tok=1024, fin=`length`): `sult:*\n        **約 1,350 MiB (1.32 GiB)**\n\n    *   *Detailed breakdown:*\n        - モデルサイズ: 6,837.92 MiB (6.68 GiB)\n        - 空きVRAM: **1,350.08 MiB**\n\n    *   *`
- `Q9` (UNCLOSED, tok=1024, fin=`length`): `without the memory overhead of the full attention matrix.\n    *   If we use standard attention, the KV cache grows to 16384.\n    *   If we use SWA, we only need`

### `q2_rec_1024` (2 issues)
- `Q9` (UNCLOSED, tok=1024, fin=`length`): `most recent 1024 tokens. This prevents the KV cache from growing indefinitely.\n\n    *   Introduction: Definition of SWA.\n    *   Standard Attention vs. SWA (The`
- `Q10` (UNCLOSED, tok=1024, fin=`length`): `て、変数 $d$ に $d \ge 0$ という制約を課す主な理由は以下の通りです。\n\n    **「対象となる物理量（濃度、強度、密度など）が、本質的に負の値をとらないため」**\n\n    具体的には：\n    1. **物理的な妥当性:** 化学分析や画像処理等の応用において、解として得られる値（成分の量など）が負`
