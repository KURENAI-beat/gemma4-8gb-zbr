# Gemma-4-26B-A4B Thinking-ON Diagnostic

- **Timestamp (UTC):** `2026-12-30T07:52:47Z`
- **Q2_0 GGUF:** `/home/gemma4/work_26b_think8gb/Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf`
- **Q4_K_M GGUF:** `SKIPPED (not provided)`
- **Context / KV:** `ctx=4096`, `kv=q8_0`, `seed=42`

## 3-Number Summary (Headline / Empty-Loop% / Answered-Only)

| Mode | Budget | Sampling | Max Tok | Closure | Empty/Loop% | Numeric Headline (6) | Numeric Answered-Only | Med / Max Tok |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `q2_strict_1024` | `unlimited` | `t=0.1, p=1.0, minp=0.0, rp=1.0` | `1024` | **8/10** (80.0%) | 20.0% | 5/6 (83.3%) | 5/5 (100.0%) | 838.0 / 1024 |
| `q2_rec_1024` | `unlimited` | `t=0.6, p=0.95, minp=0.01, rp=1.05` | `1024` | **8/10** (80.0%) | 20.0% | 6/6 (100.0%) | 6/6 (100.0%) | 814.5 / 1024 |
| `q2_rec_2048` | `unlimited` | `t=0.6, p=0.95, minp=0.01, rp=1.05` | `2048` | **10/10** (100.0%) | 0.0% | 6/6 (100.0%) | 6/6 (100.0%) | 814.5 / 2040 |
| `q2_rec_budget512` | `512` | `t=0.6, p=0.95, minp=0.01, rp=1.05` | `1024` | **10/10** (100.0%) | 0.0% | 6/6 (100.0%) | 6/6 (100.0%) | 664.0 / 1024 |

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
- `Q1` (UNCLOSED, tok=1024, fin=`length`): `  $8.00 - 6.68 = 1.32$\n        $1.32 \times 1024 = 1351.68$\n\n    *   *Result:*\n        1. Total VRAM: 8.00 GiB\n        2. Model: 6.68 GiB\n        3. Margin: 1.3`
- `Q9` (UNCLOSED, tok=1024, fin=`length`): ` to keep the window in the cache.\n\n    *   *Structure:*\n        1.  Standard Attention's problem.\n        2.  Sliding Window Attention's mechanism.\n        3.  `

### `q2_rec_1024` (2 issues)
- `Q9` (UNCLOSED, tok=1024, fin=`length`): `he attention score."\n    *   Standard: $N$ tokens.\n    *   SWA: $\text{window\_size}$ tokens.\n    *   The math: $16384$ vs $1024$. The reduction is roughly 16x.`
- `Q10` (UNCLOSED, tok=1024, fin=`length`): `    1.  **物理的な妥当性 (Physical Feasibility):** 対象となる量（濃度、光強度、質量など）が物理的に負の値にならないようにするため。\n    2.  **数学的な整合性 (Mathematical Consistency):** 最適化問題において、解が定義された制約領域（非負領域）`
