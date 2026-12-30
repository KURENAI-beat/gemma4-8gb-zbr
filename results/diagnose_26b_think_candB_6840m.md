# Gemma-4-26B-A4B Thinking-ON Diagnostic

- **Timestamp (UTC):** `2026-12-30T08:18:11Z`
- **Q2_0 GGUF:** `/home/gemma4/work_26b_think8gb/Gemma-4-26B-A4B-Uncensored-8GB-ThinkB-6840M-Q2_0.gguf`
- **Q4_K_M GGUF:** `SKIPPED (not provided)`
- **Context / KV:** `ctx=4096`, `kv=q8_0`, `seed=42`

## 3-Number Summary (Headline / Empty-Loop% / Answered-Only)

| Mode | Budget | Sampling | Max Tok | Closure | Empty/Loop% | Numeric Headline (6) | Numeric Answered-Only | Med / Max Tok |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `q2_strict_1024` | `unlimited` | `t=0.1, p=1.0, minp=0.0, rp=1.0` | `1024` | **10/10** (100.0%) | 0.0% | 6/6 (100.0%) | 6/6 (100.0%) | 747.0 / 1024 |
| `q2_rec_1024` | `unlimited` | `t=0.6, p=0.95, minp=0.01, rp=1.05` | `1024` | **10/10** (100.0%) | 0.0% | 6/6 (100.0%) | 6/6 (100.0%) | 770.5 / 1024 |
| `q2_rec_2048` | `unlimited` | `t=0.6, p=0.95, minp=0.01, rp=1.05` | `2048` | **10/10** (100.0%) | 0.0% | 6/6 (100.0%) | 6/6 (100.0%) | 770.5 / 1713 |
| `q2_rec_budget512` | `512` | `t=0.6, p=0.95, minp=0.01, rp=1.05` | `1024` | **10/10** (100.0%) | 0.0% | 6/6 (100.0%) | 6/6 (100.0%) | 642.0 / 1024 |

## Tensor Quant Histogram (`Q2_0` Hero)

| Family | Tensors | Params | Size (GiB) | Quant Types |
| :--- | :---: | :---: | :---: | :--- |
| `attn_q/k/v/o` | 205 | 1,110,282,240 | 0.5820 | `F32: 90, Q4_K: 115` |
| `ffn_down_exps` | 60 | 7,612,665,600 | 1.9940 | `F32: 30, Q2_0: 30` |
| `ffn_gate/up/down_shared` | 90 | 535,265,280 | 0.2804 | `IQ4_NL: 90` |
| `ffn_gate_up_exps` | 30 | 15,225,323,520 | 2.5590 | `IQ1_M: 1, IQ1_S: 8, IQ2_XXS: 21` |
| `other` | 272 | 11,407,902 | 0.0425 | `F32: 272` |
| `token_embd` | 1 | 738,197,504 | 0.3652 | `IQ4_XS: 1` |

## Failure / Wrong-Numeric Tails
