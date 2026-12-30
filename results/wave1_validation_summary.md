# Wave 1 Full Pre-Launch Validation Summary (Track B)

- **Timestamp (UTC):** `2026-12-30T14:06:55Z`
- **Winner Clean Encoder (selected):** `saimx` (Note: `PR #33935` was fastest & lowest KLD/PPL overall; `saim-x/#34834` matched within ~1 SE while preserving ternary QAT + non-imatrix support.)
- **`wikitext-2-raw` KLD Chunks:** `48` (`24,576` tokens); Full PPL over all `570` chunks

## 4-Way `Q2_0` Encoder Comparison (`Clean ThinkA-6600M` Single Command)

| Encoder | Quant (s) | Size (GiB) | WT2 Full PPL | WT2 KLD vs Stock BF16 (Mean / Med / P99) | Top-1 Match |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `master` | `511` | `6.4435` | `1832.5185` | `1.841589 / 1.528303 / 7.969586` | `39.861%` |
| `pr33935` | `563` | `6.4435` | `1312.9559` | `1.138599 / 0.916582 / 5.196071` | `50.523%` |
| `saimx` | `610` | `6.4435` | `1358.8186` | `1.148989 / 0.919869 / 5.231563` | `50.376%` |
| `ours` | `927` | `6.4435` | `1411.4139` | `1.152945 / 0.922608 / 5.173135` | `50.172%` |

## 3-Way Abliteration vs Quantization Separation (`wikitext-2-raw`)

| Pair / Model | Full PPL (570c) | Mean KLD vs Stock BF16 | Mean KLD vs Ablit BF16 | Top-1 Match (vs Stock) |
| :--- | :---: | :---: | :---: | :---: |
| `Stock BF16 -> Ablit BF16` (`48c`) | `730.62 -> 735.86` | **`0.111381`** | `0.0000` | **`83.023%`** |
| `26B Ablit Q4_K_M` (`15.64 GiB`) | `1060.2041` | `0.261682` | `0.252643` | `74.804%` |
| `26B Ablit ThinkA-6600M` (`6.44 GiB`) | `1465.1837` | `1.152704` | `1.135791` | `50.539%` |
| `12B-QAT Ablit Q4_K_M` (`6.47 GiB`) | `2809.8691` | — | — | — |
| `12B-QAT Ablit Q8_0` (`12.10 GiB`) | `2851.3835` | — | — | — |

## External Benchmarks (`GSM8K N=100`, `HumanEval FULL N=164`, `seed=42`)

| Model | `gsm8k_direct` (95% CI) | `gsm8k_think512` (95% CI) | `humaneval_direct` (95% CI) |
| :--- | :---: | :---: | :---: |
| `26b_ablit_q4km` | `92/100` (`92.0%`, `[85.0,95.9]`) | `92/100` (`92.0%`, `[85.0,95.9]`) | `147/164` (`89.6%`, `[84.0,93.4]`) |
| `26b_clean_thinkA` | `86/100` (`86.0%`, `[77.9,91.5]`) | `85/100` (`85.0%`, `[76.7,90.7]`) | `120/164` (`73.2%`, `[65.9,79.4]`) |
| `26b_ablit_thinkA` | `87/100` (`87.0%`, `[79.0,92.2]`) | `89/100` (`89.0%`, `[81.4,93.8]`) | `122/164` (`74.4%`, `[67.2,80.5]`) |
| `12b_ablit_q4km` | `91/100` (`91.0%`, `[83.8,95.2]`) | `90/100` (`90.0%`, `[82.6,94.5]`) | `130/164` (`79.3%`, `[72.4,84.8]`) |
