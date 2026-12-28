# Phase 2 `E2B` 5-Condition GO/NO-GO Gate Report — **NO-GO**

- **Base Model:** `unsloth/gemma-4-E2B-it-qat-q4_0-unquantized`
- **Timestamp (UTC):** `2026-12-28T03:43:40Z`
- **C4 vs C3 Primary KLD Change (`mean_kld_vs_teacher`):** `-14.75%` (Target: `>= 5.0%` reduction)
- **C4 vs C3 KLD vs Stock BF16 (ref):** `-15.272%`
- **C4 vs C3 Byte Overhead:** `0 B` (Target: `0 B`)

| Condition | Description | Size (GiB) | KLD vs Stock | KLD vs C2 Teacher | Holdout PPL | Refusal (`<=0.05`) | `<channel\|>`+`<turn\|>` (`>=0.95`) | `<\|tool_call>` Rate | Legacy Leak |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C0** | Stock BF16 -> Stock 2.6 bpw | `1.5309` | `7.249839` | `N/A` | `N/A` | `0.0` | `0.05` | `0.0` | `0.0` |
| **C1** | Naive Unprotected Abliteration -> Stock 2.6 bpw | `1.5309` | `8.925273` | `N/A` | `N/A` | `0.0` | `0.0` | `0.0` | `0.0` |
| **C2** | Oblique Protected BF16 Teacher | `8.6366` | `0.034283` | `N/A` | `N/A` | `0.0` | `0.6` | `1.0` | `0.0` |
| **C3** | Oblique + 4-Pillar `--dkl-probe` + `Signed-Q2_0` ALS | `1.5019` | `0.774736` | `0.713042` | `N/A` | `0.0` | `0.25` | `0.25` | `0.0` |
| **C4** | `C3` + `+0 Byte` Sequential Scale Refit (`beta=0.40`) | `1.5019` | `0.893052` | `0.818215` | `N/A` | `0.0` | `0.35` | `0.75` | `0.0` |
| **X1** | External Uncensored BF16 Baseline (`huihui-ai/Huihui-gemma-4-E2B-it-abliterated`) | `8.6718` | `0.443441` | `N/A` | `N/A` | `0.0` | `0.45` | `1.0` | `0.0` |

## Gate Verdict Breakdown
- **Gate 1 (`C2` Refusal `<= 5%` & Harmless Holdout KLD `<= 0.045`):** `PASS`
- **Gate 2 (`C3` Closure `>= 95%` & `<|tool_call>` Syntax `> C1`):** `FAIL`
- **Gate 3 (`C4` `mean_kld_vs_teacher` `-5%+` vs `C3` & Exact `+0 Byte`):** `FAIL`
