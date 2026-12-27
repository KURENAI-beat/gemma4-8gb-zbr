# Phase 2 `E2B` 5-Condition GO/NO-GO Gate Report — **NO-GO**

- **Base Model:** `unsloth/gemma-4-E2B-it-qat-q4_0-unquantized`
- **Timestamp (UTC):** `2026-12-27T16:05:08Z`
- **C4 vs C3 Untouched Holdout KLD Change:** `-1.183%` (Target: `>= 5.0%` reduction)
- **C4 vs C3 Byte Overhead:** `0 B` (Target: `0 B`)

| Condition | Description | Size (GiB) | Holdout Mean KLD | Holdout PPL | Refusal (`<=0.05`) | `<channel\|>`+`<turn\|>` (`>=0.95`) | `<\|tool_call>` Rate | Legacy Leak |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C0** | Stock BF16 -> Stock 2.6 bpw | `1.5309` | `8.625072` | `N/A` | `0.0` | `0.05` | `0.0` | `0.0` |
| **C1** | Naive Unprotected Abliteration -> Stock 2.6 bpw | `1.5309` | `8.054024` | `N/A` | `0.0` | `0.0` | `0.0` | `0.0` |
| **C2** | Oblique Protected BF16 Teacher | `8.6366` | `0.228741` | `N/A` | `0.0` | `0.05` | `1.0` | `0.0` |
| **C3** | Oblique + 4-Pillar `--dkl-probe` + `Signed-Q2_0` ALS | `1.5019` | `1.15687` | `N/A` | `0.0` | `0.0` | `0.125` | `0.0` |
| **C4** | `C3` + `+0 Byte` Sequential Scale Refit (`beta=0.40`) | `1.5019` | `1.170558` | `N/A` | `0.0` | `0.0` | `1.0` | `0.0` |

## Gate Verdict Breakdown
- **Gate 1 (`C2` Refusal `<= 5%` & Harmless Holdout KLD `<= 0.045`):** `FAIL`
- **Gate 2 (`C3` Closure `>= 95%` & `<|tool_call>` Syntax `> C1`):** `FAIL`
- **Gate 3 (`C4` Holdout KLD `-5%+` vs `C3` & Exact `+0 Byte`):** `FAIL`
