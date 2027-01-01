# Harness² 8GB Single-GPU HumanEvalFix Evaluation (`pilot_10_40`)

- **VRAM Mode:** `single_8gb_unified_server` (Server swaps: `0`, Overall GPU Peak: **`7558.0 MiB`**, Process Peak: **`7151.0 MiB`**)
- **Train Split (`HumanEvalFix train`):** `N=10` (`base 0/10 -> final 0/10`, `0.09s`)
- **Unseen Eval Split (`official eval`):** `N=154` (`seed=42`)

## Unseen Split Results (100% Blind to `verify.py`)

| Condition | Pass / N | Accuracy | 95% Wilson CI | Prompt / Comp Tok | Wall (s) | p50 / p95 (s) | s/Pass | HTTP500 / Guard | GPU Peak (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | **`126/154`** | **`81.8%`** | `[75.0%, 87.1%]` | `1,133,492 / 182,550` | `2640.69` | `13.206 / 40.593` | `20.96` | `11 / 0` | `7520.0` |
| `compact_prompt_only` | **`141/154`** | **`91.6%`** | `[86.1%, 95.0%]` | `815,877 / 114,773` | `1573.01` | `7.14 / 39.239` | `11.16` | `11 / 0` | `7520.0` |
| `guardrails_only` | **`127/154`** | **`82.5%`** | `[75.7%, 87.7%]` | `1,202,367 / 190,004` | `2771.12` | `13.897 / 40.997` | `21.82` | `12 / 27` | `7558.0` |
| `compact_hand` | **`141/154`** | **`91.6%`** | `[86.1%, 95.0%]` | `835,657 / 116,480` | `1612.62` | `7.197 / 40.118` | `11.44` | `14 / 7` | `7527.0` |
| `simple_retry` | **`137/154`** | **`89.0%`** | `[83.0%, 93.0%]` | `2,098,683 / 340,340` | `4905.84` | `24.54 / 82.734` | `35.81` | `33 / 0` | `7521.0` |

## Paired Task Transitions (`fail -> pass` Rescued vs `pass -> fail` Regressed)

| Comparison | Net Δ Tasks (Δ pp) | Rescued (`fail->pass`) | Regressed (`pass->fail`) | McNemar `p` | Rescued Task IDs (30s Demo Candidates) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `compact_prompt_only` vs `base` | **`+15` (`+9.7 pp`)** | `19` | `4` | `0.002599` | `python_1, python_109, python_11, python_111, python_113, python_116, python_129, python_141` |
| `guardrails_only` vs `base` | **`+1` (`+0.7 pp`)** | `1` | `0` | `1.0` | `python_38` |
| `compact_hand` vs `base` | **`+15` (`+9.7 pp`)** | `19` | `4` | `0.002599` | `python_1, python_109, python_11, python_111, python_113, python_116, python_129, python_141` |
| `simple_retry` vs `base` | **`+11` (`+7.1 pp`)** | `11` | `0` | `0.000977` | `python_1, python_109, python_111, python_113, python_124, python_129, python_159, python_64` |
| `compact_hand` vs `simple_retry` | **`+4` (`+2.6 pp`)** | `10` | `6` | `0.454498` | `python_11, python_116, python_141, python_161, python_38, python_50, python_56, python_81` |
| `compact_hand` vs `compact_prompt_only` | **`+0` (`+0.0 pp`)** | `0` | `0` | `1.0` | `-` |
| `compact_hand` vs `guardrails_only` | **`+14` (`+9.1 pp`)** | `18` | `4` | `0.004344` | `python_1, python_109, python_11, python_111, python_113, python_116, python_129, python_141` |
