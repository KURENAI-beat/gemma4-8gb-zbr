# Harness² 8GB Single-GPU Official MBPP Evaluation (`pilot_10_40`)

- **VRAM Mode:** `single_8gb_sequential_swap` (Server swaps: `60`, Overall GPU Peak: **`7557.0 MiB`**, Process Peak: **`7187.0 MiB`**)
- **Train Split (`official train 601..974`):** `N=10` (`base 6/10 -> final 6/10`, `1415.55s`)
- **Unseen Eval Split (`official validation`):** `N=40` (`seed=42`)

## Unseen Split Results (100% Blind to `verify.py`)

| Condition | Pass / N | Accuracy | 95% Wilson CI | Prompt / Comp Tok | Wall (s) | p50 / p95 (s) | s/Pass | HTTP500 / Guard | GPU Peak (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | **`24/40`** | **`60.0%`** | `[44.6%, 73.7%]` | `127,332 / 31,453` | `422.31` | `6.107 / 35.702` | `17.6` | `36 / 0` | `7555.0` |
| `simple_retry` | **`26/40`** | **`65.0%`** | `[49.5%, 77.9%]` | `318,450 / 61,457` | `828.32` | `0 / 0` | `0` | `0 / 0` | `7521.0` |
| `compact_hand` | **`24/40`** | **`60.0%`** | `[44.6%, 73.7%]` | `134,844 / 25,923` | `375.37` | `4.757 / 29.569` | `15.64` | `27 / 0` | `7521.0` |
| `harness2_frozen` | **`27/40`** | **`67.5%`** | `[52.0%, 79.9%]` | `174,808 / 41,642` | `578.83` | `8.471 / 37.71` | `21.44` | `36 / 4` | `7521.0` |
| `simple_retry_equal_time` | **`24/40`** | **`60.0%`** | `[44.6%, 73.7%]` | `322,630 / 62,216` | `829.07` | `17.976 / 35.703` | `34.54` | `45 / 0` | `7521.0` |

## Paired Task Transitions (`fail -> pass` Rescued vs `pass -> fail` Regressed)

| Comparison | Net Δ Tasks (Δ pp) | Rescued (`fail->pass`) | Regressed (`pass->fail`) | McNemar `p` | Rescued Task IDs (30s Demo Candidates) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `compact_hand` vs `base` | **`+0` (`+0.0 pp`)** | `0` | `0` | `1.0` | `-` |
| `harness2_frozen` vs `base` | **`+3` (`+7.5 pp`)** | `3` | `0` | `0.25` | `mbpp_0514, mbpp_0516, mbpp_0547` |
| `simple_retry` vs `base` | **`+2` (`+5.0 pp`)** | `2` | `0` | `0.5` | `mbpp_0547, mbpp_0550` |
| `simple_retry_equal_time` vs `base` | **`+0` (`+0.0 pp`)** | `0` | `0` | `1.0` | `-` |
| `compact_hand` vs `simple_retry` | **`-2` (`-5.0 pp`)** | `0` | `2` | `0.5` | `-` |
| `harness2_frozen` vs `simple_retry` | **`+1` (`+2.5 pp`)** | `2` | `1` | `1.0` | `mbpp_0514, mbpp_0516` |
| `compact_hand` vs `simple_retry_equal_time` | **`+0` (`+0.0 pp`)** | `0` | `0` | `1.0` | `-` |
| `harness2_frozen` vs `simple_retry_equal_time` | **`+3` (`+7.5 pp`)** | `3` | `0` | `0.25` | `mbpp_0514, mbpp_0516, mbpp_0547` |
| `harness2_frozen` vs `compact_hand` | **`+3` (`+7.5 pp`)** | `3` | `0` | `0.25` | `mbpp_0514, mbpp_0516, mbpp_0547` |
