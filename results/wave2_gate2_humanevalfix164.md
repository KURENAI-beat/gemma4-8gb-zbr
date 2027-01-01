# Harness² 8GB Single-GPU Official MBPP Evaluation (`pilot_10_40`)

- **VRAM Mode:** `single_8gb_sequential_swap` (Server swaps: `58`, Overall GPU Peak: **`7558.0 MiB`**, Process Peak: **`7187.0 MiB`**)
- **Train Split (`official train 601..974`):** `N=10` (`base 9/10 -> final 9/10`, `2613.11s`)
- **Unseen Eval Split (`official eval`):** `N=154` (`seed=42`)

## Unseen Split Results (100% Blind to `verify.py`)

| Condition | Pass / N | Accuracy | 95% Wilson CI | Prompt / Comp Tok | Wall (s) | p50 / p95 (s) | s/Pass | HTTP500 / Guard | GPU Peak (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | **`115/154`** | **`74.7%`** | `[67.3%, 80.9%]` | `1,031,189 / 163,226` | `2468.77` | `12.647 / 29.121` | `21.47` | `111 / 0` | `7555.0` |
| `simple_retry` | **`131/154`** | **`85.1%`** | `[78.6%, 89.8%]` | `1,965,764 / 303,436` | `4718.28` | `0 / 0` | `0` | `0 / 0` | `7558.0` |
| `compact_hand` | **`141/154`** | **`91.6%`** | `[86.1%, 95.0%]` | `829,741 / 104,315` | `1471.22` | `7.281 / 25.817` | `10.43` | `72 / 6` | `7521.0` |
| `harness2_frozen` | **`128/154`** | **`83.1%`** | `[76.4%, 88.2%]` | `1,287,356 / 164,364` | `2465.77` | `12.382 / 30.557` | `19.26` | `78 / 13` | `7521.0` |
| `simple_retry_equal_time` | **`120/154`** | **`77.9%`** | `[70.7%, 83.8%]` | `1,801,359 / 264,142` | `4002.17` | `21.84 / 39.112` | `33.35` | `159 / 0` | `7521.0` |

## Paired Task Transitions (`fail -> pass` Rescued vs `pass -> fail` Regressed)

| Comparison | Net Δ Tasks (Δ pp) | Rescued (`fail->pass`) | Regressed (`pass->fail`) | McNemar `p` | Rescued Task IDs (30s Demo Candidates) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `compact_hand` vs `base` | **`+26` (`+16.9 pp`)** | `28` | `2` | `1e-06` | `python_1, python_109, python_11, python_111, python_113, python_115, python_116, python_124` |
| `harness2_frozen` vs `base` | **`+13` (`+8.4 pp`)** | `19` | `6` | `0.014633` | `python_1, python_109, python_111, python_124, python_125, python_129, python_132, python_138` |
| `simple_retry` vs `base` | **`+16` (`+10.4 pp`)** | `17` | `1` | `0.000145` | `python_1, python_109, python_115, python_124, python_129, python_138, python_161, python_162` |
| `simple_retry_equal_time` vs `base` | **`+5` (`+3.2 pp`)** | `6` | `1` | `0.125` | `python_124, python_24, python_47, python_51, python_64, python_84` |
| `compact_hand` vs `simple_retry` | **`+10` (`+6.5 pp`)** | `12` | `2` | `0.012939` | `python_11, python_111, python_113, python_116, python_141, python_19, python_56, python_68` |
| `harness2_frozen` vs `simple_retry` | **`-3` (`-1.9 pp`)** | `7` | `10` | `0.629059` | `python_111, python_125, python_132, python_68, python_76, python_77, python_81` |
| `compact_hand` vs `simple_retry_equal_time` | **`+21` (`+13.6 pp`)** | `23` | `2` | `1.9e-05` | `python_1, python_109, python_11, python_110, python_111, python_113, python_115, python_116` |
| `harness2_frozen` vs `simple_retry_equal_time` | **`+8` (`+5.2 pp`)** | `15` | `7` | `0.133801` | `python_1, python_109, python_111, python_125, python_129, python_132, python_138, python_161` |
| `harness2_frozen` vs `compact_hand` | **`-13` (`-8.4 pp`)** | `5` | `18` | `0.010622` | `python_125, python_132, python_17, python_22, python_76` |
