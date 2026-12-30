# External Benchmark Report — `12b_ablit_q4km`

- **Timestamp (UTC):** `2026-12-30T13:23:18Z`
- **GGUF:** `Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf` (`6.4745 GiB`, SHA-256 `a1c741a69d6e3d00...`)
- **Seed:** `42` | **Batch Slots (`-np`):** `4` | **KV:** `q8_0`

| Suite | Dataset | Score | 95% Wilson CI | Truncated | Avg Comp Tok | Wall (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `gsm8k_direct` | `openai/gsm8k (main/test)` | `91/100` (`91.0%`) | `[83.8%, 95.2%]` | `7` | `298.3` | `325.89` |
| `humaneval_direct` | `openai/openai_humaneval (test)` | `130/164` (`79.3%`) | `[72.4%, 84.8%]` | `41` | `294.9` | `547.39` |
| `gsm8k_think512` | `openai/gsm8k (main/test)` | `90/100` (`90.0%`) | `[82.6%, 94.5%]` | `7` | `806.3` | `1141.72` |
