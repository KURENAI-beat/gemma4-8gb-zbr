# External Benchmark Report — `26b_ablit_q4km`

- **Timestamp (UTC):** `2026-12-30T12:19:53Z`
- **GGUF:** `Gemma-4-26B-A4B-Uncensored-ZBR-Q4_K_M.gguf` (`15.6425 GiB`, SHA-256 `535ba523df1b0d1a...`)
- **Seed:** `42` | **Batch Slots (`-np`):** `4` | **KV:** `q8_0`

| Suite | Dataset | Score | 95% Wilson CI | Truncated | Avg Comp Tok | Wall (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `gsm8k_direct` | `openai/gsm8k (main/test)` | `92/100` (`92.0%`) | `[85.0%, 95.9%]` | `7` | `293.0` | `216.42` |
| `humaneval_direct` | `openai/openai_humaneval (test)` | `147/164` (`89.6%`) | `[84.0%, 93.4%]` | `14` | `258.5` | `322.05` |
| `gsm8k_think512` | `openai/gsm8k (main/test)` | `92/100` (`92.0%`) | `[85.0%, 95.9%]` | `5` | `781.4` | `860.31` |
