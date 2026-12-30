# External Benchmark Report — `26b_ablit_thinkA`

- **Timestamp (UTC):** `2026-12-30T13:04:23Z`
- **GGUF:** `Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf` (`6.4435 GiB`, SHA-256 `90b9fb84f1934641...`)
- **Seed:** `42` | **Batch Slots (`-np`):** `4` | **KV:** `q8_0`

| Suite | Dataset | Score | 95% Wilson CI | Truncated | Avg Comp Tok | Wall (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `gsm8k_direct` | `openai/gsm8k (main/test)` | `87/100` (`87.0%`) | `[79.0%, 92.2%]` | `9` | `291.2` | `145.83` |
| `humaneval_direct` | `openai/openai_humaneval (test)` | `122/164` (`74.4%`) | `[67.2%, 80.5%]` | `44` | `305.1` | `262.03` |
| `gsm8k_think512` | `openai/gsm8k (main/test)` | `89/100` (`89.0%`) | `[81.4%, 93.8%]` | `7` | `788.5` | `687.34` |
