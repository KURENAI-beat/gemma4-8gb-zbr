# External Benchmark Report — `26b_clean_thinkA`

- **Timestamp (UTC):** `2026-12-30T12:44:27Z`
- **GGUF:** `Gemma-4-26B-A4B-8GB-ThinkA-6600M-Q2_0.gguf` (`6.4435 GiB`, SHA-256 `2235cb1edeaf1f61...`)
- **Seed:** `42` | **Batch Slots (`-np`):** `4` | **KV:** `q8_0`

| Suite | Dataset | Score | 95% Wilson CI | Truncated | Avg Comp Tok | Wall (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `gsm8k_direct` | `openai/gsm8k (main/test)` | `86/100` (`86.0%`) | `[77.9%, 91.5%]` | `7` | `290.2` | `143.75` |
| `humaneval_direct` | `openai/openai_humaneval (test)` | `120/164` (`73.2%`) | `[65.9%, 79.4%]` | `44` | `298.6` | `255.65` |
| `gsm8k_think512` | `openai/gsm8k (main/test)` | `85/100` (`85.0%`) | `[76.7%, 90.7%]` | `17` | `836.6` | `744.33` |
