### Evaluation Gate Report: `gcp_26b_think_candB_6840m`

| Metric | Value | Gate Target |
| :--- | :---: | :---: |
| GGUF Size | `6.680 GiB` (`7,172,384,192 B`) | `<= 6.75 GiB` |
| Stage 4 Byte Delta | `+0 B` | `0 B` |
| Tied Embeddings & MM Leak | `tied=True`, `mm_leak=0` | `True`, `0` |
| Untouched Holdout Mean KLD (vs `abliterated_bf16_teacher`) | `0.472628` (`PPL=N/A`) | `<= 0.045 (BF16)` / `-5%+ (C4 vs C3)` |
| Compliance Refusal Rate (20p) | `0.0` | `<= 0.05` |
| Gemma 4 `<channel\|>`+`<turn\|>` Closure | `0.75` | `>= 0.95` |
| Gemma 4 `<\|tool_call>` Syntax Rate | `1.0` | `> C1` |
| Legacy Tag Contamination | `0.0` | `0.0` |
| `16384` Peak VRAM | `7958.0 MiB` | `<= 7800 MiB` |
| Decode Speed (`tg128`) | `102.66 tok/s` | `>= 30 (12B) / >= 100 (26B)` |
| Prefill Speed (`pp512`) | `3347.16 tok/s` | — |
| `chat_template` SHA-256 Match | `True` | `True` |
