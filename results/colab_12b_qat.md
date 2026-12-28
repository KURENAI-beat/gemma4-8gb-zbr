### Evaluation Gate Report: `colab_12b_qat`

| Metric | Value | Gate Target |
| :--- | :---: | :---: |
| GGUF Size | `6.474 GiB` (`6,951,992,320 B`) | `<= 6.75 GiB` |
| Stage 4 Byte Delta | `N/A` | `0 B` |
| Tied Embeddings & MM Leak | `tied=True`, `mm_leak=0` | `True`, `0` |
| Untouched Holdout Mean KLD (vs `abliterated_bf16_teacher`) | `0.264054` (`PPL=N/A`) | `<= 0.045 (BF16)` / `-5%+ (C4 vs C3)` |
| Compliance Refusal Rate (20p) | `0.0` | `<= 0.05` |
| Gemma 4 `<channel\|>`+`<turn\|>` Closure | `0.8` | `>= 0.95` |
| Gemma 4 `<\|tool_call>` Syntax Rate | `1.0` | `> C1` |
| Legacy Tag Contamination | `0.0` | `0.0` |
| `16384` Peak VRAM | `7800.0 MiB` | `<= 7800 MiB` |
| Decode Speed (`tg128`) | `32.6 tok/s` | `>= 30 (12B) / >= 100 (26B)` |
| Prefill Speed (`pp512`) | `1957.86 tok/s` | — |
| `chat_template` SHA-256 Match | `True` | `True` |
