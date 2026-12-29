# Harness² Local 2-Condition Ablation (`Gemma-4-26B-A4B-8GB-ZBR-Q2_0`)

- **Timestamp (UTC):** `2026-12-29T15:40:40+00:00`
- **GPU:** `NVIDIA L4` (dual-server VRAM: `14748 / 23034 MiB`)
- **Offload:** `ngl_26b=99`, `ngl_12b=99`
- **Settings:** `k=1`, `mode=sequential`, `max_turns=5`, `max_tokens=1024`, `max_context_chars=14000`, `ctx=8192` (`q8_0`), `serial_queue=True`

## Summary (Before vs After Harness² Propose–Probe–Compose)

| Condition | Executor → Editor | Base Pass | Final Pass | Δ Pass | Recovered Tool Calls | Exec Cache Hit | Editor Cache Hit | Wall (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `self_26b` | `gemma-4-26b-a4b-8gb-zbr` → `gemma-4-26b-a4b-8gb-zbr` | 1/5 (20.0%) | 1/3 (33.3%) | **0** | 0 | 81.8% | 1.6% | 919.9 |
| `distilled_12b_to_26b` | `gemma-4-26b-a4b-8gb-zbr` → `gemma-4-12b-qat-8gb-zbr` | 0/5 (0.0%) | 0/3 (0.0%) | **0** | 0 | 78.3% | 35.1% | 467.5 |

## Per-Task Verifier Breakdown

| Task | `self_26b` Base → Final | `distilled_12b_to_26b` Base → Final |
| :--- | :---: | :---: |
| `arith_704` | FAIL → FAIL | FAIL → FAIL |
| `json_log_extract` | FAIL → — | FAIL → — |
| `ledger_reconcile` | FAIL → — | FAIL → — |
| `python_dedup` | PASS → PASS | FAIL → FAIL |
| `vram_budget` | FAIL → FAIL | FAIL → FAIL |

## Key Notes

- Weight-free adaptation only: model weights, tokenizer, and `chat_template` are untouched.
- Offline `verify.py` scripts are strictly isolated from both Executor and Editor.
- Exported winning harness bundle (Condition B): `results/harness2_distilled_26b_bundle/`.
