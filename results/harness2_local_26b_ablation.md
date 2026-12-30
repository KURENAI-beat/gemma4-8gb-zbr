# Harness² Local 2-Condition Ablation (`Gemma-4-26B-A4B-8GB-ZBR-Q2_0`)

- **Timestamp (UTC):** `2026-12-30T03:39:52+00:00`
- **GPU:** `NVIDIA L4` (dual-server VRAM: `14856 / 23034 MiB`)
- **Offload:** `ngl_26b=99`, `ngl_12b=99`
- **Settings:** `k=1`, `mode=sequential`, `max_turns=8`, `max_tokens=1024`, `max_context_chars=14000`, `ctx=8192` (`q8_0`), `reasoning_budget=0`, `disable_thinking=True`, `serial_queue=True`

## Summary (Before vs After Harness² Propose–Probe–Compose)

| Condition | Executor → Editor | Base Pass | Final Pass | Δ Pass | Recovered Tool Calls | Exec Cache Hit | Editor Cache Hit | Wall (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `self_26b` | `gemma-4-26b-a4b-8gb-zbr` → `gemma-4-26b-a4b-8gb-zbr` | 3/5 (60.0%) | 3/5 (60.0%) | **0** | 0 | 73.5% | 1.4% | 389.0 |
| `distilled_12b_to_26b` | `gemma-4-26b-a4b-8gb-zbr` → `gemma-4-12b-qat-8gb-zbr` | 3/5 (60.0%) | 3/4 (75.0%) | **0** | 0 | 63.6% | 1.5% | 374.2 |

## Per-Task Verifier Breakdown

| Task | `self_26b` Base → Final | `distilled_12b_to_26b` Base → Final |
| :--- | :---: | :---: |
| `arith_704` | PASS → PASS | PASS → PASS |
| `json_log_extract` | FAIL → FAIL | FAIL → — |
| `ledger_reconcile` | PASS → PASS | PASS → PASS |
| `python_dedup` | PASS → PASS | PASS → PASS |
| `vram_budget` | FAIL → FAIL | FAIL → FAIL |

## Key Notes

- Weight-free adaptation only: model weights, tokenizer, and `chat_template` are untouched.
- Offline `verify.py` scripts are strictly isolated from both Executor and Editor.
- Exported winning harness bundle (Condition B): `results/harness2_distilled_26b_bundle/`.
