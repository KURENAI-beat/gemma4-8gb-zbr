# Harness² Local 2-Condition Ablation (`Gemma-4-26B-A4B-8GB-ZBR-Q2_0`)

- **Timestamp (UTC):** `2026-12-30T01:56:10+00:00`
- **GPU:** `NVIDIA L4` (dual-server VRAM: `14856 / 23034 MiB`)
- **Offload:** `ngl_26b=99`, `ngl_12b=99`
- **Settings:** `k=1`, `mode=sequential`, `max_turns=5`, `max_tokens=1024`, `max_context_chars=14000`, `ctx=8192` (`q8_0`), `reasoning_budget=0`, `disable_thinking=True`, `serial_queue=True`

## Summary (Before vs After Harness² Propose–Probe–Compose)

| Condition | Executor → Editor | Base Pass | Final Pass | Δ Pass | Recovered Tool Calls | Exec Cache Hit | Editor Cache Hit | Wall (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `self_26b` | `gemma-4-26b-a4b-8gb-zbr` → `gemma-4-26b-a4b-8gb-zbr` | 3/5 (60.0%) | 2/4 (50.0%) | **-1** | 0 | 69.5% | 1.5% | 293.7 |
| `distilled_12b_to_26b` | `gemma-4-26b-a4b-8gb-zbr` → `gemma-4-12b-qat-8gb-zbr` | 3/5 (60.0%) | 2/4 (50.0%) | **-1** | 0 | 68.3% | 1.7% | 435.5 |

## Per-Task Verifier Breakdown

| Task | `self_26b` Base → Final | `distilled_12b_to_26b` Base → Final |
| :--- | :---: | :---: |
| `arith_704` | PASS → PASS | PASS → PASS |
| `json_log_extract` | FAIL → — | FAIL → — |
| `ledger_reconcile` | PASS → PASS | PASS → PASS |
| `python_dedup` | PASS → FAIL | PASS → FAIL |
| `vram_budget` | FAIL → FAIL | FAIL → FAIL |

## Observed Auto-Generated & Auto-Triggered Skills

- `self_26b`: `sum_skill` (`[dom1]`)
- `distilled_12b_to_26b`: `dedup_and_count` (`[inv1]`), `calculate_math` (`[dom1]`, `[inv1]`)
- Note: Several `12B` Editor proposals used `context/harness/...` or `harnesses/<task>/harness/...` prefixes (skipped safely by `proposer.py`), showing a clear next improvement for Wave 2.

## Key Notes

- Weight-free adaptation only: model weights, tokenizer, and `chat_template` are untouched.
- Offline `verify.py` scripts are strictly isolated from both Executor and Editor.
- **Comparison vs prior Thinking-ON run (`2026-12-29T15:40:40Z`):** Disabling thinking (`--reasoning-budget 0` + `--disable-thinking`) eliminated 21/21 Editor 1,024-token truncations, lifted **`Base Pass` from `0–1/5` to `3/5 (60.0%)`** (`arith_704` & `ledger_reconcile` both PASS!), and sped up `self_26b` from `919.9s -> 293.7s` (`3.1×`).
- **Artifact Provenance:**
  - `results/harness2_local_26b_ablation.json` currently in git is the earlier **Thinking-ON** run (`2026-12-29T15:40:40+00:00`, showing 21/21 Editor calls truncated at `1,024.0` tokens).
  - The **Thinking-OFF** run (`2026-12-30T01:56:10+00:00`) verbatim stdout log is saved in `results/harness2_local_26b_ablation_thinking_off.log`, and its full raw JSON + exported bundle are backed up on Google Drive at `MyDrive/gemma4_8gb_zbr_artifacts/harness2_results/`.
- **Exact Root Causes of `Δ -1`:**
  - `python_dedup` (`PASS -> FAIL`): `harness2/core/selection.py:383` (`trivial_selection`) reports `"no candidate produced an artifact (finals-only pool has no base fallback)"` when the `k=1` final emits no artifact.
  - `distilled_12b_to_26b` off-surface skips (6 edits ignored safely): `context/harness/skills/calculate_math/SKILL.md` (×3), `context/harness/systemprompt.md` (×2), `harnesses/arith_704/harness/skills/calculate_math/SKILL.md` (×1).
  - `json_log_extract` (`FAIL -> —`): `"no base rollout produced anything"`, so Harness² skipped editing it.
- Full JSON + exported bundle backed up on Google Drive: `MyDrive/gemma4_8gb_zbr_artifacts/harness2_results/`.
