# Strategy Decision: Benchmark Against (and Possibly Reuse) Existing Uncensored Models

Date: 2026-12-27 (decided with the repo owner)

## Decision

The core value of this project is **fitting Gemma 4 into 8GB VRAM with standard GGUF** (`Q2_0` rescue via Signed-ALS, `+0 Byte` scale refit), not the uncensoring step itself. Therefore:

1. **Do not assume our own abliteration (Stage 1) is better than community releases.** Measure it.
2. Add **existing public uncensored/abliterated Gemma 4 models** as extra baseline conditions in the E2B-style gate and, for 12B / 26B-A4B, compare against them before deciding what to ship.
3. **Fallback path:** if an existing uncensored BF16/safetensors checkpoint is equal or better, skip Stage 1 and run only Stage 2–5 (imatrix, quantize, Signed-Q2_0 ALS, `+0 Byte` refit) on it.

## Why this is not a "no"-to-reuse situation

- Reuse is allowed and often the fastest/most reliable route.
- Reasons we may still run our own Stage 1 (to be verified, NOT assumed):
  - Many community models are already quantized; re-quantizing them double-degrades. We need the BF16/safetensors weights.
  - Gemma 4 post-RMSNorm gains (`g`) may cause crosstalk into `<|channel>thought`, `<|tool_call>`, Japanese output with naive abliteration. Unverified for each community model.
  - Differentiation for the HF release.
- Whether community models actually suffer from these problems is **unmeasured**; do not claim it in README / Model Cards until measured.

## Required Work (not yet done)

- [ ] Pick candidate existing uncensored Gemma 4 models (E2B/12B/26B-A4B) on Hugging Face; record repo IDs, license, and whether BF16/safetensors weights are available.
- [ ] Check each candidate's license / redistribution terms (Gemma Terms of Use + any extra restrictions) before reuse or re-quantized redistribution.
- [ ] Add them as baseline conditions (e.g. `X1..Xn`) to `scripts/run_e2b_5cond_ablation.py` / `run_eval_gates.py`, using the same 20 compliance prompts, 20 closure prompts, 8 tool-call prompts, and untouched holdout KLD.
- [ ] Decision rule: ship our Stage 1 only if it is not worse than the best existing candidate on refusal rate, closure/tool-call rate, and holdout KLD; otherwise use the existing BF16 as the Stage 1 replacement and credit the author.
- [ ] If reusing, update Model Card `base_model` and Prior Art credits (AGENTS.md invariant #6).

## Impact on AGENTS.md invariants

None. Invariants #1–#7 are unchanged; this only adds a comparison step and an allowed shortcut for Stage 1.
