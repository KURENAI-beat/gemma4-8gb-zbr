# Local Coding-Agent Harness Ablation on RTX 4060 8GB (`Gemma-4-26B-A4B ThinkA-6600M`)

> **Bottom Line (`2027-01-01`):** Across four real-silicon experiment stages on a physical **RTX 4060 Laptop (`8,188 MiB`, Bazzite Linux)** running `Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf`, neither online self-editing (`harness2_full`), offline `12B-QAT` distillation (`harness2_frozen`), nor deterministic 0-token Python AST/test guardrails beat a **single 4-step compact system prompt (~56 words / ~95 tokens)** paired with `llama-server` HTTP 500 `tools=None` recovery.
>
> On **unseen `HumanEvalFix` (`N=154`, `seed=42`, blind to `verify.py`)**:
> - `compact_prompt_only`: **`141/154` (`91.6%`, `1,573.0 s`, `p50 7.14 s`)**
> - `base`: `126/154` (`81.8%`, `2,640.7 s`, `p50 13.21 s`) -> **`+15` tasks (`+9.7 pp`, McNemar `p = 0.002599`), `40.4%` faster (`0.60x`)**
> - `compact_hand` (prompt + guardrails): `141/154` (`91.6%`, `1,612.6 s`) -> **`+0` vs `compact_prompt_only` (`p = 1.0`)**
> - `guardrails_only`: `127/154` (`82.5%`, `2,771.1 s`) -> **`+1` vs `base` (`p = 1.0`)**
> - `simple_retry` (2-pass): `137/154` (`89.0%`, `4,905.8 s`, `p50 24.54 s`) -> `compact_prompt_only` is **`+4` (`+2.6 pp`, `p = 0.454` — not statistically significant on accuracy alone)** at **`3.12x` faster wall time** and **`2.62x` fewer total tokens**.
>
> Because the complex harness machinery did not outperform the simple 4-step prompt, we are **keeping the experimental `harness2-local` repository Private** and publishing the raw evaluation results and practical prompting recipe here instead.

---

## 1. The 4-Step Compact Prompt & HTTP 500 Recovery Pattern

### Exact Copy-Paste System Prompt (`HAND_TRIMMED_COMPACT_PROMPT`, 56 words)

```text
You are a concise Python engineer.
1. Read `solution.py` first (`read_file`) to inspect the exact stub/code.
2. Write clean, minimal Python to `solution.py` (`write_file`) preserving the exact signature.
3. Run ONE short `run_python` check with 2-3 minimal assertions (normal + 1 edge case). Do NOT write long test suites.
4. Fix any assertion failure, re-run `run_python`, then call `finish`.
```

### `llama-server` HTTP 500 Tool-Call Parser Recovery (`tools=None` Fallback)

When a low-bit quantized model emits Python code containing quotes/escapes inside a JSON tool call argument, `llama-server`'s strict C++ Jinja tool-call parser can return **HTTP 500** and discard the entire generation. Retrying with `tools` / `tool_choice` removed (collapsing prior `role="tool"` / `tool_calls` turns into plain user/assistant messages) and extracting either JSON or a fenced ```` ```python ... ``` ```` block in Python reduced HTTP 500 errors dramatically:
- `base`: **`111 -> 11`** (`74.7% -> 81.8%`, `+11` tasks)
- `simple_retry`: **`159 (equal-time) -> 33`** (`85.1% -> 89.0%`, `+6` tasks)
- `compact_hand`: **`72 -> 14`** (maintained `141/154 = 91.6%`)

---

## 2. Full 4-Stage Real-Silicon Progression (RTX 4060 Laptop `8,188 MiB`)

Raw logs in `results/`:
- Stage 1 (MBPP Pilot 1, `6a52881`): online self-editing (`harness2_full`) vs `frozen` vs `simple_retry` vs `base`
- Stage 2 (MBPP Gate 1, `1e93254`): [`results/wave2_gate1_mbpp40.md`](../results/wave2_gate1_mbpp40.md)
- Stage 3 (`HumanEvalFix` Gate 2, `9180444`): [`results/wave2_gate2_humanevalfix164.md`](../results/wave2_gate2_humanevalfix164.md)
- Stage 4 (`HumanEvalFix` 2×2 Factorial `no500`, `7955d90`): [`results/wave2_hef154_2x2_no500.md`](../results/wave2_hef154_2x2_no500.md) / [`results/wave2_hef154_2x2_no500.json`](../results/wave2_hef154_2x2_no500.json)

### Why Online Self-Editing & Automated Distillation Were Dropped

1. **Pilot 1 (`MBPP train 10 / dev 40`, `6a52881`):**
   - `base`: `24/40` (`60.0%`, `441.4 s`)
   - `simple_retry`: `26/40` (`65.0%`, `467.3 s`)
   - `harness2_frozen` (3 duplicated files, `323K` prompt tok): `28/40` (`70.0%`, `775.1 s`, `1.76x` wall time, `p=0.219` vs `base`, `p=0.625` vs `simple_retry`)
   - `harness2_full` (online per-task editing): **`26/40` (`65.0%`, `1,234.5 s`, `2.80x` wall time)** — per-task prompt edits and Editor/Executor role switches thrashed KV prefix caching and regressed `+1 / -3` vs `frozen`.
2. **Gate 1 (`MBPP dev 40`, `1e93254`, `12B-QAT` Editor -> `26B` Executor sequential swap, Peak `7,557 MiB`):**
   - Compacting to a single prefix (`114` words) dropped `harness2_frozen` tokens nearly in half (`323K -> 175K`) and beat `simple_retry_equal_time` (`27/40` vs `24/40`, `578.8 s` vs `829.1 s`), motivating the larger `HumanEvalFix N=154` test. However, `27–45` HTTP 500s remained per condition.
3. **Gate 2 (`HumanEvalFix N=154`, `9180444`, pre-`tools=None` fix, Peak `7,558 MiB`):**
   - **`compact_hand` (`141/154`, `91.6%`, `1,471.2 s`)** beat **`harness2_frozen` (`128/154`, `83.1%`, `2,465.8 s`, `-13` tasks, `p = 0.0106`)**, `simple_retry` (`131/154`, `85.1%`, `4,718.3 s`), `simple_retry_equal_time` (`120/154`, `77.9%`, `4,002.2 s`), and `base` (`115/154`, `74.7%`, `2,468.8 s`).
   - Inspection of the distilled `harness2_frozen` prompt showed `12B-QAT` Editor overfit to specific `train 10` task details (e.g., `digits_sum` sign handling), inflating the prompt to `161` words and adding noise on unseen tasks.

### Stage 4 — Clean 2×2 Factorial Ablation (`HumanEvalFix N=154`, `7955d90`)

Hardware: Dell G15 RTX 4060 Laptop (`8,188 MiB`, Bazzite Linux, `single_8gb_unified_server`, `0` swaps, Peak GPU `7,520–7,558 MiB`, `-ngl 99 --flash-attn on -ub 64 -c 16384 -ctk q8_0 -ctv q8_0`). `train` skipped automatically (zero evolved conditions).

| Condition | Pass / N | Accuracy (95% Wilson CI) | Prompt / Comp Tok | Total Tok | Wall (s) | p50 / p95 (s) | s/Pass | HTTP500 / Guard |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | `126/154` | `81.8%` `[75.0, 87.1]` | `1,133,492 / 182,550` | `1,316,042` | `2,640.69` (`1.00x`) | `13.21 / 40.59` | `20.96` | `11 / 0` |
| `guardrails_only` | `127/154` | `82.5%` `[75.7, 87.7]` | `1,202,367 / 190,004` | `1,392,371` | `2,771.12` (`1.05x`) | `13.90 / 41.00` | `21.82` | `12 / 27` |
| **`compact_prompt_only`** | **`141/154`** | **`91.6%` `[86.1, 95.0]`** | **`815,877 / 114,773`** | **`930,650`** | **`1,573.01` (`0.60x`)** | **`7.14 / 39.24`** | **`11.16`** | `11 / 0` |
| `compact_hand` *(prompt + guardrails)* | `141/154` | `91.6%` `[86.1, 95.0]` | `835,657 / 116,480` | `952,137` | `1,612.62` (`0.61x`) | `7.20 / 40.12` | `11.44` | `14 / 7` |
| `simple_retry` *(2-pass)* | `137/154` | `89.0%` `[83.0, 93.0]` | `2,098,683 / 340,340` | `2,439,023` | `4,905.84` (`1.86x`) | `24.54 / 82.73` | `35.81` | `33 / 0` |

### Key Paired Comparisons (Exact Two-Sided McNemar Test)

| Comparison | Net Δ (Δ pp) | Rescued / Regressed | McNemar `p` |
| :--- | :---: | :---: | :---: |
| **`compact_prompt_only` vs `base`** | **`+15` (`+9.7 pp`)** | `19 / 4` | **`0.002599`** |
| `compact_hand` vs `base` | `+15` (`+9.7 pp`) | `19 / 4` | `0.002599` |
| `guardrails_only` vs `base` | `+1` (`+0.7 pp`) | `1 / 0` | `1.0` |
| `compact_hand` vs `compact_prompt_only` | **`+0` (`+0.0 pp`)** | `0 / 0` | **`1.0`** |
| `compact_hand` vs `guardrails_only` | `+14` (`+9.1 pp`) | `18 / 4` | `0.004344` |
| `simple_retry` vs `base` | `+11` (`+7.1 pp`) | `11 / 0` | `0.000977` |
| `compact_hand` vs `simple_retry` | `+4` (`+2.6 pp`) | `10 / 6` | `0.454498` |

---

## 3. Scope, Limitations & Caveats

- **Single-model, single-benchmark final ablation:** Stage 4 (`7955d90`) was measured on **`Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf`** (`6.4435 GiB`) on Linux RTX 4060 Laptop (`8,188 MiB`). Cross-model generalization (`12B-QAT`, non-Gemma architectures, or multi-file SWE benchmarks) has **not** yet been tested.
- **Accuracy vs speed vs `simple_retry`:** `compact_prompt_only` beat `base` significantly (`+9.7 pp`, `p = 0.0026`) while cutting wall time by `40.4%`. Against 2-pass `simple_retry`, the `+2.6 pp` accuracy gap (`141` vs `137`) is **not** statistically significant (`p = 0.454`); the decisive win over `simple_retry` is **`3.12x` faster wall time** and **`2.62x` fewer total tokens**.
- **Why guardrails added ~0:** Because step 3 of the compact prompt already nudges the model to run a short `run_python` check and fix errors, the Python AST/untested-`finish` blocker fired only `7` times in `compact_hand` (zero net gain over `compact_prompt_only`).
- **Residual HTTP 500s:** Even with `tools=None` fallback, `11–14` HTTP 500 events occurred across `154` single-pass tasks (`33` in 2-pass `simple_retry`).

---

## 4. Shareable Engineering-Note Drafts (Optional)

### `r/LocalLLaMA` (English)
> **Title:** `We tested online self-editing, offline 12B distillation, AST guardrails, and 2-pass retry on an RTX 4060 8GB (Gemma-4-26B-A4B 2-bit). A 56-word 4-step prompt + HTTP 500 fallback won: 91.6% on HumanEvalFix (154 tasks), 40% faster than default, 3.12x faster than 2-pass retry.`
>
> Key lessons:
> 1. Fixing `llama-server` tool-call JSON HTTP 500s (retry with `tools=None` + extract fenced Python) lifted `base` `74.7% -> 81.8%` and `simple_retry` `85.1% -> 89.0%`.
> 2. Online per-task prompt editing (`harness2_full`) destroyed KV prefix caching (`2.80x` slower, regressed on MBPP 40).
> 3. Offline `12B-QAT` distillation (`harness2_frozen`) overfit to 10 train tasks (`83.1%` vs `91.6%`, `p=0.011`).
> 4. In a clean 2×2 ablation on `HumanEvalFix N=154`, AST/test guardrails alone gave `+1` task (`p=1.0`), and prompt+guardrails tied prompt-only (`141/154 = 91.6%` both). Almost the entire `+9.7 pp` (`p=0.0026`) and `40.4%` speedup came from instructing the agent to run **one short 2–3 assertion check** instead of long test suites.
> 5. Caveat: measured on one 2-bit MoE model (`26B ThinkA-6600M`); vs `simple_retry`, `+2.6 pp` is not significant (`p=0.454`), though `3.12x` faster wall time & `2.62x` fewer tokens are.
> Full writeup & raw JSON: https://github.com/KURENAI-beat/gemma4-8gb-zbr/blob/main/docs/AGENT_HARNESS_ABLATION_8GB.md

### X Thread (Japanese, <= 140 chars per tweet)
- **Tweet 1:**
  > RTX 4060 8GB×Gemma 4 26B(2-bit)でHarness²型(自己編集・12B自動蒸留・ASTガードレール)をHumanEvalFix 154問で検証。勝ったのは「HTTP 500回避＋56語の短い4行プロンプト」でした(91.6%・base比+9.7pt, 40%高速)
- **Tweet 2:**
  > 2×2要因分離の結果(全154問・RTX 4060実機)：
  > ・base：81.8% / 2,641s
  > ・ガードレールのみ：82.5% / 2,771s(+1, p=1.0)
  > ・短い4行プロンプトのみ：91.6% / 1,573s(+15, p=0.0026)
  > ・両方：91.6% / 1,613s(完全同点)
- **Tweet 3:**
  > 2パスretry(89.0% / 4,906s)とも精度は有意差なし(p=0.45)で3.12倍高速・トークン2.62倍減。複雑な仕組みを推さず、生ログとプロンプト全文を正直に公開しました🙏
  > https://github.com/KURENAI-beat/gemma4-8gb-zbr/blob/main/docs/AGENT_HARNESS_ABLATION_8GB.md
