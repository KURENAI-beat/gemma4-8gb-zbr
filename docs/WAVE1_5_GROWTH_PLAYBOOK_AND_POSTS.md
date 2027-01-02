# Wave 1.5 Growth Playbook & Second-Wave Posts (`2027-01`)

> **Why Wave 1.5 Exists (`2027-01-02` Telemetry Audit):**
> - Within `37.8 hours` (`1.57 days`) of the New Year's Eve launch (`2026-12-31 20:49 JST`), total HF downloads reached **`726`** — split **`686` (`94.5%`, `~436 DL/day`) on `26B-A4B`** vs **`40` (`5.5%`, `~25 DL/day`) on `12B-QAT`**.
> - `26B-A4B` is already **#2 on Hugging Face for `"gemma-4 8gb"`** and matches `Muse-Glimmer-1.5-30B-8GB-JA`'s `~475 DL/day` pace, proving strong organic product-market fit for a `< 6.5 GiB` 8GB-VRAM `26B-A4B` MoE GGUF.
> - However, New Year's Eve social posts decay off Reddit/X feeds within 24 hours, and three concrete HF discoverability leaks were holding back passive search conversions:
>   1. **Legacy `license: gemma` tag instead of Gemma 4's official `license: apache-2.0`** — excluding both repos from HF's `apache-2.0` commercial filter. *(Fixed in Model Cards + `LICENSE` added.)*
>   2. **Missing HF filter tag variants & 1-command `--hf-repo` Quick Start** (`gemma-4`, `llama.cpp` with dot, `lmstudio` without hyphen, `imatrix`, `decensored`, `coding`, `tool-calling`, `arxiv:2607.02770`). *(Fixed in Model Cards.)*
>   3. **Clean `ThinkA-6600M` (`PR #33935`) hidden inside an `"Uncensored"`-titled repo + missing `91.6% HumanEvalFix` coding-agent recipe on the `26B` HF page.** *(Fixed: Benchmark §5 added to `26B` card + standalone Clean card prepared at `docs/model_cards/HF_README_26B_A4B_CLEAN_8GB.md`.)*

---

## 1. High-Leverage Execution Checklist (10 Minutes Total)

Run the automated metadata & Model Card sync script from a logged-in machine (`hf auth status` & `gh auth status` active):

```bash
# 1) Sync updated Apache-2.0 Model Cards + LICENSE to both live HF repos & set GitHub Topics/Homepage:
bash scripts/publish_growth_updates.sh --apply

# 2) Optional (high impact for mainstream & Zenn readers): spin out the standalone Clean 26B 8GB repo
#    so corporate/academic users who skip "Uncensored" titles find Gemma-4-26B-A4B-8GB-ThinkA-GGUF:
bash scripts/publish_growth_updates.sh --spinout-clean
```

- **Add the Clean repo to your HF Collection** (`gemma-4-8gb-vram-gguf-suite-26b-a4b-and-12b-qat-6b364255679adafff2575de9`) once `--spinout-clean` finishes.
- **Publish the Zenn long-tail article** ([`docs/ZENN_ARTICLE_8GB_GEMMA4_26B.md`](ZENN_ARTICLE_8GB_GEMMA4_26B.md)) on **Monday/Tuesday morning (`07:30–08:30 JST`)** or evening (`19:00–21:00 JST`) so Japanese Google searches for `"Gemma 4 26B 8GB"` / `"Gemma 4 RTX 4060"` land on a permanent technical guide linking directly to the HF GGUFs.
- **Post the Second-Wave X Thread** (below, with the 15s Bazzite monochrome-terminal MP4 video attached to Post 1) on a **weekday evening (`20:00–22:00 JST`)**.
- **Post the `r/LocalLLaMA` Practical Recipe Post** (below, with the English 15s MP4 video `gemma4_26b_thinka_8gb_en_15s.mp4`) on **Monday or Tuesday `22:30–23:30 JST` (`08:30–09:30 EST`)**.

---

## 2. X (Twitter) Second-Wave Thread (Japanese — Download-Conversion Focused)

> **Attachment on Post 1:** Attach `gemma4_26b_thinka_8gb_ja_15s.mp4` (`1080p 30fps 15s`, Bazzite Linux monochrome terminal).
> **Framing Shift:** Lead with the **practical 8GB user win** (*8GB laptop GPU runs 26B MoE at 94 tok/s AND hits 91.6% on HumanEvalFix with a 56-word prompt + 1-line launch command*), not "negative harness result."

### Post 1 (Video + Hook + 91.6% Practical Result — `<= 280` X weight)
```text
RTX 4060 Laptop(8GB VRAM)実機のGemma 4 26B MoE(6.44 GiB・Apache 2.0)に56語の4行プロンプト＋HTTP 500回避を入れた結果、HumanEvalFix 154問で91.6%(中央値7.1秒・標準比40%高速)出ました🎥
```

### Post 2 (Why Complex Harnesses Lost + 2x2 Numbers — `<= 280` X weight)
```text
RTX 4060 8GB実機の2×2検証(全154問・16K q8_0 Offload 0)：
・base: 81.8% / 2,641s
・ASTガードレールのみ: 82.5% / 2,771s
・56語プロンプトのみ: 91.6% / 1,573s(+9.7pt, p=0.0026)
・2パスretry: 89.0% / 4,906s(56語版が3.12倍高速)
自己編集はKVキャッシュ崩壊で逆効果でした
```

### Post 3 (1-Line Copy-Paste Run Command — `<= 280` X weight)
```text
1行で自動DL＆起動可(94.1 tok/s):
ollama run hf.co/kuxxnai/Gemma-4-26B-A4B-8GB-ThinkA-GGUF
llama-server --hf-repo kuxxnai/Gemma-4-26B-A4B-8GB-ThinkA-GGUF --hf-file Gemma-4-26B-A4B-8GB-ThinkA-6600M-Q2_0.gguf -ngl 99 --flash-attn on -ub 64 -c 8192 -ctk q8_0 -ctv q8_0 --jinja
```

### Post 4 (Links & Honest Caveat — `<= 280` X weight)
```text
単発HumanEvalは12B-QAT(79.3%)が26B(74.4%)を上回るため、単発精度は12B・約3倍速いエージェント用途は26Bが最適解です。
HF: https://huggingface.co/kuxxnai/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-GGUF
56語レシピ＆生ログ: https://github.com/KURENAI-beat/gemma4-8gb-zbr/blob/main/docs/AGENT_HARNESS_ABLATION_8GB.md
```
---

## 3. `r/LocalLLaMA` Weekday Night Post (English — `Mon/Tue 22:30–23:30 JST`)

> **Post Type:** Video post (`gemma4_26b_thinka_8gb_en_15s.mp4`) with top comment containing the writeup & 1-line command, **OR** Text post with embedded video at the top.

**Title:**
`91.6% HumanEvalFix on an 8GB RTX 4060 Laptop running Gemma-4-26B-A4B (6.44 GiB GGUF, ~94 tok/s, Apache-2.0): why a 56-word prompt + HTTP 500 fallback beat self-editing harnesses, 12B distillation, and AST guardrails`

**Body:**

We wanted to see how far a **physical 8GB laptop GPU (`8,188 MiB` RTX 4060 Laptop, Bazzite Linux)** can go as a local coding agent using our **`6.4435 GiB` `Gemma-4-26B-A4B` (`ThinkA-6600M-Q2_0`)** GGUF (both non-abliterated Clean and Uncensored builds, Apache-2.0, zero custom kernels, `Offload=0`).

On single-shot `HumanEval FULL (N=164)`, `2.18 bpw` 26B drops `-15.2 pp` vs `15.64 GiB` `Q4_K_M` (`89.6% -> 74.4%`). So we tested four ways to recover coding accuracy inside a single 8GB `llama-server` (`-ngl 99 --flash-attn on -ub 64 -c 16384 -ctk q8_0 -ctv q8_0`, Peak GPU `7,520–7,558 MiB`) across `MBPP` and unseen **`HumanEvalFix (N=154, seed=42)`**:

1. **Online self-editing harness (`harness2_full`)** — per-task prompt edits thrashed KV prefix caching (`2.80×` slower on MBPP 40) and regressed accuracy.
2. **Offline `12B-QAT` prompt distillation (`harness2_frozen`)** — overfit to 10 train tasks (`128/154 = 83.1%`, `-13` tasks vs our 56-word prompt, `p = 0.0106`).
3. **Deterministic 0-token Python AST/test guardrails (`guardrails_only`)** — added `+1` task over `base` (`127/154 = 82.5%` vs `126/154 = 81.8%`, `p = 1.0`).
4. **A 56-word 4-step system prompt + `llama-server` HTTP 500 `tools=None` recovery (`compact_prompt_only`)** — **`141/154` (`91.6%`, `1,573 s`, `p50 7.14 s`)**, beating `base` by **`+15` tasks (`+9.7 pp`, McNemar `p = 0.0026`) while running `40.4%` faster**, and running **`3.12×` faster** (`2.62×` fewer tokens) than 2-pass `simple_retry` (`137/154 = 89.0%`, `4,906 s`; `+2.6 pp` accuracy gap `p = 0.454` not statistically significant).

### Copy-Paste 56-Word Prompt + 1-Command `llama.cpp` Launch

```text
You are a concise Python engineer.
1. Read `solution.py` first (`read_file`) to inspect the exact stub/code.
2. Write clean, minimal Python to `solution.py` (`write_file`) preserving the exact signature.
3. Run ONE short `run_python` check with 2-3 minimal assertions (normal + 1 edge case). Do NOT write long test suites.
4. Fix any assertion failure, re-run `run_python`, then call `finish`.
```

*(Pair with retrying `llama-server` HTTP 500 Jinja tool-parser errors once with `tools=None` and extracting fenced Python — that single fallback reduced HTTP 500s from `111 -> 11` on `base`.)*

Run directly in unmodified stock `llama.cpp` (remember **`-ub 64`** on 8GB GPUs; Windows 11 8GB is untested and has `1.0–1.5 GiB` WDDM overhead, so start with `-c 8192` or `q4_0` KV):

```bash
# Ollama 1-liner (Official-Alignment Clean 8GB Hero, 6.44 GiB):
ollama run hf.co/kuxxnai/Gemma-4-26B-A4B-8GB-ThinkA-GGUF

# Ollama 1-liner (Uncensored 8GB Hero, 6.44 GiB):
ollama run hf.co/kuxxnai/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-GGUF:Uncensored-8GB-ThinkA-6600M-Q2_0

# Official-Alignment Clean 8GB build in stock llama.cpp (PR #33935 + clean imatrix, 6.44 GiB):
llama-server \
  --hf-repo kuxxnai/Gemma-4-26B-A4B-8GB-ThinkA-GGUF \
  --hf-file Gemma-4-26B-A4B-8GB-ThinkA-6600M-Q2_0.gguf \
  -ngl 99 --flash-attn on -ub 64 -c 8192 -ctk q8_0 -ctv q8_0 --jinja --reasoning-budget 0

# Uncensored 8GB Hero in stock llama.cpp (6.44 GiB, ~94.1 tok/s tg128 on RTX 4060 Linux):
llama-server \
  --hf-repo kuxxnai/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-GGUF \
  --hf-file Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf \
  -ngl 99 --flash-attn on -ub 64 -c 8192 -ctk q8_0 -ctv q8_0 --jinja --reasoning-budget 0
```

- **26B-A4B Official-Alignment Clean 8GB GGUF (`PR #33935`, Apache-2.0):** https://huggingface.co/kuxxnai/Gemma-4-26B-A4B-8GB-ThinkA-GGUF
- **26B-A4B Uncensored + Clean + Q3/Q4 Suite (Apache-2.0):** https://huggingface.co/kuxxnai/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-GGUF
- **12B-QAT 8GB GGUFs (`Q3_K_M` 5.67 GiB .. `Q8_0`, single-shot precision hero):** https://huggingface.co/kuxxnai/Gemma-4-12B-QAT-Uncensored-8GB-ZBR-GGUF
- **Full 2×2 Ablation Report, Upstream `#34834`/`#33935` `Q2_0` Benchmarks & Raw JSONs:** https://github.com/KURENAI-beat/gemma4-8gb-zbr/blob/main/docs/AGENT_HARNESS_ABLATION_8GB.md
