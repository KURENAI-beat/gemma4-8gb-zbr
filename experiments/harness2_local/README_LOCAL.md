# `harness2-local` — Local LLM (`llama.cpp` / Ollama / LM Studio) Runner for Harness²

> **Unofficial Local-LLM Extension** of [`google-research/harness2`](https://github.com/google-research/harness2) (Apache-2.0, arXiv:2610.14224).
> Not affiliated with or endorsed by Google LLC. Original Apache-2.0 `LICENSE` and attribution are preserved intact.

Official `harness2` requires **Vertex AI**, **`gcloud` authentication**, and heavy benchmark stacks (`JobBench` / `LAB` / `WorkBuddy-Bench` with Docker), and its judge path hits OpenAI's `/v1/responses` API (upstream Issues #5, #95, #120).
**`harness2-local`** keeps Harness²'s **official Python codebase**, real **Propose–Probe–Compose** task-level recursion, and persistent **`EXPERIENCE.md` / `INDEX.md`** library, adding a **zero-dependency pure-Python local runner** built specifically for low-bit / small local LLMs:

- **Direct `/v1/chat/completions` + custom task runner** (`--bench local` equivalent; zero `gcloud`, Vertex AI, or Docker)
- **Single-slot KV prefix-cache preservation (`serial_queue=True` default)** + automatic **`timings.cache_n` / `cache_hit_rate` telemetry** for `llama-server`
- **Multi-format leaked tool-call recovery**: native OpenAI `tool_calls`, **Gemma 4 `<|tool_call>call:fn{k:<|"|>v<|"|>}<tool_call|>`**, XML `<tool_call>{...}</tool_call>`, fenced JSON, and standalone JSON
- **Distilled Harness mode (`--editor-url` separate from `--executor-url`)** directly addressing small-model self-editor noise (e.g., `cyber-rsi` finding on 8B solo self-harnessing): run a fast 8GB quantized Executor (like `Gemma-4-26B-A4B 6.68 GiB` @ 100+ tok/s) with a stronger Editor (`12B-QAT` or API), then ship the distilled harness alongside the GGUF.

### Comparison vs Existing Local Adaptations

| Project | Approach | Key Difference |
| :--- | :--- | :--- |
| `surenjanath/harnessmith` | Rust rewrite + Web UI | Separate runtime from official Python `harness2` |
| `3ae3ae/harness2-cli` | Generic CLI fork | Focused on Claude/ChatGPT subscription workflows |
| `jungmingi-lab/cyber-rsi` | Ollama 8B solo CTF study | Showed 8B solo self-editing suffers from noise |
| **`harness2-local` (this repo)** | **Official Python `harness2` + zero-dep local adapter** | **Keeps upstream core, serial KV-cache lock + `cache_n`, Gemma 4 native tool recovery, distilled Editor→Executor bundle export** |

---

## Quick Start (English)

### 1. Check your local endpoint (no `gcloud` required)

```bash
python3 -m harness2.cli.local check \
  --executor-url http://127.0.0.1:8080/v1 \
  --executor-model gemma-4-26b-a4b-8gb-zbr
```

### 2. Run Harness² on custom tasks & export the winning harness

```bash
# Single local model (self-harnessing)
python3 -m harness2.cli.local run \
  --tasks examples/local_tasks \
  --output runs/local_exp \
  --executor-url http://127.0.0.1:8080/v1 \
  --executor-model gemma-4-26b-a4b-8gb-zbr \
  --k 1 \
  --mode sequential \
  --export-harness runs/exported_harness
```

### 3. Distilled Harness Mode (Fast 8GB Executor + Stronger Editor)

Run a fast 8GB quantized model (e.g. `Gemma-4-26B-A4B-8GB-ZBR-Q2_0` @ 100+ tok/s) as Executor and a stronger model (e.g. `Gemma-4-12B-QAT` or another endpoint) as Editor:

```bash
python3 -m harness2.cli.local run \
  --tasks examples/local_tasks \
  --output runs/distilled_26b \
  --executor-url http://127.0.0.1:8080/v1 \
  --executor-model gemma-4-26b-a4b-8gb-zbr \
  --editor-url http://127.0.0.1:8081/v1 \
  --editor-model gemma-4-12b-qat-8gb-zbr \
  --k 1 \
  --mode sequential \
  --export-harness runs/distilled_26b_bundle
```

The exported bundle contains:
- `harness/` (adopted `systemprompt.md`, `guardrails.md`, `tool_guidance.md`, `scripts/*.py`, `skills/`)
- `EXPERIENCE.md` & `INDEX.md`
- `Modelfile.template` (ready for `ollama create`)
- `summary.json` (including offline post-run Before/After `verify.py` results)

> **KV-Cache Tip:** `harness2-local` composes the harness into a **stable fixed system prefix** so `llama-server` prompt caching reuses KV across rollouts.

---

## クイックスタート（日本語）

1. `llama-server` / Ollama / LM Studio を起動する（例: `llama-server -m model.gguf -ngl 99 --flash-attn on -c 8192 -ctk q8_0 -ctv q8_0 --port 8080`）。
2. `python3 -m harness2.cli.local check --executor-url http://127.0.0.1:8080/v1` で疎通確認（`gcloud` 不要）。
3. `python3 -m harness2.cli.local run --tasks examples/local_tasks --k 1 --mode sequential --export-harness runs/exported_harness` で任意のタスクに対して Propose–Probe–Compose と `EXPERIENCE.md` 蓄積を実行。
4. `examples/local_tasks/` をコピーして `task.json`（＋任意の `files/` と `verify.py`）を追加するだけで自作タスクを回せます（`verify.py` は `leak_globs` で Executor / Editor から完全隔離されます）。

---

## Run Tests (Zero GPU / Zero API Keys Needed)

```bash
python3 -m unittest discover -s tests -p 'test_local_harness.py' -v
```

## License & Citation

- Licensed under [Apache-2.0](LICENSE) (same as upstream [`google-research/harness2`](https://github.com/google-research/harness2)).
- Paper: *Harness²: Recursive Agent Harnessing for an Open World* (arXiv:2610.14224, Xu et al., 2026).
