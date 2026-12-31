# Wave 1 Launch Posts (Ready-to-Use Drafts)

> **Launch Timing Target:** `2026-12-31 23:00 JST` (09:00 EST / 14:00 UTC) or `2027-01-04 Mon 23:00 JST`.
> **Core Verified Claim:** *"Running Gemma-4-26B-A4B (6.44 GiB, Clean & Uncensored) and Gemma-4-12B-QAT (6.47 GiB) on a physical RTX 4060 Laptop 8GB with unmodified stock `llama.cpp` (`-ub 64`), `16K q8_0` setting, `Offload=0`, and `~94 tok/s` (`tg128`) / `~88 tok/s` real streaming on Linux — with full GSM8K/HumanEval trade-offs and upstream `#34834`/`#33935` 4-way `Q2_0` benchmarks."*

---

## 1. `r/LocalLLaMA` Post (English)

**Title:**
`Gemma-4-26B-A4B (6.44 GiB, Clean + Uncensored) & 12B-QAT (6.47 GiB) on a real RTX 4060 Laptop 8GB: unmodified llama.cpp, 16K q8_0 setting, Offload=0, ~94 tok/s tg128 (~88 tok/s streaming) + 4-way Q2_0 benchmark for #34834/#33935`

**Body:**

We wanted to run **Gemma-4-26B-A4B** (Sparse MoE, 128 experts / Top-8) and **Gemma-4-12B-QAT** completely resident inside an **8GB laptop GPU (`8,188 MiB` RTX 4060 Laptop)** using **unmodified stock `llama.cpp` / Ollama** — with zero custom inference kernels and zero `704 -> 768` tensor padding.

### TL;DR — Honest Scope & OS Caveat First
- **Verified on Linux (`Bazzite`, `~0.42–0.55 GiB` OS idle VRAM) with `-ub 64`:**
  - **`26B-A4B ThinkA-6600M` (`6.4435 GiB`):** `16K q8_0` setting peaks at **`7,549–7,589 MiB` GPU-wide (`nvidia-smi memory.used`, `Offload=0`)**, **`94.05 ± 1.21 tok/s` (`llama-bench tg128`, performance profile)** / **`~88 tok/s` real streaming (`365 tok / 4.16 s`, TTFT `0.05 s`)**, Ollama `num_ctx 16384` `6,853 MiB`. **Near-16K actual prompt fill verified:** `14,001` real input tokens -> `1,158.37 tok/s` prefill, **`73.87 tok/s`** gen at ~14K fill, **`7,508 MiB`** GPU-wide peak (`Offload=0`), exact needle retrieval (`ZBR-4060-14K-PASS`), zero OOM/loop.
  - **`12B-QAT Q4_K_M` (`6.4745 GiB`):** `16K q8_0` setting peaks at **`7,712 MiB` (`Offload=0`, `31.5 tok/s`)**, Ollama `16K` `6,788 MiB`.
- **Windows 11 8GB (`1.0–1.5 GiB` WDDM baseline) is NOT yet real-silicon tested:** `16K q8_0` will likely spill into system RAM on Windows. Suggested starting settings for Windows 8GB (unverified): **`8K q8_0` or `8K–16K q4_0` + `-ub 64`**.
- **26B vs 12B Honest Trade-off (External Benchmarks):** We do **not** claim 2.18 bpw 26B matches 15.6 GiB Q4 quality. On `HumanEval FULL (N=164)`, 26B ThinkA drops **`-15.2 pp`** vs `26B Q4_K_M` (`89.6% -> 74.4%`) and sits **`-4.9 pp`** below `12B-QAT` (`79.3%`). Use **`12B-QAT` for coding/precision** and **`26B ThinkA` for `3×` faster MoE inference**.

### External Standard Benchmarks (`seed=42`, `-np 4`, unmodified `llama-server`, 95% Wilson CI)

| Model | Size | RTX 4060 8GB (`-ub 64`, Linux) | `GSM8K Direct` (`N=100`) | `GSM8K Think512` (`N=100`) | `HumanEval FULL` (`N=164`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `26B Ablit Q4_K_M` *(ref)* | `15.64 GiB` | *(>8GB)* | `92.0%` `[85.0, 95.9]` | `92.0%` `[85.0, 95.9]` | `89.6%` `[84.0, 93.4]` |
| **`12B-QAT Ablit Q4_K_M`** | **`6.47 GiB`** | **`31.5 tok/s`** (`7,712 MiB`) | **`91.0%`** `[83.8, 95.2]` | **`90.0%`** `[82.6, 94.5]` | **`79.3%`** `[72.4, 84.8]` |
| **`26B Ablit ThinkA-6600M`** | **`6.44 GiB`** | **`94.1 tok/s`** (`7,549 MiB`) | **`87.0%`** `[79.0, 92.2]` | **`89.0%`** `[81.4, 93.8]` | **`74.4%`** `[67.2, 80.5]` |
| **`26B Clean ThinkA-6600M`** | **`6.44 GiB`** | *(same layout)* | **`86.0%`** `[77.9, 91.5]` | **`85.0%`** `[76.7, 90.7]` | **`73.2%`** `[65.9, 79.4]` |

### Why It Fits Under 6.5 GiB & Upstream `llama.cpp` 4-Way `Q2_0` Findings
`Gemma-4-26B-A4B`'s `ffn_down_exps` (`7.61B` weights) has `ne[0] = 704`, which isn't divisible by `QK_K = 256` and normally falls back to `4.50 bpw` `IQ4_NL`/`Q4_0` (`+1.99 GiB`). Standard `GGML_TYPE_Q2_0` (`QK2_0 = 64`, `704 = 64 × 11`) avoids padding completely, and pinning always-active `attn_*` to `Q4_K` + shared `ffn_*` to `IQ4_NL` cured 26B's Thinking-ON collapse (`2/10 -> 10/10` closure).

We benchmarked 4 `Q2_0` encoders head-to-head on non-abliterated `26B-A4B` (`6.4435 GiB`, single-command `llama-quantize`, identical `imatrix`, unmodified `llama-perplexity` on `wikitext-2-raw` `-c 512`):
- `master` (`d=amax`): `511 s` | Mean KLD `1.8416` | Top-1 `39.86%`
- **`PR #33935` (`make_qx_quants` imatrix):** **`563 s`** | Mean KLD **`1.1386`** (`-38.2%`) | Top-1 **`50.52%`**
- **`@saim-x / #34834` (6-seed RMS ALS + ternary-safe):** `610 s` | Mean KLD `1.1490` (`-37.6%`) | Top-1 `50.38%` | `CUDA0 85/85 OK`, `CPU 85/85 OK`
- `ours` (12-seed `amax` ALS): `927 s` | Mean KLD `1.1529` (`P99 5.1731` lowest) | Top-1 `50.17%` | `CUDA0 85/85 OK`

Since `PR #33935` and `@saim-x / #34834` beat our 12-seed ALS on speed and mean KLD/PPL on this model, we did not open a duplicate PR and instead posted our 4-way real-model benchmark + `CUDA0` test results directly on [Issue `#34834`](https://github.com/ggml-org/llama.cpp/issues/34834#issuecomment-8251825274) (cross-linked on [PR `#33935`](https://github.com/ggml-org/llama.cpp/pull/33935#issuecomment-8251825731)).

### Links
- **HF Collection (Both Repos):** `https://huggingface.co/collections/kuxxnai/gemma-4-8gb-vram-gguf-suite-26b-a4b-and-12b-qat-6b364255679adafff2575de9`
- **26B-A4B HF Repo (Clean + Uncensored + Q3/Q4/Q6/Q8):** `https://huggingface.co/kuxxnai/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-GGUF`
- **12B-QAT HF Repo (Q3..Q8 ladder):** `https://huggingface.co/kuxxnai/Gemma-4-12B-QAT-Uncensored-8GB-ZBR-GGUF`
- **Code, Scripts & Raw Logs:** `https://github.com/KURENAI-beat/gemma4-8gb-zbr`

---

## 2. X (Twitter) Thread (Japanese)

**Tweet 1 (Hook + Real-Silicon Video):**
> RTX 4060 Laptop（8GB VRAM）実機で、無改造の標準 `llama.cpp` を使って **Gemma-4-26B-A4B（6.44 GiB）** を GPU 全層常駐・16K q8_0（**14,001 tok 実投入でも 7,508 MiB / 73.9 tok/s・Needle 正答**）・**約 94 tok/s（tg128 / 実ストリーミング約 88 tok/s）**で動かしました。
>
> 外部ベンチ（GSM8K / HumanEval 全164問）・Clean版・12B-QAT版・`llama.cpp` 上流向け `Q2_0` 4-way 検証まで全部公開します🧵
> *(※ Linux 8GB + `-ub 64` 実測。Windows 11 8GB は未実測のため 8K q8_0 / 16K q4_0 推奨候補)*

**Tweet 2 (Honest 26B vs 12B Trade-off):**
> 外部ベンチマーク（`GSM8K N=100`, `HumanEval FULL N=164`, `seed=42`）の結果は正直に公開します：
> - `26B Q4_K_M` (15.6 GiB 参照): GSM8K `92%` / HumanEval `89.6%`
> - **`12B-QAT` (6.47 GiB, 31.5 tok/s):** GSM8K **`91%`** / HumanEval **`79.3%`**
> - **`26B ThinkA` (6.44 GiB, 94.1 tok/s):** GSM8K **`87%` (Think512 `89%`)** / HumanEval **`74.4%`**
>
> 26B は Q4 対照より HumanEval で -15.2pt 落ちます。**精度・コード重視は 12B、`tg128` で約 3 倍高速な MoE 推論重視は 26B** と使い分けるのが現実解です。

**Tweet 3 (Technical Why + Upstream Contribution):**
> 鍵は2つ：
> ① `ne[0]=704` の `ffn_down_exps` をパディングなしで標準 `Q2_0`（ブロック64）に格納
> ② 常時活性の `attn_*`（Q4_K）と共有 `ffn_*`（IQ4_NL）を保護して Thinking 崩壊を解消
>
> 上流 `llama.cpp` 向け 4-way 比較では `PR #33935` と `@saim-x (#34834)` が自作 12-seed ALS より速く平均 KLD/PPL も優れていたため、重複 PR は出さず実モデル検証データ＋CUDA 85/85 通過ログを上流 Issue `#34834` へ投稿しました：
> https://github.com/ggml-org/llama.cpp/issues/34834#issuecomment-8251825274

**Tweet 4 (Links):**
> モデル（Clean版 & Uncensored版）と全再現スクリプト・生ログはこちら：
> - HF Collection: `https://huggingface.co/collections/kuxxnai/gemma-4-8gb-vram-gguf-suite-26b-a4b-and-12b-qat-6b364255679adafff2575de9`
> - HF 26B-A4B: `https://huggingface.co/kuxxnai/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-GGUF`
> - HF 12B-QAT: `https://huggingface.co/kuxxnai/Gemma-4-12B-QAT-Uncensored-8GB-ZBR-GGUF`
> - GitHub: `https://github.com/KURENAI-beat/gemma4-8gb-zbr`
