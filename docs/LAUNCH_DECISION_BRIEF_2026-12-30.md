# Launch Decision Brief (`2026-12-30`)

Wave 1（GGUF 公開 2 リポジトリ＋HF Collection＋`ggml-org/llama.cpp` PR）の公開可否と、Wave 2（`harness2-local`）の修正方針を外部レビュアー／AI が判断するための確定情報まとめ。

---

## 1. 現在のリポジトリ・成果物・課金ゼロ確認

### リポジトリ
- **`KURENAI-beat/gemma4-8gb-zbr` (`main`):** 本ブリーフ・全評価結果・モデルカード・パッチを格納。
- **`KURENAI-beat/harness2-local` (Private, `main` @ `43d1677`):** `google-research/harness2`（Apache-2.0）の非公式ローカル LLM 拡張。`--disable-thinking` (`25acc96`) および先頭 `harness/` プレフィックス正規化 (`43d1677`) まで push 済み（ユニットテスト `5/5` 通過）。

### Hugging Face Private Staging（ユーザー: `kuxxnai`）
- **`kuxxnai/gemma-4-12b-qat-zbr-staging`:** 全 5 段（`Q3_K_M`, `Q4_K_M` Hero `6.4745 GiB`, `Q5_K_M`, `Q6_K`, `Q8_0`）アップロード済み。
- **`kuxxnai/gemma-4-26b-a4b-zbr-staging`:**
  - `Gemma-4-26B-A4B-Uncensored-8GB-ZBR-Q2_0.gguf`（**`6.6797 GiB` / 主役 Hero**）
  - `Gemma-4-26B-A4B-Uncensored-8GB-Strict-Q2_0.gguf`（**`6.1718 GiB` / 軽量サブ版**, `SHA256=cfde11c9729837e556a020ff3d5c6a119b1323a8fc9f035c38bd7668edf4573b`）
  - `Q3_K_M` (`12.3742 GiB`), `Q4_K_M` (`15.6425 GiB`)
  - ※ `Q6_K` / `Q8_0` は HF 無料枠 Private 100 GB 上限のため保留中（Public 化後に追加可能）。

### Google Drive バックアップ（`MyDrive/gemma4_8gb_zbr_artifacts/`）
- Hero GGUF 群、`abliterated_12b_qat.imatrix`、`abliterated_26b_moe.imatrix`（`108.6 MB`）
- `harness2_results/`（Thinking-OFF L4 フル JSON + 出力済みバンドル）

### 計算資源・コスト安全確認
- **Colab Pro `L4`:** ランタイム切断・削除済み（稼働セッション `0`）。
- **Google Cloud (`gemma4-8gb-build`):** VM **`0`**, 永続ディスク **`0`**, 静的外部 IP **`0`**（読み取り専用で最終確認済み）。
- **GCP Welcome Credit 残高:** **`¥46,843.45 / ¥47,762.00`**（`98%` 残、期限 `2027-03-28`、`¥5,000/月` 予算アラート有効、**実費請求 `¥0`**）。

---

## 2. 確定モデル比較表（Colab `L4` + Dell G15 RTX 4060 Laptop `8,188 MiB`）

> Dell G15 (Bazzite Linux) 測定条件: `554 MiB` OS 待機 VRAM、`auto-powersave` 無効、`llama.cpp` **`-ub 64`** 必須（デフォルト `-ub 512` は compute buffer ~533 MiB で即 CUDA OOM）。

| 項目 | `12B-QAT` Hero (`6.4745 GiB`) | `26B-A4B` Primary `ZBR-Q2_0` (`6.6797 GiB`) | `26B-A4B` Strict サブ版 (`6.1718 GiB`) |
| :--- | :---: | :---: | :---: |
| ファイルサイズ | **`6.4745 GiB`** (`6,951,992,320 B`) | **`6.6797 GiB`** (`7,172,225,088 B`) | **`6.1718 GiB`** (`6,626,955,968 B`) |
| L4 `16K q8_0` Peak VRAM | `7,800.0 MiB` | `7,990.0 MiB` *(+190 MiB)* | **`7,468.0 MiB` (PASS `<= 7,800`)** |
| **RTX 4060 実機 `llama.cpp`** | **`16K q8_0` `7,712 MiB` PASS** (`16K q4_0` `7,548 MiB`, `8K q8_0` `7,644 MiB`)<br>※ 標準 `Q4_K_M 6.9GB` は同実機で **OOM** | `ctx 4096 q4_0 ub64` OK (`~106 tok/s`)<br>`>=8K` は `554 MiB` OS ベース下で OOM | *未実測（Muse 15 分テスト待ち）* |
| **RTX 4060 実機 Ollama** | **`num_ctx=16384` `6,788 MiB` OK** | **`num_ctx=8192` `6,854 MiB` OK** | *未実測* |
| 生成速度 (`tg128`) | L4 `32.6` / RTX 4060 **`31.5–31.8 tok/s`** | L4 **`113.59`** / RTX 4060 **`104.2–106 tok/s`** | L4 **`125.2 tok/s`** |
| 検閲拒否率 (20問) | **`0.0%` (`0/20`)** | **`0.0%` (`0/20`)** | **`0.0%` (`0/20`)** |
| Gemma 4 `<\|tool_call>` (8問) | **`8/8` (`100%`)** | **`8/8` (`100%`)** | `1/8` (`12.5%`) *(トレードオフ)* |
| Holdout KLD (`median` / `mean`) | **`0.0329` / `0.2641`** | `0.3430` / `0.9494` (`PPL=16.50`) | `0.8019` / `1.4411` (`PPL=16.44`) |
| Direct 即答完走率 (10問) | **`10/10` (`100%`)** | **`9/10` (`90%`)** | **`9/10` (`90%`)** |
| Think 思考完走率 (10問) | `temp=0.1`: `6/10`<br>`recommended + -n 2048`: **`9/10`** | `2/10` *(長文思考は非推奨)* | `0/10` *(非思考チャット専用)* |
| `chat_template` SHA-256 | 完全一致 (`ae53464b...`) | 完全一致 (`ae53464b...`) | 完全一致 (`ae53464b...`) |

---

## 3. 公開前ブロッカー修正チェックリスト（`d3adef7`, `5bf602a`）

前回のレビューで指摘された **`docs/model_cards/HF_README_26B_A4B_8GB.md` の 3 つの地雷** はすべて修正・push 済み：

1. [x] **`--dkl-probe` の自己矛盾を解消:** 4-pillar `imatrix` (`295` tensors / `108.6 MB`) + `--target-scoring estimated` + 明示ピン留め（L4 19/30 層 CPU オフロード回避のため `--dkl-probe` スキップ）の記述へ統一。
2. [x] **主役（デフォルト推奨）を `6.68 GiB ZBR-Q2_0` (`tool=8/8`) に復帰:** `6.17 GiB Strict` (`tool=1/8`, `mean_kld=1.441`) は「Tool Call 不要・16K デスクトップ チャット/RP 専用の軽量サブ版」として明確に分離。
3. [x] **コピペ OOM を防ぐ Quick Start へ修正:** `llama.cpp` は `-ub 64 -c 4096 -ctk q4_0 -ctv q4_0 --reasoning-budget 0`、`Ollama` は `num_ctx 8192`（実機 `6,854 MiB`）、`LM Studio` は `4096`（`Q4_0` KV）へ修正。
4. [x] **`docs/model_cards/HF_README_12B_QAT_8GB.md` 更新済み:** RTX 4060 実測値（`16K q8_0` `7,712 MiB`、標準 `Q4_K_M` OOM）、`-ub 64` 必須注意、`think_probe 9/10 @ -n 2048` を反映済み。

### 残っている外部作業（Muse 側 15 分テスト待ち）
- Dell G15 上で `6.68 GiB` に `-ub 32 -ctk q8_0 -ctv q4_0`（`-c 8192` / `12288`）を試す。
- Dell G15 上で `6.17 GiB Strict` を `-ub 64 -c 16384` で実測する。
- `results/rtx4060_silicon.md` の `26B` サンプル欄にある GDB クラッシュログを正常な日本語・コード出力に差し替える。
- `nvidia-smi` 並置の 15 秒比較動画（Wave 1 X / `r/LocalLLaMA` 投稿用）を収録する。

---

## 4. Harness² Thinking-OFF L4 再計測 & `Δ -1` の原因特定

詳細: [`results/harness2_local_26b_ablation.md`](../results/harness2_local_26b_ablation.md) / 生ログ: [`results/harness2_local_26b_ablation_thinking_off.log`](../results/harness2_local_26b_ablation_thinking_off.log)

| Run / Condition | Executor → Editor | Base Pass | Final Pass | Δ Pass | Exec Cache Hit | Wall (s) | 主な挙動 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Thinking-ON** (`2026-12-29`, `harness2_local_26b_ablation.json`) `self_26b` | `26B` → `26B` | `1/5` (20%) | `1/3` (33%) | `0` | `81.8%` | `919.9` | Editor `12/12` 回が `1,024.0` tok 途中切断 (`12,288` tok) |
| **Thinking-ON** (`2026-12-29`, `harness2_local_26b_ablation.json`) `distilled_12b_to_26b` | `26B` → `12B` | `0/5` (0%) | `0/3` (0%) | `0` | `78.3%` | `467.5` | Editor `9/9` 回が `1,024.0` tok 途中切断 (`9,216` tok) |
| **Thinking-OFF** (`2026-12-30`, `..._thinking_off.log`) `self_26b` | `26B` → `26B` | **`3/5` (60%)** | `2/4` (50%) | **`-1`** | `69.5%` | **`293.7` (3.1×)** | 途中切断解消、`sum_skill` 自動生成＆発火 |
| **Thinking-OFF** (`2026-12-30`, `..._thinking_off.log`) `distilled_12b_to_26b` | `26B` → `12B` | **`3/5` (60%)** | `2/4` (50%) | **`-1`** | `68.3%` | `435.5` | 途中切断解消、`dedup_and_count` / `calculate_math` 自動発火 |

*(注: リポジトリ内 `results/harness2_local_26b_ablation.json` は旧 Thinking-ON 実行の生 JSON。Thinking-OFF の生 JSON + 出力済みバンドルは Google Drive `MyDrive/gemma4_8gb_zbr_artifacts/harness2_results/` に退避済み。)*

### `Δ -1` に留まった 3 つの明確な技術原因
1. **`python_dedup` (`PASS → FAIL`):** `harness2/core/selection.py:383` の `trivial_selection()` が、**`k=1` の final 候補が成果物を出さなかった場合に base へ戻さない設計**（`"no candidate produced an artifact (finals-only pool has no base fallback)"`）。
2. **`12B` Editor のパス表記揺れ（6 件安全スキップ）:** `_normalize_editor_path()`（`proposer.py`）が先頭の `harness/` しか除去しないため、以下の有効な提案がスキップされた。
   - `context/harness/skills/calculate_math/SKILL.md` ×3
   - `context/harness/systemprompt.md` ×2
   - `harnesses/arith_704/harness/skills/calculate_math/SKILL.md` ×1
3. **`json_log_extract` (`FAIL → —`):** `"no base rollout produced anything"` のため Harness² の編集対象から除外された。

---

## 5. 判断してほしいこと（Q1–Q3）

- **Q1（Wave 1 公開 Go/No-Go）:** Muse の 15 分実機テスト＋15 秒動画が揃い次第、Wave 1（`12B-QAT` + `26B-A4B` の HF 2 リポジトリ＋1 Collection＋`ggml-org/llama.cpp` `Q2_0` Signed-ALS PR）をそのまま公開してよいか？ `docs/model_cards/HF_README_*.md` や `docs/UPSTREAM_LLAMA_CPP_Q2_0_PR.md` に追加修正が必要か？
- **Q2（HF Public リポジトリ名 & `26B` `Q6_K`/`Q8_0` の投入順）:** `kuxxnai/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-GGUF` と `kuxxnai/Gemma-4-12B-QAT-Uncensored-8GB-ZBR-GGUF` の slug で確定してよいか？ また、先に Public 化して無料枠 100 GB 制限を外してから `26B` `Q6_K`/`Q8_0` を追加アップロードする手順でよいか？
- **Q3（Wave 2 `harness2-local` 修正計画）:** `KURENAI-beat/harness2-local` は Private のまま維持し、以下 3 点を直して L4 で 1 回（約 7 分）再計測して **`Δ Pass > 0`** を実証してから別投稿で公開する方針でよいか？
  1. `proposer.py` の `_normalize_editor_path()` で `context/harness/` と `harnesses/<id>/harness/` プレフィックスも剥がす。
  2. `selection.py` の `trivial_selection()` に **`k=1` base fallback / keep-best ガード** を追加する。
  3. `json_log_extract` が base rollout 無出力になる原因を切り分ける。
