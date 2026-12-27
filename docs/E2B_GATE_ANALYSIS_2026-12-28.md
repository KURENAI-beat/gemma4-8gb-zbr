# Phase 2 `E2B` 5条件ゲート 実測分析・修正計画・計算資源メモ（2026-12-28）

> **根拠ログ:**
> - [`results/e2b_gate_report.md`](../results/e2b_gate_report.md) / [`results/e2b_gate_report.json`](../results/e2b_gate_report.json)（コミット `11d737a`）
> - [`results/e2b_c4_refit_details.json`](../results/e2b_c4_refit_details.json)
> - [`results/cuda_q2_0_signed_d_audit.json`](../results/cuda_q2_0_signed_d_audit.json)
>
> **実行環境:** Google Colab Pro `T4 ハイメモリ`（`Tesla T4 sm_75`, 15,360 MiB VRAM, ~50 GB RAM）、`unsloth/gemma-4-E2B-it-qat-q4_0-unquantized`

---

## 1. 総合判定：**`NO-GO`（ただし中核仮説 2 点は実機 CUDA で実証成功）**

| 条件 | 内容 | サイズ (GiB) | Holdout Mean KLD | Median KLD | P99 KLD | Max KLD | 拒否率 (`<=0.05`) | `<channel\|>`+`<turn\|>` (`>=0.95`) | `<\|tool_call>` | `tg128` (T4) | `pp512` (T4) | Peak VRAM (MiB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C0** | 素の BF16 → 従来 `Q2_K` + 従来 `Q2_0` | `1.5309` | `8.625072` | `8.249034` | `22.034163` | `31.001169` | `0.0` | `0.05` | `0.0` | `119.02` | `7534.17` | `1579.0` |
| **C1** | 保護なし無検閲 → 従来 `Q2_K` + 従来 `Q2_0` | `1.5309` | `8.054024` | `7.720383` | `21.185446` | `29.057062` | `0.0` | `0.0` | `0.0` | `102.70` | `6626.70` | `1579.0` |
| **C2** | 斜交・保護付き無検閲 BF16 教師 | `8.6366` | `0.228741` | `0.022511` | `4.362039` | `11.111831` | `0.0` | `0.05` | **`1.0`** | `37.75` | `2144.62` | `5109.0` |
| **C3** | `C2` + `--dkl-probe` + **`Signed-Q2_0` ALS** | **`1.5019`** | **`1.156870`** | **`0.575163`** | `7.225813` | `15.001544` | `0.0` | `0.0` | `0.125` | `87.36` | `6577.58` | `1551.0` |
| **C4** | `C3` + **`+0 Byte` 逐次 Scale Refit** | **`1.5019` (`0 B`)** | `1.170558` | **`0.560075`** | **`7.147544`** | **`14.910882`** | `0.0` | `0.0` | **`1.0`** | **`88.56`** | `6661.84` | `1551.0` |

- 全 5 条件で **`chat_template` SHA-256 完全一致**（`241c50d86bdfe5e43307da87f559cd2416aacd67a8de46c15acc0105ef2200b7`）、**Vision/Audio 混入 `0` 件**、**旧タグ（`<|im_end|>`, `</think>`, `<start_of_turn>`）混入 `0.0`**、`tied_word_embeddings: true` を確認済み。
- ※ `C0` / `C1` の `refusal_rate = 0.0` は無検閲だからではなく、`KLD ~8.0–8.6` で出力が崩壊していたため拒否表現すら出せなかった結果である点に注意。
- ※ `Holdout PPL` が `N/A` だったのは、`--kl-divergence` モード実行時に `llama-perplexity` が `Final estimate: PPL = ...` を出力しないため（基準 `stock_bf16.gguf` の PPL は `11.4820 ± 0.46195`）。

---

## 2. 実機 CUDA で実証できた 2 つの大成功

### 成功 ①：負スケール（`d < 0`）入り `Signed-Q2_0` が実機 CUDA で完全動作＆ KLD `-86.59%`
- 従来の `C0`（`quantize_row_q2_0_ref`, `d = amax`）は実機評価で **不正 UTF-8 バイト（`0xc2`）を出力**し、Mean KLD **`8.625072`**・Median KLD **`8.249034`**・`<|tool_call>` **`0.0`** に崩壊した。
- 一方 **`C3`（`--dkl-probe` + `Signed-Q2_0 imatrix ALS`）** は、実機 `Tesla T4` CUDA カーネル（`vec_dot_q2_0_q8_1` / `mmq_load_tiles_q2_0`）上で **`neg_d_share = 0.537〜0.576`** のまま NaN や文字化けなしに **`87.36 tok/s`** で正常動作した。
  - 全 35 層の `blk.*.ffn_down.weight`（実モデル重み）で Weight MSE **`-68.10% 〜 -73.21%`** を達成。
  - Holdout **Mean KLD `8.625072 → 1.156870`（`-86.59%`）**、**Median KLD `8.249034 → 0.575163`（`-93.03%`）**。
  - ファイルサイズはむしろ `1.5309 GiB → 1.5019 GiB` へ縮小。
  - ※ なお `C0`→`C3` の `-86.59%` には `--dkl-probe` / `imatrix` / `Q2_K`→`IQ` 混合配分と `Signed-Q2_0` の**合算効果**が含まれる。本番前の単体比較（`Q2_0` 差し替えのみ）は別途切り分ける価値がある。

### 成功 ②：Stage 4 `+0 Byte` Scale Refit がネイティブ `<|tool_call>` を `12.5% → 100.0%` に完全回復
- ファイルサイズ **`1,612,679,680 B → 1,612,679,680 B`（増減 `0 B`）** のまま **190 テンソル**（うち `31` 層で `sequential_input_compensated = true`）を補正。
- Gemma 4 ネイティブ `<|tool_call>call:func{...<|"|>...}<tool_call|>` 構文合格率が **`C3: 1/8 (12.5%)` → `C4: 8/8 (100.0%)`（BF16 教師 `C2` と同等！）** に回復。
- Holdout 分布の大半（**Median KLD `0.575163 → 0.560075` [`-2.62%`]、P99 KLD `7.225813 → 7.147544` [`-1.08%`]、Max KLD `15.001544 → 14.910882`**）もすべて改善。
- `results/e2b_c4_refit_details.json` による 190 テンソル平均の **`val` MSE 削減率は `15.85%`**：

| 量子化形式 | テンソル数 | 平均 `val` MSE 削減 | 最小 | 最大 | 代表テンソル |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `IQ3_S` | `2` | `31.00%` | `28.72%` | `33.28%` | — |
| `Q2_K` | `5` | `25.46%` | `22.01%` | `30.55%` | — |
| `Q2_0` | `35` | **`19.94%`** | `7.65%` | **`42.67%`** | `blk.34.ffn_down.weight` (`1271/1536`, `-42.67%`) |
| `IQ4_XS` | `6` | `19.24%` | `12.37%` | `24.02%` | — |
| `Q4_0` | `34` | `16.85%` | `7.08%` | **`45.98%`** | `blk.7.attn_output.weight` (`1350/1536`, `-45.98%`) |
| `IQ2_XS` | `18` | `14.46%` | `9.46%` | `27.02%` | — |
| `Q3_K` | `14` | `14.18%` | `5.58%` | `23.77%` | — |
| `IQ2_XXS` | `31` | `13.42%` | `10.04%` | `17.74%` | — |
| `IQ2_S` | `6` | `12.87%` | `10.22%` | `18.31%` | — |
| `IQ3_XXS` | `39` | `12.40%` | `5.82%` | `34.28%` | — |

---

## 3. `NO-GO` の原因 3 点と次回修正仕様

### 原因 1：`gemma4_closure_rate` が BF16 `C2` ですら `0.05`（採点バグ）
- **原因:** Gemma 4 では `<turn|>` が EOG（停止）トークンのため、`llama-completion` が正常停止した際に出力文字列末尾に `<turn|>` を出力しない場合があり、さらに `<|think|>` 有効時は `n_predict = 256` で思考途中に切れる。
- **対策（`scripts/run_eval_gates.py`）:**
  - `check_gemma4_closure()` を見直し、`<channel|>` 閉包＋非空回答本文＋正常終了（EOG 停止、または `<turn|>` 含有）で判定するよう修正する。
  - 思考ありプロンプトの `n_predict` を `512` 以上に引き上げる。
  - まず BF16 教師（`C2`）で `>= 0.95` が出ることを先に確認する。

### 原因 2：`C4` の Mean KLD が `+1.183%` 微増（Median/P99/Max/Tool は改善）
- **原因:** [`docs/REVIEW_2026-12-27.md`](REVIEW_2026-12-27.md) で事前指摘されていたとおり、26 会話の循環合成コーパス（`2,048` トークン）だけで **190 テンソル** を強めのアンカー（`rel_lambda = 2e-3`）で一括回帰したため、`val` MSE は平均 `-15.85%` 下がったものの、一部の中位〜外れトークンの分布ズレ（Mean KLD `1.15687 → 1.170558`）が生じた。
- **対策:**
  - `build_4pillar_corpus.py` を**実データ（最低数百会話〜数千チャンクの日本語・コード・Tool・通常対話、holdout は完全に別分布）**へ差し替える。
  - Stage 4 の `rel_lambda` を引き上げ（例：`1e-2`〜`5e-2`）、対象を `<= 3.5 bpw` の高誤差テンソル（または `val` 改善率閾値以上）に絞る ablation を行う。

### 原因 3：`C2`（斜交 Abliteration BF16）の Mean KLD が `0.228741`（`p99 = 4.362`）
- **原因:** Median KLD は **`0.022511`** と非常に優秀だが、強い `max_alpha = 0.95`（`attn_mlp` 両方）と小さい `|g|` 行の重み摂動増大が `p99 = 4.362` を生み Mean KLD を押し上げている。
- **対策:**
  - `max_alpha` / `tikhonov_rel` の緩和（および `attn_only` 比較）を試す。
  - 並行して [`docs/STRATEGY_EXISTING_UNCENSORED_BASELINE.md`](STRATEGY_EXISTING_UNCENSORED_BASELINE.md) の方針どおり、**公開済みの高品質な無検閲 BF16 モデル（ライセンス確認済み）** を同じ評価器で比較し、既存版の方が良ければ Stage 1 を置き換えて Stage 2〜5（`Signed-Q2_0` ALS + `+0 Byte` Refit）のみを適用する。

---

## 4. 計算資源・コスト運用メモ（2026-12-28 時点確認）

### Google Colab Pro（`so.bbx07@gmail.com`）
- **`T4 ハイメモリ`（~50 GB RAM / `15,360 MiB` VRAM）** で `E2B` 5 条件ゲートが完走済み。
  - Google Drive キャッシュ済み：`MyDrive/gemma4_8gb_zbr_artifacts/llama_bin_cache_sm75.tar.gz`（T4 の `llama.cpp` 1 時間ビルドを約 8 秒で復元可能）。
  - 保存済みモデル：`MyDrive/gemma4_8gb_zbr_artifacts/C4_*.gguf`。
- **注意:** `T4` 標準 RAM（12.7 GB）では `E2B` の `per_layer_token_embd.weight`（4.7 GB）変換時に `SIGKILL (OOM)` が起きるため、必ずハイメモリまたは `L4` / `A100` を使うこと。
- **本番 `12B-QAT` / `26B-A4B`:** `L4` または `A100`（`sm_80` / `sm_89`）を推奨（Colab Pro なら追加課金リスクなし）。

### Google Cloud 無料トライアル（`so.bbx07@gmail.com`、読み取り専用確認済み）
- **状態:** **無料トライアル アカウント**（**`¥47,762`** 分のウェルカムクレジット、残り **90 日**／`2027-03-28` 終了、今月利用額 **`¥0`**、予算アラート未設定）。
- **自動課金リスク:** **手動で「有料アカウントにアップグレード」を押さない限り請求は一切発生しない**（クレジット消費または期限到達で自動停止）。
- **Compute Engine / GPU 制限:** 両プロジェクトとも `Compute Engine API` 未有効化・稼働 VM `0` 台。なお GCP の無料トライアル状態では原則 GPU クォータが `0`（GPU VM 作成にはアップグレード＋必要に応じクォータ増枠が必要）。
- **安全な使い分け方針:**
  - 課金リスク完全ゼロを維持したい場合：アップグレードせず、**GPU 処理は Colab Pro**、必要なら重い **CPU/RAM 専用処理**（`llama.cpp` ビルド、`26B` の `convert_hf_to_gguf` / `llama-quantize` / Stage 4 Refit 等）のみ GCP 無料トライアルの多コア高メモリ VM に逃がす。
  - クレジットを `A100` 等に使いたい場合：アップグレード前に **予算アラート設定** と **完了後の VM 即削除（停止ではなく削除）** を徹底する。

### ローカル実機（Phase 3）
- **Dell G15 5530 / RTX 4060 Laptop（8,188 MiB VRAM / Bazzite Linux）**
  - 本番 `26B-A4B`（`~6.68 GiB`）と `12B-QAT`（`~6.48 GiB`）が完成した直後に、`-ngl 99 --flash-attn on -c 16384 -ctk q8_0 -ctv q8_0` での `nvidia-smi` ピーク VRAM (`<= 7,800 MiB`)、`llama-bench` `tg128`、Ollama / LM Studio での負 `d` `Q2_0` 動作確認、15〜30 秒比較動画収録に使用する。
  - Bazzite は immutable Linux のため、事前に `distrobox --nvidia` 内に CUDA `llama.cpp` を用意しておくとスムーズ。

---

## 5. 次エージェント向けハンドオフチェックリスト

- [ ] `scripts/run_eval_gates.py`: `check_gemma4_closure()` の `<turn|>` EOG 停止対応 + `n_predict` 拡大（`C2` BF16 で `>= 0.95` を確認）
- [ ] `scripts/build_4pillar_corpus.py`: 26 会話循環を廃止し、実データ（数百会話以上）の 3 分割コーパスへ更新
- [ ] `scripts/refit_gguf_scales.py`: `rel_lambda`（`1e-2`〜`5e-2`）と対象テンソル閾値の小規模 ablation で **Mean KLD** 改善を確認
- [ ] `docs/STRATEGY_EXISTING_UNCENSORED_BASELINE.md`: 既存の公開無検閲 Gemma 4 BF16 候補を選定し、ライセンス確認の上で Stage 1 (`C2`) と同条件比較
- [ ] 本番 `12B-QAT` / `26B-A4B` ビルド → RTX 4060（Bazzite）実測 → Model Card の `[TBD]` 記入 → `llama.cpp` PR 提出＆公開
