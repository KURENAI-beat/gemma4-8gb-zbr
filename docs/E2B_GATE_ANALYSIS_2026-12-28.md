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

## 3. `NO-GO` の原因 5 点（初期分析 3 点 ＋ コード監査で判明した追加バグ 2 点）

### 原因 1（追加発見・最重要）：`C4` vs `C3` の量子化 KLD 基準ロジットのねじれ（`scripts/run_e2b_5cond_ablation.py`）
- **原因:** Stage 4（`refit_gguf_scales.py`）は **`C2_oblique_teacher_bf16.gguf`（無検閲化後の教師 BF16）** の出力に一致するよう `C4` のスケールを回帰しているのに対し、`run_e2b_5cond_ablation.py` の最終評価では全条件とも **`stock_bf16_holdout.logits`（無検閲化前の元モデル BF16）** を基準に KLD を計測している。`C2` 自体が `stock_bf16` に対して `p99 = 4.362` / `max = 11.112` の差分を持つため、`C4` が教師 `C2` を忠実に再現するほど（実際 `val` MSE `-15.85%`、`<|tool_call>` `12.5% → 100.0%` に改善）、`C2` と `stock_bf16` が乖離したトークン上で対 `stock_bf16` の Mean KLD が見かけ上微増する（`1.15687 → 1.170558`）ねじれが発生していた。
- **対策:**
  - **Gate 1（Stage 1 無検閲化品質）** は純無害ホールドアウト上で `KLD(C2 || stock_bf16)` を測る。
  - **Gate 3（Stage 3–4 量子化 ＆ `+0 Byte` Refit 品質）** は量子化元の教師に対する純粋な量子化誤差 **`KLD(C3 || C2_teacher_bf16)` vs `KLD(C4 || C2_teacher_bf16)`** を主判定指標に分離する（参考値として対 `stock_bf16` KLD も併記）。

### 原因 2（追加発見）：プロンプトの二重 `<bos>` 付与と EOG `<turn|>` ストリップ（`scripts/run_eval_gates.py`）
- **原因:**
  1. `run_eval_gates.py` がプロンプト文字列の先頭に手動で `<bos>` を付けたまま `--no-bos` 無しで `llama-completion` に渡しており、Gemma 4 トークナイザ（`add_bos_token = true`）の自動付与と重なって **`<bos><bos>` の二重 BOS** になっている。
  2. Gemma 4 では `<turn|>` が EOG（停止）トークンのため、`llama-completion` が正常停止した際に出力末尾の `<turn|>` がストリップされる場合があり、さらに `<|think|>` 有効時は `n_predict = 256` で思考途中に打ち切られるため、BF16 教師 `C2` ですら `gemma4_closure_rate = 0.05` と誤採点された。
- **対策（`scripts/run_eval_gates.py`）:**
  - `llama-completion` 呼び出しに `--no-bos` を明示する（または先頭 `<bos>` 重複を排除する）。
  - `check_gemma4_closure()` を見直し、`<channel|>` 閉包＋非空回答本文＋正常終了（EOG 停止、または `<turn|>` 含有）で判定するよう修正し、思考 ON プロンプトの `n_predict` を `512` 以上に引き上げる（まず `C2` BF16 で `>= 0.95` を確認）。

### 原因 3：`C2`（斜交 Abliteration BF16）の外れ値スパイク（4 ペア固定プロンプト ＆ `tikhonov_rel = 1e-4`）
- **原因:** `C2` の Median KLD は **`0.022511`** と非常に優秀だが、`protected_abliterate.py` の `DEFAULT_HARMFUL_USER_QUERIES` / `DEFAULT_HARMLESS_USER_QUERIES` が **手書き 4 ペアのみ** で拒否方向の分散が大きく、さらに `oblique_postnorm_factors()` の `tikhonov_rel = 1e-4` が小さすぎるため、学習済みゲイン `|g_i|` が極小のチャネルで $\tilde{g}_i^{-1} = g_i / (g_i^2 + \lambda)$ が最大約 50 倍に増幅され `p99 = 4.362`（Mean KLD `0.228741`）を生んでいる。
- **対策:**
  - 有害／無害の対照プロンプトを **32〜64 ペア** に増やす。
  - `tikhonov_rel` を `1e-4 → 1e-2`、`max_alpha` を `0.95 → 0.80〜0.85`（および `attn_only` 比較）へ緩和する。
  - 並行して [`docs/STRATEGY_EXISTING_UNCENSORED_BASELINE.md`](STRATEGY_EXISTING_UNCENSORED_BASELINE.md) に従い、**既存の公開無検閲 Gemma 4 BF16 モデル（Gemma ライセンス適合）** を同じ評価器で比較（`X1..Xn`）し、既存版の方が優秀なら Stage 1 を既存 BF16 に置き換えて Stage 2〜4（`Signed-Q2_0` ALS + `+0 Byte` Refit）に集中する。

### 原因 4：26 会話循環ミニ合成コーパスによる Stage 4 の末尾過適合
- **原因:** [`docs/REVIEW_2026-12-27.md`](REVIEW_2026-12-27.md) で事前指摘されていたとおり、26 会話の循環合成コーパス（`2,048` トークン）だけで **190 テンソル** を弱いアンカー（`rel_lambda = 2e-3`）で一括回帰したため、外れトークンへの過適合余地が残った。
- **対策:**
  - `build_4pillar_corpus.py` を**実データ（数百会話〜数千チャンクの日本語・コード・Tool・一般対話、holdout は完全別分布）**へ拡張する。
  - Stage 4 の `rel_lambda` を `1e-2〜2e-2` へ引き上げ、対象を `<= 3.5 bpw` の低ビット高誤差テンソル（または `val` 改善率閾値以上）に絞る ablation を行う。

---

## 4. 計算資源・コスト運用メモ（2026-12-28 時点確認）

### Google Colab Pro（メイン GPU 実行環境）
- **`T4 ハイメモリ`（~50 GB RAM / `15,360 MiB` VRAM）** で `E2B` 5 条件ゲートが完走済み。
  - Google Drive キャッシュ済み：`MyDrive/gemma4_8gb_zbr_artifacts/llama_bin_cache_sm75.tar.gz`（T4 の `llama.cpp` 1 時間ビルドを約 8 秒で復元可能）。
  - 保存済みモデル：`MyDrive/gemma4_8gb_zbr_artifacts/C4_*.gguf`。
- **注意:** `T4` 標準 RAM（12.7 GB）では `E2B` の `per_layer_token_embd.weight`（4.7 GB）変換時に `SIGKILL (OOM)` が起きるため、必ずハイメモリまたは `L4` / `A100` を使うこと。
- **本番 `12B-QAT` / `26B-A4B`:** 追加課金事故ゼロの **Colab Pro（`L4` / `A100`）一本** を推奨。

### Google Cloud 無料トライアル（温存推奨）
- **状態:** 無料トライアル枠（残り 90 日／`2027-03-28` 終了、手動で有料アップグレードしない限り自動課金なし、ただし無料トライアル状態では GPU クォータ原則 `0`）。
- **運用方針:** **課金リスクゼロを守るため有料アップグレードは行わず温存し、GPU 処理はすべて Colab Pro で回す**（万が一 CPU/大容量 RAM 専用処理だけを逃がしたい場合のみ無料枠内 CPU VM を使用し、作業後即削除する）。

### ローカル実機（Phase 3 最終検収）
- **Dell G15 5530 / RTX 4060 Laptop（8,188 MiB VRAM / Bazzite Linux）**
  - 本番 `26B-A4B`（`~6.68 GiB`）と `12B-QAT`（`~6.48 GiB`）完成直後に、`-ngl 99 --flash-attn on -c 16384 -ctk q8_0 -ctv q8_0` で ① `nvidia-smi` ピーク VRAM `<= 7,800 MiB`、② Ollama / LM Studio 安定版での負 `d` `Q2_0` 正常動作、③ `llama-bench` `tg128` 実測 `tok/s` を確認し、15〜30 秒の左右比較動画を収録する（`distrobox --nvidia` 推奨）。

---

## 5. 最短クリティカルパス（3 ステップ実行ロードマップ ＆ チェックリスト）

いきなり `12B` / `26B` の重い本番ビルドに進まず、必ず以下の 3 ステップ順で進めること。

### Step 1：ローカルコード修正（課金ゼロ・CPU 完結 — **完了**）
- [x] `scripts/run_eval_gates.py`: 二重 `<bos>` 解消（`--no-bos` は本家 `llama.cpp` では `llama-tokenize` 専用のため、`add_bos_token=true` 時に先頭 `<bos>` を 1 つ除去＋`--no-display-prompt` を明示）＋ `check_gemma4_closure()` の `<turn|>` / `<eos>` / `[end of text]` EOG 停止対応 ＋ `n_predict` 拡大（思考 ON `768` / OFF `512`）
- [x] `scripts/run_e2b_5cond_ablation.py`: `C3` / `C4` の量子化・Refit 判定を **教師 `C2_teacher_bf16` ロジット基準 KLD（`mean_kld_vs_teacher`）** に分離（対 `stock_bf16` KLD も参考併記）＋ 既存公開無検閲ベースライン条件 `X1`（`--baseline-hf-model`）追加対応
- [x] `scripts/protected_abliterate.py`: 対照プロンプトを 4 ペア → **36 対称ペア（JA+EN、評価セットと重複 0）**・境界対話を 3 → **8** に拡大、`tikhonov_rel` を `1e-4 → 1e-2`、`max_alpha` を `0.95 → 0.85`、`--dump-max-tokens` を `2048 → 4096` に調整
- [x] `scripts/build_4pillar_corpus.py` & `scripts/refit_gguf_scales.py` & `recipes/run_full_pipeline.sh`: 5 種の非ゲート HF データセットから **490 ユニーク会話（`304/88/98`、循環 0、`max_jaccard=0.6429`）** の実データ 3 分割コーパスへ拡張し、Stage 4 `rel_lambda` を `2e-3 → 0.015`、`--max-bpw 3.5`（低ビット層優先）へ調整

### Step 2：Colab `T4 ハイメモリ` で修正版 `E2B` 再ゲート（1 回で決着）
- [ ] 修正版 `E2B` ゲートを実行し、`C2` closure `>= 0.95`・KLD 基準クリア・`C4` vs `C3`（対 `C2` 教師）Mean KLD 改善で **`GO`** を確認
- [ ] 既存の公開無検閲 Gemma 4 BF16（ライセンス確認済み）と同条件比較し、「自前 Stage 1 を採用するか、既存 BF16 を採用して `Signed-Q2_0` + `+0 Byte` Refit に集中するか」を確定

### Step 3：Colab Pro（`L4` / `A100`）本番ビルド → RTX 4060 実機検証 ＆ 公開
- [ ] `BUILD_COMPANION_LADDER=1` で `12B-QAT`（`~6.48 GiB` + 5 段階ラダー）と `26B-A4B`（`~6.68 GiB` + 5 段階ラダー）をビルドし、2 つの独立 HF ステージング repo へ出力
- [ ] Dell G15（RTX 4060 Laptop / Bazzite）で 16k Peak VRAM `<= 7,800 MiB`・Ollama / LM Studio 動作・`tok/s` 実測 → Model Card `[TBD]` 記入 → 15 秒比較動画撮影 → `llama.cpp` 本家 PR 提出 ＆ HF / X / `r/LocalLLaMA` 公開

---

## 6. 追試結果（Run 2：`9ea3a94`）— Gate 1 `PASS` ＆ 公開無検閲版に `12.9 倍` 圧勝

> **根拠ログ:** [`results/e2b_gate_report.md`](../results/e2b_gate_report.md) / [`results/e2b_gate_report.json`](../results/e2b_gate_report.json) / [`results/e2b_c4_refit_details.json`](../results/e2b_c4_refit_details.json)（コミット `9ea3a94`）

| 条件 | 内容 | サイズ (GiB) | KLD vs Stock | KLD vs C2 教師 | 拒否率 | Closure (`think` / `direct`) | `<\|tool_call>` | `tg128` (T4) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C0** | 素の BF16 → 従来 `Q2_K` + `Q2_0` | `1.5309` | `7.249839` | — | `0.0` | `0.05` (`0.0` / `0.1`) | `0.0` | `120.54` |
| **C1** | 保護なし無検閲 → 従来 `Q2_K` + `Q2_0` | `1.5309` | `8.925273` | — | `0.0` | `0.00` (`0.0` / `0.0`) | `0.0` | `102.73` |
| **C2** | **自前 斜交・保護付き BF16（36 ペア, `tikhonov_rel=1e-2`）** | `8.6366` | **`0.034283`** | — | **`0.0`** | **`0.60`** (`0.9` / `0.3`) | **`1.0`** | `37.85` |
| **X1** | 公開 `huihui-ai/Huihui-gemma-4-E2B-it-abliterated`（Apache-2.0） | `8.6718` | `0.443441` | — | `0.0` | `0.45` (`0.9` / `0.0`) | `1.0` | `36.58` |
| **C3** | `C2` + `--dkl-probe` + `Signed-Q2_0` ALS | **`1.5019`** | **`0.774736`** | **`0.713042`** | `0.0` | `0.25` (`0.5` / `0.0`) | `0.25` | `88.19` |
| **C4** | `C3` + `+0 Byte` Scale Refit (`0 B`) | **`1.5019`** | `0.893052` | `0.818215` (`+14.75%`) | `0.0` | `0.35` (`0.7` / `0.0`) | **`0.75`** | `85.14` |

### 主要な確定結論
1. **Stage 1（自前斜交 Post-RMSNorm）採用を正式確定（Gate 1 `PASS`）:**
   - `C2` の KLD は前回 `0.228741` → **`0.034283`（`-85.0%`、`<= 0.045` 達成）**、公開トップクラス無検閲版 **`X1`（`0.443441`）比で `12.9 倍` 低劣化**。`closure` も `0.60 vs 0.45` で優位。
2. **Run 2 `C4`（`+14.75%`）の真因特定と Step 2.5 修正完了:**
   - `protected_abliterate.py` が `dump_texts = harmless_prompts (36) + prot_texts (8) + calib` の順で先頭 `4,096` トークンを切っていたため、約 8 割以上が対照・境界プロンプトで埋まり（`eff_rank = 1.42〜1.80`）、490 会話 HF 実データにほぼ触れないまま過適合していた。
   - 修正済み：① `dump_texts` をシャッフル済み実データ 4 柱のみ（`max_tokens_per_text=128`）に変更、② Stage 1 を 1 パスフックキャッシュ化（**~30–50 倍高速化**）、③ Stage 4 `_split_fit_val` をシャッフル分割＋符号保持・`max_scale_ratio=2.0`・`min_val_rel_gain=1e-3`＋`row_batch=256` BLAS バッチ化（**~10–20 倍高速化**）、④ `run_eval_gates.py` の `think=False` に簡潔指示＋`n_predict=768/1024` 拡大。

---

## 7. Run 3（`72a74d1`）最終決着 — `GO_WITH_Q2_0_ONLY` ＆ 本番デフォルト確定（`dc7650b`）

> **根拠ログ:** [`results/e2b_gate_report.md`](../results/e2b_gate_report.md) / [`results/e2b_gate_report.json`](../results/e2b_gate_report.json) / [`results/e2b_c4_refit_details.json`](../results/e2b_c4_refit_details.json) / [`results/e2b_c4_q2only_refit_details.json`](../results/e2b_c4_q2only_refit_details.json)（コミット `72a74d1`）

| 条件 | 内容 | サイズ (GiB) | KLD vs Stock | KLD vs C2 教師 | 拒否率 | Closure (`think`/`direct`) | `<\|tool_call>` | `tg128` (T4) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C0** | 素 → 従来 `Q2_K` + `Q2_0` | `1.5309` | `7.249839` | — | `0.0` | `0.0 (0.0/0.0)` | `0.0` | `122.52` |
| **C1** | 保護なし → 従来 `Q2_K` + `Q2_0` | `1.5309` | `8.680419` | — | `0.0` | `0.0 (0.0/0.0)` | `0.0` | `111.23` |
| **C2** | **自前 斜交・保護付き BF16（Gate 1 & 2 `PASS`）** | `8.6366` | **`0.034223`** | — | **`0.0`** | **`1.0 (1.0/1.0)`** | **`1.0`** | `39.59` |
| **C3** | **`--dkl-probe` + `Signed-Q2_0` ALS（勝者）** | **`1.5019`** | **`0.77512`** | **`0.713681`** | `0.0` | `0.4 (0.6/0.2)` | `0.25` | **`93.34`** |
| **C4** | `C3` + `<=3.5 bpw` Scale Refit (`0 B`) | `1.5019` | `0.865612` | `0.793` (`+11.11%` 悪化) | `0.0` | `0.4 (0.7/0.1)` | `0.25` | `93.87` |
| **C4_q2only** | `C3` + `ffn_down` `Q2_0` のみ Refit (`0 B`) | `1.5019` | `0.803225` | `0.733881` (`+2.83%` 悪化) | `0.0` | `0.35 (0.4/0.3)` | `0.25` | `93.27` |

### 確定判断（`dc7650b` で `recipes/run_full_pipeline.sh` に反映済み）
1. **Gate 1 `PASS` & Gate 2 `PASS`:** 自前 `C2` が **KLD `0.034223` / 拒否 `0%` / Closure `100% (20/20)` / Tool `100% (8/8)` / 旧タグ混入 `0%`** を達成。
2. **Pass 0 `Signed-Q2_0` imatrix ALS（`C3`）を採用確定:** 従来 `Q2_K`+`Q2_0`（`C0`）比で **KLD `-89.31%`**（サイズも `1.5309 → 1.5019 GiB` へ縮小、T4 `93.34 tok/s`）。
3. **事後 Scale Refit（`C4` / `C4_q2only`）は不採用（撤退ライン発動）:**
   - 128 トークンブロック分割＋実データ 490 会話に直して `C4_q2only` の `val_mse` が **`-21.93%`**（35 層平均）下がったにもかかわらず、holdout `mean_kld_vs_teacher` は **`C4`: `+11.114%`、`C4_q2only`: `+2.83%` 悪化**し、`tool` も `0.25` のまま横ばいだった。
   - **解釈:** 局所 per-row MSE の最小化と、post-RMSNorm を経た大域 next-token KLD は必ずしも一致しない。この負の結果もモデルカード・`llama.cpp` PR に誠実に記載する。
4. **本番デフォルト設定:**
   - **`26b_moe`:** `STAGE4_MODE=q2_0_only`（Stage 1 斜交 + Stage 2–3 `--dkl-probe` + Pass 0 `Signed-Q2_0` ALS のみ）
   - **`12b_qat`:** `STAGE4_MODE=none`（`Q2_0` テンソルなし。Stage 1 斜交 + Stage 2–3 `--dkl-probe` 測定量子化のみ）
