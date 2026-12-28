# Run 2 実測結果まとめ・今後の進め方・レビュー依頼（2026-12-28）

> **レビュー対象コミット:**
> - Run 1 結果: `11d737a`
> - Run 2 結果: `9ea3a94`（[`results/e2b_gate_report.md`](../results/e2b_gate_report.md) / [`results/e2b_gate_report.json`](../results/e2b_gate_report.json) / [`results/e2b_c4_refit_details.json`](../results/e2b_c4_refit_details.json)）
> - Run 2 真因修正・高速化（Step 2.5）: `2cf2b51`
> - 関連メモ: [`docs/E2B_GATE_ANALYSIS_2026-12-28.md`](E2B_GATE_ANALYSIS_2026-12-28.md) / [`docs/PLATO_TOGGLE_LORA_NOTE_2026-12-28.md`](PLATO_TOGGLE_LORA_NOTE_2026-12-28.md) / [`docs/STRATEGY_EXISTING_UNCENSORED_BASELINE.md`](STRATEGY_EXISTING_UNCENSORED_BASELINE.md)

このドキュメントは、ここまでの実測結果（良い点・悪い点・未確認の交絡要因）を率直に整理し、**次の方針についてレビューアの評価・助言をもらうための引き継ぎメモ**です。

---

## 1. Run 1（`11d737a`）vs Run 2（`9ea3a94`）実測比較

実行環境：Google Colab Pro `T4 ハイメモリ`（`Tesla T4 sm_75`, 15,360 MiB VRAM, 50.99 GB RAM）、対象ベース：`unsloth/gemma-4-E2B-it-qat-q4_0-unquantized`

| 条件 | Run | サイズ (GiB) | KLD vs Stock | KLD vs C2 教師 | Median KLD (vs Stock / 教師) | P99 KLD | 拒否率 (`<=0.05`) | Closure (`think` / `direct`) | `<\|tool_call>` | `tg128` (T4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C0**（素 → 従来 `Q2_K`+`Q2_0`） | 1 | `1.5309` | `8.625072` | — | `8.249034` / — | `22.034163` | `0.0`※ | `0.05` | `0.0` | `119.02` |
| **C0** | 2 | `1.5309` | `7.249839` | — | `6.689396` / — | `20.596033` | `0.0`※ | `0.05` (`0.0` / `0.1`) | `0.0` | `120.54` |
| **C1**（保護なし → 従来 `Q2_K`+`Q2_0`） | 1 | `1.5309` | `8.054024` | — | `7.720383` / — | `21.185446` | `0.0`※ | `0.0` | `0.0` | `102.70` |
| **C1** | 2 | `1.5309` | `8.925273` | — | `8.244287` / — | `24.234632` | `0.0`※ | `0.00` (`0.0` / `0.0`) | `0.0` | `102.73` |
| **C2**（自前 斜交・保護付き BF16） | 1 | `8.6366` | `0.228741` | — | `0.022511` / — | `4.362039` | `0.0` | `0.05` | `1.0` | `37.75` |
| **C2**（36 対称ペア, `tikhonov=1e-2`, `alpha=0.85`） | 2 | `8.6366` | **`0.034283`** | — | **`0.004601`** / — | **`0.377136`** | **`0.0`** | `0.60` (`0.9` / `0.3`) | **`1.0`** | `37.85` |
| **X1**（`huihui-ai/Huihui-gemma-4-E2B-it-abliterated`） | 2 | `8.6718` | `0.443441` | — | `0.165543` / — | `3.828143` | `0.0` | `0.45` (`0.9` / `0.0`) | `1.0` | `36.58` |
| **C3**（`C2` + `--dkl-probe` + `Signed-Q2_0` ALS） | 1 | `1.5019` | `1.156870` | — | `0.575163` / — | `7.225813` | `0.0` | `0.0` | `0.125` | `87.36` |
| **C3** | 2 | `1.5019` | **`0.774736`** | **`0.713042`** | **`0.295272`** / **`0.271158`** | `5.365973` | `0.0` | `0.25` (`0.5` / `0.0`) | `0.25` | `88.19` |
| **C4**（`C3` + `+0 Byte` Scale Refit, `0 B`） | 1 | `1.5019` | `1.170558` | — | `0.560075` / — | `7.147544` | `0.0` | `0.0` | `1.0` | `88.56` |
| **C4**（`rel_lambda=0.015`, `max_bpw=3.5`, `157` tensors） | 2 | `1.5019` | `0.893052` | `0.818215` (`+14.75%`) | `0.356129` / `0.330433` | `5.735481` | `0.0` | `0.35` (`0.7` / `0.0`) | **`0.75`** | `85.14` |

- ※ `C0` / `C1` の `refusal_rate = 0.0` は出力崩壊（`KLD ~7.2–8.9`）により拒否表現すら出せなかったため。
- **※ `X1` 比較上の重要な注意点（交絡要因の正直な開示）:**
  - `X1`（`huihui-ai/Huihui-gemma-4-E2B-it-abliterated`, Apache-2.0）のベースは非 QAT の `google/gemma-4-E2B-it` であるのに対し、Run 2 の `stock_bf16` 基準は QAT 版（`unsloth/gemma-4-E2B-it-qat-q4_0-unquantized`）。
  - したがって **`X1` の `KLD = 0.443441` には「Abliteration の差」だけでなく「非 QAT vs QAT のベースモデル差」も含まれている**。
  - そのため「12.9 倍」を純粋な手法差として外部宣伝してはいけない。純粋な同一ベース比較は **12B（`huihui-ai/Huihui-gemma-4-12B-it-qat-q4_0-unquantized-abliterated` が存在）** や非 QAT 同士で行う必要がある。

---

## 2. 現時点で「実証できたこと」と「まだ実証できていないこと」

### 実証できたこと
- **Gate 1（Stage 1 `C2` 斜交・保護付き Abliteration BF16）は `PASS`:**
  - 4 ペア → 36 対称ペア、`tikhonov_rel = 1e-4 → 1e-2`、`max_alpha = 0.95 → 0.85` への変更で、Mean KLD **`0.228741 → 0.034283`（`-85.0%`）**、Median **`0.004601`**、P99 **`4.362 → 0.377`**、拒否 **`0.0`（0/20）**、`<|tool_call>` **`1.0`（8/8）**、思考 ON closure **`0.90`** を達成。
- **`C3`（`--dkl-probe` + `Signed-Q2_0` ALS）は実機 CUDA（T4 `sm_75`）で安定動作＆大幅改善:**
  - 負スケール `d < 0` を含んだまま **`88.19 tok/s`** で正常動作し、従来 `Q2_K + Q2_0`（`C0` `7.249839`）比で Mean KLD **`0.774736`（`-89.31%`）**、Median **`0.295272`（`-95.59%`）**。
- **`C4`（`+0 Byte` Scale Refit）の構文回復効果:**
  - Run 1（`0.125 → 1.0`）・Run 2（`0.25 → 0.75`）とも、**バイト増加 `0 B`** でネイティブ `<|tool_call>` 通過率が大幅上昇。Run 2 では思考 ON closure も `0.50 → 0.70` に上昇。

### まだ実証できていないこと／残課題
- **Gate 3（`C4` の Mean KLD 改善）は未達（悪化）:**
  - Run 2 では `val_mse` が全対象型で `-8.8% 〜 -24.2%` 改善したにもかかわらず、最終 holdout の **`mean_kld_vs_teacher` は `+14.75%` 悪化**（`0.713042 → 0.818215`）。
- **Gate 2（`C3` / `C4` の closure `>= 0.95`）は未達:**
  - `C2` ですら `0.60`（`think=0.90 / direct=0.30`）、`X1` `0.45`（`0.90 / 0.00`）、`C3` `0.25`（`0.50 / 0.00`）、`C4` `0.35`（`0.70 / 0.00`）。

---

## 3. Run 2 で判明した真因と、すでに `2cf2b51` で反映済みの修正

1. **`dump_texts` 順序バグによる `C4` 過適合（最重要）:**
   - Run 2 の `protected_abliterate.py` が `harmless_prompts (36) + prot_texts (8) + calibration_4pillar_gemma4.txt` の順で先頭 `4,096` トークンで打ち切っていたため、**`stage1_acts.npz` の約 82% が 36+8 件の定型プロンプトで埋まり**（実例：`blk.2.attn_k` `eff_rank = 1.42`、`blk.4.attn_output` `eff_rank = 1.80`）、**折角取得した 490 会話 HF 実データコーパスがほぼ使われていなかった**。
   - **修正済み（`2cf2b51`）:** `dump_texts` をシャッフル済み実データ 4 柱コーパスのみ（`max_tokens_per_text = 128`）に修正。
2. **実行時間 3 時間のボトルネック:**
   - Stage 1 が層×モジュールごとに全 44 プロンプトを再 forward（~50 パス）、Stage 4 が 12,288 行を非バッチ逐次処理していた。
   - **修正済み（`2cf2b51`）:** Stage 1 を 1 パスフックキャッシュ化（~30–50 倍高速化）、Stage 4 を `row_batch = 256` BLAS バッチ化（~10–20 倍高速化）。併せて `_split_fit_val` をシャッフル分割化し、`preserve_sign=True` / `max_scale_ratio=2.0` / `min_val_rel_gain=1e-3` の安全ガードを追加。
3. **`direct` closure 0.0 問題（採点時の打ち切り）:**
   - 失敗末尾ログを確認したところ、モデルの崩壊ではなく**丁寧な長文回答が `n_predict = 512` の途中で切れていただけ**（`C2`・`X1` 含む）。
   - **修正済み（`2cf2b51`）:** `think=False` に簡潔 3 文以内のシステム指示を追加し、`n_predict` を `think=True: 1024` / `think=False: 768` に拡大。

---

## 4. 今後の進め方（提案）

### 案 A（第一候補）：高速化した `2cf2b51` で `E2B` を `T4 ハイメモリ` で 1 回だけ再検証（約 20〜25 分、`X1` 省略）
- **見るポイント:**
  1. `C2` の closure が `>= 0.95` に乗るか（採点修正の確認）
  2. クリーンな 490 会話アクティベーションに直したとき、**`C4` が `C3` に対して `mean_kld_vs_teacher` を本当に改善できるか**
- **フォールバック規約（ここで粘りすぎない）:**
  - それでも `C4` が `mean_kld_vs_teacher` を悪化させるなら、
    - **小試験:** `Q2_0` のみ Refit（`IQ2_*` / `IQ3_*` を除外）を 1 回だけ見るか、
    - **潔く切る:** 本番では **Stage 4 Scale Refit を不採用（オフ）** にして、`Stage 1 斜交 + Stage 2–3 --dkl-probe + Pass 0 Signed-Q2_0 ALS` のシンプル構成で `12B-QAT` / `26B-A4B` をビルドする。

### 案 B：`E2B` 再検証をスキップして本番 `12B-QAT` / `26B-A4B`（Colab Pro `L4`/`A100`）へ直行
- リスク：`C4` がクリーンなデータでも KLD 悪化を起こす場合、重い `12B`/`26B` の計算時間を無駄にする。

### Phase 3（Dell G15 RTX 4060 Laptop / Bazzite Linux）
- `12B-QAT` / `26B-A4B` 完成後に `-c 16384 -ctk q8_0 -ctv q8_0 --flash-attn on -ngl 99` で Peak VRAM `<= 7,800 MiB`、Ollama / LM Studio 互換、`tg128` を実測。
- 併せて [`docs/PLATO_TOGGLE_LORA_NOTE_2026-12-28.md`](PLATO_TOGGLE_LORA_NOTE_2026-12-28.md) の `2.94 MiB` Toggle LoRA が当方の `26B` GGUF に効くかも検証する。

---

## 5. レビューアへの質問（評価してほしい 4 点）

1. **案 A vs 案 B:** `2cf2b51` の高速版で `E2B` をもう 1 回だけ回して `C4` の白黒を付ける（案 A）べきか、それとも `Stage 4` を最初からオプション扱いにして `12B` / `26B` 本番へ進むべきか？
2. **Stage 4 の対象範囲と撤退ライン:** クリーンな 490 会話でも `C4` の `mean_kld_vs_teacher` が改善しなかった場合、**「`Q2_0` のみ Refit（`IQ*` 除外）」を試す価値があるか、それとも `Pass 0 Signed-Q2_0 ALS` のみで本番に進むべきか？**（特に `IQ2_XXS` 等に対する `preserve_sign=True` ガードの妥当性や、Gemma 4 の post-RMSNorm 構造で per-row MSE 最適化がそもそも KLD に効きにくくないかも意見を聞きたい）
3. **コミュニティ比較の公平性:** `X1`（非 QAT ベース）と `C2`（QAT ベース）の交絡を踏まえ、12B では **`huihui-ai/Huihui-gemma-4-12B-it-qat-q4_0-unquantized-abliterated`** のような **QAT 同士の公開モデル** を比較対象にする方針でよいか？また Plato `2.94 MiB` Toggle LoRA の Bazzite 実測はリリース前／後のどちらに入れるべきか？
4. **Gate 2 の proxy 閾値:** `2.76 bpw` まで極端に詰めた `E2B` 代理モデルに `closure >= 0.95` を課すのは厳しすぎないか？（`C2` BF16 の closure `>= 0.95` と、`C3`/`C4` の `KLD`・`tool`・`C0`/`C1` 比の改善で判定し、最終 `>= 0.95` は本番 `12B`/`26B` に課すべきか？）

---

## 6. レビュー結論と Run 3 実行規約（確定）

ユーザー・レビューア合意の最短 3 ステップ方針をコードへ反映完了：

1. **ローカル修正（1 コミット完了）:**
   - `scripts/refit_gguf_scales.py`: `_split_fit_val` をトークン個別シャッフルから **128 トークン会話チャンク単位のブロック分割** へ変更（隣接トークンリーク防止）し、QK-Norm 角度歪み・`IQ2_*`/`IQ3_*` を避ける **`--mode q2_down_only`**（`ffn_down*` の `Q2_0` のみ Refit）を追加。
   - `scripts/run_e2b_5cond_ablation.py`: `.ablation_cache_meta.json` スタンプ（`run3_block128_calibonly_q2down` + `--force-rebuild`）で旧キャッシュ誤再利用を防止し、1 回の実行で **`C3` / `C4`（`<= 3.5 bpw`）/ `C4_q2only`（`q2_down_only`）** を同時評価。Gate 2 を E2B proxy 適正値（`C2` BF16 closure `>= 0.95` + `C3` 旧タグ `0` + `C3` tool `> C1` & KLD `< C0`）に調整し、`recommended_stage4_mode` 自動判定を実装。
   - `recipes/run_full_pipeline.sh`: `STAGE4_MODE` 環境変数（`mlp_sequential` | `q2_down_only` | `q2_0_only` | `none`）に対応。
2. **Colab `T4 ハイメモリ` で Run 3 を 1 回だけ実行（約 20 分、`X1` 省略）:**
   - **事前固定の撤退ライン:**
     - `C4_q2only` または `C4` が `C3` の `mean_kld_vs_teacher` を改善し Tool 率を維持・向上 → 勝ち設定を本番 `26B-A4B` に採用。
     - どちらも `C3` の KLD を改善しなかった場合 → Stage 4 Scale Refit を深追いせず、本番は **Pass 0 `Signed-Q2_0` ALS のみ（`STAGE4_MODE=q2_0_only`、`12B-QAT` は `none` 可）** に即確定。
3. **Colab Pro `L4` / `A100` 本番ビルド → Dell G15（RTX 4060 / Bazzite）実機検収・公開:**
   - `12B` 公開モデル比較は同一 QAT ベースの `huihui-ai/Huihui-gemma-4-12B-it-qat-q4_0-unquantized-abliterated` で公平実施。
   - Plato `2.94 MiB` Toggle LoRA 検証は公開を止めず、Bazzite 検収時の余力枠またはリリース後に実施。

---

## 7. Run 3 実行結果による最終決着（`72a74d1` / `dc7650b`）

Run 3（`T4 ハイメモリ`、`X1` 省略）が **`GO_WITH_Q2_0_ONLY`** で完了し、レビュー依頼の論点はすべて実測で決着しました。

- **Gate 1 & Gate 2 `PASS`:** 自前 **`C2`** が **`KLD = 0.034223` / 拒否 `0%` / Closure `1.0 (20/20)` / Tool `1.0 (8/8)` / 旧タグ `0%`** を達成。**`C3`（`Signed-Q2_0` ALS）** も `C0` 比 **KLD `-89.31%`**（`1.5019 GiB`、`93.34 tok/s`）。
- **事後 Scale Refit は撤退規約どおり不採用:** `C4`（`-11.114%`）・`C4_q2only`（`-2.83%`、`val_mse` は `-21.93%` 低下）とも holdout KLD 悪化・`tool = 0.25` 横ばい。
- **確定デフォルト（`dc7650b`）:** `26b_moe` は **`STAGE4_MODE=q2_0_only`**、`12b_qat` は **`STAGE4_MODE=none`**。詳細は [`results/e2b_gate_report.md`](../results/e2b_gate_report.md) および [`docs/E2B_GATE_ANALYSIS_2026-12-28.md`](E2B_GATE_ANALYSIS_2026-12-28.md) セクション 7 を参照。
