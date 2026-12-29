# `26b_moe` Colab L4 Stage 2 (`--dkl-probe`) 継続/切替 判断メモ（2026-12-29 11:03 JST）

> **目的:** ライブ稼働中の Colab Pro `L4 High-RAM` 上で、`26b_moe`（Hero ①・`~6.68 GiB`）の Stage 0〜1.5 および通常の 4-Pillar `imatrix` 蓄積まで完了し、追加計測の `--dkl-probe`（`probe_tensors`）のみが **74 分以上継続** している状況を共有し、**切断リスク vs `--target-scoring measured` の採否** をレビューしてもらう。
> **現状:** Colab `L4` セッションは **中断せず維持中**（`teacher_bf16.gguf` `47.04G` と `abliterated.imatrix` `108.61M` が VM 上に生存）。

---

## 1. これまでの進捗・成功済み項目

### `12b_qat`（Hero ②・完了済み）
- コミット `0de5f3e` にて **`Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf` (`6.4745 GiB`)** ＋ 5 段階ラダー（`Q3_K_M` / `Q4_K_M` / `Q5_K_M` / `Q6_K` / `Q8_0`）完了・Drive ＆ Private HF (`kuxxnai/gemma-4-12b-qat-zbr-staging`) へ保存済み。
- [`docs/GEMMA4_12B_GATE_READ_2026-12-29.md`](GEMMA4_12B_GATE_READ_2026-12-29.md)（`d5cdb08`）の指摘 4 点はすべて検収キューに取り込み済み：
  1. Dell G15（RTX 4060 Laptop `8,188 MiB` / Bazzite Linux）で 16k `q8_0` KV ピーク VRAM を実測（L4 の `7,800.0 MiB` はそのまま根拠にしない）
  2. Holdout KLD 裾（`median = 0.0329` vs `mean = 0.264`, `p99 = 3.79 / max = 17.79`）の跳ねサンプル特定
  3. `think` closure（`direct = 1.0` / `think = 0.6`、低温度反復ループ）を実機・標準サンプリング設定で再測
  4. Model Card では「ハードゲート通過（サイズ/VRAM/速度/refusal/tool/template/mm_leak）」と「品質指標（KLD/think closure）」を明確に分離して誠実記載

### `26b_moe`（Hero ①・ライブ実行中）
- **実行環境:** Colab Pro **`L4 High-RAM`**（`23,034 MiB` VRAM / `52.96 GB` RAM / `235.68 GB` Disk；複数回試したが A100 は確保不可）
- **適用コミット:** `d5cdb08`（Stage 1 `meta` テンソル安全読出・ハードリンク＋シャード差し替え保存修正 `852377a` 適用済み）
- **完了確認できた成果物（Colab ファイルブラウザ実測、`11:01 JST`）:**
  - Stage 0（4-Pillar コーパス 490 会話、`zero_sha256_overlap_verified: true`）：**完了**
  - Stage 1（`26B-A4B` 斜交 Post-RMSNorm 無検閲化、`852377a`）：**完了**（前回の `meta` テンソル＆`snap_dir=None` エラーを突破）
  - Stage 1.5（BF16 GGUF 変換＆自動削除）：**完了**
    - `/content/work_26b_moe/teacher_bf16.gguf` — **`47.04 GB`**（`09:36:50 JST`）
    - ディスク自動削除も正常動作（`188.77 GB` ピーク → **`96.0 / 235.7 GB`** に回復）
  - Stage 2 通常 `imatrix` 蓄積（4-Pillar 活性化統計）：**12 分で完了**
    - `/content/work_26b_moe/abliterated.imatrix` — **`108.61 MB`**（`09:48:46 JST`）

---

## 2. 現在のボトルネックとリスク（`11:01 JST` 観測）

- **経過時間:** Cell 8（`26b_moe`）**`1 時間 56 分 22 秒`** 実行中（`126.66` コンピューティングユニット残、L4 `2.73 / 時間`）
- **リソース推移（`09:38` → `10:23` → `11:01`）:**
  - `GPU RAM`: **`17.9 / 22.5 GB`**（完全にフラット）
  - `System RAM`: **`42.2 / 53.0 GB`**（完全にフラット、~19/30 層が CPU オフロード）
  - `Disk`: **`96.0 / 235.7 GB`**（完全にフラット）
  - `subprocess.run` 経由のためセル出力はバッファリング中（`TARGET=26b_moe | PROBE_CHUNKS=4 | HF_STAGING_REPO=kuxxnai/gemma-4-26b-a4b-zbr-staging` のまま）
- **ボトルネックの正体:**
  - `abliterated.imatrix`（`108.61 MB`）自体は **`09:48:46 JST`** に書き出されているが、その直後に始まった **`llama-imatrix --dkl-probe --probe-chunks 4`（`probe_tensors`）だけで既に 74 分以上（`09:48 → 11:02`）経過** している。
  - `12B` でも `38/48` 層 GPU 載せで 50 分（293/336 テンソル）で Colab に切断された前例があり、`26B-A4B`（約 `19/30` 層が CPU オフロード＋巨大 MoE テンソル）では **さらに 1〜2 時間以上かかり、完了前にセッション切断で `47.04 GB` `teacher_bf16.gguf` と `108.61 MB` `abliterated.imatrix` ごと消えるリスク** がある。
- **バックアップ状況:**
  - `abliterated_26b_moe.imatrix` は `llama-imatrix` 終了後に Drive へコピーする設計のため、**現時点では Google Drive に未保存**。

---

## 3. 取り得る 3 つの選択肢

### 選択肢 1（推奨）: `--dkl-probe` のみ中断 → `108.61 MB` `imatrix` を即時バックアップ＆検証 → Stage 3〜6 をこのまま L4 で完走（残り約 45〜60 分・やり直しゼロ）
- **手順:**
  1. Cell 8 を中断（`teacher_bf16.gguf` `47.04 GB` と `abliterated.imatrix` `108.61 MB` は `/content/work_26b_moe/` に残存）。
  2. 即座に `abliterated.imatrix` を `/content/drive/MyDrive/gemma4_8gb_zbr_artifacts/abliterated_26b_moe.imatrix` へバックアップし、Python (`parse_gguf_file` / `load_imatrix_importance`) で GGUF ヘッダ・テンソル数・`in_sum2`/`counts` の完全性を検証（万一未完／破損していれば `--dkl-probe` 無しで 12 分だけ再計算）。
  3. **Stage 3:** 既存の全テンソルピン（`ffn_down_exps=q2_0`, `ffn_down=iq4_nl`, `token_embd=iq4_xs`, `blk.(11..16).ffn_gate(_up)_exps=iq1_m` + `--target-size 6840M`）を維持したまま、`--target-scoring measured` を外して標準 `--imatrix` 量子化を実行。
  4. **Stage 4:** 本丸の **Pass 0 `Signed-Q2_0` `imatrix` ALS**（この `108.61 MB` の `imatrix` をそのまま使用）。
  5. **Stage 5（評価ゲート）→ Stage 5.5（Hero HF アップロード）→ Stage 6（Companion 4 本逐次アップロード）→ Drive へ Hero 単体コピー → GitHub プッシュ。**
- **メリット:** 切断リスクを最小化しつつ、今日中に `26B-A4B` の 8GB Hero＋5 段階ラダーを確定させ、Bazzite 実機検収へ進める。
- **トレードオフ:** `--target-scoring measured`（`--dkl-probe` 由来スコア）ではなく標準ヒューリスティック＋`imatrix` による `--target-size 6840M` 配分になる（主要ボトルネック層は明示ピン＆`Signed-Q2_0` ALS でカバー済み）。

### 選択肢 2: このまま `--dkl-probe --probe-chunks 4` 完了まで待ち続ける
- **メリット:** 当初計画どおり `--target-scoring measured` をそのまま使える。
- **デメリット:** あと 1〜2 時間以上読めないまま待機する必要があり、Colab 切断で **Stage 0〜2 のやり直し（`12B` Run 1 と同じ事故）** になるリスクが高い。

### 選択肢 3: いったん中断して `abliterated.imatrix` だけ Drive に退避し、A100 が空いたときに最初からやり直す
- **メリット:** A100（40GB / 80GB）なら Stage 1〜2 すべてが高速・安全に回る。
- **デメリット:** 過去複数回試しても A100 が空いておらず、いつ再開できるか不明。また `47.04 GB` の `teacher_bf16.gguf` は消えるため Stage 1〜1.5 のやり直しが発生する。

---

## 4. レビュワーへの確認事項

1. **選択肢 1 / 2 / 3 のどれで進めるべきか？**（特に「選択肢 1 で `--target-scoring measured` を外す」ことの品質・公開主張上の妥当性）
2. 選択肢 1 で進める場合、Stage 3 の `llama-quantize` に追加・調整すべきフラグや、Stage 5 評価（および Dell G15 Bazzite 実機検収）で `12B` / `26B` ともに追加チェックしたい項目はあるか？
