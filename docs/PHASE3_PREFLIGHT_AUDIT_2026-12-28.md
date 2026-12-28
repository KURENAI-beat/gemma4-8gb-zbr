# Phase 3 本番ビルド（Colab `A100` / `L4`）着手前 プリフライト監査メモ（2026-12-28）

> **対象コミット:** `245c1bc`（Run 3 `72a74d1` → 本番デフォルト確定 `dc7650b` 反映後）
> **宛先:** Antigravity Architect / Colab GPU Builder Agent
> **目的:** Phase 2（`GO_WITH_Q2_0_ONLY`）完了を受け、Colab Pro（`A100` / `L4`）で本番 `12b_qat`・`26b_moe`（5段階ラダー込み）を回す前に、**実行途中での OOM・ディスク枯渇・Model Card 記述不整合を防ぐための事前確認リスト**を共有する。

---

## 0. Run 3（`72a74d1` → `dc7650b`）結果に対するレビュー承認

- **Phase 2 最終判定 `GO_WITH_Q2_0_ONLY` に完全合意:**
  - **Stage 1（`C2` 斜交 Post-RMSNorm BF16）:** `mean_kld = 0.034223`、拒否率 `0.0 (0/20)`、Closure **`1.0 (think 10/10, direct 10/10)`**、Tool **`1.0 (8/8)`**、旧タグ混入 `0.0`、`chat_template` SHA-256 完全一致。文句なしの合格。
  - **Pass 0 `Signed-Q2_0` ALS（`C3`）:** `1.5019 GiB` で対 `C0` KLD **`-89.31%`**（`7.249839 → 0.77512`）、T4 実機 `93.34 tok/s` で安定動作。
  - **事後 Scale Refit 不採用（`dc7650b`）:** 128 トークン会話ブロック分割下で `C4`（`+11.114%` 悪化）に対し `C4_q2only`（`+2.83%` 悪化、`val_mse` は `-21.93%` 低下）へ悪化幅が約 1/4 に縮小したことで、「`QK-Norm` / `IQ*` の角度歪みが主因であり、かつ Gemma 4 の Post-RMSNorm 構造では行別 L2 最小化が大域 KLD 改善に直結しない」ことが実測で裏付けられた。`26b_moe -> STAGE4_MODE=q2_0_only`、`12b_qat -> STAGE4_MODE=none` へのロックおよびアクティベーションダンプ省略は最適判断。

---

## 1. Colab `A100` / `L4` 本番投入前に確認・修正すべき 4 点

### ① 【最重大・A100 40GB / L4 22.5GB で OOM クラッシュ確実】未量子化 `teacher_bf16.gguf` に対する `-ngl 99` ハードコード

- **該当箇所:**
  1. `recipes/run_full_pipeline.sh` **L87–95**（Stage 2: `llama-imatrix -m "${WORKDIR}/teacher_bf16.gguf" ... -ngl 99`）
  2. `scripts/run_eval_gates.py` **L315–336**（`ensure_base_logits_file()`: `llama-perplexity -m teacher_bf16.gguf ... --save-all-logits ... -ngl 99` — `recipes/run_full_pipeline.sh` L172–179 の `--teacher-gguf` 経由で呼ばれる）
- **発生する問題（VRAM 計算）:**
  - `26b_moe`（`google/gemma-4-26B-A4B-it-qat-q4_0-unquantized`）のテキストデコーダは約 `25.2B` パラメータ（30 層 × 約 `1,557 MiB`/層 ＋ `token_embd` 約 `1,408 MiB`）のため、`teacher_bf16.gguf` は **`~47.0 GiB`（約 `48,100 MiB`）** になる。
  - Colab Pro の標準 A100 ランタイムは **`A100-SXM4-40GB`（物理 VRAM `40,960 MiB`）** であるため、明示的に `-ngl 99` を渡すと `llama.cpp` が全 30 層を `CUDA0` に確保しようとして **`cudaMalloc failed: out of memory` で即座に異常終了**する。
  - 同様に `12b_qat` の `teacher_bf16.gguf`（**`~22.8 GiB` / 約 `23,350 MiB`**）を Colab **`L4`（物理 VRAM `23,034 MiB`）** で回した場合も `-ngl 99` で OOM になる。
- **推奨修正案:**
  - `nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits`（VRAM 容量）と対象 GGUF のバイトサイズ・層数から、安全なオフロード層数 `NGL` を動的算出するヘルパーを入れる（または `--teacher-ngl` 引数対応）。
  - 目安：`GGUF_MIB + 2500 <= VRAM_MIB` なら `-ngl 99`（A100-80GB 時、および量子化後の `6.48〜6.68 GiB` Hero GGUF 評価時は自動で `99`）、収まらない場合は `max(1, floor((VRAM_MIB - 3000) / (GGUF_MIB / N_LAYERS)))`（例：A100-40GB × `26B` BF16 なら **`-ngl 22〜23`**、残り 7〜8 層のみホスト RAM 実行で OOM ゼロ完走）。

---

### ② 【重大・Colab `/content` ディスク ＆ Google Drive 容量パンク】中間 `abliterated_bf16` 未削除と 5 段階ラダー（計 `~125 GiB`）の保存フロー

- **該当箇所:**
  1. `recipes/run_full_pipeline.sh` **L79–83**（Stage 1.5: `convert_hf_to_gguf.py` 完了後も `${WORKDIR}/abliterated_bf16` が削除されず残存）
  2. `recipes/run_full_pipeline.sh` **L105**（`cp ... *-pre-refit.gguf` が最後まで残存。なお `STAGE4_MODE=none` の `12b_qat` ではそもそも同一ファイル）
  3. `recipes/run_full_pipeline.sh` **L129–169**（Stage 4.5: Companion 4 量子化をすべてローカル `${WORKDIR}` に溜め込む構造）
  4. `notebooks/colab_pipeline.ipynb` **Cell 4**（`BUILD_COMPANION_LADDER=1` が未指定 ＆ `find ... -exec cp {} /content/drive/MyDrive/...` で全 GGUF を Google Drive にコピーする設計）
- **発生する問題（ディスク容量計算）:**
  - `26b_moe` で `BUILD_COMPANION_LADDER=1` を有効化した場合、ローカル `/content` 上に：
    - HF キャッシュ `stock` BF16（`~50 GiB`）
    - `${WORKDIR}/abliterated_bf16`（`~50 GiB`）
    - `${WORKDIR}/teacher_bf16.gguf`（`~47 GiB`）
    - Hero `Q2_0` + `*-pre-refit.gguf`（`6.68 × 2 = ~13.4 GiB`）
    - Companion 4 本（`Q3_K_M ~12.4` + `Q4_K_M ~15.6` + `Q6_K ~20.9` + `Q8_0 ~26.8` = **`~75.7 GiB`**）
    が同時に存在すると **合計 `~236 GiB`** に達し、Colab VM のローカルディスク（通常 `166〜235 GB`）が `No space left on device` で溢れる。
  - さらに全 `.gguf` を Google Drive にコピーすると、`26B`（`~82.4 GiB`）＋ `12B`（`~43.0 GiB`）＝ **計 `~125.4 GiB`** となり、一般的な Google Drive 空き容量（15GB / 100GB プラン）を突破する。
- **推奨修正案:**
  1. Stage 1.5 で `teacher_bf16.gguf` 生成確認直後に **`rm -rf "${WORKDIR}/abliterated_bf16"`** を実行し、`~50 GiB`（12B は `~24 GiB`）を即時解放する（`run_e2b_5cond_ablation.py` L275 と同じ方式）。
  2. **Stage 5（8GB Hero GGUF の評価ゲート）を Stage 4.5（Companion 生成）より先に実行**し、評価完了直後に `rm -f "${WORKDIR}/${OUT_STEM}-pre-refit.gguf"` で `~6.7 GiB` を解放する。
  3. Stage 4.5 では環境変数 `HF_STAGING_REPO`（26B 用と 12B 用の **2 つの独立した HF private repo**）を受け取れるようにし、Companion 各量子化（`Q3_K_M` → `Q4_K_M`/`Q5_K_M` → `Q6_K` → `Q8_0`）は **1 本生成するごとに SHA-256 とサイズを JSON に記録 → `huggingface_hub` で HF staging repo へ直接アップロード → ローカル `.gguf` を `rm -f` してから次の量子化へ進む** ストリーミング方式にする。Google Drive には Dell G15 実機検証用の **8GB Hero 単体（`6.68 GiB` / `6.48 GiB`）のみ** をコピーすれば、Colab ピークディスクは常時 `<= 115 GiB`、Drive 消費も `~13.2 GiB` に収まる。

---

### ③ 【Model Card 誠実性（`AGENTS.md` 鉄則 #6）】`docs/model_cards/HF_README_*.md` の Stage 4 記述アップデート

- **該当箇所:**
  - `docs/model_cards/HF_README_26B_A4B_8GB.md`（L24, L40–41, L52, L102）
  - `docs/model_cards/HF_README_12B_QAT_8GB.md`（L38–39, L51, L100）
- **現状のズレ:**
  - 両テンプレートとも Run 3 前に作成されたため、「Stage 4 `+0 Byte` Sequential Scale Refit（および `12B` の `2K × 2K` NNLS Refit）を適用した重みである」という記述が残っている。
  - `dc7650b` で本番重みは **`26b_moe`: `STAGE4_MODE=q2_0_only`（Pass 0 `Signed-Q2_0` `imatrix` ALS のみ適用）**、**`12b_qat`: `STAGE4_MODE=none`（Stage 1 斜交 + Stage 2–3 `--dkl-probe` 測定量子化のみ）** に確定したため、公開前に Model Card 側の説明を実際のビルド内容と完全一致させる必要がある。
- **推奨修正案:**
  - Model Card 本文と Available Files 表から「事後 Scale Refit 適用済み」の記述を外し、代わりに *Ablation Note* として「Gemma 4 の Post-RMSNorm 構造下では、Pass 0 `Signed-Q2_0` ALS 後に per-row L2 Scale Refit を追加すると局所 `val_mse` は `-21.9%` 下がる一方、holdout next-token KLD が `+2.8%` 微悪化したため（`results/e2b_gate_report.md`）、製品重みには KLD 最良の Pass 0 `Signed-Q2_0` ALS（26B）/ `--dkl-probe` 測定量子化（12B）のみを採用した」と誠実に明記する（技術的信頼性がむしろ上がる）。

---

### ④ 【軽微・ログ整合】Stage 5 の出力ファイル名と KLD 基準ラベルの統一

- **該当箇所:** `recipes/run_full_pipeline.sh` L172–179 / `STATUS.md` L117 / `docs/model_cards/HF_README_*.md`
- **確認ポイント 2 点:**
  1. **出力 JSON 名:** `recipes/run_full_pipeline.sh` は `--run-name "colab_${TARGET}"` を渡すため、実際の出力は `results/colab_12b_qat.{json,md}` と `results/colab_26b_moe.{json,md}` になる（`STATUS.md` や Model Card コメント内の `colab_12b_kld.json` / `colab_26b_kld.json` 表記と揃えておくと混乱がない）。
  2. **KLD の基準モデル表記:** Stage 5 で `--teacher-gguf "${WORKDIR}/teacher_bf16.gguf"` を渡すと、計測される `mean_kld` は **「無検閲化後の教師 BF16 に対する純粋な量子化 KLD（`KLD(quant || teacher_bf16)`）」** になる。もし「元モデル `stock_bf16` に対する Stage 1 無検閲化 KLD」や「`12B` での同一 QAT ベース公開無検閲モデル `huihui-ai/Huihui-gemma-4-12B-it-qat-q4_0-unquantized-abliterated` との比較（`X1` では `chat_template_untampered: false` も検出されたため要チェック）」も記録する場合は、Model Card の表ラベルを `Holdout Mean KLD vs Abliterated BF16 Teacher`（および必要なら `Stage 1 BF16 Teacher KLD vs Stock BF16`）と明示しておくと厳密になる。

---

## 2. Antigravity 側での確認・対応チェックリスト

- [x] `recipes/run_full_pipeline.sh` & `scripts/run_eval_gates.py`: GPU VRAM 容量に応じた動的 `-ngl` 算出（`A100 40GB` × `26B BF16` -> `22`、`L4 22.5GB` × `12B BF16` -> `37`、`A100 80GB` / 量子化後 -> `99`、ユニットテスト検証済み）
- [x] `recipes/run_full_pipeline.sh` & `notebooks/colab_pipeline.ipynb`: Stage 1.5 直後の `abliterated_bf16` 削除（`CLEAN_HF_CACHE=1` 対応）、Stage 5 先行実行＋`*-pre-refit.gguf` / `base_holdout.logits` 削除、Companion 4 本の HF staging repo 逐次アップロード＆ローカル削除（`results/colab_<target>_companions.json` 記録、Drive は `*8GB-ZBR*.gguf` Hero 単体のみコピー、`BUILD_COMPANION_LADDER=1` デフォルト化）
- [x] `docs/model_cards/HF_README_26B_A4B_8GB.md` & `HF_README_12B_QAT_8GB.md`: `STAGE4_MODE=q2_0_only` / `none` 確定仕様への記述更新＆ Run 3 Ablation Note 追記
- [x] Stage 5 出力ファイル名（`colab_12b_qat.json` / `colab_26b_moe.json`）と KLD 基準ラベル（`abliterated_bf16_teacher`）の統一、セルフテスト 5 本 + `bash -n` + `.ipynb` JSON 検証済み（Phase 3 Colab 本番実行準備完了）
