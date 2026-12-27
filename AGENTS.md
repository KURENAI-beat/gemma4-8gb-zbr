# AGENTS.md — Multi-Agent Coordination & Invariants Manual

このリポジトリ（`KURENAI-beat/gemma4-8gb-zbr`）は、**複数のAIエージェント（Antigravity / Claude Code / Codex / Cursor 等）および Google Colab 実行環境・ローカル RTX 4060 Laptop 実機**が共同で開発・実験・結果共有を行うためのマスターリポジトリです。

新しいエージェントがこのリポジトリにアタッチされた場合は、**作業開始前に必ず本ファイル（`AGENTS.md`）、`STATUS.md`、および `docs/HANDOFF_AND_AUDIT_LOG.md` を通読してください。**

---

## 1. プロジェクトの最終ゴール（ブレてはいけない軸）

1. **プロダクト目標（Hugging Face 10,000+ DL & GitHub Star 獲得）：**
   - **Hero ①（バズ・速度担当）：** `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` ベースの無検閲（Uncensored）・**単一ファイル `6.65〜6.72 GiB`（8GB VRAM 100%完全収容 / CPU Offload 0 / `100+ tok/s`）** 標準GGUFモデル。
   - **Hero ②（実用精度・リピート担当）：** `google/gemma-4-12B-it-qat-q4_0-unquantized` ベースの無検閲・**単一ファイル `~6.50 GiB`（8GB VRAM 100%完全収容 / 4.5 bpw 高精度日本語・コーディング・Tool呼出）** 標準GGUFモデル。
   - **Hero ③（OSS CLI & 本家PR担当）：** 任意の量子化済みGGUFを **`+0 Byte`（インプレース）かつ勾配学習不要（閉形式 Ridge / $2K \times 2K$ NNLS）** で事後改善する汎用CLIツール、および `llama.cpp` 本家の `quantize_q2_0` 80%ゼロ潰れバグ（Issue #34834）を救済する **Signed-`d` 4値 `imatrix` ALS エンコーダ**。
2. **ターゲット実機ハードウェア制約（ローカル検証機）：**
   - **マシン:** Dell G15 5530 / Intel Core i9-13900HX / **31 GiB DDR5-4800 RAM** / Linux（画面出力は iGPU 側へ退避）
   - **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU（**物理上限 `8,188 MiB` GDDR6**, 128-bit, 理論帯域 `256 GB/s`, Ada `sm_89`）
   - **絶対死守ライン:** `-ngl 99 --flash-attn on -c 16384 -ctk q8_0 -ctv q8_0` 実行時に、CUDAコンテキスト＋計算バッファ＋KVキャッシュ込みで **`nvidia-smi` ピークVRAM `<= 7,800 MiB`（最低 `388 MiB` 以上の空きフロア常時確保）**。

---

## 2. 絶対に逆戻りさせてはいけない「7つの技術的鉄則（監査確定事項）」

過去3回の外部AI監査と `ggml-org/llama.cpp` ソース照合で解決済みの罠です。どのエージェントも以下の仕様を壊す変更を入れないでください。

1. **Gemma 4 公式チャット・思考・Toolプロトコル厳守（Qwen / Gemma 2 タグ混入禁止）：**
   - Gemma 4（2026-07-09公式 `chat_template.jinja`）は `<|turn>user\n...<turn|>`、思考ON時 `<|turn>system\n<|think|>\n...` → `<|channel>thought\n...\n<channel|>`（思考OFF時は `<|turn>model\n<|channel>thought\n<channel|>`）、ツール呼出は `<|tool_call>call:func{arg:<|"|>val<|"|>}<tool_call|><|tool_response>response:func{...}<tool_response|>` です。
   - `<|im_end|>`, `</think>`, `<start_of_turn>`, 標準JSON `<tool_call>{"name":...}` を Gemma 4 用パイプラインに絶対混ぜないこと。
2. **Stage 1 の Post-RMSNorm 補正は必ず「斜交相似射影（Oblique Similarity Projection）」を使うこと：**
   - Gemma 4 は `o_proj` / `down_proj` 直後（残差加算前）に学習済みゲイン $g$ 付き `RMSNorm` を持ちます。
   - 対称射影 $\operatorname{orth}(\operatorname{diag}(g) R_\perp)$（Trifero Lab 方式）は、直交保護したはずの $S_{\text{prot}}$ に $\operatorname{diag}(g^2)$ クロストーク（横漏れ `21.1%`、無害KL 5倍悪化）を起こすため**使用禁止**です。
   - 必ず `scripts/protected_abliterate.py` に実装済みの **Tikhonov正則化付き斜交相似射影** $W' = (I - \alpha \operatorname{diag}(\tilde{g}^{-1}) R_\perp R_\perp^\top \operatorname{diag}(g)) W$（$\tilde{g}_i^{-1} = g_i / (g_i^2 + \lambda_g)$）を使ってください。
3. **MoE Routed Experts・Router・Tied Embeddings・PLE の除外鉄則：**
   - Stage 1（Abliteration）では MoE の 128 Routed Experts（`experts.*`）と Router（`router.*`）には触れないこと（デフォルト `attn_only` または共有 `mlp.down_proj` のみ）。
   - Gemma 4 は `tie_word_embeddings = true`（GGUF内に `output.weight` 不在、`token_embd.weight` を入出力共有）です。**Untie（複製）すると `+580 MiB` 増えて8GB枠が破綻するため絶対複製しないこと**。Stage 3 では `--token-embedding-type` で `token_embd.weight` 自体を `Q6_K`（12B）/ `Q4_K`〜`Q5_K`（26B）に保護し、Stage 4 では `token_embd*` を書き換え対象から完全除外すること。
   - ※注：`per_layer_*`（PLE）が存在するのは `E2B` / `E4B` のみであり、`12B` / `26B-A4B` には存在しません（モデルカード記述時に混同しないこと）。
   - `convert_hf_to_gguf.py` 実行時は Vision / Audio エンコーダ（`v.*`, `a.*`, `mm.*`）が本体GGUFに混入していないことを必ず `refit_gguf_scales.py` の `[AUDIT]` ログで確認すること。
4. **`Gemma-4-26B-A4B` の `ne[0]=704` フォールバック罠と `Q2_0` ゼロ潰れ救済（必須）：**
   - `26B-A4B` の `ffn_down_exps`（7.61B重み＝全体の30%）は `ne[0] = 704`（`704 % 256 = 192`）のため、256ブロック型（`IQ2_*`, `Q2_K`）を指定すると `llama-quantize` が勝手に `IQ4_NL` / `Q4_0`（4.50 bpw）へフォールバックして `+1.99 GiB` 肥大化します（既存最小GGUFが `9.24 GiB` で止まっていた原因）。
   - 解決として64要素ブロックの標準 `GGML_TYPE_Q2_0`（type 42, `704 % 64 == 0`, 2.25 bpw、CUDA `vec_dot_q2_0_q8_1` 高速対応・Ollama `v0.40.6+` / LM Studio 対応）を割り当てますが、**本家 `llama-quantize` の `quantize_row_q2_0_ref` には `d = amax` バグ（Issue #34834：重みの約80%がゼロ消失し `imatrix` も無視される）があります**。
   - したがって `Q2_0` を使う場合は、必ず `scripts/refit_gguf_scales.py` の **Pass 0（`--reencode-q2-0`：`encode_signed_q2_0_als` による符号付き `FP16 d` 4値 `imatrix` ALS 再エンコード、NMSE `-76.1%` 改善）** を通すこと！
   - また、Ollama のタグ誤認バグ（Issue #19976）や未対応エラー（Issue #20636）を避けるため、非標準の `PQ2_0 (142)`, `F8_E4M3 (43)`, `PTQ1_0 (143)` は一切混ぜないこと。
5. **コーパス3分割（`calibration` / `val_gate` / `eval_holdout`）のデータリーク厳禁：**
   - `eval_holdout_4pillar_*.txt` は最終KLD計測専用です。ハイパーパラメータ調整やStage 4の行採否ゲートには `val_gate`（または `calibration` 内の `fit/val` 分割）のみを使い、`eval_holdout` を最適化ループに絶対見せないこと。
6. **先行研究への誠実なクレジット（誇大「世界初」表現の禁止）：**
   - README・Model Card・投稿文では「GGUFスケール再学習自体が世界初」「GPTAQそのもの」といった不正確な主張は行わず、`advanced-gguf-quantizer` (RSF)、`xyntetik-runner`、`shq-opkl`、`Trifero Lab`、`AlphaEdit` / `Grimulkan` / `immiq`、`GPTAQ` (Li et al., ICML 2025) を正確にクレジットした上で、私たちの正確な独自貢献（①勾配不要の閉形式 Ridge/NNLS `+0 Byte` Refitter、②本家 `Q2_0` ゼロ潰れ救済 Signed-ALS、③Trifero式横漏れを解消した斜交相似射影、④HF初の8GB VRAM完全収容 `<6.75 GiB` `Gemma-4-26B-A4B` GGUF）を主張すること。
7. **Git リポジトリに巨大バイナリ（`.gguf`, `.safetensors`, `.npz`, `.imatrix`）をコミットしないこと：**
   - 重みファイルは Google Drive / Hugging Face（プライベートステージング repo）に置き、この GitHub リポジトリには **コード・レシピ・設定・`results/*.json` / `results/*.md` の実測ログ・`STATUS.md` の更新のみ** をプッシュしてください。

---

## 3. エージェント間の分担と Git 同期ワークフロー

| ロール | 実行環境 | 主な担当タスク | 成果物のプッシュ先 |
| :--- | :--- | :--- | :--- |
| **Agent A: Architect / Tooling** | Antigravity / Cloud Devbox | コアアルゴリズム改修、単体テスト（`--self-test`）、Cパリティ検証、本家 `llama.cpp` PRパッチ作成、Model Card / README 整備 | `scripts/`, `docs/`, `recipes/`, `STATUS.md` |
| **Agent B: Heavy GPU Builder** | **Google Colab (L4 / A100)** | BF16モデル取得 → Stage 1 斜交Abliteration → BF16 GGUF変換 → `llama-imatrix --dkl-probe` → `llama-quantize` → Stage 4 (`Signed-Q2_0 ALS` + Sequential Refit) → KLD計測 | `notebooks/`, `results/colab_*.json`, `STATUS.md`（GGUF本体は GDrive / HF へ） |
| **Agent C: Silicon Verifier** | **Local Dell G15 (RTX 4060 8GB)** | 完成GGUFのダウンロード → `-c 16384 -ctk q8_0 -ctv q8_0 --flash-attn on` での `nvidia-smi` ピークVRAM (`<= 7,800 MiB`) 実測、`llama-bench` `tok/s` 実測、Ollama / LM Studio 起動確認、15秒比較動画撮影 | `results/rtx4060_*.json`, `STATUS.md` |

### 作業開始・終了時の必須ルーチン
1. **開始時:** `git pull --rebase origin main` を実行し、`STATUS.md` の最新チェックリストと他エージェントの `results/` ログを確認する。
2. **コード変更時:** 必ず以下の3つのセルフテストがすべて `PASSED`（終了コード 0）になることを確認してからコミットする：
   ```bash
   python3 scripts/build_4pillar_corpus.py --self-test
   python3 scripts/protected_abliterate.py --self-test
   python3 scripts/refit_gguf_scales.py --self-test
   ```
3. **終了時:** `STATUS.md` の該当タスクの状態と実測サマリを更新し、`git push`（またはブランチを切ってPR作成）で他エージェントに引き継ぐ。
