# 完全技術引き継ぎ書 ＆ 外部監査ログ（`HANDOFF_AND_AUDIT_LOG.md`）

本書は、本プロジェクトの**発端・ハードウェア物理制約・3回にわたる外部AI監査で発見＆解決した全技術課題・厳密な数式仕様・Google Colab とローカル RTX 4060 Laptop の分業手順・Hugging Face 10,000+ DL 公開戦略**を漏れなく記録したマスタードキュメントです。

---

## 1. 背景とハードウェア物理予算（厳守）

### 1.1 ローカル実機スペック
- **PC:** Dell G15 5530 / CPU: Intel Core i9-13900HX / **システムRAM: 31 GiB DDR5-4800**（実効片方向帯域 `32〜38 GB/s`）
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU（**物理VRAM `8,188 MiB` GDDR6**, 128-bit bus, 理論帯域 `256.0 GB/s`, Ada Lovelace `sm_89`, L2 `32 MiB`）
- **OS:** Linux（画面出力は iGPU 側へ逃がし dGPU アイドル消費を最小化）
- **VRAM ハードキャップ:**
  - ドライバ不安定化・OOM回避のため空きフロア `>= 388 MiB` を常時残し、**ピーク総VRAM `<= 7,800 MiB`** を絶対上限とする。
  - 初期設計にあった「16.9 GiB Pinned Memory (`--load-mode none`) + 10.7 GiB Engram ハイブリッドMoE」は、31 GiB RAM機で `mlock` 上限およびページキャッシュスラッシング／OOM Killer発火を引き起こすため**第1回監査で完全廃止**し、**「単一GGUF（`6.45〜6.72 GiB`）による 100% Pure-VRAM（CPU Offload 0）収容」** に一本化した。

### 1.2 実証済みターゲットモデルと正確無比なVRAM内訳

Hugging Face 上の公式 `config.json` および `ggml-org/llama.cpp/src/models/gemma4.cpp` から算出した厳密な数値は以下の通り。

| 項目 | **Hero ①（バズ・爆速MoE枠）** | **Hero ②（高精度Dense枠）** | **ローカル/Colab 予備検証枠** |
| :--- | :--- | :--- | :--- |
| **ベースBF16モデルID** | `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` | `google/gemma-4-12B-it-qat-q4_0-unquantized` | `unsloth/gemma-4-E2B-it-qat-q4_0-unquantized` |
| **層数 / Hidden次元** | 30層 / `2816` (`256 × 11`) | 48層 / `3840` (`256 × 15`) | 35層 / `1536` (`256 × 6`, PLE `256`) |
| **FFN / MoE構造** | Shared MLP `2112` + 128 Experts (Top-8) `moe_inter = 704` | Dense GeGLU `15360` (`256 × 60`) | Dense GeGLU `6144` + PLE (`per_layer_*`) |
| **Tied Embeddings** | `true`（`token_embd.weight` のみ、`738.2M` 重み） | `true`（`token_embd.weight` のみ、`1,006.6M` 重み） | `true`（＋ `per_layer_token_embd` はホスト遅延読込） |
| **Attention構成** | Global 5層 (`kv_heads=2, dim=512`) + SWA 25層 (`sw=1024, kv_heads=8, dim=256`) | Global 8層 (`kv_heads=1, dim=512`) + SWA 40層 (`sw=1024, kv_heads=8, dim=256`) | Global + SWA (`sw=512`) |
| **16k `q8_0` KVキャッシュ** | **`191.2〜276.2 MiB`** | **`306.0 MiB`**（Global `136` + SWA `170`） | **`~96 MiB`** |
| **目標GGUFサイズ** | **`6.68 GiB` (`6,840 MiB`)** | **`6.48 GiB` (`6,635 MiB`)** | **`~2.20 GiB` (`2,253 MiB`)** @ 2.6 bpw |
| **16k時 予想Peak VRAM** | **`~7,530 MiB` (`<= 7,800 MiB` クリア)** | **`~7,460 MiB` (`<= 7,800 MiB` クリア)** | **`~2,900 MiB`** |
| **RTX 4060 推定 `tg128`** | **`100〜140 tok/s`**（アクティブ 3.8B @ 2.25 bpw） | **`29〜35 tok/s`** | **`110+ tok/s`** |

---

## 2. 3回の外部監査で潰した全致命的バグと数学的解決策

### Round 1 Audit（実機RAM・非対称K-quant・行ノルム復元の修正）
1. **Stage 4 の非対称K-quantゼロ点崩壊の解決：**
   - 対称型（`Q2_0, Q4_0, Q8_0, Q3_K, Q6_K, IQ4_NL, IQ4_XS`）は `FP16 d` のみを持つため $K \times K$ アンカー付きリッジ回帰で厳密に解ける。
   - 非対称アフィン型（`Q2_K, Q4_K, Q5_K`）は $w_i = d \cdot a_i - d_{\min} \cdot b_i$（$a_i, b_i \ge 0$）の2変数を持つため、`d` のみ動かすとゼロ点バイアスが爆発する。これを $\theta = [d_0,\dots,d_{K-1}, d_{\min,0},\dots,d_{\min,K-1}]^\top \ge 0$ の **$2K \times 2K$ 非負制約付きアンカーリッジ回帰（Projected Coordinate Descent NNLS-Ridge）** として実装した。
2. **行ごとL2ノルム復元の廃止：**
   - 射影後に行単位で元の $\|W_{i,:}\|_2$ に戻すと拒否方向の直交性が崩れる（単体テストでリーク `0.175` 発生）ため、単一スカラー補償へ変更した。

### Round 2 Audit（Gemma 4 固有プロトコル・Tied Embeddings・3D MoE・Cリファレンス一致）
1. **Gemma 4 公式チャット＆ツール呼出テンプレート完全準拠（`scripts/build_4pillar_corpus.py`）：**
   - Qwen系の `<|im_end|>`, `</think>`, `<tool_call>{JSON}` を廃止し、Google公式 `chat_template.jinja`（2026-07-09版）の `<|turn>model`, `<|think|>`, `<|channel>thought ... <channel|>`, `<|tool_call>call:func{arg:<|"|>val<|"|>}<tool_call|>` へ完全移行。
   - 会話単位の SHA-256 重複排除に加え、**文字5-gram Jaccard類似度（`< 0.65`、実測最大 `0.2273`）** による `calibration` / `val_gate` / `eval_holdout` の3分割を実装。
2. **Tied Embeddings と マルチモーダル残留防止：**
   - Gemma 4 GGUFには `output.weight` が存在せず `token_embd.weight` が共有されるため、`--output-tensor-type` は空振りする。Untie（複製）せず `--token-embedding-type` で `token_embd.weight` 自体を保護し、Stage 4 では `token_embd*` を更新除外とした。
3. **3D MoE `[ne0, ne1, 128]` ルーティング別Refit＋低頻度Expert保護ゲート：**
   - `blk.{l}.expert_indices` で実際にそのExpert $e$ にルーティングされたトークン集合 $X^{(e)}$ のみを用いて回帰し、サンプル数 `M_e < 48` の希少Expertは元のスケールを1ビットも触らずスキップする安全ゲートを実装。
4. **公式 `ggml-quants.c` との `0.0 ULP` 完全一致ゲート：**
   - `gcc` で公式C復号関数10形式をコンパイルし、Python側のベクトル化基底抽出と IEEE-754 float32 で **`max_abs_diff == 0.0`** が確認された場合のみ書き込みを許可する `--verify-c-parity` を実装。

### Round 3 Audit（`llama.cpp` `Q2_0` 80%ゼロ潰れ救済 ＆ Trifero式 Post-RMSNorm 横漏れの解消）
1. **【特大発見】`Gemma-4-26B-A4B` の `ne[0]=704` 問題と、本家 `llama.cpp` `quantize_q2_0` バグ（Issue #34834）の自前救済：**
   - `ffn_down_exps`（7.61B重み）は `ne[0] = 704` が256で割り切れないため、既存の `UD-IQ2_XXS` 等では `IQ4_NL`（4.50 bpw）にフォールバックして `9.24 GiB` まで膨らんでいた。
   - `GGML_TYPE_Q2_0`（enum 42, ブロック長64, `2.25 bpw`）は `704 % 64 == 0` を満たし、CUDA 高速 `dp4a` カーネル（`vec_dot_q2_0_q8_1`, `mmq_load_tiles_q2_0`, 3D MoE `MUL_MAT_ID`）および現行安定版 Ollama (`v0.40.6+`)・LM Studio に完全対応している。
   - **しかし本家 `ggml-quants.c` の `quantize_row_q2_0_ref` は `d = amax` と置くバグがあり、`imatrix` を100%無視し、`q=3 (+2d)` と `d < 0` を一切使わず、ガウス重みの `79.5%` をゼロに潰していた（SQNR `2.89 dB`）。**
   - **解決（`encode_signed_q2_0_als`）：** 推論カーネルは `((q & 3) - 1) * d`（`d` は符号付きFP16）で復号するため、GGUF仕様を1ミリも変えずに各64要素ブロックで正スケール `{-1, 0, +1, +2}|d|` と負スケール `{-2, -1, 0, +1}|d|` の12初期値から `imatrix` 重み付き交互最小二乗（ALS）で最適 `(d_fp16, qs)` を直接エンコードする Pass 0 を実装。**重みNMSEを `0.5143 → 0.1231`（`-76.07%`、SQNR `9.10 dB`）へ劇的改善し、後段のドリフト減衰付き逐次Refitと合わせて2bit GeGLUブロック誤差を `-85.52%` 削減**した。
2. **【数理解決】Stage 1 の「Tikhonov正則化付き斜交相似射影（Oblique Similarity Projection）」：**
   - Post-RMSNorm 分子 $z = \operatorname{diag}(g) W x$ に対し、対称射影 $\tilde{r} = \operatorname{norm}(g \odot r)$ を使うと、残差直交方向 $v \in S_{\text{prot}}$（$v^\top r = 0$）に対して $v^\top z' = v^\top z - \alpha \frac{v^\top (g^2 \odot r)}{\|g \odot r\|_2^2}(r^\top z) \neq v^\top z$ のクロストークが発生する（Trifero Lab が報告した KL 5倍悪化の真因）。
   - これを斜交相似射影：
     $$W' = \left(I - \alpha \big(\operatorname{diag}(\tilde{g}^{-1}) R_\perp\big)\big(R_\perp^\top \operatorname{diag}(g)\big)\right) W, \qquad \tilde{g}_i^{-1} = \frac{g_i}{g_i^2 + \lambda_g}$$
     へ置換した結果、**拒否リーク率 `0.024%` と保護部分空間 $S_{\text{prot}}$ への横漏れ `0.0082%`（対称射影 `21.14%` の 1/2,570）の同時達成**を実証した。

---

## 3. 本番 `6.68 GiB`（26B-A4B）＆ `6.48 GiB`（12B-QAT）確定レシピ

### 3.1 Hero ①：`Gemma-4-26B-A4B`（目標 `6.68 GiB` / 16k Peak VRAM `~7,530 MiB`）
単純な `IQ2_XXS + Q2_0` だけだと `6.95 GiB`（16k時 `~7,796 MiB`）となり `7,800 MiB` 上限ギリギリになるため、以下のテンソル配分で安全マージン `270 MiB` を確保する：
- `token_embd.weight` (`2816 × 262144` = `0.738B`, Tied Input/Output): **`Q4_K`** (`0.391 GiB`) または **`IQ4_XS`** (`0.369 GiB`)
- `blk.*.attn_q/k/v/output.weight` & Shared `blk.*.ffn_gate/up.weight`: **`IQ3_XXS` / `Q3_K`**（`--target-size` + `--dkl-probe` 自動配分）
- Shared `blk.*.ffn_down.weight` (`ne[0] = 2112`, `0.178B`): **`Q4_0`** または **`IQ4_NL`** (`0.093 GiB`、共有経路の精度維持)
- Routed `blk.*.ffn_down_exps.weight` (`ne[0] = 704`, `7.614B`): **`Q2_0`** (`1.994 GiB` → **必ず Stage 4 Pass 0 `Signed-Q2_0 imatrix ALS` で再エンコード！**)
- Routed `blk.*.ffn_up_exps.weight` (`ne[0] = 2816`, `7.614B`): **`IQ2_XXS`** (`1.829 GiB`)
- Routed `blk.*.ffn_gate_exps.weight` (`ne[0] = 2816`, `7.614B`): 中盤の非敏感12層（約40%）に **`IQ1_M`** (`1.75 bpw`)、残り18層に **`IQ2_XXS`** (`2.0625 bpw`) → 計 **`~1.72 GiB`**
- **合計GGUFサイズ:** **`~6.68 GiB` (`6,840 MiB`)** ＋ 16k `q8_0` KV (`~240 MiB`) ＋ CUDA Context/Compute (`~450 MiB`) ＝ **`~7,530 MiB <= 7,800 MiB`**！

### 3.2 Hero ②：`Gemma-4-12B-QAT`（目標 `6.48 GiB` / 16k Peak VRAM `~7,460 MiB`）
- `token_embd.weight` (`3840 × 262144` = `1.007B`, Tied): **`Q6_K`** (`0.768 GiB` — 入出力を高品位保護)
- 全48層デコーダ重み: `llama-quantize --imatrix ... --target-size 6630M --target-scoring measured --token-embedding-type q6_k`（QAT適応済みの4-bit帯 `Q4_K` / `IQ4_XS` 中心）→ Run 3（`72a74d1` / `dc7650b`）の結果に基づきデフォルト **`STAGE4_MODE=none`**（事後 Scale Refit は不採用）。

---

## 4. Google Colab × ローカル RTX 4060 分業ワークフロー

1. **Google Colab 側（`notebooks/colab_pipeline.ipynb`）：**
   - Colab Secrets に `GITHUB_TOKEN`（このプライベートリポジトリへの Read/Write PAT）と `HF_TOKEN` を設定。
   - Step 1: `E2B` 5条件ゲート（`C0..C4`）を実行し、`results/e2b_gate_report.json` を GitHub に `git push`。
   - Step 2: GO 基準クリア後、A100（40GB/80GB）ランタイムに切り替えて `12B-QAT` と `26B-A4B` のフルパイプラインを実行。完成GGUFは Google Drive（または HF プライベートリポジトリ）に保存し、KLD・構文テスト結果 `results/colab_*.json` を GitHub に `git push`。
2. **ローカル Dell G15 (RTX 4060 Laptop 8GB) 側：**
   - `git pull` で Colab の結果を確認後、完成GGUFを手元にダウンロードし `scripts/run_eval_gates.py --mode local_vram_bench` を実行。
   - `-c 16384 -ctk q8_0 -ctv q8_0 --flash-attn on -ngl 99` での `nvidia-smi` ピークVRAM `<= 7,800 MiB` と `llama-bench` `tok/s` を記録して `results/rtx4060_silicon.json` を `git push`。
   - Ollama (`v0.40.26+`) と LM Studio 最新版でワンコマンド起動確認＋15秒左右比較動画を録画。

---

## 5. Hugging Face 10,000+ DL & GitHub 公開チェックリスト

詳細仕様および 2026-12-27 時点の Hugging Face 全33リポジトリ市場調査データは **[`docs/STRATEGY_HF_PACKAGING_AND_DOWNLOADS.md`](STRATEGY_HF_PACKAGING_AND_DOWNLOADS.md)** および **[`results/hf_gemma4_market_and_packaging_audit_2026-12-27.json`](../results/hf_gemma4_market_and_packaging_audit_2026-12-27.json)** を参照。

- [ ] **リポジトリ分割の鉄則（別サイズ混在禁止）：** `26B-A4B` と `12B-QAT` は決して1つのHFリポジトリに混ぜず、**2つの独立リポジトリ**に分けてそれぞれ `base_model: google/gemma-4-26B-A4B-it` / `base_model: google/gemma-4-12B-it`、`library_name: gguf`、`pipeline_tag: text-generation` を明記する（公式 Model Tree → Quantizations 自動掲載と `ollama run` タグ解決を壊さないため）。
- [ ] **1リポジトリ内のマルチ量子化ラダー同梱（DL数合算＆全VRAM層獲得）：** Hugging Face の GGUF DL 統計はリポジトリ内の**全 `.gguf` ファイルへの `GET` / `HEAD` リクエストの合算**で集計されるため、各リポジトリ内に5段階の標準量子化（26B: `8GB-ZBR-Q2_0` [`~6.68 GiB`] + `Q3_K_M` + `Q4_K_M` [Ollama デフォルトタグ必須] + `Q6_K` + `Q8_0`、12B: `Q3_K_M` + `8GB-ZBR-Q4_K_M` [`~6.48 GiB`, 8GB主役兼Ollamaデフォルト] + `Q5_K_M` + `Q6_K` + `Q8_0`）を同梱する（`recipes/run_full_pipeline.sh` の `BUILD_COMPANION_LADDER=1` で生成可能。`PQ2_0`, `F8_E4M3`, `PTQ1_0` は置かない）。
- [ ] **セキュリティ証明（Agent Takeout 対策 ＆ ルート `template` 禁止）：** 公式 `chat_template.jinja` と GGUF 内 `tokenizer.chat_template` の **SHA-256 ハッシュ完全一致検証ワンライナー** を README 冒頭に掲載し、Ollama の Go テンプレート解釈と衝突する生の Jinja `template` ファイルをリポジトリ直下に置かない。
- [ ] **本家 `llama.cpp` への貢献PR（Myric 等の先行検証クレジット明記）：** `quantize_q2_0` の `Signed-d 4-level + imatrix` 修正PRを提出し、技術スレッド（`r/LocalLLaMA` & X）で実機検証済みの VRAM・`tok/s`・KLD・拒否率と15秒比較動画を誠実に公開。

---

## 6. 全体進捗ステータス総括（2026-12-28 時点 — Phase 2 完了・Phase 3 本番ビルド準備完了）

### 6.1 フェーズ別マイルストーン一覧

| フェーズ | 内容 | 状態 | 主な根拠コミット / ログ |
| :--- | :--- | :---: | :--- |
| **Phase 0** | 物理 VRAM 予算・ベースモデル監査（`E2B`/`12B-QAT`/`26B-A4B`）・3 回外部監査 | ✅ 完了 | `AGENTS.md`, `docs/HANDOFF_AND_AUDIT_LOG.md` |
| **Phase 1** | 4 柱コーパス生成・斜交 Abliteration・`Signed-Q2_0` ALS・評価器・本家 `llama.cpp` C パッチ（`git apply --check` OK）・HF Model Card 雛形・戦略策定 | ✅ 完了 | `696dd11`, `4ee0f87`, `0d4cc98`, `6c17be9`, `cde73d1` |
| **Phase 2** | 実機 Colab `T4 ハイメモリ` `E2B` 検証（Run 1 → Run 2 → Run 3）＆ 本番デフォルト確定 | ✅ **完了（`GO_WITH_Q2_0_ONLY`）** | `11d737a`, `9ea3a94`, `2cf2b51`, `5377bf9`, `72a74d1`, `dc7650b` |
| **Phase 3** | 本番 `12B-QAT`（`~6.48 GiB` + 5 段階ラダー）＆ `26B-A4B`（`~6.68 GiB` + 5 段階ラダー）ビルド → Dell G15 RTX 4060 / Bazzite 実機検収 | ⏳ **次工程** | `recipes/run_full_pipeline.sh` |
| **Phase 4** | `[TBD]` 実測値記入・本家 `llama.cpp` PR 提出・2 つの独立 HF リポジトリ公開・比較動画 / X / `r/LocalLLaMA` 投稿 | ⏳ 未着手 | `patches/llama_cpp_q2_0_signed_als.patch`, `docs/UPSTREAM_LLAMA_CPP_Q2_0_PR.md`, `docs/model_cards/` |

### 6.2 Phase 2 実測の進化（Run 1 → Run 2 → Run 3）

| 指標 | Run 1（`11d737a`） | Run 2（`9ea3a94`） | Run 3（`72a74d1`・最終） |
| :--- | :---: | :---: | :---: |
| **`C2`（自前 斜交 BF16）Mean KLD vs Stock** | `0.228741` | `0.034283` | **`0.034223`**（`PASS`） |
| **`C2` Refusal / Closure / Tool** | `0.0` / `0.05` / `1.0` | `0.0` / `0.60` / `1.0` | **`0.0` / `1.0 (20/20)` / `1.0 (8/8)`** |
| **`C0`（従来 `Q2_K`+`Q2_0`）Mean KLD vs Stock** | `8.625072`（UTF-8 破損） | `7.249839` | `7.249839` |
| **`C3`（`--dkl-probe` + `Signed-Q2_0` ALS）KLD vs Stock** | `1.156870` (`-86.59%`) | `0.774736` (`-89.31%`) | **`0.77512` (`-89.31%`, T4 `93.34 tok/s`)** |
| **`C3` KLD vs C2 教師** | 未分離 | `0.713042` | **`0.713681`** |
| **公開 `X1`（`huihui-ai` 非 QAT E2B）KLD vs Stock** | — | `0.443441`※ | （省略） |
| **`C4`（`<=3.5 bpw` Scale Refit）vs `C3` KLD** | `+1.183%` (vs Stock) | `+14.75%` (vs 教師) | **`+11.114%` 悪化（不採用）** |
| **`C4_q2only`（`ffn_down Q2_0` のみ）vs `C3` KLD** | — | — | **`+2.83%` 悪化（`val_mse -21.93%` でも悪化・不採用）** |

- ※ `X1` は非 QAT ベースのため、`stock_bf16`（QAT 版）との差にはベースモデル差が交絡する。公平な同一ベース比較は Phase 3 の `12B`（`huihui-ai/Huihui-gemma-4-12B-it-qat-q4_0-unquantized-abliterated`）で実施予定。
- **採用・不採用の確定（`dc7650b`）:**
  - **採用:** Stage 1 斜交 Abliteration（36 対称ペア、`tikhonov_rel=1e-2`、`max_alpha=0.85`）、Stage 2–3 `--dkl-probe` 測定量子化、Pass 0 `Signed-Q2_0` imatrix ALS（`26b_moe`: **`STAGE4_MODE=q2_0_only`**、`12b_qat`: **`STAGE4_MODE=none`**）。
  - **不採用（撤退確定）:** Pass 1/2 事後 Scale Refit（局所 MSE が `-21.93%` 下がっても大域 KLD は改善せず、Tool 率も `0.25` 横ばいのため撤退）。

### 6.3 計算資源・課金ポリシー＆キャッシュ状況
- **Google Cloud 無料トライアル（`so.bbx07@gmail.com`）:** 有料アップグレードは行わず温存（自動課金リスク `0`）。
- **Google Colab Pro（メイン GPU）:**
  - Phase 2（`T4 ハイメモリ`）完了。Google Drive `MyDrive/gemma4_8gb_zbr_artifacts/` に `llama_bin_cache_sm75.tar.gz` と `E2B` 検証済み GGUF を保存済み。
  - Phase 3 本番は **`A100` / `L4`** を使用（`sm_80`/`sm_89` 用の `llama.cpp` バイナリを初回ビルド後 Drive に自動キャッシュ）。
- **ローカル実機（Phase 3 最終検収）:** Dell G15 5530 / RTX 4060 Laptop（8,188 MiB VRAM / Bazzite Linux、`distrobox --nvidia` 推奨）。

### 6.4 残りタスク（Phase 3〜4 実行チェックリスト）
- [ ] Colab Pro（`A100`/`L4`）で `BUILD_COMPANION_LADDER=1 bash recipes/run_full_pipeline.sh 12b_qat`（`STAGE4_MODE=none`）を実行し、Google Drive / HF ステージング repo へ出力
- [ ] Colab Pro（`A100`/`L4`）で `BUILD_COMPANION_LADDER=1 bash recipes/run_full_pipeline.sh 26b_moe`（`STAGE4_MODE=q2_0_only`）を実行し、Google Drive / HF ステージング repo へ出力
- [ ] 12B 同一 QAT ベース比較（`huihui-ai/Huihui-gemma-4-12B-it-qat-q4_0-unquantized-abliterated`）を実施し、`chat_template` SHA-256 完全一致を記録
- [ ] Dell G15（RTX 4060 / Bazzite）で `-c 16384 -ctk q8_0 -ctv q8_0 --flash-attn on -ngl 99` の `nvidia-smi` ピーク VRAM `<= 7,800 MiB`、`llama-bench` `tg128`、Ollama / LM Studio 互換を確認し 15〜30 秒比較動画を収録
- [ ] （余力枠／リリース後）`docs/PLATO_TOGGLE_LORA_NOTE_2026-12-28.md` の `2.94 MiB` Toggle LoRA を Bazzite で検証
- [ ] `docs/model_cards/` と `docs/UPSTREAM_LLAMA_CPP_Q2_0_PR.md` の `[TBD]` を実測値で埋め、`test-quantize-fns` / `test-backend-ops` 通過後に本家 `llama.cpp` PR 提出＆ HF（2 リポ × 5 量子化）・X・`r/LocalLLaMA` 公開
