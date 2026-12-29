# Launch & `harness2-local` Roadmap（2026-12-29）

## 1. Phase 3 確定実績サマリー（Colab Pro `L4 / sm_89`）

| 項目 | `12B-QAT` (`Q4_K_M` Hero ②) | `26B-A4B` (`Q2_0` ALS Hero ①) |
| :--- | :---: | :---: |
| ファイルサイズ | **`6.4745 GiB`** (`6,951,992,320 B`) | **`6.6797 GiB`** (`7,172,225,088 B`) |
| 量子化方式 | `STAGE4_MODE=none` (`--dkl-probe` `chunks=4`) | `--target-scoring estimated` + 4-pillar `imatrix` (295 tensors) + Pass 0 `Signed-Q2_0` ALS 30/30 層 (**MSE `-74.96%`**, `0 B`) |
| `tg128` / `pp512` (L4) | `32.6` / `1,957.86 tok/s` | **`113.59`** / **`2,939.02 tok/s`** |
| 拒否率 (20p) / Tool (8p) | **`0.0`** / **`1.0`** | **`0.0`** / **`1.0`** |
| `chat_template` SHA-256 | 完全一致 (`ae53464b...`) | 完全一致 (`ae53464b...`) |
| KLD vs `abliterated_bf16_teacher` | `median=0.0329`, `mean=0.2641`, `p99=3.7926` | `median=0.3430`, `mean=0.9494`, `p99=6.4555` (`PPL=16.50`) |
| Closure @ `temp=0.1` (`direct`/`think`) | `1.00` / `0.60` | `0.90` / `0.20` |
| `16k q8_0` Peak VRAM (L4) | `7,800.0 MiB`（余裕 0 MiB） | `7,990.0 MiB`（`+190 MiB` 超過） |
| 現状保管先 | Drive + HF private 全 5 段（`Q3_K_M`〜`Q8_0`） | Drive + HF private 3 段（`Q2_0`/`Q3_K_M`/`Q4_K_M`；`Q6_K`/`Q8_0` は Public 化後に追加） |

### 誠実な実用性ポジショニング（`AGENTS.md` #6）
- **`12B-QAT`（6.47 GiB）:** 普段使いの主力（高精度日本語・コーディング・Thinking・Tool Call）。
- **`26B-A4B`（6.68 GiB）:** **Non-Thinking Instant / Tool-Call / 高速チャット・RP 特化**（`113.6 tok/s`・`8/8` Tool Call）。2.27 bpw ゆえ長文 `<|think|>` で算術ミス・ループが出やすい点は隠さず開示し、**Wave 2 の `harness2-local` で外付け補正に挑戦**する。

---

## 2. 次ステップ：Dell G15（RTX 4060 Laptop `8,188 MiB` / Bazzite Linux）実機検収

- 検証スクリプト: [`scripts/run_bazzite_silicon_check.py`](../scripts/run_bazzite_silicon_check.py)（`e66b330`、`--self-test` PASSED）
- 計測前の必須条件:
  1. デスクトップ描画を **iGPU** 側へ寄せ、RTX 4060 待機 VRAM を `<= 150 MiB` に空ける（dGPU 直結 HDMI は避けるか記録）。
  2. `auto-powersave.service` が `active` なら計測中のみ停止し、終了後に復元。
  3. スイープ対象: `16384:q8_0`, `12288:q8_0`, `8192:q8_0`, `16384:q4_0`（`Offload=0` ＆ `peak_vram_mib <= 7,800 MiB` を満たす実用コンテキストを確定）。
  4. サンプリング比較: `strict_temp01` vs 推奨設定（`--temp 0.6 --top-p 0.95 --min-p 0.01 --repeat-penalty 1.05`）。
  5. `results/rtx4060_silicon.{json,md}` を `main` へプッシュ。

---

## 3. 公開戦略（2 Wave 構成）

### Wave 1：Hugging Face モデル 2 リポジトリ ＋ `llama.cpp` 上流 PR（投稿 1 本集中＋HF Collection）
- **HF リポジトリをサイズ別に 2 本へ分離（Model Tree / Ollama `:Q4_K_M` / 自動 `Hardware compatibility` 表を維持するため）:**
  - `kuxxnai/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-GGUF`（`2-bit Q2_0 7.17 GB` が先頭に並ぶ！Public 化後に `Q6_K`/`Q8_0` 追加）
  - `kuxxnai/Gemma-4-12B-QAT-Uncensored-8GB-ZBR-GGUF`（`Q3_K_M`〜`Q8_0` 全 5 段）
  - 2 本を **1 つの HF Collection** にまとめ、X / `r/LocalLLaMA` 投稿は **1 本に集約**（15 秒比較動画付き）。
- **`ggml-org/llama.cpp` 上流 PR:** `patches/llama_cpp_q2_0_signed_als.patch`（`test-quantize-fns` / `test-backend-ops` 通過後に提出）。

### Wave 2：`harness2-local`（Apache-2.0 別リポジトリ・別 X 投稿）
- **`google-research/harness2`（Apache-2.0）** は公式が Vertex AI + `gcloud` + 3 大ベンチマーク（Docker 等）必須。
- これを `gcloud` 不要・`llama-server` / Ollama 直結・任意タスク CLI 対応にした **非公式ローカル拡張 `harness2-local`** として別 GitHub リポジトリで公開。
- **ライセンス・商標整理:** Apache-2.0 `LICENSE` と論文引用（arXiv:2610.14224）を維持し、「非公式ローカル対応版」と明記、Google ロゴや `third_party/` 外部データセットは同梱しない。
- **キラー実験:** `26B-A4B (6.68 GiB)` を Executor にして `arith_704` / Tool-loop タスクで **重み変更ゼロの Before / After** を計測し、最適化済みハーネスを HF の `26B-A4B` リポジトリにも同梱配布して GitHub ↔ HF で相互送客する。
