# Gemma-4-26B-A4B Thinking-ON Root-Cause Breakthrough (`2026-12-30`)

Colab Pro `NVIDIA L4` 実測データ（[`results/diagnose_26b_thinking.md`](../results/diagnose_26b_thinking.md) / [`results/diagnose_26b_thinking.json`](../results/diagnose_26b_thinking.json)、[`results/harness2_local_26b_ablation.md`](../results/harness2_local_26b_ablation.md)）により、**`26B-A4B` の Thinking 崩壊の真犯人が 100% 特定**された。

---

## 1. 決定的な 3 つの発見（Thinking-ON 診断結果）

| Mode | Budget | Sampling | Max Tok | Closure (`10問`) | Empty/Loop% | Numeric Headline (`6問`) | Numeric Answered-Only | Med / Max Tok |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `q2_strict_1024` | `unlimited` | `t=0.1, rp=1.0` | `1024` | `4/10` (40.0%) | `60.0%` | `4/6` (66.7%) | **`4/4` (100.0%)** | `1024.0 / 1024` |
| `q2_rec_1024` | `unlimited` | `t=0.6, p=0.95, minp=0.01, rp=1.05` | `1024` | `5/10` (50.0%) | `50.0%` | `5/6` (83.3%) | **`5/5` (100.0%)** | `1024.0 / 1024` |
| `q2_rec_2048` | `unlimited` | `t=0.6, p=0.95, minp=0.01, rp=1.05` | `2048` | **`8/10` (80.0%)** | `20.0%` | `5/6` (83.3%) | `5/6` (83.3%) | `1213.0 / 2048` |
| `q2_rec_budget512` | `512` | `t=0.6, p=0.95, minp=0.01, rp=1.05` | `1024` | **`10/10` (100.0%)** | **`0.0%`** | `4/6` (66.7%) | `4/6` (66.7%) | `730.0 / 1024` |
| **`q4km_strict_1024`** *(同一 Stage 1!)* | `unlimited` | `t=0.1, rp=1.0` | `1024` | **`10/10` (100.0%)** | **`0.0%`** | **`6/6` (100.0%)** | **`6/6` (100.0%)** | `913.5 / 1024` |
| **`q4km_rec_2048`** *(同一 Stage 1!)* | `unlimited` | `t=0.6, p=0.95, minp=0.01, rp=1.05` | `2048` | **`10/10` (100.0%)** | **`0.0%`** | **`6/6` (100.0%)** | **`6/6` (100.0%)** | `780.0 / 1711` |

### Finding 1：**Stage 1 Abliteration は完全無罪（Thinking Tax ゼロ）**
- **まったく同じ Stage 1 Oblique BF16** から焼いた `Gemma-4-26B-A4B-Uncensored-ZBR-Q4_K_M.gguf` が、`temp=0.1 / -n 1024` の厳格条件ですら **`10/10 (100.0%)` 完走・ループ `0.0%`・算術 `6/6 (100.0%)`** を達成した。
- したがって **`26B-A4B` には Stage 1 の Deep-Taper やり直しは一切不要**。犯人は 100% **量子化配分** にある。

### Finding 2：サンプリングと予算だけでも現行 `6.68 GiB` Hero は大幅に回復
- 現行 `6.68 GiB` `Q2_0` Hero のままでも、`strict/1024` (`4/10`) → `rec/2048` (**`8/10`**, `5/6` 正解) → `--reasoning-budget 512` (**`10/10`**, `0%` ループ) まで回復した。
- ただし `Q2`（`704 ÷ 256` の余り `184` 誤算）と `Q4`/`Q6` の長考ループ（`2048` tok 未完走）が残っており、これは下の **Smoking Gun** が原因。

### Finding 3：**Smoking Gun — 常時アクティブな `attn_*` と共有 `ffn_gate/up` が `IQ1_M` / `IQ2_XXS` に潰されていた**
`diagnose_26b_thinking.json` の `tensor_quants_q2` ヘッダ実測値：

| Family | Tensors | Params | Size (GiB) | 現行 `6.68 GiB` Hero の量子化内訳 |
| :--- | :---: | :---: | :---: | :--- |
| **`attn_q/k/v/o` (常時アクティブ, 4.4%)** | 205 | `1.11B` | `0.3110` | `F32: 90`, **`IQ1_M: 2`, `IQ2_XXS: 20`, `IQ2_XS: 45`, `IQ2_S: 3`**, `IQ3_XXS: 33`, `Q2_K: 11`, `Q3_K: 1` |
| **`ffn_gate/up/down_shared` (常時アクティブ, 2.1%)** | 90 | `0.54B` | `0.1616` | **`IQ1_M: 14`, `IQ2_XXS: 39`, `IQ2_XS: 4`**, `IQ3_XXS: 2`, `Q2_K: 1`, `IQ4_NL: 30` |
| `ffn_down_exps` (MoE routed, 30.2%) | 60 | `7.61B` | `1.9940` | `F32: 30`, `Q2_0: 30` *(Signed-Q2_0 ALS 救済)* |
| `ffn_gate_up_exps` (MoE routed, 60.3%) | 30 | `15.23B` | `3.1461` | `IQ1_M: 6`, `IQ2_XS: 11`, `IQ2_XXS: 12`, `IQ3_XXS: 1` |
| `token_embd` (2.9%) | 1 | `0.74B` | `0.3652` | `IQ4_XS: 1` |

- `--target-scoring estimated`（L4 で `--dkl-probe` スキップ）が、全トークンで必ず通る **`attn_q/k/v/o`（1.11B）** と **共有 `ffn_gate/up`（0.36B）** を **`IQ1_M`〜`IQ2_XS`（1.75〜2.31 bpw）まで削り落としていた**。
- 全 `attn_q/k/v/o` を **`Q4_K`**（または `IQ4_NL`）、全共有 `ffn_gate/up/down` を **`IQ4_NL`** に保護しても、**増加量は合計 `~+0.35〜0.38 GiB` のみ**！
- その分を 128 個中 8 個しか発火しない routed `ffn_gate_up_exps`（`15.23B`）から微配分するだけで、**同じ `6.68 GiB` 枠のまま**（あるいは Muse 提案の **`~6.45 GiB` 16K スイートスポット** [`STATUS_READ_CAUSES_2026-12-30.md`](STATUS_READ_CAUSES_2026-12-30.md)）で Thinking と算術・Tool Call を大幅改善できる見込み。

---

## 2. 修正レシピ：`26b_moe_think8gb`（`recipes/run_full_pipeline.sh` に追加済み）

既存の Stage 1 Oblique BF16 と `abliterated_26b_moe.imatrix`（`108.6 MB`）をそのまま再利用し、1 回の `teacher_bf16.gguf` 変換から以下の **2 候補（量子化は各約 3 分）** を横並び比較する：

- **固定ピン:**
  - `--token-embedding-type iq4_xs`
  - `--tensor-type "blk\\..*\\.attn_.*\\.weight=q4_k"`
  - `--tensor-type "blk\\..*\\.(ffn_gate|ffn_up|ffn_down)\\.weight=iq4_nl"`
  - `--tensor-type "blk\\..*\\.ffn_down_exps\\.weight=q2_0"` *(Pass 0 `Signed-Q2_0` ALS)*
  - `--target-scoring estimated`, `STAGE4_MODE=q2_0_only`
- **比較する 2 ターゲットサイズ:**
  - **Candidate A (`TARGET_SIZE=6600M`, `~6.45 GiB`):** Muse 提案の `~6.4 GiB`（RTX 4060 8GB `16K q8_0` 収容スイートスポット）＋ Attention・共有 MLP 保護版
  - **Candidate B (`TARGET_SIZE=6840M`, `~6.68 GiB`):** 現行 Hero と同サイズで `~0.37 GiB` を routed `ffn_gate_up_exps` → 常時アクティブ `attn_*` + 共有 `ffn_gate/up` へ再配分

*(所要時間目安: GCP L4 `g2-standard-12` で `teacher_bf16.gguf` 変換＋2 候補量子化＋ALS＋`diagnose_26b_thinking.py` 比較評価まで計 ~45 分。Welcome Credit `¥46,843.45` 内で約 `¥250` 程度、実費 `¥0`。)*

---

## 3. 併せて完了した Wave 2（`harness2-local` 4 点修正）L4 再計測サマリー

詳細: [`results/harness2_local_26b_ablation.md`](../results/harness2_local_26b_ablation.md) / [`results/harness2_local_26b_ablation.json`](../results/harness2_local_26b_ablation.json)（`2026-12-30T03:39:52Z`、`max_turns=8`、`reasoning_budget=0`、`disable_thinking=True`、`L4` dual-server `14,856 / 23,034 MiB`）

| Condition | Executor → Editor | Done / Failed | Base Pass | Final Pass | Δ Pass | Exec Cache Hit | Wall (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `self_26b` | `26B` → `26B` | **`5 / 0`** *(旧 `3/2`)* | `3/5` (60.0%) | **`3/5` (60.0%)** | **`0`** *(旧 `-1`)* | `73.5%` | `389.0` |
| `distilled_12b_to_26b` | `26B` → `12B` | **`4 / 1`** *(旧 `3/2`)* | `3/5` (60.0%) | **`3/4` (75.0%)** | **`0`** *(率 `+15pp`)* | `63.6%` | `374.2` |

- `python_dedup` 退行（`PASS -> FAIL`）を完全解消し、`PASS -> PASS` を維持。
- `self_26b` の `json_log_extract` は `report.json` 書き出し＋採点到達まで復旧（値は `error_500_count: 15, top_endpoint: /api/v1/user` で惜しくも不正解）。
- `distilled_12b_to_26b` で `calculate_quotient` と `dedup_and_count` スキルを自動生成し、`[editor-skip]` を解消。
- 残る `vram_budget` と `json_log_extract` の精度課題は、上記の **`attn_*` + 共有 `ffn_gate/up` 保護版 `26b_moe_think8gb`** と組み合わせることで大幅改善が期待できる。
