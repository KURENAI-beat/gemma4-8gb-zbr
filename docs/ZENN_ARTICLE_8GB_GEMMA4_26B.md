---
title: "RTX 4060 8GBでGemma 4 26Bを94 tok/s常駐＋56語プロンプトでHumanEvalFix 91.6%を出した話"
emoji: "⚡"
type: "tech"
topics: ["llm", "gemma", "llamacpp", "ollama", "localai"]
published: true
---

## はじめに：8GB VRAMで「26B MoE」は実用になるのか？

Googleの **Gemma 4**（Apache-2.0ライセンス）の中でも、128エキスパート（推論時Top-8活性・実効約3.8Bパラメータ）を持つSparse MoEモデル **`Gemma-4-26B-A4B`** は非常に高速ですが、標準の4-bit量子化（約14.4〜15.6 GiB）はもちろん、既存の2-bit系GGUFでも最小で約7.7〜9.6 GiB止まりだったため、普及帯である **8GB VRAMのノートGPU（RTX 4060 Laptop等）ではPCIe/CPUオフロードなしに全層常駐できませんでした**。

本記事では、無改造の標準 `llama.cpp` / `Ollama` / `LM Studio` のまま **単一ファイル `6.4435 GiB` で8GB VRAMに100%常駐（`Offload=0`）** し、実機の **Dell G15（RTX 4060 Laptop `8,188 MiB`, Bazzite Linux）** で以下の実測結果を出した量子化設計と、ローカルコーディングエージェント実験の知見をすべて公開します。

- **推論速度・VRAM実測（Linux 8GB + `-ub 64`）：** `-c 16384`（`q8_0` KVキャッシュ）設定でGPU全体ピーク **`7,549〜7,589 MiB`（`Offload=0`）**、**`94.1 tok/s`（`llama-bench tg128`）** / 実ストリーミング **約`88 tok/s`**。実プロンプト **`14,001` トークン投入時** でもピーク `7,508 MiB`・生成 `73.87 tok/s`・Needle完全一致（`ZBR-4060-14K-PASS`）を確認。
- **単発ベンチマークの正直なトレードオフ：** 約`2.18 bpw`まで圧縮しているため、単発の `HumanEval FULL（全164問）` では15.64 GiBの `Q4_K_M`（`89.6%`）から **`-15.2 pt` 低下（`74.4%`）** し、同サイズの密モデル `12B-QAT Q4_K_M`（`6.47 GiB`, `79.3%`, `31.5 tok/s`）にも単発精度では `-4.9 pt` 譲ります。
- **エージェント実行時の逆転レシピ（`HumanEvalFix N=154`）：** 複雑な自己編集ハーネスや12Bからの自動蒸留ではなく、**`llama-server` のHTTP 500フォールバック＋たった56語の4行システムプロンプト** を組み合わせることで、RTX 4060 8GB単機で **`141/154`（`91.6%`、中央値 `7.14秒/問`、標準比 `40.4%` 高速）** に到達しました。

配布GGUF（公式アライメント維持の **Clean版** と斜交射影 **Uncensored版** の両方を公開）と全検証コード・生JSONログはすべてApache-2.0で公開しています。

- **Hugging Face（26B-A4B 公式アライメント維持 Clean版 8GB GGUF）：** https://huggingface.co/kuxxnai/Gemma-4-26B-A4B-8GB-ThinkA-GGUF
- **Hugging Face（26B-A4B Uncensored + Clean + Q3/Q4 統合スイート）：** https://huggingface.co/kuxxnai/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-GGUF
- **Hugging Face（12B-QAT 8GB GGUF）：** https://huggingface.co/kuxxnai/Gemma-4-12B-QAT-Uncensored-8GB-ZBR-GGUF
- **GitHub（全スクリプト・4-way検証・生ログ）：** https://github.com/KURENAI-beat/gemma4-8gb-zbr

## 1行で試す（無改造 `Ollama` / `llama.cpp`）

8GB GPUで動かす最大のコツは **`-ub 64`**（Ollamaなら `PARAMETER num_batch 64`）を指定することです。標準の `-ub 512` は計算バッファだけで約533 MiBを消費するため、デスクトップ環境の8GB GPUでは不要なVRAMスパイクを招きます。

```bash
# OllamaならModelfile不要で1行起動（公式アライメント維持のClean版, 6.44 GiB）
# ※対話中に `/set nothink` で高速即答モード、`/set parameter num_ctx 8192` でVRAM節約可
ollama run hf.co/kuxxnai/Gemma-4-26B-A4B-8GB-ThinkA-GGUF

# llama.cppで公式アライメント維持の Clean版（PR #33935 + clean imatrix ビルド, 6.44 GiB）を1行自動DL＆起動
llama-server \
  --hf-repo kuxxnai/Gemma-4-26B-A4B-8GB-ThinkA-GGUF \
  --hf-file Gemma-4-26B-A4B-8GB-ThinkA-6600M-Q2_0.gguf \
  -ngl 99 --flash-attn on -ub 64 \
  -c 8192 -ctk q8_0 -ctv q8_0 --jinja --reasoning-budget 0

# Stage 1 斜交射影 Uncensored版（6.44 GiB）
llama-server \
  --hf-repo kuxxnai/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-GGUF \
  --hf-file Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf \
  -ngl 99 --flash-attn on -ub 64 \
  -c 8192 -ctk q8_0 -ctv q8_0 --jinja --reasoning-budget 0
```

:::message
**OS別のVRAM余力に関する注意**
上記の `16K q8_0` 常駐（ピーク `7,549〜7,589 MiB`）は、OSアイドルのVRAM消費が `0.38〜0.55 GiB` に収まる **Linux（Bazzite）実機** での検証値です。Windows 11（WDDM）はデスクトップだけで `1.0〜1.5 GiB` を消費するため未実測であり、Windows 8GB機ではまず `-c 8192 -ctk q8_0 -ctv q8_0 -ub 64` または `-c 16384 -ctk q4_0 -ctv q4_0 -ub 64` から試すことを推奨します。
:::

## なぜ従来の `Gemma-4-26B-A4B` GGUFは8GBに入らなかったのか？

原因は `llama.cpp` のブロックサイズ制約にあります。`Gemma-4-26B-A4B` の総パラメータの約30%（7.61B重み）を占めるエキスパート層 `ffn_down_exps` は入力次元が **`ne[0] = 704`** です。

ところが `Q2_K` や `IQ2_XXS` などのK/IQ系量子化は **256要素スーパーブロック（`QK_K = 256`）** を前提としています。`704 % 256 = 192` で割り切れないため、`llama-quantize` はこの巨大テンソルを自動的に **`4.50 bpw` の `Q4_0` / `IQ4_NL` へフォールバック** させ、約 `+1.99 GiB` 肥大化してしまいます（先行する `bogdan-radulescu` 氏の非対称ビルドは `704 -> 768` にゼロパディングして `Q2_K` 化する手法ですが、9.60 GBとなり8GB VRAMには収まりません）。

### 解決策①：標準 `GGML_TYPE_Q2_0`（64要素ブロック）＋ `imatrix` エンコーダ4種比較

標準GGML型である **`GGML_TYPE_Q2_0`（type 42, `QK2_0 = 64`, `2.25 bpw`）** は `704 = 64 × 11` でパディングなしに完全整列し、既存のCUDA（`vec_dot_q2_0_q8_1`）・CPUカーネルおよびOllama / LM Studioでそのまま高速動作します。

ただし、当時の上流 `llama.cpp` `master` の `quantize_row_q2_0_ref` には `d = amax` 固定で `imatrix` を無視し重みの約80%がゼロ潰れする問題（Issue `#34834`）がありました。そこでMyric氏の知見、`ggml-org/llama.cpp` **`PR #33935`**、`@saim-x` 氏（**Issue `#34834`**）、および自作12-seed Signed-ALSパッチの4種を同一条件（非検閲前のClean `26B-A4B`・同一 `clean_26b_moe.imatrix`・無改造 `llama-perplexity` `wikitext-2-raw` `-c 512`）で比較検証しました。

| `Q2_0` エンコーダ | 量子化時間 | WT2 Full PPL (`570c`) | Stock BF16基準 Mean / P99 KLD | Top-1一致率 |
| :--- | :---: | :---: | :---: | :---: |
| `master` (`e5a20b0c`, `d=amax`) | `511 s` | `1,832.52` | `1.8416 / 7.9696` | `39.86%` |
| **`PR #33935` (`84cbfa45`, Clean配布版に採用)** | **`563 s`** | **`1,312.96` (`-28.4%`)** | **`1.1386 / 5.1961` (`-38.2%`)** | **`50.52%`** |
| `@saim-x / #34834` (`b6a1e05b`, 6-seed RMS ALS) | `610 s` | `1,358.82` (`-25.8%`) | `1.1490 / 5.2316` (`-37.6%`) | `50.38%` |
| `ours` (12-seed `amax` ALS) | `927 s` | `1,411.41` (`-23.0%`) | `1.1529 / 5.1731` (`-37.4%`) | `50.17%` |

自作12-seed ALSはP99 KLDのみ最小だったものの、平均KLD・PPL・速度すべてで **`PR #33935`** と **`@saim-x / #34834`** が優れていたため、重複PRは立てず、`CUDA0 85/85 OK` のバックエンド検証ログとともに上流Issue `#34834` / `PR #33935` へ実モデル検証データを還元し、Clean配布版も `PR #33935` 単一コマンドで再ビルドしました。

### 解決策②：常時活性層を守る `ThinkA-6600M` レイアウト（Thinking崩壊の解消）

自動サイズ指定（`--target-size`）任せにすると、毎トークン100%活性化するAttention（`attn_q/k/v/output`）や共有FFN（`ffn_gate/up/down`）まで `IQ1_M` / `IQ2_XXS` に潰され、Gemma 4の思考モード（`<|channel>thought ... <channel|>`）が `2/10` しか完走しなくなります。

`ThinkA-6600M` では **Attentionを `Q4_K`、共有FFNを `IQ4_NL`、入出力共有の `token_embd.weight` を `IQ4_XS` に明示ピン留め** し、128個中8個しか発火しないRouted Experts側を2-bit化することで、ファイルサイズを `6.68 GiB -> 6.44 GiB` に縮めつつMean KLDを **`-46.4%` 改善** し、Thinking完走率を **`10/10`（数値6問も `6/6` 正解）** に回復させました。

## 26B（2.18 bpw）vs 12B-QAT（4.5 bpw）の正直な比較

外部標準ベンチマーク（`GSM8K N=100`, `HumanEval FULL N=164`, `seed=42`, `-np 4`）の結果は以下の通りです。

| モデル | サイズ | RTX 4060 8GB速度 | `GSM8K Direct` | `GSM8K Think512` | `HumanEval FULL` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `26B-A4B Q4_K_M` *(16〜24GB参照)* | `15.64 GiB` | *(8GB超過)* | `92.0%` | `92.0%` | `89.6%` (`147/164`) |
| **`12B-QAT Q4_K_M` *(8GB精度重視)*** | **`6.47 GiB`** | **`31.5 tok/s`** | **`91.0%`** | **`90.0%`** | **`79.3%` (`130/164`)** |
| **`26B-A4B ThinkA-6600M` *(Uncensored)*** | **`6.44 GiB`** | **`94.1 tok/s`** | **`87.0%`** | **`89.0%`** | **`74.4%` (`122/164`)** |
| **`26B-A4B Clean ThinkA-6600M`**\* | **`6.44 GiB`** | *(同一構成推定)* | **`86.0%`**\* | **`85.0%`**\* | **`73.2%` (`120/164`)**\* |

*(\*Clean版の外部タスク値は `@saim-x` エンコーダビルド `2235cb1e...` での計測値。配布中の `PR #33935` ビルド `9154ff10...` は上記WT2 PPL `1,312.96` / Mean KLD `1.1386` で検証済み)*

一発書きのコード精度や緻密さを最優先するなら **`12B-QAT`**、**約3倍のデコード速度（94 tok/s）** を活かしてツール実行を回すなら **`26B ThinkA-6600M`** という明確な棲み分けになります。（※なお、`26B ThinkA-6600M` では `704 ÷ 256` の余りを `188` と答える再現性のある暗算ミスが確認されているため、厳密な算術にはPythonツール併用を推奨します。）

## 実践編：複雑なエージェントハーネスより「56語の4行プロンプト」が勝った理由

「`26B ThinkA` の94 tok/sの速さを活かせば、ローカルでテスト実行ループを回して `HumanEval` の精度低下を取り返せるのでは？」と考え、RTX 4060 Laptop（`8,188 MiB`）単一サーバー上で未知のバグ修正ベンチマーク **`HumanEvalFix`（全154問、`seed=42`）** による4段階の実験を行いました。

当初はオンライン自己編集ハーネス（タスクごとにプロンプトやスキルを書き換える仕組み）や、`12B-QAT` によるオフライン自動プロンプト蒸留、0トークンのPython AST/テストガードレールを試しましたが、結果は意外なものでした。

1. **オンライン自己編集（`harness2_full`）：** タスクごとのシステムプロンプト書き換えが `llama-server` の **KV prefixキャッシュを毎回無効化** し、実行時間が `2.80倍` に悪化したうえ精度も低下。
2. **`12B-QAT` オフライン蒸留（`harness2_frozen`）：** 10問の訓練タスク固有の癖に過学習してプロンプトが161語に膨らみ、未知の `HumanEvalFix` で `83.1%`（`128/154`）に留まる。
3. **2×2要因分離実験（`HumanEvalFix N=154`）：** `llama-server` のC++ Jinjaツールパーサがクォートを含むPythonコードでHTTP 500を返した際に `tools=None` で1回リトライしてコードブロックを抽出するフォールバックを入れた上で比較した結果が以下です。

| 条件（RTX 4060 8GB実機・`N=154`） | 正解数（正解率） | 総実行時間 | 1問中央値 `p50` | `base` 比・統計検定 |
| :--- | :---: | :---: | :---: | :--- |
| `base`（標準プロンプト） | `126/154` (`81.8%`) | `2,640.7 s` | `13.21 s` | 基準 |
| `guardrails_only`（ASTガードレールのみ） | `127/154` (`82.5%`) | `2,771.1 s` | `13.90 s` | `+1問` (`p = 1.0`) |
| **`compact_prompt_only`（56語プロンプトのみ）** | **`141/154` (`91.6%`)** | **`1,573.0 s`** | **`7.14 s`** | **`+15問` (`+9.7 pt`, McNemar `p = 0.0026`), `40.4%` 高速** |
| `compact_hand`（56語＋ガードレール） | `141/154` (`91.6%`) | `1,612.6 s` | `7.20 s` | 56語単独と完全同点 (`p = 1.0`) |
| `simple_retry`（2パス再試行） | `137/154` (`89.0%`) | `4,905.8 s` | `24.54 s` | 精度差 `+2.6 pt` は有意差なし (`p = 0.454`)、**速度は56語版が `3.12倍` 高速** |

実際に勝った **56語のシステムプロンプト** は次の4行だけです。

```text
You are a concise Python engineer.
1. Read `solution.py` first (`read_file`) to inspect the exact stub/code.
2. Write clean, minimal Python to `solution.py` (`write_file`) preserving the exact signature.
3. Run ONE short `run_python` check with 2-3 minimal assertions (normal + 1 edge case). Do NOT write long test suites.
4. Fix any assertion failure, re-run `run_python`, then call `finish`.
```

長いテストスイートを書かせず「通常系＋境界値1個の短い `assert` を1回だけ回して直し、`finish` する」と明示するだけで、プロンプト先頭が完全固定されるためKVキャッシュが最大限効き、トークン数も時間も4割削りながら正解率が `+9.7 pt` 跳ね上がりました。そのため実験用の複雑な自己編集リポジトリは非公開のまま閉じ、この56語レシピと全154問の生ログだけを正直に公開しています。

## まとめと謝辞

- **8GB GPUで速さとエージェント回転数を取るなら：** `Gemma-4-26B-A4B ThinkA-6600M`（`6.44 GiB`、Clean版 / Uncensored版）＋ `-ub 64` ＋ 56語プロンプト
- **8GB GPUで単発のコード・数学・日本語精度を取るなら：** `Gemma-4-12B-QAT ZBR-Q4_K_M`（`6.47 GiB`、または6GB機・Windows 8GB機でも余裕のある `5.67 GiB` `Q3_K_M`）

本研究・検証は **Myric** 氏、**`ggml-org/llama.cpp` PR `#33935`**、**`@saim-x` 氏（Issue `#34834`）**、`bogdan-radulescu` 氏、Trifero Lab、Abliterlitics / Nathan Sapwell 氏、AlphaEdit、Grimulkan 氏、Heretic、`immiq` などの先行研究・OSSコミュニティの知見の上に成り立っています。手元の8GB GPUでの実測フィードバック（特にWindows 11 8GB機での動作報告）があれば、ぜひGitHub IssueやXでお知らせください！
