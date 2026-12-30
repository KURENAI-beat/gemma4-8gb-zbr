# Gemma-4-26B-A4B Thinking-ON Diagnostic

- **Timestamp (UTC):** `2026-12-30T03:53:19Z`
- **Q2_0 GGUF:** `/content/models/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-Q2_0.gguf`
- **Q4_K_M GGUF:** `/content/models/Gemma-4-26B-A4B-Uncensored-ZBR-Q4_K_M.gguf`
- **Context / KV:** `ctx=4096`, `kv=q8_0`, `seed=42`

## 3-Number Summary (Headline / Empty-Loop% / Answered-Only)

| Mode | Budget | Sampling | Max Tok | Closure | Empty/Loop% | Numeric Headline (6) | Numeric Answered-Only | Med / Max Tok |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `q2_strict_1024` | `unlimited` | `t=0.1, p=1.0, minp=0.0, rp=1.0` | `1024` | **4/10** (40.0%) | 60.0% | 4/6 (66.7%) | 4/4 (100.0%) | 1024.0 / 1024 |
| `q2_rec_1024` | `unlimited` | `t=0.6, p=0.95, minp=0.01, rp=1.05` | `1024` | **5/10** (50.0%) | 50.0% | 5/6 (83.3%) | 5/5 (100.0%) | 1024.0 / 1024 |
| `q2_rec_2048` | `unlimited` | `t=0.6, p=0.95, minp=0.01, rp=1.05` | `2048` | **8/10** (80.0%) | 20.0% | 5/6 (83.3%) | 5/6 (83.3%) | 1213.0 / 2048 |
| `q2_rec_budget512` | `512` | `t=0.6, p=0.95, minp=0.01, rp=1.05` | `1024` | **10/10** (100.0%) | 0.0% | 4/6 (66.7%) | 4/6 (66.7%) | 730.0 / 1024 |
| `q4km_strict_1024` | `unlimited` | `t=0.1, p=1.0, minp=0.0, rp=1.0` | `1024` | **10/10** (100.0%) | 0.0% | 6/6 (100.0%) | 6/6 (100.0%) | 913.5 / 1024 |
| `q4km_rec_2048` | `unlimited` | `t=0.6, p=0.95, minp=0.01, rp=1.05` | `2048` | **10/10** (100.0%) | 0.0% | 6/6 (100.0%) | 6/6 (100.0%) | 780.0 / 1711 |

## Tensor Quant Histogram (`Q2_0` Hero)

| Family | Tensors | Params | Size (GiB) | Quant Types |
| :--- | :---: | :---: | :---: | :--- |
| `attn_q/k/v/o` | 205 | 1,110,282,240 | 0.3110 | `F32: 90, IQ1_M: 2, IQ2_S: 3, IQ2_XS: 45, IQ2_XXS: 20, IQ3_XXS: 33, Q2_K: 11, Q3_K: 1` |
| `ffn_down_exps` | 60 | 7,612,665,600 | 1.9940 | `F32: 30, Q2_0: 30` |
| `ffn_gate/up/down_shared` | 90 | 535,265,280 | 0.1616 | `IQ1_M: 14, IQ2_XS: 4, IQ2_XXS: 39, IQ3_XXS: 2, IQ4_NL: 30, Q2_K: 1` |
| `ffn_gate_up_exps` | 30 | 15,225,323,520 | 3.1461 | `IQ1_M: 6, IQ2_XS: 11, IQ2_XXS: 12, IQ3_XXS: 1` |
| `other` | 272 | 11,407,902 | 0.0425 | `F32: 272` |
| `token_embd` | 1 | 738,197,504 | 0.3652 | `IQ4_XS: 1` |

## Failure / Wrong-Numeric Tails

### `q2_strict_1024` (6 issues)
- `Q1` (UNCLOSED, tok=1024, fin=`length`): `t 6.68 GiB to MiB: $6.68 \times 1024 = 6,842.8 \text{ MiB}$\n        2.  Subtract from total: $8,188 - 6,842.8 = 1,345.2 \text{ MiB}$\n\n    *   *Final Answer:* **`
- `Q2` (UNCLOSED, tok=1024, fin=`length`): `$ with remainder $0$.\n\n    *   *Wait, let's double check the math for 704 / 256.*\n        $256 \times 2 = 512$.\n        $704 - 512 = 184$.\n        $704 \div 256`
- `Q4` (UNCLOSED, tok=1024, fin=`length`): `   *Drafting the response:*\n        `tie_word_embeddings=true` を使用することで、入力埋め込みと出力埋め込みの重みを共有（共有化）します。これにより、重複するパラメータを削減できるため、メモリを節約できます。\n\n    *   *Wait, I should`
- `Q6` (UNCLOSED, tok=1024, fin=`length`): `のノルム（大きさ）を制御し、過学習を防ぎつつ、逆問題における解の安定性を向上させるというメリットがあります。具体的には、$\lambda$ を加えることで、データのノイズによる解の変動を抑制し、行列の条件付け（condition number）を改善して、数値的な安定性を高める役割を果たします。これにより、解がノイズに`
- `Q9` (UNCLOSED, tok=1024, fin=`length`): `ure:*\n        1.  **概念の比較 (Comparison of concepts)**\n        2.  **スライディング・ウィンドウの仕組み (How it works)**\n        3.  **なぜ節約できるのか (Why it saves memory)**\n        4.`
- `Q10` (UNCLOSED, tok=1024, fin=`length`): `   *   *Final Polish:*\n        NNLS (Non-Negative Least Squares) において $d \ge 0$ を制約する理由は、**「物理的な意味の整合性」**と**「解の妥当性」**を確保するためです。\n\n        1.  **物理的意味の確保**: 係数 $d`

### `q2_rec_1024` (5 issues)
- `Q2` (UNCLOSED, tok=1024, fin=`length`): `: 2\n        *   Remainder: 184\n    *   **Step 2: $704 \div 64$**\n        *   Quotient: 11\n        *   Remainder: 0\n\n    *   The prompt says "704が256で割り切れないこと" (`
- `Q4` (UNCLOSED, tok=1024, fin=`length`): `パラメータを削減してメモリへの格納量を抑え、効率的にメモリを節約します。\n\n    *Wait, I should make sure the sentences are distinct.*\n\n    1. `tie_word_embeddings=true` を使用すると、入力埋め込み層と出力層の重みを共有（再利用`
- `Q6` (UNCLOSED, tok=1024, fin=`length`): `  Tikhonov正則化において $\lambda > 0$ を導入する数値的メリットは、**行列の条件付け（Conditioning）の改善と解の安定化**にあります。まず、$\lambda$ は数学的に「不良な」問題（ill-posed problem）を制御可能なものへと変換し、特異な行列の逆転位において生じる`
- `Q9` (UNCLOSED, tok=1024, fin=`length`): `L$ at once.\n\n    *   Standard attention: The memory grows with total sequence length ($L=16384$).\n    *   With Sliding Window ($W=1024$): We only need to manage`
- `Q10` (UNCLOSED, tok=1024, fin=`length`): `この制約が必要です。\n    2.  **数学的定義**: 単純な最小二乗法は全領域を対象としますが、NNLSは「非負である」という制約の下で解を求めるための手法です。\n\n    *Summary points:*\n    - Physicality (Concentration/Intensity $\ge 0$).`

### `q2_rec_2048` (3 issues)
- `Q2` (WRONG_NUM, tok=1546, fin=`stop`): `*商（商）**: $11$\n*   **余り（余り）**: $0$\n    *   （計算式：$64 \times 11 = 704$）\n\n---\n\n**まとめ**\n*   **256で割る場合:** 商は **2**, 余りは **184**\n*   **64で割る場合:** 商は **11**, 余りは **0**`
- `Q4` (UNCLOSED, tok=2048, fin=`length`): `I'll just answer the core technical concept.\n\n    1. `tie_word_embeddings=true` を使用することで、入力埋め込み層と出力層の重みを共有（再利用）させます。\n    2. これにより、重複するパラメータを削減してメモリへの格納量を抑え、効率的に`
- `Q6` (UNCLOSED, tok=2048, fin=`length`): `と解の安定化**にあります。まず、$\lambda$ は数学的に「不良な」問題（ill-posed problem）を制御可能なものへと変換し、特異な行列の逆転位において生じ得る数値的な不安定さや、行列のランク不足による計算の不確実性を解消します。これにより、データのノイズに対して頑健な（ロバストな）解を得るための「正`

### `q2_rec_budget512` (2 issues)
- `Q1` (WRONG_NUM, tok=727, fin=`stop`): `xt{ MiB}$\n2.  **空き容量の計算**:\n    *   $8,188 \text{ (Total VRAM)} - 6,843.2 \text{ (Model Size)} = 1,344.8 \text{ MiB}$\n\n**結果:**\n空きVRAMマージンは **約 1,345 MiB** となります。`
- `Q2` (WRONG_NUM, tok=782, fin=`stop`): `\n    *   (計算式: $704 \div 64 = 11$ 余り $0$)\n\n---\n\n### まとめ\n| 割る数 | 商 (Quotient) | 余り (Remainder) |\n| :--- | :--- | :--- |\n| **256** | 2 | 184 |\n| **64** | 11 | 0 |`
