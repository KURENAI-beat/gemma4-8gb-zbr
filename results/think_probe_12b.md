# 12B think完走率 切り分け (2026-12-29, bazzite RTX 4060 Laptop)

`Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf` の think closure が
5〜6/10 だった原因を切り分けた。生データ: `think_probe_zbr.json` /
`think_probe_std_q40.json`。

## 結論

主因は単なるトークン上限ではなく、ZBR側で思考チャネル内の
「推敲ループ」に入り `<channel|>` を閉じられないこと。
未Abliterationの標準QATは同じ10問・同じ条件で両サンプリングとも
10/10完走した。Abliteration/ZBRビルド由来が濃厚だが、
「Abliterationそのもの」と「スケール再適合・量子化レシピ」の分離は未了
(比較が標準Q4_0 vs ZBR Q4_K_M+再適合のため。分離には未Abliterationのまま
同じZBRレシピで焼いた対照ビルドが必要)。

## 再現条件

- 前回 `results/rtx4060_silicon.json` は集計のみで失敗問が残っていなかったため、
  think 10問を再実行して失敗問を特定 (元実行はseed未指定、今回は `--seed 42` 固定)
- ctx2048、KV q8_0、`-ub 64`、`-n 1024`、performanceプロファイル
- strict = temp0.1 / repeat-penalty 1.0
- recommended = temp0.6 / top-p0.95 / min-p0.01 / repeat-penalty 1.05
- `-n 2048` 再実行は ctx4096 で実施

## ZBR 12B

| 条件 | -n 1024 | 失敗問 | -n 2048再実行 |
|---|---|---|---|
| strict | 7/10 | Q2(704の割り算)、Q4(tie_word_embeddings)、Q9(SWA) | Q9のみ完走 (1,441tok)。Q2・Q4は2,047tokでも未完走 |
| recommended | 6/10 | Q2、Q4、Q6(Tikhonov)、Q9 | Q2 (1,382tok)・Q4 (1,496tok)・Q9 (1,502tok) 完走。Q6は2,047tokでも未完走 |

- 全失敗問が1023トークンで上限到達。形式崩れやEOS誤爆ではなく、
  思考が閉じないまま上限に当たる形
- 末尾は同一フレーズの完全反復というより、答えの文案を何度も書き直す
  推敲ループ (Q4 strictは同じ結論文を23回、Q6 recommendedは同じ一文を
  11回以上言い換え続けて未完走)
- 成功問も351〜999トークンと長考気味

## 標準モデルとの比較

- 標準QAT Q4_K_M (6.9GB) は7,024MiB確保でCUDA OOMとなり8GBに乗らなかったため、
  native QAT Q4_0 (6.5GB、未Abliteration) で比較
- strict 10/10 (158〜852tok)、recommended 10/10 (165〜789tok)
- ZBRで失敗したQ2/Q4/Q6/Q9も463/482/852/830tok (strict) で完走

## 切り分け

- トークン上限だけではない: -n 2048でも7件中3件は推敲ループで未完走
- サンプリング由来でもない: 両条件で発生。temp0.1・rp1.0のstrictの方が固着しやすい
- Abliteration/ZBRビルド由来が濃厚 (上記の通り再適合との分離は未了)
