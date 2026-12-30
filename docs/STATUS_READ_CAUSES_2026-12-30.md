# 状態読みと原因の見立て (2026-12-30)

head `28508ee` 時点。出典: STATUS.md、docs/LAUNCH_DECISION_BRIEF_2026-12-30.md、
results/rtx4060_silicon (548fb53)、think_probe (08305e1)、ADVICE_SURVEY (3b76af7)。

## 今の状態

- Wave 1 公開 Go/No-Go 待ち。12B Hero は実機合格 (16K q8_0 peak 7,712MiB、
  tool 8/8、direct 10/10)。26B は Hero 6.68GiB (tool 8/8、KLD mean 0.949) と
  Strict 6.17GiB (16K PASS、tool 1/8、KLD mean 1.441) の2本立てに整理済み。
- Thinking-OFF (`--reasoning-budget 0`) がデフォルト化され、Harness2 は
  Base 0-1/5 -> 3/5、3.1倍速。Δ-1 の原因3点も特定済み (selection の
  base fallback 無し、path 正規化不足、json_log_extract 無出力)。
- 残作業は bazzite 実機15分テスト (Hero -ub32/非対称KV、Strict 16K実測)、
  GDBログ差し替え、比較動画。公開判断 Q1-Q3 がブリーフに集約されている。

## 問題と原因の見立て

### 1. 26B Hero は「16K完全常駐」ではない (最大の看板リスク)
- Hero は L4 16K peak 7,990MiB (+190)、実機は ctx4096 q4_0 / Ollama 8192 が上限。
  16Kで収まるのは Strict だが tool 1/8・KLD 1.441。
- 原因: サイズ配分が「品質優先 (Hero)」と「容量優先 (Strict)」の二極で、
  中間 (~6.4GiB) が未探索。baseline 554MiB から逆算すると Strict は
  同条件で約500MiB余る推定なので、16K q8_0 で 7,800MiB 以下に収まる
  最大サイズを探す余地がある。
- 対策: 中間サイズ配分探索を次のビルド課題に。公開文では Hero の
  推奨 ctx を正直に書き、「16K常駐」は Strict の主張に限定する。

### 2. think 推敲ループ (thinking tax)
- 12B think 5-6/10、26B think 0-2/10。標準QATは10/10。
  -n 2048 でも一部は文案書き直しループで未完走。
- 原因候補: abliteration 強度/層配分が思考終了トークン
  (`<channel|>` 閉じ) の確率を下げている。容量やサンプリングではない
  (strict/recommended 両方で発生、temp0.1 の方が固着)。
  Abliteration そのものと scale 再適合の分離は未了。
- 対策: deep-taper (最深層で強度を落とす) の alpha sweep、
  norm-preserving biprojection との比較、対照ビルド
  (未abliteration + 同ZBRレシピ) で分離。公開時は Thinking-OFF を
  デフォルトにし、think は「長文思考非推奨」と明記 (実施済み)。

### 3. Strict の tool 低下と KLD 悪化
- tool 8/8 -> 1/8、KLD mean 0.949 -> 1.441、median 0.343 -> 0.802。
- 原因候補: 0.51GiB 削減で tool_call 形式を担うテンソル
  (埋め込み/最終層/attention 系) まで削れた可能性。
  diagnose_26b_thinking.py の tensor quant audit で、
  Hero と Strict のテンソル別量子化差分を確認するのが先。
- 対策: 中間サイズでは tool/KLD をゲートに配分を決める。
  サイズだけのゲートで公開の顔を選ばない。

### 4. -ub 64 必須の伝達
- デフォルト -ub 512 は compute buffer ~533MiB で即OOM。
  コピペで落ちるのが一番の評判リスク。
- 対策: Quick Start 明記 (実施済み) に加え、-ub 32 の実測で
  余裕が増えるか確認。Ollama/LM Studio 側の既定値でも
  落ちない ctx を推奨値にする。

## 次の一手 (安い順)

1. bazzite 実機: Strict 16K q8_0 -ub64 実測、Hero -ub32 + 非対称KV
   (k q8_0/v q4_0) で 8192/12288 が乗るか。
2. tensor quant audit で Strict の tool 低下箇所を特定。
3. 中間サイズ (~6.4GiB) 配分探索を Colab/Antigravity 課題に切り出す。
4. deep-taper alpha sweep を 12B で小さく試し、think 完走率の
   3数字 (headline/empty%/answered-only) で報告する。
