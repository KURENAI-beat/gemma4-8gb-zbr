# Muse 向け依頼文: `harness2-local` 8GB 単体・公式 MBPP `10 + 40` パイロット（RTX 4060 実機）

GCP L4 側で Wave 1（Track B）が走っている裏で、**Wave 2（`harness2-local`）の改善実証パイロット**を Dell G15（RTX 4060 Laptop 8,188 MiB）単体で並列実行できます。

## 設計の要点（外部レビュー反映済み）
- **8GB 単体・1 サーバー完結（`single_8gb_unified_server`）**: `ThinkA-6600M-Q2_0.gguf`（6.44 GiB）1 本・`llama-server` 1 プロセスのみで Executor と Editor を実行（ピーク `~7.55 GiB`、2 本同時起動なし）。
- **公式 MBPP 分割でリーク完全遮断**:
  - 育成（`train`）: `task_id 601..974` から固定シード `N=10`
  - 未見評価（`validation`）: `task_id 511..600` から固定シード `N=40`（`verify.py` は一切非公開）
  - 最終ロック（`test`）: `task_id 11..510` はコード側でロック済み（`--unlock-final-test` を付けるまで実行不可）
- **4 条件公正比較**:
  1. `base`（通常 1 回実行）
  2. `simple_retry`（ハーネス無しの 2 回目自己レビュー＝同計算量対照群）
  3. `harness2_frozen`（`train` で抽出した汎用ハーネスを固定して 1 回実行＝`base` と同コスト）
  4. `harness2_full`（`verify.py` 非公開のままテスト時 `Propose-Probe-Select`）
- **自動集計**: 成功率・95% Wilson CI・総トークン数・所要時間・GPU 全体/プロセス単体ピーク VRAM・`fail -> pass` 救済タスク ID（30 秒デモ動画候補）・McNemar 検定 `p` 値。

## 実行手順（約 25〜40 分 / 実費 ¥0）

```bash
# 0. 電源プロファイルを performance に固定
sudo tuned-adm profile throughput-performance-bazzite
cat /sys/firmware/acpi/platform_profile   # -> performance

# 1. リポジトリ更新 & 依存確認
git pull origin main
pip install -q datasets

# 2. ステージ 1 パイロット（train 10問 + unseen validation 40問）
# ※ --unlock-final-test は絶対に付けないでください（10+40 で改善を確認してから frozen 追試 100 問に使います）
PYTHONPATH=experiments/harness2_local python3 -m harness2.cli.local bench-8gb \
  --stage pilot_10_40 \
  --train-n 10 \
  --dev-n 40 \
  --seed 42 \
  --conditions base,simple_retry,harness2_frozen,harness2_full \
  --llama-server-bin /path/to/stock_llama_cpp/bin/llama-server \
  --executor-gguf /path/to/Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf \
  --ctx-size 16384 \
  --kv-type q8_0 \
  --ubatch 64 \
  --max-turns 8 \
  --output runs/mbpp_8gb_pilot_thinkA
```

（※ `harness2-local` 本体リポジトリから実行する場合は `python3 -m harness2.cli.local bench-8gb ...` で同じです。任意で `--swap-editor-gguf /path/to/Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf` を付けると 8GB 単体のまま 12B 交互スワップ比較もできます）

## 結果共有
完了後、以下 2 ファイルを `results/` へコピーして `main` へ push お願いします:
- `runs/mbpp_8gb_pilot_thinkA/bench_8gb_report.json` → `results/harness2_mbpp_8gb_pilot_thinkA.json`
- `runs/mbpp_8gb_pilot_thinkA/bench_8gb_report.md` → `results/harness2_mbpp_8gb_pilot_thinkA.md`
- 併せて `runs/mbpp_8gb_pilot_thinkA/frozen_domain_harness/` の中身があれば共有お願いします（`fail -> pass` 救済タスクがあれば 30 秒デモ録画候補になります）。
