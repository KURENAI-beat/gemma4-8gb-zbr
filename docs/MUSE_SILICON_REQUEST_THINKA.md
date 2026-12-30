# Muse 向け依頼文: RTX 4060 Laptop 実機検証（Track A — `ThinkA-6600M` + `12B-QAT` 内訳再取得）

以下をそのまま Muse へ渡してください。

---

## Dell G15 (RTX 4060 Laptop 8,188 MiB / Bazzite Linux) 実機検証のお願い（約 15〜20 分）

Wave 1 公開前に外部レビューで指摘された最重要ギャップ（**最新フラッグシップ `ThinkA-6600M` の実機未検証**、**`model / KV / compute` バッファ内訳と GPU 全体 vs プロセス単体 VRAM の明示**、**`-ub 64` による `pp512` への影響**、**未改造の公式バイナリ互換＆Ollama `num_batch` / `api/chat think:false` 実挙動**）を埋めるため、実機検証をお願いします。

### 重要条件
- **未改造の公式配布バイナリ**を使用してください（自作パッチ版 `llama.cpp` は使わず、公式リリース版 `llama.cpp`・標準 `Ollama`・入っていれば標準 `LM Studio`）。
- 出力は必ず `git pull origin main` した最新版 `scripts/run_bazzite_silicon_check.py` で取得してください。今回の更新で以下が自動記録されます:
  - GPU 全体ピーク（`nvidia-smi memory.used`, OS 待機込み）と **プロセス単体ピーク（`query-compute-apps` 合計）** の両方
  - `LLAMA_LOG_VERBOSITY=4` による `model / KV / compute` バッファ内訳・`offload_zero`・`flash_attn`・診断ログ行（`stderr_diag_lines`）
  - `llama-bench` の `-ub 64` と `-ub 512` の比較（`pp512` / `tg128`）
  - `ollama ps` の GPU% と、`default_8k` / `nb64_8k` / `nb64_16k` および HTTP `/api/chat` `"think": false` 動作確認

### 手順
0. **電源プロファイルを `performance` に固定・確認（重要: 再起動後に `quiet / powersave` へ戻っているのを防止）:**
   ```bash
   sudo tuned-adm profile throughput-performance-bazzite
   cat /sys/firmware/acpi/platform_profile
   tuned-adm active
   ```
   （※ `platform_profile` が `performance` であることを確認してから計測へ進んでください）
1. リポジトリ更新:
   ```bash
   git pull origin main
   ```
2. 新フラッグシップ **Abliterated `ThinkA-6600M-Q2_0`** を HF private staging または Google Drive から取得し、SHA-256 を確認:
   - Repo: `kuxxnai/gemma-4-26b-a4b-zbr-staging`
   - File: `Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf`
   - Size: `6,918,628,800 B` (`6.4435 GiB`)
   - SHA-256: `90b9fb84f19346410a9f867d8dc13972fa399b3eb061b8e7851d2dce76c91dce`
3. 実行（`ThinkA-6600M` のフル確認 + 比較用に `12B-QAT` の `model/KV/compute` と `process VRAM` も 1 スイープ取得）:
   ```bash
   python3 scripts/run_bazzite_silicon_check.py \
     --gguf-26b /path/to/Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf \
     --gguf-12b /path/to/Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf \
     --llama-bin-dir /path/to/stock_llama_cpp/bin \
     --configs "16384:q8_0,12288:q8_0,8192:q8_0,16384:q4_0,8192:q4_0" \
     --check-ollama \
     --out-prefix results/rtx4060_thinka_silicon
   ```
   - 追加で確認できると嬉しい点: `26B ThinkA-6600M` で `Thinking ON`（`--reasoning-budget 512` または `<|think|>` `-n 2048`）の 1〜2 問目視確認（出力が正常で壊れていないこと）。
   - **LM Studio が入っている場合:** `ThinkA-6600M` を読み込んだ際、GUI 上に `ubatch` / `batch` / `KV cache quant`（`Q8_0` / `Q4_0`）の設定欄があるか、デフォルトで `CPU offload = 0` になるかを 2〜3 行でメモしてください。
4. **15 秒デモ動画の撮影（任意だが超有効・以下 4 点を満たすと撮り直し不要）:**
   - ① ウォーム起動済みの `llama-server` を使い、開始 **0.3 秒目** から生成ストリーミングが始まるようにする
   - ② `performance` プロファイル固定で **~95–105 tok/s** の実速度が画面に映るようにする
   - ③ 冒頭の `</thought>` 漏れ等のタグ崩れを除去（クリーンな可視回答で開始）
   - ④ 300〜400 トークン程度の出力にして、`nvidia-smi` と並べて **3.5〜4.5 秒** 連続ストリーミングする様子を収める
5. **結果の push:**
   - `results/rtx4060_thinka_silicon.json` と `results/rtx4060_thinka_silicon.md` を `main` へ commit & push してください（LM Studio メモがあれば `.md` 末尾に追記）。

※ なお現在 GCP L4 側で **非 Abliteration の公式 Clean 版 `Gemma-4-26B-A4B-8GB-ThinkA-6600M-Q2_0.gguf`** もビルド中です。完成次第、同サイズでの 2 分間の差し替えスモーク確認だけ追ってお願いします。
