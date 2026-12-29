# Gemma 4 12B-QAT ゲート結果の読み（2026-12-29朝）

出典: gemma4-8gb-zbr `results/colab_12b_qat.md` / `.json`（2026-12-28T12:42Z）、`results/e2b_gate_report.md`（同07:27Z）、`results/cuda_q2_0_signed_d_audit.json`

## 進んだところ
- 12B-QAT GGUF 6.474 GiB、16KでピークVRAM 7,800 MiB（ゲート上限ちょうど）、tg128 32.6 tok/s、pp512 1,957.86 tok/s
- refusal 0/20、tool_call 1.0、legacy contamination 0、chat_template一致、mm_leak 0
- E2B代理は GO_WITH_Q2_0_ONLY。ただしStage 4 refitは Gate 3 FAIL（C3比 -5%に届かず、C4_q2onlyで -2.83%）で、勝者は refitなしの C3_no_refit
- signed-d は upstream CUDA/CPUソース上は安全、T4実機でも動作。残る未検証は RTX 4060 Laptop (sm_89) 実機と Ollama / LM Studio

## 引っかかるところ
1. **KLDは平均でなく裾の問題**: mean 0.264（目標0.045）だが median 0.0329。p99 3.79 / max 17.79 が平均を引っ張っている。全体が壊れているのではなく、一部トークン/文脈で大きく外れる形。次は「どのholdoutサンプルで跳ねるか」の特定が効く。
2. **closureはthink時だけ落ちる**: 全体0.8（目標0.95）、direct 1.0 / think 0.6。失敗サンプルはthink内で繰り返し・未閉鎖。direct用途なら問題は小さいが、think既定で出すならここが体感を決める。
3. **VRAM 7,800.0 MiBちょうど**: 上限と同値で小数も.0。実測なのか上限クリップ/記録値なのか、bazzite実機（4060 Laptop 8GB）で再測しないと「完全常駐」の主張はまだ立たない。Colab GPUでの値と実機は別。
4. **hard_gates_passed=true と md表の目標未達が並存**: KLD・closureが目標未達でもhard gate通過扱いなら、公開時の説明で「ゲート通過」と言う範囲を分けた方がいい（サイズ/VRAM/速度/refusal/toolは通過、品質KLDとthink closureは未達）。

## 次の決定打
- bazzite実機で 12B GGUF を stock llama.cpp と Ollama で起動し、16KピークVRAM・tg・think closureを再測する。これが通れば「8GB完全常駐・stockで動く」が初めて実証になる。
- 並行して KLD裾のサンプル特定（p99側の文脈に共通点があるか）。
