# Advice survey 2026-12-29: think-loop, 704 quant, 8GB residency

Context: 12B fits 16384 q8_0 (peak 7,712MiB) but think closure 5-6/10
(revision loop; std QAT 10/10). 26B OOMs at >=8K. -ub 64 required.
Surveyed external posts/repos/articles; adopted items below with caveats.
Already-reviewed items (Plato, Strata, Atomic, LocalMaxxer, TernaryNet,
lemonDefi1, JjamTong, Symbolia, NemoChonk) excluded.

## 1. Think loop is a known abliteration tax, not ZBR-specific

Nathan Sapwell / Abliterlitics benchmarked 12 Gemma-4-12B uncensored
variants (165 GPU-hours, HarmBench judge-reviewed):
https://nathan.sapwell.net/posts/gemma4-12b-abliteration/
Full tables: https://abliterlitics.dev/models/gemma4-12b/

- "Thinking tax" = headline vs answered-only GSM8K gap. Base tax 6.7pp.
  Worst variants 17-33pp (38% never finish thinking); capability-
  preserving cluster stays in base band 6.2-7.7pp.
- Answered-only GSM8K for ALL variants within 3pp of base (88.7%):
  loop failure is stability, not capability loss. Matches our probe
  (direct 10/10, think revision loop).
- Surgical beats broad: huihui 12 tensors / 6 mid layers = 89.8% ASR
  but 24% loop rate. trevorjs (Heretic + norm-preserving biprojection,
  66 tensors, KL 0.087) = best trade. prithiv lowest KL 0.064.
  coder3101 best GSM8K, empty rate 6.9% (below base).
- o_proj + down_proj, mid layers, is the surgical family footprint.
- KL does not rank with ASR; low KL can still unlock, high KL can fail.
- Reporting rule worth adopting: headline / empty% / answered-only
  as three numbers for any thinking-model eval.

Actionable for ZBR: add empty/loop rate as a first-class gate metric
(already have closure; report think-token-length distribution too),
and try narrower edit footprint / norm-preserving biprojection before
increasing strength. Compare our KL vs the 0.064-0.087 clean band.

## 2. Deep-taper: weaken ablation on deepest layers

audnai DeepSeek-V4.1-Flash abliterated build (HF model card,
self-reported): per-layer strength schedule, full strength mid layers,
reduced on deepest layers, explicitly to preserve reasoning
termination. Uniform-alpha comparison build had ~28% empty/loop vs
~11% with deep-taper.
https://huggingface.co/audnai/DeepSeek-V4.1-Flash-1214-abliterated

Caveat: different model, author-graded benchmark, unverified.
But mechanism matches Sapwell (mid-layer surgical edits preserve
stability) and our symptom (cannot close thought channel).

Actionable: sweep alpha taper on last N layers (e.g. last 2-4 layers
at 0.5x / 0x) and measure think closure vs refusal. Cheap experiment,
no requant needed if edit is pre-quant.

Related: kovexex ablation adapter notes greedy decoding loops more;
strength 0.85 reduces think-loop risk at temp 0.
https://huggingface.co/kovexex/Deepseek-v4.1-Flash-1214-Abliteration-Adapter
Matches our strict (temp0.1) looping worse than recommended.

## 3. Heretic ARA + KL-co-optimization as reference recipe

Heretic v2 default is Arbitrary-Rank Ablation: low-rank update fitted
so harmless outputs stay, harmful outputs pulled to harmless
neighbours; Optuna TPE co-minimizes refusal rate and KL divergence.
Original repo archived 2026-11-28; community fork active:
https://github.com/Vinay-Umrethe/heretic

igorls Gemma-4-12B heretic: KL 0.0284, refusals 0/100, and explicitly
targets direct (non-thinking) response; warns thinking consumes
budget, recommends non-thinking default.
https://huggingface.co/igorls/gemma-4-12B-it-heretic-v1

Actionable: (a) use KL-on-harmless as an ablation acceptance gate
with a numeric budget; (b) decide product stance: if think cannot be
fixed cheaply, ship direct-first positioning like igorls instead of
claiming think parity. Do not claim think quality we did not measure.

## 4. 704 zero-pad unlocks Q2_K on down_exps (prior art)

bogdan-radulescu asym GGUF (9.60GB, SSD-streaming target, not 8GB
resident): gate_up_exps IQ2_XXS imatrix, down_exps Q2_K imatrix with
inner dim zero-padded 704->768 (numerically exact, gelu(0)*0=0),
everything else Q8_0. Coding 9/10 vs QAT Q4_0 baseline 10/10.
https://huggingface.co/bogdan-radulescu/gemma-4-26B-A4B-it-asym-GGUF

Caveats: 9.60GB does not fit 8GB resident; coding n=10 self-report.
Value is the padding trick + asymmetric allocation evidence:
routed experts ~89% of bytes, quality-sensitive tensors stay Q8_0,
and crude Q2_0 at same budget scored 0-3/10 in their test.

Actionable: compare Signed-Q2_0 ALS vs pad+Q2_K on down_exps only,
same byte budget, KLD + closure. If pad+Q2_K wins on down, hybrid
recipe may beat uniform Q2_0. Also credit/position against this
prior art in README (704 handling is not novel by itself).

Counterpoint: Omega-Factory ladder shows uniform Q2_K collapses
(GSM8K 73.0 -> 4.5) at 10.58GB; allocation, not bpw alone, decides.
https://huggingface.co/Omega-Factory/gemma-4-26b-a4b-GGUF

## 5. ubatch / compute buffer and KV asymmetry

- Compute buffer scales ~linearly with -ub, not -b. Measured table
  (Qwen 35B, 32K): ub512 0.51GiB, ub128 0.13GiB.
  https://www.whichllmmodel.com/blog/llama-cpp-batch-size-and-ubatch-size
  Our -ub 64 finding is consistent; document -ub 64 (and pp cost)
  in launch guide, and test -ub 32 for 26B 16K headroom.
- KV: q8_0 = 8.5 bits/value, q4_0 = 4.5. Asymmetric -ctk q8_0
  -ctv q4_0 is the safer saving: K errors break retrieval, V errors
  degrade gracefully (KIVI). We tested symmetric q4_0; try
  k=q8_0/v=q4_0 for 26B 16384 before cutting weights further.
  https://localaihardware.dev/guides/kv-cache-quantization-q8-vs-q4-asymmetric-collapse-guide
  Caveat: blog-grade source; verify on bazzite with closure/KLD.

## Suggested experiment order (cheap first)

1. -ub 32 + asymmetric KV (k q8_0 / v q4_0) on 26B 16384: does it fit?
2. Alpha deep-taper sweep on 12B: think closure vs refusal, KL gate.
3. Pad+Q2_K down_exps vs Signed-Q2_0 ALS, same bytes, KLD + closure.
4. Adopt 3-number reporting (headline / empty% / answered-only).
