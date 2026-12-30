# ThinkA-6600M Near-16K Prompt Fill Check (RTX 4060 Laptop, 2026-12-30)

Distinguishes "loaded & generated at `-c 16384` setting" from actual
near-16K prompt fill + generation stability on physical hardware.

## Conditions

- Device: Dell G15 / RTX 4060 Laptop, 8,188 MiB, Bazzite Linux
- Power profile: performance (platform_profile=performance,
  tuned=throughput-performance-bazzite)
- Baseline GPU-wide VRAM: 376 MiB
- Model: `Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf` (6.4435 GiB)
- Runtime: stock llama.cpp b13559 `llama-completion`
- Flags: `-ngl 99 --flash-attn on -ub 64 -c 16384 -ctk q8_0 -ctv q8_0 -n 128 --temp 0.1`

## Result (q8_0 KV)

| Metric | Value |
|---|---|
| Prompt tokens (actual, `prompt eval`) | **14,001** |
| Prompt eval speed | **1,158.37 tok/s** (12,086.78 ms) |
| Generation speed at ~14K fill | **73.87 tok/s** (17 runs) |
| GPU-wide peak VRAM (`nvidia-smi`, 0.5s poll) | **7,508 MiB** (cap 7,800; physical 8,188) |
| Offload | **0** (`-ngl 99`, all layers on GPU) |
| NEEDLE_KEY retrieval | **PASS** — output exactly `ZBR-4060-14K-PASS`, clean `<turn|>` close |
| OOM / crash / repetition loop | none |

Raw output:

```
<|channel>thought
<channel|>ZBR-4060-14K-PASS<turn|>
```

q8_0 KV showed no pressure (292 MiB under the 7,800 MiB cap), so the
optional q4_0 repeat was not needed.

## Deviations from docs/MUSE_14K_FILL_CHECK.md

1. The doc's block estimate (~45 tok/block) was low: 310 blocks measured
   22,874 tokens and exceeded the context. Used 190 blocks = 14,001 tokens.
2. The doc's literal command (no `-no-cnv`) aborts in
   `common_chat_templates_apply` on this GGUF. Ran with
   `-no-cnv --no-display-prompt --special` and the Gemma turn tags written
   into the prompt file (same form as the earlier silicon checks).
   Without turn tags the raw completion degenerates into repetition
   (`- 190` loop) at 14K fill; with turn tags it answers cleanly.
