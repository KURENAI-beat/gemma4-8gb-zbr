# ThinkA-6600M RTX 4060 Laptop performance-profile re-measurement (2026-12-30)

- Device: Dell G15 / RTX 4060 Laptop 8,188 MiB, Bazzite, platform=performance, tuned=throughput-performance-bazzite, auto-powersave inactive, baseline 417 MiB
- Model: Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf (6.4435 GiB, SHA-256 verified previously)
- llama.cpp b13559, -ngl 99, --flash-attn on, -ub 64, Offload=0

## llama-bench sweep (pp512 / tg128, r=3)
| ctx:KV | peak VRAM | pp512 | tg128 |
|---|---:|---:|---:|
| 16384:q8_0 | 7,285 MiB (bench) | 1,120.21 ± 72.14 | 94.05 ± 1.21 |
| 12288:q8_0 | 7,285 MiB (bench) | 1,044.35 ± 5.51 | 91.93 ± 0.66 |
| 8192:q8_0 | 7,285 MiB (bench) | 1,044.34 ± 68.86 | 91.46 ± 1.10 |
| 16384:q4_0 | 7,259 MiB (bench) | 1,028.45 ± 48.51 | 91.45 ± 0.94 |

Note: llama-bench does not allocate the full 16K KV; resident llama-server (-c 16384 -ctk q8_0 -ctv q8_0 -np 1) held 7,515 MiB idle and peaked 7,549 MiB during generation. Quiet-profile sweep peak was 7,589 MiB (results/rtx4060_thinka_6600m.md). All under the 7,800 MiB cap.
Server generation: 365 tokens in 4.16 s (~88 tok/s end-to-end streaming, first token 0.05 s from resident state).
100+ tok/s was not reached on this laptop in performance profile (tg128 94.1); the 100.69 tok/s figure is L4.
