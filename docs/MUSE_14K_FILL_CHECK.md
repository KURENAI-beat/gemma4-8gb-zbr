# Muse Request: 2-Minute Near-16K Prompt Fill Check (`ThinkA-6600M` on RTX 4060 8GB)

**Goal:** Distinguish "loaded & generated at `-c 16384` setting" from **actual near-16K (~14K–15K tokens) prompt fill + generation stability** on physical RTX 4060 Laptop (`8,188 MiB`, Bazzite Linux, unmodified stock `llama.cpp`).

## Prerequisites
- Model: `Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf` (`6.4435 GiB`, `SHA256=90b9fb84...`)
- Power profile: `performance` (`tuned-adm profile throughput-performance-bazzite`)
- Unmodified stock `llama-completion` / `llama-server` (`b13559` or newer)

## Test Commands (~2 Minutes Total)

1. **Generate a ~14,500-token deterministic prompt** (e.g., repeated structured technical paragraphs + a final needle question at the end) and run `llama-completion` with `-c 16384 -ctk q8_0 -ctv q8_0 -ub 64 --flash-attn on -ngl 99 -n 128`:

```bash
python3 - <<'PYEOF' > /tmp/prompt_14k.txt
block = (
    "Section {i}: In sparse Mixture-of-Experts transformers with 128 routed experts and top-8 routing, "
    "keeping always-active attention projections in Q4_K and shared feed-forward layers in IQ4_NL preserves "
    "long-context stability while 2-bit routed experts keep total model size under 6.5 GiB.\n"
)
# ~45 tokens per block -> 310 blocks ~= 14,000 tokens
print("".join(block.format(i=i) for i in range(1, 311)))
print("NEEDLE_KEY=ZBR-4060-14K-PASS")
print("Question: What is the exact value of NEEDLE_KEY written right above? Reply with only the value.")
PYEOF

# Record baseline GPU-wide VRAM and process VRAM while running:
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
LLAMA_LOG_VERBOSITY=4 llama-completion \
  -m Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf \
  -ngl 99 --flash-attn on -ub 64 \
  -c 16384 -ctk q8_0 -ctv q8_0 \
  -f /tmp/prompt_14k.txt -n 128 --temp 0.1
```

2. **Record in `results/rtx4060_thinka_14k_fill.md` and push to `KURENAI-beat/gemma4-8gb-zbr` `main`:**
   - Exact prompt token count (`prompt eval ... tokens`)
   - Prompt eval speed (`tok/s`) & generation speed (`tok/s`) at ~14K fill
   - `GPU-wide Peak VRAM (MiB)` (`nvidia-smi memory.used`) & `Offload=0` confirmation
   - Whether `NEEDLE_KEY=ZBR-4060-14K-PASS` was retrieved accurately without OOM, crash, or repetition loop
   - *(Optional)* Same check at `q4_0` KV if `q8_0` hits any pressure.
