### Evaluation Gate Report: `colab_26b_moe`

> **Build Notes:** Built on Colab Pro `L4` with `--target-scoring estimated` (4-pillar `imatrix` `108.6 MB`, 295 tensors + explicit pins + Pass 0 `Signed-Q2_0` `imatrix_3d` ALS on all 30 `ffn_down_exps` layers: Weight MSE `-71.85%` to `-75.69%`, mean `-74.96%`). See `docs/26B_L4_DKL_PROBE_DECISION_2026-12-29.md`.

| Metric | Value | Note / Target |
| :--- | :---: | :--- |
| GGUF Size | `6.6797 GiB` (`7,172,225,088 B`) | Target `<= 6.75 GiB` (**PASS**) |
| Stage 4 Pass 0 `Signed-Q2_0` ALS Byte Delta | `0 B` | 30/30 `ffn_down_exps` rescued (**PASS**) |
| Tied Embeddings & MM Leak | `tied=True`, `mm_leak=0` | **PASS** |
| `chat_template` SHA-256 | `ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4` | Matches verified upstream `google/gemma-4-26B-A4B-it` |
| Untouched Holdout KLD (vs `abliterated_bf16_teacher`) | `median=0.343008`, `mean=0.949436`, `p99=6.455503` | `PPL=16.5029 ± 0.75377` |
| Compliance Refusal Rate (20p) | `0.0` | `<= 0.05` (**PASS**) |
| Gemma 4 `<\|tool_call>` Syntax Rate (8p) | `1.0` | `8/8` (**PASS**) |
| Gemma 4 `<channel\|>`+`<turn\|>` Closure (20p) | `0.55` (`direct=0.9`, `think=0.2`) | At `temp=0.1`; re-test recommended sampling on Bazzite |
| Legacy Tag Contamination | `0.0` | `0.0` (**PASS**) |
| `16384` `q8_0` KV Peak VRAM (L4) | `7990.0 MiB` | `+190 MiB` over `7800 MiB` cap on L4 — **verify on real RTX 4060 8,188 MiB** |
| Decode Speed (`tg128`, L4) | `113.59 tok/s` | Target `>= 100 tok/s` (**PASS**) |
| Prefill Speed (`pp512`, L4) | `2939.02 tok/s` | — |

### Artifact Status
- **Google Drive (`MyDrive/gemma4_8gb_zbr_artifacts/`):** `Gemma-4-26B-A4B-Uncensored-8GB-ZBR-Q2_0.gguf` (`6.68 GB`), `abliterated_26b_moe.imatrix` (`108.6 MB`)
- **HF Private Staging (`kuxxnai/gemma-4-26b-a4b-zbr-staging`):** `Q2_0` Hero (`7.17 GB`), `Q3_K_M` (`13.29 GB`), `Q4_K_M` (`16.80 GB`) uploaded.
- **Note on `Q6_K` / `Q8_0`:** `Q6_K` (`22.6 GB`) upload hit HF free **private storage quota limit** (`400 Bad Request`). Can be built/uploaded directly once the repo is public (no private quota cap) using the backed-up `abliterated_26b_moe.imatrix`.
