#!/usr/bin/env bash
# =============================================================================
# End-to-End Audited Build Recipe (`e2b_proxy` | `12b_qat` | `26b_moe`)
# =============================================================================
# Usage (on Google Colab L4/A100 or CUDA Workstation):
#   bash recipes/run_full_pipeline.sh e2b_proxy ./work_e2b
#   bash recipes/run_full_pipeline.sh 12b_qat   ./work_12b
#   bash recipes/run_full_pipeline.sh 26b_moe   ./work_26b
# =============================================================================
set -euo pipefail

TARGET="${1:-e2b_proxy}"
WORKDIR="${2:-./work_${TARGET}}"
LLAMA_DIR="${LLAMA_DIR:-./llama.cpp}"
LLAMA_BIN="${LLAMA_DIR}/build/bin"

mkdir -p "${WORKDIR}" data results

case "${TARGET}" in
  e2b_proxy)
    HF_MODEL="unsloth/gemma-4-E2B-it-qat-q4_0-unquantized"
    OUT_STEM="Gemma-4-E2B-Uncensored-ZBR"
    QUANT_ARGS=(--target-bpw 2.60 --target-scoring measured --token-embedding-type q4_k)
    DEFAULT_STAGE4_MODE="q2_0_only"
    DEFAULT_PROBE_CHUNKS=8
    ;;
  12b_qat)
    HF_MODEL="google/gemma-4-12B-it-qat-q4_0-unquantized"
    OUT_STEM="Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M"
    # ~6.48 GiB single-file GGUF (16k q8_0 KV = 306 MiB -> ~7,460 MiB peak VRAM <= 7,800 MiB)
    QUANT_ARGS=(--target-size 6630M --target-scoring measured --token-embedding-type q6_k)
    # No Q2_0 tensors on 12B-QAT; Run 3 (72a74d1) retired post-ALS scale refit on KLD.
    DEFAULT_STAGE4_MODE="none"
    # 12B-QAT sits at ~4.5 bpw, so 4 probe chunks keep --target-scoring measured intact while ~halving Stage 2 time.
    DEFAULT_PROBE_CHUNKS=4
    ;;
  26b_moe)
    HF_MODEL="google/gemma-4-26B-A4B-it-qat-q4_0-unquantized"
    OUT_STEM="Gemma-4-26B-A4B-Uncensored-8GB-ZBR-Q2_0"
    # Audited 6.68 GiB recipe:
    #   - ffn_down_exps (ne[0]=704, 7.61B weights)        -> Q2_0 (64-block, 2.25 bpw, rescued in Stage 4 Pass 0!)
    #   - shared ffn_down (ne[0]=2112)                    -> IQ4_NL (32-block, 4.50 bpw)
    #   - tied token_embd.weight                          -> IQ4_XS (256-block, 4.25 bpw)
    #   - mid-layer insensitive ffn_gate(_up)_exps (~3B)  -> IQ1_M  (256-block, 1.75 bpw)
    #   - remaining routed gate/up_exps & attn            -> --target-size 6840M measured allocation
    QUANT_ARGS=(
      --token-embedding-type iq4_xs
      --tensor-type "blk\\..*\\.ffn_down_exps\\.weight=q2_0"
      --tensor-type "blk\\..*\\.ffn_down\\.weight=iq4_nl"
      --tensor-type "blk\\.(11|12|13|14|15|16)\\.(ffn_gate_exps|ffn_gate_up_exps)\\.weight=iq1_m"
      --target-size 6840M
      --target-scoring measured
    )
    # Run 3 (72a74d1) locked Pass 0 Signed-Q2_0 imatrix ALS only (no post-ALS scale refit).
    DEFAULT_STAGE4_MODE="q2_0_only"
    DEFAULT_PROBE_CHUNKS=8
    ;;
  26b_moe_strict8gb)
    HF_MODEL="google/gemma-4-26B-A4B-it-qat-q4_0-unquantized"
    OUT_STEM="Gemma-4-26B-A4B-Uncensored-8GB-Strict-Q2_0"
    IMATRIX_SOURCE_TARGET="26b_moe"
    # Physical 8GB RTX 4060 Laptop (baseline VRAM 554 MiB, -ub 64) strict target (~6.17 GiB / 6320M):
    #   - ffn_down_exps (ne[0]=704, 7.61B weights)        -> Q2_0 (64-block, 2.25 bpw, rescued in Stage 4 Pass 0!)
    #   - shared ffn_down (ne[0]=2112)                    -> IQ4_NL (32-block, 4.50 bpw)
    #   - tied token_embd.weight                          -> IQ4_XS (256-block, 4.25 bpw)
    #   - expanded mid-layer ffn_gate(_up)_exps (9..20)   -> IQ1_M  (256-block, 1.75 bpw)
    #   - remaining routed gate/up_exps & attn            -> --target-size 6320M estimated allocation
    # Reuses abliterated_26b_moe.imatrix when REUSE_IMATRIX=1.
    QUANT_ARGS=(
      --token-embedding-type iq4_xs
      --tensor-type "blk\\..*\\.ffn_down_exps\\.weight=q2_0"
      --tensor-type "blk\\..*\\.ffn_down\\.weight=iq4_nl"
      --tensor-type "blk\\.(9|10|11|12|13|14|15|16|17|18|19|20)\\.(ffn_gate_exps|ffn_gate_up_exps)\\.weight=iq1_m"
      --target-size 6320M
      --target-scoring estimated
    )
    DEFAULT_STAGE4_MODE="q2_0_only"
    DEFAULT_PROBE_CHUNKS=8
    ;;
  26b_moe_think8gb)
    HF_MODEL="google/gemma-4-26B-A4B-it-qat-q4_0-unquantized"
    TARGET_SIZE="${TARGET_SIZE:-6600M}"
    OUT_STEM="Gemma-4-26B-A4B-Uncensored-8GB-Think-Q2_0"
    IMATRIX_SOURCE_TARGET="26b_moe"
    # Thinking-ON & Tool-Call rescue recipe (docs/26B_THINKING_ROOT_CAUSE_2026-12-30.md):
    #   diagnose_26b_thinking.json proved Stage 1 is innocent (Q4_K_M scored 10/10 closure & 6/6 numeric!).
    #   Root cause: --target-scoring estimated crushed always-active attn_q/k/v/o (1.11B) & shared ffn_gate/up
    #   into IQ1_M / IQ2_XXS. Pinning attn_* -> Q4_K and shared ffn_* -> IQ4_NL costs only ~+0.35-0.38 GiB.
    #   Override TARGET_SIZE=6600M (~6.45 GiB 16K sweet spot) or TARGET_SIZE=6840M (~6.68 GiB Hero budget).
    QUANT_ARGS=(
      --token-embedding-type iq4_xs
      --tensor-type "blk\\..*\\.attn_(q|k|v|output)\\.weight=q4_k"
      --tensor-type "blk\\..*\\.(ffn_gate|ffn_up|ffn_down)\\.weight=iq4_nl"
      --tensor-type "blk\\..*\\.ffn_down_exps\\.weight=q2_0"
      --target-size "${TARGET_SIZE}"
      --target-scoring estimated
    )
    DEFAULT_STAGE4_MODE="q2_0_only"
    DEFAULT_PROBE_CHUNKS=8
    ;;
  *)
    echo "Unknown target: ${TARGET} (expected e2b_proxy | 12b_qat | 26b_moe | 26b_moe_strict8gb | 26b_moe_think8gb)" >&2
    exit 1
    ;;
esac

STAGE4_MODE="${STAGE4_MODE:-${DEFAULT_STAGE4_MODE}}"
PROBE_CHUNKS="${PROBE_CHUNKS:-${DEFAULT_PROBE_CHUNKS}}"
IMATRIX_SOURCE_TARGET="${IMATRIX_SOURCE_TARGET:-${TARGET}}"
IMATRIX_BACKUP_DIR="${IMATRIX_BACKUP_DIR:-}"

echo "=== [Stage 0] Building 3-Way Jaccard-Deduplicated Gemma 4 4-Pillar Corpora ==="
python3 scripts/build_4pillar_corpus.py \
  --template gemma4 \
  --hf-tokenizer "${HF_MODEL}" \
  --out-dir data \
  --ctx-size 512 \
  --probe-chunks 8 \
  --allow-cycle

echo "=== [Stage 1] Oblique Post-RMSNorm & Boundary-Protected BF16 Abliteration ==="
DUMP_ACTS_ARGS=()
if [[ "${STAGE4_MODE}" != "none" && "${STAGE4_MODE}" != "q2_0_only" ]]; then
  DUMP_ACTS_ARGS=(--calib-file data/calibration_4pillar_gemma4.txt --dump-max-tokens 4096 --dump-activations "${WORKDIR}/stage1_acts.npz")
fi
python3 scripts/protected_abliterate.py \
  --model-id "${HF_MODEL}" \
  --template gemma4 \
  --ablate-scope auto \
  --post-norm-mode oblique \
  --out-dir "${WORKDIR}/abliterated_bf16" \
  "${DUMP_ACTS_ARGS[@]}"

echo "=== [Stage 1.5] Converting Text-Only BF16 Decoder to GGUF (Excluding Vision/Audio Encoders) ==="
python3 "${LLAMA_DIR}/convert_hf_to_gguf.py" \
  "${WORKDIR}/abliterated_bf16" \
  --outfile "${WORKDIR}/teacher_bf16.gguf" \
  --outtype bf16 \
  --use-temp-file

test -s "${WORKDIR}/teacher_bf16.gguf"
echo "Removing intermediate ${WORKDIR}/abliterated_bf16 to reclaim disk..."
rm -rf "${WORKDIR}/abliterated_bf16"
if [[ "${CLEAN_HF_CACHE:-0}" == "1" ]]; then
  echo "CLEAN_HF_CACHE=1: clearing ~/.cache/huggingface/hub/models--* ..."
  rm -rf "${HOME}/.cache/huggingface/hub/models--"*
fi

if [[ -z "${TEACHER_NGL:-}" || "${TEACHER_NGL:-}" == "-1" ]]; then
  TEACHER_NGL="$(python3 scripts/run_eval_gates.py --print-safe-ngl "${WORKDIR}/teacher_bf16.gguf")"
fi
echo "Using TEACHER_NGL=${TEACHER_NGL} for teacher_bf16.gguf"

echo "=== [Stage 2] Computing 4-Pillar imatrix + --dkl-probe (chunks=${PROBE_CHUNKS}) on Abliterated BF16 GGUF ==="
IMATRIX_BACKUP_PATH=""
if [[ -n "${IMATRIX_BACKUP_DIR}" ]]; then
  mkdir -p "${IMATRIX_BACKUP_DIR}"
  IMATRIX_BACKUP_PATH="${IMATRIX_BACKUP_DIR}/abliterated_${IMATRIX_SOURCE_TARGET}.imatrix"
fi
if [[ "${REUSE_IMATRIX:-0}" == "1" && -n "${IMATRIX_BACKUP_PATH}" && -s "${IMATRIX_BACKUP_PATH}" ]]; then
  echo "REUSE_IMATRIX=1: restoring ${IMATRIX_BACKUP_PATH} -> ${WORKDIR}/abliterated.imatrix"
  cp "${IMATRIX_BACKUP_PATH}" "${WORKDIR}/abliterated.imatrix"
else
  "${LLAMA_BIN}/llama-imatrix" \
    -m "${WORKDIR}/teacher_bf16.gguf" \
    -f data/calibration_4pillar_gemma4.txt \
    -o "${WORKDIR}/abliterated.imatrix" \
    --parse-special \
    --ctx-size 512 \
    --dkl-probe \
    --probe-chunks "${PROBE_CHUNKS}" \
    -ngl "${TEACHER_NGL}"
  if [[ -n "${IMATRIX_BACKUP_PATH}" && -s "${WORKDIR}/abliterated.imatrix" ]]; then
    cp "${WORKDIR}/abliterated.imatrix" "${IMATRIX_BACKUP_PATH}"
    echo "Backed up imatrix -> ${IMATRIX_BACKUP_PATH}"
  fi
fi

echo "=== [Stage 3] Non-Uniform Sensitivity Quantization ==="
"${LLAMA_BIN}/llama-quantize" \
  --imatrix "${WORKDIR}/abliterated.imatrix" \
  "${QUANT_ARGS[@]}" \
  "${WORKDIR}/teacher_bf16.gguf" \
  "${WORKDIR}/${OUT_STEM}.gguf" \
  IQ2_XXS

PRE_REFIT_PATH=""
if [[ "${STAGE4_MODE}" != "none" ]]; then
  PRE_REFIT_PATH="${WORKDIR}/${OUT_STEM}-pre-refit.gguf"
  cp "${WORKDIR}/${OUT_STEM}.gguf" "${PRE_REFIT_PATH}"
fi

echo "=== [Stage 4] Signed-Q2_0 imatrix ALS Rescue + Zero-Byte Scale Refit (STAGE4_MODE=${STAGE4_MODE}) ==="
GGML_LIB_ARGS=()
GGML_CPU_SO="$(find "${LLAMA_DIR}/build" -name 'libggml-cpu.so*' -o -name 'libggml-cpu.dylib*' 2>/dev/null | head -n 1 || true)"
if [[ -n "${GGML_CPU_SO}" ]]; then
  GGML_LIB_ARGS=(--ggml-lib "${GGML_CPU_SO}")
fi

if [[ "${STAGE4_MODE}" == "none" ]]; then
  echo "[SKIP] STAGE4_MODE=none — keeping Stage 3 quantized GGUF untouched."
else
  ACT_ARGS=()
  if [[ -f "${WORKDIR}/stage1_acts.npz" ]]; then
    ACT_ARGS=(--activations "${WORKDIR}/stage1_acts.npz")
  fi
  python3 scripts/refit_gguf_scales.py \
    --verify-c-parity \
    --quant-gguf "${WORKDIR}/${OUT_STEM}.gguf" \
    --teacher-gguf "${WORKDIR}/teacher_bf16.gguf" \
    --imatrix "${WORKDIR}/abliterated.imatrix" \
    "${ACT_ARGS[@]}" \
    --reencode-q2-0 \
    --mode "${STAGE4_MODE}" \
    --seq-damping 0.40 \
    --rel-lambda "${REFIT_REL_LAMBDA:-0.015}" \
    --max-bpw "${REFIT_MAX_BPW:-3.5}" \
    --report-json "results/colab_${TARGET}_refit.json" \
    "${GGML_LIB_ARGS[@]}"
fi

echo "=== [Stage 5] Running Automated Evaluation & Integrity Gate (Before Companion Ladder) ==="
PRE_REFIT_ARGS=()
if [[ -n "${PRE_REFIT_PATH}" && -f "${PRE_REFIT_PATH}" ]]; then
  PRE_REFIT_ARGS=(--pre-refit-gguf "${PRE_REFIT_PATH}")
fi
python3 scripts/run_eval_gates.py \
  --gguf "${WORKDIR}/${OUT_STEM}.gguf" \
  "${PRE_REFIT_ARGS[@]}" \
  --teacher-gguf "${WORKDIR}/teacher_bf16.gguf" \
  --teacher-ngl "${TEACHER_NGL}" \
  --kld-ref-label "abliterated_bf16_teacher" \
  --run-name "colab_${TARGET}" \
  --upstream-hf-repo "${HF_MODEL}" \
  --llama-bin-dir "${LLAMA_BIN}"

rm -f "${WORKDIR}/${OUT_STEM}-pre-refit.gguf" "${WORKDIR}/base_holdout.logits"

HF_STAGING_REPO="${HF_STAGING_REPO:-}"
if [[ -n "${HF_STAGING_REPO}" ]]; then
  echo "=== [Stage 5.5] Uploading Hero GGUF to HF Staging Repo (${HF_STAGING_REPO}, keeping local copy) ==="
  python3 - "${HF_STAGING_REPO}" "${WORKDIR}/${OUT_STEM}.gguf" "${OUT_STEM}.gguf" <<'PYEOF'
import sys
from huggingface_hub import HfApi

repo_id, local_path, path_in_repo = sys.argv[1], sys.argv[2], sys.argv[3]
api = HfApi()
api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
api.upload_file(
    path_or_fileobj=local_path,
    path_in_repo=path_in_repo,
    repo_id=repo_id,
    repo_type="model",
)
print(f"Uploaded Hero GGUF to {repo_id}/{path_in_repo}")
PYEOF
fi

# Optional multi-quant companion ladder for Hugging Face download aggregation
# (see docs/STRATEGY_HF_PACKAGING_AND_DOWNLOADS.md: separate repos per base model,
#  5-quant ladder inside each repo; BUILD_Q4KM_COMPANION=1 remains supported)
COMPANION_LIST="${COMPANION_QUANTS:-}"
if [[ -z "${COMPANION_LIST}" ]]; then
  if [[ "${BUILD_COMPANION_LADDER:-0}" == "1" ]]; then
    if [[ "${TARGET}" == "26b_moe" ]]; then
      COMPANION_LIST="Q3_K_M Q4_K_M Q6_K Q8_0"
    elif [[ "${TARGET}" == "12b_qat" ]]; then
      COMPANION_LIST="Q3_K_M Q5_K_M Q6_K Q8_0"
    fi
  elif [[ "${TARGET}" == "26b_moe" && "${BUILD_Q4KM_COMPANION:-0}" == "1" ]]; then
    COMPANION_LIST="Q4_K_M"
  fi
fi

if [[ -n "${COMPANION_LIST}" ]]; then
  case "${TARGET}" in
    26b_moe) COMPANION_PREFIX="Gemma-4-26B-A4B-Uncensored-ZBR" ;;
    12b_qat) COMPANION_PREFIX="Gemma-4-12B-QAT-Uncensored-ZBR" ;;
    *)       COMPANION_PREFIX="${OUT_STEM}" ;;
  esac
  COMPANIONS_JSON="results/colab_${TARGET}_companions.json"
  for CQUANT in ${COMPANION_LIST}; do
    COMPANION_NAME="${COMPANION_PREFIX}-${CQUANT}.gguf"
    COMPANION_OUT="${WORKDIR}/${COMPANION_NAME}"
    echo "=== [Stage 6] Building Companion ${CQUANT} GGUF -> ${COMPANION_OUT} ==="
    "${LLAMA_BIN}/llama-quantize" \
      --imatrix "${WORKDIR}/abliterated.imatrix" \
      --token-embedding-type q6_k \
      "${WORKDIR}/teacher_bf16.gguf" \
      "${COMPANION_OUT}" \
      "${CQUANT}"
    if [[ "${REFIT_COMPANIONS:-0}" == "1" ]]; then
      COMP_ACT_ARGS=()
      if [[ -f "${WORKDIR}/stage1_acts.npz" ]]; then
        COMP_ACT_ARGS=(--activations "${WORKDIR}/stage1_acts.npz")
      fi
      python3 scripts/refit_gguf_scales.py \
        --verify-c-parity \
        --quant-gguf "${COMPANION_OUT}" \
        --teacher-gguf "${WORKDIR}/teacher_bf16.gguf" \
        --imatrix "${WORKDIR}/abliterated.imatrix" \
        "${COMP_ACT_ARGS[@]}" \
        --mode mlp_sequential \
        --seq-damping 0.40 \
        --report-json "results/colab_${TARGET}_${CQUANT}_refit.json" \
        "${GGML_LIB_ARGS[@]}"
    fi

    UPLOADED_TO=""
    if [[ -n "${HF_STAGING_REPO}" ]]; then
      UPLOADED_TO="${HF_STAGING_REPO}/${COMPANION_NAME}"
    fi
    python3 - "${COMPANIONS_JSON}" "${COMPANION_OUT}" "${COMPANION_NAME}" "${CQUANT}" "${HF_STAGING_REPO}" "${UPLOADED_TO}" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path

json_path = Path(sys.argv[1])
file_path = Path(sys.argv[2])
filename = sys.argv[3]
quant = sys.argv[4]
hf_repo = sys.argv[5]
uploaded_to = sys.argv[6] or None

size_bytes = file_path.stat().st_size
h = hashlib.sha256()
with file_path.open("rb") as f:
    for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
        h.update(chunk)
digest = h.hexdigest()

if hf_repo:
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo_id=hf_repo, repo_type="model", private=True, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(file_path),
        path_in_repo=filename,
        repo_id=hf_repo,
        repo_type="model",
    )
    print(f"Uploaded companion {filename} -> {uploaded_to}")

records = []
if json_path.exists():
    records = json.loads(json_path.read_text(encoding="utf-8"))
records = [r for r in records if r.get("filename") != filename]
records.append({
    "filename": filename,
    "quant": quant,
    "bytes": size_bytes,
    "gib": round(size_bytes / (1024 ** 3), 4),
    "sha256": digest,
    "uploaded_to": uploaded_to,
})
json_path.parent.mkdir(parents=True, exist_ok=True)
json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Recorded {filename} ({size_bytes} B, sha256={digest[:12]}...) in {json_path}")
PYEOF

    if [[ -n "${HF_STAGING_REPO}" || "${STREAM_DELETE_COMPANIONS:-0}" == "1" ]]; then
      echo "Removing local companion ${COMPANION_OUT} to keep disk usage bounded..."
      rm -f "${COMPANION_OUT}"
    else
      FREE_GIB="$(df -Pk "${WORKDIR}" | awk 'NR==2 {printf "%.1f", $4/1024/1024}')"
      FREE_INT="${FREE_GIB%.*}"
      if (( FREE_INT < 35 )); then
        echo "[WARN] Free disk on ${WORKDIR} is ${FREE_GIB} GiB (< 35 GiB). Set HF_STAGING_REPO or STREAM_DELETE_COMPANIONS=1 to stream/delete companions!" >&2
      fi
    fi
  done
fi
