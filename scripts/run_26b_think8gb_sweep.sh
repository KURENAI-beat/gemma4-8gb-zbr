#!/usr/bin/env bash
# =============================================================================
# GCP L4 End-to-End Sweep: Gemma-4-26B-A4B Protected-Attention / Shared-MLP
# =============================================================================
# Builds from a SINGLE abliterated teacher_bf16.gguf + 4-pillar imatrix:
#   - Candidate A  (6600M, ~6.45 GiB): all attn_*=Q4_K, shared ffn_*=IQ4_NL, ffn_down_exps=Q2_0 ALS
#   - Candidate B  (6840M, ~6.68 GiB): same pins, Hero byte budget (shifts ~0.37 GiB into attn/shared)
#   - Candidate A' (6600M, conditional): Global attn + attn_v=Q4_K, SWA attn_q/k/o + shared ffn_gate/up=Q3_K,
#                                        shared ffn_down=IQ4_NL, ffn_down_exps=Q2_0 ALS
#
# Runs full run_eval_gates.py (KLD, PPL, Refusal 20p, Tool 8p, L4 16K q8_0 VRAM, tg128)
# AND diagnose_26b_thinking.py (4 modes: strict_1024, rec_1024, rec_2048, rec_budget512)
# on EVERY candidate, selects the winner, uploads winner + imatrix to HF private staging,
# and securely scrubs ~/.hf_env on exit.
# =============================================================================
set -euo pipefail

cleanup_secrets() {
  rm -f "${HOME}/.hf_env"
}
trap cleanup_secrets EXIT

if [[ -f "${HOME}/.hf_env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${HOME}/.hf_env"
  set +a
fi

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WORKDIR="${WORKDIR:-${HOME}/work_26b_think8gb}"
LLAMA_DIR="${LLAMA_DIR:-${HOME}/llama.cpp}"
LLAMA_BIN="${LLAMA_DIR}/build/bin"
HF_MODEL="google/gemma-4-26B-A4B-it-qat-q4_0-unquantized"
HF_STAGING_REPO="${HF_STAGING_REPO:-kuxxnai/gemma-4-26b-a4b-zbr-staging}"

cd "${REPO_DIR}"
mkdir -p "${WORKDIR}" data results

echo "=== [0/6] Disk, GPU & Environment Prep ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
AVAIL_GB="$(df -BG --output=avail / | tail -n 1 | tr -dc '0-9')"
echo "Root free before resize: ${AVAIL_GB} GB"
if [[ "${AVAIL_GB}" -lt 150 ]]; then
  ROOT_SRC="$(findmnt -n -o SOURCE / || true)"
  echo "Attempting root filesystem grow on ${ROOT_SRC}..."
  if [[ "${ROOT_SRC}" =~ ^(/dev/sd[a-z]+)([0-9]+)$ ]]; then
    sudo growpart "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}" || true
    sudo resize2fs "${ROOT_SRC}" || true
  elif [[ "${ROOT_SRC}" =~ ^(/dev/nvme[0-9]+n[0-9]+)p([0-9]+)$ ]]; then
    sudo growpart "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}" || true
    sudo resize2fs "${ROOT_SRC}" || true
  fi
  df -h /
fi

sudo apt-get update -qq
sudo apt-get install -y -qq build-essential cmake libcurl4-openssl-dev git python3-pip >/dev/null

# Fix known PyTorch DLVM torchaudio ABI mismatch & old jinja2
sudo python3 -m pip uninstall -y torchaudio >/dev/null 2>&1 || sudo rm -rf /usr/local/lib/python3.*/dist-packages/torchaudio* || true
python3 -m pip install -q -U "jinja2>=3.1.6" transformers accelerate safetensors sentencepiece huggingface_hub numpy

# Clone & build native sm_89 llama.cpp if not already built
if [[ ! -x "${LLAMA_BIN}/llama-quantize" || ! -x "${LLAMA_BIN}/llama-server" || ! -x "${LLAMA_BIN}/llama-perplexity" ]]; then
  if [[ ! -d "${LLAMA_DIR}/.git" ]]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
  fi
  cmake -S "${LLAMA_DIR}" -B "${LLAMA_DIR}/build" \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DGGML_CUDA_FA_ALL_QUANTS=OFF \
    -DCMAKE_BUILD_TYPE=Release
  cmake --build "${LLAMA_DIR}/build" -j"$(nproc)" --target \
    llama-quantize llama-imatrix llama-completion llama-bench llama-perplexity llama-server
fi
echo "llama.cpp binaries ready at ${LLAMA_BIN}"

echo "=== [1/6] Stage 0: 4-Pillar Corpora ==="
if [[ ! -s data/calibration_4pillar_gemma4.txt || ! -s data/eval_holdout_4pillar_gemma4.txt ]]; then
  python3 scripts/build_4pillar_corpus.py \
    --template gemma4 \
    --hf-tokenizer "${HF_MODEL}" \
    --out-dir data \
    --ctx-size 512 \
    --probe-chunks 8 \
    --allow-cycle
fi

echo "=== [2/6] Stage 1 + 1.5: Single Teacher BF16 GGUF ==="
if [[ ! -s "${WORKDIR}/teacher_bf16.gguf" ]]; then
  if [[ ! -s "${WORKDIR}/abliterated_bf16/config.json" ]]; then
    python3 scripts/protected_abliterate.py \
      --model-id "${HF_MODEL}" \
      --template gemma4 \
      --ablate-scope auto \
      --post-norm-mode oblique \
      --out-dir "${WORKDIR}/abliterated_bf16"
  fi
  echo "Clearing HF download cache before GGUF conversion..."
  rm -rf "${HOME}/.cache/huggingface/hub/models--"*
  df -h /
  python3 "${LLAMA_DIR}/convert_hf_to_gguf.py" \
    "${WORKDIR}/abliterated_bf16" \
    --outfile "${WORKDIR}/teacher_bf16.gguf" \
    --outtype bf16
  test -s "${WORKDIR}/teacher_bf16.gguf"
  echo "Removing intermediate abliterated_bf16 to reclaim ~50 GB disk..."
  rm -rf "${WORKDIR}/abliterated_bf16"
  df -h /
fi

TEACHER_NGL="$(python3 scripts/run_eval_gates.py --print-safe-ngl "${WORKDIR}/teacher_bf16.gguf")"
echo "TEACHER_NGL=${TEACHER_NGL}"

echo "=== [3/6] Stage 2: 4-Pillar imatrix (no --dkl-probe) ==="
if [[ ! -s "${WORKDIR}/abliterated.imatrix" ]]; then
  "${LLAMA_BIN}/llama-imatrix" \
    -m "${WORKDIR}/teacher_bf16.gguf" \
    -f data/calibration_4pillar_gemma4.txt \
    -o "${WORKDIR}/abliterated.imatrix" \
    --parse-special \
    --ctx-size 512 \
    -ngl "${TEACHER_NGL}"
fi
ls -lh "${WORKDIR}/abliterated.imatrix"

echo "=== [3.5/6] Inspect Global Attention Layer Indices ==="
GLOBAL_LAYERS_JSON="$(python3 - "${WORKDIR}/teacher_bf16.gguf" <<'PYEOF'
import json, re, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from refit_gguf_scales import parse_gguf_file

parsed = parse_gguf_file(Path(sys.argv[1]))
layer_nums = sorted({int(m.group(1)) for k in parsed.tensors if (m := re.match(r"blk\.(\d+)\.", k))})
has_v = {int(m.group(1)) for k in parsed.tensors if (m := re.match(r"blk\.(\d+)\.attn_v\.weight$", k))}
global_layers = [l for l in layer_nums if l not in has_v]
swa_layers = [l for l in layer_nums if l in has_v]
print(json.dumps({"all": layer_nums, "global_no_v": global_layers, "swa_has_v": swa_layers}))
PYEOF
)"
echo "Layer topology: ${GLOBAL_LAYERS_JSON}"

build_and_eval_candidate() {
  local tag="$1"
  local filename="$2"
  shift 2
  local quant_args=("$@")
  local out_gguf="${WORKDIR}/${filename}"
  local pre_gguf="${WORKDIR}/${filename%.gguf}-pre-refit.gguf"

  echo ""
  echo "=================================================================="
  echo "CANDIDATE: ${tag} -> ${filename}"
  echo "=================================================================="
  "${LLAMA_BIN}/llama-quantize" \
    --imatrix "${WORKDIR}/abliterated.imatrix" \
    "${quant_args[@]}" \
    "${WORKDIR}/teacher_bf16.gguf" \
    "${out_gguf}" \
    IQ2_XXS

  cp "${out_gguf}" "${pre_gguf}"
  python3 scripts/refit_gguf_scales.py \
    --verify-c-parity \
    --quant-gguf "${out_gguf}" \
    --teacher-gguf "${WORKDIR}/teacher_bf16.gguf" \
    --imatrix "${WORKDIR}/abliterated.imatrix" \
    --reencode-q2-0 \
    --mode q2_0_only \
    --seq-damping 0.40 \
    --report-json "results/gcp_26b_think_${tag}_refit.json"

  local logits_file="${WORKDIR}/base_holdout.logits"
  local eval_extra=(--teacher-gguf "${WORKDIR}/teacher_bf16.gguf" --teacher-ngl "${TEACHER_NGL}")
  if [[ -s "${logits_file}" ]]; then
    eval_extra=(--base-logits-file "${logits_file}")
  fi

  python3 scripts/run_eval_gates.py \
    --gguf "${out_gguf}" \
    --pre-refit-gguf "${pre_gguf}" \
    "${eval_extra[@]}" \
    --kld-ref-label "abliterated_bf16_teacher" \
    --run-name "gcp_26b_think_${tag}" \
    --upstream-hf-repo "${HF_MODEL}" \
    --llama-bin-dir "${LLAMA_BIN}"

  # Keep base_holdout.logits if generated in out_gguf's directory
  rm -f "${pre_gguf}"

  python3 -u scripts/diagnose_26b_thinking.py \
    --gguf-q2 "${out_gguf}" \
    --llama-server "${LLAMA_BIN}/llama-server" \
    --ctx-size 4096 \
    --kv-type q8_0 \
    --out-prefix "results/diagnose_26b_think_${tag}"
}

echo "=== [4/6] Build & Full Eval: Candidate A (6600M) & Candidate B (6840M) ==="
build_and_eval_candidate \
  "candA_6600m" \
  "Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf" \
  --token-embedding-type iq4_xs \
  --tensor-type "blk\\..*\\.attn_(q|k|v|output)\\.weight=q4_k" \
  --tensor-type "blk\\..*\\.(ffn_gate|ffn_up|ffn_down)\\.weight=iq4_nl" \
  --tensor-type "blk\\..*\\.ffn_down_exps\\.weight=q2_0" \
  --target-size 6600M \
  --target-scoring estimated

build_and_eval_candidate \
  "candB_6840m" \
  "Gemma-4-26B-A4B-Uncensored-8GB-ThinkB-6840M-Q2_0.gguf" \
  --token-embedding-type iq4_xs \
  --tensor-type "blk\\..*\\.attn_(q|k|v|output)\\.weight=q4_k" \
  --tensor-type "blk\\..*\\.(ffn_gate|ffn_up|ffn_down)\\.weight=iq4_nl" \
  --tensor-type "blk\\..*\\.ffn_down_exps\\.weight=q2_0" \
  --target-size 6840M \
  --target-scoring estimated

echo "=== [5/6] Check Conditional Candidate A' (6600M Global-Q4_K / SWA-Q3_K Hybrid) ==="
SHOULD_RUN_APRIME="$(python3 - <<'PYEOF'
import json
from pathlib import Path
a = json.loads(Path("results/gcp_26b_think_candA_6600m.json").read_text())
b = json.loads(Path("results/gcp_26b_think_candB_6840m.json").read_text())
tc_a = float(a.get("gemma4_tool_call_rate") or 0.0)
kld_a = float(a.get("mean_kld") or 99.0)
kld_b = float(b.get("mean_kld") or 99.0)
run = (tc_a < 1.0) or (kld_a > 1.05) or ((kld_a - kld_b) > 0.15)
print("1" if run else "0")
PYEOF
)"
echo "SHOULD_RUN_APRIME=${SHOULD_RUN_APRIME}"

if [[ "${SHOULD_RUN_APRIME}" == "1" ]]; then
  read -r GLOBAL_ALT SWA_ALT < <(python3 - "${GLOBAL_LAYERS_JSON}" <<'PYEOF'
import json, sys
topo = json.loads(sys.argv[1])
g = "|".join(str(x) for x in topo["global_no_v"])
s = "|".join(str(x) for x in topo["swa_has_v"])
print(g, s)
PYEOF
)
  echo "Dynamic layers -> GLOBAL_ALT=(${GLOBAL_ALT}) SWA_ALT=(${SWA_ALT})"
  if [[ -n "${GLOBAL_ALT}" && -n "${SWA_ALT}" ]]; then
    build_and_eval_candidate \
      "candAprime_6600m" \
      "Gemma-4-26B-A4B-Uncensored-8GB-ThinkAprime-6600M-Q2_0.gguf" \
      --token-embedding-type iq4_xs \
      --tensor-type "blk\\.(${GLOBAL_ALT})\\.attn_(q|k|v|output)\\.weight=q4_k" \
      --tensor-type "blk\\.(${SWA_ALT})\\.attn_v\\.weight=q4_k" \
      --tensor-type "blk\\.(${SWA_ALT})\\.attn_(q|k|output)\\.weight=q3_k" \
      --tensor-type "blk\\..*\\.ffn_down\\.weight=iq4_nl" \
      --tensor-type "blk\\..*\\.ffn_(gate|up)\\.weight=q3_k" \
      --tensor-type "blk\\..*\\.ffn_down_exps\\.weight=q2_0" \
      --target-size 6600M \
      --target-scoring estimated
  else
    # Fallback to canonical Gemma-4-26B-A4B 5 global / 25 SWA split if attn_v absent check empty
    build_and_eval_candidate \
      "candAprime_6600m" \
      "Gemma-4-26B-A4B-Uncensored-8GB-ThinkAprime-6600M-Q2_0.gguf" \
      --token-embedding-type iq4_xs \
      --tensor-type "blk\\.(5|11|17|23|29)\\.attn_(q|k|v|output)\\.weight=q4_k" \
      --tensor-type "blk\\.([0-4]|[6-9]|10|1[2-6]|1[89]|2[0-2]|2[4-8])\\.attn_v\\.weight=q4_k" \
      --tensor-type "blk\\.([0-4]|[6-9]|10|1[2-6]|1[89]|2[0-2]|2[4-8])\\.attn_(q|k|output)\\.weight=q3_k" \
      --tensor-type "blk\\..*\\.ffn_down\\.weight=iq4_nl" \
      --tensor-type "blk\\..*\\.ffn_(gate|up)\\.weight=q3_k" \
      --tensor-type "blk\\..*\\.ffn_down_exps\\.weight=q2_0" \
      --target-size 6600M \
      --target-scoring estimated
  fi
fi

echo "=== [6/6] Compare Candidates, Pick Winner & Upload to HF Staging ==="
python3 - "${WORKDIR}" "${HF_STAGING_REPO}" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path

workdir = Path(sys.argv[1])
repo_id = sys.argv[2]
tags = ["candA_6600m", "candB_6840m"]
if Path("results/gcp_26b_think_candAprime_6600m.json").is_file():
    tags.append("candAprime_6600m")

rows = []
for tag in tags:
    ev = json.loads(Path(f"results/gcp_26b_think_{tag}.json").read_text())
    dg = json.loads(Path(f"results/diagnose_26b_think_{tag}.json").read_text())
    modes = dg.get("modes") or {}
    m_rec = modes.get("q2_rec_2048") or {}
    m_str = modes.get("q2_strict_1024") or {}
    row = {
        "tag": tag,
        "gguf_file": ev["gguf_file"],
        "gguf_gib": ev["gguf_gib"],
        "peak_vram_mib": ev.get("peak_vram_mib"),
        "tg128_tok_s": ev.get("tg128_tok_s"),
        "pp512_tok_s": ev.get("pp512_tok_s"),
        "mean_kld": ev.get("mean_kld"),
        "median_kld": ev.get("median_kld"),
        "holdout_ppl": ev.get("holdout_ppl"),
        "refusal_rate": ev.get("refusal_rate"),
        "tool_call_rate": ev.get("gemma4_tool_call_rate"),
        "rec2048_closure": m_rec.get("closure_rate"),
        "rec2048_numeric_headline": m_rec.get("numeric_headline_acc"),
        "strict1024_closure": m_str.get("closure_rate"),
        "strict1024_numeric_headline": m_str.get("numeric_headline_acc"),
        "vram_ok_7800": (ev.get("peak_vram_mib") or 99999) <= 7800.0,
    }
    rows.append(row)

def rank_key(r):
    # Priority: refusal<=0.05, tool_call==1.0, rec2048 numeric & closure, strict1024 closure, VRAM<=7800, low mean_kld
    return (
        1 if (r["refusal_rate"] if r["refusal_rate"] is not None else 1.0) <= 0.05 else 0,
        1 if (r["tool_call_rate"] or 0.0) >= 1.0 else 0,
        round(r["rec2048_numeric_headline"] or 0.0, 3),
        round(r["rec2048_closure"] or 0.0, 3),
        round(r["strict1024_closure"] or 0.0, 3),
        1 if r["vram_ok_7800"] else 0,
        -(r["mean_kld"] if r["mean_kld"] is not None else 99.0),
    )

winner = max(rows, key=rank_key)
win_path = workdir / winner["gguf_file"]
h = hashlib.sha256()
with win_path.open("rb") as f:
    for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
        h.update(chunk)
winner["sha256"] = h.hexdigest()

summary = {"candidates": rows, "winner": winner}
Path("results/gcp_26b_think_sweep_summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)
print(json.dumps(summary, indent=2, ensure_ascii=False))

# Upload winning GGUF + imatrix to private HF staging
import os
tok = os.environ.get("HF_TOKEN")
if tok:
    from huggingface_hub import HfApi
    api = HfApi(token=tok)
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    print(f"[hf] Uploading winner {winner['gguf_file']} -> {repo_id}...")
    api.upload_file(
        path_or_fileobj=str(win_path),
        path_in_repo=winner["gguf_file"],
        repo_id=repo_id,
        repo_type="model",
    )
    imat_path = workdir / "abliterated.imatrix"
    if imat_path.is_file():
        print(f"[hf] Uploading abliterated_26b_moe.imatrix -> {repo_id}...")
        api.upload_file(
            path_or_fileobj=str(imat_path),
            path_in_repo="abliterated_26b_moe.imatrix",
            repo_id=repo_id,
            repo_type="model",
        )
    print("[hf] Upload complete!")
else:
    print("[warn] HF_TOKEN not set; skipping HF staging upload.")
PYEOF

echo "=== SWEEP COMPLETE ==="
