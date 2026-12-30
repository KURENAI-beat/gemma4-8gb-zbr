#!/usr/bin/env bash
# =============================================================================
# GCP L4 Wave 1 Full Pre-Launch Validation Pipeline (Track B)
# =============================================================================
# Machine target: g2-standard-24 (24 vCPU, 96 GB RAM, 1x L4 24GB, 250 GB disk)
#                 (fallback: g2-standard-16, 64 GB RAM)
#
# Phases:
#   B1: Build 4 llama.cpp encoders (master, PR #33935, saim-x/#34834, ours),
#       diff saim-x vs ours, run CUDA0 + CPU test-backend-ops & test-quantize-fns.
#   B2: Download Clean google/gemma-4-26B-A4B-it-qat-q4_0-unquantized, build
#       pure Clean 4-pillar imatrix, compute Stock BF16 wikitext-2-raw logits
#       (120 chunks = 61,440 tok), single-command quantize ThinkA-6600M pin map
#       under all 4 encoders, compare full wikitext-2-raw PPL & KLD vs Stock BF16,
#       pick winner (saim-x preferred if KLD diff <= 0.01), run eval gates +
#       4-mode thinking diagnostic + L4 -ub 64 vs -ub 512 buffer check.
#   B3: 3-way abliteration separation (Stock BF16 -> Ablit BF16 -> Q4_K_M / ThinkA)
#       + 12B-QAT wikitext-2-raw PPL + L4 -ub 64 vs -ub 512 buffer check.
#   B4: Batched (-np 4) external benchmarks (GSM8K N=100 Direct & Think512,
#       HumanEval FULL N=164 Direct) on 4 models.
#   B5: Check HF private staging headroom, upload Clean ThinkA-6600M + clean imatrix,
#       consolidate results/wave1_validation_summary.{json,md}, scrub ~/.hf_env*.
# =============================================================================
set -euo pipefail

export PATH="/usr/local/cuda/bin:${HOME}/.local/bin:${PATH}"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

cleanup_secrets() {
  rm -f "${HOME}/.hf_env" "${HOME}/.hf_env.bak"
}
trap cleanup_secrets EXIT

if [[ -f "${HOME}/.hf_env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${HOME}/.hf_env"
  set +a
fi

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WORKDIR="${WORKDIR:-${HOME}/work_val}"
HF_MODEL="google/gemma-4-26B-A4B-it-qat-q4_0-unquantized"
STAGING_26B="kuxxnai/gemma-4-26b-a4b-zbr-staging"
STAGING_12B="kuxxnai/gemma-4-12b-qat-zbr-staging"
WT2_CHUNKS="${WT2_CHUNKS:-48}"

cd "${REPO_DIR}"
mkdir -p "${WORKDIR}" data results

echo "=== [0/5] Disk, RAM, GPU & Dependencies ==="
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
free -h
AVAIL_GB="$(df -BG --output=avail / | tail -n 1 | tr -dc '0-9')"
echo "Root free before resize: ${AVAIL_GB} GB"
if [[ "${AVAIL_GB}" -lt 200 ]]; then
  ROOT_SRC="$(findmnt -n -o SOURCE / || true)"
  if [[ "${ROOT_SRC}" =~ ^(/dev/sd[a-z]+)([0-9]+)$ ]]; then
    sudo growpart "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}" || true
    sudo resize2fs "${ROOT_SRC}" || true
  elif [[ "${ROOT_SRC}" =~ ^(/dev/nvme[0-9]+n[0-9]+)p([0-9]+)$ ]]; then
    sudo growpart "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}" || true
    sudo resize2fs "${ROOT_SRC}" || true
  fi
fi
df -h /

sudo apt-get update -qq
sudo apt-get install -y -qq build-essential cmake libcurl4-openssl-dev git python3-pip >/dev/null
sudo python3 -m pip uninstall -y torchaudio >/dev/null 2>&1 || sudo rm -rf /usr/local/lib/python3.*/dist-packages/torchaudio* || true
python3 -m pip install -q -U "jinja2>=3.1.6" transformers accelerate safetensors sentencepiece huggingface_hub numpy datasets

# ---------------------------------------------------------------------------
# Phase B1: Build 4 encoders & run CUDA0 + CPU tests
# ---------------------------------------------------------------------------
echo "=== [Phase B1] Build 4 llama.cpp encoders & CUDA0 Q2_0 backend tests ==="
NPROC="$(nproc)"

if [[ ! -d "${HOME}/llama_master/.git" ]]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${HOME}/llama_master"
fi
MASTER_SHA="$(git -C "${HOME}/llama_master" rev-parse HEAD)"
echo "MASTER_SHA=${MASTER_SHA}"

build_tree() {
  local dir="$1"
  shift
  local targets=("$@")
  if [[ -f "${dir}/build/CMakeCache.txt" && ! -x "${dir}/build/bin/llama-quantize" ]]; then
    rm -rf "${dir}/build"
  fi
  cmake -S "${dir}" -B "${dir}/build" \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
    -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DGGML_CUDA_FA_ALL_QUANTS=OFF \
    -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build "${dir}/build" -j"${NPROC}" --target "${targets[@]}" >/dev/null
}

if [[ ! -x "${HOME}/llama_master/build/bin/llama-quantize" ]]; then
  build_tree "${HOME}/llama_master" llama-quantize llama-imatrix llama-perplexity llama-server llama-bench llama-completion test-quantize-fns test-backend-ops
fi

# PR #33935
if [[ ! -d "${HOME}/llama_pr33935/.git" ]]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${HOME}/llama_pr33935"
  git -C "${HOME}/llama_pr33935" fetch origin pull/33935/head:pr-33935
  git -C "${HOME}/llama_pr33935" checkout pr-33935
fi
PR33935_SHA="$(git -C "${HOME}/llama_pr33935" rev-parse HEAD)"
echo "PR33935_SHA=${PR33935_SHA}"
if [[ ! -x "${HOME}/llama_pr33935/build/bin/llama-quantize" ]]; then
  build_tree "${HOME}/llama_pr33935" llama-quantize
fi

# saim-x/#34834
if [[ ! -d "${HOME}/llama_saimx/.git" ]]; then
  git clone --depth 1 --branch fix/q2-0-signed-4level https://github.com/saim-x/llama.cpp.git "${HOME}/llama_saimx"
fi
SAIMX_SHA="$(git -C "${HOME}/llama_saimx" rev-parse HEAD)"
echo "SAIMX_SHA=${SAIMX_SHA}"
if [[ ! -x "${HOME}/llama_saimx/build/bin/llama-quantize" ]]; then
  build_tree "${HOME}/llama_saimx" llama-quantize test-quantize-fns test-backend-ops
fi

# ours (master + patches/llama_cpp_q2_0_signed_als.patch)
if [[ ! -d "${HOME}/llama_ours/.git" ]]; then
  cp -a "${HOME}/llama_master" "${HOME}/llama_ours"
  rm -rf "${HOME}/llama_ours/build"
  git -C "${HOME}/llama_ours" apply "${REPO_DIR}/patches/llama_cpp_q2_0_signed_als.patch"
fi
if [[ ! -x "${HOME}/llama_ours/build/bin/llama-quantize" ]]; then
  build_tree "${HOME}/llama_ours" llama-quantize test-quantize-fns test-backend-ops
fi

{
  echo "=== MASTER_SHA=${MASTER_SHA} | PR33935_SHA=${PR33935_SHA} | SAIMX_SHA=${SAIMX_SHA} ==="
  echo "--- saim-x ggml-quants.c diff vs its base ---"
  git -C "${HOME}/llama_saimx" show --stat HEAD || true
  echo "--- unified diff of quantize_q2_0 region (saim-x vs ours) ---"
  python3 - "${HOME}/llama_saimx/ggml/src/ggml-quants.c" "${HOME}/llama_ours/ggml/src/ggml-quants.c" <<'PYEOF'
import difflib, sys
from pathlib import Path
def grab(p):
    lines = Path(p).read_text(encoding="utf-8", errors="replace").splitlines()
    out = []
    for i, ln in enumerate(lines):
        if "q2_0" in ln or "QK2_0" in ln:
            s, e = max(0, i - 1), min(len(lines), i + 2)
            out.append(f"{i+1}: {ln}")
    return out
a, b = grab(sys.argv[1]), grab(sys.argv[2])
for ln in list(difflib.unified_diff(a, b, fromfile="saim-x", tofile="ours", n=2))[:180]:
    print(ln)
PYEOF
} > results/q2_0_patch_diff_vs_saimx.txt

{
  echo "=== CUDA0 & CPU Backend Verification ($(date -u)) ==="
  echo "MASTER_SHA=${MASTER_SHA} | PR33935_SHA=${PR33935_SHA} | SAIMX_SHA=${SAIMX_SHA}"
  echo ""
  echo ">>> [saim-x] test-quantize-fns"
  "${HOME}/llama_saimx/build/bin/test-quantize-fns" 2>&1 | tail -n 30
  echo ""
  echo ">>> [saim-x] test-backend-ops CUDA0 MUL_MAT type_a=q2_0"
  "${HOME}/llama_saimx/build/bin/test-backend-ops" test -b CUDA0 -o MUL_MAT -p "type_a=q2_0" 2>&1 | tail -n 30
  echo ""
  echo ">>> [saim-x] test-backend-ops CPU MUL_MAT type_a=q2_0"
  "${HOME}/llama_saimx/build/bin/test-backend-ops" test -b CPU -o MUL_MAT -p "type_a=q2_0" 2>&1 | tail -n 20
  echo ""
  echo ">>> [ours] test-quantize-fns"
  "${HOME}/llama_ours/build/bin/test-quantize-fns" 2>&1 | tail -n 30
  echo ""
  echo ">>> [ours] test-backend-ops CUDA0 MUL_MAT type_a=q2_0"
  "${HOME}/llama_ours/build/bin/test-backend-ops" test -b CUDA0 -o MUL_MAT -p "type_a=q2_0" 2>&1 | tail -n 30
  echo ""
  echo ">>> [ours] test-backend-ops CPU MUL_MAT type_a=q2_0"
  "${HOME}/llama_ours/build/bin/test-backend-ops" test -b CPU -o MUL_MAT -p "type_a=q2_0" 2>&1 | tail -n 20
} > results/cuda_q2_0_backend_tests.txt
cat results/cuda_q2_0_backend_tests.txt

# ---------------------------------------------------------------------------
# Phase B2: Clean 26B-A4B BF16 + Clean imatrix + 4-Way Single-Command Q2_0
# ---------------------------------------------------------------------------
echo "=== [Phase B2] Corpora (4-pillar + official wikitext-2-raw test) ==="
if [[ ! -s data/calibration_4pillar_gemma4.txt || ! -s data/eval_holdout_4pillar_gemma4.txt ]]; then
  python3 scripts/build_4pillar_corpus.py \
    --template gemma4 \
    --hf-tokenizer "${HF_MODEL}" \
    --out-dir data \
    --ctx-size 512 \
    --probe-chunks 8 \
    --allow-cycle
fi

if [[ ! -s data/wikitext2_test.raw ]]; then
  python3 - <<'PYEOF'
import hashlib
from pathlib import Path
from datasets import load_dataset
ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
text = "".join(r["text"] for r in ds)
out = Path("data/wikitext2_test.raw")
out.write_text(text, encoding="utf-8")
sha = hashlib.sha256(out.read_bytes()).hexdigest()
print(f"WT2 saved: {out.stat().st_size} bytes, {len(text.splitlines())} lines, sha256={sha}")
PYEOF
fi
WT2_SHA="$(sha256sum data/wikitext2_test.raw | awk '{print $1}')"
echo "WT2_SHA=${WT2_SHA}"

echo "=== [Phase B2] Download Clean 26B-A4B & convert BF16 ==="
if [[ ! -s "${WORKDIR}/stock_clean_bf16.gguf" ]]; then
  python3 - <<'PYEOF'
from huggingface_hub import snapshot_download
from pathlib import Path
import os
p = snapshot_download(
    repo_id="google/gemma-4-26B-A4B-it-qat-q4_0-unquantized",
    local_dir=os.path.expanduser("~/work_val/stock_clean_hf"),
)
print("Downloaded clean HF repo to:", p)
PYEOF
  python3 "${HOME}/llama_master/convert_hf_to_gguf.py" \
    "${WORKDIR}/stock_clean_hf" \
    --outfile "${WORKDIR}/stock_clean_bf16.gguf" \
    --outtype bf16
  test -s "${WORKDIR}/stock_clean_bf16.gguf"
  rm -rf "${WORKDIR}/stock_clean_hf" "${HOME}/.cache/huggingface/hub/models--google--"*
  df -h /
fi

TEACHER_NGL="$(python3 scripts/run_eval_gates.py --print-safe-ngl "${WORKDIR}/stock_clean_bf16.gguf")"
echo "TEACHER_NGL=${TEACHER_NGL}"

echo "=== [Phase B2] Pure Clean 4-pillar imatrix ==="
if [[ ! -s "${WORKDIR}/clean_26b_moe.imatrix" ]]; then
  "${HOME}/llama_master/build/bin/llama-imatrix" \
    -m "${WORKDIR}/stock_clean_bf16.gguf" \
    -f data/calibration_4pillar_gemma4.txt \
    -o "${WORKDIR}/clean_26b_moe.imatrix" \
    --parse-special \
    --chunks 64 \
    --ctx-size 512 \
    -ngl "${TEACHER_NGL}"
fi

echo "=== [Phase B2] Stock BF16 wikitext-2-raw PPL + ${WT2_CHUNKS}-chunk logits dump (~$((WT2_CHUNKS / 2)) GiB) ==="
if [[ ! -s "${WORKDIR}/stock_wt2.logits" ]]; then
  "${HOME}/llama_master/build/bin/llama-perplexity" \
    -m "${WORKDIR}/stock_clean_bf16.gguf" \
    -f data/wikitext2_test.raw \
    -c 512 \
    --chunks "${WT2_CHUNKS}" \
    -ngl "${TEACHER_NGL}" \
    --save-all-logits "${WORKDIR}/stock_wt2.logits" \
    2>&1 | tee results/wt2_stock_clean_bf16.log
  ls -lh "${WORKDIR}/stock_wt2.logits"
fi

# Helper: measure -ub 64 vs -ub 512 VRAM & buffer breakdown on stock llama-completion
measure_ub_buffers() {
  local label="$1"
  local gguf="$2"
  local ctx="${3:-16384}"
  local kv="${4:-q8_0}"
  for ub in 64 512; do
    echo "--- [${label}] ctx=${ctx} kv=${kv} ub=${ub} ---"
    LLAMA_LOG_VERBOSITY=4 "${HOME}/llama_master/build/bin/llama-completion" \
      -m "${gguf}" -ngl 99 --flash-attn on -no-cnv --no-display-prompt \
      -c "${ctx}" -ctk "${kv}" -ctv "${kv}" -ub "${ub}" -n 16 \
      -p "704 / 64 = " 2>&1 | grep -iE "(offloaded|buffer size|flash_attn|n_ubatch|n_batch|out of memory|cudaMalloc|failed to allocate)" | head -n 30 || true
  done
}

# Exact ThinkA-6600M pin map (single-command llama-quantize, NO --target-size, NO byte-transplanting)
THINKA_PINS=(
  --token-embedding-type iq4_xs
  --tensor-type "blk\\..*\\.attn_(q|k|v|output)\\.weight=q4_k"
  --tensor-type "blk\\..*\\.(ffn_gate|ffn_up|ffn_down)\\.weight=iq4_nl"
  --tensor-type "blk\\..*\\.ffn_down_exps\\.weight=q2_0"
  --tensor-type "blk\\.(11|12|16|18|19|20|23|24|25|26|27|28|29)\\.ffn_gate_up_exps\\.weight=iq2_xxs"
  --tensor-type "blk\\.1\\.ffn_gate_up_exps\\.weight=iq1_m"
  --tensor-type "blk\\.(0|2|3|4|5|6|7|8|9|10|13|14|15|17|21|22)\\.ffn_gate_up_exps\\.weight=iq1_s"
)

echo "=== [Phase B2] 4-Way Single-Command Q2_0 Encoder Comparison ==="
> results/q2_0_4way_wt2_runs.tsv
echo -e "encoder\tquant_sec\tbytes\tsha256\tfull_ppl_log\tkld_log" >> results/q2_0_4way_wt2_runs.tsv

for enc in master pr33935 saimx ours; do
  qbin="${HOME}/llama_${enc}/build/bin/llama-quantize"
  out_g="${WORKDIR}/clean_thinkA_${enc}.gguf"
  t0="$(date +%s)"
  "${qbin}" \
    --imatrix "${WORKDIR}/clean_26b_moe.imatrix" \
    "${THINKA_PINS[@]}" \
    "${WORKDIR}/stock_clean_bf16.gguf" \
    "${out_g}" \
    IQ2_XXS
  t1="$(date +%s)"
  qsec=$((t1 - t0))
  gbytes="$(stat -c %s "${out_g}")"
  gsha="$(sha256sum "${out_g}" | awk '{print $1}')"
  echo "[4-way:${enc}] quant_sec=${qsec}s bytes=${gbytes} sha256=${gsha}"

  # Stock unmodified runtime PPL (FULL wikitext-2-raw)
  "${HOME}/llama_master/build/bin/llama-perplexity" \
    -m "${out_g}" \
    -f data/wikitext2_test.raw \
    -c 512 -ngl 99 \
    2>&1 | tee "results/wt2_full_clean_${enc}.log"

  # Stock unmodified runtime KLD vs Stock BF16 (WT2_CHUNKS chunks)
  "${HOME}/llama_master/build/bin/llama-perplexity" \
    -m "${out_g}" \
    -f data/wikitext2_test.raw \
    -c 512 --chunks "${WT2_CHUNKS}" -ngl 99 \
    --kl-divergence --kl-divergence-base "${WORKDIR}/stock_wt2.logits" \
    2>&1 | tee "results/wt2_kld_stock_clean_${enc}.log"

  echo -e "${enc}\t${qsec}\t${gbytes}\t${gsha}\tresults/wt2_full_clean_${enc}.log\tresults/wt2_kld_stock_clean_${enc}.log" >> results/q2_0_4way_wt2_runs.tsv
done

WINNER_ENC="$(python3 - <<'PYEOF'
import re
from pathlib import Path
def get_kld(p):
    txt = Path(p).read_text(encoding="utf-8", errors="replace")
    m = re.search(r"Mean KLD:\s*([0-9.]+)", txt)
    return float(m.group(1)) if m else 999.0
k_saimx = get_kld("results/wt2_kld_stock_clean_saimx.log")
k_ours = get_kld("results/wt2_kld_stock_clean_ours.log")
# Prefer saim-x if KLD diff <= 0.01 (preserves ternary QAT + untouched ref encoder + faster)
winner = "saimx" if (k_saimx - k_ours) <= 0.01 else "ours"
print(winner)
PYEOF
)"
echo "WINNER_ENC=${WINNER_ENC}"
echo "${WINNER_ENC}" > results/clean_winner_encoder.txt

CLEAN_GGUF="${WORKDIR}/Gemma-4-26B-A4B-8GB-ThinkA-6600M-Q2_0.gguf"
mv "${WORKDIR}/clean_thinkA_${WINNER_ENC}.gguf" "${CLEAN_GGUF}"
rm -f "${WORKDIR}/clean_thinkA_master.gguf" "${WORKDIR}/clean_thinkA_pr33935.gguf" "${WORKDIR}/clean_thinkA_saimx.gguf" "${WORKDIR}/clean_thinkA_ours.gguf"

# Delete Stock Clean BF16 to reclaim ~50 GB disk before Stage 1 abliteration
rm -f "${WORKDIR}/stock_clean_bf16.gguf"
df -h /

echo "=== [Phase B2] Eval Gates + Thinking Diag + L4 Buffer Breakdown on Clean ThinkA ==="
python3 scripts/run_eval_gates.py \
  --gguf "${CLEAN_GGUF}" \
  --run-name "gcp_26b_clean_thinkA" \
  --upstream-hf-repo "${HF_MODEL}" \
  --llama-bin-dir "${HOME}/llama_master/build/bin"

python3 -u scripts/diagnose_26b_thinking.py \
  --gguf-q2 "${CLEAN_GGUF}" \
  --llama-server "${HOME}/llama_master/build/bin/llama-server" \
  --ctx-size 4096 \
  --kv-type q8_0 \
  --out-prefix "results/diagnose_26b_clean_thinkA"

measure_ub_buffers "clean_thinkA" "${CLEAN_GGUF}" 16384 q8_0 > results/l4_buffer_breakdown.txt

# ---------------------------------------------------------------------------
# Phase B3: 3-Way Abliteration Separation + 12B-QAT wikitext-2-raw
# ---------------------------------------------------------------------------
echo "=== [Phase B3] Abliterated BF16 -> wikitext-2-raw KLD vs Stock BF16 ==="
if [[ ! -s "${WORKDIR}/ablit_wt2.logits" ]]; then
  python3 scripts/protected_abliterate.py \
    --model-id "${HF_MODEL}" \
    --template gemma4 \
    --ablate-scope auto \
    --post-norm-mode oblique \
    --out-dir "${WORKDIR}/ablit_bf16"
  rm -rf "${HOME}/.cache/huggingface/hub/models--google--"*
  python3 "${HOME}/llama_master/convert_hf_to_gguf.py" \
    "${WORKDIR}/ablit_bf16" \
    --outfile "${WORKDIR}/ablit_bf16.gguf" \
    --outtype bf16
  rm -rf "${WORKDIR}/ablit_bf16"
  df -h /

  ABLIT_NGL="$(python3 scripts/run_eval_gates.py --print-safe-ngl "${WORKDIR}/ablit_bf16.gguf")"
  "${HOME}/llama_master/build/bin/llama-perplexity" \
    -m "${WORKDIR}/ablit_bf16.gguf" \
    -f data/wikitext2_test.raw \
    -c 512 --chunks "${WT2_CHUNKS}" -ngl "${ABLIT_NGL}" \
    --kl-divergence --kl-divergence-base "${WORKDIR}/stock_wt2.logits" \
    2>&1 | tee results/wt2_kld_stock_vs_ablit_bf16.log

  # Also dump ablit logits for Quant-only KLD separation
  "${HOME}/llama_master/build/bin/llama-perplexity" \
    -m "${WORKDIR}/ablit_bf16.gguf" \
    -f data/wikitext2_test.raw \
    -c 512 --chunks "${WT2_CHUNKS}" -ngl "${ABLIT_NGL}" \
    --save-all-logits "${WORKDIR}/ablit_wt2.logits" \
    2>&1 | tee results/wt2_ablit_bf16.log
  ls -lh "${WORKDIR}/ablit_wt2.logits"

  rm -f "${WORKDIR}/ablit_bf16.gguf"
  df -h /
fi

echo "=== [Phase B3] Download existing staging GGUFs ==="
python3 - <<'PYEOF'
import os
from huggingface_hub import hf_hub_download
tok = os.environ["HF_TOKEN"]
wd = os.path.expanduser("~/work_val")
downloads = [
    ("kuxxnai/gemma-4-26b-a4b-zbr-staging", "Gemma-4-26B-A4B-Uncensored-ZBR-Q4_K_M.gguf"),
    ("kuxxnai/gemma-4-26b-a4b-zbr-staging", "Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf"),
    ("kuxxnai/gemma-4-12b-qat-zbr-staging", "Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf"),
    ("kuxxnai/gemma-4-12b-qat-zbr-staging", "Gemma-4-12B-QAT-Uncensored-ZBR-Q8_0.gguf"),
]
for repo, fn in downloads:
    out = os.path.join(wd, fn)
    if not os.path.exists(out):
        p = hf_hub_download(repo_id=repo, filename=fn, local_dir=wd, token=tok)
        print("Downloaded:", p)
    else:
        print("Already present:", out)
PYEOF

ABLIT_Q4KM="${WORKDIR}/Gemma-4-26B-A4B-Uncensored-ZBR-Q4_K_M.gguf"
ABLIT_THINKA="${WORKDIR}/Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf"
M12B_Q4KM="${WORKDIR}/Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf"
M12B_Q80="${WORKDIR}/Gemma-4-12B-QAT-Uncensored-ZBR-Q8_0.gguf"

echo "=== [Phase B3] Full wikitext-2-raw PPL & 3-Way KLD ==="
for pair in "ablit_26b_q4km:${ABLIT_Q4KM}" "ablit_26b_thinkA:${ABLIT_THINKA}" "ablit_12b_q4km:${M12B_Q4KM}" "ablit_12b_q80:${M12B_Q80}"; do
  tag="${pair%%:*}"
  gpath="${pair#*:}"
  "${HOME}/llama_master/build/bin/llama-perplexity" \
    -m "${gpath}" -f data/wikitext2_test.raw -c 512 -ngl 99 \
    2>&1 | tee "results/wt2_full_${tag}.log"
done

for pair in "ablit_26b_q4km:${ABLIT_Q4KM}" "ablit_26b_thinkA:${ABLIT_THINKA}"; do
  tag="${pair%%:*}"
  gpath="${pair#*:}"
  "${HOME}/llama_master/build/bin/llama-perplexity" \
    -m "${gpath}" -f data/wikitext2_test.raw -c 512 --chunks "${WT2_CHUNKS}" -ngl 99 \
    --kl-divergence --kl-divergence-base "${WORKDIR}/stock_wt2.logits" \
    2>&1 | tee "results/wt2_kld_stock_vs_${tag}.log"
  "${HOME}/llama_master/build/bin/llama-perplexity" \
    -m "${gpath}" -f data/wikitext2_test.raw -c 512 --chunks "${WT2_CHUNKS}" -ngl 99 \
    --kl-divergence --kl-divergence-base "${WORKDIR}/ablit_wt2.logits" \
    2>&1 | tee "results/wt2_kld_ablit_vs_${tag}.log"
done

{
  measure_ub_buffers "ablit_thinkA" "${ABLIT_THINKA}" 16384 q8_0
  measure_ub_buffers "ablit_12b_q4km" "${M12B_Q4KM}" 16384 q8_0
} >> results/l4_buffer_breakdown.txt

# Remove large logits dumps after KLD finished to save disk
rm -f "${WORKDIR}/stock_wt2.logits" "${WORKDIR}/ablit_wt2.logits"

# ---------------------------------------------------------------------------
# Phase B4: Batched External Benchmarks (-np 4)
# ---------------------------------------------------------------------------
echo "=== [Phase B4] External Benchmarks (GSM8K N=100 Direct & Think512, HumanEval FULL N=164) ==="
run_ext() {
  local label="$1"
  local gpath="$2"
  local np="$3"
  local ctx="$4"
  python3 -u scripts/run_external_benchmarks.py \
    --model "${gpath}" \
    --label "${label}" \
    --llama-bin "${HOME}/llama_master/build/bin" \
    --port 8089 \
    --n-parallel "${np}" \
    --ctx-size "${ctx}" \
    --kv-type q8_0 \
    --seed 42 \
    --gsm8k-n 100 \
    --humaneval-n 164 \
    --out-json "results/ext_bench_${label}.json" \
    --out-md "results/ext_bench_${label}.md"
}

# 26B Q4_K_M is 15.64 GiB -> use -np 2 with -c 8192 (4096/slot) on 24GB L4 to avoid OOM
run_ext "26b_ablit_q4km" "${ABLIT_Q4KM}" 2 8192
run_ext "26b_clean_thinkA" "${CLEAN_GGUF}" 4 16384
run_ext "26b_ablit_thinkA" "${ABLIT_THINKA}" 4 16384
run_ext "12b_ablit_q4km" "${M12B_Q4KM}" 4 16384

# ---------------------------------------------------------------------------
# Phase B5: HF Private Staging Quota Check, Upload Clean ThinkA & Consolidate
# ---------------------------------------------------------------------------
echo "=== [Phase B5] Upload Clean ThinkA-6600M & clean_26b_moe.imatrix to HF staging ==="
python3 - <<'PYEOF'
import os
from huggingface_hub import HfApi
tok = os.environ["HF_TOKEN"]
api = HfApi(token=tok)
repos = ["kuxxnai/gemma-4-12b-qat-zbr-staging", "kuxxnai/gemma-4-26b-a4b-zbr-staging"]
total = 0
for r in repos:
    info = api.repo_info(r, repo_type="model", files_metadata=True)
    sz = sum((s.size or 0) for s in info.siblings)
    total += sz
    print(f"Staging {r}: {sz / (1024**3):.2f} GiB")
print(f"Total private staging used: {total / (1024**3):.2f} GiB / 100 GiB")

clean_gguf = os.path.expanduser("~/work_val/Gemma-4-26B-A4B-8GB-ThinkA-6600M-Q2_0.gguf")
clean_imat = os.path.expanduser("~/work_val/clean_26b_moe.imatrix")
needed = os.path.getsize(clean_gguf) + os.path.getsize(clean_imat)
print(f"Upload needed: {needed / (1024**3):.2f} GiB")

# Delete obsolete legacy v1 (already backed up on Drive) ONLY if needed for 100 GiB cap
if (total + needed) > int(96 * (1024**3)):
    try:
        print("Near 100 GiB cap; removing obsolete legacy Gemma-4-26B-A4B-Uncensored-8GB-ZBR-Q2_0.gguf from staging...")
        api.delete_file(
            path_in_repo="Gemma-4-26B-A4B-Uncensored-8GB-ZBR-Q2_0.gguf",
            repo_id="kuxxnai/gemma-4-26b-a4b-zbr-staging",
            repo_type="model",
            commit_message="Free private staging headroom before uploading Clean ThinkA-6600M (legacy v1 archived on Drive)",
        )
    except Exception as e:
        print("Legacy delete skipped/failed:", e)

api.upload_file(
    path_or_fileobj=clean_gguf,
    path_in_repo="Gemma-4-26B-A4B-8GB-ThinkA-6600M-Q2_0.gguf",
    repo_id="kuxxnai/gemma-4-26b-a4b-zbr-staging",
    repo_type="model",
    commit_message="Add non-abliterated Clean Gemma-4-26B-A4B-8GB-ThinkA-6600M-Q2_0.gguf",
)
api.upload_file(
    path_or_fileobj=clean_imat,
    path_in_repo="clean_26b_moe.imatrix",
    repo_id="kuxxnai/gemma-4-26b-a4b-zbr-staging",
    repo_type="model",
    commit_message="Add pure clean 4-pillar imatrix for 26B-A4B",
)
print("Upload complete!")
PYEOF

echo "=== [Phase B5] Consolidate Summary JSON/MD ==="
python3 - <<'PYEOF'
import json, os, re, time
from pathlib import Path

wt2_chunks = int(os.environ.get("WT2_CHUNKS", "48"))

def parse_wt2(path_str):
    p = Path(path_str)
    if not p.exists():
        return {}
    txt = p.read_text(encoding="utf-8", errors="replace")
    out = {}
    m_ppl = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", txt)
    if m_ppl:
        out["ppl"] = float(m_ppl.group(1))
        out["ppl_se"] = float(m_ppl.group(2))
    m_kld = re.search(r"Mean\s+KLD:\s*([-+]?[0-9.]+)(?:\s*(?:±|\+/-)\s*([-+]?[0-9.]+))?", txt)
    if m_kld:
        out["mean_kld"] = float(m_kld.group(1))
        if m_kld.group(2):
            out["mean_kld_se"] = float(m_kld.group(2))
    m_med = re.search(r"Median\s+KLD:\s*([-+]?[0-9.]+)", txt)
    if m_med:
        out["median_kld"] = float(m_med.group(1))
    m_99 = re.search(r"99\.0%\s+KLD:\s*([-+]?[0-9.]+)", txt)
    if m_99:
        out["p99_kld"] = float(m_99.group(1))
    m_max = re.search(r"Maximum\s+KLD:\s*([-+]?[0-9.]+)", txt)
    if m_max:
        out["max_kld"] = float(m_max.group(1))
    return out

four_way = []
tsv = Path("results/q2_0_4way_wt2_runs.tsv")
if tsv.exists():
    for ln in tsv.read_text().splitlines()[1:]:
        parts = ln.split("\t")
        if len(parts) >= 6:
            enc, qsec, nbytes, sha, full_log, kld_log = parts[:6]
            four_way.append({
                "encoder": enc,
                "quant_sec": int(qsec),
                "bytes": int(nbytes),
                "gib": round(int(nbytes) / (1024**3), 4),
                "sha256": sha,
                "wt2_full": parse_wt2(full_log),
                "wt2_kld_vs_stock": parse_wt2(kld_log),
            })

separation = {
    "wt2_chunks": wt2_chunks,
    f"stock_bf16_{wt2_chunks}c": parse_wt2("results/wt2_stock_clean_bf16.log"),
    f"ablit_bf16_{wt2_chunks}c": parse_wt2("results/wt2_ablit_bf16.log"),
    "stock_vs_ablit_bf16": parse_wt2("results/wt2_kld_stock_vs_ablit_bf16.log"),
    "ablit_26b_q4km_full": parse_wt2("results/wt2_full_ablit_26b_q4km.log"),
    "ablit_26b_q4km_vs_stock": parse_wt2("results/wt2_kld_stock_vs_ablit_26b_q4km.log"),
    "ablit_26b_q4km_vs_ablit": parse_wt2("results/wt2_kld_ablit_vs_ablit_26b_q4km.log"),
    "ablit_26b_thinkA_full": parse_wt2("results/wt2_full_ablit_26b_thinkA.log"),
    "ablit_26b_thinkA_vs_stock": parse_wt2("results/wt2_kld_stock_vs_ablit_26b_thinkA.log"),
    "ablit_26b_thinkA_vs_ablit": parse_wt2("results/wt2_kld_ablit_vs_ablit_26b_thinkA.log"),
    "ablit_12b_q4km_full": parse_wt2("results/wt2_full_ablit_12b_q4km.log"),
    "ablit_12b_q80_full": parse_wt2("results/wt2_full_ablit_12b_q80.log"),
}

ext = {}
for lbl in ("26b_ablit_q4km", "26b_clean_thinkA", "26b_ablit_thinkA", "12b_ablit_q4km"):
    p = Path(f"results/ext_bench_{lbl}.json")
    if p.exists():
        ext[lbl] = json.loads(p.read_text())

summary = {
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "wt2_chunks": wt2_chunks,
    "clean_thinkA_note": "Refusal gate N/A on clean official-alignment model; structural/VRAM/tool-call/KLD gates apply.",
    "winner_encoder": Path("results/clean_winner_encoder.txt").read_text().strip() if Path("results/clean_winner_encoder.txt").exists() else None,
    "four_way_q2_0_encoders": four_way,
    "wt2_separation": separation,
    "external_benchmarks": ext,
}
Path("results/wave1_validation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

md = [
    "# Wave 1 Full Pre-Launch Validation Summary (Track B)",
    "",
    f"- **Timestamp (UTC):** `{summary['timestamp_utc']}`",
    f"- **Winner Clean Encoder:** `{summary['winner_encoder']}`",
    "",
    "## 4-Way `Q2_0` Encoder Comparison (`Clean ThinkA-6600M` Single Command)",
    "",
    "| Encoder | Quant (s) | Size (GiB) | WT2 Full PPL | WT2 KLD vs Stock BF16 (Mean / Med / P99) |",
    "| :--- | :---: | :---: | :---: | :---: |",
]
for r in four_way:
    ppl = r["wt2_full"].get("ppl")
    k = r["wt2_kld_vs_stock"]
    md.append(f"| `{r['encoder']}` | `{r['quant_sec']}` | `{r['gib']:.4f}` | `{ppl}` | `{k.get('mean_kld')} / {k.get('median_kld')} / {k.get('p99_kld')}` |")

md.extend([
    "",
    "## External Benchmarks (`GSM8K N=100`, `HumanEval FULL N=164`)",
    "",
    "| Model | `gsm8k_direct` (95% CI) | `gsm8k_think512` (95% CI) | `humaneval_direct` (95% CI) |",
    "| :--- | :---: | :---: | :---: |",
])
for lbl, rep in ext.items():
    sm = {s["suite"]: s for s in rep.get("suites", [])}
    def fmt(key):
        s = sm.get(key)
        if not s:
            return "N/A"
        v = s.get("accuracy", s.get("pass_at_1", 0.0)) * 100
        ci = s["ci95"]
        return f"`{s['passed']}/{s['n']}` (`{v:.1f}%`, `[{ci[0]*100:.1f},{ci[1]*100:.1f}]`)"
    md.append(f"| `{lbl}` | {fmt('gsm8k_direct')} | {fmt('gsm8k_think512')} | {fmt('humaneval_direct')} |")

Path("results/wave1_validation_summary.md").write_text("\n".join(md) + "\n")
print("Wrote results/wave1_validation_summary.{json,md}")
PYEOF

echo "=== ALL PHASES DONE $(date -u) ==="
