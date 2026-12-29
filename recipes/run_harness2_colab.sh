#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRIVE_DIR="/content/drive/MyDrive/gemma4_8gb_zbr_artifacts"
M26="${DRIVE_DIR}/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-Q2_0.gguf"
M12="${DRIVE_DIR}/Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf"
RELEASE_TAG="${LLAMA_RELEASE_TAG:-b13797}"
PREBUILT_DIR="/content/llama-prebuilt"

for f in "${M26}" "${M12}"; do
  if [[ ! -f "${f}" ]]; then
    echo "[error] Missing required model file: ${f}" >&2
    exit 1
  fi
  ls -lh "${f}"
done

SERVER_BIN="$(find "${PREBUILT_DIR}" -type f -name llama-server 2>/dev/null | head -n 1 || true)"
if [[ -z "${SERVER_BIN}" ]]; then
  echo "[setup] Downloading official prebuilt llama.cpp ${RELEASE_TAG} (CUDA 12.8 Ubuntu x64)..."
  mkdir -p "${PREBUILT_DIR}"
  BASE_URL="https://github.com/ggml-org/llama.cpp/releases/download/${RELEASE_TAG}"
  LLAMA_TAR="/content/llama-${RELEASE_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
  CUDART_TAR="/content/cudart-llama-${RELEASE_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
  curl -fL --retry 3 -o "${LLAMA_TAR}" "${BASE_URL}/llama-${RELEASE_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
  curl -fL --retry 3 -o "${CUDART_TAR}" "${BASE_URL}/cudart-llama-${RELEASE_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
  tar -xzf "${LLAMA_TAR}" -C "${PREBUILT_DIR}"
  tar -xzf "${CUDART_TAR}" -C "${PREBUILT_DIR}"
  rm -f "${LLAMA_TAR}" "${CUDART_TAR}"
  SERVER_BIN="$(find "${PREBUILT_DIR}" -type f -name llama-server | head -n 1)"
fi

if [[ -z "${SERVER_BIN}" || ! -f "${SERVER_BIN}" ]]; then
  echo "[error] llama-server binary missing under ${PREBUILT_DIR}" >&2
  exit 1
fi

chmod +x "${SERVER_BIN}"
LIB_DIRS="$(find "${PREBUILT_DIR}" -type f -name '*.so*' -exec dirname {} \; | sort -u | paste -sd ':' -)"
export LD_LIBRARY_PATH="${LIB_DIRS}:$(dirname "${SERVER_BIN}"):${LD_LIBRARY_PATH:-}"
echo "[setup] Prebuilt server: ${SERVER_BIN}"
echo "[setup] LD_LIBRARY_PATH: ${LD_LIBRARY_PATH}"
"${SERVER_BIN}" --version

echo "[gpu] Current GPU status:"
nvidia-smi --query-gpu=name,memory.used,memory.total,memory.free --format=csv,noheader

cd "${REPO_ROOT}"
python3 -u scripts/run_harness2_2cond_colab.py --llama-server "${SERVER_BIN}" "$@"

MD_PATH="${REPO_ROOT}/results/harness2_local_26b_ablation.md"
if [[ -f "${MD_PATH}" ]]; then
  echo ""
  echo "===== RESULT MARKDOWN ====="
  cat "${MD_PATH}"
fi
