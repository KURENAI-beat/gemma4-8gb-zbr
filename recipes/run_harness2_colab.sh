#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRIVE_DIR="/content/drive/MyDrive/gemma4_8gb_zbr_artifacts"
M26="${DRIVE_DIR}/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-Q2_0.gguf"
M12="${DRIVE_DIR}/Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf"
LLAMA_DIR="/content/llama.cpp"
SERVER_BIN="${LLAMA_DIR}/build/bin/llama-server"

for f in "${M26}" "${M12}"; do
  if [[ ! -f "${f}" ]]; then
    echo "[error] Missing required model file: ${f}" >&2
    exit 1
  fi
  ls -lh "${f}"
done

CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d ' .')"
if [[ -z "${CC}" ]]; then
  echo "[error] Could not detect GPU compute capability via nvidia-smi" >&2
  exit 1
fi
CACHE_TAR="${DRIVE_DIR}/llama_bin_cache_sm${CC}.tar.gz"
echo "[setup] Repo: ${REPO_ROOT} | GPU compute_cap: sm_${CC} | Cache: ${CACHE_TAR}"

if [[ ! -d "${LLAMA_DIR}" ]]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
fi

if [[ ! -f "${SERVER_BIN}" && -f "${CACHE_TAR}" ]]; then
  echo "[setup] Restoring cached binaries from ${CACHE_TAR}..."
  tar -xzf "${CACHE_TAR}" -C "${LLAMA_DIR}"
fi

if [[ ! -f "${SERVER_BIN}" ]]; then
  echo "[setup] Compiling llama-server for sm_${CC} (CUDA)..."
  cmake -S "${LLAMA_DIR}" -B "${LLAMA_DIR}/build" \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${CC}" \
    -DGGML_CUDA_FA_ALL_QUANTS=OFF \
    -DCMAKE_BUILD_TYPE=Release
  cmake --build "${LLAMA_DIR}/build" --config Release -j "$(nproc)" --target llama-server
  echo "[setup] Updating Drive cache tarball: ${CACHE_TAR}"
  tar -czf "${CACHE_TAR}" -C "${LLAMA_DIR}" build/bin
fi

if [[ ! -f "${SERVER_BIN}" ]]; then
  echo "[error] llama-server binary still missing: ${SERVER_BIN}" >&2
  exit 1
fi

echo "[gpu] Current GPU status:"
nvidia-smi --query-gpu=name,memory.used,memory.total,memory.free --format=csv,noheader

cd "${REPO_ROOT}"
python3 -u scripts/run_harness2_2cond_colab.py "$@"

MD_PATH="${REPO_ROOT}/results/harness2_local_26b_ablation.md"
if [[ -f "${MD_PATH}" ]]; then
  echo ""
  echo "===== RESULT MARKDOWN ====="
  cat "${MD_PATH}"
fi
