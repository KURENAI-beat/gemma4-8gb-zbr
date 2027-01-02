#!/usr/bin/env bash
# Syncs Apache-2.0 Model Cards + LICENSE to Hugging Face, sets GitHub Topics/Homepage,
# and optionally spins out the standalone Clean 26B 8GB HF repo.
# Zero third-party Python dependencies required for --self-test and --apply (stdlib NDJSON HF Commit API).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODE="dry-run"
for arg in "$@"; do
  case "$arg" in
    --self-test)
      echo "[SELF-TEST] Checking required files and YAML frontmatter (stdlib-only)..."
      python3 - "${REPO_ROOT}" << 'PY'
import re, sys
from pathlib import Path

root = Path(sys.argv[1])
required = [
    root / "LICENSE",
    root / "docs/model_cards/HF_README_26B_A4B_8GB.md",
    root / "docs/model_cards/HF_README_12B_QAT_8GB.md",
    root / "docs/model_cards/HF_README_26B_A4B_CLEAN_8GB.md",
    root / "docs/WAVE1_5_GROWTH_PLAYBOOK_AND_POSTS.md",
    root / "docs/ZENN_ARTICLE_8GB_GEMMA4_26B.md",
]
for p in required:
    assert p.exists() and p.stat().st_size > 100, f"Missing or empty: {p}"

for card in required[1:4]:
    txt = card.read_text(encoding="utf-8")
    assert txt.startswith("---\n"), f"No YAML frontmatter in {card}"
    fm_raw = txt.split("---\n", 2)[1]
    assert re.search(r"^license:\s*apache-2\.0\s*$", fm_raw, flags=re.M), f"Missing apache-2.0 in {card}"
    tags = set(re.findall(r"^\s*-\s*([^\s#]+)\s*$", fm_raw, flags=re.M))
    for needed in ("gemma4", "gemma-4", "llama.cpp", "llama-cpp", "8gb-vram", "arxiv:2607.02770"):
        assert needed in tags, f"Missing tag {needed} in {card}"

print("[SELF-TEST] PASSED: All 6 Wave 1.5 files & Apache-2.0 YAML frontmatters verified.")
PY
      exit 0
      ;;
    --apply)
      MODE="apply"
      ;;
    --spinout-clean)
      MODE="spinout-clean"
      ;;
    --dry-run)
      MODE="dry-run"
      ;;
    *)
      echo "Usage: $0 [--self-test | --dry-run | --apply | --spinout-clean]"
      exit 1
      ;;
  esac
done

GH_REPO="KURENAI-beat/gemma4-8gb-zbr"
HF_COLLECTION="https://huggingface.co/collections/kuxxnai/gemma-4-8gb-vram-gguf-suite-26b-a4b-and-12b-qat-6b364255679adafff2575de9"
HF_26B="kuxxnai/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-GGUF"
HF_12B="kuxxnai/Gemma-4-12B-QAT-Uncensored-8GB-ZBR-GGUF"
HF_26B_CLEAN="kuxxnai/Gemma-4-26B-A4B-8GB-ThinkA-GGUF"

if [[ "${MODE}" == "dry-run" ]]; then
  echo "[DRY-RUN] Would set GitHub homepage & 12 discoverability topics on ${GH_REPO}"
  echo "[DRY-RUN] Would upload Apache-2.0 README.md + LICENSE to ${HF_26B} and ${HF_12B}"
  echo "[DRY-RUN] Re-run with --apply to execute, or --spinout-clean to also create ${HF_26B_CLEAN}."
  exit 0
fi

GH_BIN="$(command -v gh || true)"
if [[ -z "${GH_BIN}" && -x "/opt/homebrew/bin/gh" ]]; then
  GH_BIN="/opt/homebrew/bin/gh"
fi

if [[ -n "${GH_BIN}" ]]; then
  echo "[1/2] Updating GitHub repository homepage & discoverability topics on ${GH_REPO}..."
  "${GH_BIN}" repo edit "${GH_REPO}" \
    --homepage "${HF_COLLECTION}" \
    --add-topic "gemma-4" \
    --add-topic "gemma4" \
    --add-topic "gguf" \
    --add-topic "llama-cpp" \
    --add-topic "ollama" \
    --add-topic "8gb-vram" \
    --add-topic "quantization" \
    --add-topic "moe" \
    --add-topic "abliteration" \
    --add-topic "local-llm" \
    --add-topic "coding-agent" \
    --add-topic "cuda" || echo "[WARN] gh repo edit skipped/failed (run outside sandbox if gh config is in ~/.config/gh)."
else
  echo "[WARN] gh CLI not found; skipping GitHub topic update."
fi

echo "[2/2] Syncing updated Apache-2.0 Model Cards & LICENSE to Hugging Face..."
python3 - "${REPO_ROOT}" "${MODE}" << 'PY'
import base64, json, os, subprocess, sys, tempfile, urllib.error, urllib.request
from pathlib import Path

root = Path(sys.argv[1])
mode = sys.argv[2]

def resolve_hf_token() -> str:
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(env_key, "").strip():
            return os.environ[env_key].strip()
    candidates = [
        Path.home() / ".cache/huggingface/token",
        Path("/Users/kurenai/.cache/huggingface/token"),
        Path.home() / ".huggingface/token",
    ]
    for p in candidates:
        try:
            if p.is_file():
                t = p.read_text(encoding="utf-8").strip()
                if t:
                    return t
        except OSError:
            pass
    for svc in ("huggingface.co", "hf_token", "huggingface"):
        try:
            out = subprocess.check_output(
                ["security", "find-generic-password", "-s", svc, "-w"],
                stderr=subprocess.DEVNULL,
            ).decode().strip()
            if out:
                return out
        except Exception:
            pass
    try:
        cred_in = b"protocol=https\nhost=huggingface.co\n\n"
        out = subprocess.check_output(
            ["/opt/homebrew/bin/git", "credential-osxkeychain", "get"],
            input=cred_in,
            stderr=subprocess.DEVNULL,
        ).decode()
        for line in out.splitlines():
            if line.startswith("password="):
                pw = line.split("=", 1)[1].strip()
                if pw:
                    return pw
    except Exception:
        pass
    return ""

token = resolve_hf_token()
if not token:
    raise SystemExit(
        "[WARN] No Hugging Face write token accessible in current environment "
        "(checked HF_TOKEN, ~/.cache/huggingface/token, and Keychain). "
        "Run `bash scripts/publish_growth_updates.sh --apply` in your normal Terminal."
    )

def stdlib_hf_commit(repo_id: str, files: dict, summary: str) -> str:
    lines = [json.dumps({"key": "header", "value": {"summary": summary}})]
    for path_in_repo, local_path in files.items():
        b64 = base64.b64encode(Path(local_path).read_bytes()).decode("ascii")
        lines.append(json.dumps({
            "key": "file",
            "value": {"content": b64, "path": path_in_repo, "encoding": "base64"},
        }))
    body = ("\n".join(lines) + "\n").encode("utf-8")
    req = urllib.request.Request(
        f"https://huggingface.co/api/models/{repo_id}/commit/main",
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/x-ndjson",
            "User-Agent": "gemma4-8gb-zbr-sync/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    return res.get("commitUrl", f"https://huggingface.co/{repo_id}")

pairs = [
    ("kuxxnai/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-GGUF", root / "docs/model_cards/HF_README_26B_A4B_8GB.md"),
    ("kuxxnai/Gemma-4-12B-QAT-Uncensored-8GB-ZBR-GGUF", root / "docs/model_cards/HF_README_12B_QAT_8GB.md"),
]

for repo_id, card_path in pairs:
    commit_url = stdlib_hf_commit(
        repo_id=repo_id,
        files={"README.md": card_path, "LICENSE": root / "LICENSE"},
        summary="docs(card): fix Gemma 4 Apache-2.0 license tag, add 1-line -hf quickstart, tags, LICENSE & 91.6% HumanEvalFix recipe",
    )
    print(f"  Synced README.md + LICENSE -> {commit_url}")

if mode == "spinout-clean":
    clean_repo = "kuxxnai/Gemma-4-26B-A4B-8GB-ThinkA-GGUF"
    src_repo = "kuxxnai/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-GGUF"
    collection_slug = "kuxxnai/gemma-4-8gb-vram-gguf-suite-26b-a4b-and-12b-qat-6b364255679adafff2575de9"
    headers_json = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "User-Agent": "gemma4-8gb-zbr-sync/1.0",
    }

    # 1) Create public repo via stdlib HTTP API (409 = already exists)
    create_req = urllib.request.Request(
        "https://huggingface.co/api/repos/create",
        data=json.dumps({"name": clean_repo.split("/", 1)[1], "type": "model", "private": False}).encode("utf-8"),
        method="POST",
        headers=headers_json,
    )
    try:
        with urllib.request.urlopen(create_req, timeout=30):
            pass
    except urllib.error.HTTPError as e:
        if e.code != 409:
            raise

    # 2) Sync Clean README.md + Apache-2.0 LICENSE
    stdlib_hf_commit(
        repo_id=clean_repo,
        files={
            "README.md": root / "docs/model_cards/HF_README_26B_A4B_CLEAN_8GB.md",
            "LICENSE": root / "LICENSE",
        },
        summary="docs: initialize Official-Alignment Clean 8GB Gemma-4-26B-A4B Model Card & Apache-2.0 LICENSE",
    )

    # 3) Zero-download LFS pointer mirror via Git-LFS Batch API (falls back to huggingface_hub if upload actions required)
    lfs_assets = [
        ("clean_26b_moe.imatrix", "d636feeb5e6374a4a1c9bb1bcde709a04727f87dd6eb9e894cc36f83f3b48774", 113889536),
        ("Gemma-4-26B-A4B-8GB-ThinkA-6600M-Q2_0.gguf", "9154ff106b5af80b5fd2e03c2fd0f93bed0c0313e7d85deb35a2f5383c64bc05", 6918616288),
    ]
    lfs_req = urllib.request.Request(
        f"https://huggingface.co/{clean_repo}.git/info/lfs/objects/batch",
        data=json.dumps({
            "operation": "upload",
            "transfers": ["basic", "multipart"],
            "hash_algo": "sha256",
            "objects": [{"oid": oid, "size": sz} for _, oid, sz in lfs_assets],
        }).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.git-lfs+json",
            "Content-Type": "application/vnd.git-lfs+json",
            "User-Agent": "gemma4-8gb-zbr-sync/1.0",
        },
    )
    need_upload = False
    try:
        with urllib.request.urlopen(lfs_req, timeout=30) as resp:
            batch_res = json.loads(resp.read().decode("utf-8"))
        for obj in batch_res.get("objects", []):
            if obj.get("actions") or obj.get("error"):
                need_upload = True
    except Exception:
        need_upload = True

    if not need_upload:
        ndjson_lines = [json.dumps({"key": "header", "value": {"summary": "feat: mirror official-alignment Clean ThinkA-6600M-Q2_0 & imatrix (PR #33935)"}})]
        for fname, oid, sz in lfs_assets:
            ndjson_lines.append(json.dumps({
                "key": "lfsFile",
                "value": {"path": fname, "algo": "sha256", "oid": oid, "size": sz},
            }))
        commit_req = urllib.request.Request(
            f"https://huggingface.co/api/models/{clean_repo}/commit/main",
            data=("\n".join(ndjson_lines) + "\n").encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/x-ndjson",
                "User-Agent": "gemma4-8gb-zbr-sync/1.0",
            },
        )
        with urllib.request.urlopen(commit_req, timeout=60) as resp:
            c_res = json.loads(resp.read().decode("utf-8"))
        print(f"  Zero-copy LFS mirror committed -> {c_res.get('commitUrl', clean_repo)}")
    else:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi(token=token)
        with tempfile.TemporaryDirectory() as tmpd:
            for fname, _, _ in lfs_assets:
                print(f"  Mirroring {fname} into {clean_repo}...")
                local_f = hf_hub_download(repo_id=src_repo, filename=fname, local_dir=tmpd, token=token)
                api.upload_file(
                    path_or_fileobj=local_f,
                    path_in_repo=fname,
                    repo_id=clean_repo,
                    repo_type="model",
                    commit_message=f"feat: add official-alignment Clean {fname} (PR #33935)",
                )

    # 4) Best-effort add Clean repo to the public HF Collection
    coll_req = urllib.request.Request(
        f"https://huggingface.co/api/collections/{collection_slug}/items",
        data=json.dumps({"item": {"type": "model", "id": clean_repo}}).encode("utf-8"),
        method="POST",
        headers=headers_json,
    )
    try:
        with urllib.request.urlopen(coll_req, timeout=30):
            print(f"  Added {clean_repo} to HF Collection -> https://huggingface.co/collections/{collection_slug}")
    except urllib.error.HTTPError as e:
        if e.code == 409:
            print(f"  {clean_repo} is already in HF Collection.")
        else:
            print(f"  [NOTE] Collection auto-add skipped (HTTP {e.code}); add {clean_repo} in HF Collection Web UI if token lacked collections scope.")

    print(f"  Clean spin-out live -> https://huggingface.co/{clean_repo}")
PY
