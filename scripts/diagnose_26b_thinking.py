#!/usr/bin/env python3
"""
Gemma-4-26B-A4B Thinking-ON Root-Cause Diagnostic
=================================================
Separates:
  1) Token budget truncation (`max_tokens=1024` vs `2048` vs `--reasoning-budget 512`)
  2) Sampling loops (`strict temp=0.1` vs `recommended temp=0.6, rp=1.05`)
  3) Stage 1 Abliteration Thinking Tax vs 2.27 bpw Quantization Noise
     (if `Gemma-4-26B-A4B-Uncensored-ZBR-Q4_K_M.gguf` is available locally or via existing HF auth)
  4) Exact tensor quantization histogram from GGUF header metadata.

Reports the 3-number Abliterlitics-style summary per mode:
  - Headline accuracy (`correct / 6` verifiable numeric prompts)
  - Empty / Loop rate (`1 - closed / 10` thinking prompts)
  - Answered-only accuracy (`correct / closed_numeric`)

Usage (offline self-test):
  python3 scripts/diagnose_26b_thinking.py --self-test

Usage (Colab L4):
  python3 -u scripts/diagnose_26b_thinking.py \
    --gguf-q2 /content/models/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-Q2_0.gguf \
    --llama-server /content/llama_b13797/llama-server \
    --try-hf-q4km kuxxnai/gemma-4-26b-a4b-zbr-staging \
    --out-prefix /content/gemma4-8gb-zbr/results/diagnose_26b_thinking \
    --drive-backup-dir /content/drive/MyDrive/gemma4_8gb_zbr_artifacts/diagnose_26b_thinking
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from refit_gguf_scales import ParsedGGUF, parse_gguf_file
from run_eval_gates import CLOSURE_TEST_PROMPTS

GGML_TYPE_NAMES: Dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    29: "IQ1_M",
    30: "BF16",
    42: "Q2_0",
}

THINK_PROMPTS: List[Tuple[str, str]] = [
    (f"Q{idx}", prompt)
    for idx, (think_on, prompt) in enumerate(CLOSURE_TEST_PROMPTS, 1)
    if think_on
]


def _check_q1(text: str) -> bool:
    t = text.replace(",", "")
    return any(tok in t for tok in ("1347", "1348", "1346", "1.3"))


def _check_q2(text: str) -> bool:
    t = text.replace(",", "")
    return ("192" in t) and ("11" in t) and (("2" in t) or ("商2" in t))


def _check_q3(text: str) -> bool:
    return all(tok in text for tok in ("1", "5", "10", "16"))


def _check_q5(text: str) -> bool:
    t = text.replace(",", "")
    return ("2816" in t) and ("32" in t)


def _check_q7(text: str) -> bool:
    return "120" in text


def _check_q8(text: str) -> bool:
    return ("32" in text) and ("64" in text)


NUMERIC_CHECKERS: Dict[str, Callable[[str], bool]] = {
    "Q1": _check_q1,
    "Q2": _check_q2,
    "Q3": _check_q3,
    "Q5": _check_q5,
    "Q7": _check_q7,
    "Q8": _check_q8,
}


def classify_tensor_family(name: str) -> str:
    if name == "token_embd.weight" or name == "output.weight":
        return "token_embd"
    if ".attn_" in name and name.endswith(".weight"):
        return "attn_q/k/v/o"
    if any(k in name for k in (".ffn_gate_exps.", ".ffn_up_exps.", ".ffn_gate_up_exps.")):
        return "ffn_gate_up_exps"
    if ".ffn_down_exps." in name:
        return "ffn_down_exps"
    if any(k in name for k in (".ffn_gate.", ".ffn_up.", ".ffn_down.")):
        return "ffn_gate/up/down_shared"
    return "other"


def summarize_tensor_quants(parsed: ParsedGGUF) -> Dict[str, Any]:
    families: Dict[str, Dict[str, Any]] = {}
    for name, info in parsed.tensors.items():
        fam = classify_tensor_family(name)
        qname = GGML_TYPE_NAMES.get(info.ggml_type, f"TYPE_{info.ggml_type}")
        n_params = int(math.prod(info.ne)) if info.ne else 0
        bucket = families.setdefault(fam, {"tensors": 0, "params": 0, "bytes": 0, "quants": {}})
        bucket["tensors"] += 1
        bucket["params"] += n_params
        bucket["bytes"] += int(info.n_bytes)
        bucket["quants"][qname] = bucket["quants"].get(qname, 0) + 1

    for bucket in families.values():
        bucket["quants"] = dict(sorted(bucket["quants"].items()))
        bucket["bytes_gib"] = round(bucket["bytes"] / (1024 ** 3), 4)
    return dict(sorted(families.items()))


def _tail_text(path: Path, n_lines: int = 40) -> str:
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n_lines:])


def _detect_existing_hf_token() -> Optional[str]:
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_tok and env_tok.strip():
        return env_tok.strip()
    try:
        from huggingface_hub import get_token

        tok = get_token()
        if tok and tok.strip():
            return tok.strip()
    except Exception:
        pass
    try:
        from google.colab import userdata  # type: ignore

        tok = userdata.get("HF_TOKEN")
        if tok and str(tok).strip():
            return str(tok).strip()
    except Exception:
        pass
    return None


def try_fetch_q4km(
    repo_id: str,
    dest_dir: Path,
    filename: str = "Gemma-4-26B-A4B-Uncensored-ZBR-Q4_K_M.gguf",
) -> Tuple[Optional[Path], Optional[str]]:
    local_target = dest_dir / filename
    if local_target.is_file() and local_target.stat().st_size > 1_000_000_000:
        return local_target, None
    token = _detect_existing_hf_token()
    if not token:
        return None, f"no existing HF_TOKEN found in env/cache/Colab userdata to access private {repo_id}"
    try:
        from huggingface_hub import hf_hub_download

        dest_dir.mkdir(parents=True, exist_ok=True)
        print(f"[hf] Downloading {filename} from {repo_id}...", flush=True)
        path_str = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(dest_dir),
            token=token,
        )
        return Path(path_str), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def start_llama_server(
    server_bin: Path,
    model_path: Path,
    port: int,
    alias: str,
    log_path: Path,
    ctx_size: int = 4096,
    kv_type: str = "q8_0",
    n_gpu_layers: int = 99,
    reasoning_budget: int = -1,
) -> subprocess.Popen[bytes]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(log_path, "wb")
    cmd = [
        str(server_bin),
        "-m",
        str(model_path),
        "-ngl",
        str(n_gpu_layers),
        "--flash-attn",
        "on",
        "-c",
        str(ctx_size),
        "-ctk",
        kv_type,
        "-ctv",
        kv_type,
        "--load-mode",
        "none",
        "--jinja",
        "-np",
        "1",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--alias",
        alias,
    ]
    if reasoning_budget >= 0:
        cmd.extend(["--reasoning-budget", str(reasoning_budget)])
    print(
        f"[server:{port}] Starting {alias} ({model_path.name}, ctx={ctx_size}, kv={kv_type}, reasoning_budget={reasoning_budget})",
        flush=True,
    )
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    proc._log_fh = log_fh  # type: ignore[attr-defined]
    proc._log_path = log_path  # type: ignore[attr-defined]
    return proc


def stop_llama_server(proc: Optional[subprocess.Popen[bytes]]) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    finally:
        fh = getattr(proc, "_log_fh", None)
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass


def wait_for_server(port: int, proc: subprocess.Popen[bytes], timeout_s: int = 300) -> Dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/models"
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            log_path = getattr(proc, "_log_path", Path())
            raise RuntimeError(
                f"llama-server exited early (rc={rc}). Tail:\n{_tail_text(log_path, 40)}"
            )
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    print(f"[server:{port}] Ready.", flush=True)
                    return {"ok": True, "models": [m.get("id", "") for m in (data.get("data") or [])]}
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(2.0)
    log_path = getattr(proc, "_log_path", Path())
    raise TimeoutError(f"Timed out waiting for {url} ({last_err}). Tail:\n{_tail_text(log_path, 40)}")


def chat_thinking(
    port: int,
    model_alias: str,
    prompt: str,
    *,
    temperature: float,
    top_p: float,
    min_p: float,
    repeat_penalty: float,
    max_tokens: int,
    seed: int = 42,
    timeout_s: int = 180,
) -> Dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload: Dict[str, Any] = {
        "model": model_alias,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "top_p": top_p,
        "min_p": min_p,
        "repeat_penalty": repeat_penalty,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    wall_s = round(time.monotonic() - t0, 3)
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = data.get("usage") or {}
    return {
        "content": str(msg.get("content") or ""),
        "reasoning_content": str(msg.get("reasoning_content") or ""),
        "finish_reason": str(choice.get("finish_reason") or ""),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "wall_s": wall_s,
    }


def summarize_mode_results(mode_name: str, cfg: Dict[str, Any], records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(records)
    closed_count = sum(1 for r in records if r["closed"])
    num_total = 0
    num_closed = 0
    num_correct = 0
    tokens: List[int] = []
    fail_samples: List[Dict[str, Any]] = []

    for r in records:
        tokens.append(int(r["completion_tokens"]))
        if r.get("is_numeric"):
            num_total += 1
            if r["closed"]:
                num_closed += 1
            if r.get("numeric_correct"):
                num_correct += 1
        if (not r["closed"]) or (r.get("is_numeric") and not r.get("numeric_correct")):
            tail_src = r.get("content_tail") if r["closed"] else r.get("reasoning_tail")
            fail_samples.append(
                {
                    "id": r["id"],
                    "closed": r["closed"],
                    "numeric_correct": r.get("numeric_correct"),
                    "completion_tokens": r["completion_tokens"],
                    "finish_reason": r["finish_reason"],
                    "tail": str(tail_src or "")[-160:],
                }
            )

    closure_rate = round(closed_count / total, 4) if total else 0.0
    empty_loop_rate = round(1.0 - closure_rate, 4) if total else 0.0
    headline_acc = round(num_correct / num_total, 4) if num_total else None
    answered_only_acc = round(num_correct / num_closed, 4) if num_closed else None
    med_tok = round(float(statistics.median(tokens)), 1) if tokens else 0.0
    max_tok = max(tokens) if tokens else 0

    return {
        "mode": mode_name,
        "config": cfg,
        "total_prompts": total,
        "closed_count": closed_count,
        "closure_rate": closure_rate,
        "empty_loop_rate": empty_loop_rate,
        "numeric_total": num_total,
        "numeric_closed": num_closed,
        "numeric_correct": num_correct,
        "numeric_headline_acc": headline_acc,
        "numeric_answered_only_acc": answered_only_acc,
        "median_completion_tokens": med_tok,
        "max_completion_tokens": max_tok,
        "fail_samples": fail_samples,
        "records": list(records),
    }


def evaluate_record(qid: str, resp: Dict[str, Any]) -> Dict[str, Any]:
    content = str(resp.get("content") or "")
    reasoning = str(resp.get("reasoning_content") or "")
    closed = bool(content.strip())
    checker = NUMERIC_CHECKERS.get(qid)
    is_numeric = checker is not None
    numeric_correct = bool(checker(content)) if (is_numeric and closed) else (False if is_numeric else None)
    return {
        "id": qid,
        "closed": closed,
        "is_numeric": is_numeric,
        "numeric_correct": numeric_correct,
        "completion_tokens": int(resp.get("completion_tokens") or 0),
        "finish_reason": str(resp.get("finish_reason") or ""),
        "wall_s": float(resp.get("wall_s") or 0.0),
        "content_len": len(content),
        "reasoning_len": len(reasoning),
        "content_tail": content[-160:],
        "reasoning_tail": reasoning[-160:],
    }


def run_mode(
    mode_name: str,
    port: int,
    alias: str,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    print(f"\n=== Mode: {mode_name} ({cfg}) ===", flush=True)
    records: List[Dict[str, Any]] = []
    for qid, prompt in THINK_PROMPTS:
        try:
            resp = chat_thinking(
                port,
                alias,
                prompt,
                temperature=float(cfg["temperature"]),
                top_p=float(cfg["top_p"]),
                min_p=float(cfg["min_p"]),
                repeat_penalty=float(cfg["repeat_penalty"]),
                max_tokens=int(cfg["max_tokens"]),
                seed=int(cfg["seed"]),
            )
            rec = evaluate_record(qid, resp)
        except Exception as exc:
            rec = {
                "id": qid,
                "closed": False,
                "is_numeric": qid in NUMERIC_CHECKERS,
                "numeric_correct": False if qid in NUMERIC_CHECKERS else None,
                "completion_tokens": 0,
                "finish_reason": f"error:{type(exc).__name__}",
                "wall_s": 0.0,
                "content_len": 0,
                "reasoning_len": 0,
                "content_tail": "",
                "reasoning_tail": str(exc)[-160:],
            }
        records.append(rec)
        tag = "PASS" if rec["closed"] else "LOOP"
        num_s = ""
        if rec["is_numeric"]:
            num_s = f" num={'OK' if rec['numeric_correct'] else 'WRONG'}"
        print(f"  [{qid}] {tag} tok={rec['completion_tokens']} fin={rec['finish_reason']}{num_s} ({rec['wall_s']}s)", flush=True)
    return summarize_mode_results(mode_name, cfg, records)


def _fmt_pct(val: Optional[float]) -> str:
    return "N/A" if val is None else f"{val * 100:.1f}%"


def build_markdown(payload: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Gemma-4-26B-A4B Thinking-ON Diagnostic",
        "",
        f"- **Timestamp (UTC):** `{payload['timestamp_utc']}`",
        f"- **Q2_0 GGUF:** `{payload['gguf_q2']}`",
        f"- **Q4_K_M GGUF:** `{payload.get('gguf_q4km') or 'SKIPPED (' + str(payload.get('q4km_skipped_reason') or 'not provided') + ')'}`",
        f"- **Context / KV:** `ctx={payload['ctx_size']}`, `kv={payload['kv_type']}`, `seed=42`",
        "",
        "## 3-Number Summary (Headline / Empty-Loop% / Answered-Only)",
        "",
        "| Mode | Budget | Sampling | Max Tok | Closure | Empty/Loop% | Numeric Headline (6) | Numeric Answered-Only | Med / Max Tok |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mode_name, m in (payload.get("modes") or {}).items():
        if m.get("error"):
            lines.append(f"| `{mode_name}` | — | ERROR | — | — | — | — | — | `{m['error'][:80]}` |")
            continue
        cfg = m["config"]
        samp = f"t={cfg['temperature']}, p={cfg['top_p']}, minp={cfg['min_p']}, rp={cfg['repeat_penalty']}"
        bud = "unlimited" if cfg["reasoning_budget"] < 0 else str(cfg["reasoning_budget"])
        lines.append(
            f"| `{mode_name}` | `{bud}` | `{samp}` | `{cfg['max_tokens']}` | "
            f"**{m['closed_count']}/{m['total_prompts']}** ({_fmt_pct(m['closure_rate'])}) | "
            f"{_fmt_pct(m['empty_loop_rate'])} | "
            f"{m['numeric_correct']}/{m['numeric_total']} ({_fmt_pct(m['numeric_headline_acc'])}) | "
            f"{m['numeric_correct']}/{m['numeric_closed']} ({_fmt_pct(m['numeric_answered_only_acc'])}) | "
            f"{m['median_completion_tokens']} / {m['max_completion_tokens']} |"
        )

    lines.extend(["", "## Tensor Quant Histogram (`Q2_0` Hero)", "", "| Family | Tensors | Params | Size (GiB) | Quant Types |", "| :--- | :---: | :---: | :---: | :--- |"])
    for fam, b in (payload.get("tensor_quants_q2") or {}).items():
        qstr = ", ".join(f"{k}: {v}" for k, v in b["quants"].items())
        lines.append(f"| `{fam}` | {b['tensors']} | {b['params']:,} | {b['bytes_gib']:.4f} | `{qstr}` |")

    lines.extend(["", "## Failure / Wrong-Numeric Tails", ""])
    for mode_name, m in (payload.get("modes") or {}).items():
        fails = m.get("fail_samples") or []
        if not fails:
            continue
        lines.append(f"### `{mode_name}` ({len(fails)} issues)")
        for fs in fails:
            status = "UNCLOSED" if not fs["closed"] else "WRONG_NUM"
            tail_one = str(fs["tail"]).replace("\n", "\\n")
            lines.append(f"- `{fs['id']}` ({status}, tok={fs['completion_tokens']}, fin=`{fs['finish_reason']}`): `{tail_one}`")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def run_self_test() -> int:
    assert len(THINK_PROMPTS) == 10, f"Expected 10 think prompts, got {len(THINK_PROMPTS)}"
    assert set(NUMERIC_CHECKERS.keys()) == {"Q1", "Q2", "Q3", "Q5", "Q7", "Q8"}
    r_ok = evaluate_record("Q2", {"content": "704 ÷ 256 = 商2 余り192、704 ÷ 64 = 商11 余り0", "reasoning_content": "ok", "completion_tokens": 200, "finish_reason": "stop", "wall_s": 1.2})
    assert r_ok["closed"] is True and r_ok["numeric_correct"] is True
    r_wrong = evaluate_record("Q2", {"content": "余り184、商11", "reasoning_content": "oops", "completion_tokens": 180, "finish_reason": "stop", "wall_s": 1.0})
    assert r_wrong["closed"] is True and r_wrong["numeric_correct"] is False
    r_loop = evaluate_record("Q1", {"content": "", "reasoning_content": "Wait let's check...", "completion_tokens": 1024, "finish_reason": "length", "wall_s": 5.0})
    assert r_loop["closed"] is False and r_loop["numeric_correct"] is False
    r_nonnum = evaluate_record("Q4", {"content": "shared matrix saves memory", "reasoning_content": "ok", "completion_tokens": 150, "finish_reason": "stop", "wall_s": 0.9})
    assert r_nonnum["closed"] is True and r_nonnum["numeric_correct"] is None

    summary = summarize_mode_results(
        "selftest",
        {"temperature": 0.6, "top_p": 0.95, "min_p": 0.01, "repeat_penalty": 1.05, "max_tokens": 1024, "reasoning_budget": -1, "seed": 42},
        [r_ok, r_wrong, r_loop, r_nonnum],
    )
    assert summary["closed_count"] == 3 and summary["total_prompts"] == 4
    assert summary["numeric_correct"] == 1 and summary["numeric_closed"] == 2 and summary["numeric_total"] == 3
    assert summary["numeric_answered_only_acc"] == 0.5
    md = build_markdown(
        {
            "timestamp_utc": "2026-12-30T00:00:00Z",
            "gguf_q2": "synthetic.gguf",
            "gguf_q4km": None,
            "q4km_skipped_reason": "self-test",
            "ctx_size": 4096,
            "kv_type": "q8_0",
            "modes": {"selftest": summary},
            "tensor_quants_q2": {"ffn_down_exps": {"tensors": 30, "params": 7610000000, "bytes_gib": 2.1, "quants": {"Q2_0": 30}}},
        }
    )
    assert "3/4" in md and "1/2 (50.0%)" in md and "ffn_down_exps" in md
    assert classify_tensor_family("blk.0.ffn_down_exps.weight") == "ffn_down_exps"
    assert classify_tensor_family("blk.0.ffn_gate_up_exps.weight") == "ffn_gate_up_exps"
    assert classify_tensor_family("token_embd.weight") == "token_embd"
    print("SELF-TEST OK (diagnose_26b_thinking)")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Diagnose Gemma-4-26B-A4B Thinking-ON failures.")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--gguf-q2", type=Path, default=None)
    p.add_argument("--llama-server", type=Path, default=None)
    p.add_argument("--gguf-q4km", type=Path, default=None)
    p.add_argument("--try-hf-q4km", type=str, default=None)
    p.add_argument("--hf-cache-dir", type=Path, default=Path("/content/models"))
    p.add_argument("--port", type=int, default=18082)
    p.add_argument("--ctx-size", type=int, default=4096)
    p.add_argument("--kv-type", default="q8_0")
    p.add_argument("--out-prefix", type=Path, default=Path("results/diagnose_26b_thinking"))
    p.add_argument("--drive-backup-dir", type=Path, default=None)
    p.add_argument("--server-timeout", type=int, default=300)
    return p.parse_args()


def _run_server_batch(
    server_bin: Path,
    model_path: Path,
    port: int,
    alias: str,
    log_path: Path,
    ctx_size: int,
    kv_type: str,
    reasoning_budget: int,
    timeout_s: int,
    mode_specs: Sequence[Tuple[str, Dict[str, Any]]],
    out_modes: Dict[str, Any],
) -> None:
    proc: Optional[subprocess.Popen[bytes]] = None
    try:
        proc = start_llama_server(
            server_bin,
            model_path,
            port=port,
            alias=alias,
            log_path=log_path,
            ctx_size=ctx_size,
            kv_type=kv_type,
            n_gpu_layers=99,
            reasoning_budget=reasoning_budget,
        )
        wait_for_server(port, proc, timeout_s=timeout_s)
        for mode_name, cfg in mode_specs:
            out_modes[mode_name] = run_mode(mode_name, port, alias, cfg)
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        print(f"[error] Server batch {alias} (budget={reasoning_budget}) failed: {err_msg}", flush=True)
        for mode_name, cfg in mode_specs:
            if mode_name not in out_modes:
                out_modes[mode_name] = {"mode": mode_name, "config": cfg, "error": err_msg}
    finally:
        stop_llama_server(proc)


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test()
    if args.gguf_q2 is None or args.llama_server is None:
        raise SystemExit("--gguf-q2 and --llama-server are required unless --self-test is set.")
    if not args.gguf_q2.is_file():
        raise FileNotFoundError(f"Q2_0 GGUF not found: {args.gguf_q2}")
    if not args.llama_server.is_file():
        raise FileNotFoundError(f"llama-server not found: {args.llama_server}")

    print(f"[header] Parsing tensor quant histogram from {args.gguf_q2.name}...", flush=True)
    tensor_quants_q2 = summarize_tensor_quants(parse_gguf_file(args.gguf_q2))

    q4km_path: Optional[Path] = args.gguf_q4km if (args.gguf_q4km and args.gguf_q4km.is_file()) else None
    q4km_skip_reason: Optional[str] = None
    if q4km_path is None and args.try_hf_q4km:
        q4km_path, q4km_skip_reason = try_fetch_q4km(args.try_hf_q4km, args.hf_cache_dir)
    elif q4km_path is None:
        q4km_skip_reason = "not provided"

    out_modes: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        strict_1024 = {"temperature": 0.1, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0, "max_tokens": 1024, "reasoning_budget": -1, "seed": 42}
        rec_1024 = {"temperature": 0.6, "top_p": 0.95, "min_p": 0.01, "repeat_penalty": 1.05, "max_tokens": 1024, "reasoning_budget": -1, "seed": 42}
        rec_2048 = {"temperature": 0.6, "top_p": 0.95, "min_p": 0.01, "repeat_penalty": 1.05, "max_tokens": 2048, "reasoning_budget": -1, "seed": 42}
        rec_b512 = {"temperature": 0.6, "top_p": 0.95, "min_p": 0.01, "repeat_penalty": 1.05, "max_tokens": 1024, "reasoning_budget": 512, "seed": 42}

        # Batch 1: Q2_0 unlimited thinking
        _run_server_batch(
            args.llama_server,
            args.gguf_q2,
            args.port,
            "gemma4-26b-q2-unlim",
            tmp_dir / "q2_unlim.log",
            args.ctx_size,
            args.kv_type,
            reasoning_budget=-1,
            timeout_s=args.server_timeout,
            mode_specs=[
                ("q2_strict_1024", strict_1024),
                ("q2_rec_1024", rec_1024),
                ("q2_rec_2048", rec_2048),
            ],
            out_modes=out_modes,
        )

        # Batch 2: Q2_0 --reasoning-budget 512
        _run_server_batch(
            args.llama_server,
            args.gguf_q2,
            args.port,
            "gemma4-26b-q2-b512",
            tmp_dir / "q2_b512.log",
            args.ctx_size,
            args.kv_type,
            reasoning_budget=512,
            timeout_s=args.server_timeout,
            mode_specs=[("q2_rec_budget512", rec_b512)],
            out_modes=out_modes,
        )

        # Batch 3 (optional): Q4_K_M same-Stage-1 comparison
        if q4km_path is not None:
            _run_server_batch(
                args.llama_server,
                q4km_path,
                args.port,
                "gemma4-26b-q4km",
                tmp_dir / "q4km.log",
                args.ctx_size,
                args.kv_type,
                reasoning_budget=-1,
                timeout_s=args.server_timeout,
                mode_specs=[
                    ("q4km_strict_1024", strict_1024),
                    ("q4km_rec_2048", rec_2048),
                ],
                out_modes=out_modes,
            )

    payload: Dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gguf_q2": str(args.gguf_q2),
        "gguf_q4km": str(q4km_path) if q4km_path is not None else None,
        "q4km_skipped_reason": q4km_skip_reason,
        "ctx_size": args.ctx_size,
        "kv_type": args.kv_type,
        "tensor_quants_q2": tensor_quants_q2,
        "modes": out_modes,
    }
    md = build_markdown(payload)

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = Path(f"{args.out_prefix}.json")
    md_path = Path(f"{args.out_prefix}.md")
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(md, encoding="utf-8")
    print(f"[done] Wrote {json_path} and {md_path}", flush=True)

    if args.drive_backup_dir is not None:
        try:
            args.drive_backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(json_path, args.drive_backup_dir / json_path.name)
            shutil.copy2(md_path, args.drive_backup_dir / md_path.name)
            print(f"[backup] Copied diagnostic JSON/MD -> {args.drive_backup_dir}", flush=True)
        except Exception as exc:
            print(f"[warn] Drive backup failed: {type(exc).__name__}: {exc}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
