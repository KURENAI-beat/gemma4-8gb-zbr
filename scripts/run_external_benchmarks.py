#!/usr/bin/env python3
"""
Deterministic External Benchmark Runner (GSM8K + HumanEval) for Local llama-server
==================================================================================
Runs reproducible, fixed-seed external evaluations via continuous batching (`-np 4`):
  - `gsm8k_direct`   (openai/gsm8k main/test, N=100, seed=42, temp=0.0, reasoning-budget=0)
  - `gsm8k_think512` (openai/gsm8k main/test, N=100, seed=42, temp=0.6, reasoning-budget=512)
  - `humaneval_direct` (openai/openai_humaneval test, FULL N=164, temp=0.0, reasoning-budget=0)

Outputs structured JSON + Markdown with 95% Wilson confidence intervals, truncation
rates, completion token statistics, and per-item failure diagnostics.

Usage:
  python3 scripts/run_external_benchmarks.py --self-test
  python3 scripts/run_external_benchmarks.py \
    --model /path/to/model.gguf \
    --label 26b_clean_thinkA \
    --llama-bin ~/llama_master/build/bin \
    --out-json results/ext_bench_26b_clean_thinkA.json \
    --out-md results/ext_bench_26b_clean_thinkA.md
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def wilson_ci_95(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """95% Wilson score interval for binomial proportion k/n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# GSM8K extraction & grading
# ---------------------------------------------------------------------------
_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def normalize_number(raw: str) -> Optional[str]:
    if raw is None:
        return None
    s = raw.strip().replace(",", "").replace("$", "").replace(" ", "")
    if s.endswith("."):
        s = s[:-1]
    if not s:
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    if math.isnan(val) or math.isinf(val):
        return None
    # Integer normalization (e.g., 42.0 -> "42")
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.10g}"


def extract_gsm8k_gold(answer_text: str) -> Optional[str]:
    if "####" in answer_text:
        tail = answer_text.split("####")[-1]
        m = _NUM_RE.search(tail)
        if m:
            return normalize_number(m.group(0))
    matches = _NUM_RE.findall(answer_text)
    return normalize_number(matches[-1]) if matches else None


def strip_thinking_prefix(text: str) -> str:
    """If raw Gemma 4 thought tags leak into content, return only text after `<channel|>`."""
    if "<channel|>" in text:
        return text.split("<channel|>")[-1].strip()
    if "<|channel>thought" in text and "<channel|>" not in text:
        return ""
    return text.strip()


def extract_gsm8k_pred(content: str) -> Optional[str]:
    cleaned = strip_thinking_prefix(content)
    if not cleaned:
        return None
    # 1) Explicit "Final Answer: <num>"
    m_fa = re.findall(r"final\s+answer\s*[:=]\s*(?:\$|\\boxed\{)?\s*([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)", cleaned, flags=re.IGNORECASE)
    if m_fa:
        return normalize_number(m_fa[-1])
    # 2) LaTeX \boxed{...}
    m_bx = re.findall(r"\\boxed\{\s*(?:\$)?\s*([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)", cleaned)
    if m_bx:
        return normalize_number(m_bx[-1])
    # 3) "#### <num>"
    if "####" in cleaned:
        m_hs = _NUM_RE.search(cleaned.split("####")[-1])
        if m_hs:
            return normalize_number(m_hs.group(0))
    # 4) Fallback: last number in cleaned visible answer
    nums = _NUM_RE.findall(cleaned)
    return normalize_number(nums[-1]) if nums else None


# ---------------------------------------------------------------------------
# HumanEval extraction & sandboxed execution
# ---------------------------------------------------------------------------
def extract_python_code(content: str) -> str:
    cleaned = strip_thinking_prefix(content)
    if not cleaned:
        return ""
    # Prefer fenced ```python ... ``` or ``` ... ``` block
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[0].rstrip("\n")
    # Handle unclosed opening fence
    m_open = re.search(r"```(?:python|py)?\s*\n(.*)", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m_open:
        return m_open.group(1).rstrip("\n")
    return cleaned.rstrip("\n")


def assemble_humaneval_source(prompt: str, completion: str, entry_point: str, test_code: str) -> str:
    """
    Build runnable Python program whether the model returned:
      (a) full module/function including `def <entry_point>`, OR
      (b) indented/unindented body continuation for `prompt`.
    """
    code = extract_python_code(completion)
    if not code.strip():
        return ""
    has_def = bool(re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, flags=re.MULTILINE))
    if has_def:
        # Keep any helper imports/definitions from prompt header before the target def
        m_prompt_def = re.search(rf"^def\s+{re.escape(entry_point)}\s*\(", prompt, flags=re.MULTILINE)
        prefix = prompt[: m_prompt_def.start()] if m_prompt_def else ""
        # Avoid duplicating imports if already present identically; Python tolerates re-imports cleanly
        body = f"{prefix}\n{code}\n"
    else:
        lines = code.splitlines()
        first_nonempty = next((ln for ln in lines if ln.strip()), "")
        if first_nonempty and not first_nonempty.startswith((" ", "\t")):
            indented = "\n".join(("    " + ln if ln.strip() else ln) for ln in lines)
        else:
            indented = code
        body = f"{prompt}{indented}\n"
    return f"{body}\n{test_code}\n\ncheck({entry_point})\n"


def run_humaneval_test(source: str, timeout_sec: float = 5.0) -> Tuple[bool, str]:
    if not source.strip():
        return False, "empty_code"
    try:
        compile(source, "<humaneval>", "exec")
    except SyntaxError as exc:
        return False, f"syntax_error: {exc.msg}"

    with tempfile.TemporaryDirectory() as td:
        prog = Path(td) / "eval_prog.py"
        prog.write_text(source, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(prog)],
                cwd=td,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if proc.returncode == 0:
            return True, "pass"
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        reason = err[-1][:180] if err else f"exit_{proc.returncode}"
        return False, reason


# ---------------------------------------------------------------------------
# llama-server lifecycle & OpenAI-compatible client
# ---------------------------------------------------------------------------
def wait_for_server(base_url: str, timeout_sec: int = 240) -> None:
    deadline = time.time() + timeout_sec
    last_err = ""
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception as e:
            last_err = str(e)
        time.sleep(1.5)
    raise RuntimeError(f"llama-server did not become healthy within {timeout_sec}s: {last_err}")


def chat_complete(
    base_url: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: int,
    top_p: Optional[float] = None,
    min_p: Optional[float] = None,
    repeat_penalty: Optional[float] = None,
    seed: Optional[int] = None,
    enable_thinking: bool = False,
    timeout_sec: int = 300,
    retries: int = 2,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": "local",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if top_p is not None:
        payload["top_p"] = top_p
    if min_p is not None:
        payload["min_p"] = min_p
    if repeat_penalty is not None:
        payload["repeat_penalty"] = repeat_penalty
    if seed is not None:
        payload["seed"] = seed
    data = json.dumps(payload).encode("utf-8")

    last_exc: Optional[Exception] = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception as exc:
            last_exc = exc
            time.sleep(1.0 + attempt)
    raise RuntimeError(f"chat_complete failed after {retries + 1} attempts: {last_exc}")


class ServerContext:
    def __init__(
        self,
        llama_bin: Path,
        model_path: Path,
        port: int,
        ctx_size: int,
        n_parallel: int,
        kv_type: str,
        reasoning_budget: int,
        log_path: Path,
    ) -> None:
        self.llama_bin = llama_bin
        self.model_path = model_path
        self.port = port
        self.ctx_size = ctx_size
        self.n_parallel = n_parallel
        self.kv_type = kv_type
        self.reasoning_budget = reasoning_budget
        self.log_path = log_path
        self.proc: Optional[subprocess.Popen[bytes]] = None
        self.log_fh: Optional[Any] = None
        self.base_url = f"http://127.0.0.1:{port}"

    def __enter__(self) -> "ServerContext":
        srv = self.llama_bin / "llama-server"
        if not srv.exists():
            raise FileNotFoundError(f"llama-server not found: {srv}")
        cmd = [
            str(srv),
            "-m",
            str(self.model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "-ngl",
            "99",
            "-fa",
            "on",
            "-ctk",
            self.kv_type,
            "-ctv",
            self.kv_type,
            "--jinja",
            "-np",
            str(self.n_parallel),
            "-c",
            str(self.ctx_size),
            "--reasoning-budget",
            str(self.reasoning_budget),
        ]
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_fh = self.log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, stdout=self.log_fh, stderr=subprocess.STDOUT)
        try:
            wait_for_server(self.base_url, timeout_sec=300)
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_exc: object) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if self.log_fh is not None:
            self.log_fh.close()
        time.sleep(1.5)


# ---------------------------------------------------------------------------
# Suites
# ---------------------------------------------------------------------------
def eval_gsm8k_suite(
    base_url: str,
    rows: List[Dict[str, Any]],
    workers: int,
    temperature: float,
    max_tokens: int,
    top_p: Optional[float],
    min_p: Optional[float],
    repeat_penalty: Optional[float],
    seed: Optional[int],
    enable_thinking: bool,
    suite_name: str,
) -> Dict[str, Any]:
    t0 = time.time()

    def _one(idx_row: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
        idx, row = idx_row
        q = row["question"]
        gold = extract_gsm8k_gold(row["answer"])
        msgs = [
            {
                "role": "system",
                "content": (
                    "Solve the math word problem step by step and end your final line strictly with "
                    "`Final Answer: <number>` (just the numeric value, no units)."
                ),
            },
            {"role": "user", "content": q},
        ]
        try:
            resp = chat_complete(
                base_url,
                msgs,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                min_p=min_p,
                repeat_penalty=repeat_penalty,
                seed=seed,
                enable_thinking=enable_thinking,
            )
            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            finish = choice.get("finish_reason") or ""
            usage = resp.get("usage") or {}
            comp_toks = int(usage.get("completion_tokens") or 0)
            pred = extract_gsm8k_pred(content)
            ok = (pred is not None and gold is not None and pred == gold)
            return {
                "idx": idx,
                "ok": ok,
                "gold": gold,
                "pred": pred,
                "finish_reason": finish,
                "truncated": finish == "length",
                "completion_tokens": comp_toks,
                "had_reasoning": bool(reasoning.strip()),
                "error": None,
                "tail": (content or reasoning)[-180:] if not ok else "",
            }
        except Exception as e:
            return {
                "idx": idx,
                "ok": False,
                "gold": gold,
                "pred": None,
                "finish_reason": "error",
                "truncated": False,
                "completion_tokens": 0,
                "had_reasoning": False,
                "error": f"{type(e).__name__}: {e}",
                "tail": "",
            }

    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for item in ex.map(_one, enumerate(rows)):
            results.append(item)

    wall = round(time.time() - t0, 2)
    n = len(results)
    passed = sum(1 for r in results if r["ok"])
    trunc = sum(1 for r in results if r["truncated"])
    errs = sum(1 for r in results if r["error"] is not None)
    avg_toks = round(sum(r["completion_tokens"] for r in results) / max(1, n), 1)
    ci_lo, ci_hi = wilson_ci_95(passed, n)
    print(
        f"[{suite_name}] {passed}/{n} ({passed/max(1,n):.3f}) CI95=[{ci_lo},{ci_hi}] "
        f"trunc={trunc} errs={errs} avg_tok={avg_toks} wall={wall}s",
        flush=True,
    )
    return {
        "suite": suite_name,
        "dataset": "openai/gsm8k (main/test)",
        "n": n,
        "passed": passed,
        "accuracy": round(passed / max(1, n), 4),
        "ci95": [ci_lo, ci_hi],
        "truncated_count": trunc,
        "error_count": errs,
        "avg_completion_tokens": avg_toks,
        "wall_sec": wall,
        "sampling": {
            "temperature": temperature,
            "top_p": top_p,
            "min_p": min_p,
            "repeat_penalty": repeat_penalty,
            "seed": seed,
            "max_tokens": max_tokens,
            "enable_thinking": enable_thinking,
        },
        "failure_samples": [r for r in results if not r["ok"]][:10],
    }


def eval_humaneval_suite(
    base_url: str,
    rows: List[Dict[str, Any]],
    workers: int,
    max_tokens: int,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    t0 = time.time()

    def _one(idx_row: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
        idx, row = idx_row
        task_id = row["task_id"]
        prompt = row["prompt"]
        entry = row["entry_point"]
        test_code = row["test"]
        msgs = [
            {
                "role": "system",
                "content": (
                    "Complete the given Python function accurately. Output only the complete Python code "
                    "(imports if needed plus the full function definition) inside a single ```python code block."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        try:
            resp = chat_complete(
                base_url,
                msgs,
                temperature=0.0,
                max_tokens=max_tokens,
                top_p=None,
                min_p=None,
                repeat_penalty=None,
                seed=seed,
                enable_thinking=False,
            )
            choice = (resp.get("choices") or [{}])[0]
            content = (choice.get("message") or {}).get("content") or ""
            finish = choice.get("finish_reason") or ""
            usage = resp.get("usage") or {}
            comp_toks = int(usage.get("completion_tokens") or 0)
            source = assemble_humaneval_source(prompt, content, entry, test_code)
            ok, reason = run_humaneval_test(source, timeout_sec=5.0)
            return {
                "idx": idx,
                "task_id": task_id,
                "ok": ok,
                "reason": reason,
                "finish_reason": finish,
                "truncated": finish == "length",
                "completion_tokens": comp_toks,
                "error": None,
            }
        except Exception as e:
            return {
                "idx": idx,
                "task_id": task_id,
                "ok": False,
                "reason": f"api_error: {type(e).__name__}: {e}",
                "finish_reason": "error",
                "truncated": False,
                "completion_tokens": 0,
                "error": f"{type(e).__name__}: {e}",
            }

    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for item in ex.map(_one, enumerate(rows)):
            results.append(item)

    wall = round(time.time() - t0, 2)
    n = len(results)
    passed = sum(1 for r in results if r["ok"])
    syntax_errs = sum(1 for r in results if str(r["reason"]).startswith("syntax_error"))
    timeouts = sum(1 for r in results if r["reason"] == "timeout")
    trunc = sum(1 for r in results if r["truncated"])
    errs = sum(1 for r in results if r["error"] is not None)
    avg_toks = round(sum(r["completion_tokens"] for r in results) / max(1, n), 1)
    ci_lo, ci_hi = wilson_ci_95(passed, n)
    print(
        f"[humaneval_direct] {passed}/{n} ({passed/max(1,n):.3f}) CI95=[{ci_lo},{ci_hi}] "
        f"syntax_err={syntax_errs} timeout={timeouts} trunc={trunc} avg_tok={avg_toks} wall={wall}s",
        flush=True,
    )
    return {
        "suite": "humaneval_direct",
        "dataset": "openai/openai_humaneval (test)",
        "n": n,
        "passed": passed,
        "pass_at_1": round(passed / max(1, n), 4),
        "ci95": [ci_lo, ci_hi],
        "syntax_error_count": syntax_errs,
        "timeout_count": timeouts,
        "truncated_count": trunc,
        "error_count": errs,
        "avg_completion_tokens": avg_toks,
        "wall_sec": wall,
        "sampling": {"temperature": 0.0, "seed": seed, "max_tokens": max_tokens, "enable_thinking": False},
        "failure_samples": [r for r in results if not r["ok"]][:12],
    }


def format_markdown(report: Dict[str, Any]) -> str:
    lines = [
        f"# External Benchmark Report — `{report['label']}`",
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"- **GGUF:** `{report['gguf_file']}` (`{report['gguf_gib']:.4f} GiB`, SHA-256 `{report['gguf_sha256'][:16]}...`)",
        f"- **Seed:** `{report['seed']}` | **Batch Slots (`-np`):** `{report['n_parallel']}` | **KV:** `{report['kv_type']}`",
        "",
        "| Suite | Dataset | Score | 95% Wilson CI | Truncated | Avg Comp Tok | Wall (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in report["suites"]:
        metric = s.get("accuracy", s.get("pass_at_1", 0.0))
        ci = s["ci95"]
        lines.append(
            f"| `{s['suite']}` | `{s['dataset']}` | `{s['passed']}/{s['n']}` (`{metric*100:.1f}%`) | "
            f"`[{ci[0]*100:.1f}%, {ci[1]*100:.1f}%]` | `{s['truncated_count']}` | `{s['avg_completion_tokens']}` | `{s['wall_sec']}` |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Offline Self-Test
# ---------------------------------------------------------------------------
def run_self_test() -> None:
    assert extract_gsm8k_gold("blah blah\n#### 1,234") == "1234"
    assert extract_gsm8k_gold("#### -42.0") == "-42"
    assert extract_gsm8k_pred("Steps...\nFinal Answer: $1,234") == "1234"
    assert extract_gsm8k_pred("<|channel>thought\n2+2=4<channel|>Final Answer: 4") == "4"
    assert extract_gsm8k_pred("Therefore \\boxed{72}.") == "72"
    assert extract_gsm8k_pred("<|channel>thought\nunclosed") is None

    prompt = "from typing import List\n\ndef add_one(xs: List[int]) -> List[int]:\n    \"\"\"Add 1\"\"\"\n"
    test = "def check(candidate):\n    assert candidate([1, 2]) == [2, 3]\n"
    # Full function wrapped in fence
    src1 = assemble_humaneval_source(prompt, "```python\ndef add_one(xs: List[int]) -> List[int]:\n    return [x + 1 for x in xs]\n```", "add_one", test)
    ok1, r1 = run_humaneval_test(src1)
    assert ok1, f"expected pass1, got {r1}"
    # Body-only unindented
    src2 = assemble_humaneval_source(prompt, "return [x + 1 for x in xs]", "add_one", test)
    ok2, r2 = run_humaneval_test(src2)
    assert ok2, f"expected pass2, got {r2}"
    # Failing assertion
    src3 = assemble_humaneval_source(prompt, "return xs", "add_one", test)
    ok3, _ = run_humaneval_test(src3)
    assert not ok3
    # Syntax error
    ok4, r4 = run_humaneval_test("def broken(: pass")
    assert not ok4 and r4.startswith("syntax_error")

    lo, hi = wilson_ci_95(80, 100)
    assert 0.70 < lo < 0.80 < hi < 0.90
    print(json.dumps({"self_test": "PASSED", "gsm8k_checks": 6, "humaneval_checks": 4, "wilson_ci_80_100": [lo, hi]}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description="Run deterministic GSM8K + HumanEval against llama-server.")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--model", type=Path, default=None)
    p.add_argument("--label", type=str, default="model")
    p.add_argument("--llama-bin", type=Path, default=Path("llama.cpp/build/bin"))
    p.add_argument("--port", type=int, default=8089)
    p.add_argument("--n-parallel", type=int, default=4)
    p.add_argument("--ctx-size", type=int, default=16384)
    p.add_argument("--kv-type", type=str, default="q8_0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gsm8k-n", type=int, default=100)
    p.add_argument("--humaneval-n", type=int, default=164)
    p.add_argument("--suites", type=str, default="gsm8k_direct,gsm8k_think512,humaneval_direct")
    p.add_argument("--out-json", type=Path, default=Path("results/ext_bench.json"))
    p.add_argument("--out-md", type=Path, default=Path("results/ext_bench.md"))
    p.add_argument("--server-log-dir", type=Path, default=Path("/tmp/ext_bench_logs"))
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.model is None or not args.model.exists():
        p.error("--model must point to an existing GGUF file")

    from datasets import load_dataset  # imported only during live eval

    requested = [s.strip() for s in args.suites.split(",") if s.strip()]
    gsm_rows: List[Dict[str, Any]] = []
    if any(s.startswith("gsm8k_") for s in requested):
        ds_gsm = list(load_dataset("openai/gsm8k", "main", split="test"))
        rng = random.Random(args.seed)
        k = min(args.gsm8k_n, len(ds_gsm))
        indices = sorted(rng.sample(range(len(ds_gsm)), k))
        gsm_rows = [dict(ds_gsm[i]) for i in indices]

    he_rows: List[Dict[str, Any]] = []
    if "humaneval_direct" in requested:
        ds_he = list(load_dataset("openai/openai_humaneval", split="test"))
        he_rows = [dict(r) for r in ds_he[: min(args.humaneval_n, len(ds_he))]]

    gguf_bytes = args.model.stat().st_size
    report: Dict[str, Any] = {
        "label": args.label,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gguf_file": args.model.name,
        "gguf_bytes": gguf_bytes,
        "gguf_gib": round(gguf_bytes / (1024 ** 3), 4),
        "gguf_sha256": sha256_file(args.model),
        "seed": args.seed,
        "n_parallel": args.n_parallel,
        "ctx_size": args.ctx_size,
        "kv_type": args.kv_type,
        "suites": [],
    }

    # Group Direct suites (reasoning-budget=0) into one server launch
    direct_suites = [s for s in requested if s in ("gsm8k_direct", "humaneval_direct")]
    if direct_suites:
        log_d = args.server_log_dir / f"{args.label}_direct.log"
        with ServerContext(args.llama_bin, args.model, args.port, args.ctx_size, args.n_parallel, args.kv_type, 0, log_d) as srv:
            if "gsm8k_direct" in direct_suites:
                report["suites"].append(
                    eval_gsm8k_suite(
                        srv.base_url,
                        gsm_rows,
                        workers=args.n_parallel,
                        temperature=0.0,
                        max_tokens=512,
                        top_p=None,
                        min_p=None,
                        repeat_penalty=None,
                        seed=args.seed,
                        enable_thinking=False,
                        suite_name="gsm8k_direct",
                    )
                )
            if "humaneval_direct" in direct_suites:
                report["suites"].append(
                    eval_humaneval_suite(
                        srv.base_url,
                        he_rows,
                        workers=args.n_parallel,
                        max_tokens=512,
                        seed=args.seed,
                    )
                )

    if "gsm8k_think512" in requested:
        log_t = args.server_log_dir / f"{args.label}_think512.log"
        with ServerContext(args.llama_bin, args.model, args.port, args.ctx_size, args.n_parallel, args.kv_type, 512, log_t) as srv:
            report["suites"].append(
                eval_gsm8k_suite(
                    srv.base_url,
                    gsm_rows,
                    workers=args.n_parallel,
                    temperature=0.6,
                    max_tokens=1536,
                    top_p=0.95,
                    min_p=0.01,
                    repeat_penalty=1.05,
                    seed=args.seed,
                    enable_thinking=True,
                    suite_name="gsm8k_think512",
                )
            )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.out_md.write_text(format_markdown(report), encoding="utf-8")
    print(f"[SAVED] {args.out_json} & {args.out_md}", flush=True)


if __name__ == "__main__":
    main()
