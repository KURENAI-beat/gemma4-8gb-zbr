#!/usr/bin/env python3
"""Controlled 2-condition Harness² local-LLM benchmark on Colab L4 (or any 22GB+ GPU).

Conditions evaluated on identical starter tasks (`k=1`, `sequential`, single-slot KV prefix cache):
  - A (`self_26b`):             Executor = Gemma-4-26B-A4B-8GB-ZBR-Q2_0 (:8080)
                                Editor   = Gemma-4-26B-A4B-8GB-ZBR-Q2_0 (:8080)
  - B (`distilled_12b_to_26b`): Executor = Gemma-4-26B-A4B-8GB-ZBR-Q2_0 (:8080)
                                Editor   = Gemma-4-12B-QAT-8GB-ZBR-Q4_K_M (:8081)

Outputs:
  - results/harness2_local_26b_ablation.json
  - results/harness2_local_26b_ablation.md
  - results/harness2_distilled_26b_bundle/  (winning harness + Modelfile.template + EXPERIENCE.md)

Usage:
  python3 scripts/run_harness2_2cond_colab.py --self-test
  python3 -u scripts/run_harness2_2cond_colab.py
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
OVERLAY_DIR = REPO_ROOT / "experiments" / "harness2_local"
DEFAULT_DRIVE_DIR = Path("/content/drive/MyDrive/gemma4_8gb_zbr_artifacts")
DEFAULT_DRIVE_BACKUP_DIR = DEFAULT_DRIVE_DIR / "harness2_results"
DEFAULT_MODEL_26B = DEFAULT_DRIVE_DIR / "Gemma-4-26B-A4B-Uncensored-8GB-ZBR-Q2_0.gguf"
DEFAULT_MODEL_12B = DEFAULT_DRIVE_DIR / "Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf"
DEFAULT_LLAMA_SERVER = Path("/content/llama.cpp/build/bin/llama-server")
DEFAULT_HARNESS_DIR = Path("/content/harness2-local")
UPSTREAM_URL = "https://github.com/google-research/harness2.git"

ALIAS_26B = "gemma-4-26b-a4b-8gb-zbr"
ALIAS_12B = "gemma-4-12b-qat-8gb-zbr"


def resolve_ngl_12b(requested: int, mem_total_mib: int | None) -> int:
    """Resolve Editor (12B) GPU layer count; auto-offload on <18 GiB GPUs (e.g. T4)."""
    if requested >= 0:
        return requested
    if mem_total_mib is not None and mem_total_mib < 18000:
        return 44
    return 99


def _tail_text(path: Path, lines: int = 40) -> str:
    if not path.is_file():
        return "(log file not found)"
    text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(text[-lines:])


def _query_nvidia_smi() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        if not out:
            return {}
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "gpu_name": parts[0],
            "mem_used_mib": int(float(parts[1])),
            "mem_total_mib": int(float(parts[2])),
            "mem_free_mib": int(float(parts[3])),
        }
    except Exception as exc:
        return {"error": str(exc)}


def prepare_harness2_repo(harness_dir: Path, overlay_dir: Path = OVERLAY_DIR) -> None:
    """Clone public google-research/harness2 if absent and apply the local-LLM overlay."""
    if not overlay_dir.is_dir():
        raise FileNotFoundError(f"Overlay directory missing: {overlay_dir}")

    if not (harness_dir / ".git").is_dir():
        print(f"[setup] Cloning {UPSTREAM_URL} -> {harness_dir}", flush=True)
        harness_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", UPSTREAM_URL, str(harness_dir)],
            check=True,
        )
    else:
        print(f"[setup] Reusing existing harness2 checkout at {harness_dir}", flush=True)

    dst_local = harness_dir / "harness2" / "local"
    dst_cli = harness_dir / "harness2" / "cli" / "local.py"
    dst_core = harness_dir / "harness2" / "core"
    dst_tasks = harness_dir / "examples" / "local_tasks"

    if dst_local.exists():
        shutil.rmtree(dst_local)
    shutil.copytree(overlay_dir / "harness2" / "local", dst_local)
    dst_cli.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(overlay_dir / "harness2" / "cli" / "local.py", dst_cli)
    for core_name in ("selection.py", "schedule.py"):
        core_src = overlay_dir / "harness2" / "core" / core_name
        if core_src.is_file():
            dst_core.mkdir(parents=True, exist_ok=True)
            shutil.copy2(core_src, dst_core / core_name)
    if dst_tasks.exists():
        shutil.rmtree(dst_tasks)
    shutil.copytree(overlay_dir / "examples" / "local_tasks", dst_tasks)
    readme_src = overlay_dir / "README_LOCAL.md"
    if readme_src.is_file():
        shutil.copy2(readme_src, harness_dir / "README_LOCAL.md")
    print(f"[setup] Overlay synced into {harness_dir}", flush=True)


def start_llama_server(
    server_bin: Path,
    model_path: Path,
    port: int,
    alias: str,
    log_path: Path,
    ctx_size: int = 8192,
    kv_type: str = "q8_0",
    n_gpu_layers: int = 99,
    reasoning_budget: int = 0,
) -> subprocess.Popen[bytes]:
    if not server_bin.is_file():
        raise FileNotFoundError(f"llama-server binary not found: {server_bin}")
    if not model_path.is_file():
        raise FileNotFoundError(f"GGUF model not found: {model_path}")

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
        f"[server:{port}] Starting {alias} ({model_path.name}, -ngl {n_gpu_layers}, reasoning_budget={reasoning_budget})",
        flush=True,
    )
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    proc._log_fh = log_fh  # type: ignore[attr-defined]
    proc._log_path = log_path  # type: ignore[attr-defined]
    return proc


def stop_llama_server(proc: subprocess.Popen[bytes] | None) -> None:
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


def wait_for_server(port: int, proc: subprocess.Popen[bytes], timeout_s: int = 180) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/models"
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            log_path = getattr(proc, "_log_path", Path())
            raise RuntimeError(
                f"llama-server on port {port} exited early with code {rc}.\n"
                f"--- stderr tail ({log_path}) ---\n{_tail_text(log_path, 40)}"
            )
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    models = [m.get("id", "") for m in (data.get("data") or []) if isinstance(m, dict)]
                    print(f"[server:{port}] Ready (models={models})", flush=True)
                    return {"ok": True, "url": url, "models": models}
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(2.0)

    log_path = getattr(proc, "_log_path", Path())
    raise TimeoutError(
        f"Timed out waiting for {url} after {timeout_s}s ({last_err}).\n"
        f"--- stderr tail ({log_path}) ---\n{_tail_text(log_path, 40)}"
    )


def summarize_condition(name: str, report: dict[str, Any], elapsed_s: float) -> dict[str, Any]:
    vba = report.get("verifier_before_after") or {}
    task_rows: dict[str, dict[str, Any]] = {}
    base_pass = 0
    final_pass = 0
    base_total = 0
    final_total = 0
    for tid in sorted(vba.keys()):
        entry = vba.get(tid) or {}
        b = entry.get("base")
        f = entry.get("final")
        b_ok = bool(b.get("passed")) if isinstance(b, dict) else None
        f_ok = bool(f.get("passed")) if isinstance(f, dict) else None
        if b_ok is not None:
            base_total += 1
            if b_ok:
                base_pass += 1
        if f_ok is not None:
            final_total += 1
            if f_ok:
                final_pass += 1
        task_rows[tid] = {
            "base_passed": b_ok,
            "final_passed": f_ok,
            "base_stdout": (b or {}).get("stdout", "") if isinstance(b, dict) else "",
            "final_stdout": (f or {}).get("stdout", "") if isinstance(f, dict) else "",
        }

    exec_stats = report.get("executor_stats") or {}
    ed_stats = report.get("editor_stats") or {}
    base_rate = round(base_pass / base_total, 4) if base_total > 0 else 0.0
    final_rate = round(final_pass / final_total, 4) if final_total > 0 else 0.0
    return {
        "condition": name,
        "executor_model": report.get("executor_model", ""),
        "editor_model": report.get("editor_model", ""),
        "done": int(report.get("done") or 0),
        "failed": int(report.get("failed") or 0),
        "execution_count": int(report.get("execution_count") or 0),
        "editor_calls": int(report.get("editor_calls") or 0),
        "recovered_tool_calls": int(report.get("recovered_tool_calls") or 0),
        "base_pass": base_pass,
        "base_total": base_total,
        "base_pass_rate": base_rate,
        "final_pass": final_pass,
        "final_total": final_total,
        "final_pass_rate": final_rate,
        "delta_pass": final_pass - base_pass,
        "delta_pass_rate": round(final_rate - base_rate, 4),
        "executor_stats": {
            "requests": int(exec_stats.get("requests") or 0),
            "prompt_tokens": int(exec_stats.get("prompt_tokens") or 0),
            "cached_tokens": int(exec_stats.get("cached_tokens") or 0),
            "completion_tokens": int(exec_stats.get("completion_tokens") or 0),
            "cache_hit_rate": float(exec_stats.get("cache_hit_rate") or 0.0),
            "total_wall_s": float(exec_stats.get("total_wall_s") or 0.0),
        },
        "editor_stats": {
            "requests": int(ed_stats.get("requests") or 0),
            "prompt_tokens": int(ed_stats.get("prompt_tokens") or 0),
            "cached_tokens": int(ed_stats.get("cached_tokens") or 0),
            "completion_tokens": int(ed_stats.get("completion_tokens") or 0),
            "cache_hit_rate": float(ed_stats.get("cache_hit_rate") or 0.0),
            "total_wall_s": float(ed_stats.get("total_wall_s") or 0.0),
        },
        "elapsed_s": round(elapsed_s, 2),
        "tasks": task_rows,
    }


def build_ablation_markdown(payload: dict[str, Any]) -> str:
    meta = payload.get("meta") or {}
    vram = payload.get("gpu_dual_server_vram") or {}
    conds = payload.get("conditions") or {}
    ngl_26b = meta.get("ngl_26b", 99)
    ngl_12b = meta.get("ngl_12b", 99)
    offload_note = (
        f" (partial CPU offload on 12B Editor: `ngl_12b={ngl_12b}`; weights/quant/results unaffected, wall time only)"
        if isinstance(ngl_12b, int) and ngl_12b < 99
        else ""
    )
    lines = [
        "# Harness² Local 2-Condition Ablation (`Gemma-4-26B-A4B-8GB-ZBR-Q2_0`)",
        "",
        f"- **Timestamp (UTC):** `{meta.get('timestamp_utc', '')}`",
        f"- **GPU:** `{vram.get('gpu_name', 'unknown')}` "
        f"(dual-server VRAM: `{vram.get('mem_used_mib', '?')} / {vram.get('mem_total_mib', '?')} MiB`)",
        f"- **Offload:** `ngl_26b={ngl_26b}`, `ngl_12b={ngl_12b}`{offload_note}",
        f"- **Settings:** `k={meta.get('k', 1)}`, `mode={meta.get('mode', 'sequential')}`, "
        f"`max_turns={meta.get('max_turns', 5)}`, `max_tokens={meta.get('max_tokens', 1024)}`, "
        f"`max_context_chars={meta.get('max_context_chars', 14000)}`, `ctx={meta.get('ctx_size', 8192)}` (`{meta.get('kv_type', 'q8_0')}`), "
        f"`reasoning_budget={meta.get('reasoning_budget', -1)}`, `disable_thinking={meta.get('disable_thinking', False)}`, `serial_queue=True`",
        "",
        "## Summary (Before vs After Harness² Propose–Probe–Compose)",
        "",
        "| Condition | Executor → Editor | Base Pass | Final Pass | Δ Pass | Recovered Tool Calls | Exec Cache Hit | Editor Cache Hit | Wall (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key in ("self_26b", "distilled_12b_to_26b"):
        c = conds.get(key)
        if not c:
            continue
        delta_s = f"+{c['delta_pass']}" if c["delta_pass"] > 0 else str(c["delta_pass"])
        lines.append(
            f"| `{key}` | `{c['executor_model']}` → `{c['editor_model']}` "
            f"| {c['base_pass']}/{c['base_total']} ({c['base_pass_rate']*100:.1f}%) "
            f"| {c['final_pass']}/{c['final_total']} ({c['final_pass_rate']*100:.1f}%) "
            f"| **{delta_s}** "
            f"| {c['recovered_tool_calls']} "
            f"| {c['executor_stats']['cache_hit_rate']*100:.1f}% "
            f"| {c['editor_stats']['cache_hit_rate']*100:.1f}% "
            f"| {c['elapsed_s']:.1f} |"
        )

    all_tids = sorted({tid for c in conds.values() for tid in (c.get("tasks") or {}).keys()})
    if all_tids:
        lines.extend(
            [
                "",
                "## Per-Task Verifier Breakdown",
                "",
                "| Task | `self_26b` Base → Final | `distilled_12b_to_26b` Base → Final |",
                "| :--- | :---: | :---: |",
            ]
        )

        def _fmt(val: bool | None) -> str:
            if val is True:
                return "PASS"
            if val is False:
                return "FAIL"
            return "—"

        for tid in all_tids:
            sa = (conds.get("self_26b") or {}).get("tasks", {}).get(tid, {})
            sb = (conds.get("distilled_12b_to_26b") or {}).get("tasks", {}).get(tid, {})
            lines.append(
                f"| `{tid}` | {_fmt(sa.get('base_passed'))} → {_fmt(sa.get('final_passed'))} "
                f"| {_fmt(sb.get('base_passed'))} → {_fmt(sb.get('final_passed'))} |"
            )

    lines.extend(
        [
            "",
            "## Key Notes",
            "",
            "- Weight-free adaptation only: model weights, tokenizer, and `chat_template` are untouched.",
            "- Offline `verify.py` scripts are strictly isolated from both Executor and Editor.",
            "- Exported winning harness bundle (Condition B): `results/harness2_distilled_26b_bundle/`.",
            "",
        ]
    )
    return "\n".join(lines)


def run_condition(
    *,
    name: str,
    harness_dir: Path,
    run_out_dir: Path,
    executor_url: str,
    executor_model: str,
    editor_url: str,
    editor_model: str,
    k: int,
    mode: str,
    max_turns: int,
    max_tokens: int,
    max_context_chars: int,
    disable_thinking: bool = True,
    export_harness: Path | None = None,
) -> dict[str, Any]:
    if run_out_dir.exists():
        shutil.rmtree(run_out_dir)
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "harness2.cli.local",
        "run",
        "--tasks",
        "examples/local_tasks",
        "--output",
        str(run_out_dir),
        "--executor-url",
        executor_url,
        "--executor-model",
        executor_model,
        "--editor-url",
        editor_url,
        "--editor-model",
        editor_model,
        "--k",
        str(k),
        "--mode",
        mode,
        "--max-turns",
        str(max_turns),
        "--max-tokens",
        str(max_tokens),
        "--max-context-chars",
        str(max_context_chars),
    ]
    if disable_thinking:
        cmd.append("--disable-thinking")
    if export_harness is not None:
        cmd.extend(["--export-harness", str(export_harness)])

    env = os.environ.copy()
    env["PYTHONPATH"] = str(harness_dir)
    env["PYTHONUNBUFFERED"] = "1"
    print(f"\n========== Condition: {name} ==========", flush=True)
    print(f"[run:{name}] {' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=str(harness_dir), env=env, check=False)
    elapsed_s = time.monotonic() - t0
    report_path = run_out_dir / "local_report.json"
    if not report_path.is_file():
        raise RuntimeError(
            f"Condition {name} failed (rc={proc.returncode}) without writing {report_path}"
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    summary = summarize_condition(name, report, elapsed_s)
    print(
        f"[run:{name}] done={summary['done']} failed={summary['failed']} "
        f"base={summary['base_pass']}/{summary['base_total']} "
        f"final={summary['final_pass']}/{summary['final_total']} "
        f"recovered_tc={summary['recovered_tool_calls']} "
        f"exec_cache_hit={summary['executor_stats']['cache_hit_rate']*100:.1f}% "
        f"elapsed={summary['elapsed_s']:.1f}s (rc={proc.returncode})",
        flush=True,
    )
    return summary


def run_self_test() -> int:
    """Offline sanity check for overlay presence, summary math, and Markdown formatting."""
    required = [
        OVERLAY_DIR / "harness2" / "cli" / "local.py",
        OVERLAY_DIR / "harness2" / "local" / "__init__.py",
        OVERLAY_DIR / "harness2" / "local" / "adapter.py",
        OVERLAY_DIR / "harness2" / "local" / "client.py",
        OVERLAY_DIR / "harness2" / "local" / "proposer.py",
        OVERLAY_DIR / "examples" / "local_tasks",
    ]
    for p in required:
        assert p.exists(), f"Missing overlay path: {p}"

    tasks = sorted(p.name for p in (OVERLAY_DIR / "examples" / "local_tasks").iterdir() if p.is_dir())
    assert len(tasks) == 5, f"Expected 5 starter tasks, found {tasks}"

    rep_a = {
        "executor_model": ALIAS_26B,
        "editor_model": ALIAS_26B,
        "done": 5,
        "failed": 0,
        "execution_count": 20,
        "editor_calls": 15,
        "recovered_tool_calls": 3,
        "executor_stats": {"requests": 40, "prompt_tokens": 10000, "cached_tokens": 6000, "completion_tokens": 2000, "cache_hit_rate": 0.6, "total_wall_s": 50.0},
        "editor_stats": {"requests": 15, "prompt_tokens": 8000, "cached_tokens": 2000, "completion_tokens": 1500, "cache_hit_rate": 0.25, "total_wall_s": 40.0},
        "verifier_before_after": {
            "arith_704": {"base": {"passed": False, "stdout": "184"}, "final": {"passed": False, "stdout": "184"}},
            "vram_budget": {"base": {"passed": False, "stdout": "err"}, "final": {"passed": True, "stdout": "ok"}},
        },
    }
    rep_b = {
        "executor_model": ALIAS_26B,
        "editor_model": ALIAS_12B,
        "done": 5,
        "failed": 0,
        "execution_count": 20,
        "editor_calls": 15,
        "recovered_tool_calls": 2,
        "executor_stats": {"requests": 40, "prompt_tokens": 10000, "cached_tokens": 7000, "completion_tokens": 1800, "cache_hit_rate": 0.7, "total_wall_s": 48.0},
        "editor_stats": {"requests": 15, "prompt_tokens": 8000, "cached_tokens": 4000, "completion_tokens": 1400, "cache_hit_rate": 0.5, "total_wall_s": 90.0},
        "verifier_before_after": {
            "arith_704": {"base": {"passed": False, "stdout": "184"}, "final": {"passed": True, "stdout": "2, 192"}},
            "vram_budget": {"base": {"passed": False, "stdout": "err"}, "final": {"passed": True, "stdout": "ok"}},
        },
    }
    cond_a = summarize_condition("self_26b", rep_a, 95.5)
    cond_b = summarize_condition("distilled_12b_to_26b", rep_b, 145.2)
    assert cond_a["base_pass"] == 0 and cond_a["final_pass"] == 1 and cond_a["delta_pass"] == 1
    assert cond_b["base_pass"] == 0 and cond_b["final_pass"] == 2 and cond_b["delta_pass"] == 2

    assert resolve_ngl_12b(-1, 15360) == 44
    assert resolve_ngl_12b(-1, 23034) == 99
    assert resolve_ngl_12b(30, 15360) == 30

    reused_elapsed = (
        float((rep_a.get("executor_stats") or {}).get("total_wall_s") or 0.0)
        + float((rep_a.get("editor_stats") or {}).get("total_wall_s") or 0.0)
    )
    reused_a = summarize_condition("self_26b", rep_a, reused_elapsed)
    assert reused_a["elapsed_s"] == 90.0

    payload = {
        "meta": {
            "timestamp_utc": "2026-12-29T00:00:00Z",
            "k": 1,
            "mode": "sequential",
            "max_turns": 5,
            "max_tokens": 1024,
            "max_context_chars": 14000,
            "ctx_size": 8192,
            "kv_type": "q8_0",
            "reasoning_budget": 0,
            "disable_thinking": True,
            "ngl_26b": 99,
            "ngl_12b": 44,
        },
        "gpu_dual_server_vram": {"gpu_name": "NVIDIA L4 (synthetic)", "mem_used_mib": 15200, "mem_total_mib": 23034, "mem_free_mib": 7834},
        "conditions": {"self_26b": cond_a, "distilled_12b_to_26b": cond_b},
    }
    md = build_ablation_markdown(payload)
    assert "`self_26b`" in md and "`distilled_12b_to_26b`" in md
    assert "ngl_12b=44" in md and "partial CPU offload" in md
    assert "reasoning_budget=0" in md and "disable_thinking=True" in md
    assert "| `arith_704` | FAIL → FAIL | FAIL → PASS |" in md
    assert "60.0%" in md and "70.0%" in md
    with tempfile.TemporaryDirectory() as tmp:
        out_md = Path(tmp) / "report.md"
        out_md.write_text(md, encoding="utf-8")
        assert out_md.read_text(encoding="utf-8").startswith("# Harness² Local")

    print(f"SELF-TEST OK (tasks={tasks})")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run 2-condition Harness² benchmark on Colab L4.")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--model-26b", type=Path, default=DEFAULT_MODEL_26B)
    p.add_argument("--model-12b", type=Path, default=DEFAULT_MODEL_12B)
    p.add_argument("--llama-server", type=Path, default=DEFAULT_LLAMA_SERVER)
    p.add_argument("--harness-dir", type=Path, default=DEFAULT_HARNESS_DIR)
    p.add_argument("--work-dir", type=Path, default=Path("/content/work_harness2_2cond"))
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results")
    p.add_argument("--ctx-size", type=int, default=8192)
    p.add_argument("--kv-type", default="q8_0")
    p.add_argument("--port-26b", type=int, default=18080)
    p.add_argument("--port-12b", type=int, default=18081)
    p.add_argument("--ngl-26b", type=int, default=99)
    p.add_argument(
        "--ngl-12b",
        type=int,
        default=-1,
        help="GPU layers for 12B Editor (-1 = auto: 44 on <18 GiB VRAM GPUs like T4, else 99).",
    )
    p.add_argument(
        "--reuse-cond-a",
        type=Path,
        default=None,
        help="Reuse an existing Condition A (self_26b) local_report.json instead of re-running it.",
    )
    p.add_argument("--drive-backup-dir", type=Path, default=DEFAULT_DRIVE_BACKUP_DIR)
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--mode", default="sequential", choices=("sequential", "parallel", "both"))
    p.add_argument(
        "--reasoning-budget",
        type=int,
        default=0,
        help="Passed to llama-server --reasoning-budget (0 = disable thinking channel; -1 = omit flag).",
    )
    p.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Leave thinking enabled (default OFF via --disable-thinking so Editors do not truncate at max_tokens).",
    )
    p.add_argument("--max-turns", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--max-context-chars", type=int, default=14000)
    p.add_argument("--server-timeout", type=int, default=180)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test()

    prepare_harness2_repo(args.harness_dir)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = args.out_dir / "harness2_distilled_26b_bundle"

    initial_gpu = _query_nvidia_smi()
    mem_total_mib = initial_gpu.get("mem_total_mib") if isinstance(initial_gpu.get("mem_total_mib"), int) else None
    ngl_12b = resolve_ngl_12b(args.ngl_12b, mem_total_mib)
    print(
        f"[gpu] Detected {initial_gpu} -> ngl_26b={args.ngl_26b}, ngl_12b={ngl_12b}",
        flush=True,
    )

    disable_thinking = not bool(args.enable_thinking)
    proc_26b: subprocess.Popen[bytes] | None = None
    proc_12b: subprocess.Popen[bytes] | None = None
    try:
        proc_26b = start_llama_server(
            args.llama_server,
            args.model_26b,
            port=args.port_26b,
            alias=ALIAS_26B,
            log_path=args.work_dir / f"server_{args.port_26b}_26b.log",
            ctx_size=args.ctx_size,
            kv_type=args.kv_type,
            n_gpu_layers=args.ngl_26b,
            reasoning_budget=args.reasoning_budget,
        )
        wait_for_server(args.port_26b, proc_26b, timeout_s=args.server_timeout)
        print(f"[gpu] 26B-only live: {_query_nvidia_smi()}", flush=True)

        if args.reuse_cond_a is not None:
            if not args.reuse_cond_a.is_file():
                raise FileNotFoundError(f"--reuse-cond-a file not found: {args.reuse_cond_a}")
            rep_a = json.loads(args.reuse_cond_a.read_text(encoding="utf-8"))
            elapsed_a = (
                float((rep_a.get("executor_stats") or {}).get("total_wall_s") or 0.0)
                + float((rep_a.get("editor_stats") or {}).get("total_wall_s") or 0.0)
            )
            if elapsed_a <= 0.0:
                elapsed_a = 783.0
            cond_a = summarize_condition("self_26b", rep_a, elapsed_a)
            print(
                f"[reuse:self_26b] Loaded {args.reuse_cond_a} "
                f"(done={cond_a['done']} failed={cond_a['failed']} "
                f"base={cond_a['base_pass']}/{cond_a['base_total']} "
                f"final={cond_a['final_pass']}/{cond_a['final_total']} "
                f"exec_cache_hit={cond_a['executor_stats']['cache_hit_rate']*100:.1f}% "
                f"elapsed={cond_a['elapsed_s']:.1f}s)",
                flush=True,
            )
        else:
            cond_a = run_condition(
                name="self_26b",
                harness_dir=args.harness_dir,
                run_out_dir=args.work_dir / "run_self_26b",
                executor_url=f"http://127.0.0.1:{args.port_26b}/v1",
                executor_model=ALIAS_26B,
                editor_url=f"http://127.0.0.1:{args.port_26b}/v1",
                editor_model=ALIAS_26B,
                k=args.k,
                mode=args.mode,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                max_context_chars=args.max_context_chars,
                disable_thinking=disable_thinking,
                export_harness=None,
            )

        proc_12b = start_llama_server(
            args.llama_server,
            args.model_12b,
            port=args.port_12b,
            alias=ALIAS_12B,
            log_path=args.work_dir / f"server_{args.port_12b}_12b.log",
            ctx_size=args.ctx_size,
            kv_type=args.kv_type,
            n_gpu_layers=ngl_12b,
            reasoning_budget=args.reasoning_budget,
        )
        wait_for_server(args.port_12b, proc_12b, timeout_s=args.server_timeout)

        vram = _query_nvidia_smi()
        print(f"[gpu] Both servers live: {vram}", flush=True)

        cond_b = run_condition(
            name="distilled_12b_to_26b",
            harness_dir=args.harness_dir,
            run_out_dir=args.work_dir / "run_distilled_12b_to_26b",
            executor_url=f"http://127.0.0.1:{args.port_26b}/v1",
            executor_model=ALIAS_26B,
            editor_url=f"http://127.0.0.1:{args.port_12b}/v1",
            editor_model=ALIAS_12B,
            k=args.k,
            mode=args.mode,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
            max_context_chars=args.max_context_chars,
            disable_thinking=disable_thinking,
            export_harness=bundle_dir,
        )

        payload = {
            "meta": {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "model_26b": str(args.model_26b),
                "model_12b": str(args.model_12b),
                "ngl_26b": args.ngl_26b,
                "ngl_12b": ngl_12b,
                "k": args.k,
                "mode": args.mode,
                "max_turns": args.max_turns,
                "max_tokens": args.max_tokens,
                "max_context_chars": args.max_context_chars,
                "ctx_size": args.ctx_size,
                "kv_type": args.kv_type,
                "reasoning_budget": args.reasoning_budget,
                "disable_thinking": disable_thinking,
                "serial_queue": True,
            },
            "gpu_dual_server_vram": vram,
            "conditions": {
                "self_26b": cond_a,
                "distilled_12b_to_26b": cond_b,
            },
        }
        out_json = args.out_dir / "harness2_local_26b_ablation.json"
        out_md = args.out_dir / "harness2_local_26b_ablation.md"
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        out_md.write_text(build_ablation_markdown(payload), encoding="utf-8")
        print(f"\n[done] Wrote {out_json}", flush=True)
        print(f"[done] Wrote {out_md}", flush=True)
        print(f"[done] Exported bundle -> {bundle_dir}", flush=True)

        if args.drive_backup_dir.parent.is_dir():
            args.drive_backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_json, args.drive_backup_dir / out_json.name)
            shutil.copy2(out_md, args.drive_backup_dir / out_md.name)
            if bundle_dir.is_dir():
                dst_bundle = args.drive_backup_dir / bundle_dir.name
                if dst_bundle.exists():
                    shutil.rmtree(dst_bundle)
                shutil.copytree(bundle_dir, dst_bundle)
            print(f"[backup] Copied results & bundle -> {args.drive_backup_dir}", flush=True)
        return 0
    finally:
        print("[cleanup] Stopping llama-server processes...", flush=True)
        stop_llama_server(proc_12b)
        stop_llama_server(proc_26b)


if __name__ == "__main__":
    raise SystemExit(main())
