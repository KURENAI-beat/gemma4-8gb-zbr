# Copyright 2026 harness2-local contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""8GB Single-GPU Leak-Proof Harness² Benchmark Runner (10+40 Pilot -> Locked 100 Final).

Designed directly around real 8GB GPU constraints (e.g., RTX 4060 Laptop 8,188 MiB):
  1. Single-GPU VRAM Compliance (`<= 7.8 GiB`):
     - Default `single_8gb_unified_server` mode runs ONE `llama-server` (`-ub 64 -fa on -np 1`)
       for both Executor and Editor/Selector (zero second server, ~7.55 GiB peak).
     - Optional `single_8gb_sequential_swap` mode (`--swap-editor-gguf`) stops Executor before
       starting Editor and swaps back afterward so two models never coexist in VRAM.
     - Continuous `DualVRAMMonitor` records both GPU-wide (`memory.used`) and
       compute-process (`query-compute-apps`) peak MiB across every phase.
  2. Strict Two-Stage Official MBPP Split Isolation:
     - Stage 1 (`pilot_10_40`): Evolve on 10 official `train` tasks (601..974),
       then compare conditions on 40 unseen official `validation` tasks (511..600).
     - Stage 2 (`final_100`, requires `--unlock-final-test`): Evaluate the frozen
       configuration on 100 untouched official `test` tasks (11..510).
  3. Fair Controlled Conditions on Unseen Tasks (100% blind to `verify.py`):
     - `base`:            Standard 1-episode agent (default system prompt).
     - `simple_retry`:    Matched-compute 2-episode self-review retry WITHOUT
                          evolved harness (rules out "just spent more tokens").
     - `harness2_frozen`: 1-episode agent using ONLY the offline-distilled domain
                          harness from `train` (exact same 1x episode budget as `base`!).
     - `harness2_full`:   Full unsupervised test-time Harness² (`Propose-Probe-Select`
                          seeded with `train` experience library, blind to `verify.py`).
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from ..core import tree as harness_tree
from ..core.proposer import Proposer, Reply
from ..core.schedule import mode_token, run_domain
from ..core.spec import ChannelSpec
from ..substrate.opencode import OPENCODE_SURFACE
from .adapter import (
    DEFAULT_SYSTEM_PROMPT,
    LocalTask,
    LocalTaskAdapter,
    evaluate_with_local_verifier,
    load_local_tasks,
)
from .client import OpenAICompatibleClient, OpenAICompatibleConfig
from .mbpp import load_hf_mbpp_rows, materialize_mbpp_rows
from .proposer import OpenAICompatibleProposer, apply_harness_edits


# ---------------------------------------------------------------------------
# Statistics (Wilson 95% CI & Exact Two-Sided McNemar Paired Test)
# ---------------------------------------------------------------------------
def wilson_ci_95(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4))


def exact_mcnemar_pvalue(rescued_b_to_h: int, regressed_h_to_b: int) -> float:
    """Exact two-sided binomial p-value on discordant pairs `(b, c)`."""
    b = int(rescued_b_to_h)
    c = int(regressed_h_to_b)
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(m, i) for i in range(0, k + 1)) / (2.0**m)
    return round(min(1.0, 2.0 * tail), 6)


# ---------------------------------------------------------------------------
# Dual GPU-wide + Process-only VRAM Monitor
# ---------------------------------------------------------------------------
class DualVRAMMonitor:
    """Polls `nvidia-smi` GPU-wide `memory.used` and compute-process `used_memory`."""

    def __init__(self, gpu_index: int = 0, interval_sec: float = 0.1) -> None:
        self.gpu_index = gpu_index
        self.interval_sec = interval_sec
        self.peak_gpu_mib: float = 0.0
        self.peak_process_mib: float = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll_once(self) -> None:
        try:
            raw = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    str(self.gpu_index),
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).strip()
            for ln in raw.splitlines():
                ln = ln.strip()
                if ln and ln != "[N/A]":
                    val = float(ln)
                    if val > self.peak_gpu_mib:
                        self.peak_gpu_mib = val
                    break
        except Exception:
            pass

        try:
            raw_apps = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    str(self.gpu_index),
                    "--query-compute-apps=used_memory",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).strip()
            s = 0.0
            for ln in raw_apps.splitlines():
                ln = ln.strip()
                if ln and ln != "[N/A]":
                    try:
                        s += float(ln)
                    except ValueError:
                        pass
            if s > self.peak_process_mib:
                self.peak_process_mib = s
        except Exception:
            pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._poll_once()
            self._stop.wait(self.interval_sec)

    def __enter__(self) -> "DualVRAMMonitor":
        self._stop.clear()
        self._poll_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._poll_once()


# ---------------------------------------------------------------------------
# Managed Single-GPU llama-server (with optional sequential Editor swap)
# ---------------------------------------------------------------------------
@dataclass
class ManagedServerSpec:
    server_bin: Path
    gguf_path: Path
    port: int = 8080
    ctx_size: int = 16384
    kv_type: str = "q8_0"
    ubatch: int = 64
    n_gpu_layers: int = 99
    reasoning_budget: int = -1
    alias: str = "local-8gb"


class SingleGPUServerController:
    """Guarantees at most ONE `llama-server` process holds GPU VRAM at any moment."""

    def __init__(self, log_dir: Path) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_fh: Any = None
        self._active_gguf: Path | None = None
        self._active_port: int | None = None
        self.swap_count: int = 0

    def stop(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        self._proc.wait(timeout=5)
            finally:
                if self._log_fh is not None:
                    try:
                        self._log_fh.close()
                    except Exception:
                        pass
                self._proc = None
                self._log_fh = None
                self._active_gguf = None
                self._active_port = None
                time.sleep(1.5)

    def ensure_running(self, spec: ManagedServerSpec) -> str:
        gguf_res = spec.gguf_path.resolve()
        if (
            self._proc is not None
            and self._proc.poll() is None
            and self._active_gguf == gguf_res
            and self._active_port == spec.port
        ):
            return f"http://127.0.0.1:{spec.port}/v1"

        if self._proc is not None:
            self.swap_count += 1
        self.stop()

        log_path = self.log_dir / f"server_{spec.alias}_{int(time.time())}.log"
        self._log_fh = log_path.open("wb")
        cmd = [
            str(spec.server_bin),
            "-m",
            str(gguf_res),
            "-ngl",
            str(spec.n_gpu_layers),
            "--flash-attn",
            "on",
            "-c",
            str(spec.ctx_size),
            "-ctk",
            spec.kv_type,
            "-ctv",
            spec.kv_type,
            "-ub",
            str(spec.ubatch),
            "--jinja",
            "-np",
            "1",
            "--host",
            "127.0.0.1",
            "--port",
            str(spec.port),
            "--alias",
            spec.alias,
        ]
        if spec.reasoning_budget >= 0:
            cmd.extend(["--reasoning-budget", str(spec.reasoning_budget)])
        self._proc = subprocess.Popen(cmd, stdout=self._log_fh, stderr=subprocess.STDOUT)
        self._active_gguf = gguf_res
        self._active_port = spec.port

        url = f"http://127.0.0.1:{spec.port}/v1/models"
        deadline = time.monotonic() + 240
        last_err = ""
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                raise RuntimeError(f"llama-server exited early (rc={self._proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(url, timeout=5) as resp:
                    if resp.status == 200:
                        return f"http://127.0.0.1:{spec.port}/v1"
            except Exception as exc:
                last_err = str(exc)
            time.sleep(1.5)
        self.stop()
        raise TimeoutError(f"Timed out waiting for llama-server on port {spec.port}: {last_err}")


class SwappingProposer(Proposer):
    """Wraps `OpenAICompatibleProposer` to sequentially swap models on an 8GB GPU if configured."""

    def __init__(
        self,
        inner: OpenAICompatibleProposer,
        before_editor_cb: Callable[[], None] | None = None,
        after_editor_cb: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(spec=inner.spec, audit_dir=inner.audit_dir, attempts=2, project="", region="")
        self._inner = inner
        self._before = before_editor_cb
        self._after = after_editor_cb

    def call(self, mission: str, context_dir: Path | str, label: str, **kwargs) -> Reply:
        if self._before is not None:
            self._before()
        try:
            rep = self._inner.call(mission, context_dir, label, **kwargs)
            self._calls.append(rep)
            return rep
        finally:
            if self._after is not None:
                self._after()


# ---------------------------------------------------------------------------
# Offline Domain Harness Synthesis from `train` Split (NO dev/test access!)
# ---------------------------------------------------------------------------
def distill_domain_harness_from_train(
    train_adapter: LocalTaskAdapter,
    train_scores: dict[str, dict[str, Any]],
    lib_root: Path,
    editor_client: OpenAICompatibleClient,
    out_harness_dir: Path,
    before_editor_cb: Callable[[], None] | None = None,
    after_editor_cb: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Synthesize ONE clean, task-agnostic domain harness from `train` trajectories & EXPERIENCE.md."""
    surface = OPENCODE_SURFACE
    base_tree = harness_tree.read_tree(surface, train_adapter.base_harness())

    exp_texts: list[str] = []
    for ep in sorted(lib_root.rglob("EXPERIENCE.md")):
        txt = ep.read_text(encoding="utf-8", errors="replace").strip()
        if txt:
            exp_texts.append(txt[:4000])

    train_digest_lines: list[str] = []
    for tid, rec in sorted(train_scores.items()):
        b_ok = bool((rec.get("base") or {}).get("passed"))
        f_ok = bool((rec.get("final") or {}).get("passed"))
        b_err = str((rec.get("base") or {}).get("stderr") or "")[:200]
        train_digest_lines.append(f"- {tid}: base={'PASS' if b_ok else 'FAIL'} -> final={'PASS' if f_ok else 'FAIL'} ({b_err})")

    adopted_snippets: list[str] = []
    for hp in sorted(lib_root.rglob("harnesses/*/harness")):
        if not hp.is_dir():
            continue
        for rel in ("guardrails.md", "tool_descriptions/tool_guidance.md", "systemprompt.md"):
            fp = hp / rel
            if fp.is_file():
                body = fp.read_text(encoding="utf-8", errors="replace").strip()
                if body and body != DEFAULT_SYSTEM_PROMPT.strip():
                    adopted_snippets.append(f"### {hp.parent.name}/{rel}\n{body[:1200]}")

    prompt = (
        "Synthesize ONE general, reusable, task-agnostic Python engineering harness from the 10 training tasks below.\n"
        "STRICT RULES:\n"
        "1. Do NOT include any task-specific function names or hard-coded answers from training tasks.\n"
        "2. Focus on universal coding & self-testing discipline using `write_file`, `run_python`, and `finish`:\n"
        "   - Read `solution.py` stub first to preserve exact function name & parameter order.\n"
        "   - Write clean Python code to `solution.py`.\n"
        "   - ALWAYS run an inline `run_python` test suite covering normal cases, empty/singleton inputs, "
        "negative/zero numbers, duplicate elements, boundary indices, and exact return types (`list` vs `tuple` vs `set`).\n"
        "   - If any test fails, fix `solution.py` and re-run `run_python` before calling `finish`.\n"
        "3. Emit `<file path=\"guardrails.md\">...</file>` and `<file path=\"tool_descriptions/tool_guidance.md\">...</file>` "
        "(and optionally `<file path=\"systemprompt.md\">...</file>`).\n\n"
        f"## Training Outcomes\n" + "\n".join(train_digest_lines) + "\n\n"
        f"## Distilled Experience\n" + ("\n\n".join(exp_texts)[:5000] or "(none)") + "\n\n"
        f"## Candidate Harness Snippets\n" + ("\n\n".join(adopted_snippets[:6]) or "(none)")
    )

    out_harness_dir.mkdir(parents=True, exist_ok=True)
    harness_tree.write_tree(surface, base_tree, out_harness_dir, stubs=False)

    if before_editor_cb is not None:
        before_editor_cb()
    try:
        resp = editor_client.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "You are a Harness² meta-editor distilling a clean, task-agnostic domain harness. "
                        "Respond with `<file path=\"...\">...</file>` blocks and `<notes>...</notes>`."
                    ),
                },
                {"role": "user", "content": prompt},
            ]
        )
    finally:
        if after_editor_cb is not None:
            after_editor_cb()

    applied = apply_harness_edits(out_harness_dir, resp.content)
    if not applied:
        adopted_dirs = sorted(lib_root.rglob("harnesses/*/harness"), key=lambda p: p.stat().st_mtime, reverse=True)
        if adopted_dirs:
            shutil.rmtree(out_harness_dir)
            shutil.copytree(adopted_dirs[0], out_harness_dir)
            applied = ["FALLBACK_LATEST_ADOPTED_HARNESS"]

    return {
        "applied_edits": applied,
        "editor_prompt_tokens": resp.prompt_tokens,
        "editor_completion_tokens": resp.completion_tokens,
        "raw_reply_preview": resp.content[:800],
    }


# ---------------------------------------------------------------------------
# Unseen Condition Evaluators (100% blind to verify.py during execution!)
# ---------------------------------------------------------------------------
def _read_run_metrics(run_dir: Path) -> dict[str, Any]:
    mp = run_dir / "metrics.json"
    if mp.is_file():
        return json.loads(mp.read_text(encoding="utf-8"))
    return {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "wall_s": 0.0}


def evaluate_single_pass_condition(
    condition_name: str,
    tasks: Sequence[LocalTask],
    exec_client: OpenAICompatibleClient,
    work_root: Path,
    *,
    harness_dir: Path | None,
    max_turns: int,
) -> dict[str, Any]:
    """Run 1 episode per unseen task (`base` when `harness_dir=None`, `harness2_frozen` when set)."""
    cond_dir = work_root / f"eval_{condition_name}"
    adapter = LocalTaskAdapter(
        cond_dir,
        list(tasks),
        exec_client,
        max_turns=max_turns,
        seed_harness_dir=harness_dir,
    )
    t0 = time.monotonic()
    per_task: dict[str, dict[str, Any]] = {}
    prompt_tok = cached_tok = comp_tok = 0

    with DualVRAMMonitor() as vmon:
        for t in tasks:
            rd = adapter.execute(t.task_id, adapter.base_harness(), f"{condition_name}/{t.task_id}/pass1")
            m = _read_run_metrics(rd)
            prompt_tok += int(m.get("prompt_tokens") or 0)
            cached_tok += int(m.get("cached_tokens") or 0)
            comp_tok += int(m.get("completion_tokens") or 0)
            ver = evaluate_with_local_verifier(t, rd) or {"passed": False}
            per_task[t.task_id] = {
                "passed": bool(ver.get("passed")),
                "wall_s": float(m.get("wall_s") or 0.0),
                "prompt_tokens": int(m.get("prompt_tokens") or 0),
                "completion_tokens": int(m.get("completion_tokens") or 0),
                "verifier_stderr": ver.get("stderr", ""),
            }

    wall_s = round(time.monotonic() - t0, 2)
    n = len(tasks)
    passed = sum(1 for r in per_task.values() if r["passed"])
    return {
        "condition": condition_name,
        "n": n,
        "passed": passed,
        "accuracy": round(passed / max(1, n), 4),
        "ci95": list(wilson_ci_95(passed, n)),
        "wall_s": wall_s,
        "avg_wall_s": round(wall_s / max(1, n), 2),
        "prompt_tokens": prompt_tok,
        "cached_tokens": cached_tok,
        "completion_tokens": comp_tok,
        "total_tokens": prompt_tok + comp_tok,
        "peak_gpu_vram_mib": round(vmon.peak_gpu_mib, 1),
        "peak_process_vram_mib": round(vmon.peak_process_mib, 1),
        "per_task": per_task,
    }


def evaluate_simple_retry_condition(
    tasks: Sequence[LocalTask],
    exec_client: OpenAICompatibleClient,
    work_root: Path,
    *,
    max_turns: int,
) -> dict[str, Any]:
    """Matched-compute 2-episode self-review baseline WITHOUT evolved harness (blind to verify.py)."""
    cond_dir = work_root / "eval_simple_retry"
    adapter = LocalTaskAdapter(cond_dir, list(tasks), exec_client, max_turns=max_turns)
    t0 = time.monotonic()
    per_task: dict[str, dict[str, Any]] = {}
    prompt_tok = cached_tok = comp_tok = 0

    with DualVRAMMonitor() as vmon:
        for t in tasks:
            rd1 = adapter.execute(t.task_id, adapter.base_harness(), f"simple_retry/{t.task_id}/pass1")
            m1 = _read_run_metrics(rd1)

            pass2_files = cond_dir / "retry_inputs" / t.task_id
            if pass2_files.exists():
                shutil.rmtree(pass2_files)
            shutil.copytree(rd1 / "workspace", pass2_files)
            retry_prompt = (
                f"{t.prompt}\n\n"
                "Note: An initial draft is already in `solution.py` inside the workspace. "
                "Carefully review `solution.py`, run edge-case tests using `run_python`, "
                "fix any bugs or missing edge cases you find, and call `finish`."
            )
            retry_task = LocalTask(
                task_id=t.task_id,
                domain=t.domain,
                prompt=retry_prompt,
                task_dir=t.task_dir,
                files_dir=pass2_files,
                starter_harness_dir=None,
                verifier_path=t.verifier_path,
            )
            adapter._tasks[t.task_id] = retry_task
            rd2 = adapter.execute(t.task_id, adapter.base_harness(), f"simple_retry/{t.task_id}/pass2")
            m2 = _read_run_metrics(rd2)

            p_tok = int(m1.get("prompt_tokens") or 0) + int(m2.get("prompt_tokens") or 0)
            c_tok = int(m1.get("cached_tokens") or 0) + int(m2.get("cached_tokens") or 0)
            g_tok = int(m1.get("completion_tokens") or 0) + int(m2.get("completion_tokens") or 0)
            w_s = round(float(m1.get("wall_s") or 0.0) + float(m2.get("wall_s") or 0.0), 3)
            prompt_tok += p_tok
            cached_tok += c_tok
            comp_tok += g_tok

            ver = evaluate_with_local_verifier(t, rd2) or {"passed": False}
            per_task[t.task_id] = {
                "passed": bool(ver.get("passed")),
                "wall_s": w_s,
                "prompt_tokens": p_tok,
                "completion_tokens": g_tok,
                "verifier_stderr": ver.get("stderr", ""),
            }

    wall_s = round(time.monotonic() - t0, 2)
    n = len(tasks)
    passed = sum(1 for r in per_task.values() if r["passed"])
    return {
        "condition": "simple_retry",
        "n": n,
        "passed": passed,
        "accuracy": round(passed / max(1, n), 4),
        "ci95": list(wilson_ci_95(passed, n)),
        "wall_s": wall_s,
        "avg_wall_s": round(wall_s / max(1, n), 2),
        "prompt_tokens": prompt_tok,
        "cached_tokens": cached_tok,
        "completion_tokens": comp_tok,
        "total_tokens": prompt_tok + comp_tok,
        "peak_gpu_vram_mib": round(vmon.peak_gpu_mib, 1),
        "peak_process_vram_mib": round(vmon.peak_process_mib, 1),
        "per_task": per_task,
    }


def evaluate_harness2_full_condition(
    tasks: Sequence[LocalTask],
    exec_client: OpenAICompatibleClient,
    ed_client: OpenAICompatibleClient,
    proposer: Proposer,
    work_root: Path,
    *,
    seed_harness_dir: Path | None,
    seed_library_root: Path | None,
    max_turns: int,
) -> dict[str, Any]:
    """Full unsupervised test-time Harness² (`Propose-Probe-Select`, 100% blind to verify.py)."""
    cond_dir = work_root / "eval_harness2_full"
    adapter = LocalTaskAdapter(
        cond_dir,
        list(tasks),
        exec_client,
        editor_model_label=f"local/{ed_client.cfg.model}",
        max_turns=max_turns,
        seed_harness_dir=seed_harness_dir,
    )
    lib_dst = cond_dir / "library" / "k1"
    if seed_library_root is not None and seed_library_root.is_dir():
        shutil.copytree(seed_library_root, lib_dst, dirs_exist_ok=True)

    e0_exec = exec_client.stats()
    e0_ed = ed_client.stats()
    t0 = time.monotonic()

    with DualVRAMMonitor() as vmon:
        dom_res = run_domain(
            "python_mbpp",
            [t.task_id for t in tasks],
            1,
            adapter=adapter,
            prop=proposer,
            runs_root=adapter.spec.runs_root,
            library_root=lib_dst,
            modes=(mode_token("sequential"),),
        )

    wall_s = round(time.monotonic() - t0, 2)
    e1_exec = exec_client.stats()
    e1_ed = ed_client.stats()
    same_client = exec_client is ed_client
    p_tok = (e1_exec["prompt_tokens"] - e0_exec["prompt_tokens"]) + (
        0 if same_client else (e1_ed["prompt_tokens"] - e0_ed["prompt_tokens"])
    )
    c_tok = (e1_exec["cached_tokens"] - e0_exec["cached_tokens"]) + (
        0 if same_client else (e1_ed["cached_tokens"] - e0_ed["cached_tokens"])
    )
    g_tok = (e1_exec["completion_tokens"] - e0_exec["completion_tokens"]) + (
        0 if same_client else (e1_ed["completion_tokens"] - e0_ed["completion_tokens"])
    )

    selected_dirs: dict[str, Path] = {}
    for row in dom_res.get("tasks") or []:
        tid = str(row.get("task") or "")
        sels = row.get("selections") or {}
        for sel in sels.values():
            if isinstance(sel, dict) and sel.get("ok") and sel.get("chosen_run_dir"):
                rd = Path(str(sel["chosen_run_dir"]))
                if rd.is_dir():
                    selected_dirs[tid] = rd
                    break

    per_task: dict[str, dict[str, Any]] = {}
    for t in tasks:
        rd = selected_dirs.get(t.task_id)
        if rd is None:
            cands = sorted((adapter.root / "executions").glob(f"*{t.task_id}*"))
            rd = cands[-1] if cands else None
        ver = (evaluate_with_local_verifier(t, rd) if rd is not None else None) or {"passed": False}
        m = _read_run_metrics(rd) if rd is not None else {}
        per_task[t.task_id] = {
            "passed": bool(ver.get("passed")),
            "wall_s": float(m.get("wall_s") or 0.0),
            "prompt_tokens": int(m.get("prompt_tokens") or 0),
            "completion_tokens": int(m.get("completion_tokens") or 0),
            "verifier_stderr": ver.get("stderr", ""),
        }

    n = len(tasks)
    passed = sum(1 for r in per_task.values() if r["passed"])
    return {
        "condition": "harness2_full",
        "n": n,
        "passed": passed,
        "accuracy": round(passed / max(1, n), 4),
        "ci95": list(wilson_ci_95(passed, n)),
        "wall_s": wall_s,
        "avg_wall_s": round(wall_s / max(1, n), 2),
        "prompt_tokens": p_tok,
        "cached_tokens": c_tok,
        "completion_tokens": g_tok,
        "total_tokens": p_tok + g_tok,
        "peak_gpu_vram_mib": round(vmon.peak_gpu_mib, 1),
        "peak_process_vram_mib": round(vmon.peak_process_mib, 1),
        "per_task": per_task,
    }


def compare_paired_conditions(
    baseline: dict[str, Any],
    treatment: dict[str, Any],
) -> dict[str, Any]:
    b_map = baseline["per_task"]
    t_map = treatment["per_task"]
    rescued: list[str] = []
    regressed: list[str] = []
    both_pass = 0
    both_fail = 0
    for tid in sorted(set(b_map) & set(t_map)):
        b_ok = bool(b_map[tid]["passed"])
        t_ok = bool(t_map[tid]["passed"])
        if not b_ok and t_ok:
            rescued.append(tid)
        elif b_ok and not t_ok:
            regressed.append(tid)
        elif b_ok and t_ok:
            both_pass += 1
        else:
            both_fail += 1
    net = len(rescued) - len(regressed)
    n = max(1, len(b_map))
    return {
        "baseline": baseline["condition"],
        "treatment": treatment["condition"],
        "delta_passed": net,
        "delta_pp": round(100.0 * net / n, 2),
        "rescued_count": len(rescued),
        "regressed_count": len(regressed),
        "both_pass_count": both_pass,
        "both_fail_count": both_fail,
        "mcnemar_p_two_sided": exact_mcnemar_pvalue(len(rescued), len(regressed)),
        "rescued_tasks": rescued,
        "regressed_tasks": regressed,
    }


def format_bench_8gb_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Harness² 8GB Single-GPU Official MBPP Evaluation (`{report['stage']}`)",
        "",
        f"- **VRAM Mode:** `{report['vram_mode']}` (Server swaps: `{report['server_swaps']}`, Overall GPU Peak: **`{report['overall_peak_gpu_vram_mib']} MiB`**, Process Peak: **`{report['overall_peak_process_vram_mib']} MiB`**)",
        f"- **Train Split (`official train 601..974`):** `N={report['train']['n']}` (`base {report['train']['base_passed']}/{report['train']['n']} -> final {report['train']['final_passed']}/{report['train']['n']}`, `{report['train']['wall_s']}s`)",
        f"- **Unseen Eval Split (`official {report['eval_split_name']}`):** `N={report['eval_n']}` (`seed={report['seed']}`)",
        "",
        "## Unseen Split Results (100% Blind to `verify.py`)",
        "",
        "| Condition | Pass / N | Accuracy | 95% Wilson CI | Total Tokens | Wall (s) | Avg s/task | GPU Peak VRAM (MiB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in report["conditions"]:
        ci = c["ci95"]
        lines.append(
            f"| `{c['condition']}` | **`{c['passed']}/{c['n']}`** | **`{c['accuracy']*100:.1f}%`** | "
            f"`[{ci[0]*100:.1f}%, {ci[1]*100:.1f}%]` | `{c['total_tokens']:,}` | `{c['wall_s']}` | `{c['avg_wall_s']}` | `{c['peak_gpu_vram_mib']}` |"
        )

    lines.extend(
        [
            "",
            "## Paired Task Transitions (`fail -> pass` Rescued vs `pass -> fail` Regressed)",
            "",
            "| Comparison | Net Δ Tasks (Δ pp) | Rescued (`fail->pass`) | Regressed (`pass->fail`) | McNemar `p` | Rescued Task IDs (30s Demo Candidates) |",
            "| :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for comp in report["paired_comparisons"]:
        demo_ids = ", ".join(comp["rescued_tasks"][:8]) or "-"
        lines.append(
            f"| `{comp['treatment']}` vs `{comp['baseline']}` | **`{comp['delta_passed']:+d}` (`{comp['delta_pp']:+.1f} pp`)** | "
            f"`{comp['rescued_count']}` | `{comp['regressed_count']}` | `{comp['mcnemar_p_two_sided']}` | `{demo_ids}` |"
        )
    lines.append("")
    return "\n".join(lines)


def run_mbpp_8gb_experiment(
    *,
    output_dir: Path,
    rows: Sequence[dict[str, Any]] | None = None,
    stage: str = "pilot_10_40",
    train_n: int = 10,
    dev_n: int = 40,
    test_n: int = 100,
    unlock_final_test: bool = False,
    seed: int = 42,
    conditions: Sequence[str] = ("base", "simple_retry", "harness2_frozen", "harness2_full"),
    max_turns: int = 8,
    executor_url: str | None = None,
    executor_model: str = "local",
    editor_url: str | None = None,
    editor_model: str | None = None,
    llama_server_bin: Path | None = None,
    executor_gguf: Path | None = None,
    swap_editor_gguf: Path | None = None,
    port: int = 8080,
    ctx_size: int = 16384,
    kv_type: str = "q8_0",
    ubatch: int = 64,
    disable_thinking_executor: bool = True,
    disable_thinking_editor: bool = True,
    frozen_harness_override: Path | None = None,
) -> dict[str, Any]:
    """End-to-end leak-proof 8GB single-GPU MBPP experiment (`pilot_10_40` or `final_100`)."""
    if stage not in ("pilot_10_40", "final_100"):
        raise ValueError(f"stage must be 'pilot_10_40' or 'final_100', got {stage!r}")
    if stage == "final_100" and not unlock_final_test:
        raise PermissionError(
            "Stage 'final_100' evaluates official MBPP `test` (task_id 11..510) and requires "
            "`--unlock-final-test` after freezing your configuration on `pilot_10_40`."
        )

    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    mbpp_rows = list(rows) if rows is not None else load_hf_mbpp_rows()

    train_tasks_dir = out_root / "tasks_train"
    train_manifest = materialize_mbpp_rows(
        mbpp_rows, train_tasks_dir, official_split="train", n=train_n, seed=seed
    )

    if stage == "pilot_10_40":
        eval_split_name = "validation"
        eval_n_req = dev_n
    else:
        eval_split_name = "test"
        eval_n_req = test_n

    eval_tasks_dir = out_root / f"tasks_{eval_split_name}"
    eval_manifest = materialize_mbpp_rows(
        mbpp_rows,
        eval_tasks_dir,
        official_split=eval_split_name,
        n=eval_n_req,
        seed=seed,
        unlock_final_test=unlock_final_test,
    )

    controller = SingleGPUServerController(out_root / "server_logs")
    vram_mode = "external_endpoint"
    exec_spec: ManagedServerSpec | None = None
    ed_spec: ManagedServerSpec | None = None

    if llama_server_bin is not None and executor_gguf is not None:
        exec_spec = ManagedServerSpec(
            server_bin=llama_server_bin,
            gguf_path=executor_gguf,
            port=port,
            ctx_size=ctx_size,
            kv_type=kv_type,
            ubatch=ubatch,
            alias="executor",
        )
        executor_url = controller.ensure_running(exec_spec)
        if swap_editor_gguf is not None and swap_editor_gguf.resolve() != executor_gguf.resolve():
            vram_mode = "single_8gb_sequential_swap"
            ed_spec = ManagedServerSpec(
                server_bin=llama_server_bin,
                gguf_path=swap_editor_gguf,
                port=port,
                ctx_size=ctx_size,
                kv_type=kv_type,
                ubatch=ubatch,
                alias="editor",
            )
            editor_url = f"http://127.0.0.1:{port}/v1"
        else:
            vram_mode = "single_8gb_unified_server"
            editor_url = executor_url

    if not executor_url:
        raise ValueError("Provide either `--executor-url` or (`--llama-server-bin` and `--executor-gguf`).")
    editor_url = editor_url or executor_url
    editor_model = editor_model or executor_model

    def _swap_to_editor() -> None:
        if ed_spec is not None:
            controller.ensure_running(ed_spec)

    def _swap_to_executor() -> None:
        if exec_spec is not None and ed_spec is not None:
            controller.ensure_running(exec_spec)

    try:
        exec_extra: dict[str, Any] = {"seed": int(seed)}
        if disable_thinking_executor:
            exec_extra["chat_template_kwargs"] = {"enable_thinking": False}
        ed_extra: dict[str, Any] = {"seed": int(seed)}
        if disable_thinking_editor:
            ed_extra["chat_template_kwargs"] = {"enable_thinking": False}

        exec_client = OpenAICompatibleClient(
            OpenAICompatibleConfig(
                executor_url,
                executor_model,
                temperature=0.0,
                max_tokens=1536,
                serial_queue=True,
                extra_body=exec_extra,
            )
        )
        ed_client = (
            exec_client
            if (editor_url == executor_url and editor_model == executor_model and disable_thinking_editor == disable_thinking_executor)
            else OpenAICompatibleClient(
                OpenAICompatibleConfig(
                    editor_url,
                    editor_model,
                    temperature=0.2,
                    max_tokens=2048,
                    serial_queue=True,
                    extra_body=ed_extra,
                )
            )
        )

        inner_prop = OpenAICompatibleProposer(
            ChannelSpec("opencode", f"local/{editor_model}"),
            ed_client,
            audit_dir=out_root / "editor_audit",
        )
        proposer: Proposer = (
            SwappingProposer(inner_prop, _swap_to_editor, _swap_to_executor)
            if ed_spec is not None
            else inner_prop
        )

        # -------------------------------------------------------------------
        # Phase 1: Evolve on official `train` split (or reuse frozen harness)
        # -------------------------------------------------------------------
        train_tasks = load_local_tasks(train_tasks_dir)
        train_work = out_root / "phase1_train"
        train_lib = train_work / "library" / "k1"
        frozen_harness_dir = out_root / "frozen_domain_harness"
        t_train0 = time.monotonic()

        with DualVRAMMonitor() as train_vmon:
            train_adapter = LocalTaskAdapter(
                train_work,
                train_tasks,
                exec_client,
                editor_model_label=f"local/{editor_model}",
                max_turns=max_turns,
            )
            if frozen_harness_override is not None and frozen_harness_override.is_dir():
                shutil.copytree(frozen_harness_override, frozen_harness_dir, dirs_exist_ok=True)
                train_scores = {}
                distill_meta = {"reused_frozen_harness": str(frozen_harness_override)}
                base_p = final_p = 0
            else:
                dom_res = run_domain(
                    "python_mbpp",
                    [t.task_id for t in train_tasks],
                    1,
                    adapter=train_adapter,
                    prop=proposer,
                    runs_root=train_adapter.spec.runs_root,
                    library_root=train_lib,
                    modes=(mode_token("sequential"),),
                )
                from ..cli.local import _score_before_after

                train_scores = _score_before_after(train_adapter, train_adapter.spec.runs_root, [dom_res])
                base_p = sum(1 for v in train_scores.values() if (v.get("base") or {}).get("passed"))
                final_p = sum(1 for v in train_scores.values() if (v.get("final") or {}).get("passed"))
                distill_meta = distill_domain_harness_from_train(
                    train_adapter,
                    train_scores,
                    train_lib,
                    ed_client,
                    frozen_harness_dir,
                    before_editor_cb=_swap_to_editor if ed_spec is not None else None,
                    after_editor_cb=_swap_to_executor if ed_spec is not None else None,
                )

        train_wall = round(time.monotonic() - t_train0, 2)

        # -------------------------------------------------------------------
        # Phase 2: Evaluate unseen split (`validation` 40 or `test` 100)
        # -------------------------------------------------------------------
        eval_tasks = load_local_tasks(eval_tasks_dir)
        cond_results: list[dict[str, Any]] = []
        cond_by_name: dict[str, dict[str, Any]] = {}

        for cname in conditions:
            if cname == "base":
                res = evaluate_single_pass_condition(
                    "base", eval_tasks, exec_client, out_root, harness_dir=None, max_turns=max_turns
                )
            elif cname == "simple_retry":
                res = evaluate_simple_retry_condition(
                    eval_tasks, exec_client, out_root, max_turns=max_turns
                )
            elif cname == "harness2_frozen":
                res = evaluate_single_pass_condition(
                    "harness2_frozen",
                    eval_tasks,
                    exec_client,
                    out_root,
                    harness_dir=frozen_harness_dir,
                    max_turns=max_turns,
                )
            elif cname == "harness2_full":
                res = evaluate_harness2_full_condition(
                    eval_tasks,
                    exec_client,
                    ed_client,
                    proposer,
                    out_root,
                    seed_harness_dir=frozen_harness_dir,
                    seed_library_root=train_lib if train_lib.is_dir() else None,
                    max_turns=max_turns,
                )
            else:
                raise ValueError(f"Unknown condition {cname!r}")
            cond_results.append(res)
            cond_by_name[cname] = res

        paired: list[dict[str, Any]] = []
        for treat in ("harness2_frozen", "harness2_full", "simple_retry"):
            if treat in cond_by_name and "base" in cond_by_name and treat != "base":
                paired.append(compare_paired_conditions(cond_by_name["base"], cond_by_name[treat]))
        for treat in ("harness2_frozen", "harness2_full"):
            if treat in cond_by_name and "simple_retry" in cond_by_name:
                paired.append(compare_paired_conditions(cond_by_name["simple_retry"], cond_by_name[treat]))

        all_gpu_peaks = [train_vmon.peak_gpu_mib, *(c["peak_gpu_vram_mib"] for c in cond_results)]
        all_proc_peaks = [train_vmon.peak_process_mib, *(c["peak_process_vram_mib"] for c in cond_results)]

        report = {
            "stage": stage,
            "seed": int(seed),
            "vram_mode": vram_mode,
            "server_swaps": controller.swap_count,
            "overall_peak_gpu_vram_mib": round(max(all_gpu_peaks) if all_gpu_peaks else 0.0, 1),
            "overall_peak_process_vram_mib": round(max(all_proc_peaks) if all_proc_peaks else 0.0, 1),
            "train_manifest": train_manifest,
            "eval_manifest": eval_manifest,
            "eval_split_name": eval_split_name,
            "eval_n": len(eval_tasks),
            "train": {
                "n": len(train_tasks),
                "base_passed": base_p,
                "final_passed": final_p,
                "wall_s": train_wall,
                "peak_gpu_vram_mib": round(train_vmon.peak_gpu_mib, 1),
                "distill": distill_meta,
            },
            "frozen_harness_dir": str(frozen_harness_dir),
            "conditions": cond_results,
            "paired_comparisons": paired,
        }
        (out_root / "bench_8gb_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (out_root / "bench_8gb_report.md").write_text(
            format_bench_8gb_markdown(report), encoding="utf-8"
        )
        return report
    finally:
        controller.stop()
