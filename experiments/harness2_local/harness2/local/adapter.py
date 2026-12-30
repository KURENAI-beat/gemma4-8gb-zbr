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
#
# Unofficial local-LLM extension of google-research/harness2 (Apache-2.0).

"""Generic local-task BenchmarkAdapter executing against llama-server / Ollama / LM Studio."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import config
from ..core import tree as harness_tree
from ..core.spec import BenchPrompts, BenchSpec, ChannelSpec
from ..substrate.opencode import OpencodeSubstrate
from .client import OpenAICompatibleClient

DEFAULT_SYSTEM_PROMPT = (
    "You are a careful local engineering agent. Solve the user task accurately using the provided tools.\n"
    "When you are done, call `finish` with your concise final answer (or write it clearly in your final message).\n"
)

LOCAL_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files inside the task workspace.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file inside the task workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a UTF-8 text file inside the task workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Execute a Python script or inline snippet inside the task workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "script": {"type": "string", "description": "Optional workspace-relative script path"},
                    "args": {"type": "array", "items": {"type": "string"}},
                    "code": {"type": "string", "description": "Optional inline Python code to execute"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Submit the final answer and end this task attempt.",
            "parameters": {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
            },
        },
    },
]

_TOOL_JSON_RX = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_GEMMA4_TC_RX = re.compile(r"<\|tool_call>call:([A-Za-z0-9_]+)\{(.*)\}<tool_call\|>", re.DOTALL)
_FENCED_JSON_RX = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_ALLOWED_TOOL_NAMES = frozenset(spec["function"]["name"] for spec in LOCAL_TOOL_SPECS)


def _parse_gemma4_value(raw: str, idx: int) -> tuple[Any, int]:
    """Parse one Gemma 4 native tool-call value (`<|"|>...<|"|>`, array, bool, number)."""
    n = len(raw)
    while idx < n and raw[idx].isspace():
        idx += 1
    if raw.startswith('<|"|>', idx):
        start = idx + 5
        end = raw.find('<|"|>', start)
        if end == -1:
            return raw[start:], n
        return raw[start:end], end + 5
    if idx < n and raw[idx] == "[":
        idx += 1
        arr: list[Any] = []
        while idx < n:
            while idx < n and (raw[idx].isspace() or raw[idx] == ","):
                idx += 1
            if idx < n and raw[idx] == "]":
                return arr, idx + 1
            val, idx = _parse_gemma4_value(raw, idx)
            arr.append(val)
        return arr, n
    m_end = re.search(r"[,\}\]]", raw[idx:])
    tok_end = (idx + m_end.start()) if m_end else n
    tok = raw[idx:tok_end].strip()
    if tok == "true":
        return True, tok_end
    if tok == "false":
        return False, tok_end
    if tok == "null":
        return None, tok_end
    try:
        return (float(tok) if ("." in tok or "e" in tok.lower()) else int(tok)), tok_end
    except ValueError:
        return tok, tok_end


def _parse_gemma4_call_args(arg_body: str) -> dict[str, Any]:
    """Parse `key:<|"|>val<|"|>,count:5,args:[<|"|>a<|"|>]` inside `<|tool_call>call:fn{...}<tool_call|>`."""
    args: dict[str, Any] = {}
    i = 0
    n = len(arg_body)
    while i < n:
        while i < n and (arg_body[i].isspace() or arg_body[i] == ","):
            i += 1
        if i >= n:
            break
        colon = arg_body.find(":", i)
        if colon == -1:
            break
        key = arg_body[i:colon].strip().strip('"').strip("'")
        val, i = _parse_gemma4_value(arg_body, colon + 1)
        if key:
            args[key] = val
    return args


def _coerce_tool_dict(obj: Any) -> tuple[str, dict[str, Any]] | None:
    if not isinstance(obj, dict):
        return None
    name = str(obj.get("name") or "").strip()
    if not name or name not in _ALLOWED_TOOL_NAMES:
        return None
    args = obj.get("arguments")
    if args is None:
        args = {}
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(args, dict):
        return None
    return name, args


def _safe_join(root: Path, rel_path: str) -> Path:
    root_res = root.resolve()
    rel_norm = str(rel_path or "").strip().replace("\\", "/")
    if not rel_norm or rel_norm.startswith("/") or ".." in rel_norm.split("/"):
        raise ValueError(f"Path escapes workspace: {rel_path!r}")
    target = (root_res / rel_norm).resolve()
    try:
        target.relative_to(root_res)
    except ValueError as exc:
        raise ValueError(f"Path escapes workspace: {rel_path!r}") from exc
    return target


@dataclass(frozen=True)
class LocalTask:
    task_id: str
    domain: str
    prompt: str
    task_dir: Path
    files_dir: Path | None
    starter_harness_dir: Path | None
    verifier_path: Path | None


def load_local_tasks(tasks_root: Path) -> list[LocalTask]:
    """Load task directories under `tasks_root` (each with `task.json` or `prompt.txt`)."""
    root = Path(tasks_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Tasks directory not found: {root}")
    tasks: list[LocalTask] = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir() or sub.name.startswith("."):
            continue
        meta_path = sub / "task.json"
        prompt_path = sub / "prompt.txt"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            task_id = str(meta.get("id") or sub.name)
            domain = str(meta.get("domain") or "general")
            prompt = str(meta.get("prompt") or "").strip()
            if not prompt and prompt_path.is_file():
                prompt = prompt_path.read_text(encoding="utf-8").strip()
        elif prompt_path.is_file():
            task_id = sub.name
            domain = "general"
            prompt = prompt_path.read_text(encoding="utf-8").strip()
        else:
            continue
        if not prompt:
            continue
        files_dir = sub / "files" if (sub / "files").is_dir() else None
        starter_h = sub / "base_harness" if (sub / "base_harness").is_dir() else None
        verifier = sub / "verify.py" if (sub / "verify.py").is_file() else None
        tasks.append(
            LocalTask(
                task_id=task_id,
                domain=domain,
                prompt=prompt,
                task_dir=sub,
                files_dir=files_dir,
                starter_harness_dir=starter_h,
                verifier_path=verifier,
            )
        )
    if not tasks:
        raise ValueError(f"No valid tasks found under {root} (expected subdirs with task.json or prompt.txt)")
    return tasks


def compose_fixed_prefix_system_prompt(harness_dir: Path) -> str:
    """
    Assemble the 8-component harness into a stable, KV-cache-friendly fixed prefix so
    llama-server prompt caching reuses prefix KV blocks across --k rollouts.
    """
    parts: list[str] = []
    for rel, heading in (
        ("systemprompt.md", "## System Prompt"),
        ("guardrails.md", "## Guardrails"),
        ("LongTermMEMORY.md", "## Memory"),
        ("tool_descriptions/tool_guidance.md", "## Tool Guidance"),
    ):
        p = harness_dir / rel
        if p.is_file():
            text = p.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                parts.append(f"{heading}\n{text}")

    skills_dir = harness_dir / "skills"
    if skills_dir.is_dir():
        for sp in sorted(skills_dir.glob("*/SKILL.md")):
            text = sp.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                parts.append(f"## Skill: {sp.parent.name}\n{text}")

    scripts_dir = harness_dir / "scripts"
    if scripts_dir.is_dir():
        py_files = sorted(p.name for p in scripts_dir.glob("*.py"))
        if py_files:
            parts.append(
                "## Available Scripts (run via `run_python` with `script=\"scripts/<name>.py\"`)\n"
                + "\n".join(f"- `scripts/{name}`" for name in py_files)
            )

    if not parts:
        parts.append(f"## System Prompt\n{DEFAULT_SYSTEM_PROMPT.strip()}")

    parts.append(
        "## Tool Protocol\n"
        "Use the provided tools (`list_files`, `read_file`, `write_file`, `run_python`, `finish`). "
        "When you finish, always call `finish` with the final answer."
    )
    return "\n\n".join(parts)


def _extract_fallback_tool_call(text: str) -> tuple[str, dict[str, Any], str] | None:
    """
    Recover leaked tool calls from plain text in 4 formats for small/low-bit local models:
      1) Gemma 4 native `<|tool_call>call:fn{k:<|"|>v<|"|>}<tool_call|>`
      2) XML `<tool_call>{"name": ..., "arguments": ...}</tool_call>`
      3) Fenced ```json {"name": ..., "arguments": ...} ```
      4) Standalone JSON object matching an allowed tool name with `"arguments"`
    Returns `(tool_name, args_dict, format_tag)` or `None`.
    """
    src = text or ""

    # 1) Gemma 4 native tool call
    mg = _GEMMA4_TC_RX.search(src)
    if mg:
        fn_name = mg.group(1).strip()
        if fn_name in _ALLOWED_TOOL_NAMES:
            return fn_name, _parse_gemma4_call_args(mg.group(2)), "gemma4_native"

    # 2) XML <tool_call>{...}</tool_call>
    mx = _TOOL_JSON_RX.search(src)
    if mx:
        try:
            coerced = _coerce_tool_dict(json.loads(mx.group(1)))
            if coerced is not None:
                return coerced[0], coerced[1], "xml_tool_call"
        except Exception:
            pass

    # 3) Fenced JSON block
    for mf in _FENCED_JSON_RX.finditer(src):
        try:
            coerced = _coerce_tool_dict(json.loads(mf.group(1)))
            if coerced is not None:
                return coerced[0], coerced[1], "fenced_json"
        except Exception:
            continue

    # 4) Standalone JSON object with {"name": ..., "arguments": ...}
    dec = json.JSONDecoder()
    for m_brace in re.finditer(r"\{", src):
        try:
            obj, _ = dec.raw_decode(src[m_brace.start() :])
            coerced = _coerce_tool_dict(obj)
            if coerced is not None:
                return coerced[0], coerced[1], "raw_json"
        except Exception:
            continue
    return None


def evaluate_with_local_verifier(task: LocalTask, run_dir: Path) -> dict[str, Any] | None:
    """
    Post-run offline check using `task.verifier_path` (NEVER exposed to Executor or Editor!).
    Contract: `python3 verify.py <run_dir>/answer.txt <run_dir>/workspace` exits 0 on pass.
    """
    if task.verifier_path is None:
        return None
    ans = run_dir / "answer.txt"
    ws = run_dir / "workspace"
    proc = subprocess.run(
        [sys.executable, str(task.verifier_path), str(ans), str(ws)],
        capture_output=True,
        text=True,
        timeout=30,
        env=config.scrub_env(),
        check=False,
    )
    return {
        "passed": proc.returncode == 0,
        "exit_code": proc.returncode,
        "stdout": (proc.stdout or "").strip()[:500],
        "stderr": (proc.stderr or "").strip()[:500],
    }


class LocalTaskAdapter:
    """BenchmarkAdapter running arbitrary local tasks on any OpenAI-compatible server."""

    allow_base_fallback: bool = True

    def __init__(
        self,
        root: Path,
        tasks: list[LocalTask],
        executor_client: OpenAICompatibleClient,
        *,
        editor_model_label: str = "local/editor",
        max_turns: int = 8,
        script_timeout: int = 30,
        seed_harness_dir: Path | None = None,
    ):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._tasks = {t.task_id: t for t in tasks}
        self._executor = executor_client
        self.max_turns = max(1, int(max_turns))
        self.script_timeout = max(1, int(script_timeout))
        self.substrate = OpencodeSubstrate()
        self.execution_count = 0
        self.recovered_tool_calls = 0

        exec_label = f"local/{executor_client.cfg.model}"
        self.spec = BenchSpec(
            name="local",
            runs_root=self.root / "runs",
            install_mode="workspace_config",
            prompts=BenchPrompts(
                work="complete local engineering, calculation, and coding tasks accurately using workspace tools",
                inv_levers="guardrails on arithmetic/code verification, tool-use discipline, and concise final answers",
                dom_levers="reusable helper scripts under scripts/ and focused checklists in tool_guidance.md",
            ),
            channels={
                "proposer": ChannelSpec("opencode", editor_model_label),
                "selector": ChannelSpec("opencode", editor_model_label),
            },
            leak_globs=("verify.py", "reference_answer.txt", "expected.txt"),
            obs_trunc=16_000,
        )
        self._exec_label = exec_label

        # Seed base harness directory once
        self._base_dir = self.root / "base_harness"
        if seed_harness_dir is not None and seed_harness_dir.is_dir():
            base_tree = harness_tree.read_tree(self.substrate.surface(), seed_harness_dir)
        else:
            base_tree = {name: "" for name in self.substrate.surface().always_on}
            base_tree["systemprompt.md"] = DEFAULT_SYSTEM_PROMPT
            # If tasks supply starter scripts, copy into base harness only when there's a single task
            if len(tasks) == 1 and tasks[0].starter_harness_dir is not None:
                extra = harness_tree.read_tree(self.substrate.surface(), tasks[0].starter_harness_dir)
                base_tree.update(extra)
        harness_tree.write_tree(self.substrate.surface(), base_tree, self._base_dir, stubs=False)

    def get_task(self, task_id: str) -> LocalTask:
        return self._tasks[task_id]

    def tasks(self, split: str = "all") -> list[str]:
        return sorted(self._tasks)

    def domain_of(self, task_id: str) -> str:
        return self._tasks[task_id].domain

    def task_prompt(self, task_id: str) -> str:
        return self._tasks[task_id].prompt

    def task_files(self, task_id: str) -> Path:
        t = self._tasks[task_id]
        if t.files_dir is not None:
            return t.files_dir
        empty = self.root / "empty_files" / task_id
        empty.mkdir(parents=True, exist_ok=True)
        return empty

    def base_harness(self) -> Path:
        return self._base_dir

    def validate_tree(self, harness: harness_tree.Tree) -> None:
        return None

    def _exec_tool(self, name: str, args: dict[str, Any], ws: Path) -> tuple[str, str | None]:
        try:
            if name == "list_files":
                files = sorted(
                    str(p.relative_to(ws))
                    for p in ws.rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts
                )
                return ("\n".join(files) if files else "(workspace empty)"), None
            if name == "read_file":
                target = _safe_join(ws, str(args.get("path") or ""))
                if not target.is_file():
                    return f"ERROR: file not found: {args.get('path')}", None
                return target.read_text(encoding="utf-8", errors="replace")[:12000], None
            if name == "write_file":
                target = _safe_join(ws, str(args.get("path") or ""))
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(str(args.get("content") or ""), encoding="utf-8")
                return f"OK: wrote {target.relative_to(ws)}", None
            if name == "run_python":
                script_rel = args.get("script")
                code_str = args.get("code")
                if script_rel:
                    sp = _safe_join(ws, str(script_rel))
                    if not sp.is_file():
                        return f"ERROR: script not found: {script_rel}", None
                    cmd = [sys.executable, str(sp), *[str(a) for a in (args.get("args") or [])]]
                elif code_str:
                    cmd = [sys.executable, "-c", str(code_str)]
                else:
                    return "ERROR: provide either `script` or `code` for run_python.", None
                proc = subprocess.run(
                    cmd,
                    cwd=str(ws),
                    capture_output=True,
                    text=True,
                    timeout=self.script_timeout,
                    env=config.scrub_env(),
                    check=False,
                )
                out = f"exit={proc.returncode}\n"
                if proc.stdout:
                    out += f"stdout:\n{proc.stdout.strip()[:6000]}\n"
                if proc.stderr:
                    out += f"stderr:\n{proc.stderr.strip()[:3000]}\n"
                return out.strip(), None
            if name == "finish":
                raw_ans = args.get("answer")
                if isinstance(raw_ans, (dict, list)):
                    ans_str = json.dumps(raw_ans, ensure_ascii=False)
                else:
                    ans_str = str(raw_ans or "").strip()
                return "FINISHED", ans_str
            return f"ERROR: unknown tool {name!r}", None
        except Exception as exc:
            return f"ERROR: {type(exc).__name__}: {exc}", None

    def execute(
        self, task_id: str, harness_dir: Path | None, run_id: str, *, timeout: int | None = None
    ) -> Path:
        self.execution_count += 1
        task = self._tasks[task_id]
        hdir = Path(harness_dir) if harness_dir is not None else self._base_dir
        run_dir = self.root / "executions" / run_id.replace("/", "__")
        ws = run_dir / "workspace"
        if ws.exists():
            shutil.rmtree(ws)
        ws.mkdir(parents=True, exist_ok=True)

        # Copy task input files (never verify.py / leak_globs)
        if task.files_dir is not None:
            for item in task.files_dir.rglob("*"):
                if not item.is_file():
                    continue
                if item.name in self.spec.leak_globs:
                    continue
                dst = ws / item.relative_to(task.files_dir)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, dst)

        # Copy harness scripts into workspace/scripts
        h_scripts = hdir / "scripts"
        if h_scripts.is_dir():
            for sp in h_scripts.glob("*.py"):
                dst = ws / "scripts" / sp.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(sp, dst)

        initial_files: dict[str, bytes] = {
            p.relative_to(ws).as_posix(): p.read_bytes()
            for p in ws.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        }

        system_prefix = compose_fixed_prefix_system_prompt(hdir)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prefix},
            {"role": "user", "content": task.prompt},
        ]
        traj_lines: list[str] = []
        final_answer = ""
        prompt_tok = 0
        cached_tok = 0
        comp_tok = 0
        recovered_tc = 0
        t_start = time.monotonic()

        for turn in range(1, self.max_turns + 1):
            resp = self._executor.chat(messages, tools=LOCAL_TOOL_SPECS)
            prompt_tok += resp.prompt_tokens
            cached_tok += resp.cached_tokens
            comp_tok += resp.completion_tokens

            calls: list[tuple[str, str, dict[str, Any]]] = []
            if resp.tool_calls:
                for idx, tc in enumerate(resp.tool_calls):
                    fn = tc.get("function") or {}
                    fname = str(fn.get("name") or "")
                    fargs_raw = fn.get("arguments") or "{}"
                    try:
                        fargs = json.loads(fargs_raw) if isinstance(fargs_raw, str) else dict(fargs_raw)
                    except Exception:
                        fargs = {}
                    calls.append((str(tc.get("id") or f"call_{turn}_{idx}"), fname, fargs))
            else:
                fb = _extract_fallback_tool_call(resp.content)
                if fb is not None:
                    recovered_tc += 1
                    self.recovered_tool_calls += 1
                    calls.append((f"fb_{fb[2]}_{turn}", fb[0], fb[1]))

            if not calls:
                final_answer = resp.content.strip()
                traj_lines.append(f"[ASSISTANT]\n{final_answer}")
                break

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.content or ""}
            if resp.tool_calls:
                assistant_msg["tool_calls"] = resp.tool_calls
            messages.append(assistant_msg)

            done = False
            for call_id, fname, fargs in calls:
                traj_lines.append(f"[ACTION] {fname}({json.dumps(fargs, ensure_ascii=False)[:400]})")
                obs, finish_val = self._exec_tool(fname, fargs, ws)
                traj_lines.append(f"[OBSERVATION]\n{obs[:4000]}")
                if resp.tool_calls:
                    messages.append({"role": "tool", "tool_call_id": call_id, "content": obs})
                else:
                    messages.append({"role": "user", "content": f"Tool `{fname}` result:\n{obs}"})
                if finish_val is not None:
                    final_answer = finish_val
                    done = True
                    break
            if done:
                break

        wall_s = round(time.monotonic() - t_start, 3)
        created_or_modified = sorted(
            p.relative_to(ws).as_posix()
            for p in ws.rglob("*")
            if p.is_file()
            and "__pycache__" not in p.parts
            and p.stat().st_size > 0
            and (
                p.relative_to(ws).as_posix() not in initial_files
                or p.read_bytes() != initial_files[p.relative_to(ws).as_posix()]
            )
        )
        (run_dir / "workspace_outputs.json").write_text(
            json.dumps(created_or_modified, indent=2) + "\n", encoding="utf-8"
        )
        (run_dir / "answer.txt").write_text(final_answer, encoding="utf-8")
        (run_dir / "trajectory.md").write_text("\n\n".join(traj_lines) + "\n", encoding="utf-8")
        (run_dir / "metrics.json").write_text(
            json.dumps(
                {
                    "task_id": task_id,
                    "run_id": run_id,
                    "executor": self._exec_label,
                    "prompt_tokens": prompt_tok,
                    "cached_tokens": cached_tok,
                    "completion_tokens": comp_tok,
                    "recovered_tool_calls": recovered_tc,
                    "wall_s": wall_s,
                    "delivered": self.delivered(run_dir),
                    "workspace_outputs": created_or_modified,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return run_dir

    def _workspace_output_paths(self, run_dir: Path) -> list[str]:
        manifest = run_dir / "workspace_outputs.json"
        if not manifest.is_file():
            return []
        try:
            raw = json.loads(manifest.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            return []
        if not isinstance(raw, list):
            return []
        ws = (run_dir / "workspace").resolve()
        out: list[str] = []
        for item in raw:
            if not isinstance(item, str) or not item.strip():
                continue
            try:
                target = _safe_join(ws, item)
            except Exception:
                continue
            if target.is_file() and target.stat().st_size > 0:
                out.append(target.relative_to(ws).as_posix())
        return out

    def delivered(self, run_dir: Path) -> bool:
        ans = run_dir / "answer.txt"
        if ans.is_file() and bool(ans.read_text(encoding="utf-8", errors="replace").strip()):
            return True
        return bool(self._workspace_output_paths(run_dir))

    def trajectory(self, run_dir: Path, *, obs_trunc: int) -> str:
        tpath = run_dir / "trajectory.md"
        if not tpath.is_file():
            return ""
        return tpath.read_text(encoding="utf-8", errors="replace")[:obs_trunc]

    def deliverable_text(self, run_dir: Path) -> str:
        ans_path = run_dir / "answer.txt"
        ans = ans_path.read_text(encoding="utf-8", errors="replace") if ans_path.is_file() else ""
        if ans.strip():
            return ans
        ws_paths = self._workspace_output_paths(run_dir)
        if not ws_paths:
            return ans
        sections: list[str] = []
        ws = run_dir / "workspace"
        for rel in ws_paths:
            content = (ws / rel).read_text(encoding="utf-8", errors="replace")[:12000]
            sections.append(f"=== workspace/{rel} ===\n{content}")
        return "\n\n".join(sections)

    def deliverable_files(self, run_dir: Path) -> dict[str, str]:
        ans_path = run_dir / "answer.txt"
        ans = ans_path.read_text(encoding="utf-8", errors="replace") if ans_path.is_file() else ""
        ws_paths = self._workspace_output_paths(run_dir)
        files: dict[str, str] = {}
        if ans.strip() or not ws_paths:
            files["answer.txt"] = ans
        ws = run_dir / "workspace"
        for rel in ws_paths:
            files[f"workspace/{rel}"] = (ws / rel).read_text(encoding="utf-8", errors="replace")[:12000]
        return files
