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

"""OpenAI-compatible Harness² Proposer (Editor / Selector / Experience Reflector)."""

from __future__ import annotations

import re
import time
from pathlib import Path

from ..core import tree as harness_tree
from ..core.proposer import Proposer, Reply
from ..core.spec import ChannelSpec
from ..substrate.opencode import OPENCODE_SURFACE
from .client import OpenAICompatibleClient

_FILE_BLOCK_RX = re.compile(
    r'<file\s+path=["\']([^"\']+)["\']>\s*(.*?)\s*</file>',
    re.DOTALL,
)
_DELETE_TAG_RX = re.compile(r'<delete\s+path=["\']([^"\']+)["\']\s*/>')
_CHOICE_RX = re.compile(r"```choice\s*([^\n`]+)\s*```", re.DOTALL)


_HARNESS_TASK_PREFIX_RX = re.compile(r"^harnesses/[^/]+/harness/")


def _normalize_editor_path(raw_path: str) -> str:
    """Normalize an Editor path, stripping optional leading harness directory prefixes.

    Supported prefixes: `./`, `context/harness/`, `harnesses/<task_id>/harness/`, and `harness/`.
    Path-traversal segments (`..`) and absolute paths are passed through untouched
    so `harness_tree.normalize_rel` / `is_allowed` always reject them loudly.
    """
    cleaned = str(raw_path or "").strip().replace("\\", "/")
    if ".." in Path(cleaned).parts or cleaned.startswith("/"):
        return cleaned
    while True:
        prev = cleaned
        if cleaned.startswith("./"):
            cleaned = cleaned[2:]
        elif cleaned.startswith("context/harness/"):
            cleaned = cleaned[len("context/harness/") :]
        elif cleaned.startswith("harness/"):
            cleaned = cleaned[len("harness/") :]
        else:
            cleaned = _HARNESS_TASK_PREFIX_RX.sub("", cleaned, count=1)
        if cleaned == prev or ".." in Path(cleaned).parts or cleaned.startswith("/"):
            break
    return cleaned


def apply_harness_edits(
    workspace: Path,
    reply_text: str,
    *,
    reserved_scripts: frozenset[str] = harness_tree.RESERVED_SCRIPTS,
) -> list[str]:
    """
    Parse `<file path="...">...</file>` and `<delete path="..."/>` edits from an Editor LLM
    and apply them safely inside `workspace` (rejecting path escapes, stripping optional
    leading `harness/` prefixes, and gracefully skipping harmless off-surface filenames).
    """
    applied: list[str] = []
    ws_res = workspace.resolve()

    for raw_path in _DELETE_TAG_RX.findall(reply_text):
        stripped = _normalize_editor_path(raw_path)
        if ".." in Path(stripped).parts or stripped.startswith("/"):
            raise ValueError(f"Disallowed harness path for delete: {raw_path!r}")
        rel = harness_tree.normalize_rel(stripped)
        if not harness_tree.is_allowed(OPENCODE_SURFACE, rel):
            print(f"    [editor-skip] ignoring off-surface delete path: {raw_path!r}", flush=True)
            continue
        if Path(rel).name in reserved_scripts:
            print(f"    [editor-skip] ignoring reserved script delete: {raw_path!r}", flush=True)
            continue
        target = (ws_res / rel).resolve()
        target.relative_to(ws_res)
        if target.is_file():
            target.unlink()
            applied.append(f"DELETE {rel}")

    for raw_path, body in _FILE_BLOCK_RX.findall(reply_text):
        stripped = _normalize_editor_path(raw_path)
        if ".." in Path(stripped).parts or stripped.startswith("/"):
            raise ValueError(f"Disallowed harness path: {raw_path!r}")
        rel = harness_tree.normalize_rel(stripped)
        if not harness_tree.is_allowed(OPENCODE_SURFACE, rel):
            print(f"    [editor-skip] ignoring off-surface path: {raw_path!r}", flush=True)
            continue
        if Path(rel).name in reserved_scripts:
            print(f"    [editor-skip] ignoring reserved script write: {raw_path!r}", flush=True)
            continue
        target = (ws_res / rel).resolve()
        target.relative_to(ws_res)
        target.parent.mkdir(parents=True, exist_ok=True)
        content = body
        if content and not content.endswith("\n"):
            content += "\n"
        target.write_text(content, encoding="utf-8")
        applied.append(f"WRITE {rel}")
    return applied


def _collect_context_digest(context_dir: Path, max_chars: int = 24000) -> str:
    """Serialize files inside `context_dir` compactly so 8k-16k local models stay within budget."""
    sections: list[str] = []
    used = 0
    for p in sorted(context_dir.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        rel = str(p.relative_to(context_dir))
        if p.suffix.lower() not in (".md", ".txt", ".py", ".json", ".yaml", ".yml", ".csv", ""):
            continue
        raw = p.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            continue
        cap = min(len(raw), 4000, max(0, max_chars - used))
        if cap <= 0:
            break
        snippet = raw[:cap]
        block = f"### {rel}\n{snippet}"
        sections.append(block)
        used += len(block)
    return "\n\n".join(sections)


class OpenAICompatibleProposer(Proposer):
    """Runs Harness² editor, selector, and experience-reflection calls via a local HTTP API."""

    def __init__(
        self,
        spec: ChannelSpec,
        client: OpenAICompatibleClient,
        *,
        audit_dir: Path | None = None,
        max_context_chars: int = 24000,
    ):
        super().__init__(spec=spec, audit_dir=audit_dir, attempts=2, project="", region="")
        self._client = client
        self._max_context_chars = max_context_chars

    def call(self, mission: str, context_dir: Path | str, label: str, **kwargs) -> Reply:
        ctx = Path(context_dir)
        t0 = time.monotonic()
        digest = _collect_context_digest(ctx, max_chars=self._max_context_chars)

        if label.startswith("select."):
            system_msg = (
                "You are a careful evaluator choosing the best candidate execution from `candidates/`.\n"
                "Compare evidence rigorously and respond strictly with:\n"
                "<why>brief reason</why>\n```choice\n<candidate_stem>\n```"
            )
            workspace = None
        elif label.startswith("experience."):
            system_msg = (
                "You are a careful reflector distilling reusable lessons from observed harness edits.\n"
                "Respond strictly with <edits>...</edits> followed by either an <experience> block "
                "(cue/lesson/evidence/confidence) or NO_ENTRY."
            )
            workspace = None
        else:
            system_msg = (
                "You are a Harness² editor refining an agent's execution harness WITHOUT changing model weights.\n"
                "Allowed editable paths: systemprompt.md, guardrails.md, LongTermMEMORY.md, "
                "tool_descriptions/tool_guidance.md, scripts/<name>.py, skills/<name>/SKILL.md.\n"
                "Emit one or more `<file path=\"relative/path\">...</file>` blocks (or `<delete path=\"...\"/>`), "
                "plus a short `<notes>...</notes>` explaining why."
            )
            workspace = ctx / "harness"

        user_msg = f"## Mission\n{mission.strip()}\n\n## Context Files\n{digest}"
        resp = self._client.chat(
            [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ]
        )
        text = resp.content.strip()

        if label.startswith("select."):
            cand_stems = sorted(p.stem for p in (ctx / "candidates").glob("*.md"))
            m = _CHOICE_RX.search(text)
            if not m and cand_stems:
                chosen = next((s for s in cand_stems if s in text), cand_stems[0])
                text = f"<why>{text[:300]}</why>\n```choice\n{chosen}\n```"
        elif workspace is not None and workspace.is_dir():
            apply_harness_edits(workspace, text)

        reply = Reply(
            label=label,
            text=text,
            ok=bool(text),
            wall_s=round(time.monotonic() - t0, 3),
            attempts=1,
            channel=f"openai:{self._client.cfg.model}",
            workspace=workspace,
        )
        self._calls.append(reply)
        return reply
