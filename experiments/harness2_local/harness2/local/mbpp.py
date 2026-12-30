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

"""Leak-proof official MBPP task materializer for 8GB local-LLM Harness² evaluation.

Enforces the official Google Research MBPP task_id boundaries:
  - few-shot examples (excluded): task_id 1..10
  - official `test`  (LOCKED final evaluation): task_id 11..510   (500 tasks)
  - official `validation` (Stage-1 unseen dev): task_id 511..600  (90 tasks)
  - official `train` (Harness evolution):       task_id 601..974  (374 tasks)

Crucially:
  1. Only the required function signature (`def name(arg1, arg2):`) is extracted
     via AST from reference `code` — ZERO reference body and ZERO `test_list`
     input/output assertions are ever exposed in the prompt or workspace.
  2. Ground-truth assertions (`test_list` / optional `challenge_test_list`) live
     exclusively in `verify.py` outside `files/` (covered by `leak_globs`).
  3. `verify.py` grades `workspace/solution.py` and fairly falls back to Python
     code in `answer.txt` across all conditions so `Base` is never penalized on
     file-writing format alone.
"""

from __future__ import annotations

import ast
import json
import random
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

OFFICIAL_MBPP_RANGES: dict[str, tuple[int, int]] = {
    "test": (11, 510),
    "validation": (511, 600),
    "train": (601, 974),
}

_ASSERT_CALL_RX = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_STOPWORDS = frozenset(
    {
        "assert",
        "set",
        "list",
        "tuple",
        "dict",
        "len",
        "sorted",
        "round",
        "abs",
        "math",
        "int",
        "float",
        "str",
        "bool",
        "sum",
        "min",
        "max",
        "all",
        "any",
        "isinstance",
        "type",
    }
)


def classify_official_mbpp_split(task_id: int) -> str:
    """Return official MBPP split name (`train` | `validation` | `test` | `fewshot` | `other`)."""
    tid = int(task_id)
    if 1 <= tid <= 10:
        return "fewshot"
    for split_name, (lo, hi) in OFFICIAL_MBPP_RANGES.items():
        if lo <= tid <= hi:
            return split_name
    return "other"


def _candidate_names_from_tests(test_list: Sequence[str]) -> list[str]:
    seen: list[str] = []
    for stmt in test_list:
        for m in _ASSERT_CALL_RX.finditer(str(stmt or "")):
            ident = m.group(1)
            if ident not in _STOPWORDS and ident not in seen:
                seen.append(ident)
    return seen


def extract_target_signature(code: str, test_list: Sequence[str]) -> tuple[str, str]:
    """Extract `(entry_point, 'def name(args):')` without leaking body or test values."""
    cand_names = _candidate_names_from_tests(test_list)
    code_src = str(code or "").replace("\r\n", "\n")

    try:
        tree = ast.parse(code_src)
        top_funcs = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        if top_funcs:
            chosen = None
            for cname in cand_names:
                for fn in top_funcs:
                    if fn.name == cname:
                        chosen = fn
                        break
                if chosen is not None:
                    break
            if chosen is None:
                chosen = top_funcs[-1]
            args_src = ast.unparse(chosen.args)
            return chosen.name, f"def {chosen.name}({args_src}):"
    except SyntaxError:
        pass

    # Fallback regex on reference `def ...` lines
    def_matches = list(re.finditer(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*:", code_src, re.MULTILINE))
    if def_matches:
        for cname in cand_names:
            for dm in def_matches:
                if dm.group(1) == cname:
                    return cname, f"def {cname}({dm.group(2).strip()}):"
        dm = def_matches[-1]
        return dm.group(1), f"def {dm.group(1)}({dm.group(2).strip()}):"

    fallback_name = cand_names[0] if cand_names else "solution"
    return fallback_name, f"def {fallback_name}(*args, **kwargs):"


def _build_verifier_script(
    entry_point: str,
    test_setup_code: str,
    assertions: Sequence[str],
) -> str:
    payload = {
        "entry_point": entry_point,
        "test_setup_code": str(test_setup_code or ""),
        "assertions": [str(a) for a in assertions if str(a).strip()],
    }
    payload_json = json.dumps(payload, ensure_ascii=False)
    return (
        "#!/usr/bin/env python3\n"
        "from __future__ import annotations\n"
        "import json, re, sys\n"
        "from pathlib import Path\n\n"
        f"SPEC = json.loads({payload_json!r})\n\n"
        "def _extract_code_from_answer(ans_text: str) -> str:\n"
        "    blocks = re.findall(r'```(?:python|py)?\\s*\\n(.*?)```', ans_text, flags=re.DOTALL | re.IGNORECASE)\n"
        "    if blocks:\n"
        "        return blocks[-1]\n"
        "    if 'def ' in ans_text:\n"
        "        idx = ans_text.find('def ')\n"
        "        return ans_text[idx:]\n"
        "    return ''\n\n"
        "def main() -> int:\n"
        "    ans_path = Path(sys.argv[1])\n"
        "    ws_dir = Path(sys.argv[2])\n"
        "    sol_path = ws_dir / 'solution.py'\n"
        "    sources = []\n"
        "    if sol_path.is_file():\n"
        "        sources.append(('workspace/solution.py', sol_path.read_text(encoding='utf-8', errors='replace')))\n"
        "    if ans_path.is_file():\n"
        "        ans_code = _extract_code_from_answer(ans_path.read_text(encoding='utf-8', errors='replace'))\n"
        "        if ans_code.strip():\n"
        "            sources.append(('answer.txt', ans_code))\n"
        "    if not sources:\n"
        "        print('FAIL: neither workspace/solution.py nor python code in answer.txt found', file=sys.stderr)\n"
        "        return 1\n"
        "    last_err = 'no candidate ran'\n"
        "    for label, src in sources:\n"
        "        ns = {}\n"
        "        try:\n"
        "            if SPEC['test_setup_code'].strip():\n"
        "                exec(compile(SPEC['test_setup_code'], '<setup>', 'exec'), ns, ns)\n"
        "            exec(compile(src, label, 'exec'), ns, ns)\n"
        "            if SPEC['entry_point'] not in ns:\n"
        "                last_err = f\"{label}: missing function {SPEC['entry_point']!r}\"\n"
        "                continue\n"
        "            for idx, stmt in enumerate(SPEC['assertions'], 1):\n"
        "                exec(compile(stmt, f'<assert_{idx}>', 'exec'), ns, ns)\n"
        "            print(f'PASS ({label}, {len(SPEC[\"assertions\"])} assertions)')\n"
        "            return 0\n"
        "        except NotImplementedError:\n"
        "            last_err = f'{label}: raised NotImplementedError (stub left unedited)'\n"
        "        except Exception as exc:\n"
        "            last_err = f'{label}: {type(exc).__name__}: {exc}'\n"
        "    print(f'FAIL: {last_err}', file=sys.stderr)\n"
        "    return 1\n\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n"
    )


def materialize_mbpp_rows(
    rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    official_split: str,
    n: int,
    seed: int = 42,
    include_challenge_tests: bool = False,
    unlock_final_test: bool = False,
) -> dict[str, Any]:
    """Filter `rows` strictly to `official_split`, sample `n` deterministically, and write `LocalTask` dirs."""
    if official_split not in OFFICIAL_MBPP_RANGES:
        raise ValueError(f"official_split must be one of {sorted(OFFICIAL_MBPP_RANGES)}, got {official_split!r}")
    if official_split == "test" and not unlock_final_test:
        raise PermissionError(
            "Official MBPP `test` split (task_id 11..510) is LOCKED during Stage-1 10+40 pilot tuning "
            "to prevent test-set leakage. Pass `unlock_final_test=True` (`--unlock-final-test`) ONLY "
            "when running frozen final evaluation."
        )

    eligible = sorted(
        (dict(r) for r in rows if classify_official_mbpp_split(int(r["task_id"])) == official_split),
        key=lambda r: int(r["task_id"]),
    )
    if not eligible:
        raise ValueError(f"No rows matched official MBPP split {official_split!r}")

    k = min(int(n), len(eligible)) if int(n) > 0 else len(eligible)
    rng = random.Random(f"mbpp:{official_split}:{int(seed)}")
    picked_indices = sorted(rng.sample(range(len(eligible)), k))
    selected = [eligible[i] for i in picked_indices]

    out_root = Path(out_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    task_ids: list[str] = []
    mbpp_ids: list[int] = []
    for row in selected:
        mbpp_id = int(row["task_id"])
        tid = f"mbpp_{mbpp_id:04d}"
        prompt_text = str(row.get("text") or row.get("prompt") or "").strip()
        code = str(row.get("code") or "")
        setup_code = str(row.get("test_setup_code") or "").strip()
        tests = list(row.get("test_list") or [])
        if include_challenge_tests:
            tests.extend(list(row.get("challenge_test_list") or []))
        if not prompt_text or not tests:
            continue

        entry_point, sig_line = extract_target_signature(code, tests)
        tdir = out_root / tid
        files_dir = tdir / "files"
        files_dir.mkdir(parents=True, exist_ok=True)

        stub_lines: list[str] = []
        if setup_code:
            stub_lines.append(setup_code)
            stub_lines.append("")
        stub_lines.extend(
            [
                sig_line,
                '    """Implement the solution and test edge cases before finishing."""',
                "    raise NotImplementedError",
                "",
            ]
        )
        (files_dir / "solution.py").write_text("\n".join(stub_lines), encoding="utf-8")

        full_prompt = (
            f"Implement `{sig_line}` in `solution.py` inside the workspace to solve the task below.\n"
            f"- Keep the exact function name `{entry_point}` and parameter signature `{sig_line}`.\n"
            "- Write the complete implementation to `solution.py` using `write_file`.\n"
            "- You can run tests with `run_python` before calling `finish`.\n\n"
            f"Task description:\n{prompt_text}"
        )
        meta = {
            "id": tid,
            "domain": "python_mbpp",
            "mbpp_task_id": mbpp_id,
            "official_split": official_split,
            "entry_point": entry_point,
            "signature": sig_line,
            "prompt": full_prompt,
        }
        (tdir / "task.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        verifier_py = _build_verifier_script(entry_point, setup_code, tests)
        vpath = tdir / "verify.py"
        vpath.write_text(verifier_py, encoding="utf-8")
        vpath.chmod(0o755)

        task_ids.append(tid)
        mbpp_ids.append(mbpp_id)

    manifest = {
        "dataset": "google-research-datasets/mbpp (full)",
        "official_split": official_split,
        "official_id_range": list(OFFICIAL_MBPP_RANGES[official_split]),
        "seed": int(seed),
        "requested_n": int(n),
        "materialized_n": len(task_ids),
        "include_challenge_tests": bool(include_challenge_tests),
        "locked_final_test_used": official_split == "test",
        "task_ids": task_ids,
        "mbpp_task_ids": mbpp_ids,
    }
    (out_root / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_hf_mbpp_rows() -> list[dict[str, Any]]:
    """Load official `google-research-datasets/mbpp` (`full` configuration) rows via `datasets`."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face `datasets` package is required to download MBPP (`pip install datasets`)."
        ) from exc

    ds_dict = load_dataset("google-research-datasets/mbpp", "full")
    all_rows: dict[int, dict[str, Any]] = {}
    for split_key in ds_dict.keys():
        for row in ds_dict[split_key]:
            d = dict(row)
            all_rows[int(d["task_id"])] = d
    return [all_rows[k] for k in sorted(all_rows)]
