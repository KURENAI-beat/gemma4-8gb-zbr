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

"""CLI for running Harness² directly against local llama-server / Ollama / LM Studio."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from ..core.schedule import mode_token, run_domain
from ..core.spec import ChannelSpec
from ..local.adapter import LocalTaskAdapter, evaluate_with_local_verifier, load_local_tasks
from ..local.client import OpenAICompatibleClient, OpenAICompatibleConfig
from ..local.proposer import OpenAICompatibleProposer


def _env_or(val: str | None, env_name: str, default: str) -> str:
    return val or os.environ.get(env_name) or default


def cmd_check(args: argparse.Namespace) -> int:
    exec_url = _env_or(args.executor_url, "HARNESS2_LOCAL_EXECUTOR_URL", "http://127.0.0.1:8080/v1")
    exec_model = _env_or(args.executor_model, "HARNESS2_LOCAL_EXECUTOR_MODEL", "local")
    exec_key = _env_or(args.executor_api_key, "HARNESS2_LOCAL_EXECUTOR_API_KEY", "local")

    ed_url = _env_or(args.editor_url, "HARNESS2_LOCAL_EDITOR_URL", exec_url)
    ed_model = _env_or(args.editor_model, "HARNESS2_LOCAL_EDITOR_MODEL", exec_model)
    ed_key = _env_or(args.editor_api_key, "HARNESS2_LOCAL_EDITOR_API_KEY", exec_key)

    exec_client = OpenAICompatibleClient(OpenAICompatibleConfig(exec_url, exec_model, api_key=exec_key))
    report = {"executor": exec_client.health_check()}
    if ed_url != exec_url:
        ed_client = OpenAICompatibleClient(OpenAICompatibleConfig(ed_url, ed_model, api_key=ed_key))
        report["editor"] = ed_client.health_check()
    else:
        report["editor"] = {"same_as_executor": True, "model": ed_model}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _find_latest_adopted_harness(runs_root: Path, library_root: Path) -> Path | None:
    if library_root.is_dir():
        adopted = sorted(
            (p for p in library_root.rglob("harnesses/*/harness") if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if adopted:
            return adopted[0]
    for pattern in ("harnesses/c*", "harnesses/final*", "harnesses/inv*"):
        cands = sorted(runs_root.rglob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
        for c in cands:
            if c.is_dir():
                return c
    return None


def _export_harness_bundle(
    export_dir: Path,
    runs_root: Path,
    library_root: Path,
    summary: dict,
    executor_model: str,
) -> None:
    export_dir.mkdir(parents=True, exist_ok=True)
    adopted = _find_latest_adopted_harness(runs_root, library_root)
    if adopted is not None:
        dst_h = export_dir / "harness"
        if dst_h.exists():
            shutil.rmtree(dst_h)
        shutil.copytree(adopted, dst_h)
        sys_p = dst_h / "systemprompt.md"
        guard_p = dst_h / "guardrails.md"
        sys_txt = sys_p.read_text(encoding="utf-8") if sys_p.is_file() else ""
        guard_txt = guard_p.read_text(encoding="utf-8") if guard_p.is_file() else ""
        merged = (sys_txt.strip() + "\n\n" + guard_txt.strip()).strip()
        (export_dir / "Modelfile.template").write_text(
            f"# Replace ./model.gguf with your local GGUF path\n"
            f"FROM ./model.gguf\n"
            f"PARAMETER num_ctx 8192\n"
            f"PARAMETER temperature 0.6\n"
            f"PARAMETER top_p 0.95\n"
            f"PARAMETER repeat_penalty 1.05\n"
            f'SYSTEM """\n{merged}\n"""\n',
            encoding="utf-8",
        )
    if library_root.is_dir():
        for name in ("EXPERIENCE.md", "INDEX.md"):
            matches = sorted(library_root.rglob(name))
            if matches:
                shutil.copy2(matches[-1], export_dir / name)
    (export_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _score_before_after(
    adapter: LocalTaskAdapter,
    runs_root: Path,
    domain_results: list[dict] | None = None,
) -> dict[str, dict]:
    selected_run_dirs: dict[str, Path] = {}
    for dom_res in domain_results or []:
        for row in dom_res.get("tasks") or []:
            if not isinstance(row, dict):
                continue
            tid = str(row.get("task") or "")
            sels = row.get("selections") or {}
            if not tid or not isinstance(sels, dict):
                continue
            for sel in sels.values():
                if not isinstance(sel, dict) or not sel.get("ok"):
                    continue
                rd_str = sel.get("chosen_run_dir")
                if not rd_str:
                    continue
                rd = Path(str(rd_str))
                if rd.is_dir():
                    selected_run_dirs[tid] = rd
                    break

    out: dict[str, dict] = {}
    for tid in adapter.tasks():
        task = adapter.get_task(tid)
        if task.verifier_path is None:
            continue
        exec_dir = adapter.root / "executions"
        base_dirs = sorted(exec_dir.glob(f"*{tid}*base*"))
        final_dir = selected_run_dirs.get(tid)
        if final_dir is None:
            final_dirs = (
                sorted(exec_dir.glob(f"*{tid}*c1*"))
                or sorted(exec_dir.glob(f"*{tid}*final*"))
                or sorted(exec_dir.glob(f"*{tid}*inv1*"))
            )
            final_dir = final_dirs[-1] if final_dirs else None
        rec: dict = {}
        if base_dirs:
            rec["base"] = evaluate_with_local_verifier(task, base_dirs[0])
        if final_dir is not None:
            rec["final"] = evaluate_with_local_verifier(task, final_dir)
        if rec:
            out[tid] = rec
    return out


def cmd_run(args: argparse.Namespace) -> int:
    exec_url = _env_or(args.executor_url, "HARNESS2_LOCAL_EXECUTOR_URL", "http://127.0.0.1:8080/v1")
    exec_model = _env_or(args.executor_model, "HARNESS2_LOCAL_EXECUTOR_MODEL", "local")
    exec_key = _env_or(args.executor_api_key, "HARNESS2_LOCAL_EXECUTOR_API_KEY", "local")

    ed_url = _env_or(args.editor_url, "HARNESS2_LOCAL_EDITOR_URL", exec_url)
    ed_model = _env_or(args.editor_model, "HARNESS2_LOCAL_EDITOR_MODEL", exec_model)
    ed_key = _env_or(args.editor_api_key, "HARNESS2_LOCAL_EDITOR_API_KEY", exec_key)

    tasks = load_local_tasks(args.tasks)
    if args.only_domain:
        tasks = [t for t in tasks if t.domain == args.only_domain]
        if not tasks:
            raise ValueError(f"No tasks matched --only-domain={args.only_domain!r}")
    if args.max_tasks > 0:
        tasks = tasks[: args.max_tasks]

    serial_queue = not bool(args.no_serial_queue)
    extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if args.disable_thinking else {}
    exec_client = OpenAICompatibleClient(
        OpenAICompatibleConfig(
            exec_url,
            exec_model,
            api_key=exec_key,
            temperature=args.executor_temp,
            max_tokens=args.max_tokens,
            serial_queue=serial_queue,
            extra_body=extra_body,
        )
    )
    ed_client = OpenAICompatibleClient(
        OpenAICompatibleConfig(
            ed_url,
            ed_model,
            api_key=ed_key,
            temperature=args.editor_temp,
            max_tokens=args.max_tokens,
            serial_queue=serial_queue,
            extra_body=extra_body,
        )
    )

    if not args.skip_check:
        exec_client.health_check()
        if ed_url != exec_url:
            ed_client.health_check()

    out_root = Path(args.output).expanduser().resolve()
    adapter = LocalTaskAdapter(
        out_root,
        tasks,
        exec_client,
        editor_model_label=f"local/{ed_model}",
        max_turns=args.max_turns,
        seed_harness_dir=args.seed_harness,
    )
    proposer = OpenAICompatibleProposer(
        ChannelSpec("opencode", f"local/{ed_model}"),
        ed_client,
        audit_dir=out_root / "editor_audit",
        max_context_chars=args.max_context_chars,
    )

    by_domain: dict[str, list[str]] = {}
    for t in tasks:
        by_domain.setdefault(t.domain, []).append(t.task_id)

    modes = ("agg", "seq") if args.mode == "both" else (mode_token(args.mode),)
    lib_root = out_root / "library" / f"k{args.k}"
    domain_results = []
    total_done, total_failed = 0, 0
    for dom, dom_tasks in sorted(by_domain.items()):
        res = run_domain(
            dom,
            dom_tasks,
            args.k,
            adapter=adapter,
            prop=proposer,
            runs_root=adapter.spec.runs_root,
            library_root=lib_root,
            modes=modes,
        )
        domain_results.append(res)
        total_done += int(res.get("done") or 0)
        total_failed += int(res.get("failed") or 0)

    verifier_scores = _score_before_after(adapter, adapter.spec.runs_root, domain_results)
    summary = {
        "executor_model": exec_model,
        "editor_model": ed_model,
        "k": args.k,
        "mode": args.mode,
        "disable_thinking": bool(args.disable_thinking),
        "done": total_done,
        "failed": total_failed,
        "execution_count": adapter.execution_count,
        "editor_calls": len(proposer._calls),
        "recovered_tool_calls": adapter.recovered_tool_calls,
        "executor_stats": exec_client.stats(),
        "editor_stats": ed_client.stats(),
        "domains": domain_results,
        "verifier_before_after": verifier_scores,
    }
    report_path = out_root / "local_report.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.export_harness is not None:
        _export_harness_bundle(
            Path(args.export_harness).expanduser().resolve(),
            adapter.spec.runs_root,
            lib_root,
            summary,
            exec_model,
        )
        print(f"Exported harness bundle -> {args.export_harness}")

    print(f"harness2-local: {total_done} done, {total_failed} failed. Report: {report_path}")
    return int(total_failed > 0)


def cmd_bench_8gb(args: argparse.Namespace) -> int:
    from ..local.bench_8gb import run_mbpp_8gb_experiment

    conditions = [c.strip() for c in str(args.conditions).split(",") if c.strip()]
    report = run_mbpp_8gb_experiment(
        output_dir=args.output,
        stage=args.stage,
        train_n=args.train_n,
        dev_n=args.dev_n,
        test_n=args.test_n,
        unlock_final_test=bool(args.unlock_final_test),
        seed=args.seed,
        conditions=conditions,
        max_turns=args.max_turns,
        executor_url=args.executor_url,
        executor_model=_env_or(args.executor_model, "HARNESS2_LOCAL_EXECUTOR_MODEL", "local"),
        editor_url=args.editor_url,
        editor_model=args.editor_model,
        llama_server_bin=args.llama_server_bin,
        executor_gguf=args.executor_gguf,
        swap_editor_gguf=args.swap_editor_gguf,
        port=args.port,
        ctx_size=args.ctx_size,
        kv_type=args.kv_type,
        ubatch=args.ubatch,
        disable_thinking_executor=True,
        disable_thinking_editor=not bool(args.enable_editor_thinking),
        frozen_harness_override=args.frozen_harness,
    )
    print(
        f"harness2-local bench-8gb ({report['stage']}): "
        f"peak_gpu={report['overall_peak_gpu_vram_mib']} MiB, "
        f"swaps={report['server_swaps']}. "
        f"Report: {Path(args.output) / 'bench_8gb_report.md'}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="harness2-local",
        description="Unofficial local-LLM (llama-server / Ollama / LM Studio) runner for Harness².",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check", help="Check local OpenAI-compatible endpoints (no gcloud needed).")
    p_chk.add_argument("--executor-url", default=None)
    p_chk.add_argument("--executor-model", default=None)
    p_chk.add_argument("--executor-api-key", default=None)
    p_chk.add_argument("--editor-url", default=None)
    p_chk.add_argument("--editor-model", default=None)
    p_chk.add_argument("--editor-api-key", default=None)
    p_chk.set_defaults(func=cmd_check)

    p_run = sub.add_parser("run", help="Run Propose-Probe-Compose on custom local tasks.")
    p_run.add_argument("--tasks", type=Path, default=Path("examples/local_tasks"))
    p_run.add_argument("--output", type=Path, default=Path("runs/local"))
    p_run.add_argument("--executor-url", default=None)
    p_run.add_argument("--executor-model", default=None)
    p_run.add_argument("--executor-api-key", default=None)
    p_run.add_argument("--editor-url", default=None)
    p_run.add_argument("--editor-model", default=None)
    p_run.add_argument("--editor-api-key", default=None)
    p_run.add_argument("--k", type=int, default=1)
    p_run.add_argument("--mode", choices=("sequential", "parallel", "both"), default="sequential")
    p_run.add_argument("--only-domain", default=None)
    p_run.add_argument("--max-tasks", type=int, default=0)
    p_run.add_argument("--max-turns", type=int, default=8)
    p_run.add_argument("--max-tokens", type=int, default=2048)
    p_run.add_argument("--max-context-chars", type=int, default=24000)
    p_run.add_argument("--executor-temp", type=float, default=0.6)
    p_run.add_argument("--editor-temp", type=float, default=0.2)
    p_run.add_argument("--seed-harness", type=Path, default=None)
    p_run.add_argument("--export-harness", type=Path, default=None)
    p_run.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Send chat_template_kwargs.enable_thinking=False so thinking models (e.g. Gemma 4) do not exhaust max_tokens inside thought channels.",
    )
    p_run.add_argument(
        "--no-serial-queue",
        action="store_true",
        help="Disable per-endpoint serial lock (default ON to preserve llama-server single-slot KV prefix cache).",
    )
    p_run.add_argument("--skip-check", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_b8 = sub.add_parser(
        "bench-8gb",
        help="Run leak-proof official MBPP 10+40 pilot (or locked 100 final) on a single 8GB GPU.",
    )
    p_b8.add_argument("--stage", choices=("pilot_10_40", "final_100"), default="pilot_10_40")
    p_b8.add_argument("--train-n", type=int, default=10)
    p_b8.add_argument("--dev-n", type=int, default=40)
    p_b8.add_argument("--test-n", type=int, default=100)
    p_b8.add_argument(
        "--unlock-final-test",
        action="store_true",
        help="Explicitly unlock official MBPP test split (task_id 11..510) for frozen final_100 run.",
    )
    p_b8.add_argument(
        "--conditions",
        default="base,simple_retry,harness2_frozen,harness2_full",
        help="Comma-separated conditions to evaluate on unseen split.",
    )
    p_b8.add_argument("--seed", type=int, default=42)
    p_b8.add_argument("--max-turns", type=int, default=8)
    p_b8.add_argument("--output", type=Path, default=Path("runs/mbpp_8gb_pilot"))
    p_b8.add_argument("--executor-url", default=None)
    p_b8.add_argument("--executor-model", default=None)
    p_b8.add_argument("--editor-url", default=None)
    p_b8.add_argument("--editor-model", default=None)
    p_b8.add_argument("--llama-server-bin", type=Path, default=None)
    p_b8.add_argument("--executor-gguf", type=Path, default=None)
    p_b8.add_argument("--swap-editor-gguf", type=Path, default=None)
    p_b8.add_argument("--port", type=int, default=8080)
    p_b8.add_argument("--ctx-size", type=int, default=16384)
    p_b8.add_argument("--kv-type", default="q8_0")
    p_b8.add_argument("--ubatch", type=int, default=64)
    p_b8.add_argument("--frozen-harness", type=Path, default=None)
    p_b8.add_argument("--enable-editor-thinking", action="store_true")
    p_b8.set_defaults(func=cmd_bench_8gb)

    args = parser.parse_args(argv)
    if getattr(args, "k", 1) < 1:
        parser.error("--k must be >= 1")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
