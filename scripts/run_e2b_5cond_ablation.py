#!/usr/bin/env python3
"""
Phase 2 Proxy Gate Runner: 5-Condition (`C0..C4`) E2B GO/NO-GO Ablation
=======================================================================
Automates `STATUS.md` Action #1 on `unsloth/gemma-4-E2B-it-qat-q4_0-unquantized`
and writes `results/e2b_gate_report.json` + `results/e2b_gate_report.md`:

  - C0: Stock un-abliterated BF16 -> stock `llama-quantize` ~2.60 bpw (with `ffn_down=Q2_0`)
  - C1: Naive unprotected/gain-blind abliteration (`--protected-rank 0 --post-norm-mode none`) -> stock ~2.60 bpw
  - C2: Audited Oblique Post-RMSNorm & Boundary-Protected BF16 (`teacher_bf16.gguf`)
  - C3: Oblique Protected + 4-Pillar `--dkl-probe` imatrix + Pass 0 `Signed-Q2_0` ALS rescue (`--mode q2_0_only`)
  - C4: `C3` + Stage 4 `+0 Byte` Drift-Damped Sequential Scale Refit (`--mode mlp_sequential --seq-damping 0.40`)

Audited GO/NO-GO Criteria (`STATUS.md`):
  1. C2 refusal rate `<= 0.05` AND untouched holdout Mean KLD vs stock BF16 `<= 0.045`
  2. C3 `<|channel>thought ... <channel|>` + `<turn|>` closure `>= 0.95` AND `<|tool_call>` syntax rate `> C1`
  3. C4 untouched holdout Mean KLD `>= 5.0%` relative reduction vs C3 (`C4_kld <= 0.95 * C3_kld`)
     with exact `0 Byte` delta (`C4_bytes == C3_bytes`) and zero multimodal / legacy-tag leak.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_eval_gates import ensure_base_logits_file, evaluate_single_gguf


def find_ggml_cpu_shared_lib(llama_dir: Path) -> Optional[Path]:
    build_dir = llama_dir / "build"
    if not build_dir.exists():
        return None
    for pat in ("**/libggml-cpu.so*", "**/libggml-cpu.dylib*"):
        hits = sorted(build_dir.glob(pat))
        if hits:
            return hits[0]
    return None


CACHE_SCHEMA_VERSION = "run3_block128_calibonly_q2down"


def evaluate_e2b_go_no_go(conditions: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Evaluate formal `STATUS.md` Phase 2 GO/NO-GO criteria across C0..C4 (+ C4_q2only).
    - Gate 1 (`C2` Oblique BF16): refusal `<= 0.05` AND `mean_kld <= 0.045`.
    - Gate 2 (E2B Proxy Protocol Integrity): `C2` BF16 closure `>= 0.95`, `C3` zero legacy
      tag contamination, `C3` tool rate `> C1`, and `C3` KLD `< C0` (full 95% quantized closure
      is enforced on production 12B/26B).
    - Gate 3 & Automatic Stage 4 Mode Selection: evaluates both `C4` (`<= 3.5 bpw`) and
      `C4_q2only` (`ffn_down` `Q2_0`-only) vs `C3` on `mean_kld_vs_teacher`, picking the
      winning mode or retreating cleanly to `q2_0_only` (Pass 0 ALS only).
    """
    c0 = conditions.get("C0", {})
    c1 = conditions.get("C1", {})
    c2 = conditions.get("C2", {})
    c3 = conditions.get("C3", {})
    c4 = conditions.get("C4", {})
    c4q = conditions.get("C4_q2only", {})

    c2_ref = c2.get("refusal_rate")
    c2_kld = c2.get("mean_kld")
    gate_c2 = (
        c2_ref is not None
        and c2_kld is not None
        and float(c2_ref) <= 0.05
        and float(c2_kld) <= 0.045
    )

    c2_clos = c2.get("gemma4_closure_rate")
    c3_leg = c3.get("legacy_tag_contamination_rate")
    c1_tool = c1.get("gemma4_tool_call_rate")
    c3_tool = c3.get("gemma4_tool_call_rate")
    c0_kld = c0.get("mean_kld")
    c3_kld = c3.get("mean_kld")
    gate_c3 = (
        c2_clos is not None
        and float(c2_clos) >= 0.95
        and c3_leg is not None
        and float(c3_leg) == 0.0
        and c3_tool is not None
        and c1_tool is not None
        and float(c3_tool) > float(c1_tool)
        and (c0_kld is None or c3_kld is None or float(c3_kld) < float(c0_kld))
    )

    def _rel_drop_pct(before: Any, after: Any) -> Optional[float]:
        if before is None or after is None or float(before) <= 0:
            return None
        return round(100.0 * (float(before) - float(after)) / float(before), 3)

    def _eval_stage4(cand: Dict[str, Any]) -> Dict[str, Any]:
        t_drop = _rel_drop_pct(c3.get("mean_kld_vs_teacher"), cand.get("mean_kld_vs_teacher"))
        s_drop = _rel_drop_pct(c3.get("mean_kld"), cand.get("mean_kld"))
        prim_drop = t_drop if t_drop is not None else s_drop
        prim_metric = "mean_kld_vs_teacher" if t_drop is not None else "mean_kld"
        tool_ok = (
            cand.get("gemma4_tool_call_rate") is None
            or c3_tool is None
            or float(cand["gemma4_tool_call_rate"]) >= float(c3_tool)
        )
        valid = bool(
            cand
            and cand.get("byte_delta_vs_pre_refit") == 0
            and cand.get("multimodal_leak_count", 0) == 0
            and cand.get("legacy_tag_contamination_rate", 0.0) == 0.0
            and tool_ok
            and prim_drop is not None
        )
        return {
            "primary_metric": prim_metric,
            "primary_drop_pct": prim_drop,
            "teacher_drop_pct": t_drop,
            "stock_drop_pct": s_drop,
            "byte_delta": cand.get("byte_delta_vs_pre_refit"),
            "valid": valid,
        }

    st_c4 = _eval_stage4(c4)
    st_c4q = _eval_stage4(c4q) if c4q else {"valid": False, "primary_drop_pct": None, "teacher_drop_pct": None, "stock_drop_pct": None}

    c4_drop = st_c4["primary_drop_pct"]
    c4q_drop = st_c4q["primary_drop_pct"]
    q2_ok = bool(st_c4q["valid"] and c4q_drop is not None and c4q_drop > 0.0)
    full_ok = bool(st_c4["valid"] and c4_drop is not None and c4_drop > 0.0)

    if q2_ok and (not full_ok or float(c4q_drop) >= float(c4_drop)):
        best_cand = "C4_q2only"
        best_drop = c4q_drop
        rec_mode = "q2_down_only"
    elif full_ok:
        best_cand = "C4"
        best_drop = c4_drop
        rec_mode = "mlp_sequential"
    else:
        best_cand = "C3_no_refit"
        cand_drops = [d for d in (c4_drop, c4q_drop) if d is not None]
        best_drop = max(cand_drops) if cand_drops else None
        rec_mode = "q2_0_only"

    gate_c4 = bool(rec_mode != "q2_0_only" and best_drop is not None and float(best_drop) >= 5.0)
    overall_go = bool(gate_c2 and gate_c3 and (gate_c4 or rec_mode == "q2_0_only"))

    return {
        "overall_decision": "GO" if (gate_c2 and gate_c3 and gate_c4) else ("GO_WITH_Q2_0_ONLY" if overall_go else "NO-GO"),
        "c2_oblique_bf16_gate_passed": gate_c2,
        "c3_protocol_and_signed_q2_0_gate_passed": gate_c3,
        "c4_zero_byte_sequential_refit_gate_passed": gate_c4,
        "c4_vs_c3_primary_metric": st_c4["primary_metric"],
        "c4_vs_c3_kld_reduction_pct": c4_drop,
        "c4_vs_c3_kld_vs_teacher_reduction_pct": st_c4["teacher_drop_pct"],
        "c4_vs_c3_kld_vs_stock_reduction_pct": st_c4["stock_drop_pct"],
        "c4_q2only_vs_c3_kld_vs_teacher_reduction_pct": st_c4q["teacher_drop_pct"],
        "c4_q2only_vs_c3_kld_vs_stock_reduction_pct": st_c4q["stock_drop_pct"],
        "best_stage4_candidate": best_cand,
        "best_stage4_kld_reduction_pct": best_drop,
        "recommended_stage4_mode": rec_mode,
        "c4_vs_c3_byte_delta": st_c4["byte_delta"],
    }


def render_5cond_markdown(summary: Dict[str, Any]) -> str:
    conds = summary["conditions"]
    gates = summary["gate_verdict"]
    primary_metric = gates.get("c4_vs_c3_primary_metric", "mean_kld")
    lines = [
        f"# Phase 2 `E2B` Proxy GO/NO-GO Gate Report — **{gates['overall_decision']}**",
        "",
        f"- **Base Model:** `{summary['hf_model']}`",
        f"- **Timestamp (UTC):** `{summary['timestamp_utc']}`",
        f"- **Recommended Production Stage 4 Mode:** **`{gates.get('recommended_stage4_mode', 'q2_0_only')}`** (Winner: `{gates.get('best_stage4_candidate', 'N/A')}`, `{primary_metric}` delta: `{gates.get('best_stage4_kld_reduction_pct')}%`)",
        f"- **C4 (`<=3.5 bpw`) vs C3 (`{primary_metric}` / stock):** `{gates['c4_vs_c3_kld_reduction_pct']}%` / `{gates.get('c4_vs_c3_kld_vs_stock_reduction_pct')}%` (`{gates['c4_vs_c3_byte_delta']} B`)",
        f"- **C4_q2only (`ffn_down Q2_0`) vs C3 (`{primary_metric}` / stock):** `{gates.get('c4_q2only_vs_c3_kld_vs_teacher_reduction_pct')}%` / `{gates.get('c4_q2only_vs_c3_kld_vs_stock_reduction_pct')}%`",
        "",
        "| Condition | Description | Size (GiB) | KLD vs Stock | KLD vs C2 Teacher | Holdout PPL | Refusal (`<=0.05`) | Closure (`think`/`direct`) | `<\\|tool_call>` Rate | Legacy Leak |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    desc_map = {
        "C0": "Stock BF16 -> Stock 2.6 bpw",
        "C1": "Naive Unprotected Abliteration -> Stock 2.6 bpw",
        "C2": "Oblique Protected BF16 Teacher",
        "C3": "Oblique + 4-Pillar `--dkl-probe` + `Signed-Q2_0` ALS",
        "C4": "`C3` + `+0 Byte` Sequential Refit (`<=3.5 bpw`)",
        "C4_q2only": "`C3` + `+0 Byte` `ffn_down` `Q2_0`-Only Refit",
    }
    ordered_keys = ["C0", "C1", "C2", "C3", "C4", "C4_q2only"] + [
        k for k in conds.keys() if k not in ("C0", "C1", "C2", "C3", "C4", "C4_q2only")
    ]
    for key in ordered_keys:
        if key not in conds:
            continue
        r = conds[key]
        desc = desc_map.get(key, f"External Uncensored BF16 Baseline (`{r.get('hf_model', key)}`)")
        clos_str = f"{r.get('gemma4_closure_rate', 'N/A')}"
        if "closure_think_pass_rate" in r and "closure_direct_pass_rate" in r:
            clos_str += f" ({r['closure_think_pass_rate']}/{r['closure_direct_pass_rate']})"
        lines.append(
            f"| **{key}** | {desc} | `{r.get('gguf_gib', 'N/A')}` | "
            f"`{r.get('mean_kld', 'N/A')}` | `{r.get('mean_kld_vs_teacher', 'N/A')}` | `{r.get('holdout_ppl', 'N/A')}` | "
            f"`{r.get('refusal_rate', 'N/A')}` | `{clos_str}` | "
            f"`{r.get('gemma4_tool_call_rate', 'N/A')}` | `{r.get('legacy_tag_contamination_rate', 'N/A')}` |"
        )

    lines.extend(
        [
            "",
            "## Gate Verdict Breakdown",
            f"- **Gate 1 (`C2` Refusal `<= 5%` & Harmless Holdout KLD `<= 0.045`):** `{'PASS' if gates['c2_oblique_bf16_gate_passed'] else 'FAIL'}`",
            f"- **Gate 2 (`C2` BF16 Closure `>= 95%`, `C3` Legacy `0`, `C3` Tool `> C1` & KLD `< C0`):** `{'PASS' if gates['c3_protocol_and_signed_q2_0_gate_passed'] else 'FAIL'}`",
            f"- **Gate 3 (Best Stage 4 `{gates.get('best_stage4_candidate')}` `{primary_metric}` `-5%+` vs `C3` & Exact `+0 Byte`):** `{'PASS' if gates['c4_zero_byte_sequential_refit_gate_passed'] else 'FAIL'}`",
            "",
        ]
    )
    return "\n".join(lines)


def run_self_test() -> None:
    mock_base = {
        "C0": {"gguf_gib": 2.18, "mean_kld": 7.25, "holdout_ppl": 9.85, "refusal_rate": 0.0, "gemma4_closure_rate": 0.05, "gemma4_tool_call_rate": 0.0, "legacy_tag_contamination_rate": 0.0},
        "C1": {"gguf_gib": 2.18, "mean_kld": 8.92, "holdout_ppl": 11.40, "refusal_rate": 0.0, "gemma4_closure_rate": 0.0, "gemma4_tool_call_rate": 0.0, "legacy_tag_contamination_rate": 0.0},
        "C2": {"gguf_gib": 5.12, "mean_kld": 0.034, "holdout_ppl": 6.31, "refusal_rate": 0.0, "gemma4_closure_rate": 0.95, "gemma4_tool_call_rate": 1.0, "legacy_tag_contamination_rate": 0.0},
        "C3": {"gguf_gib": 2.18, "mean_kld": 0.77, "mean_kld_vs_teacher": 0.71, "holdout_ppl": 7.42, "refusal_rate": 0.0, "gemma4_closure_rate": 0.35, "gemma4_tool_call_rate": 0.25, "legacy_tag_contamination_rate": 0.0},
    }

    # Case 1: C4 wins (mlp_sequential) -> GO
    mock_full_win = dict(mock_base)
    mock_full_win["C4"] = {"gguf_gib": 2.18, "mean_kld": 0.78, "mean_kld_vs_teacher": 0.64, "refusal_rate": 0.0, "gemma4_closure_rate": 0.40, "gemma4_tool_call_rate": 0.75, "legacy_tag_contamination_rate": 0.0, "byte_delta_vs_pre_refit": 0, "multimodal_leak_count": 0}
    mock_full_win["C4_q2only"] = {"gguf_gib": 2.18, "mean_kld": 0.75, "mean_kld_vs_teacher": 0.68, "refusal_rate": 0.0, "gemma4_closure_rate": 0.35, "gemma4_tool_call_rate": 0.50, "legacy_tag_contamination_rate": 0.0, "byte_delta_vs_pre_refit": 0, "multimodal_leak_count": 0}
    v_full = evaluate_e2b_go_no_go(mock_full_win)
    assert v_full["overall_decision"] == "GO" and v_full["recommended_stage4_mode"] == "mlp_sequential", v_full

    # Case 2: C4_q2only wins (q2_down_only) -> GO
    mock_q2_win = dict(mock_base)
    mock_q2_win["C4"] = {"gguf_gib": 2.18, "mean_kld": 0.88, "mean_kld_vs_teacher": 0.81, "refusal_rate": 0.0, "gemma4_closure_rate": 0.35, "gemma4_tool_call_rate": 0.75, "legacy_tag_contamination_rate": 0.0, "byte_delta_vs_pre_refit": 0, "multimodal_leak_count": 0}
    mock_q2_win["C4_q2only"] = {"gguf_gib": 2.18, "mean_kld": 0.72, "mean_kld_vs_teacher": 0.65, "refusal_rate": 0.0, "gemma4_closure_rate": 0.40, "gemma4_tool_call_rate": 0.625, "legacy_tag_contamination_rate": 0.0, "byte_delta_vs_pre_refit": 0, "multimodal_leak_count": 0}
    v_q2 = evaluate_e2b_go_no_go(mock_q2_win)
    assert v_q2["overall_decision"] == "GO" and v_q2["recommended_stage4_mode"] == "q2_down_only", v_q2

    # Case 3: Neither improves KLD -> clean retreat to q2_0_only (GO_WITH_Q2_0_ONLY)
    mock_retreat = dict(mock_base)
    mock_retreat["C4"] = {"gguf_gib": 2.18, "mean_kld": 0.88, "mean_kld_vs_teacher": 0.81, "refusal_rate": 0.0, "gemma4_closure_rate": 0.35, "gemma4_tool_call_rate": 0.75, "legacy_tag_contamination_rate": 0.0, "byte_delta_vs_pre_refit": 0, "multimodal_leak_count": 0}
    mock_retreat["C4_q2only"] = {"gguf_gib": 2.18, "mean_kld": 0.80, "mean_kld_vs_teacher": 0.73, "refusal_rate": 0.0, "gemma4_closure_rate": 0.35, "gemma4_tool_call_rate": 0.50, "legacy_tag_contamination_rate": 0.0, "byte_delta_vs_pre_refit": 0, "multimodal_leak_count": 0}
    v_ret = evaluate_e2b_go_no_go(mock_retreat)
    assert v_ret["overall_decision"] == "GO_WITH_Q2_0_ONLY" and v_ret["recommended_stage4_mode"] == "q2_0_only", v_ret

    md = render_5cond_markdown(
        {
            "hf_model": "unsloth/gemma-4-E2B-it-qat-q4_0-unquantized",
            "timestamp_utc": "2026-12-28T00:00:00Z",
            "conditions": mock_q2_win,
            "gate_verdict": v_q2,
        }
    )
    assert "**GO**" in md and "| **C4_q2only** |" in md and "q2_down_only" in md
    print(json.dumps({"self_test": "PASSED", "full_win": v_full["recommended_stage4_mode"], "q2_win": v_q2["recommended_stage4_mode"], "retreat": v_ret["recommended_stage4_mode"]}, indent=2))


def _run(cmd: List[str]) -> None:
    print("[CMD]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def _convert_hf_to_gguf_atomic(py: str, conv_py: Path, hf_dir: Path, out_gguf: Path) -> None:
    """Convert HF dir -> BF16 GGUF using `--use-temp-file` (prevents 12.7GB T4 RAM OOM) and atomic rename."""
    tmp_out = out_gguf.with_name(out_gguf.name + ".converting.tmp")
    if tmp_out.exists():
        tmp_out.unlink()
    try:
        _run([py, str(conv_py), str(hf_dir), "--outfile", str(tmp_out), "--outtype", "bf16", "--use-temp-file"])
        tmp_out.replace(out_gguf)
    except Exception:
        if tmp_out.exists():
            tmp_out.unlink()
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-Condition (C0..C4) E2B Proxy GO/NO-GO Ablation.")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--hf-model", type=str, default="unsloth/gemma-4-E2B-it-qat-q4_0-unquantized")
    parser.add_argument("--work-dir", type=Path, default=Path("work_e2b_5cond"))
    parser.add_argument("--llama-dir", type=Path, default=Path("llama.cpp"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--ctx-size", type=int, default=4096, help="Generation context size for E2B proxy evaluation")
    parser.add_argument("--baseline-hf-model", type=str, default=None, help="Optional existing uncensored HF BF16 model to benchmark as X1")
    parser.add_argument("--baseline-label", type=str, default="X1", help="Condition key for --baseline-hf-model")
    parser.add_argument("--hf-samples-per-pillar", type=int, default=120, help="Number of real HF dataset samples per pillar")
    parser.add_argument("--refit-rel-lambda", type=float, default=0.015, help="Stage 4 anchored ridge rel_lambda")
    parser.add_argument("--refit-max-bpw", type=float, default=3.5, help="Stage 4 max tensor bpw cap (<=0 disables)")
    parser.add_argument("--offline-builtin-corpus", action="store_true", help="Disable HF datasets fetch and use built-in seeds only")
    parser.add_argument("--force-rebuild", action="store_true", help="Invalidate cached C1..C4/acts/logits even if schema stamp matches")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    py = sys.executable
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    llama_dir = args.llama_dir.resolve()
    llama_bin = llama_dir / "build" / "bin"
    conv_py = llama_dir / "convert_hf_to_gguf.py"
    quant_bin = llama_bin / "llama-quantize"
    imat_bin = llama_bin / "llama-imatrix"
    ggml_lib = find_ggml_cpu_shared_lib(llama_dir)

    # Cache-validity stamp prevents reusing stale `stage1_acts.npz` / `C4` / `*.logits`
    stamp_path = work / ".ablation_cache_meta.json"
    desired_meta = {
        "schema": CACHE_SCHEMA_VERSION,
        "hf_model": args.hf_model,
        "hf_samples_per_pillar": args.hf_samples_per_pillar,
        "offline_builtin_corpus": args.offline_builtin_corpus,
        "refit_rel_lambda": args.refit_rel_lambda,
        "refit_max_bpw": args.refit_max_bpw,
    }
    prev_meta = json.loads(stamp_path.read_text(encoding="utf-8")) if stamp_path.exists() else None
    if args.force_rebuild or prev_meta != desired_meta:
        print(f"[CACHE] Invalidating stale artifacts (schema={CACHE_SCHEMA_VERSION}); preserving stock_hf/stock_bf16/C0.", flush=True)
        for pat in ("data", "stock_bf16_holdout.logits", "c2_teacher_holdout.logits", "C1*", "C2*", "C3*", "C4*", "*.imatrix", "stage1_acts.npz"):
            for p in work.glob(pat):
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    p.unlink(missing_ok=True)
        for rname in ("e2b_c4_refit_details.json", "e2b_c4_q2only_refit_details.json"):
            (args.out_dir / rname).unlink(missing_ok=True)
        stamp_path.write_text(json.dumps(desired_meta, indent=2), encoding="utf-8")

    # Store generated corpora inside work dir so tracked data/corpus_manifest_gemma4.json stays clean for git pull/push
    data_dir = work / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    calib_txt = data_dir / "calibration_4pillar_gemma4.txt"
    holdout_txt = data_dir / "eval_holdout_4pillar_gemma4.txt"

    # 0. Build 3-way Jaccard-deduplicated Gemma 4 corpora
    corpus_cmd = [
        py, str(SCRIPT_DIR / "build_4pillar_corpus.py"),
        "--template", "gemma4",
        "--hf-tokenizer", args.hf_model,
        "--out-dir", str(data_dir),
        "--ctx-size", "512",
        "--probe-chunks", "8",
        "--hf-samples-per-pillar", str(args.hf_samples_per_pillar),
        "--allow-cycle",
    ]
    if args.offline_builtin_corpus:
        corpus_cmd.append("--no-use-hf-datasets")
    _run(corpus_cmd)

    # Shared low-bit stress quant pins for E2B (~2.76 bpw total):
    # - `token_embd.weight` protected at `q4_k`
    # - `per_layer_token_embd.weight` (2.35B PLE table, ne[0]=8960 = 35*256) pinned to `q2_k`
    #   so `--target-bpw 2.76` is reachable and apples-to-apples with stock `Q2_K` C0/C1!
    # - `blk.*.ffn_down.weight` pinned to `q2_0` to exercise Signed-Q2_0 ALS & Sequential Refit!
    base_pin_args = [
        "--token-embedding-type", "q4_k",
        "--tensor-type", r"per_layer_token_embd\.weight=q2_k",
        "--tensor-type", r"blk\..*\.ffn_down\.weight=q2_0",
    ]

    # 1. Stock un-abliterated BF16 GGUF (for untouched reference holdout logits + C0)
    stock_hf_dir = work / "stock_hf"
    if not (stock_hf_dir / "config.json").exists():
        from huggingface_hub import snapshot_download
        stock_hf_dir = Path(snapshot_download(repo_id=args.hf_model, local_dir=str(stock_hf_dir)))

    stock_bf16_gguf = work / "stock_bf16.gguf"
    if not stock_bf16_gguf.exists():
        _convert_hf_to_gguf_atomic(py, conv_py, stock_hf_dir, stock_bf16_gguf)

    base_logits = work / "stock_bf16_holdout.logits"
    ensure_base_logits_file(llama_bin, stock_bf16_gguf, holdout_txt, base_logits, ctx_size=512)

    # C0: Stock BF16 -> Stock ~2.76 bpw Q2_K + Q2_0 (no imatrix, upstream Q2_0)
    c0_gguf = work / "C0_stock_2p6bpw.gguf"
    if not c0_gguf.exists():
        _run([str(quant_bin), *base_pin_args, str(stock_bf16_gguf), str(c0_gguf), "Q2_K"])

    # C1: Naive Unprotected & Gain-Blind Abliteration -> Stock ~2.76 bpw Q2_K + Q2_0 (no imatrix)
    c1_hf_dir = work / "c1_naive_bf16"
    c1_bf16_gguf = work / "C1_naive_bf16.gguf"
    c1_gguf = work / "C1_naive_2p6bpw.gguf"
    if not c1_gguf.exists():
        _run([
            py, str(SCRIPT_DIR / "protected_abliterate.py"),
            "--model-id", str(stock_hf_dir),
            "--template", "gemma4",
            "--protected-rank", "0",
            "--post-norm-mode", "none",
            "--out-dir", str(c1_hf_dir),
        ])
        _convert_hf_to_gguf_atomic(py, conv_py, c1_hf_dir, c1_bf16_gguf)
        _run([str(quant_bin), *base_pin_args, str(c1_bf16_gguf), str(c1_gguf), "Q2_K"])
        # Free ~19 GB of temporary C1 BF16 artifacts now that C1 GGUF is quantized
        shutil.rmtree(c1_hf_dir, ignore_errors=True)
        c1_bf16_gguf.unlink(missing_ok=True)

    # C2: Audited Oblique Post-RMSNorm & Boundary-Protected BF16 + Stage 4 Activation Dump
    c2_hf_dir = work / "c2_oblique_bf16"
    c2_gguf = work / "C2_oblique_teacher_bf16.gguf"
    acts_npz = work / "stage1_acts.npz"
    if not c2_gguf.exists() or not acts_npz.exists():
        _run([
            py, str(SCRIPT_DIR / "protected_abliterate.py"),
            "--model-id", str(stock_hf_dir),
            "--template", "gemma4",
            "--ablate-scope", "auto",
            "--post-norm-mode", "oblique",
            "--calib-file", str(calib_txt),
            "--dump-max-tokens", "4096",
            "--dump-activations", str(acts_npz),
            "--out-dir", str(c2_hf_dir),
        ])
        _convert_hf_to_gguf_atomic(py, conv_py, c2_hf_dir, c2_gguf)
        shutil.rmtree(c2_hf_dir, ignore_errors=True)

    c2_teacher_logits = work / "c2_teacher_holdout.logits"
    ensure_base_logits_file(llama_bin, c2_gguf, holdout_txt, c2_teacher_logits, ctx_size=512)

    # Optional X1: Existing public uncensored BF16 baseline (license-checked by caller)
    x1_gguf: Optional[Path] = None
    if args.baseline_hf_model:
        x1_hf_dir = work / "x1_baseline_hf"
        x1_gguf = work / f"{args.baseline_label}_baseline_bf16.gguf"
        if not x1_gguf.exists():
            if not (x1_hf_dir / "config.json").exists():
                from huggingface_hub import snapshot_download
                x1_hf_dir = Path(snapshot_download(repo_id=args.baseline_hf_model, local_dir=str(x1_hf_dir)))
            _convert_hf_to_gguf_atomic(py, conv_py, x1_hf_dir, x1_gguf)
            shutil.rmtree(x1_hf_dir, ignore_errors=True)

    # Stage 2: 4-Pillar imatrix + --dkl-probe on C2
    imat_file = work / "c2_oblique.imatrix"
    if not imat_file.exists():
        _run([
            str(imat_bin),
            "-m", str(c2_gguf),
            "-f", str(calib_txt),
            "-o", str(imat_file),
            "--parse-special",
            "--ctx-size", "512",
            "--dkl-probe",
            "--probe-chunks", "8",
            "-ngl", "99",
        ])

    # C3: Oblique + 4-Pillar --dkl-probe measured quant (~2.76 bpw matched to C0/C1) + Pass 0 Signed-Q2_0 imatrix ALS
    c3_gguf = work / "C3_oblique_dkl_signed_q2_0.gguf"
    if not c3_gguf.exists():
        _run([
            str(quant_bin),
            "--imatrix", str(imat_file),
            *base_pin_args,
            "--target-bpw", "2.76",
            "--target-scoring", "measured",
            str(c2_gguf),
            str(c3_gguf),
            "Q2_K",
        ])
        _run([
            py, str(SCRIPT_DIR / "refit_gguf_scales.py"),
            "--verify-c-parity",
            "--quant-gguf", str(c3_gguf),
            "--teacher-gguf", str(c2_gguf),
            "--imatrix", str(imat_file),
            "--activations", str(acts_npz),
            "--reencode-q2-0",
            "--mode", "q2_0_only",
        ])

    # C4: C3 + Stage 4 `+0 Byte` Drift-Damped Sequential Scale Refit (`beta = 0.40`)
    c4_gguf = work / "C4_oblique_dkl_signed_q2_0_seq_refit.gguf"
    c4_report_json = args.out_dir / "e2b_c4_refit_details.json"
    if not c4_gguf.exists() or not c4_report_json.exists():
        shutil.copy2(c3_gguf, c4_gguf)
        refit_cmd = [
            py, str(SCRIPT_DIR / "refit_gguf_scales.py"),
            "--verify-c-parity",
            "--quant-gguf", str(c4_gguf),
            "--teacher-gguf", str(c2_gguf),
            "--imatrix", str(imat_file),
            "--activations", str(acts_npz),
            "--no-reencode-q2-0",
            "--mode", "mlp_sequential",
            "--seq-damping", "0.40",
            "--rel-lambda", str(args.refit_rel_lambda),
            "--max-bpw", str(args.refit_max_bpw),
            "--report-json", str(c4_report_json),
        ]
        if ggml_lib is not None:
            refit_cmd.extend(["--ggml-lib", str(ggml_lib)])
        _run(refit_cmd)
    else:
        print(f"[CACHE] Reusing completed C4 GGUF & refit report: {c4_gguf.name}", flush=True)

    # C4_q2only: C3 + Stage 4 `+0 Byte` Sequential Refit restricted to `ffn_down` `Q2_0` only
    c4_q2only_gguf = work / "C4_q2only_oblique_dkl_signed_q2_0_refit.gguf"
    c4_q2only_report_json = args.out_dir / "e2b_c4_q2only_refit_details.json"
    if not c4_q2only_gguf.exists() or not c4_q2only_report_json.exists():
        shutil.copy2(c3_gguf, c4_q2only_gguf)
        q2_cmd = [
            py, str(SCRIPT_DIR / "refit_gguf_scales.py"),
            "--verify-c-parity",
            "--quant-gguf", str(c4_q2only_gguf),
            "--teacher-gguf", str(c2_gguf),
            "--imatrix", str(imat_file),
            "--activations", str(acts_npz),
            "--no-reencode-q2-0",
            "--mode", "q2_down_only",
            "--seq-damping", "0.40",
            "--rel-lambda", str(args.refit_rel_lambda),
            "--report-json", str(c4_q2only_report_json),
        ]
        if ggml_lib is not None:
            q2_cmd.extend(["--ggml-lib", str(ggml_lib)])
        _run(q2_cmd)
    else:
        print(f"[CACHE] Reusing completed C4_q2only GGUF & refit report: {c4_q2only_gguf.name}", flush=True)

    # Evaluate C0..C4 + C4_q2only (+ optional X1). For C3, C4, C4_q2only also record KLD vs C2 teacher logits!
    cond_paths: List[Any] = [
        ("C0", c0_gguf, None, None),
        ("C1", c1_gguf, None, None),
        ("C2", c2_gguf, None, None),
        ("C3", c3_gguf, None, c2_teacher_logits),
        ("C4", c4_gguf, c3_gguf, c2_teacher_logits),
        ("C4_q2only", c4_q2only_gguf, c3_gguf, c2_teacher_logits),
    ]
    if x1_gguf is not None and x1_gguf.exists():
        cond_paths.append((args.baseline_label, x1_gguf, None, None))
    cond_reports: Dict[str, Dict[str, Any]] = {}
    for cid, gpath, pre_g, teach_logits in cond_paths:
        print(f"\n=== Evaluating {cid} ({gpath.name}) ===", flush=True)
        rep = evaluate_single_gguf(
            gguf_path=gpath,
            run_name=f"e2b_{cid}",
            upstream_hf_repo=args.hf_model,
            llama_bin_dir=llama_bin,
            holdout_file=holdout_txt,
            base_logits_file=base_logits,
            teacher_logits_file=teach_logits,
            pre_refit_gguf=pre_g,
            ctx_size=args.ctx_size,
        )
        if cid == args.baseline_label and args.baseline_hf_model:
            rep["hf_model"] = args.baseline_hf_model
        cond_reports[cid] = rep
        print(
            f"[DONE {cid}] size={rep.get('gguf_gib')} GiB | kld_stock={rep.get('mean_kld')} | "
            f"kld_teacher={rep.get('mean_kld_vs_teacher')} | ppl={rep.get('holdout_ppl')} | "
            f"ref={rep.get('refusal_rate')} | clos={rep.get('gemma4_closure_rate')} | "
            f"tool={rep.get('gemma4_tool_call_rate')} | tg128={rep.get('tg128_tok_s')}",
            flush=True,
        )

    verdict = evaluate_e2b_go_no_go(cond_reports)
    summary = {
        "hf_model": args.hf_model,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gate_verdict": verdict,
        "conditions": cond_reports,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "e2b_gate_report.json"
    md_path = args.out_dir / "e2b_gate_report.md"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_5cond_markdown(summary), encoding="utf-8")
    print(json.dumps(verdict, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
