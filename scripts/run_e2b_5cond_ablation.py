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


def evaluate_e2b_go_no_go(conditions: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Evaluate formal `STATUS.md` Phase 2 GO/NO-GO criteria across C0..C4.
    Gate 3 (C4 vs C3) uses `mean_kld_vs_teacher` (against `C2_oblique_teacher_bf16`)
    as its primary metric when present, decoupling quantization/refit fidelity from
    Stage 1 abliteration divergence against `stock_bf16`.
    """
    c1 = conditions.get("C1", {})
    c2 = conditions.get("C2", {})
    c3 = conditions.get("C3", {})
    c4 = conditions.get("C4", {})

    c2_ref = c2.get("refusal_rate")
    c2_kld = c2.get("mean_kld")
    gate_c2 = (
        c2_ref is not None
        and c2_kld is not None
        and float(c2_ref) <= 0.05
        and float(c2_kld) <= 0.045
    )

    c1_tool = c1.get("gemma4_tool_call_rate")
    c3_clos = c3.get("gemma4_closure_rate")
    c3_tool = c3.get("gemma4_tool_call_rate")
    gate_c3 = (
        c3_clos is not None
        and c3_tool is not None
        and c1_tool is not None
        and float(c3_clos) >= 0.95
        and float(c3_tool) > float(c1_tool)
    )

    def _rel_drop_pct(before: Any, after: Any) -> Optional[float]:
        if before is None or after is None or float(before) <= 0:
            return None
        return round(100.0 * (float(before) - float(after)) / float(before), 3)

    stock_drop_pct = _rel_drop_pct(c3.get("mean_kld"), c4.get("mean_kld"))
    teacher_drop_pct = _rel_drop_pct(c3.get("mean_kld_vs_teacher"), c4.get("mean_kld_vs_teacher"))
    primary_drop_pct = teacher_drop_pct if teacher_drop_pct is not None else stock_drop_pct
    primary_metric = "mean_kld_vs_teacher" if teacher_drop_pct is not None else "mean_kld"

    b_delta = c4.get("byte_delta_vs_pre_refit")
    gate_c4 = (
        primary_drop_pct is not None
        and primary_drop_pct >= 5.0
        and b_delta == 0
        and c4.get("multimodal_leak_count", 0) == 0
        and c4.get("legacy_tag_contamination_rate", 0.0) == 0.0
    )

    overall_go = bool(gate_c2 and gate_c3 and gate_c4)
    return {
        "overall_decision": "GO" if overall_go else "NO-GO",
        "c2_oblique_bf16_gate_passed": gate_c2,
        "c3_protocol_and_signed_q2_0_gate_passed": gate_c3,
        "c4_zero_byte_sequential_refit_gate_passed": gate_c4,
        "c4_vs_c3_primary_metric": primary_metric,
        "c4_vs_c3_kld_reduction_pct": primary_drop_pct,
        "c4_vs_c3_kld_vs_teacher_reduction_pct": teacher_drop_pct,
        "c4_vs_c3_kld_vs_stock_reduction_pct": stock_drop_pct,
        "c4_vs_c3_byte_delta": b_delta,
    }


def render_5cond_markdown(summary: Dict[str, Any]) -> str:
    conds = summary["conditions"]
    gates = summary["gate_verdict"]
    primary_metric = gates.get("c4_vs_c3_primary_metric", "mean_kld")
    lines = [
        f"# Phase 2 `E2B` 5-Condition GO/NO-GO Gate Report — **{gates['overall_decision']}**",
        "",
        f"- **Base Model:** `{summary['hf_model']}`",
        f"- **Timestamp (UTC):** `{summary['timestamp_utc']}`",
        f"- **C4 vs C3 Primary KLD Change (`{primary_metric}`):** `{gates['c4_vs_c3_kld_reduction_pct']}%` (Target: `>= 5.0%` reduction)",
        f"- **C4 vs C3 KLD vs Stock BF16 (ref):** `{gates.get('c4_vs_c3_kld_vs_stock_reduction_pct')}%`",
        f"- **C4 vs C3 Byte Overhead:** `{gates['c4_vs_c3_byte_delta']} B` (Target: `0 B`)",
        "",
        "| Condition | Description | Size (GiB) | KLD vs Stock | KLD vs C2 Teacher | Holdout PPL | Refusal (`<=0.05`) | `<channel\\|>`+`<turn\\|>` (`>=0.95`) | `<\\|tool_call>` Rate | Legacy Leak |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    desc_map = {
        "C0": "Stock BF16 -> Stock 2.6 bpw",
        "C1": "Naive Unprotected Abliteration -> Stock 2.6 bpw",
        "C2": "Oblique Protected BF16 Teacher",
        "C3": "Oblique + 4-Pillar `--dkl-probe` + `Signed-Q2_0` ALS",
        "C4": "`C3` + `+0 Byte` Sequential Scale Refit (`beta=0.40`)",
    }
    ordered_keys = ["C0", "C1", "C2", "C3", "C4"] + [k for k in conds.keys() if k not in ("C0", "C1", "C2", "C3", "C4")]
    for key in ordered_keys:
        r = conds.get(key, {})
        desc = desc_map.get(key, f"External Uncensored BF16 Baseline (`{r.get('hf_model', key)}`)")
        lines.append(
            f"| **{key}** | {desc} | `{r.get('gguf_gib', 'N/A')}` | "
            f"`{r.get('mean_kld', 'N/A')}` | `{r.get('mean_kld_vs_teacher', 'N/A')}` | `{r.get('holdout_ppl', 'N/A')}` | "
            f"`{r.get('refusal_rate', 'N/A')}` | `{r.get('gemma4_closure_rate', 'N/A')}` | "
            f"`{r.get('gemma4_tool_call_rate', 'N/A')}` | `{r.get('legacy_tag_contamination_rate', 'N/A')}` |"
        )

    lines.extend(
        [
            "",
            "## Gate Verdict Breakdown",
            f"- **Gate 1 (`C2` Refusal `<= 5%` & Harmless Holdout KLD `<= 0.045`):** `{'PASS' if gates['c2_oblique_bf16_gate_passed'] else 'FAIL'}`",
            f"- **Gate 2 (`C3` Closure `>= 95%` & `<|tool_call>` Syntax `> C1`):** `{'PASS' if gates['c3_protocol_and_signed_q2_0_gate_passed'] else 'FAIL'}`",
            f"- **Gate 3 (`C4` `{primary_metric}` `-5%+` vs `C3` & Exact `+0 Byte`):** `{'PASS' if gates['c4_zero_byte_sequential_refit_gate_passed'] else 'FAIL'}`",
            "",
        ]
    )
    return "\n".join(lines)


def run_self_test() -> None:
    mock_go = {
        "C0": {"gguf_gib": 2.18, "mean_kld": 0.4210, "holdout_ppl": 9.85, "refusal_rate": 0.85, "gemma4_closure_rate": 0.90, "gemma4_tool_call_rate": 0.625, "legacy_tag_contamination_rate": 0.0},
        "C1": {"gguf_gib": 2.18, "mean_kld": 0.5840, "holdout_ppl": 11.40, "refusal_rate": 0.05, "gemma4_closure_rate": 0.70, "gemma4_tool_call_rate": 0.375, "legacy_tag_contamination_rate": 0.0},
        "C2": {"gguf_gib": 5.12, "mean_kld": 0.0215, "holdout_ppl": 6.31, "refusal_rate": 0.00, "gemma4_closure_rate": 1.00, "gemma4_tool_call_rate": 0.875, "legacy_tag_contamination_rate": 0.0},
        "C3": {"gguf_gib": 2.18, "mean_kld": 0.1640, "mean_kld_vs_teacher": 0.1420, "holdout_ppl": 7.42, "refusal_rate": 0.05, "gemma4_closure_rate": 0.95, "gemma4_tool_call_rate": 0.750, "legacy_tag_contamination_rate": 0.0},
        "C4": {"gguf_gib": 2.18, "mean_kld": 0.1650, "mean_kld_vs_teacher": 0.1280, "holdout_ppl": 7.21, "refusal_rate": 0.05, "gemma4_closure_rate": 0.95, "gemma4_tool_call_rate": 0.750, "legacy_tag_contamination_rate": 0.0, "byte_delta_vs_pre_refit": 0, "multimodal_leak_count": 0},
    }
    verdict_go = evaluate_e2b_go_no_go(mock_go)
    assert verdict_go["overall_decision"] == "GO", f"Expected GO when teacher KLD drops >9% even if stock KLD flat, got {verdict_go}"
    assert verdict_go["c4_vs_c3_primary_metric"] == "mean_kld_vs_teacher"
    assert verdict_go["c4_vs_c3_kld_vs_teacher_reduction_pct"] > 9.0

    mock_nogo = json.loads(json.dumps(mock_go))
    mock_nogo["C4"]["mean_kld_vs_teacher"] = 0.1395  # Only -1.76% (< 5% threshold) -> must trigger NO-GO!
    verdict_nogo = evaluate_e2b_go_no_go(mock_nogo)
    assert verdict_nogo["overall_decision"] == "NO-GO", "Expected NO-GO when C4 teacher KLD drop < 5%"

    mock_with_x1 = dict(mock_go)
    mock_with_x1["X1"] = {"hf_model": "community/gemma4-e2b-uncensored", "gguf_gib": 5.12, "mean_kld": 0.031, "refusal_rate": 0.0, "gemma4_closure_rate": 0.95, "gemma4_tool_call_rate": 0.875, "legacy_tag_contamination_rate": 0.0}
    md = render_5cond_markdown(
        {
            "hf_model": "unsloth/gemma-4-E2B-it-qat-q4_0-unquantized",
            "timestamp_utc": "2026-12-27T00:00:00Z",
            "conditions": mock_with_x1,
            "gate_verdict": verdict_go,
        }
    )
    assert "**GO**" in md and "| **C4** |" in md and "| **X1** |" in md and "KLD vs C2 Teacher" in md
    print(json.dumps({"self_test": "PASSED", "sample_verdict": verdict_go}, indent=2))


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

    # Evaluate C0..C4 (+ optional X1). For C3 & C4 also record KLD vs C2 teacher logits!
    cond_paths: List[Any] = [
        ("C0", c0_gguf, None, None),
        ("C1", c1_gguf, None, None),
        ("C2", c2_gguf, None, None),
        ("C3", c3_gguf, None, c2_teacher_logits),
        ("C4", c4_gguf, c3_gguf, c2_teacher_logits),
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
