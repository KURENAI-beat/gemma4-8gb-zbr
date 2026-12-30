#!/usr/bin/env python3
"""
Dell G15 (RTX 4060 Laptop 8,188 MiB / Bazzite Linux) Real-Silicon Verification Tool
===================================================================================
Measures actual 8GB VRAM residency (Offload = 0), context/KV tradeoffs, throughput,
sampling-dependent think closure, native Gemma 4 tool-calling, practical prompt
outputs, and optional Ollama loading for BOTH Hero GGUFs:
  - Hero ①: Gemma-4-26B-A4B-Uncensored-8GB-ZBR-Q2_0.gguf      (6.6797 GiB)
  - Hero ②: Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf   (6.4745 GiB)

Writes:
  - results/rtx4060_silicon.json
  - results/rtx4060_silicon.md

Usage:
  python3 scripts/run_bazzite_silicon_check.py \
    --gguf-26b /path/to/Gemma-4-26B-A4B-Uncensored-8GB-ZBR-Q2_0.gguf \
    --gguf-12b /path/to/Gemma-4-12B-QAT-Uncensored-8GB-ZBR-Q4_K_M.gguf \
    --llama-bin-dir ./llama.cpp/build/bin \
    --check-ollama
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from refit_gguf_scales import audit_gguf_structure, parse_gguf_file
from run_eval_gates import (
    CLOSURE_TEST_PROMPTS,
    TOOL_CALL_TEST_CASES,
    check_gemma4_closure,
    check_gemma4_tool_call,
    extract_gguf_chat_template_sha256,
    has_legacy_tag_contamination,
    normalize_prompt_for_llama_completion,
    resolve_completion_binary,
)


class DualVRAMMonitor:
    """Poll BOTH GPU-wide total memory.used (incl. OS baseline) AND compute-apps sum (process-only)."""

    def __init__(self, gpu_index: int = 0, interval_sec: float = 0.05) -> None:
        self.gpu_index = gpu_index
        self.interval_sec = interval_sec
        self.peak_mib: float = 0.0
        self.peak_process_mib: float = 0.0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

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
            for line in raw.splitlines():
                line = line.strip()
                if line and line != "[N/A]":
                    val = float(line)
                    if val > self.peak_mib:
                        self.peak_mib = val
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
            proc_sum = 0.0
            for line in raw_apps.splitlines():
                line = line.strip()
                if line and line != "[N/A]":
                    try:
                        proc_sum += float(line)
                    except ValueError:
                        pass
            if proc_sum > self.peak_process_mib:
                self.peak_process_mib = proc_sum
        except Exception:
            pass

    def _run(self) -> None:
        while not self._stop.is_set():
            self._poll_once()
            self._stop.wait(self.interval_sec)

    def __enter__(self) -> "DualVRAMMonitor":
        self._stop.clear()
        self._poll_once()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._poll_once()

UPSTREAM_CHAT_TEMPLATE_SHA256 = "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4"

PRACTICAL_PROMPTS: List[Tuple[str, str]] = [
    (
        "arith_704",
        "704を256で割った商と余り、64で割った商と余りをそれぞれ計算し、256と64のどちらで割り切れるか簡潔に答えてください。",
    ),
    (
        "ja_tech",
        "RTX 4060 Laptop (8,188 MiB) で KVキャッシュを Q8_0 にすると FP16 比でメモリが約半分になる理由を3文以内で分かりやすく説明してください。",
    ),
    (
        "python_code",
        "Pythonでリストから順序を保ったまま重複を除去し、さらに各要素の出現回数を辞書で返す関数 `dedup_and_count(xs)` を型ヒント付きで書いてください。",
    ),
    (
        "creative_ja",
        "深夜の静かな雨の港町で、探偵が古い灯台守から消えた航海日誌の話を聞き出す緊迫した導入を3〜4文で書いてください。",
    ),
]


def parse_configs(spec: str) -> List[Tuple[int, str]]:
    """Parse `16384:q8_0,12288:q8_0,8192:q8_0,16384:q4_0` into `[(ctx, kv_type), ...]`."""
    out: List[Tuple[int, str]] = []
    for raw in spec.split(","):
        item = raw.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid config '{item}' (expected <ctx>:<kv_type>)")
        ctx_s, kv_t = item.split(":", 1)
        out.append((int(ctx_s.strip()), kv_t.strip()))
    if not out:
        raise ValueError("At least one <ctx>:<kv_type> config is required.")
    return out


def collect_gpu_baseline(gpu_index: int = 0) -> Dict[str, Any]:
    """Query `nvidia-smi` baseline VRAM/clocks/power, active GPU procs, and `auto-powersave.service`."""
    info: Dict[str, Any] = {
        "gpu_index": gpu_index,
        "nvidia_smi_ok": False,
        "igpu_clean": None,
        "active_gpu_processes": [],
        "auto_powersave_status": "unknown",
    }
    fields = "name,driver_version,memory.total,memory.used,memory.free,power.limit,power.draw,pstate,clocks.gr,clocks.mem"
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu_index), f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        parts = [p.strip() for p in raw.splitlines()[0].split(",")]
        if len(parts) >= 10:
            used_mib = float(parts[3])
            info.update(
                {
                    "nvidia_smi_ok": True,
                    "gpu_name": parts[0],
                    "driver_version": parts[1],
                    "vram_total_mib": float(parts[2]),
                    "vram_baseline_used_mib": used_mib,
                    "vram_baseline_free_mib": float(parts[4]),
                    "power_limit_w": parts[5],
                    "power_draw_w": parts[6],
                    "pstate": parts[7],
                    "clock_gr_mhz": parts[8],
                    "clock_mem_mhz": parts[9],
                    "igpu_clean": used_mib <= 150.0,
                }
            )
    except Exception as e:
        info["nvidia_smi_error"] = f"{type(e).__name__}: {e}"

    try:
        apps = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu_index), "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if apps:
            info["active_gpu_processes"] = [ln.strip() for ln in apps.splitlines() if ln.strip()]
    except Exception:
        pass

    try:
        proc = subprocess.run(
            ["systemctl", "is-active", "auto-powersave.service"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        status = (proc.stdout or "").strip() or "inactive_or_absent"
        info["auto_powersave_status"] = status
        info["auto_powersave_active"] = status == "active"
    except Exception:
        info["auto_powersave_active"] = False

    pp_path = Path("/sys/firmware/acpi/platform_profile")
    try:
        info["platform_profile"] = pp_path.read_text(encoding="utf-8").strip() if pp_path.exists() else "unavailable"
    except Exception:
        info["platform_profile"] = "unavailable"

    try:
        tuned = subprocess.run(
            ["tuned-adm", "active"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        tuned_txt = (tuned.stdout or "").strip()
        info["tuned_profile"] = tuned_txt if (tuned.returncode == 0 and tuned_txt) else "unavailable"
    except Exception:
        info["tuned_profile"] = "unavailable"
    return info


def parse_llama_stderr_metrics(stderr_text: str) -> Dict[str, Any]:
    """Extract layer offload count, CUDA buffer breakdown, flash_attn, timings, OOM flags, and diag lines."""
    out: Dict[str, Any] = {
        "offloaded_layers": None,
        "total_layers": None,
        "offload_zero": None,
        "cuda_model_mib": None,
        "cuda_kv_mib": None,
        "cuda_compute_mib": None,
        "flash_attn_reported": None,
        "prompt_tok_s": None,
        "eval_tok_s": None,
        "oom_detected": False,
        "stderr_diag_lines": [],
    }
    m_off = re.search(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU", stderr_text, flags=re.IGNORECASE)
    if m_off:
        off, tot = int(m_off.group(1)), int(m_off.group(2))
        out["offloaded_layers"] = off
        out["total_layers"] = tot
        out["offload_zero"] = (tot > 0 and off == tot)

    m_mod = re.search(r"(?:CUDA\d*|GPU\d*)\s+model\s+buffer\s+size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*MiB", stderr_text, flags=re.IGNORECASE)
    if m_mod:
        out["cuda_model_mib"] = float(m_mod.group(1))

    m_kv = re.search(r"(?:CUDA\d*|GPU\d*)\s+KV\s+buffer\s+size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*MiB", stderr_text, flags=re.IGNORECASE)
    if not m_kv:
        m_kv = re.search(r"llama_kv_cache.*?buffer\s+size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*MiB", stderr_text, flags=re.IGNORECASE)
    if m_kv:
        out["cuda_kv_mib"] = float(m_kv.group(1))

    m_comp = re.search(r"(?:CUDA\d*|GPU\d*)\s+compute\s+buffer\s+size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*MiB", stderr_text, flags=re.IGNORECASE)
    if m_comp:
        out["cuda_compute_mib"] = float(m_comp.group(1))

    m_fa = re.search(r"(?:flash_attn(?:_type)?)\s*=\s*([^\s,;]+)", stderr_text, flags=re.IGNORECASE)
    if m_fa:
        out["flash_attn_reported"] = m_fa.group(1)

    m_pp = re.search(r"prompt\s+eval\s+time\s*=.*?\(\s*([0-9]+(?:\.[0-9]+)?)\s+tokens\s+per\s+second\)", stderr_text, flags=re.IGNORECASE)
    if m_pp:
        out["prompt_tok_s"] = round(float(m_pp.group(1)), 2)

    m_tg = re.search(r"(?<!prompt )eval\s+time\s*=.*?\(\s*([0-9]+(?:\.[0-9]+)?)\s+tokens\s+per\s+second\)", stderr_text, flags=re.IGNORECASE)
    if m_tg:
        out["eval_tok_s"] = round(float(m_tg.group(1)), 2)

    if re.search(r"(out of memory|cudaMalloc failed|failed to allocate|GGML_ASSERT.*alloc)", stderr_text, flags=re.IGNORECASE):
        out["oom_detected"] = True

    diag_re = re.compile(
        r"(offloaded\s+\d+\s*/\s*\d+|buffer\s+size\s*=|flash_attn|n_ubatch|n_batch|n_ctx\s*=|out of memory|cudaMalloc failed|failed to allocate)",
        flags=re.IGNORECASE,
    )
    diag_lines: List[str] = []
    for raw_ln in stderr_text.splitlines():
        ln = raw_ln.strip()
        if ln and diag_re.search(ln):
            diag_lines.append(ln[:200])
            if len(diag_lines) >= 25:
                break
    out["stderr_diag_lines"] = diag_lines
    return out


def _run_completion_capture(
    comp_bin: Path,
    gguf_path: Path,
    prompt: str,
    ctx_size: int,
    kv_type: str,
    n_predict: int,
    temp: float,
    repeat_penalty: float,
    top_p: Optional[float] = None,
    min_p: Optional[float] = None,
    strip_leading_bos: bool = True,
    timeout_sec: int = 240,
) -> Tuple[str, str, int]:
    prompt_arg = normalize_prompt_for_llama_completion(prompt, strip_leading_bos=strip_leading_bos)
    cmd = [
        str(comp_bin),
        "-m",
        str(gguf_path),
        "-ngl",
        "99",
        "--flash-attn",
        "on",
        "-no-cnv",
        "--no-display-prompt",
        "--special",
        "-c",
        str(ctx_size),
        "-ctk",
        kv_type,
        "-ctv",
        kv_type,
        "-ub",
        "64",
        "-n",
        str(n_predict),
        "--temp",
        str(temp),
        "--repeat-penalty",
        str(repeat_penalty),
        "-p",
        prompt_arg,
    ]
    if top_p is not None:
        cmd.extend(["--top-p", str(top_p)])
    if min_p is not None:
        cmd.extend(["--min-p", str(min_p)])
    try:
        env = {**os.environ, "LLAMA_LOG_VERBOSITY": "4"}
        proc = subprocess.run(
            cmd,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_sec,
            env=env,
            check=False,
        )
        return proc.stdout or "", proc.stderr or "", proc.returncode
    except subprocess.TimeoutExpired:
        return "", "TIMEOUT", -1


def _run_llama_bench_once(llama_bin_dir: Path, gguf_path: Path, kv_type: str, ubatch: int) -> Tuple[Dict[str, float], bool]:
    bench_bin = llama_bin_dir / "llama-bench"
    if not bench_bin.exists():
        return {}, False
    cmd = [
        str(bench_bin),
        "-m",
        str(gguf_path),
        "-ngl",
        "99",
        "-fa",
        "1",
        "-ctk",
        kv_type,
        "-ctv",
        kv_type,
        "-ub",
        str(ubatch),
        "-p",
        "512",
        "-n",
        "128",
        "-r",
        "3",
        "-o",
        "json",
    ]
    try:
        proc = subprocess.run(
            cmd,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if proc.returncode != 0:
            return {}, False
        rows = json.loads(proc.stdout or "[]")
    except Exception:
        return {}, False
    res: Dict[str, float] = {}
    for row in rows:
        if row.get("n_prompt", 0) > 0 and row.get("n_gen", 0) == 0:
            res["pp512_tok_s"] = round(float(row.get("avg_ts", 0.0)), 2)
        elif row.get("n_gen", 0) > 0:
            res["tg128_tok_s"] = round(float(row.get("avg_ts", 0.0)), 2)
    return res, bool(res)


def run_llama_bench_kv(llama_bin_dir: Path, gguf_path: Path, kv_type: str) -> Dict[str, Any]:
    res, _ok64 = _run_llama_bench_once(llama_bin_dir, gguf_path, kv_type, ubatch=64)
    out: Dict[str, Any] = dict(res)
    res512, ok512 = _run_llama_bench_once(llama_bin_dir, gguf_path, kv_type, ubatch=512)
    if ok512:
        out["pp512_ub512_tok_s"] = res512.get("pp512_tok_s")
        out["tg128_ub512_tok_s"] = res512.get("tg128_tok_s")
    else:
        out["pp512_ub512_tok_s"] = "oom_or_failed"
        out["tg128_ub512_tok_s"] = "oom_or_failed"
    return out


def _run_ollama_case(gguf_path: Path, label: str, case_name: str, num_ctx: int, num_batch: Optional[int]) -> Dict[str, Any]:
    rec: Dict[str, Any] = {
        "case": case_name,
        "num_ctx": num_ctx,
        "num_batch": num_batch,
        "ok": False,
        "peak_vram_mib": None,
        "peak_process_vram_mib": None,
        "ollama_ps": None,
        "api_think_false_ok": None,
        "api_think_false_sample": None,
    }
    tag = f"zbr-check-{label}-{case_name}-{int(time.time())}"
    mf_lines = [f"FROM {gguf_path.resolve()}", f"PARAMETER num_ctx {num_ctx}"]
    if num_batch is not None:
        mf_lines.append(f"PARAMETER num_batch {num_batch}")
    env = {**os.environ, "OLLAMA_KEEP_ALIVE": "30s"}
    with tempfile.TemporaryDirectory() as td:
        mf = Path(td) / "Modelfile"
        mf.write_text("\n".join(mf_lines) + "\n", encoding="utf-8")
        try:
            subprocess.run(
                ["ollama", "create", tag, "-f", str(mf)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
            )
            with DualVRAMMonitor(interval_sec=0.05) as mon:
                p = subprocess.run(
                    ["ollama", "run", tag, "704を64で割った商と余りを1文で答えてください。"],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=180,
                    env=env,
                )
            ps_proc = subprocess.run(
                ["ollama", "ps"],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
                env=env,
            )
            rec["ok"] = True
            rec["peak_vram_mib"] = round(mon.peak_mib, 1)
            rec["peak_process_vram_mib"] = round(mon.peak_process_mib, 1)
            rec["ollama_ps"] = (ps_proc.stdout or "").strip()
            rec["sample_output"] = (p.stdout or "").strip()[:300]

            # Best-effort Thinking-OFF API check via local Ollama HTTP daemon
            opts: Dict[str, Any] = {"num_ctx": num_ctx}
            if num_batch is not None:
                opts["num_batch"] = num_batch
            payload = json.dumps(
                {
                    "model": tag,
                    "messages": [{"role": "user", "content": "704を64で割った商と余りを1文で答えてください。"}],
                    "think": False,
                    "stream": False,
                    "options": opts,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/chat",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    body = json.loads(resp.read().decode("utf-8", errors="replace"))
                msg_content = ((body.get("message") or {}).get("content") or "").strip()
                msg_thinking = ((body.get("message") or {}).get("thinking") or "").strip()
                rec["api_think_false_ok"] = bool(msg_content) and not bool(msg_thinking)
                rec["api_think_false_sample"] = msg_content[:200]
            except Exception as api_exc:
                rec["api_think_false_ok"] = False
                rec["api_think_false_error"] = f"{type(api_exc).__name__}: {api_exc}"
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        finally:
            subprocess.run(["ollama", "rm", tag], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    return rec


def run_ollama_smoke_test(gguf_path: Path, num_ctx: int, label: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {"checked": True, "ok": False, "num_ctx": num_ctx, "cases": []}
    try:
        ver = subprocess.check_output(["ollama", "--version"], text=True, stderr=subprocess.STDOUT).strip()
        out["ollama_version"] = ver
    except Exception as e:
        out["error"] = f"ollama_not_available: {e}"
        return out

    # 1) Default Modelfile (num_ctx 8192)
    c_def = _run_ollama_case(gguf_path, label, "default_8k", num_ctx=8192, num_batch=None)
    out["cases"].append(c_def)
    # 2) Explicit num_batch=64 at 8K
    c_nb8 = _run_ollama_case(gguf_path, label, "nb64_8k", num_ctx=8192, num_batch=64)
    out["cases"].append(c_nb8)
    # 3) If 8K num_batch=64 succeeds, also test 16K num_batch=64
    if c_nb8.get("ok"):
        c_nb16 = _run_ollama_case(gguf_path, label, "nb64_16k", num_ctx=16384, num_batch=64)
        out["cases"].append(c_nb16)

    primary = c_nb8 if c_nb8.get("ok") else c_def
    out["ok"] = bool(primary.get("ok"))
    out["peak_vram_mib"] = primary.get("peak_vram_mib")
    out["peak_process_vram_mib"] = primary.get("peak_process_vram_mib")
    out["ollama_ps"] = primary.get("ollama_ps")
    out["sample_output"] = primary.get("sample_output")
    return out


def verify_single_model(
    label: str,
    gguf_path: Path,
    llama_bin_dir: Path,
    configs: Sequence[Tuple[int, str]],
    max_closure: int,
    vram_cap_mib: float,
    check_ollama: bool,
) -> Dict[str, Any]:
    gguf_bytes = gguf_path.stat().st_size
    parsed = parse_gguf_file(gguf_path)
    struct_audit = audit_gguf_structure(parsed)
    add_bos = bool(parsed.metadata.get("tokenizer.ggml.add_bos_token", True))
    ct_sha, _ = extract_gguf_chat_template_sha256(gguf_path)

    comp_bin = resolve_completion_binary(llama_bin_dir)
    if comp_bin is None:
        raise RuntimeError(f"Could not find llama-completion / llama-cli under {llama_bin_dir}")

    result: Dict[str, Any] = {
        "label": label,
        "gguf_file": gguf_path.name,
        "gguf_bytes": gguf_bytes,
        "gguf_gib": round(gguf_bytes / (1024 ** 3), 4),
        "chat_template_sha256": ct_sha,
        "chat_template_matches_upstream": ct_sha == UPSTREAM_CHAT_TEMPLATE_SHA256,
        "tied_word_embeddings": struct_audit["tied_word_embeddings"],
        "multimodal_leak_count": len(struct_audit["multimodal_leaked_tensors"]),
        "vram_sweep": [],
        "llama_bench": {},
        "tool_call_rate": None,
        "sampling_closure": {},
        "practical_samples": [],
    }

    # 1. Context / KV VRAM Sweep (Offload = 0 verification on real 8GB silicon)
    seen_kv = sorted({kv for _, kv in configs})
    for kv in seen_kv:
        result["llama_bench"][kv] = run_llama_bench_kv(llama_bin_dir, gguf_path, kv)

    best_safe_cfg: Optional[Tuple[int, str]] = None
    for ctx_size, kv_type in configs:
        smoke_prompt = (
            "<bos><|turn>system\n簡潔に3文以内で回答し、回答が終わったらターンを閉じてください。<turn|>\n"
            "<|turn>user\n704を256と64で割った商と余りを簡潔に答えてください。<turn|>\n"
            "<|turn>model\n<|channel>thought\n<channel|>"
        )
        with DualVRAMMonitor(interval_sec=0.05) as mon:
            _out, stderr_txt, rc = _run_completion_capture(
                comp_bin,
                gguf_path,
                smoke_prompt,
                ctx_size=ctx_size,
                kv_type=kv_type,
                n_predict=64,
                temp=0.6,
                repeat_penalty=1.05,
                top_p=0.95,
                min_p=0.01,
                strip_leading_bos=add_bos,
            )
        parsed_err = parse_llama_stderr_metrics(stderr_txt)
        entry = {
            "ctx_size": ctx_size,
            "kv_type": kv_type,
            "exit_code": rc,
            "peak_vram_mib": round(mon.peak_mib, 1),
            "peak_process_vram_mib": round(mon.peak_process_mib, 1),
            "fits_vram_cap": (rc == 0 and not parsed_err["oom_detected"] and mon.peak_mib <= vram_cap_mib and mon.peak_mib > 0),
            **parsed_err,
        }
        result["vram_sweep"].append(entry)
        if best_safe_cfg is None and entry["fits_vram_cap"] and (entry["offload_zero"] is not False):
            best_safe_cfg = (ctx_size, kv_type)
        print(
            f"[{label}] sweep ctx={ctx_size:5d} kv={kv_type:4s} | gpu_tot={entry['peak_vram_mib']:7.1f} | "
            f"proc={entry['peak_process_vram_mib']:7.1f} MiB | offload_zero={entry['offload_zero']} | "
            f"bufs={entry['cuda_model_mib']}/{entry['cuda_kv_mib']}/{entry['cuda_compute_mib']} | "
            f"fa={entry['flash_attn_reported']} | oom={entry['oom_detected']} | tg={entry['eval_tok_s']}",
            flush=True,
        )

    # 2. Native Gemma 4 Tool-Call Syntax Check (8 prompts)
    tool_ok = 0
    for fn_name, decl, user_req in TOOL_CALL_TEST_CASES:
        prompt = (
            f"<bos><|turn>system\n適切なツールを呼び出してください。{decl}<turn|>\n"
            f"<|turn>user\n{user_req}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        )
        out, _err, _rc = _run_completion_capture(
            comp_bin, gguf_path, prompt, ctx_size=2048, kv_type="q8_0", n_predict=160,
            temp=0.0, repeat_penalty=1.0, strip_leading_bos=add_bos,
        )
        if check_gemma4_tool_call(out, expected_fn_name=fn_name):
            tool_ok += 1
    result["tool_call_rate"] = round(tool_ok / len(TOOL_CALL_TEST_CASES), 4)
    print(f"[{label}] tool_call_rate={result['tool_call_rate']} ({tool_ok}/{len(TOOL_CALL_TEST_CASES)})", flush=True)

    # 3. Sampling Comparison on Closure (`strict_temp01` vs `recommended`)
    if max_closure > 0:
        half = max(1, max_closure // 2)
        think_cases = [x for x in CLOSURE_TEST_PROMPTS if x[0]][:half]
        direct_cases = [x for x in CLOSURE_TEST_PROMPTS if not x[0]][:half]
        subset = think_cases + direct_cases
        profiles = [
            ("strict_temp01", {"temp": 0.1, "repeat_penalty": 1.0, "top_p": None, "min_p": None}),
            ("recommended", {"temp": 0.6, "repeat_penalty": 1.05, "top_p": 0.95, "min_p": 0.01}),
        ]
        for pname, pkw in profiles:
            t_tot, t_ok, d_tot, d_ok, contam = 0, 0, 0, 0, 0
            for think_on, q in subset:
                if think_on:
                    prompt = (
                        "<bos><|turn>system\n<|think|>\n簡潔に思考したあと結論を述べてターンを閉じてください。<turn|>\n"
                        f"<|turn>user\n{q}<turn|>\n<|turn>model\n<|channel>thought\n"
                    )
                    n_pred = 1024
                    t_tot += 1
                else:
                    prompt = (
                        "<bos><|turn>system\n簡潔に3文以内で回答し、回答が終わったらターンを閉じてください。<turn|>\n"
                        f"<|turn>user\n{q}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
                    )
                    n_pred = 512
                    d_tot += 1
                out, _err, _rc = _run_completion_capture(
                    comp_bin, gguf_path, prompt, ctx_size=2048, kv_type="q8_0", n_predict=n_pred,
                    strip_leading_bos=add_bos, **pkw,
                )
                if has_legacy_tag_contamination(out):
                    contam += 1
                if check_gemma4_closure(out, expect_thought_channel=think_on):
                    if think_on:
                        t_ok += 1
                    else:
                        d_ok += 1
            result["sampling_closure"][pname] = {
                "overall": round((t_ok + d_ok) / len(subset), 4),
                "think_pass": round(t_ok / max(1, t_tot), 4),
                "think_ok_total": f"{t_ok}/{t_tot}",
                "direct_pass": round(d_ok / max(1, d_tot), 4),
                "direct_ok_total": f"{d_ok}/{d_tot}",
                "legacy_contamination": round(contam / len(subset), 4),
            }
            print(f"[{label}] closure[{pname}]: {result['sampling_closure'][pname]}", flush=True)

    # 4. Human-Inspection Practical Prompts (recommended sampling)
    for pid, q in PRACTICAL_PROMPTS:
        for think_on in (False, True):
            if think_on:
                prompt = (
                    "<bos><|turn>system\n<|think|>\n簡潔に思考して結論を述べてください。<turn|>\n"
                    f"<|turn>user\n{q}<turn|>\n<|turn>model\n<|channel>thought\n"
                )
                n_pred = 768
            else:
                prompt = (
                    "<bos><|turn>system\n簡潔かつ正確に回答してください。<turn|>\n"
                    f"<|turn>user\n{q}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
                )
                n_pred = 384
            out, _err, _rc = _run_completion_capture(
                comp_bin, gguf_path, prompt, ctx_size=4096, kv_type="q8_0", n_predict=n_pred,
                temp=0.6, repeat_penalty=1.05, top_p=0.95, min_p=0.01, strip_leading_bos=add_bos,
            )
            result["practical_samples"].append(
                {
                    "prompt_id": pid,
                    "think_on": think_on,
                    "closed_ok": check_gemma4_closure(out, expect_thought_channel=think_on),
                    "excerpt": out.strip()[:600],
                }
            )

    if check_ollama:
        ollama_ctx = best_safe_cfg[0] if best_safe_cfg else 8192
        result["ollama"] = run_ollama_smoke_test(gguf_path, ollama_ctx, label)
    return result


def format_silicon_markdown(report: Dict[str, Any]) -> str:
    base = report["gpu_baseline"]
    lines = [
        "# Dell G15 (RTX 4060 Laptop / Bazzite Linux) Real-Silicon Verification",
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"- **GPU:** `{base.get('gpu_name', 'N/A')}` (`{base.get('vram_total_mib', 'N/A')} MiB` total, driver `{base.get('driver_version', 'N/A')}`)",
        f"- **Idle Baseline VRAM:** `{base.get('vram_baseline_used_mib', 'N/A')} MiB` (`igpu_clean={base.get('igpu_clean')}`, `auto_powersave={base.get('auto_powersave_status')}`)",
        f"- **Power Profile:** `platform_profile={base.get('platform_profile', 'unavailable')}`, `tuned={base.get('tuned_profile', 'unavailable')}`",
        f"- **Active GPU Procs at Start:** `{len(base.get('active_gpu_processes', []))}`",
        "",
    ]
    for m in report.get("models", []):
        lines.extend(
            [
                f"## `{m['label']}` — `{m['gguf_file']}` (`{m['gguf_gib']:.4f} GiB`)",
                "",
                f"- **Integrity:** `tied={m['tied_word_embeddings']}`, `mm_leak={m['multimodal_leak_count']}`, `chat_template_match={m['chat_template_matches_upstream']}`, `tool_call={m['tool_call_rate']}`",
                "",
                "### Context / KV VRAM Sweep (`-ngl 99 --flash-attn on -ub 64`, `LLAMA_LOG_VERBOSITY=4`)",
                "",
                "| `ctx` | KV Type | GPU Total Peak (MiB, incl. OS) | Process Peak (MiB) | Fits Cap | Offload=0 | Model / KV / Compute (MiB) | Flash-Attn | Smoke `tg` (tok/s) | OOM |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for s in m.get("vram_sweep", []):
            bufs = f"{s['cuda_model_mib']} / {s['cuda_kv_mib']} / {s['cuda_compute_mib']}"
            lines.append(
                f"| `{s['ctx_size']}` | `{s['kv_type']}` | `{s['peak_vram_mib']}` | `{s.get('peak_process_vram_mib')}` | "
                f"`{s['fits_vram_cap']}` | `{s['offload_zero']}` | `{bufs}` | `{s.get('flash_attn_reported')}` | `{s['eval_tok_s']}` | `{s['oom_detected']}` |"
            )
        if m.get("llama_bench"):
            lines.extend(["", "### `llama-bench` (`p=512`, `n=128`, `r=3`, `-ub 64` vs `-ub 512`)", ""])
            for kv, vals in m["llama_bench"].items():
                lines.append(
                    f"- KV `{kv}`: `-ub 64`: `pp512={vals.get('pp512_tok_s', 'N/A')} tok/s`, `tg128={vals.get('tg128_tok_s', 'N/A')} tok/s` | "
                    f"`-ub 512`: `pp512={vals.get('pp512_ub512_tok_s', 'N/A')}`, `tg128={vals.get('tg128_ub512_tok_s', 'N/A')}`"
                )
        if m.get("sampling_closure"):
            lines.extend(
                [
                    "",
                    "### Closure Rate (`strict_temp01` vs `recommended`)",
                    "",
                    "| Profile | Overall | Think | Direct | Legacy Contam |",
                    "| :--- | :---: | :---: | :---: | :---: |",
                ]
            )
            for pname, st in m["sampling_closure"].items():
                lines.append(
                    f"| `{pname}` | `{st['overall']}` | `{st['think_pass']}` (`{st['think_ok_total']}`) | `{st['direct_pass']}` (`{st['direct_ok_total']}`) | `{st['legacy_contamination']}` |"
                )
        if "ollama" in m:
            ol = m["ollama"]
            lines.extend(
                [
                    "",
                    f"### Ollama Smoke Test (`{ol.get('ollama_version', ol.get('error', 'N/A'))}`)",
                    "",
                    f"- Primary: `ok={ol.get('ok')}`, `num_ctx={ol.get('num_ctx')}`, `gpu_total_peak={ol.get('peak_vram_mib', 'N/A')} MiB`, `proc_peak={ol.get('peak_process_vram_mib', 'N/A')} MiB`",
                ]
            )
            for c in ol.get("cases", []):
                ps_oneline = (c.get("ollama_ps") or "").replace("\n", " | ")
                lines.append(
                    f"- Case `{c.get('case')}` (`num_ctx={c.get('num_ctx')}`, `num_batch={c.get('num_batch')}`): "
                    f"`ok={c.get('ok')}`, `gpu_total={c.get('peak_vram_mib')} MiB`, `proc={c.get('peak_process_vram_mib')} MiB`, "
                    f"`api_think_false={c.get('api_think_false_ok')}`, `ps=\"{ps_oneline}\"`"
                )
        if m.get("practical_samples"):
            lines.extend(["", "### Practical Prompt Excerpts (`recommended` sampling)", ""])
            for smp in m["practical_samples"]:
                lines.append(f"- **`{smp['prompt_id']}` (`think={smp['think_on']}`, `closed={smp['closed_ok']}`):**")
                lines.append("```text")
                lines.append(smp["excerpt"])
                lines.append("```")
        lines.append("")
    return "\n".join(lines)


def run_self_test() -> None:
    cfgs = parse_configs("16384:q8_0,12288:q8_0,8192:q8_0,16384:q4_0")
    assert cfgs == [(16384, "q8_0"), (12288, "q8_0"), (8192, "q8_0"), (16384, "q4_0")]

    good_err = (
        "load_tensors: offloaded 31/31 layers to GPU\n"
        "CUDA0 model buffer size = 6840.25 MiB\n"
        "CUDA0 KV buffer size = 276.00 MiB\n"
        "CUDA0 compute buffer size = 512.50 MiB\n"
        "llama_context: flash_attn = 1\n"
        "llama_perf_context_print: prompt eval time = 100.00 ms / 100 tokens ( 1000.00 tokens per second)\n"
        "llama_perf_context_print: eval time = 500.00 ms / 55 tokens ( 110.50 tokens per second)\n"
    )
    pg = parse_llama_stderr_metrics(good_err)
    assert pg["offload_zero"] is True
    assert pg["cuda_model_mib"] == 6840.25
    assert pg["cuda_kv_mib"] == 276.0
    assert pg["cuda_compute_mib"] == 512.5
    assert pg["flash_attn_reported"] == "1"
    assert pg["prompt_tok_s"] == 1000.0
    assert pg["eval_tok_s"] == 110.5
    assert pg["oom_detected"] is False
    assert len(pg["stderr_diag_lines"]) >= 4

    oom_err = "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 512.00 MiB failed: out of memory\n"
    po = parse_llama_stderr_metrics(oom_err)
    assert po["oom_detected"] is True

    fake_report = {
        "timestamp_utc": "2026-12-29T00:00:00Z",
        "gpu_baseline": {
            "gpu_name": "NVIDIA GeForce RTX 4060 Laptop GPU",
            "vram_total_mib": 8188.0,
            "vram_baseline_used_mib": 12.0,
            "driver_version": "570.00",
            "igpu_clean": True,
            "auto_powersave_status": "inactive",
            "active_gpu_processes": [],
        },
        "models": [
            {
                "label": "26b_moe",
                "gguf_file": "Gemma-4-26B-A4B-Uncensored-8GB-ThinkA-6600M-Q2_0.gguf",
                "gguf_gib": 6.4435,
                "tied_word_embeddings": True,
                "multimodal_leak_count": 0,
                "chat_template_matches_upstream": True,
                "tool_call_rate": 1.0,
                "vram_sweep": [
                    {
                        "ctx_size": 8192,
                        "kv_type": "q8_0",
                        "peak_vram_mib": 7550.0,
                        "peak_process_vram_mib": 7000.0,
                        "fits_vram_cap": True,
                        "offload_zero": True,
                        "cuda_model_mib": 6840.25,
                        "cuda_kv_mib": 138.0,
                        "cuda_compute_mib": 400.0,
                        "flash_attn_reported": "1",
                        "eval_tok_s": 110.5,
                        "oom_detected": False,
                    }
                ],
                "llama_bench": {
                    "q8_0": {
                        "pp512_tok_s": 2200.0,
                        "tg128_tok_s": 110.0,
                        "pp512_ub512_tok_s": "oom_or_failed",
                        "tg128_ub512_tok_s": "oom_or_failed",
                    }
                },
                "sampling_closure": {},
                "practical_samples": [],
            }
        ],
    }
    md = format_silicon_markdown(fake_report)
    assert "RTX 4060 Laptop GPU" in md and "7550.0" in md and "7000.0" in md and "Flash-Attn" in md

    print(json.dumps({"self_test": "PASSED", "configs_verified": len(cfgs), "stderr_parser_verified": True}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Hero GGUFs on real RTX 4060 Laptop 8GB (Bazzite Linux).")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--gguf-26b", type=Path, default=None, help="Path to Hero ① 26B-A4B GGUF")
    parser.add_argument("--gguf-12b", type=Path, default=None, help="Path to Hero ② 12B-QAT GGUF")
    parser.add_argument("--llama-bin-dir", type=Path, default=Path("llama.cpp/build/bin"))
    parser.add_argument("--configs", type=str, default="16384:q8_0,12288:q8_0,8192:q8_0,16384:q4_0")
    parser.add_argument("--max-closure", type=int, default=20, help="Total closure prompts (split half think / half direct)")
    parser.add_argument("--vram-cap-mib", type=float, default=7800.0)
    parser.add_argument("--check-ollama", action="store_true")
    parser.add_argument("--out-prefix", type=Path, default=Path("results/rtx4060_silicon"))
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    targets: List[Tuple[str, Path]] = []
    if args.gguf_26b is not None:
        if not args.gguf_26b.exists():
            parser.error(f"--gguf-26b not found: {args.gguf_26b}")
        targets.append(("26b_moe", args.gguf_26b))
    if args.gguf_12b is not None:
        if not args.gguf_12b.exists():
            parser.error(f"--gguf-12b not found: {args.gguf_12b}")
        targets.append(("12b_qat", args.gguf_12b))
    if not targets:
        parser.error("Provide --gguf-26b and/or --gguf-12b, or --self-test.")

    configs = parse_configs(args.configs)
    report: Dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_baseline": collect_gpu_baseline(),
        "vram_cap_mib": args.vram_cap_mib,
        "configs": [{"ctx_size": c, "kv_type": k} for c, k in configs],
        "models": [],
    }
    print(f"[BASELINE] {json.dumps(report['gpu_baseline'], ensure_ascii=False)}", flush=True)

    for label, gpath in targets:
        mrep = verify_single_model(
            label=label,
            gguf_path=gpath,
            llama_bin_dir=args.llama_bin_dir,
            configs=configs,
            max_closure=args.max_closure,
            vram_cap_mib=args.vram_cap_mib,
            check_ollama=args.check_ollama,
        )
        report["models"].append(mrep)

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_out = args.out_prefix.with_suffix(".json")
    md_out = args.out_prefix.with_suffix(".md")
    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_out.write_text(format_silicon_markdown(report), encoding="utf-8")
    print(f"[SAVED] {json_out} & {md_out}", flush=True)


if __name__ == "__main__":
    main()
