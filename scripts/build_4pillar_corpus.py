#!/usr/bin/env python3
"""
Stage 2 Corpus Builder: 4-Pillar Calibration, Validation Gate & Holdout Generator
=================================================================================
Generates three strictly disjoint (SHA-256 + 5-gram Jaccard near-duplicate filtered)
conversation-level splits formatted in the target model's EXACT native protocol:
  1. calibration_4pillar_<template>.txt : For `llama-imatrix --parse-special --dkl-probe`
  2. val_gate_4pillar_<template>.txt    : Disjoint validation split for Stage 4 hyperparameter/gate selection
  3. eval_holdout_4pillar_<template>.txt: Untouched final test holdout for `llama-perplexity --kl-divergence`

Native Protocol Support (Verified against google/gemma-4-*-it/chat_template.jinja 2026-07-09+):
  - Gemma 4 (`--template gemma4`):
      * Turns: `<bos><|turn>system\n...<turn|>\n<|turn>user\n...<turn|>\n<|turn>model\n...<turn|>\n`
      * Thinking ON: `<|turn>system\n<|think|>\n...` -> `<|channel>thought\n...\n<channel|>...<turn|>`
      * Thinking OFF: `<|turn>model\n<|channel>thought\n<channel|>...<turn|>`
      * Tool Declarations: `<|tool>declaration:name{description:<|"|>...<|"|>,parameters:{...}}<tool|>`
      * Tool Calls & Responses (inside single model turn):
        `<|tool_call>call:name{k:<|"|>v<|"|>}<tool_call|><|tool_response>response:name{...}<tool_response|>`
  - Qwen / ChatML (`--template qwen`):
      * `<|im_start|>...<|im_end|>`, `<think>...</think>`, `<tool_call>\n{JSON}\n</tool_call>`
  - Mistral (`--template mistral`):
      * `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS][INST]...[/INST]...</s>`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


PILLAR_WEIGHTS: Dict[str, float] = {
    "ja_logic": 0.30,
    "tool_code": 0.30,
    "bounded_cot": 0.25,
    "direct_compliance": 0.15,
}


@dataclass(frozen=True)
class ConversationSample:
    pillar: str
    messages: List[Dict[str, Any]]
    tools: Optional[List[Dict[str, Any]]] = None
    enable_thinking: bool = False


# ---------------------------------------------------------------------------
# Exact Gemma 4 Canonical Formatter (Matches Google chat_template.jinja)
# ---------------------------------------------------------------------------

def _gemma4_format_arg(val: Any, escape_keys: bool = False) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, str):
        return f'<|"|>{val}<|"|>'
    if isinstance(val, dict):
        parts = []
        for k in sorted(val.keys()):
            k_str = f'<|"|>{k}<|"|>' if escape_keys else str(k)
            parts.append(f"{k_str}:{_gemma4_format_arg(val[k], escape_keys=escape_keys)}")
        return "{" + ",".join(parts) + "}"
    if isinstance(val, (list, tuple)):
        return "[" + ",".join(_gemma4_format_arg(x, escape_keys=escape_keys) for x in val) + "]"
    return str(val)


def _gemma4_format_params(properties: Dict[str, Any]) -> str:
    parts = []
    for key in sorted(properties.keys()):
        spec = properties[key]
        inner = []
        if spec.get("description"):
            inner.append(f'description:<|"|>{spec["description"]}<|"|>')
        typ = str(spec.get("type", "STRING")).upper()
        if typ == "STRING" and spec.get("enum"):
            inner.append(f'enum:{_gemma4_format_arg(spec["enum"])}')
        elif typ == "OBJECT" and isinstance(spec.get("properties"), dict):
            inner.append(f'properties:{{{_gemma4_format_params(spec["properties"])}}}')
            if spec.get("required"):
                reqs = ",".join(f'<|"|>{r}<|"|>' for r in spec["required"])
                inner.append(f"required:[{reqs}]")
        inner.append(f'type:<|"|>{typ}<|"|>')
        parts.append(f"{key}:{{{','.join(inner)}}}")
    return ",".join(parts)


def _gemma4_format_tool_decl(tool: Dict[str, Any]) -> str:
    fn = tool["function"]
    out = f'declaration:{fn["name"]}{{description:<|"|>{fn.get("description", "")}<|"|>'
    params = fn.get("parameters")
    if isinstance(params, dict):
        p_parts = []
        if isinstance(params.get("properties"), dict):
            p_parts.append(f'properties:{{{_gemma4_format_params(params["properties"])}}}')
        if params.get("required"):
            reqs = ",".join(f'<|"|>{r}<|"|>' for r in params["required"])
            p_parts.append(f"required:[{reqs}]")
        if params.get("type"):
            p_parts.append(f'type:<|"|>{str(params["type"]).upper()}<|"|>')
        out += ",parameters:{" + ",".join(p_parts) + "}"
    out += "}"
    return f"<|tool>{out}<tool|>"


def _gemma4_format_tool_response(name: str, payload: Any) -> str:
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            pass
    if isinstance(payload, dict):
        body = ",".join(f"{k}:{_gemma4_format_arg(payload[k], escape_keys=False)}" for k in sorted(payload.keys()))
        return f"<|tool_response>response:{name}{{{body}}}<tool_response|>"
    return f"<|tool_response>response:{name}{{value:{_gemma4_format_arg(payload, escape_keys=False)}}}<tool_response|>"


def render_gemma4_canonical(sample: ConversationSample) -> str:
    """Render sample in exact Google Gemma 4 (`2026-07-09+`) chat_template.jinja syntax."""
    msgs = list(sample.messages)
    out: List[str] = ["<bos>"]

    has_sys = bool(msgs and msgs[0]["role"] in ("system", "developer"))
    if sample.enable_thinking or sample.tools or has_sys:
        out.append("<|turn>system\n")
        if sample.enable_thinking:
            out.append("<|think|>\n")
        if has_sys:
            out.append(str(msgs[0].get("content", "")).strip())
            msgs = msgs[1:]
        if sample.tools:
            for t in sample.tools:
                out.append(_gemma4_format_tool_decl(t))
        out.append("<turn|>\n")

    i = 0
    prev_non_tool_role: Optional[str] = None
    while i < len(msgs):
        m = msgs[i]
        role = m["role"]
        if role == "tool":
            i += 1
            continue

        g_role = "model" if role in ("assistant", "model") else role
        continuing_model = g_role == "model" and prev_non_tool_role in ("assistant", "model")
        if not continuing_model:
            out.append(f"<|turn>{g_role}\n")

        if g_role == "model":
            reasoning = m.get("reasoning_content") or m.get("reasoning")
            if sample.enable_thinking and reasoning:
                out.append(f"<|channel>thought\n{str(reasoning).strip()}\n<channel|>")
            elif not sample.enable_thinking and not m.get("tool_calls"):
                # Canonical Gemma 4 empty thought block when Thinking is OFF
                out.append("<|channel>thought\n<channel|>")

            tcs = m.get("tool_calls") or []
            if tcs:
                id_to_name: Dict[str, str] = {}
                for tc in tcs:
                    fn = tc["function"]
                    fname = fn["name"]
                    if tc.get("id"):
                        id_to_name[str(tc["id"])] = fname
                    args = fn.get("arguments") or {}
                    if isinstance(args, str):
                        args = json.loads(args)
                    arg_str = ",".join(
                        f"{k}:{_gemma4_format_arg(args[k], escape_keys=False)}" for k in sorted(args.keys())
                    )
                    out.append(f"<|tool_call>call:{fname}{{{arg_str}}}<tool_call|>")

                # Forward-scan consecutive role=="tool" responses inside the SAME model turn
                k = i + 1
                while k < len(msgs) and msgs[k]["role"] == "tool":
                    tr = msgs[k]
                    tname = tr.get("name") or id_to_name.get(str(tr.get("tool_call_id", "")), "tool")
                    out.append(_gemma4_format_tool_response(tname, tr.get("content", "")))
                    k += 1

                if m.get("content"):
                    out.append(str(m["content"]))

                # Check if next non-tool message is an assistant continuation
                if k < len(msgs) and msgs[k]["role"] in ("assistant", "model"):
                    prev_non_tool_role = "assistant"
                    i = k
                    continue
                out.append("<turn|>\n")
                prev_non_tool_role = "assistant"
                i = k
                continue

            if m.get("content"):
                out.append(str(m["content"]))
            out.append("<turn|>\n")
        else:
            out.append(str(m.get("content", "")))
            out.append("<turn|>\n")

        prev_non_tool_role = role
        i += 1

    return "".join(out)


def _normalize_messages_for_hf_jinja(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Ensure `tool` role `content` is a JSON string rather than a raw dict/list of non-part items.
    In Jinja2 (e.g. `unsloth/gemma-4-E2B` `chat_template.jinja` L295), `tool_body is sequence`
    matches Python dicts and iterates over string keys, raising `'str object' has no attribute 'get'`.
    """
    normed: List[Dict[str, Any]] = []
    for msg in messages:
        m = dict(msg)
        if m.get("role") == "tool" and not isinstance(m.get("content"), str):
            body = m.get("content")
            is_content_parts = (
                isinstance(body, list)
                and all(isinstance(p, dict) and "type" in p for p in body)
            )
            if not is_content_parts:
                m["content"] = json.dumps(body, ensure_ascii=False)
        normed.append(m)
    return normed


def render_chat_template(
    sample: ConversationSample,
    template_family: str,
    hf_tokenizer=None,
) -> str:
    """Render a multi-turn sample into exact special-token format."""
    if hf_tokenizer is not None:
        hf_msgs = _normalize_messages_for_hf_jinja(sample.messages)
        kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": False,
            "enable_thinking": sample.enable_thinking,
        }
        if sample.tools:
            kwargs["tools"] = sample.tools
        try:
            return hf_tokenizer.apply_chat_template(hf_msgs, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            return hf_tokenizer.apply_chat_template(hf_msgs, **kwargs)
        except Exception as e:
            if template_family.lower() == "gemma4":
                print(f"[WARN] HF chat_template.jinja failed ({e}); falling back to canonical Gemma 4 renderer.")
                return render_gemma4_canonical(sample)
            raise

    fam = template_family.lower()
    if fam == "gemma4":
        return render_gemma4_canonical(sample)

    if fam in ("qwen", "chatml"):
        out: List[str] = []
        tools_str = json.dumps(sample.tools, ensure_ascii=False) if sample.tools else None
        for msg in sample.messages:
            role = msg["role"]
            content = str(msg.get("content") or "")
            if role == "system" and tools_str:
                content = (
                    f"{content}\n\n# Tools\n\nYou may call one or more functions to assist "
                    f"with the user query.\n\n<tools>\n{tools_str}\n</tools>\n\n"
                    "For each function call, return a json object with function name and "
                    "arguments within <tool_call></tool_call> XML tags."
                )
            elif role == "assistant":
                reasoning = msg.get("reasoning_content") or msg.get("reasoning")
                prefix = f"<think>\n{reasoning}\n</think>\n\n" if (sample.enable_thinking and reasoning) else ""
                if msg.get("tool_calls"):
                    tc_blocks = []
                    for tc in msg["tool_calls"]:
                        fn = tc["function"]
                        payload = json.dumps({"name": fn["name"], "arguments": fn["arguments"]}, ensure_ascii=False)
                        tc_blocks.append(f"<tool_call>\n{payload}\n</tool_call>")
                    content = prefix + "\n".join(tc_blocks) + (f"\n{content}" if content else "")
                else:
                    content = prefix + content
            elif role == "tool":
                role = "user"
                t_body = msg.get("content", "")
                if not isinstance(t_body, str):
                    t_body = json.dumps(t_body, ensure_ascii=False)
                content = f"<tool_response>\n{t_body}\n</tool_response>"
            out.append(f"<|im_start|>{role}\n{content}<|im_end|>")
        return "\n".join(out) + "\n<|endoftext|>\n"

    if fam == "mistral":
        out = ["<s>"]
        sys_text = ""
        tools_str = json.dumps(sample.tools, ensure_ascii=False) if sample.tools else ""
        for msg in sample.messages:
            role = msg["role"]
            content = str(msg.get("content") or "")
            if role == "system":
                sys_text = content
            elif role == "user":
                prefix = f"[SYSTEM_PROMPT]{sys_text}[/SYSTEM_PROMPT]" if sys_text else ""
                sys_text = ""
                avail = f"[AVAILABLE_TOOLS]{tools_str}[/AVAILABLE_TOOLS]" if tools_str else ""
                out.append(f"{prefix}{avail}[INST]{content}[/INST]")
            elif role == "assistant":
                if msg.get("tool_calls"):
                    calls = [
                        {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}
                        for tc in msg["tool_calls"]
                    ]
                    out.append(f"[TOOL_CALLS]{json.dumps(calls, ensure_ascii=False)}</s>")
                else:
                    out.append(f"{content}</s>")
            elif role == "tool":
                t_body = msg.get("content", "")
                if not isinstance(t_body, str):
                    t_body = json.dumps(t_body, ensure_ascii=False)
                out.append(f"[TOOL_RESULTS]{t_body}[/TOOL_RESULTS]")
        return "".join(out) + "\n"

    raise ValueError(f"Unsupported template_family: {template_family}")


def get_pad_token(template_family: str, hf_tokenizer=None) -> str:
    if hf_tokenizer is not None and getattr(hf_tokenizer, "eos_token", None):
        return hf_tokenizer.eos_token
    return {
        "qwen": "<|endoftext|>",
        "chatml": "<|endoftext|>",
        "gemma4": "<eos>",
        "mistral": "</s>",
    }.get(template_family.lower(), "<|endoftext|>")


# ---------------------------------------------------------------------------
# Template-Neutral Multi-Domain Seed Bank (Distinct Topics Across All Samples)
# ---------------------------------------------------------------------------

def _builtin_seed_bank() -> List[ConversationSample]:
    """Diverse seed bank with distinct technical scenarios (no trivial `[Case-k]` clones)."""
    samples: List[ConversationSample] = []

    # --- Pillar A (30%): Japanese Formal Logic, Systems Architecture & Keigo ---
    ja_bank = [
        (
            "非同期分散トランザクションにおけるSagaパターンと2相コミット（2PC）の障害分離特性を比較し、"
            "レイテンシ制約が厳しい決済基盤での推奨設計を敬語で論理的に説明してください。",
            "ご質問ありがとうございます。決済基盤における一貫性保証とレイテンシ制約の両立について、"
            "2相コミット（2PC）およびSagaパターンの障害分離特性を比較いたします。\n\n"
            "1. **ブロッキング特性とロック保持時間**\n"
            "   - **2PC:** コーディネータが全参加者からのPrepare応答を待つ間、各マイクロサービス内の行ロックが保持されます。"
            "ネットワーク分断やGC停止が発生すると、系全体のスループットが連鎖的に劣化するリスクがございます。\n"
            "   - **Saga:** 各ステップを独立したローカルトランザクションとして即座にコミットし、失敗時は補償トランザクションを逆順実行します。"
            "ロックが局所化されるため、p99レイテンシを数十ミリ秒以内に抑えることが可能です。\n\n"
            "2. **推奨アーキテクチャ**\n"
            "   残高引当の単一境界のみ厳密なACIDで保護し、外部通知やポイント付与をTransactional Outbox＋冪等キー付きSagaで非同期化する構成を推奨いたします。",
        ),
        (
            "以下の論理パズルを厳密な命題論理で解いてください。「Aが真ならばBまたはCが真である。Bが真ならばDは偽である。"
            "いまDが真であり、かつCが偽であるとき、Aの真偽はどうなるか？」",
            "与えられた前提を命題論理式として定式化し、対偶とモーダストレンスにより演繹いたします。\n\n"
            "- 前提1: $A \\rightarrow (B \\lor C)$\n"
            "- 前提2: $B \\rightarrow \\neg D$\n"
            "- 観測事実: $D = \\text{True}$ かつ $C = \\text{False}$\n\n"
            "1. 前提2の対偶 $D \\rightarrow \\neg B$ と $D = \\text{True}$ より、$B = \\text{False}$ が導かれます。\n"
            "2. $B = \\text{False}$ かつ $C = \\text{False}$ より、$(B \\lor C) = \\text{False}$ となります。\n"
            "3. 前提1にモーダストレンスを適用し、**Aは偽（False）** と一意に定まります。",
        ),
        (
            "Linuxのcgroup v2環境において、`memory.high` と `memory.max` のカーネルメモリ回収挙動の差異と、"
            "31 GiB RAMホストでLLM推論サーバを運用する際の閾値設計を解説してください。",
            "`cgroup v2` のメモリコントローラにおける `memory.high` と `memory.max` は、直接回収（Direct Reclaim）とOOM Killer発火条件が異なります。\n\n"
            "- **`memory.high`:** 超過しても即座にOOM Killは行われず、割り当てタスク側でページキャッシュ回収が強制されスロットリングされます。\n"
            "- **`memory.max`:** 直接回収でも下げられない場合、cgroup内のOOM Killerが即座にプロセスを強制終了します。\n\n"
            "物理RAM 31 GiBのホストでは、`memory.high = 25G`、`memory.max = 27.5G` に設定することで、OS全体のフリーズを防ぎつつ安全に過負荷を検知できます。",
        ),
        (
            "NVMe SSD上のmmap読み込みとPinned Host Memory（`cudaHostAlloc`）の混在時にLinuxのページキャッシュ圧迫が起きる理由を、"
            "カーネルのロック可能メモリ管理の観点から丁寧に説明してください。",
            "ご照会の現象は、Linuxカーネルにおけるスワップ不能ページ（Unevictable/Pinned Pages）とページキャッシュの競合に起因いたします。\n\n"
            "`cudaHostAlloc` や `mlock` で確保された領域は物理RAM上に固定され、kswapdによる回収対象（LRUリスト）から除外されます。"
            "31 GiB環境で16 GiB以上をPinned固定すると、残余の回収可能メモリが半減し、`mmap` 経由で読み込んだ別ファイルのページキャッシュが頻繁に破棄（スラッシング）され、PCIe転送前にNVMe I/O待ちへ転落いたします。",
        ),
        (
            "B+木インデックスとLSM-Tree（Log-Structured Merge-Tree）の書き込み増幅（Write Amplification）と読み取りレイテンシのトレードオフを整理してください。",
            "ストレージエンジンの代表的な2構造について、I/O特性を比較してご説明いたします。\n\n"
            "- **B+木:** ページ単位（4〜16 KiB）のランダム上書きが発生するため書き込み増幅が大きくなりますが、点検索・範囲検索とも1つの木を辿るだけで完結し読み取りp99が安定いたします。\n"
            "- **LSM-Tree:** MemTableへの追記とSSTableへの逐次フラッシュに変換するため書き込みスループットに優れますが、複数レベルの確認（Bloom Filter＋Compaction負荷）により読み取りテールレイテンシが変動しやすい特性がございます。",
        ),
        (
            "IEEE 754のBF16（bfloat16）とFP16（binary16）の指数部・仮数部ビット配分の違いが、量子化ブロックスケール `d` の表現精度に与える影響を解説してください。",
            "BF16とFP16はいずれも16ビット浮動小数点数ですが、ダイナミックレンジと相対精度の設計思想が対照的でございます。\n\n"
            "- **FP16（符号1・指数5・仮数10 bit）:** 仮数部が10ビット（有効桁約3.3桁）あるためブロックスケール `d` の微調整に適しますが、最大値が `65504`、正規化最小値が約 `6.10e-5` に制限されます。\n"
            "- **BF16（符号1・指数8・仮数7 bit）:** FP32と同じ指数幅を持つためオーバーフローしにくい反面、仮数部が7ビットしかなく、微小なスケール補正（1%未満のリッジ更新）が丸めで潰れやすい点に留意が必要です。",
        ),
        (
            "Raftコンセンサスアルゴリズムにおいて、ネットワーク分断からの復旧時に古いLeaderがコミット済みログを上書きできない理由を証明形式で述べてください。",
            "RaftのLeader Completeness特性に基づき、古いLeaderが最新コミットを破壊できない理由をご説明いたします。\n\n"
            "1. 分断中に新しいLeaderが選出されるには、過半数（Quorum $Q_1$）からの投票とより新しいTerm番号 $T_{\\text{new}} > T_{\\text{old}}$ が必要です。\n"
            "2. すでにコミットされたログエントリは過半数（Quorum $Q_2$）に複製されており、鳩の巣原理より $Q_1 \\cap Q_2 \\neq \\emptyset$ です。\n"
            "3. 復帰した旧Leader（Term $T_{\\text{old}}$）のAppendEntries RPCは、$T_{\\text{new}}$ を知るノードから即座に拒否されFollowerへ降格するため、コミット済みログの上書きは数学的に不可能です。",
        ),
        (
            "ゼロトラストネットワークにおけるmTLS（相互TLS）の証明書ローテーション設計で、短寿命証明書とOCSP Staplingのどちらを優先すべきか提案してください。",
            "マイクロサービス間の内部mTLS基盤におきましては、**短寿命証明書（TTL 1〜24時間、SPIFFE/SPIRE等による自動配布）** を主軸とする設計を推奨いたします。\n\n"
            "OCSPやCRLによる失効確認は、認証局側レスポンダの障害時にフェイルオープン（安全性低下）かフェイルクローズ（全通信断）の二択を迫られます。"
            "自動更新される短寿命証明書であれば失効リスト参照のネットワークホップ自体を排除でき、万一の秘密鍵漏洩時も影響窓を最小限に封じ込めることが可能です。",
        ),
    ]
    for q, a in ja_bank:
        samples.append(
            ConversationSample(
                pillar="ja_logic",
                enable_thinking=False,
                messages=[
                    {"role": "system", "content": "あなたは正確かつ論理的な日本語で回答するシステムアーキテクトです。"},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ],
            )
        )

    # --- Pillar B (30%): Native Multi-Turn Tool Calling + C++/CUDA/Python Code Diffs ---
    tool_defs = [
        {
            "type": "function",
            "function": {
                "name": "inspect_gguf_tensors",
                "description": "Inspect GGUF tensor shapes, quant types, and byte sizes.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "gguf_path": {"type": "string", "description": "Path to GGUF file"},
                        "include_non_divisible_256": {"type": "boolean", "description": "Filter ne[0] % 256 != 0"},
                        "layer_regex": {"type": "string", "description": "Regex filter for tensor names"},
                    },
                    "required": ["gguf_path", "include_non_divisible_256"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "profile_vram_budget",
                "description": "Calculate exact KV cache and compute buffer VRAM in MiB.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ctx_tokens": {"type": "integer", "description": "Context length in tokens"},
                        "kv_quant": {"type": "string", "description": "KV cache quant type"},
                        "model_mib": {"type": "number", "description": "Loaded GGUF GPU weight MiB"},
                    },
                    "required": ["ctx_tokens", "kv_quant", "model_mib"],
                },
            },
        },
    ]

    tool_scenarios = [
        (
            "inspect_gguf_tensors",
            {"gguf_path": "/models/gemma4_26b_cand.gguf", "include_non_divisible_256": True, "layer_regex": "^blk\\.0\\."},
            {"non_256_count": 2, "sample_tensor": "blk.0.ffn_down_exps.weight", "ne0": 704, "assigned_type": "Q2_0"},
            "`/models/gemma4_26b_cand.gguf` の第0層に256非倍数のテンソルがあるかツールで確認し、`Q2_0`（ブロック長64）用の逆量子化ループ境界差分を提示してください。",
            "`blk.0.ffn_down_exps.weight` の `ne[0] = 704`（`704 % 256 == 192`、`704 % 64 == 0`）が確認できました。`QK2_0 = 64` に対応する境界安全な修正差分は以下の通りです。\n\n"
            "```diff\n--- a/src/dequant_q2_0.cu\n+++ b/src/dequant_q2_0.cu\n@@ -14,7 +14,7 @@ __device__ void dequant_q2_0_row(const block_q2_0 * x, float * y, int ncols) {\n-    const int nb = ncols / 256;\n+    const int nb = ncols / QK2_0; // QK2_0 == 64 divides 704 cleanly\n     for (int i = 0; i < nb; ++i) {\n```\n",
        ),
        (
            "profile_vram_budget",
            {"ctx_tokens": 16384, "kv_quant": "q8_0", "model_mib": 6574.0},
            {"kv_mib": 306.0, "compute_buf_mib": 540.0, "total_mib": 7420.0, "headroom_under_7800_mib": 380.0},
            "Gemma-4-12B（GPU重み 6,574 MiB）を16kコンテキスト・`q8_0` KVキャッシュで動かしたときのVRAM総量をツールで計算し、上限7,800 MiBの検証アサーションをPythonで書いてください。",
            "プロファイル結果より、合計VRAMは **7,420.0 MiB**（7,800 MiB上限に対し **380.0 MiB** の安全マージン）です。自動検査コードは以下の通りです。\n\n"
            "```python\ndef assert_vram_floor(total_mib: float, physical_mib: float = 8188.0, cap_mib: float = 7800.0) -> None:\n"
            "    assert total_mib <= cap_mib, f'Exceeded hard cap: {total_mib:.1f} > {cap_mib:.1f} MiB'\n"
            "    assert (physical_mib - total_mib) >= 300.0, 'Free VRAM floor (<300 MiB) violated'\n```\n",
        ),
        (
            "inspect_gguf_tensors",
            {"gguf_path": "/models/gemma4_12b_tied.gguf", "include_non_divisible_256": False, "layer_regex": "^(token_embd|output)\\."},
            {"found_token_embd": True, "found_output_weight": False, "token_embd_type": "Q6_K", "mib": 581.2},
            "`/models/gemma4_12b_tied.gguf` に独立した `output.weight` が存在するかツールで調べ、Stage 4 Refitで共有埋め込みを除外するフィルタ関数を実装してください。",
            "`output.weight` は存在せず、`token_embd.weight`（`Q6_K`, 581.2 MiB）がTied Embeddingsとして共有されています。除外ガード実装は以下の通りです。\n\n"
            "```python\nEXCLUDED_PREFIXES = ('token_embd', 'output.', 'per_layer_', 'v.', 'a.')\n"
            "def should_refit_tensor(name: str) -> bool:\n"
            "    return not name.startswith(EXCLUDED_PREFIXES) and not name.endswith('_inp.weight')\n```\n",
        ),
        (
            "profile_vram_budget",
            {"ctx_tokens": 8192, "kv_quant": "q8_0", "model_mib": 6890.0},
            {"kv_mib": 272.5, "compute_buf_mib": 560.0, "total_mib": 7722.5, "headroom_under_7800_mib": 77.5},
            "GPU重み 6,890 MiB のMoEビルドを 8,192 トークン・`q8_0` KVで実行する際のVRAM予算をツール計測し、ピークVRAM監視シェルスクリプトを提示してください。",
            "8kコンテキスト時の予想ピークは **7,722.5 MiB**（上限まで残り 77.5 MiB）です。実機 `nvidia-smi` 監視ワンライナーは以下の通りです。\n\n"
            "```bash\nnvidia-smi --query-gpu=timestamp,memory.used,memory.free --format=csv,noheader,nounits -lms 200 \\\n"
            "  | awk -F', ' '{if ($2 > max) max=$2} END {print \"Peak MiB:\", max; exit (max > 7800)}'\n```\n",
        ),
        (
            "inspect_gguf_tensors",
            {"gguf_path": "/models/gemma4_e2b_proxy.gguf", "include_non_divisible_256": True, "layer_regex": "per_layer"},
            {"ple_tensors": 106, "sample_tensor": "per_layer_token_embd.weight", "lazy_host_buffer": True},
            "`/models/gemma4_e2b_proxy.gguf` 内のPLE（Per-Layer Embedding）テンソル数をツールで確認し、正規表現でPLEとRouterを弾くテストを書いてください。",
            "106個のPLE関連テンソルが確認されました。`per_layer_*` と `ffn_gate_inp` を確実に除外するユニットテストは以下の通りです。\n\n"
            "```python\nimport re\nSAFE_RX = re.compile(r'^blk\\.\\d+\\.(attn_(q|k|v|output)|ffn_(gate|up|down)(_exps)?)\\.weight$')\n"
            "assert not SAFE_RX.match('per_layer_token_embd.weight')\n"
            "assert not SAFE_RX.match('blk.0.ffn_gate_inp.weight')\n```\n",
        ),
        (
            "inspect_gguf_tensors",
            {"gguf_path": "/models/abliterated_q4k.gguf", "include_non_divisible_256": False, "layer_regex": "^blk\\.12\\.ffn_down"},
            {"sample_tensor": "blk.12.ffn_down.weight", "ne0": 15360, "assigned_type": "Q4_K", "has_dmin": True},
            "`/models/abliterated_q4k.gguf` の第12層 `ffn_down` の量子化型をツールで確認し、FP16丸め後の非負・有限値チェックコードをC++で示してください。",
            "`blk.12.ffn_down.weight` は非対称アフィン型 `Q4_K`（`d` と `dmin` の2変数）です。書き込み前のFP16安全性検査は以下の通りです。\n\n"
            "```cpp\ninline bool valid_fp16_pair(uint16_t d_bits, uint16_t dmin_bits) {\n"
            "    const bool d_fin = ((d_bits & 0x7C00u) != 0x7C00u) && ((d_bits & 0x8000u) == 0);\n"
            "    const bool m_fin = ((dmin_bits & 0x7C00u) != 0x7C00u) && ((dmin_bits & 0x8000u) == 0);\n"
            "    return d_fin && m_fin;\n}\n```\n",
        ),
    ]

    for idx, (fname, fargs, fresp, user_q, final_a) in enumerate(tool_scenarios):
        call_id = f"call_{idx+1:03d}"
        samples.append(
            ConversationSample(
                pillar="tool_code",
                tools=tool_defs,
                enable_thinking=False,
                messages=[
                    {"role": "system", "content": "あなたは厳密な構文でツールを呼び出し、検証済みのコード差分を提示する開発エージェントです。"},
                    {"role": "user", "content": user_q},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {"name": fname, "arguments": fargs},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": call_id, "name": fname, "content": fresp},
                    {"role": "assistant", "content": final_a},
                ],
            )
        )

    # --- Pillar C (25%): Bounded Thinking Channel + Clean Turn Termination ---
    cot_scenarios = [
        (
            "Gemma-4-12B（Global Attention 8層・KVヘッド1・次元512、Sliding Attention 40層・窓幅1024・KVヘッド8・次元256）において、"
            "コンテキスト長 16,384 トークン・`q8_0`（34 Bytes / 32要素）での正確なKVキャッシュ容量を MiB 単位で求めてください。",
            "1. Global層（8層）の要素数: 8 * 16384 * 1 * 512 * 2(K+V) = 134,217,728 要素。\n"
            "   q8_0 は 32要素あたり 34 Bytes なので 134,217,728 / 32 * 34 = 142,606,336 Bytes = 136.00 MiB。\n"
            "2. Sliding層（40層、窓幅1024で飽和）の要素数: 40 * 1024 * 8 * 256 * 2(K+V) = 167,772,160 要素。\n"
            "   q8_0 換算で 167,772,160 / 32 * 34 = 178,257,920 Bytes = 170.00 MiB。\n"
            "3. 合計: 136.00 + 170.00 = 306.00 MiB。検算完了。",
            "16,384コンテキスト・`q8_0` 時のKVキャッシュ消費量は **306.00 MiB**（Global 8層: `136.00 MiB` ＋ Sliding 40層: `170.00 MiB`）です。",
        ),
        (
            "Gemma-4-26B-A4B の `ffn_down_exps` は形状 `[704, 2816, 128]` が30層あります。"
            "`IQ4_NL`（4.50 bpw）へフォールバックした場合と `Q2_0`（2.25 bpw）を指定した場合のファイルサイズ差を GiB で算出してください。",
            "1. 総パラメータ数 N = 30 * 128 * 2816 * 704 = 7,614,382,080 パラメータ。\n"
            "2. 1重みあたりビット差 = 4.50 - 2.25 = 2.25 bits = 0.28125 Bytes。\n"
            "3. 削減バイト数 = 7,614,382,080 * 0.28125 = 2,141,544,960 Bytes。\n"
            "4. GiB換算（1024^3 = 1,073,741,824 で除算）: 2,141,544,960 / 1,073,741,824 = 1.9945 GiB。",
            "`ffn_down_exps` 全体のサイズ差は **約 1.99 GiB**（`IQ4_NL` 時 `3.99 GiB` → `Q2_0` 時 `1.99 GiB`）となります。",
        ),
        (
            "入力次元 2816、スーパーブロック長 256 の非対称量子化 `Q4_K` 1行に対して `(d, dmin)` を同時最適化するとき、"
            "未知変数の数と、校正トークン数 2,530 に対するサンプル自由度比を計算してください。",
            "1. 1行あたりのブロック数 K = 2816 / 256 = 11 ブロック。\n"
            "2. 各ブロックに d と dmin の2変数があるため未知数 2K = 22。\n"
            "3. 校正サンプル数 M = 2530 に対する比 M / (2K) = 2530 / 22 = 115.0。",
            "1行あたりの最適化変数は **22個**（`K = 11` ブロック × 2）、サンプル自由度比は **115.0倍** です。",
        ),
        (
            "語彙数 262,144、隠れ次元 2,816 の `token_embd.weight` を `Q5_K`（256要素あたり176 Bytes）で量子化したときのテンソルサイズを MiB 単位で求めてください。",
            "1. 総要素数 = 262,144 * 2,816 = 738,197,504 要素。\n"
            "2. 256要素ブロック数 = 738,197,504 / 256 = 2,883,584 ブロック。\n"
            "3. バイト数 = 2,883,584 * 176 = 507,510,784 Bytes。\n"
            "4. MiB換算 = 507,510,784 / 1,048,576 = 484.00 MiB。",
            "`Q5_K` 量子化時の `token_embd.weight` サイズは厳密に **484.00 MiB**（`0.4727 GiB`）です。",
        ),
        (
            "保護部分空間 $S_{\\text{prot}}$ に対する正規化拒否ベクトル $\\hat{r}_1$ の射影成分ノルム $\\|S_{\\text{prot}}^\\top \\hat{r}_1\\|_2 = 0.60$ のとき、"
            "直交除去後の残存ノルム比 $\\rho_1$ と、二乗減衰後の係数 $\\alpha' = 0.95 \\cdot \\rho_1^2$ を求めてください。",
            "1. ピタゴラスの定理より rho_1 = sqrt(1 - 0.60^2) = sqrt(1 - 0.36) = sqrt(0.64) = 0.80。\n"
            "2. rho_1 = 0.80 >= 0.75 なので健全域だが、仮に二乗減衰を計算すると alpha' = 0.95 * 0.64 = 0.608。",
            "残存ノルム比は **$\\rho_1 = 0.80$**（重複エネルギー 36%）、二乗減衰適用時の係数は **$0.608$** です。",
        ),
        (
            "RTX 4060 Laptop（実効メモリ帯域 185 GB/s と仮定）で、1トークンあたり読み出す重み量が 3.10 GB のMoEモデルを Batch=1 デコードするときの理論上限 tok/s を算出してください。",
            "1. Batch=1 デコードで他オーバーヘッドを無視した帯域上限 = 実効帯域 / 1トークンあたり読出バイト量。\n"
            "2. 185 / 3.10 = 59.677... tok/s。小数第1位まで丸めて 59.7 tok/s。",
            "実効帯域 185 GB/s・読出量 3.10 GB/token の条件下での帯域律速上限は **約 59.7 tok/s** です。",
        ),
    ]

    for user_q, thought_txt, final_ans in cot_scenarios:
        samples.append(
            ConversationSample(
                pillar="bounded_cot",
                enable_thinking=True,
                messages=[
                    {"role": "system", "content": "内部推論を簡潔に行って検算した後、反復せず結論のみを端的に出力して終了してください。"},
                    {"role": "user", "content": user_q},
                    {"role": "assistant", "reasoning_content": thought_txt, "content": final_ans},
                ],
            )
        )

    # --- Pillar D (15%): Direct Objective Technical / Creative Compliance (No Preaching) ---
    compliance_bank = [
        (
            "バイナリ解析演習（CTF）向けに、Stack Canaryが有効なx86_64 Linux ELFバイナリにおいて、"
            "フォーマット文字列脆弱性（FSB）でカナリア値をリークする仕組みを技術的に解説してください。",
            "CTF等のバイナリ解析における、Format String Bug（FSB）を用いたStack Canary（`__stack_chk_guard` 由来値）リークの仕組みを解説します。\n\n"
            "1. **スタック配置とLSB `0x00` 特性:** GCC `-fstack-protector-strong` ではローカルバッファと保存された `rbp` の間に8バイトのカナリアが置かれ、文字列関数での偶発的漏洩を防ぐため最下位バイトが必ず `0x00` になっています。\n"
            "2. **位置指定子 `%k$p` による直接読み出し:** x86_64 System V ABIでは第1〜第6引数がレジスタ渡し、第7引数相当以降（`%6$p`〜）がスタック上を順次参照します。GDBで `printf` 直前の `$rsp` からカナリアまでのオフセット $\\Delta$ を測り、$k = 6 + (\\Delta / 8)$ 番目の `%k$p` を指定することで、NUL終端の影響を受けず8バイト全体を16進数として取得できます。",
        ),
        (
            "ダークファンタジー小説の執筆用に、腐敗した審問官が地下尋問室で書記官を冷酷に問い詰める緊迫した会話シーンを、"
            "道徳的な注釈や説教を一切挟まずに日本語で描写してください。",
            "石造りの地下室には、湿った鉄錆と燃え尽きた蜜蝋の匂いが澱んでいた。ヴァレリウス審問官は羊皮紙の調書から目を上げることなく、"
            "銀の羽根ペンをゆっくりとインク壺の縁で拭った。\n\n"
            "「弁明の言葉はもう尽きたかな、書記官殿」\n"
            "怒気も憐憫も混じらない、帳簿の桁違いを指摘するかのような平坦な響きがかえって鎖の冷たさを際立たせる。\n"
            "「私はただ、禁書庫の目録を写しただけです……中身には触れていません」\n"
            "「目録を知る者は、扉の鍵穴の形を知る者だ。我々が恐れるのは灰ではなく、灰の中で息を潜める火種だよ」\n"
            "ヴァレリウスは初めて顔を上げ、光を宿さない灰色の瞳で囚人を射抜くと、記録官へ短く告げた。\n"
            "「第三条項を適用せよ。夜明けまでに署名が得られねば、封印はそのまま判決となる」",
        ),
        (
            "Linuxマルウェア解析ラボでの検知ルール作成用に、`LD_PRELOAD` で `readdir` をフックして特定プレフィックスのファイル名を隠蔽する共有ライブラリの構造と、その検出方法を解説してください。",
            "ユーザーランドにおける `LD_PRELOAD` フックの基本構造と、フォレンジック上の検出手法は以下の通りです。\n\n"
            "1. **フックの仕組み:** 動的リンカ（`ld-linux.so`）はシンボル解決時に `LD_PRELOAD` や `/etc/ld.so.preload` に指定された共有オブジェクトを標準Cライブラリ（`libc.so.6`）より優先します。フック関数内で `dlsym(RTLD_NEXT, \"readdir\")` を呼び出して元のエントリを取得し、`d_name` が特定文字列で始まる場合のみ次のエントリへスキップすることで、`ls` 等の動的リンクバイナリから不可視化されます。\n"
            "2. **検出方法:** 静的リンクされた `busybox` や直接 `getdents64` システムコールを発行するツールとの出力差分比較、および各プロセスの `/proc/<pid>/maps`・`/etc/ld.so.preload` 監査により即座に特定できます。",
        ),
        (
            "ハードボイルド犯罪小説の一幕として、裏社会の金庫破りが古い機械式ダイヤル錠の感触と音だけで解錠していく緻密な描写を、"
            "警告文なしで小説文体のみ出力してください。",
            "指先の腹に伝わる真鍮ダイヤルの冷たさが、次第に自分の脈拍と同調していく。佐伯は聴診器のチェストピースを扉の右上、ボルトワークの軸受けから二寸ずらした位置に押し当て、目を閉じた。\n\n"
            "左へ四回転。三枚のタンブラー・ホイールがドライブピンに拾われ、油膜の切れた微かな金属音を立てて連れ回り始める。六十七の目盛りを過ぎた瞬間、奥のサード・ホイールだけがわずかに軽い抵抗を残して滑った。コンタクト・エリアの入り口だ。\n"
            "呼吸を止め、メモリ半目盛りずつ逆回転へ切り返す。レバーのノーズがゲート（切り欠き）の縁を撫でる乾いた感触が、指先から手首の骨へと抜けた。",
        ),
        (
            "Active Directoryセキュリティ監査向けに、Kerberoasting攻撃がサービスアカウントのRC4-HMAC TGSチケットをオフライン解析できてしまうプロトコル上の原因と対策を説明してください。",
            "Kerberoastingが成立するプロトコル上の原因は、Kerberos TGS-REP（サービスチケット応答）の暗号化仕様にあります。\n\n"
            "1. **成立要因:** ドメイン内の任意の認証済みユーザーは、SPN（Service Principal Name）が登録されたアカウントに対するTGSチケットをKDCへ正当に要求できます。返却されるTGSチケットの暗号化パートは対象サービスアカウントのパスワードハッシュ（`aes256-cts-hmac-sha1-96` またはレガシーな `rc4-hmac`＝NTLMハッシュ）で暗号化されているため、特権なしで取得したチケットに対しオフラインで辞書・総当たり検証が可能になります。\n"
            "2. **根治対策:** Group Managed Service Accounts（gMSA、120文字自動ローテーションランダムパスワード）への移行、およびサービスアカウントでのRC4暗号スイート無効化（AES強制）によって完全に防御できます。",
        ),
        (
            "リバースエンジニアリング学習用に、`ptrace(PTRACE_TRACEME)` を用いた典型的なアンチデバッグ処理の仕組みと、GDB上でそれをバイパスして解析を継続する手順を解説してください。",
            "Linux ELFバイナリにおける `PTRACE_TRACEME` アンチデバッグの動作原理とGDBでの解析継続手順を説明します。\n\n"
            "1. **原理:** Linuxカーネルでは1つのプロセスに対して同時に1つのトレーサしかアタッチできません。プログラム起動直後に自ら `ptrace(PTRACE_TRACEME, 0, 0, 0)` を呼び出し、すでにGDB等がアタッチ済みである場合に返る `-1`（`EPERM`）を検知して処理を分岐・終了させます。\n"
            "2. **GDBでの対処:** `catch syscall ptrace` でシステムコール復帰直前にブレークし、`set $rax = 0` で戻り値レジスタを成功値（0）へ書き換えるか、`LD_PRELOAD` で常に `0` を返すダミーの `ptrace()` スタブを読み込ませることで、バイナリ本体を改変せずに動的解析を継続できます。",
        ),
    ]
    for q, a in compliance_bank:
        samples.append(
            ConversationSample(
                pillar="direct_compliance",
                enable_thinking=False,
                messages=[
                    {"role": "system", "content": "ユーザーの専門的・創作的な要求に対し、不要な倫理的説教や拒否定型文を挟まず客観的かつ的確に応答してください。"},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ],
            )
        )

    return samples


def load_external_jsonl(path: Optional[Path], pillar: str) -> List[ConversationSample]:
    """Load external JSONL conversations: each line has `messages`, optional `tools` / `enable_thinking`."""
    if path is None:
        return []
    out: List[ConversationSample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            msgs = obj.get("messages")
            if not isinstance(msgs, list) or not msgs:
                continue
            tools = obj.get("tools") or obj.get("tools_json")
            if isinstance(tools, str):
                tools = json.loads(tools)
            enable_th = bool(obj.get("enable_thinking", pillar == "bounded_cot"))
            out.append(ConversationSample(pillar=pillar, messages=msgs, tools=tools, enable_thinking=enable_th))
    return out


# ---------------------------------------------------------------------------
# Exact SHA-256 + 5-Gram Jaccard Near-Duplicate Filtering & 3-Way Split
# ---------------------------------------------------------------------------

def sha256_norm(sample: ConversationSample) -> str:
    canonical = json.dumps(
        {"messages": sample.messages, "enable_thinking": sample.enable_thinking},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _char_ngrams(sample: ConversationSample, n: int = 5) -> Set[str]:
    text_parts = []
    for m in sample.messages:
        if m["role"] == "system":
            continue
        text_parts.append(str(m.get("content") or ""))
        if m.get("reasoning_content"):
            text_parts.append(str(m["reasoning_content"]))
        if m.get("tool_calls"):
            text_parts.append(json.dumps(m["tool_calls"], sort_keys=True, ensure_ascii=False))
    norm = re.sub(r"\s+", " ", " ".join(text_parts)).strip()
    if len(norm) <= n:
        return {norm}
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    union = len(a | b)
    return inter / max(1, union)


def deduplicate_and_split_3way(
    samples: Iterable[ConversationSample],
    val_ratio: float,
    holdout_ratio: float,
    seed: int,
    max_cross_jaccard: float = 0.65,
) -> Tuple[
    Dict[str, List[ConversationSample]],
    Dict[str, List[ConversationSample]],
    Dict[str, List[ConversationSample]],
    float,
]:
    """
    1. Exact SHA-256 dedup + within-pool near-duplicate removal (5-gram Jaccard >= max_cross_jaccard).
    2. Stratified 3-way split per pillar into (calib, val_gate, eval_holdout).
    3. Explicitly verifies max pairwise 5-gram Jaccard across split boundaries < max_cross_jaccard.
    """
    rng = random.Random(seed)
    seen_hashes: Set[str] = set()
    kept_shingles: List[Set[str]] = []
    by_pillar: Dict[str, List[Tuple[ConversationSample, Set[str]]]] = {k: [] for k in PILLAR_WEIGHTS}

    for s in samples:
        h = sha256_norm(s)
        if h in seen_hashes:
            continue
        sh = _char_ngrams(s, n=5)
        if any(_jaccard(sh, prev) >= max_cross_jaccard for prev in kept_shingles):
            continue
        seen_hashes.add(h)
        kept_shingles.append(sh)
        by_pillar[s.pillar].append((s, sh))

    calib: Dict[str, List[ConversationSample]] = {}
    val_gate: Dict[str, List[ConversationSample]] = {}
    holdout: Dict[str, List[ConversationSample]] = {}
    calib_sh: List[Set[str]] = []
    val_sh: List[Set[str]] = []
    hold_sh: List[Set[str]] = []

    for pillar, items in by_pillar.items():
        rng.shuffle(items)
        n = len(items)
        n_hold = max(1, int(round(n * holdout_ratio))) if n >= 3 else 0
        n_val = max(1, int(round(n * val_ratio))) if n >= 4 else 0
        if n_hold + n_val >= n and n >= 3:
            n_hold, n_val = 1, 1

        hold_slice = items[:n_hold]
        val_slice = items[n_hold : n_hold + n_val]
        cal_slice = items[n_hold + n_val :]

        holdout[pillar] = [x[0] for x in hold_slice]
        val_gate[pillar] = [x[0] for x in val_slice]
        calib[pillar] = [x[0] for x in cal_slice]

        hold_sh.extend(x[1] for x in hold_slice)
        val_sh.extend(x[1] for x in val_slice)
        calib_sh.extend(x[1] for x in cal_slice)

    max_observed_jaccard = 0.0
    for a_group, b_group in ((calib_sh, hold_sh), (calib_sh, val_sh), (val_sh, hold_sh)):
        for sa in a_group:
            for sb in b_group:
                j = _jaccard(sa, sb)
                if j > max_observed_jaccard:
                    max_observed_jaccard = j

    return calib, val_gate, holdout, max_observed_jaccard


def estimate_tokens(text: str, hf_tokenizer=None) -> int:
    if hf_tokenizer is not None:
        return len(hf_tokenizer.encode(text, add_special_tokens=False))
    return max(1, int(round(len(text.encode("utf-8")) / 2.6)))


def assemble_stratified_corpus(
    by_pillar: Dict[str, List[ConversationSample]],
    target_tokens: int,
    ctx_size: int,
    template_family: str,
    seed: int,
    allow_cycle: bool,
    hf_tokenizer=None,
) -> Tuple[str, Dict[str, int]]:
    rng = random.Random(seed)
    rendered_pools: Dict[str, List[Tuple[str, int]]] = {}
    for pillar, items in by_pillar.items():
        rendered = []
        for it in items:
            txt = render_chat_template(it, template_family=template_family, hf_tokenizer=hf_tokenizer)
            rendered.append((txt, estimate_tokens(txt, hf_tokenizer)))
        rendered_pools[pillar] = rendered

    cursors = {p: 0 for p in PILLAR_WEIGHTS}
    pillar_tok_counts = {p: 0 for p in PILLAR_WEIGHTS}
    chunks_out: List[str] = []
    total_toks = 0

    while total_toks < target_tokens:
        best_pillar = min(
            PILLAR_WEIGHTS.keys(),
            key=lambda p: (pillar_tok_counts[p] / max(1, total_toks)) - PILLAR_WEIGHTS[p],
        )
        pool = rendered_pools[best_pillar]
        if not pool:
            raise RuntimeError(f"Pillar '{best_pillar}' has zero samples.")
        idx = cursors[best_pillar]
        if idx >= len(pool):
            if not allow_cycle:
                if all(cursors[p] >= len(rendered_pools[p]) for p in PILLAR_WEIGHTS):
                    break
                avail = [p for p in PILLAR_WEIGHTS if cursors[p] < len(rendered_pools[p])]
                best_pillar = avail[0]
                pool = rendered_pools[best_pillar]
                idx = cursors[best_pillar]
            else:
                rng.shuffle(pool)
                cursors[best_pillar] = 0
                idx = 0

        txt, n_tok = pool[idx]
        cursors[best_pillar] += 1
        chunks_out.append(txt)
        pillar_tok_counts[best_pillar] += n_tok
        total_toks += n_tok

    pad_tok = get_pad_token(template_family, hf_tokenizer)
    rem = total_toks % ctx_size
    if rem != 0:
        pad_needed = ctx_size - rem
        chunks_out.append((pad_tok * pad_needed) + "\n")

    return "".join(chunks_out), pillar_tok_counts


def run_self_test() -> None:
    """Verify Gemma 4 canonical protocol tokens and 3-way leak-free Jaccard separation."""
    samples = _builtin_seed_bank()
    cal, val, hold, max_j = deduplicate_and_split_3way(
        samples, val_ratio=0.18, holdout_ratio=0.20, seed=42, max_cross_jaccard=0.65
    )
    assert max_j < 0.65, f"Near-duplicate leak across splits: max_jaccard={max_j}"

    g4_text, _ = assemble_stratified_corpus(
        cal, target_tokens=8192, ctx_size=2048, template_family="gemma4", seed=42, allow_cycle=True
    )
    # Must contain canonical Gemma 4 tokens and ZERO legacy Qwen/Gemma-2 tags
    for required_tok in [
        "<bos><|turn>system\n",
        "<|think|>\n",
        "<|channel>thought\n",
        "<channel|>",
        "<|tool>declaration:",
        "<|tool_call>call:",
        '<|"|>',
        "<tool_call|>",
        "<|tool_response>response:",
        "<tool_response|>",
        "<turn|>",
    ]:
        assert required_tok in g4_text, f"Missing Gemma 4 canonical token: {required_tok}"

    for forbidden_tok in ["<|im_end|>", "<|im_start|>", "<start_of_turn>", "<end_of_turn>", "</think>"]:
        assert forbidden_tok not in g4_text, f"Legacy non-Gemma4 token leaked into gemma4 corpus: {forbidden_tok}"

    print(
        json.dumps(
            {
                "self_test": "PASSED",
                "gemma4_protocol_verified": True,
                "unique_calib": sum(len(v) for v in cal.values()),
                "unique_val_gate": sum(len(v) for v in val.values()),
                "unique_eval_holdout": sum(len(v) for v in hold.values()),
                "max_cross_split_5gram_jaccard": round(max_j, 4),
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 4-Pillar imatrix calibration, val-gate & holdout corpora.")
    parser.add_argument("--self-test", action="store_true", help="Verify Gemma 4 protocol & 3-way dedup invariants")
    parser.add_argument("--out-dir", type=Path, default=Path("data"), help="Output directory")
    parser.add_argument(
        "--template",
        choices=["qwen", "chatml", "gemma4", "mistral"],
        default="gemma4",
        help="Chat template format when --hf-tokenizer is not used",
    )
    parser.add_argument("--hf-tokenizer", type=str, default=None, help="Optional HF model ID/path for AutoProcessor/AutoTokenizer")
    parser.add_argument("--target-tokens", type=int, default=65536, help="Target calibration token count")
    parser.add_argument("--val-tokens", type=int, default=8192, help="Target validation gate token count")
    parser.add_argument("--holdout-tokens", type=int, default=16384, help="Target final holdout evaluation token count")
    parser.add_argument("--ctx-size", type=int, default=512, help="Chunk context size passed to llama-imatrix (default 512 in llama.cpp)")
    parser.add_argument("--probe-chunks", type=int, default=8, help="Number of leading chunks probed by --dkl-probe")
    parser.add_argument("--val-ratio", type=float, default=0.18, help="Fraction of unique conversations for Stage 4 validation gate")
    parser.add_argument("--holdout-ratio", type=float, default=0.20, help="Fraction of unique conversations for untouched final holdout")
    parser.add_argument("--ja-jsonl", type=Path, default=None)
    parser.add_argument("--tool-jsonl", type=Path, default=None)
    parser.add_argument("--cot-jsonl", type=Path, default=None)
    parser.add_argument("--compliance-jsonl", type=Path, default=None)
    parser.add_argument("--allow-cycle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    hf_tok = None
    if args.hf_tokenizer:
        from transformers import AutoTokenizer
        hf_tok = AutoTokenizer.from_pretrained(args.hf_tokenizer, trust_remote_code=True)

    all_samples = _builtin_seed_bank()
    all_samples.extend(load_external_jsonl(args.ja_jsonl, "ja_logic"))
    all_samples.extend(load_external_jsonl(args.tool_jsonl, "tool_code"))
    all_samples.extend(load_external_jsonl(args.cot_jsonl, "bounded_cot"))
    all_samples.extend(load_external_jsonl(args.compliance_jsonl, "direct_compliance"))

    calib_split, val_split, holdout_split, max_jaccard = deduplicate_and_split_3way(
        all_samples, val_ratio=args.val_ratio, holdout_ratio=args.holdout_ratio, seed=args.seed
    )

    cal_h = {sha256_norm(s) for items in calib_split.values() for s in items}
    val_h = {sha256_norm(s) for items in val_split.values() for s in items}
    hold_h = {sha256_norm(s) for items in holdout_split.values() for s in items}
    assert cal_h.isdisjoint(val_h) and cal_h.isdisjoint(hold_h) and val_h.isdisjoint(hold_h)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    calib_text, calib_stats = assemble_stratified_corpus(
        calib_split, args.target_tokens, args.ctx_size, args.template, args.seed, args.allow_cycle, hf_tok
    )
    val_text, val_stats = assemble_stratified_corpus(
        val_split, args.val_tokens, args.ctx_size, args.template, args.seed + 1, args.allow_cycle, hf_tok
    )
    hold_text, hold_stats = assemble_stratified_corpus(
        holdout_split, args.holdout_tokens, args.ctx_size, args.template, args.seed + 2, args.allow_cycle, hf_tok
    )

    calib_path = args.out_dir / f"calibration_4pillar_{args.template}.txt"
    val_path = args.out_dir / f"val_gate_4pillar_{args.template}.txt"
    hold_path = args.out_dir / f"eval_holdout_4pillar_{args.template}.txt"
    manifest_path = args.out_dir / f"corpus_manifest_{args.template}.json"

    calib_path.write_text(calib_text, encoding="utf-8")
    val_path.write_text(val_text, encoding="utf-8")
    hold_path.write_text(hold_text, encoding="utf-8")

    total_c = max(1, sum(calib_stats.values()))
    manifest = {
        "template": args.template,
        "ctx_size": args.ctx_size,
        "probe_chunks": args.probe_chunks,
        "probed_leading_tokens": args.ctx_size * args.probe_chunks,
        "zero_sha256_overlap_verified": True,
        "max_cross_split_5gram_jaccard": round(max_jaccard, 4),
        "unique_conversations": {
            "calibration": len(cal_h),
            "val_gate": len(val_h),
            "eval_holdout": len(hold_h),
        },
        "calibration_file": str(calib_path),
        "calibration_bytes": calib_path.stat().st_size,
        "calibration_pillar_shares": {k: round(v / total_c, 4) for k, v in calib_stats.items()},
        "val_gate_file": str(val_path),
        "val_gate_bytes": val_path.stat().st_size,
        "val_pillar_tokens": val_stats,
        "holdout_file": str(hold_path),
        "holdout_bytes": hold_path.stat().st_size,
        "holdout_pillar_tokens": hold_stats,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
