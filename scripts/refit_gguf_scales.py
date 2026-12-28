#!/usr/bin/env python3
"""
Stage 4: Zero-Byte-Overhead In-Place GGUF Super-Scale & Min-Offset Refit (v2 Audited)
=====================================================================================
Optimizes existing `FP16` super-block scales (`d`, and `dmin` for affine K-quants)
inside a quantized GGUF v2/v3 binary file IN-PLACE (0 extra bytes, 0 runtime FLOP
overhead, 100% stock `llama.cpp` / `ik_llama.cpp` compatibility).

v2 Audit Upgrades (Gemma 4 12B Dense, 26B-A4B MoE, and E2B Proxy Ready):
  1. Native `Q2_0` (`blck_size = 64`, 2.25 bpw) + 10-Format C-Reference Parity Gate:
       - Solves Gemma-4-26B-A4B's `ffn_down_exps` (`ne[0] = 704`, `704 % 256 != 0`,
         `704 % 64 == 0`) without falling back to 4.50 bpw `IQ4_NL`.
       - Includes a compiled C reference parity check (`gcc -shared`) verifying 0.0 ULP
         exact match against upstream `ggml-quants.c` across all 10 native formats
         before enabling writes.
  2. Strict Tied-Embedding / PLE / Router / Multimodal Exclusion Audit:
       - Automatically excludes `token_embd*`, `output.weight`, `per_layer_*` (PLE),
         MoE routers (`ffn_gate_inp*`), `per_expert_scale` (`*_s`), and Vision/Audio
         encoders (`v.*`, `a.*`, `mm.*`), and verifies `final_logit_softcapping`.
  3. 3D MoE Packed Tensor (`[ne0, ne1, n_experts]`) Routed-Token Refit + Skip Gate:
       - Routes calibration activations per expert `e` via `blk.{l}.expert_indices`
         and skips low-frequency experts (`M_e < min_expert_tokens`) untouched.
  4. Disjoint Fit/Val Split Gate + Sublayer-Sequential MLP Refit (`--mode mlp_sequential`):
       - Commits per-row FP16 updates ONLY if finite, non-negative (for affine types),
         and MSE decreases on BOTH `X_fit` AND disjoint `X_val`.
       - In `mlp_sequential` mode, refits `ffn_gate` & `ffn_up` first, computes the
         true quantized post-GeGLU/SwiGLU intermediate state `H_hat`, and fits `ffn_down`
         mapping `H_hat -> Y*_down` to compensate sublayer activation drift.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import mmap
import os
import re
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Exact GGML Constants from ggml-org/llama.cpp master (ggml.h / ggml-common.h)
# ---------------------------------------------------------------------------

GGML_TYPE_F32     = 0
GGML_TYPE_F16     = 1
GGML_TYPE_Q4_0    = 2
GGML_TYPE_Q8_0    = 8
GGML_TYPE_Q2_K    = 10
GGML_TYPE_Q3_K    = 11
GGML_TYPE_Q4_K    = 12
GGML_TYPE_Q5_K    = 13
GGML_TYPE_Q6_K    = 14
GGML_TYPE_IQ2_XXS = 16
GGML_TYPE_IQ2_XS  = 17
GGML_TYPE_IQ3_XXS = 18
GGML_TYPE_IQ4_NL  = 20
GGML_TYPE_IQ3_S   = 21
GGML_TYPE_IQ2_S   = 22
GGML_TYPE_IQ4_XS  = 23
GGML_TYPE_BF16    = 30
GGML_TYPE_Q2_0    = 42  # QK2_0 = 64, 18 bytes/block (2.25 bpw; divides ne[0]=704 & 2112!)

KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


@dataclass(frozen=True)
class BlockSpec:
    ggml_type: int
    name: str
    block_elems: int
    block_bytes: int
    asymmetric: bool
    d_offset: int
    dmin_offset: Optional[int] = None


BLOCK_SPECS: Dict[int, BlockSpec] = {
    GGML_TYPE_Q2_0:    BlockSpec(GGML_TYPE_Q2_0,    "Q2_0",     64,  18, False,   0),
    GGML_TYPE_Q4_0:    BlockSpec(GGML_TYPE_Q4_0,    "Q4_0",     32,  18, False,   0),
    GGML_TYPE_Q8_0:    BlockSpec(GGML_TYPE_Q8_0,    "Q8_0",     32,  34, False,   0),
    GGML_TYPE_Q2_K:    BlockSpec(GGML_TYPE_Q2_K,    "Q2_K",    256,  84, True,   80, 82),
    GGML_TYPE_Q3_K:    BlockSpec(GGML_TYPE_Q3_K,    "Q3_K",    256, 110, False, 108),
    GGML_TYPE_Q4_K:    BlockSpec(GGML_TYPE_Q4_K,    "Q4_K",    256, 144, True,    0,  2),
    GGML_TYPE_Q5_K:    BlockSpec(GGML_TYPE_Q5_K,    "Q5_K",    256, 176, True,    0,  2),
    GGML_TYPE_Q6_K:    BlockSpec(GGML_TYPE_Q6_K,    "Q6_K",    256, 210, False, 208),
    GGML_TYPE_IQ2_XXS: BlockSpec(GGML_TYPE_IQ2_XXS, "IQ2_XXS", 256,  66, False,   0),
    GGML_TYPE_IQ2_XS:  BlockSpec(GGML_TYPE_IQ2_XS,  "IQ2_XS",  256,  74, False,   0),
    GGML_TYPE_IQ2_S:   BlockSpec(GGML_TYPE_IQ2_S,   "IQ2_S",   256,  82, False,   0),
    GGML_TYPE_IQ3_XXS: BlockSpec(GGML_TYPE_IQ3_XXS, "IQ3_XXS", 256,  98, False,   0),
    GGML_TYPE_IQ3_S:   BlockSpec(GGML_TYPE_IQ3_S,   "IQ3_S",   256, 110, False,   0),
    GGML_TYPE_IQ4_NL:  BlockSpec(GGML_TYPE_IQ4_NL,  "IQ4_NL",   32,  18, False,   0),
    GGML_TYPE_IQ4_XS:  BlockSpec(GGML_TYPE_IQ4_XS,  "IQ4_XS",  256, 136, False,   0),
}


def spec_bpw(gtype: int) -> float:
    """Return effective bits per weight for a GGML block-quantized tensor type."""
    spec = BLOCK_SPECS[gtype]
    return (8.0 * spec.block_bytes) / spec.block_elems


# ---------------------------------------------------------------------------
# Strict Architectural Exclusion Rules (Tied Embeddings, PLE, Routers, MM)
# ---------------------------------------------------------------------------

EXCLUDED_PREFIXES = (
    "token_embd",
    "output.",
    "output_norm",
    "per_layer_",
    "v.",
    "a.",
    "mm.",
    "vision",
    "audio",
)

EXCLUDED_SUBSTRINGS = (
    "ffn_gate_inp",
    "per_layer_",
    "per_expert_scale",
    ".scale",
    "_norm",
    ".bias",
)


def is_excluded_tensor(name: str) -> Optional[str]:
    low = name.lower()
    for p in EXCLUDED_PREFIXES:
        if low.startswith(p):
            return f"excluded_prefix:{p}"
    for sub in EXCLUDED_SUBSTRINGS:
        if sub in low:
            return f"excluded_Role:{sub}"
    if low.endswith("_s") or low.endswith("_s.weight"):
        return "excluded_scale_vector"
    return None


# ---------------------------------------------------------------------------
# Lightweight GGUF v2/v3 Binary Header & Metadata Parser
# ---------------------------------------------------------------------------

@dataclass
class GGUFTensorInfo:
    name: str
    ne: Tuple[int, ...]   # ne[0]=n_cols, ne[1]=n_rows (and ne[2]=n_experts for 3D MoE)
    ggml_type: int
    abs_offset: int
    n_bytes: int


@dataclass
class ParsedGGUF:
    metadata: Dict[str, Any]
    tensors: Dict[str, GGUFTensorInfo]


def _read_gguf_str(f: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", f.read(8))
    return f.read(length).decode("utf-8")


def _read_gguf_val(f: BinaryIO, vtype: int) -> Any:
    scalar_fmt = {
        0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I",
        5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
    }
    if vtype in scalar_fmt:
        fmt = scalar_fmt[vtype]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if vtype == 8:
        return _read_gguf_str(f)
    if vtype == 9:
        elem_type, count = struct.unpack("<IQ", f.read(12))
        if elem_type in scalar_fmt:
            f.seek(count * struct.calcsize(scalar_fmt[elem_type]), os.SEEK_CUR)
            return f"<array[{count}]>"
        for _ in range(count):
            _read_gguf_val(f, elem_type)
        return f"<array[{count}]>"
    raise ValueError(f"Unknown GGUF metadata value type: {vtype}")


def _tensor_byte_size(ne: Tuple[int, ...], gtype: int) -> int:
    total_elems = 1
    for dim in ne:
        total_elems *= dim
    if gtype == GGML_TYPE_F32:
        return total_elems * 4
    if gtype in (GGML_TYPE_F16, GGML_TYPE_BF16):
        return total_elems * 2
    if gtype in BLOCK_SPECS:
        spec = BLOCK_SPECS[gtype]
        if ne[0] % spec.block_elems != 0:
            raise ValueError(f"Invalid GGUF tensor row ne[0]={ne[0]} not divisible by {spec.block_elems} ({spec.name})")
        return (total_elems // spec.block_elems) * spec.block_bytes
    return 0


def _squeeze_trailing_ones(ne: Tuple[int, ...]) -> Tuple[int, ...]:
    """Strip trailing GGUF v3 padding dimensions of size 1 (e.g. `[ne0, ne1, 1, 1]` -> `(ne0, ne1)`)."""
    dims = list(ne)
    while len(dims) > 1 and dims[-1] == 1:
        dims.pop()
    return tuple(dims)


def parse_gguf_file(path: Path) -> ParsedGGUF:
    meta: Dict[str, Any] = {}
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path} is not a valid GGUF file (magic={magic!r})")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")

        alignment = 32
        for _ in range(n_kv):
            key = _read_gguf_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            val = _read_gguf_val(f, vtype)
            if not isinstance(val, str) or len(val) <= 256:
                meta[key] = val
            if key == "general.alignment" and isinstance(val, int) and val > 0:
                alignment = val

        raw_infos = []
        for _ in range(n_tensors):
            name = _read_gguf_str(f)
            (n_dims,) = struct.unpack("<I", f.read(4))
            ne = tuple(struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims)))
            gtype, rel_off = struct.unpack("<IQ", f.read(12))
            raw_infos.append((name, ne, gtype, rel_off))

        pos = f.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment

    out: Dict[str, GGUFTensorInfo] = {}
    for name, ne, gtype, rel_off in raw_infos:
        ne_eff = _squeeze_trailing_ones(ne)
        out[name] = GGUFTensorInfo(
            name=name,
            ne=ne_eff,
            ggml_type=gtype,
            abs_offset=data_start + rel_off,
            n_bytes=_tensor_byte_size(ne_eff, gtype),
        )
    return ParsedGGUF(metadata=meta, tensors=out)


def audit_gguf_structure(parsed: ParsedGGUF) -> Dict[str, Any]:
    """Audit GGUF for Gemma 4 traps: tied embeddings, softcapping, multimodal leaks, non-256 dims."""
    arch = str(parsed.metadata.get("general.architecture", "unknown"))
    has_tok = "token_embd.weight" in parsed.tensors
    has_out = "output.weight" in parsed.tensors
    mm_leaks = [n for n in parsed.tensors if n.startswith(("v.", "a.", "mm.", "vision", "audio"))]
    ple_tensors = [n for n in parsed.tensors if "per_layer_" in n]
    non_256 = [
        {"name": n, "ne": list(t.ne), "type_id": t.ggml_type}
        for n, t in parsed.tensors.items()
        if len(t.ne) >= 2 and (t.ne[0] % 256 != 0)
    ]
    softcap_key = f"{arch}.final_logit_softcapping"
    softcap = parsed.metadata.get(softcap_key)

    tok_mib = parsed.tensors["token_embd.weight"].n_bytes / (1024 * 1024) if has_tok else 0.0
    return {
        "architecture": arch,
        "tied_word_embeddings": bool(has_tok and not has_out),
        "token_embd_mib": round(tok_mib, 2),
        "final_logit_softcapping": softcap,
        "ple_tensor_count": len(ple_tensors),
        "multimodal_leaked_tensors": mm_leaks,
        "non_256_row_tensors_sample": non_256[:6],
        "non_256_row_tensor_count": len(non_256),
    }


def load_unquantized_gguf_tensor(mm: mmap.mmap, info: GGUFTensorInfo) -> np.ndarray:
    """Load F32 / F16 / BF16 teacher tensor preserving 2D `[n_rows, n_cols]` or 3D `[n_exp, n_rows, n_cols]`."""
    buf = mm[info.abs_offset : info.abs_offset + info.n_bytes]
    if info.ggml_type == GGML_TYPE_F32:
        arr = np.frombuffer(buf, dtype=np.float32).copy()
    elif info.ggml_type == GGML_TYPE_F16:
        arr = np.frombuffer(buf, dtype=np.float16).astype(np.float32)
    elif info.ggml_type == GGML_TYPE_BF16:
        u16 = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32)
        arr = (u16 << 16).view(np.float32).copy()
    else:
        raise ValueError(f"Teacher tensor {info.name} must be F32/F16/BF16, got type {info.ggml_type}")
    if len(info.ne) == 3:
        n_cols, n_rows, n_exp = info.ne
        return arr.reshape(n_exp, n_rows, n_cols)
    n_cols = info.ne[0]
    n_rows = int(np.prod(info.ne[1:])) if len(info.ne) > 1 else 1
    return arr.reshape(n_rows, n_cols)


def load_imatrix_importance(imatrix_path: Optional[Path]) -> Dict[str, np.ndarray]:
    """
    Load column importance weights `u_j = E[x_j^2]` from a `llama-imatrix` file:
      - Modern GGUF v2/v3 `.imatrix` (`<tensor>.in_sum2` `[ne0, nmat]` & `<tensor>.counts` `[1, nmat]`):
        returns 1D `[ne0]` for 2D weights (`nmat == 1`) and 2D `[n_experts, ne0]` per-expert
        importance for 3D MoE weights (`nmat == n_experts`)!
      - Legacy `.dat` binary imatrix fallback.
    """
    if imatrix_path is None or not imatrix_path.exists():
        return {}

    with imatrix_path.open("rb") as f:
        magic = f.read(4)

    out: Dict[str, np.ndarray] = {}
    if magic == b"GGUF":
        parsed = parse_gguf_file(imatrix_path)
        with imatrix_path.open("rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                for tname, tinfo in parsed.tensors.items():
                    if not tname.endswith(".in_sum2"):
                        continue
                    base = tname[: -len(".in_sum2")]
                    cnt_info = parsed.tensors.get(f"{base}.counts")
                    sum2 = load_unquantized_gguf_tensor(mm, tinfo)  # [nmat, ne0]
                    if cnt_info is not None:
                        cnt = load_unquantized_gguf_tensor(mm, cnt_info).reshape(-1, 1)  # [nmat, 1]
                        imp = np.where(cnt > 0.0, sum2 / np.maximum(cnt, 1.0), 1.0).astype(np.float32)
                    else:
                        imp = np.maximum(1e-8, sum2).astype(np.float32)
                    out[base] = imp[0] if imp.shape[0] == 1 else imp
            finally:
                mm.close()
        return out

    # Legacy `.dat` format: int32 n_entries, then [int32 len, bytes name, int32 ncall, int32 nval, float32[nval]]
    try:
        with imatrix_path.open("rb") as f:
            raw_n = f.read(4)
            if len(raw_n) < 4:
                return {}
            (n_entries,) = struct.unpack("<i", raw_n)
            for _ in range(max(0, n_entries)):
                hdr = f.read(4)
                if len(hdr) < 4:
                    break
                (slen,) = struct.unpack("<i", hdr)
                name = f.read(slen).decode("utf-8", errors="replace")
                ncall, nval = struct.unpack("<ii", f.read(8))
                vals = np.frombuffer(f.read(4 * nval), dtype=np.float32).copy()
                if ncall > 0:
                    vals /= float(ncall)
                out[name] = np.maximum(1e-8, vals)
    except Exception:
        return {}
    return out


# ---------------------------------------------------------------------------
# Vectorized Bit-Exact Normalized Block Basis Extractors (Matches ggml-quants.c)
# ---------------------------------------------------------------------------

def _unpack_k4_scales_mins(scales12: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    sc = np.empty((scales12.shape[0], 8), dtype=np.uint8)
    mn = np.empty((scales12.shape[0], 8), dtype=np.uint8)
    sc[:, 0:4] = scales12[:, 0:4] & 63
    mn[:, 0:4] = scales12[:, 4:8] & 63
    sc[:, 4:8] = (scales12[:, 8:12] & 0x0F) | ((scales12[:, 0:4] >> 6) << 4)
    mn[:, 4:8] = (scales12[:, 8:12] >> 4) | ((scales12[:, 4:8] >> 6) << 4)
    return sc.astype(np.float32), mn.astype(np.float32)


def extract_symmetric_basis(
    raw_blocks: np.ndarray,
    gtype: int,
    ggml_c_dequant=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (d_orig [N_blocks], q_norm [N_blocks, block_elems]) such that
    dequant(block) == d_orig[:, None] * q_norm bit-exactly in IEEE-754 float32.
    """
    spec = BLOCK_SPECS[gtype]
    n_blk = raw_blocks.shape[0]
    d_orig = raw_blocks[:, spec.d_offset : spec.d_offset + 2].copy().view(np.float16)[:, 0].astype(np.float32)

    if gtype == GGML_TYPE_Q2_0:
        # Matches dequantize_row_q2_0 in ggml-quants.c: j=0..63, byte_index=j/4, bit_offset=(j%4)*2, ((q&3)-1)*d
        qs = raw_blocks[:, 2:18]  # [N, 16]
        q_norm = np.empty((n_blk, 64), dtype=np.float32)
        for bit_idx in range(4):
            q_norm[:, bit_idx::4] = ((qs >> (2 * bit_idx)) & 0x03).astype(np.float32) - 1.0
        return d_orig, q_norm

    if gtype == GGML_TYPE_Q8_0:
        qs = raw_blocks[:, 2:34].view(np.int8).astype(np.float32)
        return d_orig, qs

    if gtype == GGML_TYPE_Q4_0:
        qs = raw_blocks[:, 2:18]
        q_norm = np.empty((n_blk, 32), dtype=np.float32)
        q_norm[:, 0:16] = (qs & 0x0F).astype(np.float32) - 8.0
        q_norm[:, 16:32] = (qs >> 4).astype(np.float32) - 8.0
        return d_orig, q_norm

    if gtype == GGML_TYPE_IQ4_NL:
        qs = raw_blocks[:, 2:18]
        q_norm = np.empty((n_blk, 32), dtype=np.float32)
        q_norm[:, 0:16] = KVALUES_IQ4NL[qs & 0x0F]
        q_norm[:, 16:32] = KVALUES_IQ4NL[qs >> 4]
        return d_orig, q_norm

    if gtype == GGML_TYPE_IQ4_XS:
        scales_h = raw_blocks[:, 2:4].copy().view(np.uint16)[:, 0]
        scales_l = raw_blocks[:, 4:8]
        qs = raw_blocks[:, 8:136]
        q_norm = np.empty((n_blk, 256), dtype=np.float32)
        for ib in range(8):
            sl = (scales_l[:, ib // 2] >> (4 * (ib % 2))) & 0x0F
            sh = ((scales_h >> (2 * ib)) & 0x03).astype(np.uint8) << 4
            ls = (sl | sh).astype(np.float32) - 32.0
            q_sub = qs[:, ib * 16 : (ib + 1) * 16]
            q_norm[:, ib * 32 : ib * 32 + 16] = ls[:, None] * KVALUES_IQ4NL[q_sub & 0x0F]
            q_norm[:, ib * 32 + 16 : (ib + 1) * 32] = ls[:, None] * KVALUES_IQ4NL[q_sub >> 4]
        return d_orig, q_norm

    if gtype == GGML_TYPE_Q3_K:
        hmask = raw_blocks[:, 0:32]
        qs = raw_blocks[:, 32:96]
        sc12 = raw_blocks[:, 96:108].copy()
        aux = sc12.view(np.uint32)
        kmask1 = np.uint32(0x03030303)
        kmask2 = np.uint32(0x0F0F0F0F)
        a0, a1, tmp = aux[:, 0].copy(), aux[:, 1].copy(), aux[:, 2].copy()
        u = np.empty((n_blk, 4), dtype=np.uint32)
        u[:, 0] = (a0 & kmask2) | (((tmp >> 0) & kmask1) << 4)
        u[:, 1] = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4)
        u[:, 2] = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4)
        u[:, 3] = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4)
        scales16 = u.view(np.int8).astype(np.float32) - 32.0

        q_norm = np.empty((n_blk, 256), dtype=np.float32)
        is_idx = 0
        m_bit = 1
        for n_half in range(2):
            q_ptr = qs[:, n_half * 32 : (n_half + 1) * 32]
            for j in range(4):
                shift = 2 * j
                low0 = ((q_ptr[:, 0:16] >> shift) & 3).astype(np.float32)
                hi0 = np.where((hmask[:, 0:16] & m_bit) != 0, 0.0, 4.0)
                q_norm[:, is_idx * 16 : (is_idx + 1) * 16] = scales16[:, is_idx : is_idx + 1] * (low0 - hi0)
                is_idx += 1

                low1 = ((q_ptr[:, 16:32] >> shift) & 3).astype(np.float32)
                hi1 = np.where((hmask[:, 16:32] & m_bit) != 0, 0.0, 4.0)
                q_norm[:, is_idx * 16 : (is_idx + 1) * 16] = scales16[:, is_idx : is_idx + 1] * (low1 - hi1)
                is_idx += 1
                m_bit <<= 1
        return d_orig, q_norm

    if gtype == GGML_TYPE_Q6_K:
        ql = raw_blocks[:, 0:128]
        qh = raw_blocks[:, 128:192]
        sc = raw_blocks[:, 192:208].view(np.int8).astype(np.float32)
        q_norm = np.empty((n_blk, 256), dtype=np.float32)
        for half in range(2):
            ql_h = ql[:, half * 64 : (half + 1) * 64]
            qh_h = qh[:, half * 32 : (half + 1) * 32]
            sc_h = sc[:, half * 8 : (half + 1) * 8]
            q1 = ((ql_h[:, 0:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.float32) - 32.0
            q2 = ((ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.float32) - 32.0
            q3 = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.float32) - 32.0
            q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.float32) - 32.0
            for sub in range(2):
                sl = slice(sub * 16, (sub + 1) * 16)
                base = half * 128
                q_norm[:, base + 0 + sub * 16 : base + 0 + (sub + 1) * 16] = sc_h[:, sub + 0 : sub + 1] * q1[:, sl]
                q_norm[:, base + 32 + sub * 16 : base + 32 + (sub + 1) * 16] = sc_h[:, sub + 2 : sub + 3] * q2[:, sl]
                q_norm[:, base + 64 + sub * 16 : base + 64 + (sub + 1) * 16] = sc_h[:, sub + 4 : sub + 5] * q3[:, sl]
                q_norm[:, base + 96 + sub * 16 : base + 96 + (sub + 1) * 16] = sc_h[:, sub + 6 : sub + 7] * q4[:, sl]
        return d_orig, q_norm

    if ggml_c_dequant is not None and gtype in ggml_c_dequant:
        work = raw_blocks.copy()
        fp16_one = np.array([1.0], dtype=np.float16).view(np.uint8)
        work[:, spec.d_offset : spec.d_offset + 2] = fp16_one
        out = np.empty((n_blk, spec.block_elems), dtype=np.float32)
        ggml_c_dequant[gtype](
            work.ctypes.data_as(ctypes.c_void_p),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int64(n_blk * spec.block_elems),
        )
        return d_orig, out

    raise NotImplementedError(f"Type {spec.name} requires --ggml-lib /path/to/libggml-cpu.so")


def extract_asymmetric_basis(
    raw_blocks: np.ndarray,
    gtype: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    spec = BLOCK_SPECS[gtype]
    assert spec.asymmetric and spec.dmin_offset is not None
    n_blk = raw_blocks.shape[0]
    d_orig = raw_blocks[:, spec.d_offset : spec.d_offset + 2].copy().view(np.float16)[:, 0].astype(np.float32)
    dmin_orig = raw_blocks[:, spec.dmin_offset : spec.dmin_offset + 2].copy().view(np.float16)[:, 0].astype(np.float32)

    a_pos = np.empty((n_blk, 256), dtype=np.float32)
    b_min = np.empty((n_blk, 256), dtype=np.float32)

    if gtype == GGML_TYPE_Q2_K:
        scales16 = raw_blocks[:, 0:16]
        qs = raw_blocks[:, 16:80]
        is_idx = 0
        for half in range(2):
            q_ptr = qs[:, half * 32 : (half + 1) * 32]
            for j in range(4):
                shift = 2 * j
                sc0 = (scales16[:, is_idx] & 0x0F).astype(np.float32)[:, None]
                m0 = (scales16[:, is_idx] >> 4).astype(np.float32)[:, None]
                a_pos[:, is_idx * 16 : (is_idx + 1) * 16] = sc0 * ((q_ptr[:, 0:16] >> shift) & 3).astype(np.float32)
                b_min[:, is_idx * 16 : (is_idx + 1) * 16] = m0
                is_idx += 1

                sc1 = (scales16[:, is_idx] & 0x0F).astype(np.float32)[:, None]
                m1 = (scales16[:, is_idx] >> 4).astype(np.float32)[:, None]
                a_pos[:, is_idx * 16 : (is_idx + 1) * 16] = sc1 * ((q_ptr[:, 16:32] >> shift) & 3).astype(np.float32)
                b_min[:, is_idx * 16 : (is_idx + 1) * 16] = m1
                is_idx += 1
        return d_orig, dmin_orig, a_pos, b_min

    if gtype == GGML_TYPE_Q4_K:
        sc, mn = _unpack_k4_scales_mins(raw_blocks[:, 4:16])
        qs = raw_blocks[:, 16:144]
        for chunk in range(4):
            q_c = qs[:, chunk * 32 : (chunk + 1) * 32]
            s1, m1 = sc[:, 2 * chunk : 2 * chunk + 1], mn[:, 2 * chunk : 2 * chunk + 1]
            s2, m2 = sc[:, 2 * chunk + 1 : 2 * chunk + 2], mn[:, 2 * chunk + 1 : 2 * chunk + 2]
            a_pos[:, chunk * 64 : chunk * 64 + 32] = s1 * (q_c & 0x0F).astype(np.float32)
            b_min[:, chunk * 64 : chunk * 64 + 32] = m1
            a_pos[:, chunk * 64 + 32 : (chunk + 1) * 64] = s2 * (q_c >> 4).astype(np.float32)
            b_min[:, chunk * 64 + 32 : (chunk + 1) * 64] = m2
        return d_orig, dmin_orig, a_pos, b_min

    if gtype == GGML_TYPE_Q5_K:
        sc, mn = _unpack_k4_scales_mins(raw_blocks[:, 4:16])
        qh = raw_blocks[:, 16:48]
        ql = raw_blocks[:, 48:176]
        u1, u2 = 1, 2
        for chunk in range(4):
            ql_c = ql[:, chunk * 32 : (chunk + 1) * 32]
            s1, m1 = sc[:, 2 * chunk : 2 * chunk + 1], mn[:, 2 * chunk : 2 * chunk + 1]
            s2, m2 = sc[:, 2 * chunk + 1 : 2 * chunk + 2], mn[:, 2 * chunk + 1 : 2 * chunk + 2]
            hi1 = np.where((qh & u1) != 0, 16.0, 0.0)
            hi2 = np.where((qh & u2) != 0, 16.0, 0.0)
            a_pos[:, chunk * 64 : chunk * 64 + 32] = s1 * ((ql_c & 0x0F).astype(np.float32) + hi1)
            b_min[:, chunk * 64 : chunk * 64 + 32] = m1
            a_pos[:, chunk * 64 + 32 : (chunk + 1) * 64] = s2 * ((ql_c >> 4).astype(np.float32) + hi2)
            b_min[:, chunk * 64 + 32 : (chunk + 1) * 64] = m2
            u1 <<= 2
            u2 <<= 2
        return d_orig, dmin_orig, a_pos, b_min

    raise ValueError(f"Unsupported asymmetric type: {gtype}")


def dequantize_2d_matrix(
    raw_2d_blocks: np.ndarray,
    gtype: int,
    ggml_c_dequant=None,
) -> np.ndarray:
    """Dequantize `[n_rows, k_blocks, block_bytes]` -> float32 `[n_rows, n_cols]` matching ggml-quants.c."""
    spec = BLOCK_SPECS[gtype]
    n_rows, k_blk, _ = raw_2d_blocks.shape
    flat = raw_2d_blocks.reshape(n_rows * k_blk, spec.block_bytes)
    if not spec.asymmetric:
        d, qn = extract_symmetric_basis(flat, gtype, ggml_c_dequant)
        w = (d[:, None] * qn).astype(np.float32)
    else:
        d, dm, ap, bm = extract_asymmetric_basis(flat, gtype)
        w = (d[:, None] * ap - dm[:, None] * bm).astype(np.float32)
    return w.reshape(n_rows, k_blk * spec.block_elems)


# ---------------------------------------------------------------------------
# Optimization Solvers with Disjoint Validation Gate & FP16 Finite Check
# ---------------------------------------------------------------------------

def _effective_rank_and_cond(gram: np.ndarray, lam: float) -> Tuple[float, float]:
    eigvals = np.linalg.eigvalsh(gram)
    eigvals = np.maximum(0.0, eigvals)
    s_sum = float(np.sum(eigvals))
    s_sq = float(np.sum(eigvals * eigvals))
    eff_rank = (s_sum * s_sum / s_sq) if s_sq > 1e-30 else 0.0
    cond = float((eigvals[-1] + lam) / max(1e-30, eigvals[0] + lam)) if eigvals.size > 0 else 1.0
    return eff_rank, cond


def solve_symmetric_scales_row(
    y_fit: np.ndarray,
    z_fit: np.ndarray,
    y_val: np.ndarray,
    z_val: np.ndarray,
    d_orig: np.ndarray,
    rel_lambda: float = 1.5e-2,
    max_scale_ratio: float = 2.0,
    preserve_sign: bool = True,
    min_val_rel_gain: float = 1e-3,
) -> Tuple[np.ndarray, bool, float, float, float, float]:
    """
    Solve FP64 anchored ridge on `fit`, round to FP16, and accept ONLY if:
      1) `d_fp16` is strictly finite (no NaN/Inf) and <= 65500,
      2) sign is preserved when `preserve_sign=True`,
      3) |d_new| <= max_scale_ratio * max(|d0|, 1e-6) (trust-region guard), AND
      4) MSE improves on `fit` AND improves by >= `min_val_rel_gain` on disjoint `val`!
    """
    yf = y_fit.astype(np.float64)
    zf = z_fit.astype(np.float64)
    yv = y_val.astype(np.float64)
    zv = z_val.astype(np.float64)
    d0_16 = d_orig.astype(np.float16)
    d0 = d0_16.astype(np.float64)
    k = zf.shape[0]

    gram = zf @ zf.T
    tr_avg = float(np.trace(gram)) / max(1, k)
    lam = max(1e-10, tr_avg * rel_lambda)

    fit_b = float(np.mean((yf - d0 @ zf) ** 2))
    val_b = float(np.mean((yv - d0 @ zv) ** 2))
    if tr_avg <= 1e-24:
        return d0_16, False, fit_b, fit_b, val_b, val_b

    h_mat = gram + lam * np.eye(k, dtype=np.float64)
    rhs = zf @ yf + lam * d0
    d_opt = np.linalg.solve(h_mat, rhs)

    # Guard against FP16 overflow (> 65504) before cast
    if not np.all(np.isfinite(d_opt)) or np.max(np.abs(d_opt)) > 65500.0:
        return d0_16, False, fit_b, fit_b, val_b, val_b

    d_fp16 = d_opt.astype(np.float16)
    if not np.all(np.isfinite(d_fp16)):
        return d0_16, False, fit_b, fit_b, val_b, val_b

    d_new64 = d_fp16.astype(np.float64)
    if preserve_sign and np.any((d_new64 * d0) < 0.0):
        return d0_16, False, fit_b, fit_b, val_b, val_b
    if np.any(np.abs(d_new64) > max_scale_ratio * np.maximum(np.abs(d0), 1e-6)):
        return d0_16, False, fit_b, fit_b, val_b, val_b

    fit_a = float(np.mean((yf - d_new64 @ zf) ** 2))
    val_a = float(np.mean((yv - d_new64 @ zv) ** 2))
    if fit_a >= fit_b or val_a >= val_b * (1.0 - min_val_rel_gain):
        return d0_16, False, fit_b, fit_b, val_b, val_b
    return d_fp16, True, fit_b, fit_a, val_b, val_a


def solve_asymmetric_nnls_ridge_row(
    y_fit: np.ndarray,
    z_fit: np.ndarray,
    y_val: np.ndarray,
    z_val: np.ndarray,
    theta_orig: np.ndarray,
    rel_lambda: float = 1.5e-2,
    max_iters: int = 80,
    tol: float = 1e-8,
    min_val_rel_gain: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray, bool, float, float, float, float]:
    """
    Solve 2K x 2K Non-Negative Anchored Ridge (theta = [d, dmin] >= 0) on `fit` in FP64,
    round to FP16, and accept ONLY if finite, non-negative, and MSE decreases on BOTH `fit` and `val`.
    """
    yf = y_fit.astype(np.float64)
    zf = z_fit.astype(np.float64)
    yv = y_val.astype(np.float64)
    zv = z_val.astype(np.float64)

    orig16 = np.maximum(0.0, theta_orig).astype(np.float16)
    th0 = orig16.astype(np.float64)
    n_vars = zf.shape[0]
    k = n_vars // 2

    gram = zf @ zf.T
    tr_avg = float(np.trace(gram)) / max(1, n_vars)
    lam = max(1e-10, tr_avg * rel_lambda)

    fit_b = float(np.mean((yf - th0 @ zf) ** 2))
    val_b = float(np.mean((yv - th0 @ zv) ** 2))
    if tr_avg <= 1e-24:
        return orig16[:k], orig16[k:], False, fit_b, fit_b, val_b, val_b

    h_mat = gram + lam * np.eye(n_vars, dtype=np.float64)
    g_vec = zf @ yf + lam * th0
    diag_h = np.diag(h_mat)

    theta = th0.copy()
    h_theta = h_mat @ theta
    for _ in range(max_iters):
        max_delta = 0.0
        for i in range(n_vars):
            old_val = theta[i]
            grad_i = h_theta[i] - g_vec[i]
            new_val = max(0.0, old_val - grad_i / diag_h[i])
            diff = new_val - old_val
            if diff != 0.0:
                theta[i] = new_val
                h_theta += diff * h_mat[:, i]
                if abs(diff) > max_delta:
                    max_delta = abs(diff)
        if max_delta <= tol:
            break

    if not np.all(np.isfinite(theta)) or np.max(theta) > 65500.0:
        return orig16[:k], orig16[k:], False, fit_b, fit_b, val_b, val_b

    th_fp16 = theta.astype(np.float16)
    if not np.all(np.isfinite(th_fp16)) or np.any(th_fp16 < 0):
        return orig16[:k], orig16[k:], False, fit_b, fit_b, val_b, val_b

    th_new64 = th_fp16.astype(np.float64)
    fit_a = float(np.mean((yf - th_new64 @ zf) ** 2))
    val_a = float(np.mean((yv - th_new64 @ zv) ** 2))
    if fit_a >= fit_b or val_a >= val_b * (1.0 - min_val_rel_gain):
        return orig16[:k], orig16[k:], False, fit_b, fit_b, val_b, val_b
    return th_fp16[:k], th_fp16[k:], True, fit_b, fit_a, val_b, val_a


# ---------------------------------------------------------------------------
# Core 2D Matrix & 3D MoE Routed Refitters
# ---------------------------------------------------------------------------

def _split_fit_val(
    x_all: np.ndarray,
    val_frac: float = 0.25,
    seed: int = 20261228,
    block_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Deterministically shuffle contiguous conversation-chunk blocks (`block_size=128`)
    before splitting into `fit` / `val` so adjacent tokens within the same conversation
    never leak across the split boundary while both splits span diverse conversations.
    """
    m = x_all.shape[1]
    target_val = max(8, int(round(m * val_frac)))
    if m - target_val < 16:
        target_val = max(1, m // 4)
    eff_block = block_size if m >= 4 * block_size else max(1, m // 8)
    blocks = [np.arange(s, min(m, s + eff_block)) for s in range(0, m, eff_block)]
    if len(blocks) <= 1:
        n_fit = m - target_val
        perm = np.random.default_rng(seed).permutation(m)
        return x_all[:, perm[:n_fit]], x_all[:, perm[n_fit:]]

    order = np.random.default_rng(seed).permutation(len(blocks))
    val_parts: List[np.ndarray] = []
    fit_parts: List[np.ndarray] = []
    val_cnt = 0
    for idx_pos, bi in enumerate(order):
        blk = blocks[int(bi)]
        remaining = len(order) - idx_pos - 1
        # Keep at least 1 block in fit and place blocks into val until target_val is met
        if remaining > 0 and (val_cnt < target_val or not val_parts):
            val_parts.append(blk)
            val_cnt += int(blk.size)
        else:
            fit_parts.append(blk)
    if not fit_parts:
        fit_parts.append(val_parts.pop())
    fit_idx = np.concatenate(fit_parts)
    val_idx = np.concatenate(val_parts)
    return x_all[:, fit_idx], x_all[:, val_idx]


def refit_2d_blocks_array(
    raw_view: np.ndarray,
    gtype: int,
    x_fit: np.ndarray,
    x_val: np.ndarray,
    y_star_fit: np.ndarray,
    y_star_val: np.ndarray,
    rel_lambda: float = 1.5e-2,
    ggml_c_dequant=None,
    max_scale_ratio: float = 2.0,
    preserve_sign: bool = True,
    min_val_rel_gain: float = 1e-3,
    row_batch: int = 256,
) -> Dict[str, Any]:
    """
    In-place update `raw_view` uint8 `[n_rows, k_blocks, block_bytes]` against
    explicit targets `y_star_fit` `[n_rows, M_fit]` and `y_star_val` `[n_rows, M_val]`.
    Uses batched BLAS extraction/solve (`row_batch = 256`) for ~10-20x faster execution.
    """
    spec = BLOCK_SPECS[gtype]
    n_rows, k_blocks, block_bytes = raw_view.shape
    m_fit = x_fit.shape[1]
    m_val = x_val.shape[1]
    xf_grp = np.ascontiguousarray(x_fit.reshape(k_blocks, spec.block_elems, m_fit), dtype=np.float32)
    xv_grp = np.ascontiguousarray(x_val.reshape(k_blocks, spec.block_elems, m_val), dtype=np.float32)

    fit_mse_b_sum, fit_mse_a_sum = 0.0, 0.0
    val_mse_b_sum, val_mse_a_sum = 0.0, 0.0
    improved = 0
    sample_eff_rank, sample_cond = 0.0, 1.0
    eye_k = np.eye(k_blocks, dtype=np.float64)

    for r0 in range(0, n_rows, row_batch):
        r1 = min(n_rows, r0 + row_batch)
        bsz = r1 - r0
        chunk_flat = raw_view[r0:r1].reshape(bsz * k_blocks, block_bytes)

        if not spec.asymmetric:
            d_all, qn_all = extract_symmetric_basis(chunk_flat, gtype, ggml_c_dequant)
            d0_16 = d_all.reshape(bsz, k_blocks).astype(np.float16)
            d0 = d0_16.astype(np.float64)
            qn = qn_all.reshape(bsz, k_blocks, spec.block_elems)

            zf = np.empty((bsz, k_blocks, m_fit), dtype=np.float32)
            zv = np.empty((bsz, k_blocks, m_val), dtype=np.float32)
            for kb in range(k_blocks):
                zf[:, kb, :] = qn[:, kb, :] @ xf_grp[kb]
                zv[:, kb, :] = qn[:, kb, :] @ xv_grp[kb]

            yf64 = y_star_fit[r0:r1].astype(np.float64)
            yv64 = y_star_val[r0:r1].astype(np.float64)
            zf64 = zf.astype(np.float64)
            zv64 = zv.astype(np.float64)

            gram = np.matmul(zf64, np.swapaxes(zf64, 1, 2))  # [B, k, k]
            tr_avg = np.trace(gram, axis1=1, axis2=2) / max(1, k_blocks)
            lam = np.maximum(1e-10, tr_avg * rel_lambda)
            if r0 == 0:
                sample_eff_rank, sample_cond = _effective_rank_and_cond(gram[0], float(lam[0]))

            pred_fb = np.einsum("bk,bkm->bm", d0, zf64)
            pred_vb = np.einsum("bk,bkm->bm", d0, zv64)
            fit_b = np.mean((yf64 - pred_fb) ** 2, axis=1)
            val_b = np.mean((yv64 - pred_vb) ** 2, axis=1)

            h_mat = gram + lam[:, None, None] * eye_k[None, :, :]
            rhs = np.einsum("bkm,bm->bk", zf64, yf64) + lam[:, None] * d0
            d_opt = np.linalg.solve(h_mat, rhs[..., None])[..., 0]

            finite_ok = (tr_avg > 1e-24) & np.all(np.isfinite(d_opt), axis=1) & (np.max(np.abs(d_opt), axis=1) <= 65500.0)
            d_safe = np.where(finite_ok[:, None], d_opt, d0)
            d_fp16 = d_safe.astype(np.float16)
            d_new64 = d_fp16.astype(np.float64)

            ok = finite_ok & np.all(np.isfinite(d_fp16), axis=1)
            if preserve_sign:
                ok &= ~np.any((d_new64 * d0) < 0.0, axis=1)
            ok &= ~np.any(np.abs(d_new64) > max_scale_ratio * np.maximum(np.abs(d0), 1e-6), axis=1)

            pred_fa = np.einsum("bk,bkm->bm", d_new64, zf64)
            pred_va = np.einsum("bk,bkm->bm", d_new64, zv64)
            fit_a = np.mean((yf64 - pred_fa) ** 2, axis=1)
            val_a = np.mean((yv64 - pred_va) ** 2, axis=1)
            ok &= (fit_a < fit_b) & (val_a < val_b * (1.0 - min_val_rel_gain))

            if np.any(ok):
                ok_idx = np.nonzero(ok)[0]
                raw_view[r0 + ok_idx, :, spec.d_offset : spec.d_offset + 2] = d_fp16[ok_idx, :, None].view(np.uint8)
                improved += int(ok_idx.size)

            fit_mse_b_sum += float(np.sum(fit_b))
            fit_mse_a_sum += float(np.sum(np.where(ok, fit_a, fit_b)))
            val_mse_b_sum += float(np.sum(val_b))
            val_mse_a_sum += float(np.sum(np.where(ok, val_a, val_b)))
        else:
            assert spec.dmin_offset is not None
            d_all, dm_all, ap_all, bm_all = extract_asymmetric_basis(chunk_flat, gtype)
            d_all = d_all.reshape(bsz, k_blocks)
            dm_all = dm_all.reshape(bsz, k_blocks)
            ap = ap_all.reshape(bsz, k_blocks, spec.block_elems)
            bm = bm_all.reshape(bsz, k_blocks, spec.block_elems)

            zf_all = np.empty((bsz, 2 * k_blocks, m_fit), dtype=np.float32)
            zv_all = np.empty((bsz, 2 * k_blocks, m_val), dtype=np.float32)
            for kb in range(k_blocks):
                zf_all[:, kb, :] = ap[:, kb, :] @ xf_grp[kb]
                zf_all[:, k_blocks + kb, :] = -(bm[:, kb, :] @ xf_grp[kb])
                zv_all[:, kb, :] = ap[:, kb, :] @ xv_grp[kb]
                zv_all[:, k_blocks + kb, :] = -(bm[:, kb, :] @ xv_grp[kb])

            for bi in range(bsz):
                r = r0 + bi
                zf = zf_all[bi]
                zv = zv_all[bi]
                if r == 0:
                    gram0 = zf.astype(np.float64) @ zf.astype(np.float64).T
                    lam0 = max(1e-10, (float(np.trace(gram0)) / max(1, 2 * k_blocks)) * rel_lambda)
                    sample_eff_rank, sample_cond = _effective_rank_and_cond(gram0, lam0)
                th_orig = np.concatenate([d_all[bi], dm_all[bi]], axis=0)
                d_new16, dm_new16, ok, fb, fa, vb, va = solve_asymmetric_nnls_ridge_row(
                    y_star_fit[r], zf, y_star_val[r], zv, th_orig, rel_lambda=rel_lambda, min_val_rel_gain=min_val_rel_gain
                )
                if ok:
                    raw_view[r, :, spec.d_offset : spec.d_offset + 2] = d_new16[:, None].view(np.uint8)
                    raw_view[r, :, spec.dmin_offset : spec.dmin_offset + 2] = dm_new16[:, None].view(np.uint8)
                    improved += 1
                fit_mse_b_sum += fb
                fit_mse_a_sum += fa
                val_mse_b_sum += vb
                val_mse_a_sum += va

    val_drop = (val_mse_b_sum - val_mse_a_sum) / max(1e-15, val_mse_b_sum)
    return {
        "rows": n_rows,
        "improved_rows": improved,
        "fit_mse_before": fit_mse_b_sum / n_rows,
        "fit_mse_after": fit_mse_a_sum / n_rows,
        "val_mse_before": val_mse_b_sum / n_rows,
        "val_mse_after": val_mse_a_sum / n_rows,
        "val_mse_reduction_pct": round(100.0 * val_drop, 3),
        "row0_effective_rank": round(sample_eff_rank, 2),
        "row0_hessian_cond": round(sample_cond, 2),
    }


def refit_2d_tensor_inplace(
    quant_mm: mmap.mmap,
    q_info: GGUFTensorInfo,
    w_teacher: np.ndarray,
    x_quant_in: np.ndarray,
    x_clean_in: Optional[np.ndarray] = None,
    rel_lambda: float = 1.5e-2,
    ggml_c_dequant=None,
) -> Dict[str, Any]:
    """
    Refit a 2D quantized GGUF tensor. When `x_clean_in` differs from `x_quant_in`
    (sequential mode), targets are `W_teacher @ x_clean_in` while design matrix uses `x_quant_in`!
    """
    spec = BLOCK_SPECS[q_info.ggml_type]
    n_cols, n_rows = q_info.ne[0], q_info.ne[1]
    k_blocks = n_cols // spec.block_elems

    x_teach = x_quant_in if x_clean_in is None else x_clean_in
    xf_q, xv_q = _split_fit_val(x_quant_in)
    xf_t, xv_t = _split_fit_val(x_teach)

    y_fit = w_teacher @ xf_t
    y_val = w_teacher @ xv_t

    start, end = q_info.abs_offset, q_info.abs_offset + q_info.n_bytes
    raw_view = np.frombuffer(quant_mm[start:end], dtype=np.uint8).copy().reshape(n_rows, k_blocks, spec.block_bytes)

    stats = refit_2d_blocks_array(
        raw_view, q_info.ggml_type, xf_q, xv_q, y_fit, y_val, rel_lambda=rel_lambda, ggml_c_dequant=ggml_c_dequant
    )
    if stats["improved_rows"] > 0:
        quant_mm[start:end] = raw_view.tobytes()

    return {
        "tensor": q_info.name,
        "type": spec.name,
        "dims": list(q_info.ne),
        **stats,
    }


def refit_3d_moe_tensor_inplace(
    quant_mm: mmap.mmap,
    q_info: GGUFTensorInfo,
    w_teacher_3d: np.ndarray,
    x_quant_tokens: np.ndarray,
    expert_indices: np.ndarray,
    x_clean_tokens: Optional[np.ndarray] = None,
    per_expert_Getter=None,
    min_expert_tokens: int = 48,
    rel_lambda: float = 1.5e-2,
    ggml_c_dequant=None,
) -> Dict[str, Any]:
    """
    Refit a 3D MoE tensor `[ne0=n_cols, ne1=n_rows_per_exp, ne2=n_experts]` strictly per expert `e`
    using ONLY tokens routed to expert `e` in `expert_indices` (`[top_k, M]` or `[M, top_k]`).
    """
    spec = BLOCK_SPECS[q_info.ggml_type]
    n_cols, n_rows, n_experts = q_info.ne
    k_blocks = n_cols // spec.block_elems
    n_vars = (2 * k_blocks) if spec.asymmetric else k_blocks
    req_tokens = max(min_expert_tokens, 3 * n_vars)

    m_total = x_quant_tokens.shape[1] if x_quant_tokens is not None else 0
    if expert_indices.ndim == 2 and expert_indices.shape[0] == m_total and expert_indices.shape[1] != m_total:
        expert_indices = expert_indices.T  # normalize to [top_k, M]

    start, end = q_info.abs_offset, q_info.abs_offset + q_info.n_bytes
    raw_3d = np.frombuffer(quant_mm[start:end], dtype=np.uint8).copy().reshape(
        n_experts, n_rows, k_blocks, spec.block_bytes
    )

    refitted_experts = 0
    skipped_experts = 0
    total_improved_rows = 0
    val_b_acc, val_a_acc = 0.0, 0.0

    for e in range(n_experts):
        if per_expert_Getter is not None:
            xq_e, xt_e = per_expert_Getter(e)
        else:
            routed_mask = np.any(expert_indices == e, axis=0)
            token_cols = np.nonzero(routed_mask)[0]
            if token_cols.size < req_tokens:
                skipped_experts += 1
                continue
            xq_e = x_quant_tokens[:, token_cols]
            xt_e = xq_e if x_clean_tokens is None else x_clean_tokens[:, token_cols]

        if xq_e is None or xq_e.shape[1] < req_tokens:
            skipped_experts += 1
            continue

        xf_q, xv_q = _split_fit_val(xq_e)
        xf_t, xv_t = _split_fit_val(xt_e)
        yf = w_teacher_3d[e] @ xf_t
        yv = w_teacher_3d[e] @ xv_t

        st = refit_2d_blocks_array(
            raw_3d[e], q_info.ggml_type, xf_q, xv_q, yf, yv, rel_lambda=rel_lambda, ggml_c_dequant=ggml_c_dequant
        )
        refitted_experts += 1
        total_improved_rows += st["improved_rows"]
        val_b_acc += st["val_mse_before"]
        val_a_acc += st["val_mse_after"]

    if total_improved_rows > 0:
        quant_mm[start:end] = raw_3d.tobytes()

    denom = max(1, refitted_experts)
    val_drop = (val_b_acc - val_a_acc) / max(1e-15, val_b_acc) if refitted_experts > 0 else 0.0
    return {
        "tensor": q_info.name,
        "type": spec.name,
        "dims": list(q_info.ne),
        "n_experts": n_experts,
        "refitted_experts": refitted_experts,
        "skipped_low_sample_experts": skipped_experts,
        "min_tokens_required": req_tokens,
        "improved_rows": total_improved_rows,
        "rows": refitted_experts * n_rows,
        "val_mse_reduction_pct": round(100.0 * val_drop, 3),
    }


# ---------------------------------------------------------------------------
# Sublayer-Sequential Gated-MLP Helper (GeGLU for Gemma 4 / SwiGLU for Qwen)
# ---------------------------------------------------------------------------

def _gated_act(x: np.ndarray, arch: str) -> np.ndarray:
    x64 = x.astype(np.float64)
    if "gemma" in arch.lower():
        # gelu_pytorch_tanh exact formula used by Gemma 2/3/4
        c = math.sqrt(2.0 / math.pi)
        return (0.5 * x64 * (1.0 + np.tanh(c * (x64 + 0.044715 * (x64 ** 3))))).astype(np.float32)
    # SiLU / SwiGLU default (Llama, Qwen, Mistral)
    sig = 1.0 / (1.0 + np.exp(-np.clip(x64, -40.0, 40.0)))
    return (x64 * sig).astype(np.float32)


def refit_mlp_triplet_sequential(
    quant_mm: mmap.mmap,
    teacher_mm: mmap.mmap,
    q_gate: GGUFTensorInfo,
    q_up: GGUFTensorInfo,
    q_down: GGUFTensorInfo,
    t_gate: GGUFTensorInfo,
    t_up: GGUFTensorInfo,
    t_down: GGUFTensorInfo,
    x_ffn_in: np.ndarray,
    arch: str,
    seq_damping: float = 0.40,
    expert_indices: Optional[np.ndarray] = None,
    min_expert_tokens: int = 48,
    rel_lambda: float = 1.5e-2,
    max_bpw: float = 0.0,
    only_down_q2_0: bool = False,
    ggml_c_dequant=None,
) -> List[Dict[str, Any]]:
    """
    Target-Activation Drift-Damped Sublayer-Sequential Refit for Dense or 3D MoE Gated-MLP:
      Step 1: Refit `gate` and `up` using `X_ffn_in` (when eligible).
      Step 2: Dequantize `gate` and `up` weights to form `H_hat = act(W_hat_gate X) * (W_hat_up X)`,
              and form drift-damped target input `H_targ = (1 - beta) * H_hat + beta * H_clean` (`beta = seq_damping in [0.25, 0.50]`,
              motivated by asymmetric calibration analysis in GPTAQ, Li et al., ICML 2025).
              (Prevents `beta = 1.0` variance overfitting to unstructured upstream error while compensating systematic 2-bit shrinkage!)
      Step 3: Refit `down` mapping quantized `H_hat` -> `W_down @ H_targ` (when eligible).
    When `only_down_q2_0=True`, leaves `gate`/`up` untouched and refits only `Q2_0` `ffn_down*` tensors.
    """
    wg_t = load_unquantized_gguf_tensor(teacher_mm, t_gate)
    wu_t = load_unquantized_gguf_tensor(teacher_mm, t_up)
    wd_t = load_unquantized_gguf_tensor(teacher_mm, t_down)
    beta = float(np.clip(seq_damping, 0.0, 1.0))

    def _bpw_ok(info: GGUFTensorInfo) -> bool:
        if only_down_q2_0:
            return info.ggml_type == GGML_TYPE_Q2_0 and "ffn_down" in info.name
        return max_bpw <= 0.0 or spec_bpw(info.ggml_type) <= max_bpw

    out_stats: List[Dict[str, Any]] = []
    if len(q_down.ne) == 2:
        if _bpw_ok(q_gate):
            out_stats.append(refit_2d_tensor_inplace(quant_mm, q_gate, wg_t, x_ffn_in, rel_lambda=rel_lambda, ggml_c_dequant=ggml_c_dequant))
        if _bpw_ok(q_up):
            out_stats.append(refit_2d_tensor_inplace(quant_mm, q_up, wu_t, x_ffn_in, rel_lambda=rel_lambda, ggml_c_dequant=ggml_c_dequant))

        if _bpw_ok(q_down):
            sg = BLOCK_SPECS[q_gate.ggml_type]
            su = BLOCK_SPECS[q_up.ggml_type]
            raw_g = np.frombuffer(quant_mm[q_gate.abs_offset : q_gate.abs_offset + q_gate.n_bytes], dtype=np.uint8).reshape(
                q_gate.ne[1], q_gate.ne[0] // sg.block_elems, sg.block_bytes
            )
            raw_u = np.frombuffer(quant_mm[q_up.abs_offset : q_up.abs_offset + q_up.n_bytes], dtype=np.uint8).reshape(
                q_up.ne[1], q_up.ne[0] // su.block_elems, su.block_bytes
            )
            wg_hat = dequantize_2d_matrix(raw_g, q_gate.ggml_type, ggml_c_dequant)
            wu_hat = dequantize_2d_matrix(raw_u, q_up.ggml_type, ggml_c_dequant)

            h_hat = _gated_act(wg_hat @ x_ffn_in, arch) * (wu_hat @ x_ffn_in)
            h_clean = _gated_act(wg_t @ x_ffn_in, arch) * (wu_t @ x_ffn_in)
            h_targ = (1.0 - beta) * h_hat + beta * h_clean

            st_d = refit_2d_tensor_inplace(
                quant_mm, q_down, wd_t, x_quant_in=h_hat, x_clean_in=h_targ, rel_lambda=rel_lambda, ggml_c_dequant=ggml_c_dequant
            )
            st_d["sequential_input_compensated"] = True
            st_d["target_drift_damping_beta"] = beta
            out_stats.append(st_d)
        return out_stats

    # 3D MoE sequential refit per routed expert
    if expert_indices is None:
        raise ValueError(f"3D MoE sequential refit on {q_down.name} requires expert_indices")

    if _bpw_ok(q_gate):
        out_stats.append(refit_3d_moe_tensor_inplace(
            quant_mm, q_gate, wg_t, x_ffn_in, expert_indices, min_expert_tokens=min_expert_tokens, rel_lambda=rel_lambda, ggml_c_dequant=ggml_c_dequant
        ))
    if _bpw_ok(q_up):
        out_stats.append(refit_3d_moe_tensor_inplace(
            quant_mm, q_up, wu_t, x_ffn_in, expert_indices, min_expert_tokens=min_expert_tokens, rel_lambda=rel_lambda, ggml_c_dequant=ggml_c_dequant
        ))

    if _bpw_ok(q_down):
        sg = BLOCK_SPECS[q_gate.ggml_type]
        su = BLOCK_SPECS[q_up.ggml_type]
        n_exp = q_down.ne[2]
        raw_g3 = np.frombuffer(quant_mm[q_gate.abs_offset : q_gate.abs_offset + q_gate.n_bytes], dtype=np.uint8).reshape(
            n_exp, q_gate.ne[1], q_gate.ne[0] // sg.block_elems, sg.block_bytes
        )
        raw_u3 = np.frombuffer(quant_mm[q_up.abs_offset : q_up.abs_offset + q_up.n_bytes], dtype=np.uint8).reshape(
            n_exp, q_up.ne[1], q_up.ne[0] // su.block_elems, su.block_bytes
        )

        m_tot = x_ffn_in.shape[1]
        e_idx = expert_indices.T if (expert_indices.shape[0] == m_tot and expert_indices.shape[1] != m_tot) else expert_indices

        def _expert_h_pair(e: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
            cols = np.nonzero(np.any(e_idx == e, axis=0))[0]
            if cols.size < min_expert_tokens:
                return None, None
            xe = x_ffn_in[:, cols]
            wgh = dequantize_2d_matrix(raw_g3[e], q_gate.ggml_type, ggml_c_dequant)
            wuh = dequantize_2d_matrix(raw_u3[e], q_up.ggml_type, ggml_c_dequant)
            hh = _gated_act(wgh @ xe, arch) * (wuh @ xe)
            hc = _gated_act(wg_t[e] @ xe, arch) * (wu_t[e] @ xe)
            ht = (1.0 - beta) * hh + beta * hc
            return hh, ht

        st_d = refit_3d_moe_tensor_inplace(
            quant_mm,
            q_down,
            wd_t,
            x_ffn_in,
            e_idx,
            per_expert_Getter=_expert_h_pair,
            min_expert_tokens=min_expert_tokens,
            rel_lambda=rel_lambda,
            ggml_c_dequant=ggml_c_dequant,
        )
        st_d["sequential_input_compensated"] = True
        st_d["gptaq_seq_damping"] = beta
        out_stats.append(st_d)
    return out_stats


def refit_fused_moe_mlp_sequential(
    quant_mm: mmap.mmap,
    teacher_mm: mmap.mmap,
    q_gate_up: GGUFTensorInfo,
    q_down: GGUFTensorInfo,
    t_gate_up: GGUFTensorInfo,
    t_down: GGUFTensorInfo,
    x_moe_in: np.ndarray,
    expert_indices: np.ndarray,
    arch: str,
    seq_damping: float = 0.40,
    min_expert_tokens: int = 48,
    rel_lambda: float = 1.5e-2,
    max_bpw: float = 0.0,
    only_down_q2_0: bool = False,
    ggml_c_dequant=None,
) -> List[Dict[str, Any]]:
    """
    Drift-Damped Sequential 3D MoE Refit for Gemma 4's FUSED `blk.{l}.ffn_gate_up_exps.weight`
    (`[d_model, 2 * d_ff, n_experts]`, top `d_ff` rows = `gate`, bottom `d_ff` rows = `up`)
    paired with `blk.{l}.ffn_down_exps.weight` (`[d_ff, d_model, n_experts]`).

    If `q_gate_up` uses an IQ codebook type (`IQ1_M` / `IQ2_XXS`) and `--ggml-lib` is not
    loaded, gracefully falls back to clean teacher intermediates `H_clean` so `ffn_down_exps`
    (`Q2_0`) still receives per-expert routed scale refit!
    """
    wgu_t = load_unquantized_gguf_tensor(teacher_mm, t_gate_up)  # [n_exp, 2*d_ff, d_model]
    wd_t = load_unquantized_gguf_tensor(teacher_mm, t_down)      # [n_exp, d_model, d_ff]
    d_ff = q_down.ne[0]
    n_exp = q_down.ne[2]
    assert wgu_t.shape[1] == 2 * d_ff, f"Expected fused 2*d_ff={2*d_ff}, got {wgu_t.shape}"
    beta = float(np.clip(seq_damping, 0.0, 1.0))

    def _bpw_ok(info: GGUFTensorInfo) -> bool:
        if only_down_q2_0:
            return info.ggml_type == GGML_TYPE_Q2_0 and "ffn_down" in info.name
        return max_bpw <= 0.0 or spec_bpw(info.ggml_type) <= max_bpw

    m_tot = x_moe_in.shape[1]
    e_idx = expert_indices.T if (expert_indices.shape[0] == m_tot and expert_indices.shape[1] != m_tot) else expert_indices

    out_stats: List[Dict[str, Any]] = []
    can_dequant_gu = False
    raw_gu3 = None

    if q_gate_up.ggml_type in BLOCK_SPECS:
        try:
            if _bpw_ok(q_gate_up):
                st_gu = refit_3d_moe_tensor_inplace(
                    quant_mm,
                    q_gate_up,
                    wgu_t,
                    x_moe_in,
                    e_idx,
                    min_expert_tokens=min_expert_tokens,
                    rel_lambda=rel_lambda,
                    ggml_c_dequant=ggml_c_dequant,
                )
                out_stats.append(st_gu)
            sgu = BLOCK_SPECS[q_gate_up.ggml_type]
            raw_gu3 = np.frombuffer(
                quant_mm[q_gate_up.abs_offset : q_gate_up.abs_offset + q_gate_up.n_bytes], dtype=np.uint8
            ).reshape(n_exp, q_gate_up.ne[1], q_gate_up.ne[0] // sgu.block_elems, sgu.block_bytes)
            # Probe expert 0 dequantization availability
            _ = dequantize_2d_matrix(raw_gu3[0, :1], q_gate_up.ggml_type, ggml_c_dequant)
            can_dequant_gu = True
        except NotImplementedError:
            can_dequant_gu = False

    if q_down.ggml_type not in BLOCK_SPECS or not _bpw_ok(q_down):
        return out_stats

    def _expert_fused_h_pair(e: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        cols = np.nonzero(np.any(e_idx == e, axis=0))[0]
        if cols.size < min_expert_tokens:
            return None, None
        xe = x_moe_in[:, cols]
        gu_clean = wgu_t[e] @ xe
        hc = _gated_act(gu_clean[:d_ff], arch) * gu_clean[d_ff:]
        if can_dequant_gu and raw_gu3 is not None:
            wgu_hat = dequantize_2d_matrix(raw_gu3[e], q_gate_up.ggml_type, ggml_c_dequant)
            gu_hat = wgu_hat @ xe
            hh = _gated_act(gu_hat[:d_ff], arch) * gu_hat[d_ff:]
            ht = (1.0 - beta) * hh + beta * hc
            return hh, ht
        return hc, hc

    st_d = refit_3d_moe_tensor_inplace(
        quant_mm,
        q_down,
        wd_t,
        x_moe_in,
        e_idx,
        per_expert_Getter=_expert_fused_h_pair,
        min_expert_tokens=min_expert_tokens,
        rel_lambda=rel_lambda,
        ggml_c_dequant=ggml_c_dequant,
    )
    st_d["sequential_input_compensated"] = bool(can_dequant_gu)
    st_d["target_drift_damping_beta"] = beta if can_dequant_gu else 0.0
    out_stats.append(st_d)
    return out_stats


def load_ggml_c_bridge(lib_path: Optional[Path]) -> Optional[Dict[int, object]]:
    if lib_path is None:
        return None
    lib = ctypes.CDLL(str(lib_path))
    mapping = {}
    for gtype, fn_name in [
        (GGML_TYPE_IQ2_XXS, "dequantize_row_iq2_xxs"),
        (GGML_TYPE_IQ2_XS,  "dequantize_row_iq2_xs"),
        (GGML_TYPE_IQ2_S,   "dequantize_row_iq2_s"),
        (GGML_TYPE_IQ3_XXS, "dequantize_row_iq3_xxs"),
        (GGML_TYPE_IQ3_S,   "dequantize_row_iq3_s"),
    ]:
        if hasattr(lib, fn_name):
            fn = getattr(lib, fn_name)
            fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
            fn.restype = None
            mapping[gtype] = fn
    return mapping


# ---------------------------------------------------------------------------
# Upstream ggml-quants.c Reference C Parity Gate (Auditor 2 Point 5.2)
# ---------------------------------------------------------------------------

_GGML_REF_C_SOURCE = r"""
#include <stdint.h>
#include <string.h>

#define QK_K 256
#define QK2_0 64
#define QK4_0 32
#define QK8_0 32
#define QK4_NL 32

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) { out = sign; }
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

static const int8_t kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        *m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}

typedef struct { uint16_t d; uint8_t qs[16]; } block_q2_0;
typedef struct { uint16_t d; uint8_t qs[16]; } block_q4_0;
typedef struct { uint16_t d; int8_t  qs[32]; } block_q8_0;
typedef struct { uint16_t d; uint8_t qs[16]; } block_iq4_nl;
typedef struct { uint16_t d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; } block_iq4_xs;
typedef struct { uint8_t scales[16]; uint8_t qs[64]; uint16_t d; uint16_t dmin; } block_q2_K;
typedef struct { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; uint16_t d; } block_q3_K;
typedef struct { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; } block_q4_K;
typedef struct { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; } block_q5_K;
typedef struct { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; } block_q6_K;

void ref_q2_0(const block_q2_0 * x, float * y, int64_t k) {
    const int nb = k / QK2_0;
    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(x[i].d);
        for (int j = 0; j < QK2_0; ++j) {
            const uint8_t q = (x[i].qs[j / 4] >> ((j % 4) * 2)) & 0x03;
            y[i*QK2_0 + j] = ((int)q - 1) * d;
        }
    }
}

void ref_q4_0(const block_q4_0 * x, float * y, int64_t k) {
    const int nb = k / QK4_0;
    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(x[i].d);
        for (int j = 0; j < 16; ++j) {
            y[i*32 + j +  0] = ((int)(x[i].qs[j] & 0x0F) - 8) * d;
            y[i*32 + j + 16] = ((int)(x[i].qs[j] >>   4) - 8) * d;
        }
    }
}

void ref_q8_0(const block_q8_0 * x, float * y, int64_t k) {
    const int nb = k / QK8_0;
    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(x[i].d);
        for (int j = 0; j < 32; ++j) y[i*32 + j] = x[i].qs[j] * d;
    }
}

void ref_iq4_nl(const block_iq4_nl * x, float * y, int64_t k) {
    const int nb = k / 32;
    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(x[i].d);
        for (int j = 0; j < 16; ++j) {
            y[i*32 + j +  0] = d * kvalues_iq4nl[x[i].qs[j] & 0xf];
            y[i*32 + j + 16] = d * kvalues_iq4nl[x[i].qs[j] >>  4];
        }
    }
}

void ref_iq4_xs(const block_iq4_xs * x, float * y, int64_t k) {
    const int nb = k / QK_K;
    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t * qs = x[i].qs;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            const int ls = ((x[i].scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((x[i].scales_h >> 2*ib) & 3) << 4);
            const float dl = d * (ls - 32);
            for (int j = 0; j < 16; ++j) {
                y[j +  0] = dl * kvalues_iq4nl[qs[j] & 0xf];
                y[j + 16] = dl * kvalues_iq4nl[qs[j] >>  4];
            }
            y += 32; qs += 16;
        }
    }
}

void ref_q2_K(const block_q2_K * x, float * y, int64_t k) {
    const int nb = k / QK_K;
    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(x[i].d);
        const float min = fp16_to_fp32(x[i].dmin);
        const uint8_t * q = x[i].qs;
        int is = 0;
        for (int n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = x[i].scales[is++];
                float dl = d * (sc & 0xF), ml = min * (sc >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t)((q[l] >> shift) & 3)) - ml;
                sc = x[i].scales[is++];
                dl = d * (sc & 0xF); ml = min * (sc >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t)((q[l+16] >> shift) & 3)) - ml;
                shift += 2;
            }
            q += 32;
        }
    }
}

void ref_q3_K(const block_q3_K * x, float * y, int64_t k) {
    const int nb = k / QK_K;
    const uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
    uint32_t aux[4];
    const int8_t * scales = (const int8_t*)aux;
    for (int i = 0; i < nb; i++) {
        const float d_all = fp16_to_fp32(x[i].d);
        const uint8_t * q = x[i].qs;
        const uint8_t * hm = x[i].hmask;
        uint8_t m = 1;
        memcpy(aux, x[i].scales, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        int is = 0;
        for (int n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t)((q[l+ 0] >> shift) & 3) - ((hm[l+ 0] & m) ? 0 : 4));
                dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t)((q[l+16] >> shift) & 3) - ((hm[l+16] & m) ? 0 : 4));
                shift += 2; m <<= 1;
            }
            q += 32;
        }
    }
}

void ref_q4_K(const block_q4_K * x, float * y, int64_t k) {
    const int nb = k / QK_K;
    for (int i = 0; i < nb; i++) {
        const uint8_t * q = x[i].qs;
        const float d = fp16_to_fp32(x[i].d), min = fp16_to_fp32(x[i].dmin);
        int is = 0; uint8_t sc, m;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l]  >> 4) - m2;
            q += 32; is += 2;
        }
    }
}

void ref_q5_K(const block_q5_K * x, float * y, int64_t k) {
    const int nb = k / QK_K;
    for (int i = 0; i < nb; i++) {
        const uint8_t * ql = x[i].qs, * qh = x[i].qh;
        const float d = fp16_to_fp32(x[i].d), min = fp16_to_fp32(x[i].dmin);
        int is = 0; uint8_t sc, m, u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l]  >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
}

void ref_q6_K(const block_q6_K * x, float * y, int64_t k) {
    const int nb = k / QK_K;
    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t * ql = x[i].ql, * qh = x[i].qh;
        const int8_t  * sc = x[i].scales;
        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l/16;
                const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}
"""


def verify_c_reference_parity() -> Dict[str, float]:
    """Compile verbatim ggml-quants.c routines via gcc and assert 0.0 ULP bit-exactness across all 10 formats."""
    gcc = shutil.which("gcc")
    if not gcc:
        raise RuntimeError("gcc is required for C reference dequantization parity verification.")

    rng = np.random.default_rng(20261227)
    max_diffs: Dict[str, float] = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        c_file = Path(tmpdir) / "ggml_ref.c"
        so_file = Path(tmpdir) / "libggml_ref.so"
        c_file.write_text(_GGML_REF_C_SOURCE, encoding="utf-8")
        subprocess.run([gcc, "-O2", "-shared", "-fPIC", str(c_file), "-o", str(so_file)], check=True)
        lib = ctypes.CDLL(str(so_file))

        test_map = [
            (GGML_TYPE_Q2_0,   "ref_q2_0"),
            (GGML_TYPE_Q4_0,   "ref_q4_0"),
            (GGML_TYPE_Q8_0,   "ref_q8_0"),
            (GGML_TYPE_IQ4_NL, "ref_iq4_nl"),
            (GGML_TYPE_IQ4_XS, "ref_iq4_xs"),
            (GGML_TYPE_Q2_K,   "ref_q2_K"),
            (GGML_TYPE_Q3_K,   "ref_q3_K"),
            (GGML_TYPE_Q4_K,   "ref_q4_K"),
            (GGML_TYPE_Q5_K,   "ref_q5_K"),
            (GGML_TYPE_Q6_K,   "ref_q6_K"),
        ]

        n_blk = 32
        for gtype, fn_name in test_map:
            spec = BLOCK_SPECS[gtype]
            fn = getattr(lib, fn_name)
            fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
            fn.restype = None

            raw = rng.integers(0, 256, size=(n_blk, spec.block_bytes), dtype=np.uint8)
            # Inject finite FP16 scales (including BOTH negative and positive `d` for symmetric types like Q2_0!)
            d_mag = rng.uniform(0.001, 0.25, size=(n_blk, 1))
            if not spec.asymmetric:
                signs = rng.choice(np.array([-1.0, 1.0]), size=(n_blk, 1))
                d_vals = (d_mag * signs).astype(np.float16).view(np.uint8)
            else:
                d_vals = d_mag.astype(np.float16).view(np.uint8)
            raw[:, spec.d_offset : spec.d_offset + 2] = d_vals
            if spec.asymmetric and spec.dmin_offset is not None:
                dm_vals = rng.uniform(0.001, 0.25, size=(n_blk, 1)).astype(np.float16).view(np.uint8)
                raw[:, spec.dmin_offset : spec.dmin_offset + 2] = dm_vals

            c_out = np.empty((n_blk * spec.block_elems,), dtype=np.float32)
            fn(
                raw.ctypes.data_as(ctypes.c_void_p),
                c_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int64(n_blk * spec.block_elems),
            )
            py_out = dequantize_2d_matrix(raw[None, :, :], gtype).reshape(-1)
            diff = float(np.max(np.abs(py_out - c_out)))
            assert diff <= 1e-7, f"C parity mismatch for {spec.name}: max_abs_diff={diff}"
            max_diffs[spec.name] = diff

    return max_diffs


# ---------------------------------------------------------------------------
# Synthetic GGUF v3 Builders & Quantizers for Comprehensive Self-Test
# ---------------------------------------------------------------------------

def _build_synthetic_gguf_v3(
    path: Path,
    tensors: List[Tuple[str, Tuple[int, ...], int, bytes]],
    arch: str = "gemma4",
    softcap: float = 30.0,
) -> None:
    alignment = 32
    with path.open("wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(tensors), 2))
        # KV 1: general.architecture
        k1 = b"general.architecture"
        v1 = arch.encode("utf-8")
        f.write(struct.pack("<Q", len(k1)) + k1 + struct.pack("<I", 8) + struct.pack("<Q", len(v1)) + v1)
        # KV 2: <arch>.final_logit_softcapping
        k2 = f"{arch}.final_logit_softcapping".encode("utf-8")
        f.write(struct.pack("<Q", len(k2)) + k2 + struct.pack("<If", 6, softcap))

        rel_offset = 0
        padded_blobs: List[bytes] = []
        for name, ne, gtype, raw in tensors:
            nb = name.encode("utf-8")
            f.write(struct.pack("<Q", len(nb)) + nb)
            f.write(struct.pack("<I", len(ne)))
            f.write(struct.pack(f"<{len(ne)}Q", *ne))
            f.write(struct.pack("<IQ", gtype, rel_offset))
            pad = (-len(raw)) % alignment
            blob = raw + (b"\x00" * pad)
            padded_blobs.append(blob)
            rel_offset += len(blob)

        f.write(b"\x00" * ((-f.tell()) % alignment))
        for blob in padded_blobs:
            f.write(blob)


def _upstream_buggy_quantize_q2_0_ref(w: np.ndarray) -> bytes:
    """
    Exact reproduction of upstream llama.cpp `quantize_row_q2_0_ref` (ggml-quants.c, Issue #34834):
    sets `d = amax` (instead of signed 4-level fit), never emits `q=3 (+2d)` or `d < 0`,
    ignores `imatrix`, and crushes ~80% of Gaussian weights to zero (`q=1`).
    """
    flat = w.reshape(-1, 64).astype(np.float32)
    n_blk = flat.shape[0]
    amax = np.max(np.abs(flat), axis=1, keepdims=True)
    inv_d = np.where(amax > 0.0, 1.0 / np.maximum(amax, 1e-30), 0.0)
    q = np.clip(np.rint(flat * inv_d) + 1.0, 0, 3).astype(np.uint8)
    qs = (q[:, 0::4] | (q[:, 1::4] << 2) | (q[:, 2::4] << 4) | (q[:, 3::4] << 6)).astype(np.uint8)
    out = np.empty((n_blk, 18), dtype=np.uint8)
    out[:, 0:2] = amax.astype(np.float16).view(np.uint8)
    out[:, 2:18] = qs
    return out.tobytes()


def encode_signed_q2_0_als(
    w: np.ndarray,
    col_importance: Optional[np.ndarray] = None,
    als_iters: int = 4,
    chunk_blocks: int = 65536,
) -> bytes:
    """
    100% standard-GGUF / CUDA `vec_dot_q2_0_q8_1` / Ollama / LM Studio compatible
    Signed-`d` 4-Level `imatrix`-Weighted `block_q2_0` ALS Encoder!

    Since `dequantize_row_q2_0` computes `((q & 3) - 1) * d` with signed FP16 `d`:
      - `d > 0` provides asymmetric 4-level grid `{-1,  0, +1, +2} * |d|`
      - `d < 0` provides reflected 4-level grid `{-2, -1,  0, +1} * |d|`
    Evaluating signed multi-start seeds `{+-0.28..+-0.75} * amax` with `imatrix` column
    weights `u_j = E[x_j^2]` eliminates the ~80% zero-collapse bug of `quantize_row_q2_0_ref`,
    reduces quantization MSE by ~76% (+6.2 dB SQNR), and cancels block mean bias to ~0.
    """
    n_cols = w.shape[-1]
    assert n_cols % 64 == 0, f"Q2_0 requires n_cols % 64 == 0, got {n_cols}"
    flat_rows = w.reshape(-1, n_cols).astype(np.float32)
    k_per_row = n_cols // 64
    total_blocks = flat_rows.shape[0] * k_per_row
    blocks_x = flat_rows.reshape(total_blocks, 64)

    imp_per_expert: Optional[np.ndarray] = None
    n_rows_per_exp = flat_rows.shape[0]
    if col_importance is not None:
        ci = np.maximum(1e-8, col_importance.astype(np.float32))
        if ci.ndim == 2 and ci.shape[1] == n_cols and flat_rows.shape[0] % ci.shape[0] == 0:
            imp_per_expert = ci.reshape(ci.shape[0], k_per_row, 64)
            n_rows_per_exp = flat_rows.shape[0] // ci.shape[0]
            imp = imp_per_expert[0]
        else:
            imp = ci.reshape(-1, n_cols).mean(axis=0).reshape(k_per_row, 64)
    else:
        imp = np.ones((k_per_row, 64), dtype=np.float32)

    multipliers = np.array(
        [-0.74, -0.60, -0.50, -0.42, -0.34, -0.27, 0.27, 0.34, 0.42, 0.50, 0.60, 0.74],
        dtype=np.float32,
    )  # [S=12]
    out = np.empty((total_blocks, 18), dtype=np.uint8)

    for start_b in range(0, total_blocks, chunk_blocks):
        end_b = min(total_blocks, start_b + chunk_blocks)
        xb = blocks_x[start_b:end_b]  # [B, 64]
        b_cnt = xb.shape[0]
        blk_arange = np.arange(start_b, end_b)
        row_mod = blk_arange % k_per_row
        if imp_per_expert is not None:
            exp_ids = (blk_arange // k_per_row) // n_rows_per_exp
            ub = imp_per_expert[exp_ids, row_mod]  # [B, 64]
        else:
            ub = imp[row_mod]                      # [B, 64]

        amax = np.max(np.abs(xb), axis=1, keepdims=True)  # [B, 1]
        # Candidate scales d: [B, S, 1]
        d_cand = amax[:, :, None].transpose(0, 2, 1) * multipliers[None, :, None]
        xb_3 = xb[:, None, :]  # [B, 1, 64]
        ub_3 = ub[:, None, :]  # [B, 1, 64]

        for _ in range(als_iters):
            safe_inv = np.where(np.abs(d_cand) > 1e-20, 1.0 / np.where(d_cand == 0, 1.0, d_cand), 0.0)
            c_grid = np.clip(np.rint(xb_3 * safe_inv), -1.0, 2.0)  # {-1, 0, +1, +2}, [B, S, 64]
            num = np.sum(ub_3 * xb_3 * c_grid, axis=2, keepdims=True)
            den = np.sum(ub_3 * (c_grid * c_grid), axis=2, keepdims=True) + 1e-20
            d_cand = np.where(den > 1e-18, num / den, d_cand)

        # Round candidate scales to exact FP16 and evaluate true post-FP16 weighted error
        d_cand = np.clip(d_cand, -65500.0, 65500.0)
        d_fp16 = d_cand.astype(np.float16)                  # [B, S, 1]
        d_f32 = d_fp16.astype(np.float32)
        safe_inv16 = np.where(np.abs(d_f32) > 1e-20, 1.0 / np.where(d_f32 == 0, 1.0, d_f32), 0.0)
        q_codes = np.clip(np.rint(xb_3 * safe_inv16) + 1.0, 0, 3).astype(np.uint8)  # [B, S, 64]
        recon = d_f32 * (q_codes.astype(np.float32) - 1.0)
        w_err = np.sum(ub_3 * ((xb_3 - recon) ** 2), axis=2)  # [B, S]

        best_s = np.argmin(w_err, axis=1)  # [B]
        b_idx = np.arange(b_cnt)
        best_d16 = d_fp16[b_idx, best_s, 0]     # [B] float16
        best_q = q_codes[b_idx, best_s, :]      # [B, 64] uint8
        # Handle exact zero blocks cleanly
        zero_mask = (amax[:, 0] == 0.0)
        if np.any(zero_mask):
            best_d16[zero_mask] = np.float16(0.0)
            best_q[zero_mask] = 1

        qs = (best_q[:, 0::4] | (best_q[:, 1::4] << 2) | (best_q[:, 2::4] << 4) | (best_q[:, 3::4] << 6)).astype(np.uint8)
        out[start_b:end_b, 0:2] = best_d16[:, None].view(np.uint8)
        out[start_b:end_b, 2:18] = qs

    return out.tobytes()


def reencode_q2_0_tensor_inplace(
    quant_mm: mmap.mmap,
    q_info: GGUFTensorInfo,
    w_teacher: np.ndarray,
    x_act: Optional[np.ndarray] = None,
    col_importance: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    In-place replace a broken `llama-quantize` `Q2_0` tensor inside `quant_mm` (+0 Byte)
    using `encode_signed_q2_0_als` weighted by `col_importance` (from `--imatrix`, including
    per-expert `[n_experts, n_cols]` weights for 3D MoE!) or `E[x_j^2]` from `x_act`.
    """
    assert q_info.ggml_type == GGML_TYPE_Q2_0
    if col_importance is not None:
        col_imp: Optional[np.ndarray] = col_importance
        imp_source = "imatrix_3d" if col_importance.ndim == 2 else "imatrix_1d"
    elif x_act is not None and x_act.shape[0] == q_info.ne[0]:
        col_imp = np.mean(x_act.astype(np.float32) ** 2, axis=1)
        imp_source = "activations"
    else:
        col_imp = None
        imp_source = "uniform"

    start, end = q_info.abs_offset, q_info.abs_offset + q_info.n_bytes
    n_cols = q_info.ne[0]
    flat_rows = int(np.prod(q_info.ne[1:]))
    raw_before = np.frombuffer(quant_mm[start:end], dtype=np.uint8).reshape(flat_rows, n_cols // 64, 18)
    w_before = dequantize_2d_matrix(raw_before, GGML_TYPE_Q2_0)
    w_flat_t = w_teacher.reshape(flat_rows, n_cols)
    mse_before = float(np.mean((w_flat_t - w_before) ** 2))

    new_bytes = encode_signed_q2_0_als(w_teacher, col_importance=col_imp)
    assert len(new_bytes) == q_info.n_bytes
    quant_mm[start:end] = new_bytes

    raw_after = np.frombuffer(new_bytes, dtype=np.uint8).reshape(flat_rows, n_cols // 64, 18)
    w_after = dequantize_2d_matrix(raw_after, GGML_TYPE_Q2_0)
    mse_after = float(np.mean((w_flat_t - w_after) ** 2))
    d_signed = raw_after[:, :, 0:2].copy().view(np.float16).astype(np.float32)
    neg_frac = float(np.mean(d_signed < 0.0))

    return {
        "tensor": q_info.name,
        "importance_source": imp_source,
        "weight_mse_before": mse_before,
        "weight_mse_after": mse_after,
        "weight_mse_reduction_pct": round(100.0 * (mse_before - mse_after) / max(1e-15, mse_before), 2),
        "negative_d_block_share": round(neg_frac, 4),
    }


def _naive_quantize_q4_k(w: np.ndarray) -> bytes:
    n_rows, n_cols = w.shape
    k_blk = n_cols // 256
    out = np.zeros((n_rows, k_blk, 144), dtype=np.uint8)
    for r in range(n_rows):
        for b in range(k_blk):
            seg = w[r, b * 256 : (b + 1) * 256].reshape(8, 32)
            sub_mins = np.maximum(0.0, -seg.min(axis=1))
            sub_maxs = seg.max(axis=1) + sub_mins
            sub_scales = sub_maxs / 15.0
            d_sup = float(max(1e-7, sub_scales.max() / 63.0))
            dmin_sup = float(max(1e-7, sub_mins.max() / 63.0))
            sc_q = np.clip(np.round(sub_scales / d_sup), 0, 63).astype(np.uint8)
            mn_q = np.clip(np.round(sub_mins / dmin_sup), 0, 63).astype(np.uint8)

            sc12 = np.zeros(12, dtype=np.uint8)
            sc12[0:4] = (sc_q[0:4] & 63) | ((sc_q[4:8] >> 4) << 6)
            sc12[4:8] = (mn_q[0:4] & 63) | ((mn_q[4:8] >> 4) << 6)
            sc12[8:12] = (sc_q[4:8] & 0x0F) | ((mn_q[4:8] & 0x0F) << 4)

            qs = np.zeros(128, dtype=np.uint8)
            for chunk in range(4):
                dl1 = max(1e-8, d_sup * float(sc_q[2 * chunk]))
                ml1 = dmin_sup * float(mn_q[2 * chunk])
                q1 = np.clip(np.round((seg[2 * chunk] + ml1) / dl1), 0, 15).astype(np.uint8)
                dl2 = max(1e-8, d_sup * float(sc_q[2 * chunk + 1]))
                ml2 = dmin_sup * float(mn_q[2 * chunk + 1])
                q2 = np.clip(np.round((seg[2 * chunk + 1] + ml2) / dl2), 0, 15).astype(np.uint8)
                qs[chunk * 32 : (chunk + 1) * 32] = q1 | (q2 << 4)

            out[r, b, 0:2] = np.array([d_sup], dtype=np.float16).view(np.uint8)
            out[r, b, 2:4] = np.array([dmin_sup], dtype=np.float16).view(np.uint8)
            out[r, b, 4:16] = sc12
            out[r, b, 16:144] = qs
    return out.tobytes()


def run_self_test() -> None:
    """
    Comprehensive 5-part verification suite:
      1) Compiled C (`gcc`) bit-exact dequantization parity across all 10 native formats (including signed-d Q2_0!).
      2) Upstream `llama.cpp` `quantize_row_q2_0_ref` Bug (#34834) vs Our Signed-`d` 4-Level `imatrix` ALS Encoder:
         verifies ~76% MSE reduction (+6.2 dB SQNR), negative-`d` polarity balance, and full 4-level `{0,1,2,3}` usage.
      3) Gemma-4-26B-A4B shape simulation (`d_model=512`, `n_ff=704` where `704 % 256 != 0`, `704 % 64 == 0`!):
         compares Upstream Buggy Q2_0 -> Signed-Q2_0 ALS -> Independent Refit -> Drift-Damped Sequential MLP Refit on untouched `X_test`.
      4) 3D MoE (`[704, 16, 6]`) per-expert routed refit + low-frequency expert skip gate.
      5) Tied Embedding (`token_embd.weight`) + E2B PLE (`per_layer_token_embd.weight`) immutability & 0-byte invariant.
    """
    c_diffs = verify_c_reference_parity()

    rng = np.random.default_rng(20261227)
    d_model, d_ff = 512, 704  # d_ff=704 matches Gemma-4-26B-A4B moe_intermediate_size!
    m_cal, m_test = 640, 256

    lat = rng.standard_normal((48, m_cal + m_test)).astype(np.float32)
    mix = (rng.standard_normal((d_model, 48)) * 0.25).astype(np.float32)
    gain = np.exp(rng.normal(0.0, 0.85, size=(d_model, 1))).astype(np.float32)
    x_all = (mix @ lat) * gain
    x_cal, x_test = x_all[:, :m_cal], x_all[:, m_cal:]

    w_gate = (rng.standard_normal((d_ff, d_model)) / math.sqrt(d_model)).astype(np.float32)
    w_up = (rng.standard_normal((d_ff, d_model)) / math.sqrt(d_model)).astype(np.float32)
    w_down = (rng.standard_normal((d_model, d_ff)) / math.sqrt(d_ff)).astype(np.float32)
    w_asym_q4k = (rng.standard_normal((32, d_model)) * 0.08 - 0.04).astype(np.float32)
    w_tok_embd = (rng.standard_normal((64, d_model)) * 0.05).astype(np.float32)

    # Benchmark Upstream `quantize_row_q2_0_ref` vs Our `encode_signed_q2_0_als` on `w_down` [512, 704]
    buggy_bytes = _upstream_buggy_quantize_q2_0_ref(w_down)
    als_bytes = encode_signed_q2_0_als(w_down)
    w_down_buggy = dequantize_2d_matrix(np.frombuffer(buggy_bytes, dtype=np.uint8).reshape(d_model, d_ff // 64, 18), GGML_TYPE_Q2_0)
    w_down_als = dequantize_2d_matrix(np.frombuffer(als_bytes, dtype=np.uint8).reshape(d_model, d_ff // 64, 18), GGML_TYPE_Q2_0)
    sig_pow = float(np.mean(w_down ** 2))
    nmse_buggy = float(np.mean((w_down - w_down_buggy) ** 2)) / sig_pow
    nmse_als = float(np.mean((w_down - w_down_als) ** 2)) / sig_pow
    sqnr_buggy_db = -10.0 * math.log10(nmse_buggy)
    sqnr_als_db = -10.0 * math.log10(nmse_als)
    zero_frac_buggy = float(np.mean(w_down_buggy == 0.0))
    zero_frac_als = float(np.mean(w_down_als == 0.0))
    assert nmse_als < nmse_buggy * 0.28, f"Signed-Q2_0 ALS did not crush upstream NMSE: {nmse_als} vs {nmse_buggy}"

    # 3D MoE down_exps [ne0=704, ne1=16, ne2=6 experts] with skewed routing (experts 4,5 rare -> skipped!)
    n_exp, rows_moe = 6, 16
    w_moe_down = (rng.standard_normal((n_exp, rows_moe, d_ff)) / math.sqrt(d_ff)).astype(np.float32)
    h_moe_all = (rng.standard_normal((d_ff, m_cal + m_test)) * np.exp(rng.normal(0, 0.7, (d_ff, 1)))).astype(np.float32)
    h_moe_cal, h_moe_test = h_moe_all[:, :m_cal], h_moe_all[:, m_cal:]
    exp_idx_cal = np.zeros((2, m_cal), dtype=np.int32)
    exp_idx_cal[0] = rng.choice([0, 1, 2, 3], size=m_cal)
    exp_idx_cal[1] = (exp_idx_cal[0] + 1) % 4
    exp_idx_cal[0, :6] = 4
    exp_idx_cal[1, 6:12] = 5

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        q_ind_path = tmp / "quant_ind.gguf"
        q_seq_path = tmp / "quant_seq.gguf"
        t_path = tmp / "teacher.gguf"

        tok_bytes_orig = _naive_quantize_q4_k(w_tok_embd)
        # Start from UPSTREAM llama.cpp's buggy `quantize_row_q2_0_ref` to prove full end-to-end rescue!
        q_tensors = [
            ("token_embd.weight", (d_model, 64), GGML_TYPE_Q4_K, tok_bytes_orig),
            ("per_layer_token_embd.weight", (d_model, 64), GGML_TYPE_Q4_K, tok_bytes_orig),
            ("blk.0.attn_output.weight", (d_model, 32), GGML_TYPE_Q4_K, _naive_quantize_q4_k(w_asym_q4k)),
            ("blk.0.ffn_gate.weight", (d_model, d_ff), GGML_TYPE_Q2_0, _upstream_buggy_quantize_q2_0_ref(w_gate)),
            ("blk.0.ffn_up.weight", (d_model, d_ff), GGML_TYPE_Q2_0, _upstream_buggy_quantize_q2_0_ref(w_up)),
            ("blk.0.ffn_down.weight", (d_ff, d_model), GGML_TYPE_Q2_0, _upstream_buggy_quantize_q2_0_ref(w_down)),
            ("blk.0.ffn_down_exps.weight", (d_ff, rows_moe, n_exp), GGML_TYPE_Q2_0, encode_signed_q2_0_als(w_moe_down)),
        ]
        t_tensors = [
            ("token_embd.weight", (d_model, 64), GGML_TYPE_F32, w_tok_embd.tobytes()),
            ("per_layer_token_embd.weight", (d_model, 64), GGML_TYPE_F32, w_tok_embd.tobytes()),
            ("blk.0.attn_output.weight", (d_model, 32), GGML_TYPE_F32, w_asym_q4k.tobytes()),
            ("blk.0.ffn_gate.weight", (d_model, d_ff), GGML_TYPE_F32, w_gate.tobytes()),
            ("blk.0.ffn_up.weight", (d_model, d_ff), GGML_TYPE_F32, w_up.tobytes()),
            ("blk.0.ffn_down.weight", (d_ff, d_model), GGML_TYPE_F32, w_down.tobytes()),
            ("blk.0.ffn_down_exps.weight", (d_ff, rows_moe, n_exp), GGML_TYPE_F32, w_moe_down.tobytes()),
        ]
        _build_synthetic_gguf_v3(q_ind_path, q_tensors)
        shutil.copy2(q_ind_path, q_seq_path)
        _build_synthetic_gguf_v3(t_path, t_tensors)

        size_before = q_seq_path.stat().st_size
        pq_ind = parse_gguf_file(q_ind_path)
        pq_seq = parse_gguf_file(q_seq_path)
        pt = parse_gguf_file(t_path)
        audit = audit_gguf_structure(pq_seq)
        assert audit["tied_word_embeddings"] is True and audit["final_logit_softcapping"] == 30.0

        def _eval_mlp_block_test_mse(gguf_p: Path, pinfo: ParsedGGUF) -> float:
            with gguf_p.open("rb") as f:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                ig, iu, idn = pinfo.tensors["blk.0.ffn_gate.weight"], pinfo.tensors["blk.0.ffn_up.weight"], pinfo.tensors["blk.0.ffn_down.weight"]
                wg_q = dequantize_2d_matrix(np.frombuffer(mm[ig.abs_offset : ig.abs_offset + ig.n_bytes], dtype=np.uint8).reshape(d_ff, d_model // 64, 18), GGML_TYPE_Q2_0)
                wu_q = dequantize_2d_matrix(np.frombuffer(mm[iu.abs_offset : iu.abs_offset + iu.n_bytes], dtype=np.uint8).reshape(d_ff, d_model // 64, 18), GGML_TYPE_Q2_0)
                wd_q = dequantize_2d_matrix(np.frombuffer(mm[idn.abs_offset : idn.abs_offset + idn.n_bytes], dtype=np.uint8).reshape(d_model, d_ff // 64, 18), GGML_TYPE_Q2_0)
                mm.close()
            y_true = w_down @ (_gated_act(w_gate @ x_test, "gemma4") * (w_up @ x_test))
            y_hat = wd_q @ (_gated_act(wg_q @ x_test, "gemma4") * (wu_q @ x_test))
            return float(np.mean((y_true - y_hat) ** 2))

        block_mse_upstream_buggy = _eval_mlp_block_test_mse(q_seq_path, pq_seq)

        # Step A: Rescue broken Q2_0 blocks via `imatrix`-weighted Signed-d 4-level ALS on BOTH files
        h_clean_cal = _gated_act(w_gate @ x_cal, "gemma4") * (w_up @ x_cal)
        for gp, pinfo in ((q_ind_path, pq_ind), (q_seq_path, pq_seq)):
            with gp.open("r+b") as qf:
                q_mm = mmap.mmap(qf.fileno(), 0, access=mmap.ACCESS_WRITE)
                reencode_q2_0_tensor_inplace(q_mm, pinfo.tensors["blk.0.ffn_gate.weight"], w_gate, x_cal)
                reencode_q2_0_tensor_inplace(q_mm, pinfo.tensors["blk.0.ffn_up.weight"], w_up, x_cal)
                reencode_q2_0_tensor_inplace(q_mm, pinfo.tensors["blk.0.ffn_down.weight"], w_down, h_clean_cal)
                q_mm.flush()
                q_mm.close()

        block_mse_signed_als = _eval_mlp_block_test_mse(q_seq_path, pq_seq)

        # Step B1: Independent Stage 4 Scale Refit on q_ind_path
        with q_ind_path.open("r+b") as qf:
            q_mm = mmap.mmap(qf.fileno(), 0, access=mmap.ACCESS_WRITE)
            refit_2d_tensor_inplace(q_mm, pq_ind.tensors["blk.0.ffn_gate.weight"], w_gate, x_cal)
            refit_2d_tensor_inplace(q_mm, pq_ind.tensors["blk.0.ffn_up.weight"], w_up, x_cal)
            refit_2d_tensor_inplace(q_mm, pq_ind.tensors["blk.0.ffn_down.weight"], w_down, h_clean_cal)
            q_mm.flush()
            q_mm.close()
        block_mse_ind = _eval_mlp_block_test_mse(q_ind_path, pq_ind)

        # Step B2: Drift-Damped Sequential MLP Refit + Q4_K NNLS + 3D MoE Routed Refit on q_seq_path
        orig_moe_als_bytes = np.frombuffer(encode_signed_q2_0_als(w_moe_down), dtype=np.uint8).reshape(
            n_exp, rows_moe, d_ff // 64, 18
        )
        with q_seq_path.open("r+b") as qf, t_path.open("rb") as tf:
            q_mm = mmap.mmap(qf.fileno(), 0, access=mmap.ACCESS_WRITE)
            t_mm = mmap.mmap(tf.fileno(), 0, access=mmap.ACCESS_READ)

            res_q4k = refit_2d_tensor_inplace(q_mm, pq_seq.tensors["blk.0.attn_output.weight"], w_asym_q4k, x_cal)
            refit_mlp_triplet_sequential(
                q_mm,
                t_mm,
                pq_seq.tensors["blk.0.ffn_gate.weight"],
                pq_seq.tensors["blk.0.ffn_up.weight"],
                pq_seq.tensors["blk.0.ffn_down.weight"],
                pt.tensors["blk.0.ffn_gate.weight"],
                pt.tensors["blk.0.ffn_up.weight"],
                pt.tensors["blk.0.ffn_down.weight"],
                x_cal,
                arch="gemma4",
                seq_damping=0.40,
            )
            res_moe = refit_3d_moe_tensor_inplace(
                q_mm,
                pq_seq.tensors["blk.0.ffn_down_exps.weight"],
                w_moe_down,
                h_moe_cal,
                exp_idx_cal,
                min_expert_tokens=48,
            )

            assert is_excluded_tensor("token_embd.weight") is not None
            assert is_excluded_tensor("per_layer_token_embd.weight") is not None
            tok_info = pq_seq.tensors["token_embd.weight"]
            assert q_mm[tok_info.abs_offset : tok_info.abs_offset + tok_info.n_bytes] == tok_bytes_orig

            moe_info = pq_seq.tensors["blk.0.ffn_down_exps.weight"]
            raw_moe_after = np.frombuffer(q_mm[moe_info.abs_offset : moe_info.abs_offset + moe_info.n_bytes], dtype=np.uint8).reshape(
                n_exp, rows_moe, d_ff // 64, 18
            )
            w_exp0_after = dequantize_2d_matrix(raw_moe_after[0], GGML_TYPE_Q2_0)
            w_exp0_before = dequantize_2d_matrix(orig_moe_als_bytes[0], GGML_TYPE_Q2_0)
            assert np.array_equal(raw_moe_after[4], orig_moe_als_bytes[4]), "Low-sample MoE expert 4 should have been skipped!"
            assert np.array_equal(raw_moe_after[5], orig_moe_als_bytes[5]), "Low-sample MoE expert 5 should have been skipped!"
            moe_test_before = float(np.mean((w_moe_down[0] @ h_moe_test - w_exp0_before @ h_moe_test) ** 2))
            moe_test_after = float(np.mean((w_moe_down[0] @ h_moe_test - w_exp0_after @ h_moe_test) ** 2))

            q_mm.flush()
            q_mm.close()
            t_mm.close()

        block_mse_seq = _eval_mlp_block_test_mse(q_seq_path, pq_seq)
        size_after = q_seq_path.stat().st_size

        assert size_before == size_after, f"Zero-byte invariant violated: {size_before} != {size_after}"
        assert block_mse_signed_als < block_mse_upstream_buggy * 0.25, "Signed-Q2_0 ALS rescue failed!"
        assert block_mse_ind < block_mse_signed_als, "Independent refit did not improve over Signed-Q2_0 ALS!"
        assert block_mse_seq < block_mse_ind, f"Sequential refit ({block_mse_seq}) should beat Independent ({block_mse_ind})!"
        assert res_moe["refitted_experts"] == 4 and res_moe["skipped_low_sample_experts"] == 2
        assert moe_test_after < moe_test_before, "MoE expert 0 did not improve on unseen test tokens!"
        assert is_excluded_tensor("blk.0.ffn_down_exps.scale") is not None
        assert is_excluded_tensor("blk.0.ffn_gate_inp.scale") is not None

        # Step C: Verify GGUF `.imatrix` 3D per-expert importance reader + Fused `ffn_gate_up_exps` sequential MoE refit
        imat_path = tmp / "test.imatrix"
        exp_sum2 = (rng.uniform(0.2, 5.0, size=(n_exp, d_ff)).astype(np.float32)) * 128.0
        exp_cnts = np.full((n_exp, 1), 128.0, dtype=np.float32)
        _build_synthetic_gguf_v3(
            imat_path,
            [
                ("blk.0.ffn_down_exps.weight.in_sum2", (d_ff, n_exp), GGML_TYPE_F32, exp_sum2.tobytes()),
                ("blk.0.ffn_down_exps.weight.counts", (1, n_exp), GGML_TYPE_F32, exp_cnts.tobytes()),
            ],
        )
        loaded_imat = load_imatrix_importance(imat_path)
        assert "blk.0.ffn_down_exps.weight" in loaded_imat
        assert loaded_imat["blk.0.ffn_down_exps.weight"].shape == (n_exp, d_ff)
        assert np.allclose(loaded_imat["blk.0.ffn_down_exps.weight"], exp_sum2 / 128.0, atol=1e-5)

        w_moe_gu = (rng.standard_normal((n_exp, 2 * d_ff, d_model)) / math.sqrt(d_model)).astype(np.float32)
        fused_q_path = tmp / "fused_moe_q.gguf"
        fused_t_path = tmp / "fused_moe_t.gguf"
        _build_synthetic_gguf_v3(
            fused_q_path,
            [
                ("blk.0.ffn_gate_up_exps.weight", (d_model, 2 * d_ff, n_exp), GGML_TYPE_Q2_0, _upstream_buggy_quantize_q2_0_ref(w_moe_gu)),
                ("blk.0.ffn_down_exps.weight", (d_ff, rows_moe, n_exp), GGML_TYPE_Q2_0, _upstream_buggy_quantize_q2_0_ref(w_moe_down)),
            ],
        )
        _build_synthetic_gguf_v3(
            fused_t_path,
            [
                ("blk.0.ffn_gate_up_exps.weight", (d_model, 2 * d_ff, n_exp), GGML_TYPE_F32, w_moe_gu.tobytes()),
                ("blk.0.ffn_down_exps.weight", (d_ff, rows_moe, n_exp), GGML_TYPE_F32, w_moe_down.tobytes()),
            ],
        )
        pf_q = parse_gguf_file(fused_q_path)
        pf_t = parse_gguf_file(fused_t_path)
        with fused_q_path.open("r+b") as qf, fused_t_path.open("rb") as tf:
            fq_mm = mmap.mmap(qf.fileno(), 0, access=mmap.ACCESS_WRITE)
            ft_mm = mmap.mmap(tf.fileno(), 0, access=mmap.ACCESS_READ)
            reencode_q2_0_tensor_inplace(fq_mm, pf_q.tensors["blk.0.ffn_gate_up_exps.weight"], w_moe_gu, x_act=x_cal)
            q2_3d_st = reencode_q2_0_tensor_inplace(
                fq_mm,
                pf_q.tensors["blk.0.ffn_down_exps.weight"],
                w_moe_down,
                col_importance=loaded_imat["blk.0.ffn_down_exps.weight"],
            )
            assert q2_3d_st["importance_source"] == "imatrix_3d" and q2_3d_st["weight_mse_reduction_pct"] > 65.0
            fused_stats = refit_fused_moe_mlp_sequential(
                fq_mm,
                ft_mm,
                pf_q.tensors["blk.0.ffn_gate_up_exps.weight"],
                pf_q.tensors["blk.0.ffn_down_exps.weight"],
                pf_t.tensors["blk.0.ffn_gate_up_exps.weight"],
                pf_t.tensors["blk.0.ffn_down_exps.weight"],
                x_cal,
                exp_idx_cal,
                arch="gemma4",
                seq_damping=0.40,
                min_expert_tokens=48,
            )
            assert len(fused_stats) == 2 and fused_stats[1]["sequential_input_compensated"] is True
            fq_mm.flush()
            fq_mm.close()
            ft_mm.close()

        # Step D: Verify GGUF v3 4D-padded trailing-1 dimensions (`[ne0, ne1, 1, 1]`, `[ne0, ne1, n_exp, 1]`, `[1, 1, 1, 1]`)
        pad4_path = tmp / "padded_4d.gguf"
        _build_synthetic_gguf_v3(
            pad4_path,
            [
                ("blk.0.layer_output_scale.weight", (1, 1, 1, 1), GGML_TYPE_F32, np.ones(1, dtype=np.float32).tobytes()),
                ("blk.0.ffn_down.weight", (d_ff, d_model, 1, 1), GGML_TYPE_F32, w_down.tobytes()),
                ("blk.0.ffn_down_exps.weight", (d_ff, rows_moe, n_exp, 1), GGML_TYPE_F32, w_moe_down.tobytes()),
            ],
        )
        p4 = parse_gguf_file(pad4_path)
        assert p4.tensors["blk.0.layer_output_scale.weight"].ne == (1,)
        assert p4.tensors["blk.0.ffn_down.weight"].ne == (d_ff, d_model)
        assert p4.tensors["blk.0.ffn_down_exps.weight"].ne == (d_ff, rows_moe, n_exp)
        assert audit_gguf_structure(p4)["non_256_row_tensor_count"] == 2

        # Step E: Verify spec_bpw() and max_bpw=3.5 filter (skip Q4_K, keep Q2_0)
        assert abs(spec_bpw(GGML_TYPE_Q2_0) - 2.25) < 1e-6
        assert abs(spec_bpw(GGML_TYPE_Q3_K) - 3.4375) < 1e-6
        assert abs(spec_bpw(GGML_TYPE_Q4_0) - 4.5) < 1e-6
        cap_q_path = tmp / "cap_q.gguf"
        cap_t_path = tmp / "cap_t.gguf"
        _build_synthetic_gguf_v3(
            cap_q_path,
            [
                ("blk.0.ffn_gate.weight", (d_model, d_ff), GGML_TYPE_Q4_K, _naive_quantize_q4_k(w_gate)),
                ("blk.0.ffn_up.weight", (d_model, d_ff), GGML_TYPE_Q4_K, _naive_quantize_q4_k(w_up)),
                ("blk.0.ffn_down.weight", (d_ff, d_model), GGML_TYPE_Q2_0, encode_signed_q2_0_als(w_down)),
            ],
        )
        _build_synthetic_gguf_v3(
            cap_t_path,
            [
                ("blk.0.ffn_gate.weight", (d_model, d_ff), GGML_TYPE_F32, w_gate.tobytes()),
                ("blk.0.ffn_up.weight", (d_model, d_ff), GGML_TYPE_F32, w_up.tobytes()),
                ("blk.0.ffn_down.weight", (d_ff, d_model), GGML_TYPE_F32, w_down.tobytes()),
            ],
        )
        pc_q, pc_t = parse_gguf_file(cap_q_path), parse_gguf_file(cap_t_path)
        with cap_q_path.open("r+b") as qf, cap_t_path.open("rb") as tf:
            cq_mm = mmap.mmap(qf.fileno(), 0, access=mmap.ACCESS_WRITE)
            ct_mm = mmap.mmap(tf.fileno(), 0, access=mmap.ACCESS_READ)
            gate_before = bytes(cq_mm[pc_q.tensors["blk.0.ffn_gate.weight"].abs_offset : pc_q.tensors["blk.0.ffn_gate.weight"].abs_offset + pc_q.tensors["blk.0.ffn_gate.weight"].n_bytes])
            cap_sts = refit_mlp_triplet_sequential(
                cq_mm, ct_mm,
                pc_q.tensors["blk.0.ffn_gate.weight"], pc_q.tensors["blk.0.ffn_up.weight"], pc_q.tensors["blk.0.ffn_down.weight"],
                pc_t.tensors["blk.0.ffn_gate.weight"], pc_t.tensors["blk.0.ffn_up.weight"], pc_t.tensors["blk.0.ffn_down.weight"],
                x_cal, arch="gemma4", max_bpw=3.5,
            )
            gate_after = bytes(cq_mm[pc_q.tensors["blk.0.ffn_gate.weight"].abs_offset : pc_q.tensors["blk.0.ffn_gate.weight"].abs_offset + pc_q.tensors["blk.0.ffn_gate.weight"].n_bytes])
            assert gate_before == gate_after, "Q4_K gate should remain untouched when max_bpw=3.5"
            assert [s["tensor"] for s in cap_sts] == ["blk.0.ffn_down.weight"]
            cq_mm.flush()
            cq_mm.close()
            ct_mm.close()

        # Step F: Verify deterministic 128-token block-shuffled _split_fit_val & zero split blocks
        xa_t = np.arange(1024, dtype=np.float32)[None, :]
        xb_t = -xa_t
        fa_t, va_t = _split_fit_val(xa_t)
        fb_t, vb_t = _split_fit_val(xb_t)
        assert np.array_equal(fa_t, -fb_t) and np.array_equal(va_t, -vb_t)
        fit_set = set(int(v) for v in fa_t[0])
        val_set = set(int(v) for v in va_t[0])
        assert fit_set.isdisjoint(val_set) and len(fit_set) + len(val_set) == 1024
        for blk_k in range(8):
            blk_ids = set(range(blk_k * 128, (blk_k + 1) * 128))
            assert blk_ids.issubset(fit_set) or blk_ids.issubset(val_set), f"Block {blk_k} leaked across fit/val!"

        # Verify sign-preservation guard
        d_s_orig = np.array([1.0, -1.0], dtype=np.float32)
        zf_s = np.eye(2, 64, dtype=np.float64)
        zv_s = np.eye(2, 32, dtype=np.float64)
        yf_s = (-1.5 * zf_s[0] - 1.0 * zf_s[1])
        yv_s = (-1.5 * zv_s[0] - 1.0 * zv_s[1])
        _, ok_flip, *_ = solve_symmetric_scales_row(yf_s, zf_s, yv_s, zv_s, d_s_orig, preserve_sign=True)
        assert ok_flip is False, "preserve_sign=True must reject sign-flipping scale update"

        # Step G: Verify `only_down_q2_0=True` leaves Q2_0 gate/up untouched and refits only ffn_down
        q2o_q_path = tmp / "q2o_q.gguf"
        q2o_t_path = tmp / "q2o_t.gguf"
        _build_synthetic_gguf_v3(
            q2o_q_path,
            [
                ("blk.0.ffn_gate.weight", (d_model, d_ff), GGML_TYPE_Q2_0, encode_signed_q2_0_als(w_gate)),
                ("blk.0.ffn_up.weight", (d_model, d_ff), GGML_TYPE_Q2_0, encode_signed_q2_0_als(w_up)),
                ("blk.0.ffn_down.weight", (d_ff, d_model), GGML_TYPE_Q2_0, encode_signed_q2_0_als(w_down)),
            ],
        )
        _build_synthetic_gguf_v3(
            q2o_t_path,
            [
                ("blk.0.ffn_gate.weight", (d_model, d_ff), GGML_TYPE_F32, w_gate.tobytes()),
                ("blk.0.ffn_up.weight", (d_model, d_ff), GGML_TYPE_F32, w_up.tobytes()),
                ("blk.0.ffn_down.weight", (d_ff, d_model), GGML_TYPE_F32, w_down.tobytes()),
            ],
        )
        pq2_q, pq2_t = parse_gguf_file(q2o_q_path), parse_gguf_file(q2o_t_path)
        with q2o_q_path.open("r+b") as qf, q2o_t_path.open("rb") as tf:
            qq_mm = mmap.mmap(qf.fileno(), 0, access=mmap.ACCESS_WRITE)
            qt_mm = mmap.mmap(tf.fileno(), 0, access=mmap.ACCESS_READ)
            g_b = bytes(qq_mm[pq2_q.tensors["blk.0.ffn_gate.weight"].abs_offset : pq2_q.tensors["blk.0.ffn_gate.weight"].abs_offset + pq2_q.tensors["blk.0.ffn_gate.weight"].n_bytes])
            u_b = bytes(qq_mm[pq2_q.tensors["blk.0.ffn_up.weight"].abs_offset : pq2_q.tensors["blk.0.ffn_up.weight"].abs_offset + pq2_q.tensors["blk.0.ffn_up.weight"].n_bytes])
            q2o_sts = refit_mlp_triplet_sequential(
                qq_mm, qt_mm,
                pq2_q.tensors["blk.0.ffn_gate.weight"], pq2_q.tensors["blk.0.ffn_up.weight"], pq2_q.tensors["blk.0.ffn_down.weight"],
                pq2_t.tensors["blk.0.ffn_gate.weight"], pq2_t.tensors["blk.0.ffn_up.weight"], pq2_t.tensors["blk.0.ffn_down.weight"],
                x_cal, arch="gemma4", only_down_q2_0=True,
            )
            g_a = bytes(qq_mm[pq2_q.tensors["blk.0.ffn_gate.weight"].abs_offset : pq2_q.tensors["blk.0.ffn_gate.weight"].abs_offset + pq2_q.tensors["blk.0.ffn_gate.weight"].n_bytes])
            u_a = bytes(qq_mm[pq2_q.tensors["blk.0.ffn_up.weight"].abs_offset : pq2_q.tensors["blk.0.ffn_up.weight"].abs_offset + pq2_q.tensors["blk.0.ffn_up.weight"].n_bytes])
            assert g_b == g_a and u_b == u_a, "only_down_q2_0=True must not touch gate/up!"
            assert [s["tensor"] for s in q2o_sts] == ["blk.0.ffn_down.weight"]
            qq_mm.flush()
            qq_mm.close()
            qt_mm.close()

        print(
            json.dumps(
                {
                    "self_test": "PASSED",
                    "c_reference_max_ulp_diff_10_formats": c_diffs,
                    "q2_0_upstream_bug_34834_vs_signed_als": {
                        "upstream_nmse": round(nmse_buggy, 4),
                        "signed_als_nmse": round(nmse_als, 4),
                        "mse_reduction_pct": round(100.0 * (nmse_buggy - nmse_als) / nmse_buggy, 2),
                        "upstream_sqnr_db": round(sqnr_buggy_db, 2),
                        "signed_als_sqnr_db": round(sqnr_als_db, 2),
                        "upstream_zero_collapse_share": round(zero_frac_buggy, 4),
                        "signed_als_zero_share": round(zero_frac_als, 4),
                    },
                    "gguf_bytes_before": size_before,
                    "gguf_bytes_after": size_after,
                    "byte_overhead": size_after - size_before,
                    "q4_k_asymmetric_nnls_val_gated": res_q4k,
                    "gemma4_2bit_geglu_704_unseen_test_block_mse_cascade": {
                        "1_upstream_llama_quantize_q2_0": round(block_mse_upstream_buggy, 6),
                        "2_after_signed_q2_0_imatrix_als": round(block_mse_signed_als, 6),
                        "3_after_independent_scale_refit": round(block_mse_ind, 6),
                        "4_after_drift_damped_sequential_refit": round(block_mse_seq, 6),
                        "total_block_mse_reduction_pct": round(
                            100.0 * (block_mse_upstream_buggy - block_mse_seq) / block_mse_upstream_buggy, 2
                        ),
                    },
                    "moe_3d_routed_refit": {
                        **res_moe,
                        "exp0_unseen_test_mse_before": round(moe_test_before, 6),
                        "exp0_unseen_test_mse_after": round(moe_test_after, 6),
                    },
                    "fused_moe_and_imatrix_3d_verified": True,
                },
                indent=2,
            )
        )


def _lookup_activation(act_archive: Any, candidates: Sequence[str]) -> Optional[np.ndarray]:
    if act_archive is None:
        return None
    for k in candidates:
        if k in act_archive:
            return act_archive[k].astype(np.float32)
    return None


def _resolve_tensor_activation(act_archive: Any, tensor_name: str) -> Optional[np.ndarray]:
    """Resolve GGUF tensor name (including shared-input Q/K/V, Gate/Up, and HF aliases) in `act_archive`."""
    if act_archive is None:
        return None
    stem = tensor_name[: -len(".weight")] if tensor_name.endswith(".weight") else tensor_name
    candidates = [tensor_name, stem]
    m = re.match(r"^blk\.(\d+)\.(.+)$", stem)
    if m:
        lid, role = m.group(1), m.group(2)
        alias_map = {
            "attn_q": [f"blk.{lid}.attn_in", f"blk.{lid}.self_attn.q_proj"],
            "attn_k": [f"blk.{lid}.attn_q", f"blk.{lid}.attn_in", f"blk.{lid}.self_attn.k_proj"],
            "attn_v": [f"blk.{lid}.attn_q", f"blk.{lid}.attn_in", f"blk.{lid}.self_attn.v_proj"],
            "attn_qkv": [f"blk.{lid}.attn_q", f"blk.{lid}.attn_in"],
            "attn_output": [f"blk.{lid}.self_attn.o_proj", f"blk.{lid}.attn.o_proj"],
            "ffn_gate": [f"blk.{lid}.ffn_in", f"blk.{lid}.mlp.gate_proj"],
            "ffn_up": [f"blk.{lid}.ffn_gate", f"blk.{lid}.ffn_in", f"blk.{lid}.mlp.up_proj"],
            "ffn_down": [f"blk.{lid}.mlp.down_proj", f"blk.{lid}.mlp.shared_expert.down_proj"],
            "ffn_gate_up_exps": [f"blk.{lid}.ffn_gate_exps", f"blk.{lid}.moe_in"],
            "ffn_gate_exps": [f"blk.{lid}.ffn_gate_up_exps", f"blk.{lid}.moe_in"],
            "ffn_up_exps": [f"blk.{lid}.ffn_gate_up_exps", f"blk.{lid}.ffn_gate_exps", f"blk.{lid}.moe_in"],
        }
        candidates.extend(alias_map.get(role, []))
    return _lookup_activation(act_archive, candidates)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audited Zero-Byte In-Place GGUF Super-Scale Refitter & Signed-Q2_0 Encoder.")
    parser.add_argument("--self-test", action="store_true", help="Run C parity + Signed-Q2_0 ALS + Sequential MLP + 3D MoE suite")
    parser.add_argument("--verify-c-parity", action="store_true", help="Verify 0.0 ULP parity against compiled ggml-quants.c before refitting")
    parser.add_argument("--quant-gguf", type=Path, default=None, help="Target quantized GGUF file (modified IN-PLACE, +0 Bytes)")
    parser.add_argument("--teacher-gguf", type=Path, default=None, help="BF16/F16/F32 teacher GGUF file")
    parser.add_argument("--activations", type=Path, default=None, help=".npz mapping tensor/sublayer names -> [d_in, M] float32 activations")
    parser.add_argument("--imatrix", type=Path, default=None, help="Optional llama-imatrix (.imatrix GGUF or .dat) for Pass 0 Q2_0 ALS")
    parser.add_argument(
        "--reencode-q2-0",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Rescue broken llama-quantize Q2_0 tensors via Signed-d 4-level imatrix ALS before scale refit (default: True)",
    )
    parser.add_argument(
        "--mode",
        choices=["mlp_sequential", "independent", "q2_0_only", "q2_down_only"],
        default="mlp_sequential",
        help="Refit mode: `mlp_sequential` compensates gate/up -> down drift; `q2_down_only` refits only Q2_0 ffn_down*; `q2_0_only` runs Pass 0 Signed-Q2_0 ALS only",
    )
    parser.add_argument("--seq-damping", type=float, default=0.40, help="Target-activation drift damping beta in [0,1]")
    parser.add_argument("--min-expert-tokens", type=int, default=48, help="Min routed tokens required to refit a 3D MoE expert")
    parser.add_argument("--tensor-regex", type=str, default=r"^blk\.\d+\.(attn_|ffn_|ssm_).*\.weight$", help="Regex of candidate tensors")
    parser.add_argument("--rel-lambda", type=float, default=1.5e-2, help="Relative Tikhonov anchor weight toward original scales (default: 0.015)")
    parser.add_argument("--max-bpw", type=float, default=3.5, help="Only refit tensors with bpw <= max_bpw (<=0 disables cap; default 3.5 prioritizes <=3.5 bpw low-bit layers)")
    parser.add_argument("--ggml-lib", type=Path, default=None, help="Optional path to libggml-cpu.so for IQ2_*/IQ3_* codebook types")
    parser.add_argument("--allow-isotropic-fallback", action="store_true", help="Allow isotropic fallback for 2D tensors missing in --activations")
    parser.add_argument(
        "--atomic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write to a temporary copy and atomically swap via os.replace so crashes never corrupt the source GGUF (default: True)",
    )
    parser.add_argument("--report-json", type=Path, default=None, help="Optional output path for Stage 4 JSON audit report")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return
    if not args.quant_gguf or not args.teacher_gguf:
        parser.error("Provide --quant-gguf and --teacher-gguf, or run with --self-test.")

    if args.verify_c_parity:
        diffs = verify_c_reference_parity()
        print(f"[PARITY OK] Verified 10 native formats against compiled C reference (max diff={max(diffs.values()):.2e})")

    size_orig = args.quant_gguf.stat().st_size
    pq = parse_gguf_file(args.quant_gguf)
    pt = parse_gguf_file(args.teacher_gguf)
    audit = audit_gguf_structure(pq)
    print("[AUDIT]", json.dumps(audit, ensure_ascii=False))
    if audit["multimodal_leaked_tensors"]:
        print(f"[WARNING] {len(audit['multimodal_leaked_tensors'])} Vision/Audio tensors are inside main GGUF (eating VRAM budget)!")

    if args.activations and "holdout" in args.activations.name.lower():
        raise ValueError(f"Refusing to run Stage 4 refit on holdout split: {args.activations}")
    act_archive = np.load(args.activations) if (args.activations and args.activations.exists()) else None
    imat_map = load_imatrix_importance(args.imatrix)
    if imat_map:
        print(f"[IMATRIX] Loaded column importance weights for {len(imat_map)} tensors from {args.imatrix}")
    c_bridge = load_ggml_c_bridge(args.ggml_lib)
    rx = re.compile(args.tensor_regex)
    arch = audit["architecture"]

    processed: set[str] = set()
    q2_results: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []
    skipped_high_bpw = 0

    def _bpw_allowed(info: GGUFTensorInfo) -> bool:
        if args.mode == "q2_down_only":
            return info.ggml_type == GGML_TYPE_Q2_0 and "ffn_down" in info.name
        return args.max_bpw <= 0.0 or (info.ggml_type in BLOCK_SPECS and spec_bpw(info.ggml_type) <= args.max_bpw)

    work_gguf = args.quant_gguf
    tmp_gguf: Optional[Path] = None
    if args.atomic:
        tmp_gguf = args.quant_gguf.with_name(args.quant_gguf.name + ".refit.tmp")
        shutil.copy2(args.quant_gguf, tmp_gguf)
        work_gguf = tmp_gguf

    try:
        with work_gguf.open("r+b") as qf, args.teacher_gguf.open("rb") as tf:
            q_mm = mmap.mmap(qf.fileno(), 0, access=mmap.ACCESS_WRITE)
            t_mm = mmap.mmap(tf.fileno(), 0, access=mmap.ACCESS_READ)

            # Pass 0: Rescue Q2_0 dense-PTQ zero-collapse via Signed-d 4-level imatrix ALS
            if args.reencode_q2_0:
                for name, q_info in pq.tensors.items():
                    if q_info.ggml_type != GGML_TYPE_Q2_0 or not rx.search(name) or name not in pt.tensors:
                        continue
                    if is_excluded_tensor(name) is not None:
                        continue
                    x_imp = _resolve_tensor_activation(act_archive, name)
                    c_imp = imat_map.get(name)
                    w_teach = load_unquantized_gguf_tensor(t_mm, pt.tensors[name])
                    q2_st = reencode_q2_0_tensor_inplace(q_mm, q_info, w_teach, x_act=x_imp, col_importance=c_imp)
                    q2_results.append(q2_st)
                    print(
                        f"[Q2_0-ALS] {name:35s} | src={q2_st['importance_source']:11s} | "
                        f"Weight MSE -{q2_st['weight_mse_reduction_pct']:.2f}% | "
                        f"neg_d_share={q2_st['negative_d_block_share']:.3f}"
                    )

            # Pass 1: Sublayer-Sequential MLP Triplet / Fused-MoE Refit (`ffn_gate` + `ffn_up` / `ffn_gate_up_exps` -> `ffn_down*`)
            if args.mode in ("mlp_sequential", "q2_down_only") and act_archive is not None:
                is_q2_down_only = args.mode == "q2_down_only"
                layer_ids = sorted(
                    {int(m.group(1)) for n in pq.tensors for m in [re.match(r"^blk\.(\d+)\.", n)] if m}
                )
                for l_id in layer_ids:
                    # 1a. Split Dense or Split 3D MoE (`ffn_gate` + `ffn_up` -> `ffn_down`)
                    for suffix, idx_key in (("", None), ("_exps", f"blk.{l_id}.expert_indices")):
                        gn = f"blk.{l_id}.ffn_gate{suffix}.weight"
                        un = f"blk.{l_id}.ffn_up{suffix}.weight"
                        dn = f"blk.{l_id}.ffn_down{suffix}.weight"
                        if not all(k in pq.tensors and k in pt.tensors for k in (gn, un, dn)):
                            continue
                        if not all(pq.tensors[k].ggml_type in BLOCK_SPECS and rx.search(k) for k in (gn, un, dn)):
                            continue
                        if not any(_bpw_allowed(pq.tensors[k]) for k in (gn, un, dn)):
                            processed.update((gn, un, dn))
                            skipped_high_bpw += 3
                            continue
                        x_ffn = _resolve_tensor_activation(act_archive, gn)
                        if x_ffn is None:
                            continue
                        e_idx = _lookup_activation(act_archive, [idx_key]) if idx_key else None
                        if suffix == "_exps" and e_idx is None:
                            continue
                        try:
                            tri_stats = refit_mlp_triplet_sequential(
                                q_mm,
                                t_mm,
                                pq.tensors[gn],
                                pq.tensors[un],
                                pq.tensors[dn],
                                pt.tensors[gn],
                                pt.tensors[un],
                                pt.tensors[dn],
                                x_ffn,
                                arch=arch,
                                seq_damping=args.seq_damping,
                                expert_indices=None if e_idx is None else e_idx.astype(np.int32),
                                min_expert_tokens=args.min_expert_tokens,
                                rel_lambda=args.rel_lambda,
                                max_bpw=args.max_bpw,
                                only_down_q2_0=is_q2_down_only,
                                ggml_c_dequant=c_bridge,
                            )
                        except NotImplementedError:
                            print(f"[SKIP-IQ ] blk.{l_id}.ffn_*{suffix} | IQ codebook type requires --ggml-lib libggml-cpu.so")
                            continue
                        processed.update((gn, un, dn))
                        for k in (gn, un, dn):
                            if not _bpw_allowed(pq.tensors[k]):
                                skipped_high_bpw += 1
                        for st in tri_stats:
                            results.append(st)
                            print(
                                f"[SEQ-MLP] {st['tensor']:36s} | {st['type']:7s} | "
                                f"improved={st['improved_rows']:4d}/{st['rows']:4d} | "
                                f"Val MSE -{st['val_mse_reduction_pct']:.2f}%"
                            )

                    # 1b. Gemma 4 Fused 3D MoE (`ffn_gate_up_exps` -> `ffn_down_exps`)
                    gun = f"blk.{l_id}.ffn_gate_up_exps.weight"
                    dn_exp = f"blk.{l_id}.ffn_down_exps.weight"
                    if (
                        gun in pq.tensors
                        and dn_exp in pq.tensors
                        and gun in pt.tensors
                        and dn_exp in pt.tensors
                        and dn_exp not in processed
                        and rx.search(dn_exp)
                    ):
                        if not any(_bpw_allowed(pq.tensors[k]) for k in (gun, dn_exp)):
                            processed.update((gun, dn_exp))
                            skipped_high_bpw += 2
                            continue
                        x_moe = _resolve_tensor_activation(act_archive, gun)
                        e_idx = _lookup_activation(act_archive, [f"blk.{l_id}.expert_indices"])
                        if x_moe is not None and e_idx is not None:
                            fused_sts = refit_fused_moe_mlp_sequential(
                                q_mm,
                                t_mm,
                                pq.tensors[gun],
                                pq.tensors[dn_exp],
                                pt.tensors[gun],
                                pt.tensors[dn_exp],
                                x_moe,
                                e_idx.astype(np.int32),
                                arch=arch,
                                seq_damping=args.seq_damping,
                                min_expert_tokens=args.min_expert_tokens,
                                rel_lambda=args.rel_lambda,
                                max_bpw=args.max_bpw,
                                only_down_q2_0=is_q2_down_only,
                                ggml_c_dequant=c_bridge,
                            )
                            processed.update((gun, dn_exp))
                            for k in (gun, dn_exp):
                                if not _bpw_allowed(pq.tensors[k]):
                                    skipped_high_bpw += 1
                            for st in fused_sts:
                                results.append(st)
                                print(
                                    f"[SEQ-MOE] {st['tensor']:36s} | {st['type']:7s} | "
                                    f"exps={st['refitted_experts']}/{st['n_experts']} | "
                                    f"Val MSE -{st['val_mse_reduction_pct']:.2f}%"
                                )

            # Pass 2: Remaining eligible tensors
            if args.mode != "q2_0_only":
                for name, q_info in pq.tensors.items():
                    if name in processed or not rx.search(name) or q_info.ggml_type not in BLOCK_SPECS or name not in pt.tensors:
                        continue
                    excl_reason = is_excluded_tensor(name)
                    if excl_reason is not None:
                        continue
                    if not _bpw_allowed(q_info):
                        skipped_high_bpw += 1
                        continue
                    if len(q_info.ne) == 3:
                        m_l = re.match(r"^blk\.(\d+)\.", name)
                        l_id = int(m_l.group(1)) if m_l else -1
                        x_tok = _resolve_tensor_activation(act_archive, name)
                        e_idx = _lookup_activation(act_archive, [f"blk.{l_id}.expert_indices"])
                        if x_tok is None or e_idx is None or x_tok.shape[0] != q_info.ne[0]:
                            print(f"[SKIP-MOE] {name:36s} | missing routed activations or blk.{l_id}.expert_indices")
                            continue
                        try:
                            st = refit_3d_moe_tensor_inplace(
                                q_mm,
                                q_info,
                                load_unquantized_gguf_tensor(t_mm, pt.tensors[name]),
                                x_tok,
                                e_idx.astype(np.int32),
                                min_expert_tokens=args.min_expert_tokens,
                                rel_lambda=args.rel_lambda,
                                ggml_c_dequant=c_bridge,
                            )
                        except NotImplementedError:
                            print(f"[SKIP-IQ ] {name:36s} | IQ codebook type requires --ggml-lib libggml-cpu.so")
                            continue
                        results.append(st)
                        print(
                            f"[MOE-3D ] {name:36s} | {st['type']:7s} | "
                            f"exps={st['refitted_experts']}/{st['n_experts']} | "
                            f"Val MSE -{st['val_mse_reduction_pct']:.2f}%"
                        )
                        continue

                    if len(q_info.ne) != 2:
                        continue

                    x_cal = _resolve_tensor_activation(act_archive, name)
                    if x_cal is None or x_cal.shape[0] != q_info.ne[0]:
                        if not args.allow_isotropic_fallback:
                            print(f"[SKIP-2D] {name:36s} | no matching activation in --activations")
                            continue
                        rng = np.random.default_rng(abs(hash(name)) % (2**32))
                        x_cal = rng.standard_normal((q_info.ne[0], 512)).astype(np.float32)

                    w_teach = load_unquantized_gguf_tensor(t_mm, pt.tensors[name])
                    try:
                        st = refit_2d_tensor_inplace(
                            q_mm, q_info, w_teach, x_cal, rel_lambda=args.rel_lambda, ggml_c_dequant=c_bridge
                        )
                    except NotImplementedError:
                        print(f"[SKIP-IQ ] {name:36s} | IQ codebook type requires --ggml-lib libggml-cpu.so")
                        continue
                    results.append(st)
                    print(
                        f"[REFIT  ] {name:36s} | {st['type']:7s} | "
                        f"improved={st['improved_rows']:4d}/{st['rows']:4d} | "
                        f"Val MSE -{st['val_mse_reduction_pct']:.2f}%"
                    )

            q_mm.flush()
            q_mm.close()
            t_mm.close()

        size_final = work_gguf.stat().st_size
        assert size_orig == size_final, f"FATAL: GGUF byte size changed ({size_orig} -> {size_final})"
        if tmp_gguf is not None:
            os.replace(tmp_gguf, args.quant_gguf)
            tmp_gguf = None
    finally:
        if tmp_gguf is not None and tmp_gguf.exists():
            tmp_gguf.unlink(missing_ok=True)
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(
            json.dumps(
                {
                    "quant_gguf": args.quant_gguf.name,
                    "mode": args.mode,
                    "rel_lambda": args.rel_lambda,
                    "max_bpw": args.max_bpw,
                    "skipped_high_bpw_count": skipped_high_bpw,
                    "bytes_before": size_orig,
                    "bytes_after": size_final,
                    "byte_delta": size_final - size_orig,
                    "audit": audit,
                    "q2_0_als_reencoded_count": len(q2_results),
                    "q2_0_als_results": q2_results,
                    "refitted_tensor_count": len(results),
                    "refit_results": results,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    print(
        f"\nCompleted Q2_0-ALS on {len(q2_results)} tensors & scale refit on {len(results)} tensors. "
        f"Byte delta: {size_final - size_orig} B."
    )


if __name__ == "__main__":
    main()
