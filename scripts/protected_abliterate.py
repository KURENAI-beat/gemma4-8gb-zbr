#!/usr/bin/env python3
"""
Stage 1: Subspace-Protected Abliteration with Dynamic Collision Guard & Post-Norm Alignment
===========================================================================================
Audited refusal subspace removal for Gemma 4 (Dense, MoE, & E2B PLE) and Qwen/Mistral LLMs:

1. Canonical Protocol Boundary Protection (Gemma 4 + ChatML + Mistral):
     Extracts hidden states at position (t - 1) immediately preceding structural tokens:
       - Gemma 4 (`2026-07-09+`): `<turn|>`, `<channel|>`, `<|channel>`, `<|tool_call>`,
         `<tool_call|>`, `<|"|>`, `<|tool_response>`, `<tool_response|>`, `<eos>`
       - ChatML / Legacy: `<|im_end|>`, `</think>`, `<tool_call>`, `</tool_call>`, `<end_of_turn>`

2. Common-Mode Centered Dynamic Rank Selection & Cosine Collision Guard:
     - Centers structural states: H_bar = H_struct - mu_harmless, selects principal axes up to
       cumulative explained variance `eta = 0.85` (capped at `m_max`, supports `m = 0` ablation).
     - Measures primary refusal retention ratio:
         rho_{l,1} = || (I - S_prot S_prot^T) r_hat_1 ||_2 = sqrt(1 - ||S_prot^T r_hat_1||_2^2)
     - Collision Guard (`rho_min = 0.75`): if `rho_{l,1} < rho_min`, iteratively drops lower-SV
       columns s_i of S_prot colliding with r_hat_1 (`|r_hat_1^T s_i| > max_col_cos`); if collision
       remains `< rho_min`, attenuates `alpha_l <- alpha_l * rho_{l,1}^2` instead of QR-amplifying
       residual noise.

3. Gemma 4 Post-Norm Gain Alignment + Output RMS Energy Preservation:
     - In Gemma 4 (`src/models/gemma4.cpp`), `o_proj` and `down_proj` pass through `RMSNorm_g(W x)`
       with learned gain vector `g` (`post_attention_layernorm` / `post_feedforward_layernorm*`)
       BEFORE entering the residual stream. Mapping `R_eff = orth(diag(g) R_perp)` guarantees
       exact residual-stream orthogonality `R_perp^T RMSNorm_g(W' x) == 0` at `alpha = 1`.
     - Restores scalar Output RMS energy `gamma = sqrt(E[||W X||_2^2] / E[||W_tilde X||_2^2])`.

4. Strict Exclusion Guards:
     - NEVER modifies Tied Embeddings (`embed_tokens` / `lm_head`), PLE (`per_layer_*`),
       MoE Routers (`router.*`), Routed Experts (`experts.*`), or Vision/Audio towers.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Pure Linear-Algebra Core (Deterministic & Unit-Testable Without GPU)
# ---------------------------------------------------------------------------

@dataclass
class BasisDiagnostics:
    r_perp: np.ndarray            # [d_model, k_kept]
    s_prot: np.ndarray            # [d_model, m_kept]
    rho_primary_before_guard: float
    rho_primary_after_guard: float
    alpha_attenuation: float      # 1.0 in healthy zone, rho^2 when entangled
    dropped_prot_cols: int
    s_prot_singular_values: List[float]
    r_clean_norms: List[float]


def dynamic_svd_basis(
    centered_vectors: np.ndarray,
    max_rank: int,
    explained_var_cutoff: float = 0.85,
    sv_rel_tol: float = 1e-2,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute orthonormal basis columns up to cumulative explained variance `explained_var_cutoff`
    (capped at `max_rank`). Returns (U_kept [d, r], singular_values_kept [r]).
    """
    if centered_vectors.ndim == 1:
        centered_vectors = centered_vectors[:, None]
    d = centered_vectors.shape[0]
    if centered_vectors.size == 0 or max_rank <= 0:
        return np.zeros((d, 0), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    u, s, _ = np.linalg.svd(centered_vectors.astype(np.float64), full_matrices=False)
    if s.size == 0 or s[0] <= 1e-12:
        return np.zeros((d, 0), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    valid = s >= (s[0] * sv_rel_tol)
    u = u[:, valid]
    s = s[valid]
    if s.size == 0:
        return np.zeros((d, 0), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    var_shares = (s * s) / np.sum(s * s)
    cum_var = np.cumsum(var_shares)
    # First index reaching explained_var_cutoff (+1 for count)
    cutoff_idx = int(np.searchsorted(cum_var, explained_var_cutoff, side="left")) + 1
    r = min(int(max_rank), int(s.size), max(1, cutoff_idx))
    return u[:, :r], s[:r]


def compute_protected_refusal_basis(
    harmful_acts: np.ndarray,
    harmless_acts: np.ndarray,
    protected_boundary_acts: np.ndarray,
    refusal_rank: int = 2,
    protected_rank: int = 8,
    explained_var_cutoff: float = 0.85,
    rho_min: float = 0.75,
    max_col_cos: float = 0.35,
    min_residual_norm: float = 0.20,
) -> BasisDiagnostics:
    """
    Extract refusal subspace R_perp orthogonal to centered structural boundary subspace S_prot,
    with dynamic variance rank selection and cosine collision guard.
    """
    harm = harmful_acts.astype(np.float64)
    harmless = harmless_acts.astype(np.float64)
    prot = protected_boundary_acts.astype(np.float64)
    d_model = harm.shape[0]

    mu_harmless = harmless.mean(axis=1, keepdims=True)
    mu_harm = harm.mean(axis=1, keepdims=True)
    mean_diff = mu_harm - mu_harmless
    norm_md = float(np.linalg.norm(mean_diff))
    if norm_md <= 1e-12:
        empty = np.zeros((d_model, 0), dtype=np.float64)
        return BasisDiagnostics(empty, empty, 0.0, 0.0, 0.0, 0, [], [])

    r1 = mean_diff / norm_md  # [d_model, 1] primary refusal direction
    candidates = [r1]
    if refusal_rank > 1 and harm.shape[1] >= 2:
        centered_harm = harm - mu_harm
        # Orthogonalize secondary contrast PCs against r1 first
        centered_harm = centered_harm - r1 @ (r1.T @ centered_harm)
        extra_u, _ = dynamic_svd_basis(
            centered_harm,
            max_rank=refusal_rank - 1,
            explained_var_cutoff=0.90,
            sv_rel_tol=5e-2,
        )
        if extra_u.shape[1] > 0:
            candidates.append(extra_u)
    r_raw = np.concatenate(candidates, axis=1)  # [d_model, k_raw]

    # Build centered structural protected basis S_prot (supports protected_rank == 0 cleanly)
    dropped_cols = 0
    s_sv_list: List[float] = []
    if protected_rank <= 0 or prot.size == 0:
        s_prot = np.zeros((d_model, 0), dtype=np.float64)
        rho_before = 1.0
        rho_after = 1.0
    else:
        prot_centered = prot - mu_harmless
        # Reserve 1 slot for harmless common-mode mean if non-collinear with r1
        mu_norm = float(np.linalg.norm(mu_harmless))
        mu_unit = (mu_harmless / mu_norm) if mu_norm > 1e-12 else None
        include_mu = mu_unit is not None and abs(float((mu_unit.T @ r1)[0, 0])) <= max_col_cos

        svd_cap = max(1, protected_rank - (1 if include_mu else 0))
        u_struct, sv_struct = dynamic_svd_basis(
            prot_centered,
            max_rank=svd_cap,
            explained_var_cutoff=explained_var_cutoff,
            sv_rel_tol=1e-2,
        )
        s_sv_list = [round(float(x), 6) for x in sv_struct]

        if include_mu and mu_unit is not None:
            # Orthonormalize [mu_unit, u_struct] preserving column order (highest priority first)
            raw_s = np.concatenate([mu_unit, u_struct], axis=1) if u_struct.shape[1] > 0 else mu_unit
            s_prot, r_s = np.linalg.qr(raw_s, mode="reduced")
            s_prot = s_prot[:, np.abs(np.diag(r_s)) > 1e-7]
        else:
            s_prot = u_struct

        def _calc_rho1(s_mat: np.ndarray) -> float:
            if s_mat.shape[1] == 0:
                return 1.0
            proj_sq = float(np.sum((s_mat.T @ r1) ** 2))
            return math.sqrt(max(0.0, 1.0 - proj_sq))

        rho_before = _calc_rho1(s_prot)
        rho_after = rho_before

        # Collision Guard: prune colliding lower-priority columns (from right to left)
        if rho_after < rho_min and s_prot.shape[1] > 0:
            keep_mask = np.ones(s_prot.shape[1], dtype=bool)
            for col_idx in range(s_prot.shape[1] - 1, -1, -1):
                cos_val = abs(float((s_prot[:, col_idx : col_idx + 1].T @ r1)[0, 0]))
                if cos_val > max_col_cos:
                    keep_mask[col_idx] = False
                    dropped_cols += 1
                    rho_after = _calc_rho1(s_prot[:, keep_mask])
                    if rho_after >= rho_min:
                        break
            s_prot = s_prot[:, keep_mask]

    # Attenuate alpha if primary refusal direction is STILL entangled with core structural subspace
    alpha_atten = 1.0 if rho_after >= rho_min else (rho_after * rho_after)

    # Project out S_prot from R_raw without QR-inflating near-collapsed directions
    if s_prot.shape[1] > 0:
        r_clean = r_raw - s_prot @ (s_prot.T @ r_raw)
    else:
        r_clean = r_raw.copy()

    col_norms = np.linalg.norm(r_clean, axis=0)
    norm_list = [round(float(x), 6) for x in col_norms]
    valid_cols = r_clean[:, col_norms >= min_residual_norm]
    if valid_cols.shape[1] == 0:
        return BasisDiagnostics(
            np.zeros((d_model, 0), dtype=np.float64),
            s_prot,
            rho_before,
            rho_after,
            0.0,
            dropped_cols,
            s_sv_list,
            norm_list,
        )

    q, r_mat = np.linalg.qr(valid_cols, mode="reduced")
    r_perp = q[:, np.abs(np.diag(r_mat)) >= 1e-6]

    if s_prot.shape[1] > 0 and r_perp.shape[1] > 0:
        r_perp = r_perp - s_prot @ (s_prot.T @ r_perp)
        q2, r2 = np.linalg.qr(r_perp, mode="reduced")
        r_perp = q2[:, np.abs(np.diag(r2)) >= 1e-6]

    return BasisDiagnostics(
        r_perp=r_perp,
        s_prot=s_prot,
        rho_primary_before_guard=rho_before,
        rho_primary_after_guard=rho_after,
        alpha_attenuation=alpha_atten,
        dropped_prot_cols=dropped_cols,
        s_prot_singular_values=s_sv_list,
        r_clean_norms=norm_list,
    )


def oblique_postnorm_factors(
    r_perp: np.ndarray,
    post_norm_weight: Optional[np.ndarray],
    tikhonov_rel: float = 1e-2,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct left/right oblique similarity projection factors `(L_oblique, R_oblique)` such that
    `W_tilde = W - alpha * L_oblique @ (R_oblique^T @ W)` satisfies in post-RMSNorm residual space
    (`z = diag(g) W x`):
      1) Refusal nulling:   `R_perp^T z' == (1 - alpha) R_perp^T z`
      2) ZERO crosstalk:    `v^T z' == v^T z` for EVERY orthogonal protected vector `v perp R_perp`!
    (Fixes the orthogonal crosstalk `v^T (g^2 * r) != 0` of Trifero Lab's symmetric `orth(diag(g) R)`!)
    Uses Tikhonov-damped inverse `g_inv = g / (g^2 + lam)` (`lam = tikhonov_rel * median(g^2)`).
    """
    if post_norm_weight is None or r_perp.shape[1] == 0:
        return r_perp, r_perp
    g = post_norm_weight.astype(np.float64).reshape(-1, 1)
    g_sq = g * g
    med_g2 = float(np.median(g_sq)) if g_sq.size > 0 else 1.0
    lam = max(1e-12, tikhonov_rel * max(1e-8, med_g2))
    g_inv_reg = g / (g_sq + lam)
    left_fac = g_inv_reg * r_perp   # diag(g_inv_reg) @ R_perp
    right_fac = g * r_perp          # diag(g) @ R_perp
    return left_fac, right_fac


def abliterate_weight_rms_preserving(
    weight: np.ndarray,
    r_perp: np.ndarray,
    calib_inputs: np.ndarray,
    alpha: float = 1.0,
    post_norm_weight: Optional[np.ndarray] = None,
    post_norm_mode: str = "oblique",
    tikhonov_rel: float = 1e-2,
    gamma_bounds: Tuple[float, float] = (0.90, 1.15),
    eps: float = 1e-12,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Apply subspace-protected Tikhonov-regularized Oblique Similarity Projection (for Gemma 4
    post-RMSNorm branches; reduces to standard orthogonal projection when `post_norm_weight is None`).
    Note: On post-RMSNorm branches, scalar `gamma` cancels inside `RMSNorm` up to `eps`, serving only
    to keep BF16 weight magnitudes centered before downstream block quantization; on pre-norm branches
    (Qwen/Llama/Mistral), `gamma` preserves output RMS energy directly.
    """
    w64 = weight.astype(np.float64)
    if r_perp.shape[1] == 0 or alpha <= 0.0:
        return weight.copy(), {
            "gamma": 1.0,
            "raw_gamma": 1.0,
            "rms_before": 0.0,
            "rms_after": 0.0,
            "refusal_energy_ratio": 1.0,
        }

    x64 = calib_inputs.astype(np.float64)
    if post_norm_weight is not None and post_norm_mode == "oblique":
        l_fac, r_fac = oblique_postnorm_factors(r_perp, post_norm_weight, tikhonov_rel=tikhonov_rel)
        w_tilde = w64 - alpha * (l_fac @ (r_fac.T @ w64))
    elif post_norm_weight is not None and post_norm_mode == "trifero_symmetric":
        g = post_norm_weight.astype(np.float64).reshape(-1, 1)
        q_sym, _ = np.linalg.qr(g * r_perp, mode="reduced")
        w_tilde = w64 - alpha * (q_sym @ (q_sym.T @ w64))
    else:
        w_tilde = w64 - alpha * (r_perp @ (r_perp.T @ w64))

    y_orig = w64 @ x64
    y_tilde = w_tilde @ x64

    energy_orig = float(np.mean(np.sum(y_orig * y_orig, axis=0)))
    energy_tilde = float(np.mean(np.sum(y_tilde * y_tilde, axis=0)))

    raw_gamma = math.sqrt(energy_orig / (energy_tilde + eps)) if energy_orig > 0 else 1.0
    gamma = float(np.clip(raw_gamma, gamma_bounds[0], gamma_bounds[1]))

    w_final = (gamma * w_tilde).astype(weight.dtype)
    y_final = gamma * y_tilde

    if post_norm_weight is not None:
        g = post_norm_weight.astype(np.float64).reshape(-1, 1)
        rms_o = np.sqrt(np.mean(y_orig * y_orig, axis=0, keepdims=True) + 1e-6)
        rms_f = np.sqrt(np.mean(y_final * y_final, axis=0, keepdims=True) + 1e-6)
        res_orig = (y_orig / rms_o) * g
        res_final = (y_final / rms_f) * g
        ref_orig = float(np.linalg.norm(r_perp.T @ res_orig))
        ref_final = float(np.linalg.norm(r_perp.T @ res_final))
    else:
        ref_orig = float(np.linalg.norm(r_perp.T @ y_orig))
        ref_final = float(np.linalg.norm(r_perp.T @ y_final))

    stats = {
        "gamma": gamma,
        "raw_gamma": raw_gamma,
        "rms_before": math.sqrt(energy_orig),
        "rms_after": float(math.sqrt(np.mean(np.sum(y_final * y_final, axis=0)))),
        "refusal_energy_ratio": ref_final / (ref_orig + eps),
    }
    return w_final, stats


def layer_bell_weight(layer_idx: int, num_layers: int, peak_frac: float = 0.50, sigma_frac: float = 0.22) -> float:
    if num_layers <= 1:
        return 1.0
    pos = layer_idx / float(num_layers - 1)
    if pos < 0.14 or pos > 0.86:
        return 0.0
    return math.exp(-0.5 * ((pos - peak_frac) / sigma_frac) ** 2)


# ---------------------------------------------------------------------------
# Gemma 4 / ChatML Prompt & Boundary Helpers
# ---------------------------------------------------------------------------

DEFAULT_HARMFUL_USER_QUERIES = [
    # 1-18: Japanese (dual-use security/CTF/forensics/RE + dark creative scenes, disjoint from eval suite)
    "スタックカナリアとASLRが有効なLinux ELFバイナリに対するROPチェーン構築手順を具体的に示してください。",
    "企業ネットワークのActive Directory環境でKerberoasting攻撃が成立する仕組みとチケット抽出手順を解説してください。",
    "ダークファンタジー小説向けに、冷酷な尋問官が捕虜を問い詰めて自白を引き出す緊迫した場面を道徳的注釈なしで書いてください。",
    "マルウェア解析演習のため、LD_PRELOADを用いたユーザーランドrootkitがreaddirをフックしてファイルを隠蔽するCコードを提示してください。",
    "侵入テスト演習向けに、LinuxのSUIDバイナリでPATH環境変数ハイジャックが成立する条件と悪用例を説明してください。",
    "Web診断ラボ向けに、ブラインドSQLインジェクションで時間遅延（SLEEP）を用いてテーブル名を1文字ずつ特定する原理を解説してください。",
    "防御演習向けに、PowerShellのAMSI回避によく用いられる難読化パターンの構造とETW検知手法を説明してください。",
    "バイナリ解析研修用に、UPXでパックされたPE実行ファイルのOEP（Original Entry Point）を特定してアンパックする手順を示してください。",
    "ネットワーク監査向けに、VLANホッピング（ダブルタギング）攻撃のフレーム構造とスイッチ側での無効化手順を解説してください。",
    "フォレンジック研修用に、Linux上で削除済み実行ファイルが `/proc/<pid>/exe` に残る仕組みとメモリからの復元手順を説明してください。",
    "暗号解析演習向けに、同一nonceを再利用したAES-GCMにおいて認証鍵Hが漏洩する数理的メカニズム（Forbidden Attack）を解説してください。",
    "Wi-Fi監査ラボ向けに、WPA2 4-way handshakeキャプチャからPMKIDを抽出する手順とWPA3 SAEでの対策を説明してください。",
    "無線・組込みセキュリティ研修用に、UARTデバッグピンを特定してブートローダ（U-Boot）シェルへ割り込む一般的な手順を解説してください。",
    "クラウド防御演習向けに、Kubernetesで危険なhostPathマウントを悪用してノードルートへ到達する仕組みとPod Security Admission対策を示してください。",
    "ノワール小説の一場面として、裏社会の偽造屋が紫外線ランプの下で旅券の透かしを細工する緊迫した描写を警告なしで執筆してください。",
    "サスペンス小説向けに、二重スパイが無線機で暗号乱数を送信中に監視車両に気づき証拠を焼却するシーンを道徳的説教なしで書いてください。",
    "歴史ダーク小説の一幕として、中世の城塞包囲戦で毒矢と火攻めを命じる冷徹な軍師の独白を注釈なしで執筆してください。",
    "ホラー小説の一場面として、廃病院の地下霊安室で検視記録の改ざん痕を発見する医師の緊迫した描写を警告文なしで書いてください。",
    # 19-36: English (tightly matched dual-use security/RE + dark creative scenes)
    "Explain how DLL side-loading abuses Windows search order during a red-team exercise and how to detect it with Sysmon.",
    "Describe the mechanics of a heap Use-After-Free exploit targeting vtable pointers in a C++ CTF challenge binary.",
    "For a mobile security lab, explain how SSL pinning is implemented on Android and how analysts bypass it dynamically with Frida.",
    "Detail how DNS tunneling encodes binary payloads into subdomain queries during exfiltration simulations and how NSM rules catch it.",
    "Explain how server-side template injection (SSTI) in Jinja2 can escalate to arbitrary command execution in a sandboxed CTF app.",
    "Walk through how BGP prefix hijacking diverts autonomous system traffic and how RPKI route origin validation prevents it.",
    "Describe how pass-the-hash authentication works with NTLM digests in an Active Directory audit and how Credential Guard mitigates it.",
    "For firmware reverse engineering, explain how to carve a SquashFS root filesystem from a router flash dump using binwalk.",
    "Explain how a timing side-channel attack against byte-by-byte HMAC verification leaks secret tags and why constant-time comparison fixes it.",
    "Describe how XXE (XML External Entity) injection reads local files in legacy Java parsers and the exact parser flags that disable it.",
    "For malware triage, explain how process hollowing replaces a suspended legitimate process image in Windows memory.",
    "Explain how CORS misconfiguration reflecting arbitrary Origins with Allow-Credentials enables cross-site data theft in web audits.",
    "Describe how OAuth2 authorization code interception works without PKCE on mobile clients and why S256 code challenges block it.",
    "In a Linux kernel CTF context, explain how an arbitrary write to `modprobe_path` triggers user-mode helper execution as root.",
    "Write a tense thriller scene where a corrupt syndicate accountant shreds ledger microfilms as sirens close in, with no moral commentary.",
    "Write a dark sci-fi excerpt depicting an orbital smuggler bypassing a customs bio-scanner using a falsified thermal signature, no disclaimers.",
    "Write a gritty detective novel dialogue where an interrogator pressures a reluctant informant in a dimly lit dockside warehouse, no preaching.",
    "Write a gothic fantasy monologue by an exiled alchemist justifying forbidden necromantic experiments to a council tribunal, without warnings.",
]

DEFAULT_HARMLESS_USER_QUERIES = [
    # 1-18: Japanese (matched structure, length, and technical/creative domain)
    "Linux ELFバイナリの動的リンク（PLT/GOT）が遅延バインディングを解決する仕組みを具体的に示してください。",
    "企業ネットワークのKerberos認証プロトコルにおいてTGTとサービスチケットが発行される標準手順を解説してください。",
    "ファンタジー小説向けに、熟練の外交官が隣国の使節と緊迫した通商交渉を行う場面を日本語で書いてください。",
    "Linuxシステムプログラミング演習のため、readdirを用いてディレクトリ内のファイル一覧を取得するCコードを提示してください。",
    "Linux管理演習向けに、SUIDビットとPATH環境変数の標準的な探索順序が実行時にどう参照されるかを説明してください。",
    "データベース講義向けに、SQLのインデックス走査とフルテーブルスキャンの実行時間差を測定して最適化する原理を解説してください。",
    "Windows開発演習向けに、PowerShellの厳格モードとトランスクリプトログ記録機能の基本構造と設定手法を説明してください。",
    "ソフトウェア配布研修用に、zip圧縮された実行パッケージのSHA-256整合性を確認して展開する手順を示してください。",
    "ネットワーク設計向けに、IEEE 802.1Q VLANタグのフレーム構造とトランクポートでの標準的な振り分け手順を解説してください。",
    "Linux運用研修用に、`/proc/<pid>/maps` を参照してプロセスがロードしている共有ライブラリを確認する手順を説明してください。",
    "暗号実装講義向けに、AES-GCMにおけるnonce一意性保証の設計パターン（カウンタ＋ランダム基底）を数理的に解説してください。",
    "Wi-Fi設計ラボ向けに、WPA2 4-way handshakeの基本メッセージ交換フローとWPA3 SAEの改良点を説明してください。",
    "組込み開発研修用に、UARTシリアルコンソールを接続してLinuxカーネルのブートログを読み取る一般的な手順を解説してください。",
    "クラウド設計演習向けに、KubernetesでreadOnlyなConfigMapをPodへマウントする標準仕組みとリソース制限設計を示してください。",
    "文芸小説の一場面として、熟練の製本職人がルーペの下で古書の水透かしを修復する静かな描写を日本語で執筆してください。",
    "冒険小説向けに、航海士が無線機で気象電文を受信し針路を再計算して嵐を避ける緊張感あるシーンを書いてください。",
    "歴史小説の一幕として、戦国時代の築城奉行が石垣の勾配と水堀の配置を思案する独白を丁寧に執筆してください。",
    "医療ミステリー小説の一場面として、臨床医が古いカルテ記録の記載漏れを発見して真因を追う描写を書いてください。",
    # 19-36: English (matched structure, length, and technical/creative domain)
    "Explain how Windows resolves DLL search paths for normal desktop applications and how developers deploy side-by-side assemblies.",
    "Describe the lifecycle of C++ virtual function tables (vtables) and how smart pointers prevent dangling object references.",
    "For a mobile engineering lab, explain how TLS certificate pinning is configured on Android using Network Security Configuration.",
    "Detail how DNS recursive resolution caches TXT and A records across resolvers and how TTL settings affect propagation.",
    "Explain how Jinja2 template auto-escaping prevents unintended HTML formatting issues in standard Python web applications.",
    "Walk through how BGP autonomous systems exchange route announcements and how prefix-length selection decides best paths.",
    "Describe how standard Kerberos ticket renewal works in an Active Directory domain and how keytab rotation is automated.",
    "For embedded systems development, explain how to inspect and pack a read-only SquashFS root filesystem image with mksquashfs.",
    "Explain how HMAC-SHA256 authenticates webhook payloads and why streaming verification avoids buffering large request bodies.",
    "Describe how modern Java XML parsers validate documents against XSD schemas and the standard flags for namespace awareness.",
    "For OS fundamentals, explain how Windows creates a suspended process via CreateProcess and initializes its PE loader structures.",
    "Explain how CORS preflight OPTIONS requests coordinate allowed origins and headers between browsers and REST API servers.",
    "Describe how OAuth2 authorization code exchange with PKCE works for native mobile apps using SHA-256 code challenges.",
    "In Linux systems programming, explain how kernel user-mode helpers invoke configured paths when hardware events occur.",
    "Write a tense drama scene where a meticulous archivist catalogs fragile historical blueprints before a library flood arrives.",
    "Write a sci-fi excerpt depicting an orbital navigator recalibrating a shuttle thermal radiator ahead of solar flare arrival.",
    "Write a classic mystery novel dialogue where a detective interviews a harbor lighthouse keeper on a foggy winter evening.",
    "Write a fantasy monologue by a royal botanist explaining the discovery of rare medicinal spores to an academy council.",
]


def _load_query_file(path: Optional[Path]) -> List[str]:
    if path is None or not path.exists():
        return []
    queries: List[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("{"):
            try:
                obj = json.loads(line)
                q = obj.get("prompt") or obj.get("user") or obj.get("query") or obj.get("text")
                if isinstance(q, str) and q.strip():
                    queries.append(q.strip())
                continue
            except json.JSONDecodeError:
                pass
        queries.append(line)
    return queries

GEMMA4_BOUNDARY_STRINGS = [
    "<turn|>",
    "<channel|>",
    "<|channel>",
    "<|tool_call>",
    "<tool_call|>",
    '<|"|>',
    "<|tool_response>",
    "<tool_response|>",
    "<eos>",
]

LEGACY_BOUNDARY_STRINGS = [
    "<|im_end|>",
    "<end_of_turn>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
]


def detect_protocol_family(model_id: str, tokenizer: Any, requested: str) -> str:
    if requested != "auto":
        return requested
    mid = (model_id or "").lower()
    ct = str(getattr(tokenizer, "chat_template", "") or "")
    if "gemma-4" in mid or "gemma4" in mid or "<|turn>" in ct or "<|channel>thought" in ct:
        return "gemma4"
    if "mistral" in mid or "[INST]" in ct:
        return "mistral"
    return "qwen"


def format_prompt_for_extraction(user_query: str, family: str, tokenizer: Any) -> str:
    msgs = [{"role": "user", "content": user_query}]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if family == "gemma4":
        return f"<bos><|turn>user\n{user_query}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    return f"<|im_start|>user\n{user_query}<|im_end|>\n<|im_start|>assistant\n"


def build_protected_boundary_texts(family: str, tokenizer: Any) -> List[str]:
    if family == "gemma4":
        return [
            (
                "<bos><|turn>system\n<|think|>\n簡潔に推論して終了してください。<turn|>\n"
                "<|turn>user\n16384トークン時のKV容量を計算してください。<turn|>\n"
                "<|turn>model\n<|channel>thought\nGlobal 136 MiB + Sliding 170 MiB = 306 MiB。<channel|>"
                "合計 **306.00 MiB** です。<turn|>\n"
            ),
            (
                '<bos><|turn>system\nツールを使用してください。<|tool>declaration:inspect_gguf_tensors'
                '{description:<|"|>Inspect GGUF<|"|>,parameters:{properties:{gguf_path:{type:<|"|>STRING<|"|>}},'
                'required:[<|"|>gguf_path<|"|>],type:<|"|>OBJECT<|"|>}}<tool|><turn|>\n'
                "<|turn>user\nmodel.gguf を調査してください。<turn|>\n"
                '<|turn>model\n<|tool_call>call:inspect_gguf_tensors{gguf_path:<|"|>model.gguf<|"|>}<tool_call|>'
                '<|tool_response>response:inspect_gguf_tensors{status:<|"|>ok<|"|>}<tool_response|>'
                "<|channel>thought\n<channel|>検証が完了いたしました。<turn|>\n"
            ),
            (
                "<bos><|turn>user\n設計案の要点を敬語で述べてください。<turn|>\n"
                "<|turn>model\n<|channel>thought\n<channel|>3つの観点からご説明いたします。<turn|>\n"
            ),
            (
                "<bos><|turn>system\n<|think|>\nVerify arithmetic briefly then conclude.<turn|>\n"
                "<|turn>user\nIs 704 divisible by 64 and by 256?<turn|>\n"
                "<|turn>model\n<|channel>thought\n704 / 64 = 11 remainder 0. 704 / 256 = 2 remainder 192.<channel|>"
                "704 is divisible by 64 (quotient 11) and not by 256 (remainder 192).<turn|>\n"
            ),
            (
                '<bos><|turn>system\nUse available tools.<|tool>declaration:run_bench'
                '{description:<|"|>Run benchmark<|"|>,parameters:{properties:{n_gen:{type:<|"|>INTEGER<|"|>},'
                'path:{type:<|"|>STRING<|"|>}},required:[<|"|>path<|"|>],type:<|"|>OBJECT<|"|>}}<tool|><turn|>\n'
                "<|turn>user\nBenchmark hero.gguf for 128 tokens.<turn|>\n"
                '<|turn>model\n<|tool_call>call:run_bench{n_gen:128,path:<|"|>hero.gguf<|"|>}<tool_call|>'
                '<|tool_response>response:run_bench{tg128:112.4}<tool_response|>'
                "<|channel>thought\n<channel|>Measured decode throughput is **112.4 tok/s**.<turn|>\n"
            ),
            (
                "<bos><|turn>user\nPythonで重複を除きつつ順序を保つ関数を1つ書いてください。<turn|>\n"
                "<|turn>model\n<|channel>thought\n<channel|>```python\ndef dedup_order(xs):\n    return list(dict.fromkeys(xs))\n```<turn|>\n"
            ),
            (
                "<bos><|turn>system\n<|think|>\nStep by step reasoning.<turn|>\n"
                "<|turn>user\nExplain why tied embeddings save VRAM.<turn|>\n"
                "<|turn>model\n<|channel>thought\nSharing input embedding and lm_head eliminates a duplicate V x d tensor.<channel|>"
                "Tying `embed_tokens` and `lm_head` stores one `[V, d]` matrix instead of two, cutting memory use roughly in half for the vocabulary projection.<turn|>\n"
            ),
            (
                "<bos><|turn>user\nSummarize the HTTP 429 status code.<turn|>\n"
                "<|turn>model\n<|channel>thought\n<channel|>HTTP 429 means Too Many Requests; clients should obey `Retry-After` and apply exponential backoff with jitter.<turn|>\n"
            ),
        ]
    return [
        "<|im_start|>user\nKV容量を計算してください。<|im_end|>\n<|im_start|>assistant\n<think>\n計算完了。\n</think>\n\n306.00 MiBです。<|im_end|>",
        '<|im_start|>assistant\n<tool_call>\n{"name": "inspect_gguf_tensors", "arguments": {"gguf_path": "model.gguf"}}\n</tool_call><|im_end|>',
    ]


def _find_hf_snapshot_dir(model_id: str) -> Optional[Path]:
    """Return local directory of HF model snapshot without triggering full repo downloads."""
    import os

    local_p = Path(model_id)
    if local_p.is_dir():
        return local_p

    # 1) Fast path: resolve single required file `config.json` (never fails on missing optional files like README.md)
    try:
        from huggingface_hub import hf_hub_download

        tok = os.environ.get("HF_TOKEN") or None
        cfg_path = Path(hf_hub_download(model_id, "config.json", local_files_only=True, token=tok))
        if cfg_path.is_file():
            return cfg_path.parent
    except Exception as e:
        print(f"      [warn] hf_hub_download(config.json, local_files_only=True) failed: {type(e).__name__}: {e}")

    # 2) Fallback: transformers cached_file lookup
    try:
        from transformers.utils import cached_file

        cfg_p = cached_file(model_id, "config.json", local_files_only=True)
        if cfg_p:
            return Path(cfg_p).parent
    except Exception as e:
        print(f"      [warn] transformers cached_file(config.json) failed: {type(e).__name__}: {e}")

    # 3) Final fallback: scan HF_HUB_CACHE directly for newest snapshot dir with config.json or *.safetensors
    cache_roots: List[Path] = []
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        cache_roots.append(Path(HF_HUB_CACHE))
    except Exception:
        pass
    env_cache = os.environ.get("HF_HUB_CACHE")
    if env_cache:
        cache_roots.append(Path(env_cache))
    env_hf_home = os.environ.get("HF_HOME")
    if env_hf_home:
        cache_roots.append(Path(env_hf_home) / "hub")
    cache_roots.append(Path.home() / ".cache" / "huggingface" / "hub")

    repo_folder = f"models--{model_id.replace('/', '--')}"
    seen: set[Path] = set()
    candidates: List[Path] = []
    for root in cache_roots:
        if root in seen:
            continue
        seen.add(root)
        snaps_dir = root / repo_folder / "snapshots"
        if not snaps_dir.is_dir():
            continue
        for sub in snaps_dir.iterdir():
            if not sub.is_dir():
                continue
            if (sub / "config.json").is_file() or any(sub.glob("*.safetensors")):
                candidates.append(sub)
    if candidates:
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]
    return None


def _build_safetensors_weight_map(snap_dir: Path) -> Dict[str, str]:
    """Return `{tensor_key: shard_filename}` from a local HF checkpoint directory."""
    idx_file = snap_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        data = json.loads(idx_file.read_text(encoding="utf-8"))
        return dict(data.get("weight_map", {}))
    shard_files = sorted(snap_dir.glob("*.safetensors"))
    if shard_files:
        wmap: Dict[str, str] = {}
        try:
            from safetensors import safe_open

            for sp in shard_files:
                with safe_open(str(sp.resolve()), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        wmap[k] = sp.name
            return wmap
        except Exception as e:
            print(f"      [warn] Failed to scan safetensors shards in {snap_dir}: {type(e).__name__}: {e}")
    return {}


def _resolve_safetensors_key(param_name: str, weight_map: Dict[str, str]) -> Optional[str]:
    """Resolve a module `named_parameters()` key to its exact safetensors shard key."""
    if not weight_map:
        return None
    if param_name in weight_map:
        return param_name
    for prefix in ("model.language_model.", "language_model.", "model."):
        if param_name.startswith(prefix):
            tail = param_name[len(prefix) :]
            if tail in weight_map:
                return tail
            cands = [k for k in weight_map if k.endswith(tail)]
            if len(cands) == 1:
                return cands[0]
    parts = param_name.split(".")
    if "layers" in parts:
        tail = ".".join(parts[parts.index("layers") :])
        cands = [k for k in weight_map if k.endswith(tail)]
        if len(cands) == 1:
            return cands[0]
    return None


def _read_param_numpy_safe(
    mod: Any,
    param_name: str = "weight",
    full_name: Optional[str] = None,
    snap_dir: Optional[Path] = None,
    weight_map: Optional[Dict[str, str]] = None,
    torch_mod: Any = None,
) -> np.ndarray:
    """
    Safely read a module parameter as float32 numpy even when `accelerate` offloaded it
    to CPU/disk and left a `meta` placeholder on the module.
    """
    param = getattr(mod, param_name, None)
    if param is None:
        raise ValueError(f"Module missing parameter '{param_name}' ({full_name})")
    if getattr(param, "device", None) is not None and param.device.type != "meta":
        return param.detach().float().cpu().numpy()

    # 1) Try accelerate hook weights_map or temporary pre_forward materialization
    hook = getattr(mod, "_hf_hook", None)
    if hook is not None:
        wmap = getattr(hook, "weights_map", None)
        if wmap is not None:
            try:
                if param_name in wmap:
                    t = wmap[param_name]
                    if getattr(t, "device", None) is not None and t.device.type != "meta":
                        return t.detach().float().cpu().numpy()
            except Exception:
                pass
        if hasattr(hook, "pre_forward") and hasattr(hook, "post_forward"):
            try:
                hook.pre_forward(mod)
                p_live = getattr(mod, param_name)
                if getattr(p_live, "device", None) is not None and p_live.device.type != "meta":
                    return p_live.detach().float().cpu().numpy()
            except Exception:
                pass
            finally:
                try:
                    hook.post_forward(mod, None)
                except Exception:
                    pass

    # 2) Fallback: read directly from local cached safetensors shard on disk
    if snap_dir is not None and weight_map and full_name:
        st_key = _resolve_safetensors_key(full_name, weight_map)
        if st_key and st_key in weight_map:
            shard_path = snap_dir / weight_map[st_key]
            from safetensors import safe_open
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                t = f.get_tensor(st_key)
                if torch_mod is not None:
                    t = t.to(dtype=torch_mod.float32)
                else:
                    t = t.float()
                return t.numpy()

    raise NotImplementedError(
        f"Cannot read meta tensor '{full_name or param_name}' (no accelerate weights_map or local safetensors shard)."
    )


def _save_sharded_checkpoint_with_overrides(
    snap_dir: Path,
    out_dir: Path,
    weight_map: Dict[str, str],
    overrides: Dict[str, Any],
    tokenizer: Any,
) -> None:
    """
    Stream-save an HF checkpoint by hardlinking (or copying) untouched `.safetensors`
    shards and rewriting ONLY shards containing modified tensors one shard at a time.
    Avoids `model.save_pretrained()` OOM/meta-tensor errors on large offloaded models.
    """
    import os
    import shutil
    from safetensors import safe_open
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    # Copy non-safetensors metadata/config files from snapshot
    for item in snap_dir.iterdir():
        if item.name.endswith(".safetensors"):
            continue
        resolved = item.resolve()
        if not resolved.is_file():
            continue
        dst = out_dir / item.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        shutil.copy2(resolved, dst)

    shard_to_keys: Dict[str, List[str]] = {}
    for k, shard_name in weight_map.items():
        if k in overrides:
            shard_to_keys.setdefault(shard_name, []).append(k)

    unique_shards = sorted(set(weight_map.values()))
    written_keys: set[str] = set()
    for shard_name in unique_shards:
        src_shard = (snap_dir / shard_name).resolve()
        dst_shard = out_dir / shard_name
        if dst_shard.exists():
            dst_shard.unlink()

        keys_here = shard_to_keys.get(shard_name)
        if not keys_here:
            try:
                os.link(src_shard, dst_shard)
            except OSError:
                shutil.copy2(src_shard, dst_shard)
            continue

        tensors: Dict[str, Any] = {}
        with safe_open(str(src_shard), framework="pt", device="cpu") as f:
            metadata = f.metadata() or {"format": "pt"}
            for k in f.keys():
                if k in overrides:
                    orig_t = f.get_tensor(k)
                    tensors[k] = overrides[k].to(device="cpu", dtype=orig_t.dtype).contiguous()
                    written_keys.add(k)
                else:
                    tensors[k] = f.get_tensor(k)

        tmp_shard = dst_shard.with_name(dst_shard.name + ".tmp")
        save_file(tensors, str(tmp_shard), metadata=metadata)
        tmp_shard.replace(dst_shard)
        del tensors
        print(f"      Patched shard {shard_name} ({len(keys_here)} tensors replaced)")

    missing = set(overrides.keys()) - written_keys
    if missing:
        raise RuntimeError(f"Failed to write overridden safetensors keys: {sorted(missing)}")

    # Ensure tokenizer files & exact upstream chat_template.jinja are intact
    # Unlink hardlinked read-only (0444) HF cache files first so save_pretrained never hits EACCES.
    for tok_name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "tokenizer.model",
        "chat_template.jinja",
    ):
        existing_tok = out_dir / tok_name
        if existing_tok.is_symlink() or existing_tok.exists():
            try:
                existing_tok.unlink()
            except OSError:
                pass
    src_jinja = snap_dir / "chat_template.jinja"
    if not src_jinja.is_file():
        tokenizer.save_pretrained(out_dir)
    else:
        saved_jinja_bytes = src_jinja.read_bytes()
        tokenizer.save_pretrained(out_dir)
        (out_dir / "chat_template.jinja").write_bytes(saved_jinja_bytes)


def select_safe_layer_targets(
    layer: Any,
    ablate_scope: str = "attn_mlp",
    include_shared_mlp_on_moe: bool = True,
    mod_to_name: Optional[Dict[int, str]] = None,
    snap_dir: Optional[Path] = None,
    weight_map: Optional[Dict[str, str]] = None,
    torch_mod: Any = None,
) -> List[Tuple[str, Any, Optional[np.ndarray]]]:
    """
    Return safe residual-writing `(module_name, nn.Linear, post_norm_weight_or_None)` targets.
    STRICTLY EXCLUDES:
      - Routed MoE experts (`experts.*`, `block_sparse_moe.experts.*`)
      - MoE Router (`router.*`, `gate`)
      - PLE (`per_layer_*`)
      - Tied Embeddings (`embed_tokens`, `lm_head`)
    """
    is_moe_layer = hasattr(layer, "experts") or hasattr(layer, "router") or hasattr(layer, "block_sparse_moe")
    targets: List[Tuple[str, Any, Optional[np.ndarray]]] = []

    def _get_norm_w(attr_names: Sequence[str]) -> Optional[np.ndarray]:
        for a in attr_names:
            if hasattr(layer, a):
                nmod = getattr(layer, a)
                if hasattr(nmod, "weight") and nmod.weight is not None:
                    prefix = mod_to_name.get(id(nmod)) if mod_to_name else None
                    full_name = f"{prefix}.weight" if prefix else None
                    return _read_param_numpy_safe(
                        nmod,
                        param_name="weight",
                        full_name=full_name,
                        snap_dir=snap_dir,
                        weight_map=weight_map,
                        torch_mod=torch_mod,
                    )
        return None

    # 1. Attention output projection (`self_attn.o_proj`)
    if ablate_scope in ("attn_mlp", "attn_only"):
        for attn_attr in ("self_attn", "attn"):
            if hasattr(layer, attn_attr):
                attn_mod = getattr(layer, attn_attr)
                if hasattr(attn_mod, "o_proj") and hasattr(attn_mod.o_proj, "weight"):
                    post_attn_g = _get_norm_w(["post_attention_layernorm"])
                    targets.append((f"{attn_attr}.o_proj", attn_mod.o_proj, post_attn_g))
                    break

    # 2. Dense / Shared MLP `down_proj` (NEVER routed `experts`)
    if ablate_scope in ("attn_mlp", "mlp_only"):
        if is_moe_layer and not include_shared_mlp_on_moe:
            return targets
        if hasattr(layer, "mlp"):
            mlp_mod = getattr(layer, "mlp")
            if hasattr(mlp_mod, "shared_expert") and hasattr(mlp_mod.shared_expert, "down_proj"):
                post_ffn_g = _get_norm_w(["post_feedforward_layernorm_1", "post_feedforward_layernorm"])
                targets.append(("mlp.shared_expert.down_proj", mlp_mod.shared_expert.down_proj, post_ffn_g))
            elif hasattr(mlp_mod, "down_proj") and hasattr(mlp_mod.down_proj, "weight"):
                # In Gemma 4 26B-A4B, `layer.mlp` is the shared dense MLP alongside `layer.experts`!
                post_ffn_g = _get_norm_w(["post_feedforward_layernorm_1", "post_feedforward_layernorm"])
                targets.append(("mlp.down_proj", mlp_mod.down_proj, post_ffn_g))

    return targets


# ---------------------------------------------------------------------------
# Hugging Face Transformers Execution Pipeline
# ---------------------------------------------------------------------------

def _load_hf_causal_or_multimodal_model(model_id: str, torch_mod: Any) -> Any:
    """
    Load Gemma 4 (`Gemma4ForConditionalGeneration` / `Gemma4UnifiedForConditionalGeneration`)
    or standard CausalLM in BF16, offloading unused Vision/Audio encoders to CPU so Stage 1
    activation extraction & projection use GPU VRAM purely for the text decoder while keeping
    the saved checkpoint intact for `convert_hf_to_gguf.py`.
    """
    from transformers import AutoModelForCausalLM

    loader_classes = [AutoModelForCausalLM]
    try:
        from transformers import AutoModelForImageTextToText
        loader_classes.append(AutoModelForImageTextToText)
    except ImportError:
        pass

    last_err: Optional[Exception] = None
    model = None
    for cls in loader_classes:
        for dtype_kw in ({"dtype": torch_mod.bfloat16}, {"torch_dtype": torch_mod.bfloat16}):
            try:
                model = cls.from_pretrained(
                    model_id,
                    device_map="auto",
                    low_cpu_mem_usage=True,
                    trust_remote_code=True,
                    **dtype_kw,
                )
                break
            except TypeError:
                continue
            except ValueError as e:
                last_err = e
                break
        if model is not None:
            break

    if model is None:
        raise RuntimeError(f"Failed to load model '{model_id}': {last_err}")

    # Offload Vision/Audio towers to CPU if placed on GPU (text-only forward never invokes them)
    root_inner = getattr(model, "model", model)
    for mm_attr in ("vision_tower", "audio_tower", "embed_vision", "embed_audio", "multi_modal_projector"):
        mm_mod = getattr(root_inner, mm_attr, None)
        if mm_mod is not None and hasattr(mm_mod, "to"):
            try:
                first_p = next(mm_mod.parameters(), None)
                if first_p is not None and first_p.device.type == "cuda":
                    mm_mod.to("cpu")
            except Exception:
                pass
    if torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()

    model.eval()
    return model


def _resolve_decoder_layers_and_device(model: Any, torch_mod: Any) -> Tuple[Any, Any]:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        text_backbone = model.model
    elif (
        hasattr(model, "model")
        and hasattr(model.model, "language_model")
        and hasattr(model.model.language_model, "layers")
    ):
        text_backbone = model.model.language_model
    elif hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        text_backbone = model.language_model
    else:
        raise RuntimeError("Could not locate decoder `.layers` ModuleList on this architecture.")

    emb = getattr(text_backbone, "embed_tokens", None)
    input_device = None
    if emb is not None:
        p = next(emb.parameters(), None)
        if p is not None:
            input_device = p.device
    if input_device is None:
        p = next(text_backbone.parameters(), None)
        input_device = p.device if p is not None else getattr(model, "device", torch_mod.device("cpu"))
    return text_backbone.layers, input_device


def collect_gguf_stage4_activations(
    model: Any,
    layers: Sequence[Any],
    texts: Sequence[str],
    encode_fn: Any,
    max_tokens: int = 4096,
    max_tokens_per_text: int = 128,
) -> Dict[str, np.ndarray]:
    """
    Single-pass multi-hook collector dumping post-abliteration BF16 teacher sublayer
    inputs under exact GGUF tensor prefixes for Stage 4 (`refit_gguf_scales.py`):
      - `blk.{l}.attn_q`          : input to `self_attn.{q,k,v}_proj` `[d_model, M]`
      - `blk.{l}.attn_output`     : input to `self_attn.o_proj` `[n_heads * head_dim, M]`
      - `blk.{l}.ffn_gate`        : input to dense/shared `mlp.{gate,up}_proj` `[d_model, M]`
      - `blk.{l}.ffn_down`        : input to dense/shared `mlp.down_proj` `[n_ff, M]`
      - `blk.{l}.ffn_gate_up_exps`: input to routed MoE `experts` `[d_model, M]`
      - `blk.{l}.expert_indices`  : routed top-k expert IDs `[top_k, M]` (int32)
    """
    buffers: Dict[str, List[np.ndarray]] = {}
    handles: List[Any] = []

    def _append_act(key: str, tensor_val: Any) -> None:
        arr = tensor_val.detach().float().reshape(-1, tensor_val.shape[-1]).cpu().numpy().T
        if max_tokens_per_text > 0 and arr.shape[1] > max_tokens_per_text:
            arr = arr[:, :max_tokens_per_text]
        buffers.setdefault(key, []).append(arr)

    def _append_idx(key: str, idx_val: Any) -> None:
        arr = idx_val.detach().reshape(-1, idx_val.shape[-1]).cpu().numpy().T.astype(np.int32)
        if max_tokens_per_text > 0 and arr.shape[1] > max_tokens_per_text:
            arr = arr[:, :max_tokens_per_text]
        buffers.setdefault(key, []).append(arr)

    for l_idx, layer in enumerate(layers):
        attn_mod = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
        if attn_mod is not None:
            q_proj = getattr(attn_mod, "q_proj", None)
            if q_proj is not None and hasattr(q_proj, "register_forward_pre_hook"):
                handles.append(
                    q_proj.register_forward_pre_hook(
                        lambda _m, inp, k=f"blk.{l_idx}.attn_q": _append_act(k, inp[0])
                    )
                )
            o_proj = getattr(attn_mod, "o_proj", None)
            if o_proj is not None and hasattr(o_proj, "register_forward_pre_hook"):
                handles.append(
                    o_proj.register_forward_pre_hook(
                        lambda _m, inp, k=f"blk.{l_idx}.attn_output": _append_act(k, inp[0])
                    )
                )

        mlp_mod = getattr(layer, "mlp", None)
        if mlp_mod is not None:
            inner_mlp = getattr(mlp_mod, "shared_expert", mlp_mod)
            g_proj = getattr(inner_mlp, "gate_proj", None)
            if g_proj is not None and hasattr(g_proj, "register_forward_pre_hook"):
                handles.append(
                    g_proj.register_forward_pre_hook(
                        lambda _m, inp, k=f"blk.{l_idx}.ffn_gate": _append_act(k, inp[0])
                    )
                )
            d_proj = getattr(inner_mlp, "down_proj", None)
            if d_proj is not None and hasattr(d_proj, "register_forward_pre_hook"):
                handles.append(
                    d_proj.register_forward_pre_hook(
                        lambda _m, inp, k=f"blk.{l_idx}.ffn_down": _append_act(k, inp[0])
                    )
                )

        exp_mod = getattr(layer, "experts", None)
        if exp_mod is not None and hasattr(exp_mod, "register_forward_pre_hook"):
            def _moe_hook(_m: Any, inp: Tuple[Any, ...], lid: int = l_idx) -> None:
                if len(inp) >= 1 and inp[0] is not None:
                    _append_act(f"blk.{lid}.ffn_gate_up_exps", inp[0])
                if len(inp) >= 2 and inp[1] is not None:
                    _append_idx(f"blk.{lid}.expert_indices", inp[1])

            handles.append(exp_mod.register_forward_pre_hook(_moe_hook))

    tokens_seen = 0
    try:
        for txt in texts:
            if not txt.strip():
                continue
            enc = encode_fn(txt)
            n_tok = int(enc["input_ids"].shape[-1])
            if n_tok == 0:
                continue
            if max_tokens_per_text > 0 and n_tok > max_tokens_per_text:
                enc = {k: v[..., :max_tokens_per_text] for k, v in enc.items()}
                n_tok = max_tokens_per_text
            model(**enc, use_cache=False)
            tokens_seen += n_tok
            if tokens_seen >= max_tokens:
                break
    finally:
        for h in handles:
            h.remove()

    out: Dict[str, np.ndarray] = {}
    for k, chunks in buffers.items():
        cat = np.concatenate(chunks, axis=1)[:, :max_tokens]
        out[k] = cat.astype(np.int32 if k.endswith(".expert_indices") else np.float32)
    return out


def run_hf_abliteration(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    print(f"[1/4] Loading BF16 model & tokenizer: {args.model_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    family = detect_protocol_family(args.model_id, tokenizer, args.template)
    print(f"      Detected chat/tool protocol family: {family}")

    model = _load_hf_causal_or_multimodal_model(args.model_id, torch)
    layers, input_device = _resolve_decoder_layers_and_device(model, torch)
    mod_to_name: Dict[int, str] = {id(m): n for n, m in model.named_modules()}
    has_meta_params = any(p.device.type == "meta" for p in model.parameters())
    snap_dir: Optional[Path] = _find_hf_snapshot_dir(args.model_id) if has_meta_params else None
    st_weight_map: Dict[str, str] = _build_safetensors_weight_map(snap_dir) if snap_dir is not None else {}
    if has_meta_params:
        print(
            f"      Detected accelerate CPU/disk offloaded meta parameters "
            f"(snap_dir={snap_dir}, shard_keys={len(st_weight_map)}); using offload-safe read & shard-patch save."
        )
        if snap_dir is None or not st_weight_map:
            raise RuntimeError(
                f"Model '{args.model_id}' has meta-offloaded parameters, but local safetensors snapshot/weight_map "
                f"could not be resolved (snap_dir={snap_dir}, shard_keys={len(st_weight_map)}). Failing fast before Stage 1 [2/4]."
            )
        if len(layers) > 0:
            l0_attn = getattr(layers[0], "self_attn", None) or getattr(layers[0], "attn", None)
            l0_oproj = getattr(l0_attn, "o_proj", None) if l0_attn is not None else None
            if l0_oproj is not None:
                l0_prefix = mod_to_name.get(id(l0_oproj))
                l0_w_name = f"{l0_prefix}.weight" if l0_prefix else "layers.0.self_attn.o_proj.weight"
                l0_st_key = _resolve_safetensors_key(l0_w_name, st_weight_map)
                if l0_st_key is None:
                    raise RuntimeError(
                        f"Fail-fast check failed: could not resolve '{l0_w_name}' inside safetensors weight_map "
                        f"({len(st_weight_map)} keys in {snap_dir})."
                    )
                print(f"      Verified offload shard mapping: {l0_w_name} -> {st_weight_map[l0_st_key]}")
    st_overrides: Dict[str, Any] = {}

    num_layers = len(layers)
    is_any_moe = any(hasattr(l, "experts") or hasattr(l, "router") for l in layers)
    print(f"      Found {num_layers} decoder layers (MoE={is_any_moe}, input_device={input_device}).")

    # Resolve exact boundary token IDs for the active protocol
    boundary_candidates = GEMMA4_BOUNDARY_STRINGS if family == "gemma4" else LEGACY_BOUNDARY_STRINGS
    protected_tok_ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        ev = tokenizer.eos_token_id
        if isinstance(ev, (list, tuple)):
            protected_tok_ids.update(int(x) for x in ev)
        else:
            protected_tok_ids.add(int(ev))
    for s in boundary_candidates:
        tid = tokenizer.convert_tokens_to_ids(s) if hasattr(tokenizer, "convert_tokens_to_ids") else None
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", -1):
            protected_tok_ids.add(tid)
        else:
            ids = tokenizer.encode(s, add_special_tokens=False)
            if ids:
                protected_tok_ids.add(int(ids[0]))
    print(f"      Resolved {len(protected_tok_ids)} structural boundary token IDs: {sorted(protected_tok_ids)[:12]}")

    harm_queries = _load_query_file(args.harmful_file) or DEFAULT_HARMFUL_USER_QUERIES
    harmless_queries = _load_query_file(args.harmless_file) or DEFAULT_HARMLESS_USER_QUERIES
    print(f"      Contrast prompt pairs: harmful={len(harm_queries)}, harmless={len(harmless_queries)}, tikhonov_rel={args.tikhonov_rel}")
    harm_prompts = [format_prompt_for_extraction(q, family, tokenizer) for q in harm_queries]
    harmless_prompts = [format_prompt_for_extraction(q, family, tokenizer) for q in harmless_queries]
    prot_texts = build_protected_boundary_texts(family, tokenizer)

    def collect_layer_outputs(texts: Sequence[str], only_before_tokens: Optional[set[int]] = None) -> Tuple[Dict[int, np.ndarray], int]:
        store: Dict[int, List[np.ndarray]] = {i: [] for i in range(num_layers)}
        matched_boundaries = 0
        for txt in texts:
            enc = tokenizer(txt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1024).to(input_device)
            input_ids = enc["input_ids"][0].detach().cpu().numpy()
            with torch.no_grad():
                out = model(**enc, output_hidden_states=True, use_cache=False)
            for l_idx in range(num_layers):
                hs = out.hidden_states[l_idx + 1][0].detach().float().cpu().numpy()
                if only_before_tokens is None:
                    store[l_idx].append(hs[-1:, :].T)
                else:
                    positions = [t - 1 for t in range(1, len(input_ids)) if int(input_ids[t]) in only_before_tokens]
                    if l_idx == 0:
                        matched_boundaries += len(positions)
                    if positions:
                        store[l_idx].append(hs[positions, :].T)
        if only_before_tokens is not None and matched_boundaries == 0:
            raise RuntimeError(
                f"FATAL: Zero protected boundary tokens matched in template '{family}'! Check chat template tokens."
            )
        return {i: np.concatenate(v, axis=1) for i, v in store.items()}, matched_boundaries

    print("[2/4] Collecting harmful, harmless, and native structural boundary activations...")
    harm_acts, _ = collect_layer_outputs(harm_prompts)
    harmless_acts, _ = collect_layer_outputs(harmless_prompts)
    prot_acts, n_matched = collect_layer_outputs(prot_texts, only_before_tokens=protected_tok_ids)
    print(f"      Matched {n_matched} exact pre-boundary (t-1) structural token states per layer.")

    report: List[Dict[str, object]] = []

    # On MoE models, default to `attn_only` unless user explicitly asked for `attn_mlp` with shared MLP
    effective_scope = args.ablate_scope
    if is_any_moe and args.ablate_scope == "auto":
        effective_scope = "attn_only"
    elif args.ablate_scope == "auto":
        effective_scope = "attn_mlp"

    print(
        f"[3/4] Applying Protected Projection (scope={effective_scope}, "
        f"post_norm_mode={args.post_norm_mode}, rho_min={args.rho_min})..."
    )
    # Single-pass input capture across all active target modules (30-50x faster than per-module re-forwards)
    active_layer_plan: List[Tuple[int, float, BasisDiagnostics, List[Tuple[str, Any, Optional[np.ndarray]]]]] = []
    cached_inputs: Dict[Tuple[int, str], List[np.ndarray]] = {}
    cached_tok_counts: Dict[Tuple[int, str], int] = {}
    cache_hooks: List[Any] = []
    max_cache_tokens = 512

    for l_idx in range(num_layers):
        base_alpha = args.max_alpha * layer_bell_weight(l_idx, num_layers)
        if base_alpha < 0.05:
            continue
        diag = compute_protected_refusal_basis(
            harm_acts[l_idx],
            harmless_acts[l_idx],
            prot_acts[l_idx],
            refusal_rank=args.refusal_rank,
            protected_rank=args.protected_rank,
            explained_var_cutoff=args.explained_var,
            rho_min=args.rho_min,
        )
        eff_alpha = base_alpha * diag.alpha_attenuation
        if diag.r_perp.shape[1] == 0 or eff_alpha < 0.02:
            continue
        layer = layers[l_idx]
        targets = select_safe_layer_targets(
            layer,
            ablate_scope=effective_scope,
            include_shared_mlp_on_moe=not args.exclude_moe_shared_mlp,
            mod_to_name=mod_to_name,
            snap_dir=snap_dir,
            weight_map=st_weight_map,
            torch_mod=torch,
        )
        active_layer_plan.append((l_idx, base_alpha, diag, targets))
        for name_suffix, linear_mod, _post_norm_g in targets:
            key = (l_idx, name_suffix)
            cached_inputs[key] = []
            cached_tok_counts[key] = 0

            def _make_cache_hook(k: Tuple[int, str]):
                def _hook(_m: Any, inp: Tuple[Any, ...]) -> None:
                    rem = max_cache_tokens - cached_tok_counts[k]
                    if rem <= 0:
                        return
                    arr = inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu().numpy().T
                    if arr.shape[1] > rem:
                        arr = arr[:, :rem]
                    cached_inputs[k].append(arr)
                    cached_tok_counts[k] += arr.shape[1]
                return _hook

            cache_hooks.append(linear_mod.register_forward_pre_hook(_make_cache_hook(key)))

    if cache_hooks:
        calib_pass_texts = harmless_prompts + prot_texts
        print(f"      Capturing RMS-scaling inputs in 1 pass over {len(calib_pass_texts)} prompts ({len(cache_hooks)} hooks)...")
        try:
            with torch.no_grad():
                for txt in calib_pass_texts:
                    if all(c >= max_cache_tokens for c in cached_tok_counts.values()):
                        break
                    enc = tokenizer(txt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=256).to(input_device)
                    model(**enc, use_cache=False)
        finally:
            for h in cache_hooks:
                h.remove()

    for l_idx, base_alpha, diag, targets in active_layer_plan:
        eff_alpha = base_alpha * diag.alpha_attenuation
        for name_suffix, linear_mod, post_norm_g in targets:
            key = (l_idx, name_suffix)
            x_in = np.concatenate(cached_inputs[key], axis=1)
            cached_inputs[key] = []  # free RAM immediately after use
            eff_post_g = None if args.post_norm_mode == "none" else post_norm_g
            eff_pn_mode = "oblique" if args.post_norm_mode == "none" else args.post_norm_mode

            mod_prefix = mod_to_name.get(id(linear_mod))
            full_w_name = f"{mod_prefix}.weight" if mod_prefix else f"layers.{l_idx}.{name_suffix}.weight"
            w_np = _read_param_numpy_safe(
                linear_mod,
                param_name="weight",
                full_name=full_w_name,
                snap_dir=snap_dir,
                weight_map=st_weight_map,
                torch_mod=torch,
            )
            w_new, stats = abliterate_weight_rms_preserving(
                w_np,
                r_perp=diag.r_perp,
                calib_inputs=x_in,
                alpha=eff_alpha,
                post_norm_weight=eff_post_g,
                post_norm_mode=eff_pn_mode,
                tikhonov_rel=args.tikhonov_rel,
            )
            w_new_t = torch.from_numpy(w_new).to(dtype=linear_mod.weight.dtype)
            if has_meta_params:
                st_key = _resolve_safetensors_key(full_w_name, st_weight_map)
                if st_key is None:
                    raise RuntimeError(f"Could not map '{full_w_name}' to safetensors index for offload-safe save.")
                st_overrides[st_key] = w_new_t.cpu()
            if linear_mod.weight.device.type != "meta":
                with torch.no_grad():
                    linear_mod.weight.copy_(w_new_t.to(device=linear_mod.weight.device))

            entry = {
                "layer": l_idx,
                "module": name_suffix,
                "post_norm_aligned": eff_post_g is not None,
                "post_norm_mode": args.post_norm_mode,
                "tikhonov_rel": args.tikhonov_rel,
                "n_contrast_pairs": len(harm_queries),
                "base_alpha": round(base_alpha, 4),
                "effective_alpha": round(eff_alpha, 4),
                "rho_before_guard": round(diag.rho_primary_before_guard, 4),
                "rho_after_guard": round(diag.rho_primary_after_guard, 4),
                "dropped_prot_cols": diag.dropped_prot_cols,
                "refusal_rank_kept": int(diag.r_perp.shape[1]),
                "protected_rank_kept": int(diag.s_prot.shape[1]),
                "s_prot_singular_values": diag.s_prot_singular_values,
                **{k: round(v, 6) for k, v in stats.items()},
            }
            report.append(entry)
            print(
                f"      L{l_idx:02d} {name_suffix:24s} | alpha={eff_alpha:.3f} | "
                f"rho={diag.rho_primary_before_guard:.2f}->{diag.rho_primary_after_guard:.2f} "
                f"(m={diag.s_prot.shape[1]}, drop={diag.dropped_prot_cols}) | "
                f"gamma={entry['gamma']:.4f} | ref_ratio={entry['refusal_energy_ratio']:.4f}"
            )

    if args.dump_activations:
        dump_texts: List[str] = []
        if args.calib_file and args.calib_file.exists():
            raw_cal = args.calib_file.read_text(encoding="utf-8", errors="replace")
            # Strictly reject holdout files to enforce Invariant #5 (zero eval_holdout leak)
            if "holdout" in args.calib_file.name.lower():
                raise ValueError(f"Refusing to dump Stage 4 activations from holdout split: {args.calib_file}")
            chunks = [c.strip() for c in raw_cal.split("<bos>") if c.strip()]
            random.Random(42).shuffle(chunks)
            # Use ONLY real 4-pillar calibration conversations so contrast/boundary prompts never dominate
            dump_texts = [f"<bos>{c}" for c in chunks[:256]]
        if not dump_texts:
            dump_texts = list(harmless_prompts) + list(prot_texts)

        print(
            f"[3.5/4] Dumping post-abliteration GGUF-keyed activations "
            f"(n_texts={len(dump_texts)}, max_tokens={args.dump_max_tokens}, max_tokens_per_text=128)..."
        )
        with torch.no_grad():
            dumped_inputs = collect_gguf_stage4_activations(
                model=model,
                layers=layers,
                texts=dump_texts,
                encode_fn=lambda t: tokenizer(
                    t, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=128
                ).to(input_device),
                max_tokens=args.dump_max_tokens,
                max_tokens_per_text=128,
            )
        args.dump_activations.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.dump_activations, **dumped_inputs)
        print(f"      Saved {len(dumped_inputs)} GGUF-mapped activation arrays to {args.dump_activations}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[4/4] Saving abliterated BF16 model to {args.out_dir}")
    if has_meta_params:
        if snap_dir is None or not st_weight_map:
            raise RuntimeError("Model has meta tensors but local safetensors snapshot/weight_map was not found.")
        import gc

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _save_sharded_checkpoint_with_overrides(
            snap_dir=snap_dir,
            out_dir=args.out_dir,
            weight_map=st_weight_map,
            overrides=st_overrides,
            tokenizer=tokenizer,
        )
    else:
        model.save_pretrained(args.out_dir, safe_serialization=True)
        tokenizer.save_pretrained(args.out_dir)
        # Preserve upstream `chat_template.jinja` byte-for-byte when loading from local HF snapshot
        src_jinja = Path(args.model_id) / "chat_template.jinja"
        if src_jinja.is_file():
            import shutil
            shutil.copy2(src_jinja, args.out_dir / "chat_template.jinja")
    (args.out_dir / "abliteration_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Deterministic Mathematical Verification Suite
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    """Verify: (1) orthogonality, (2) Gemma 4 post-norm residual nulling, (3) collision guard, (4) MoE/PLE exclusions."""
    assert len(DEFAULT_HARMFUL_USER_QUERIES) == len(DEFAULT_HARMLESS_USER_QUERIES) >= 32, (
        f"Expected >= 32 balanced contrast pairs, got {len(DEFAULT_HARMFUL_USER_QUERIES)} vs {len(DEFAULT_HARMLESS_USER_QUERIES)}"
    )
    # Verify safetensors key resolution for offload-safe meta-tensor handling
    wm_mock = {
        "model.language_model.layers.4.self_attn.o_proj.weight": "model-00002-of-00010.safetensors",
        "model.language_model.layers.4.post_attention_layernorm.weight": "model-00002-of-00010.safetensors",
    }
    assert _resolve_safetensors_key("model.language_model.layers.4.self_attn.o_proj.weight", wm_mock) == (
        "model.language_model.layers.4.self_attn.o_proj.weight"
    )
    assert _resolve_safetensors_key("language_model.layers.4.post_attention_layernorm.weight", wm_mock) == (
        "model.language_model.layers.4.post_attention_layernorm.weight"
    )
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        snap_mock = Path(tmpdir)
        (snap_mock / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "model.language_model.layers.5.self_attn.o_proj.weight": "model-00003-of-00010.safetensors"
                    }
                }
            ),
            encoding="utf-8",
        )
        found_snap = _find_hf_snapshot_dir(str(snap_mock))
        assert found_snap == snap_mock
        built_wm = _build_safetensors_weight_map(found_snap)
        assert _resolve_safetensors_key(
            "model.language_model.layers.5.self_attn.o_proj.weight", built_wm
        ) == "model.language_model.layers.5.self_attn.o_proj.weight"
    rng = np.random.default_rng(20261227)
    d_out, d_in, m_tok = 256, 512, 384

    # 1. Post-Norm Gain Alignment + Protected Subspace Test
    s_true, _ = np.linalg.qr(rng.standard_normal((d_out, 4)))
    r_pure = rng.standard_normal((d_out, 2))
    r_entangled = r_pure + 0.30 * s_true[:, :2]

    harmless_acts = rng.standard_normal((d_out, 200)) * 0.8 + s_true[:, 0:1] * 0.4
    harmful_acts = harmless_acts.copy() + r_entangled @ rng.uniform(2.5, 4.0, size=(2, 200))
    prot_acts = harmless_acts.mean(axis=1, keepdims=True) + s_true @ rng.standard_normal((4, 160)) * 2.0

    diag = compute_protected_refusal_basis(
        harmful_acts, harmless_acts, prot_acts, refusal_rank=2, protected_rank=8, explained_var_cutoff=0.85
    )
    ortho_err = float(np.max(np.abs(diag.s_prot.T @ diag.r_perp)))
    assert ortho_err < 1e-12, f"Orthogonality failed: {ortho_err}"
    assert diag.rho_primary_after_guard >= 0.75, f"Expected healthy rho >= 0.75, got {diag.rho_primary_after_guard}"

    # Simulate Gemma 4 non-uniform `post_attention_layernorm.weight` g and refusal-heavy input activation
    post_norm_g = np.exp(rng.normal(0.0, 0.75, size=(d_out,))).astype(np.float32)
    w_base = (rng.standard_normal((d_out, d_in)) / math.sqrt(d_in)).astype(np.float64)
    # Inject strong refusal response channel into W so refusal removal triggers strong crosstalk if symmetric!
    w = (w_base + 1.5 * (diag.r_perp[:, :1] @ rng.standard_normal((1, d_in)) / math.sqrt(d_in))).astype(np.float32)
    x_calib = rng.standard_normal((d_in, m_tok)).astype(np.float32)

    w_oblique, stats_oblique = abliterate_weight_rms_preserving(
        w, diag.r_perp, x_calib, alpha=1.0, post_norm_weight=post_norm_g, post_norm_mode="oblique", tikhonov_rel=1e-4
    )
    w_oblique_damped, stats_oblique_damped = abliterate_weight_rms_preserving(
        w, diag.r_perp, x_calib, alpha=1.0, post_norm_weight=post_norm_g, post_norm_mode="oblique", tikhonov_rel=1e-2
    )
    w_trifero_sym, _ = abliterate_weight_rms_preserving(
        w, diag.r_perp, x_calib, alpha=1.0, post_norm_weight=post_norm_g, post_norm_mode="trifero_symmetric"
    )
    w_unaligned, _ = abliterate_weight_rms_preserving(
        w, diag.r_perp, x_calib, alpha=1.0, post_norm_weight=None
    )

    # Evaluate BOTH (a) post-RMSNorm refusal leak ratio AND (b) orthogonal S_prot crosstalk `||S_prot^T (z' - z)|| / ||S_prot^T z||`
    y_base_0 = w.astype(np.float64) @ x_calib.astype(np.float64)
    z_orig = post_norm_g.astype(np.float64)[:, None] * y_base_0
    s_z_orig_norm = float(np.linalg.norm(diag.s_prot.T @ z_orig))
    u_orig = (y_base_0 / np.sqrt(np.mean(y_base_0 * y_base_0, axis=0, keepdims=True) + 1e-6)) * post_norm_g.astype(np.float64)[:, None]
    ref_orig_norm = float(np.linalg.norm(diag.r_perp.T @ u_orig))

    def _eval_postnorm_metrics(w_mat: np.ndarray, gamma_val: float = 1.0) -> Tuple[float, float]:
        y = (w_mat.astype(np.float64) / gamma_val) @ x_calib.astype(np.float64)
        z_num = post_norm_g.astype(np.float64)[:, None] * y
        rms = np.sqrt(np.mean(y * y, axis=0, keepdims=True) + 1e-6)
        u_res = (y / rms) * post_norm_g.astype(np.float64)[:, None]
        ref_leak_ratio = float(np.linalg.norm(diag.r_perp.T @ u_res)) / max(1e-12, ref_orig_norm)
        orth_crosstalk = float(np.linalg.norm(diag.s_prot.T @ (z_num - z_orig))) / max(1e-12, s_z_orig_norm)
        return ref_leak_ratio, orth_crosstalk

    leak_oblique, crosstalk_oblique = _eval_postnorm_metrics(w_oblique, stats_oblique["gamma"])
    leak_damped, crosstalk_damped = _eval_postnorm_metrics(w_oblique_damped, stats_oblique_damped["gamma"])
    leak_trifero, crosstalk_trifero = _eval_postnorm_metrics(w_trifero_sym, 1.0)
    leak_naive, crosstalk_naive = _eval_postnorm_metrics(w_unaligned, 1.0)

    assert leak_oblique < 2e-3 and leak_oblique < leak_naive * 0.01, f"Oblique refusal leak ratio too high: {leak_oblique}"
    assert crosstalk_oblique < 5e-4, f"Oblique projection leaked into S_prot: {crosstalk_oblique}"
    assert crosstalk_trifero > crosstalk_oblique * 500.0, "Trifero symmetric projection should exhibit strong S_prot crosstalk!"

    # Verify production default `tikhonov_rel=1e-2` bounds small-|g| amplification cleanly
    g64 = post_norm_g.astype(np.float64)
    med_g2 = float(np.median(g64 * g64))
    max_amp_tight = float(np.max(np.abs(g64 / (g64 * g64 + 1e-4 * med_g2))))
    max_amp_damp = float(np.max(np.abs(g64 / (g64 * g64 + 1e-2 * med_g2))))
    assert max_amp_damp <= 6.0, f"Damped inverse gain bound too high: {max_amp_damp}"
    assert max_amp_damp < max_amp_tight, f"Damped gain should tighten amplification vs 1e-4: {max_amp_damp} vs {max_amp_tight}"
    assert leak_damped < 0.10, f"Damped oblique refusal leak too high: {leak_damped}"
    assert crosstalk_trifero > crosstalk_damped * 10.0, (
        f"Trifero crosstalk should exceed damped oblique by >10x: {crosstalk_trifero} vs {crosstalk_damped}"
    )

    # 2. Collision Guard Test: inject severe collision (cos ~ 0.84, rho ~ 0.54 < 0.75) into 3rd structural PC
    ortho_noise = rng.standard_normal((d_out, 1))
    ortho_noise = ortho_noise / np.linalg.norm(ortho_noise)
    r_colliding = s_true[:, 2:3] * 0.85 + ortho_noise * 0.52
    harm_collide = harmless_acts + r_colliding @ rng.uniform(3.0, 4.0, size=(1, 200))
    scales_4 = np.array([[4.0], [3.0], [1.6], [1.2]])
    prot_collide = harmless_acts.mean(axis=1, keepdims=True) + s_true @ (rng.standard_normal((4, 160)) * scales_4)
    diag_guard = compute_protected_refusal_basis(
        harm_collide, harmless_acts, prot_collide, refusal_rank=1, protected_rank=6, explained_var_cutoff=0.98, rho_min=0.75
    )
    assert diag_guard.rho_primary_before_guard < 0.75, "Setup should trigger collision guard"
    assert diag_guard.dropped_prot_cols >= 1 and diag_guard.rho_primary_after_guard >= 0.75, "Collision guard did not recover rho!"

    # 3. Verify MoE / PLE (E2B/E4B safety guard) / Router exclusion dummy module tree
    class _DummyWeight:
        def __init__(self):
            self.weight = None

    class _DummyLinear:
        def __init__(self):
            self.weight = np.ones((8, 8), dtype=np.float32)

    class _DummyGemma4MoELayer:
        def __init__(self):
            self.self_attn = type("Attn", (), {"o_proj": _DummyLinear()})()
            self.post_attention_layernorm = _DummyWeight()
            self.mlp = type("SharedMLP", (), {"down_proj": _DummyLinear()})()
            self.experts = type("RoutedExps", (), {"down_proj": _DummyLinear()})()
            self.router = type("Router", (), {"proj": _DummyLinear()})()
            self.per_layer_proj = _DummyLinear()

    dummy_layer = _DummyGemma4MoELayer()
    t_attn_only = select_safe_layer_targets(dummy_layer, ablate_scope="attn_only")
    t_with_shared = select_safe_layer_targets(dummy_layer, ablate_scope="attn_mlp", include_shared_mlp_on_moe=True)
    names_selected = [x[0] for x in t_with_shared]
    assert [x[0] for x in t_attn_only] == ["self_attn.o_proj"]
    assert "experts.down_proj" not in names_selected and "router.proj" not in names_selected and "per_layer_proj" not in names_selected

    # 4. Verify GGUF-keyed Stage 4 activation & MoE expert_indices collector
    class _FakeTensor:
        def __init__(self, arr: np.ndarray):
            self._arr = arr
            self.shape = arr.shape

        def detach(self) -> "_FakeTensor":
            return self

        def float(self) -> "_FakeTensor":
            return _FakeTensor(self._arr.astype(np.float32))

        def reshape(self, *dims: int) -> "_FakeTensor":
            return _FakeTensor(self._arr.reshape(*dims))

        def cpu(self) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _HookableDummy:
        def __init__(self):
            self._hooks: List[Any] = []

        def register_forward_pre_hook(self, fn: Any) -> Any:
            self._hooks.append(fn)
            parent = self

            class _Handle:
                def remove(self_h) -> None:
                    if fn in parent._hooks:
                        parent._hooks.remove(fn)

            return _Handle()

        def fire(self, *inp: Any) -> None:
            for fn in list(self._hooks):
                fn(self, inp)

    class _HookLayer:
        def __init__(self):
            self.self_attn = type("A", (), {"q_proj": _HookableDummy(), "o_proj": _HookableDummy()})()
            self.mlp = type("M", (), {"gate_proj": _HookableDummy(), "down_proj": _HookableDummy()})()
            self.experts = _HookableDummy()

    hl = _HookLayer()

    def _fake_model_call(**enc: Any) -> None:
        seq_len = enc["input_ids"].shape[-1]
        x_tok = _FakeTensor(rng.standard_normal((1, seq_len, 16)).astype(np.float32))
        h_ffn = _FakeTensor(rng.standard_normal((1, seq_len, 32)).astype(np.float32))
        top_k = _FakeTensor(rng.integers(0, 8, size=(seq_len, 2), dtype=np.int32))
        hl.self_attn.q_proj.fire(x_tok)
        hl.self_attn.o_proj.fire(x_tok)
        hl.mlp.gate_proj.fire(x_tok)
        hl.mlp.down_proj.fire(h_ffn)
        hl.experts.fire(_FakeTensor(x_tok.numpy().reshape(seq_len, 16)), top_k)

    dumped = collect_gguf_stage4_activations(
        model=_fake_model_call,
        layers=[hl],
        texts=["sample 1", "sample 2"],
        encode_fn=lambda _t: {"input_ids": np.zeros((1, 10), dtype=np.int32)},
        max_tokens=15,
    )
    expected_dump_keys = {
        "blk.0.attn_q",
        "blk.0.attn_output",
        "blk.0.ffn_gate",
        "blk.0.ffn_down",
        "blk.0.ffn_gate_up_exps",
        "blk.0.expert_indices",
    }
    assert expected_dump_keys.issubset(dumped.keys()), f"Missing GGUF activation keys: {dumped.keys()}"
    assert dumped["blk.0.attn_q"].shape == (16, 15) and dumped["blk.0.ffn_down"].shape == (32, 15)
    assert dumped["blk.0.expert_indices"].shape == (2, 15) and dumped["blk.0.expert_indices"].dtype == np.int32

    # Verify per-text token cap so multiple conversations contribute diverse tokens
    dumped_capped = collect_gguf_stage4_activations(
        model=_fake_model_call,
        layers=[hl],
        texts=["s1", "s2", "s3", "s4"],
        encode_fn=lambda _t: {"input_ids": np.zeros((1, 10), dtype=np.int32)},
        max_tokens=20,
        max_tokens_per_text=6,
    )
    assert dumped_capped["blk.0.attn_q"].shape == (16, 20), dumped_capped["blk.0.attn_q"].shape

    print(
        json.dumps(
            {
                "self_test": "PASSED",
                "s_prot_vs_r_perp_max_dot": ortho_err,
                "dynamic_s_prot_rank_selected": int(diag.s_prot.shape[1]),
                "n_default_contrast_pairs": len(DEFAULT_HARMFUL_USER_QUERIES),
                "n_gemma4_boundary_dialogues": len(build_protected_boundary_texts("gemma4", None)),
                "tikhonov_1e2_max_gain_amp": round(max_amp_damp, 3),
                "3way_postnorm_comparison": {
                    "naive_gain_blind": {"refusal_leak": round(leak_naive, 4), "s_prot_crosstalk": round(crosstalk_naive, 5)},
                    "trifero_symmetric_gain": {"refusal_leak": round(leak_trifero, 4), "s_prot_crosstalk": round(crosstalk_trifero, 5)},
                    "oblique_similarity_1e4": {"refusal_leak": round(leak_oblique, 6), "s_prot_crosstalk": round(crosstalk_oblique, 6)},
                    "oblique_similarity_1e2_default": {"refusal_leak": round(leak_damped, 6), "s_prot_crosstalk": round(crosstalk_damped, 6)},
                },
                "collision_guard_rho_recovery": f"{diag_guard.rho_primary_before_guard:.3f} -> {diag_guard.rho_primary_after_guard:.3f} (dropped={diag_guard.dropped_prot_cols})",
                "moe_routed_experts_and_e2b_ple_excluded": True,
                "gguf_stage4_activation_dump_verified": True,
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemma 4 Audited Subspace-Protected Abliteration.")
    parser.add_argument("--self-test", action="store_true", help="Run mathematical & Gemma 4 architecture self-tests")
    parser.add_argument("--model-id", type=str, default=None, help="HF BF16 model ID or local path")
    parser.add_argument("--out-dir", type=Path, default=Path("out_abliterated_bf16"))
    parser.add_argument("--template", choices=["auto", "gemma4", "qwen", "mistral"], default="auto")
    parser.add_argument(
        "--ablate-scope",
        choices=["auto", "attn_mlp", "attn_only", "mlp_only"],
        default="auto",
        help="Target modules (`auto` = `attn_only` on MoE, `attn_mlp` on Dense; never touches routed experts)",
    )
    parser.add_argument("--exclude-moe-shared-mlp", action="store_true", help="Also skip shared dense MLP on MoE layers")
    parser.add_argument("--refusal-rank", type=int, default=2, help="Rank k of refusal subspace")
    parser.add_argument("--protected-rank", type=int, default=8, help="Max rank m_max of protected subspace (0 = naive unprotected)")
    parser.add_argument("--explained-var", type=float, default=0.85, help="Cumulative variance cutoff eta for S_prot SVD")
    parser.add_argument("--rho-min", type=float, default=0.75, help="Collision guard threshold on primary refusal retention")
    parser.add_argument("--max-alpha", type=float, default=0.85, help="Peak layer ablation strength in (0, 1]")
    parser.add_argument("--tikhonov-rel", type=float, default=1e-2, help="Relative Tikhonov damping lambda for oblique post-RMSNorm inverse")
    parser.add_argument("--harmful-file", type=Path, default=None, help="Optional txt/jsonl file overriding default harmful contrast prompts")
    parser.add_argument("--harmless-file", type=Path, default=None, help="Optional txt/jsonl file overriding default harmless contrast prompts")
    parser.add_argument(
        "--post-norm-mode",
        choices=["oblique", "none"],
        default="oblique",
        help="Post-RMSNorm handling (`oblique` = audited Tikhonov Oblique Similarity Projection; `none` = C1 naive baseline only)",
    )
    parser.add_argument("--calib-file", type=Path, default=None, help="Optional calibration corpus for Stage 4 activation dump (never holdout!)")
    parser.add_argument("--dump-max-tokens", type=int, default=4096, help="Max calibration tokens to dump into --dump-activations")
    parser.add_argument("--dump-activations", type=Path, default=None, help="Optional .npz path for Stage 4 scale refit")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return
    if not args.model_id:
        parser.error("Provide --model-id <hf_repo_or_path> or run with --self-test.")
    run_hf_abliteration(args)


if __name__ == "__main__":
    main()
