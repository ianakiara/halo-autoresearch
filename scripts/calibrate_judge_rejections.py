#!/usr/bin/env python3
"""Reproducible S3 R4 judge-rejection calibration runner for Halo CPU16 C99 native_bpe.

Evaluates real CPU16 judge rejections from `memory.db` (READ-ONLY) by applying minimal,
faithful, `-Wall -Wextra -Werror`-clean patches in isolated detached git worktrees on
`7cddea44`, running paired interleaved `cpu16_t0_harness.py` (`repeats=5, num_rows=40000`)
against unmodified `7cddea44`, and combining those empirical outcomes with all already-measured
judged T0 verdicts in `memory.db` into `judge_calibration_report.json`.

Guarantees:
  - NEVER modifies `memory.db` (strictly `mode=ro` URI connection).
  - NEVER modifies the Halo main checkout; always uses temporary detached worktrees under
    `halo.wt/` and removes them cleanly in `finally:` blocks.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import json
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

AUTORESEARCH_DIR = Path(__file__).resolve().parent.parent
if str(AUTORESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(AUTORESEARCH_DIR))

from benchmarks import paired_stats  # noqa: E402
import cpu16_t0_harness as harness  # noqa: E402

DEFAULT_HALO_REPO = Path("./halo")
DEFAULT_WORKTREE_BASE = Path("./halo.wt")
DEFAULT_MEMORY_DB = AUTORESEARCH_DIR / "memory.db"
DEFAULT_OUT_JSON = Path("./artifacts/judge_calibration_report.json")
DEFAULT_BASE_REF = "7cddea44"

EMPIRICAL_VERDICTS_WIN = frozenset({"T0_WIN_PROVISIONAL", "T0_WIN", "PROVISIONAL_WIN", "WIN"})
EMPIRICAL_VERDICTS_NONWIN = frozenset({"T0_KILLED", "T0_NEUTRAL_NO_GAIN", "T0_FAILED", "VOID_NUMERICS"})
EMPIRICAL_VERDICTS_ALL = EMPIRICAL_VERDICTS_WIN | EMPIRICAL_VERDICTS_NONWIN


def parse_judge_decision(evidence_summary: str | None) -> dict[str, Any]:
    """Extract judge approval boolean, adjusted gain, confidence, and critique from `provider_calls.evidence_summary`."""
    raw = (evidence_summary or "").strip()
    if not raw:
        return {
            "approve": None,
            "adjusted_stage_gain_pct": None,
            "adjusted_confidence": None,
            "critique": "",
        }
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return {
                "approve": bool(obj["approve"]) if "approve" in obj else None,
                "adjusted_stage_gain_pct": obj.get("adjusted_stage_gain_pct"),
                "adjusted_confidence": obj.get("adjusted_confidence"),
                "critique": str(obj.get("critique", "")),
            }
    except json.JSONDecodeError:
        pass

    # Fallback regex parsing for truncated JSON summaries stored in provider_calls
    approve: bool | None = None
    m_app = re.search(r'"approve"\s*:\s*(true|false)', raw, re.IGNORECASE)
    if m_app:
        approve = m_app.group(1).lower() == "true"
    m_gain = re.search(r'"adjusted_stage_gain_pct"\s*:\s*(-?\d+(?:\.\d+)?)', raw)
    m_conf = re.search(r'"adjusted_confidence"\s*:\s*(-?\d+(?:\.\d+)?)', raw)
    m_crit = re.search(r'"critique"\s*:\s*"([^"]*)', raw)
    return {
        "approve": approve,
        "adjusted_stage_gain_pct": float(m_gain.group(1)) if m_gain else None,
        "adjusted_confidence": float(m_conf.group(1)) if m_conf else None,
        "critique": m_crit.group(1) if m_crit else raw[:300],
    }


def classify_judge_outcome(*, judge_approved: bool, empirical_win: bool) -> str:
    """Classify a judged + empirically measured hypothesis into a 2x2 confusion-matrix cell."""
    if not judge_approved and not empirical_win:
        return "true_reject"
    if not judge_approved and empirical_win:
        return "false_reject"
    if judge_approved and empirical_win:
        return "true_accept"
    return "false_accept"


def evaluate_empirical_t0_win(
    harness_result: dict[str, Any],
    *,
    target_stage: str = "tokenize_batch_ms",
    min_stage_gain_pct: float = 1.0,
    max_total_regress_pct: float = 1.0,
    warm_stage_stats: dict[str, Any] | None = None,
) -> tuple[bool, str, float, float, float, float]:
    """Determine whether a paired `cpu16_t0_harness` result is an empirical T0 win, kill, or neutral null.

    When `warm_stage_stats` (high-repeat warm-library interleaved paired stats for `target_stage`)
    is provided, it is used for target-stage significance so compile-burst thermal jitter does not
    mask or hallucinate runtime-stage speedups, while `cold_compile_ms` and `parity_ok` still come
    from the full cold-compile harness.

    Returns `(empirical_win, verdict, stage_speedup, stage_delta_pct, total_speedup, total_delta_pct)`.
    """
    paired = harness_result.get("paired_by_stage") or {}
    st_stats = warm_stage_stats if warm_stage_stats is not None else (paired.get(target_stage) or {})
    tot_stats = paired.get("total_ms") or {}
    stage_speedup = float(st_stats.get("speedup", 1.0))
    stage_delta_pct = float(st_stats.get("delta_pct", 0.0))
    stage_sig = bool(st_stats.get("significant", False))
    stage_t = float(st_stats.get("t_stat", 0.0))
    stage_t_crit = float(st_stats.get("t_crit", 2.78))
    stage_sig_regress = (stage_sig and stage_delta_pct < 0.0) or (stage_t < -stage_t_crit)
    total_speedup = float(tot_stats.get("speedup", harness_result.get("speedup", 1.0)))
    total_delta_pct = float(tot_stats.get("delta_pct", 0.0))
    total_sig = bool(tot_stats.get("significant", False))
    total_t = float(tot_stats.get("t_stat", 0.0))
    total_t_crit = float(tot_stats.get("t_crit", 2.78))
    total_sig_regress = (
        (total_sig and total_delta_pct < -max_total_regress_pct)
        or (total_t < -total_t_crit and total_delta_pct < -max_total_regress_pct)
    )

    if not bool(harness_result.get("parity_ok")):
        return False, "T0_FAILED", stage_speedup, stage_delta_pct, total_speedup, total_delta_pct

    if (
        stage_sig
        and stage_speedup > 1.0
        and stage_delta_pct >= min_stage_gain_pct
        and not total_sig_regress
    ):
        return True, "T0_WIN_PROVISIONAL", stage_speedup, stage_delta_pct, total_speedup, total_delta_pct

    if stage_sig_regress or total_sig_regress:
        return False, "T0_KILLED", stage_speedup, stage_delta_pct, total_speedup, total_delta_pct

    return False, "T0_NEUTRAL_NO_GAIN", stage_speedup, stage_delta_pct, total_speedup, total_delta_pct


def compute_calibration_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact 2x2 confusion counts and agreement rates over calibrated hypothesis records."""
    counts = {"true_reject": 0, "false_reject": 0, "true_accept": 0, "false_accept": 0}
    for rec in records:
        outcome = str(rec["calibration_outcome"])
        if outcome not in counts:
            raise ValueError(f"Unknown calibration_outcome={outcome!r}")
        counts[outcome] += 1

    total = len(records)
    agreements = counts["true_reject"] + counts["true_accept"]
    disagreements = counts["false_reject"] + counts["false_accept"]
    rej_total = counts["true_reject"] + counts["false_reject"]
    acc_total = counts["true_accept"] + counts["false_accept"]

    return {
        "total_calibrated": total,
        "agreements": agreements,
        "disagreements": disagreements,
        "agreement_rate": round(agreements / total, 4) if total > 0 else None,
        "confusion": counts,
        "judge_rejections_measured": rej_total,
        "rejection_agreement_rate": round(counts["true_reject"] / rej_total, 4) if rej_total > 0 else None,
        "false_reject_rate": round(counts["false_reject"] / rej_total, 4) if rej_total > 0 else None,
        "judge_approvals_measured": acc_total,
        "approval_agreement_rate": round(counts["true_accept"] / acc_total, 4) if acc_total > 0 else None,
        "false_accept_rate": round(counts["false_accept"] / acc_total, 4) if acc_total > 0 else None,
    }


def _replace_once(src: str, target: str, replacement: str, label: str) -> str:
    n = src.count(target)
    if n != 1:
        raise RuntimeError(f"Expected exactly 1 occurrence of anchor {label!r}, found {n}")
    return src.replace(target, replacement, 1)


def apply_patch_hyp_112(c_src: str) -> str:
    """Faithfully apply `hyp_cpu16_shared_bpe_tokenize_112` to `hbpe_bpe_core.c`.

    Replaces runtime-length `memcpy(&key_or_hash, piece, plen)` in `encode_bytelevel_piece`
    and `encode_gemma_chunk` with a strict-aliasing-safe constant-size load helper
    `pack_small_piece_key(p, len)` (supporting `len` in `[1, 8]` so length-1 Gemma chunks
    remain exact), and replaces small multi-token `hbpe_memcpy` in `cache_emit_hit`
    (`out_count <= 8`) with constant 4-byte `memcpy` loads.
    """
    old_emit = (
        "static inline int cache_emit_hit(hbpe_worker_scratch_t *sc, const hbpe_cache_slot_t *slot, id_vec_t *out) {\n"
        "    if (slot->out_count == 1) {\n"
        "        if (out->len < out->cap || hbpe_id_vec_reserve(out, 1)) {\n"
        "            out->buf[out->len++] = (int32_t)slot->out_off;\n"
        "            return 1;\n"
        "        }\n"
        "        return 0;\n"
        "    }\n"
        "    if (!hbpe_id_vec_reserve(out, slot->out_count)) return 0;\n"
        "    hbpe_memcpy(out->buf + out->len, sc->arena + slot->out_off, (size_t)slot->out_count * sizeof(int32_t));\n"
        "    out->len += slot->out_count;\n"
        "    return 1;\n"
        "}"
    )
    new_emit = (
        "static inline uint64_t pack_small_piece_key(const uint8_t *p, size_t len) {\n"
        "    if (len >= 4) {\n"
        "        uint32_t lo = 0, hi = 0;\n"
        "        memcpy(&lo, p, 4);\n"
        "        memcpy(&hi, p + (len - 4), 4);\n"
        "        return (uint64_t)lo | ((uint64_t)hi << 32);\n"
        "    }\n"
        "    if (len >= 2) {\n"
        "        uint16_t lo = 0;\n"
        "        memcpy(&lo, p, 2);\n"
        "        return (uint64_t)lo | ((uint64_t)p[len - 1] << 16);\n"
        "    }\n"
        "    return (uint64_t)p[0];\n"
        "}\n"
        "\n"
        "static inline int cache_emit_hit(hbpe_worker_scratch_t *sc, const hbpe_cache_slot_t *slot, id_vec_t *out) {\n"
        "    uint16_t cnt = slot->out_count;\n"
        "    if (cnt == 1) {\n"
        "        if (out->len < out->cap || hbpe_id_vec_reserve(out, 1)) {\n"
        "            out->buf[out->len++] = (int32_t)slot->out_off;\n"
        "            return 1;\n"
        "        }\n"
        "        return 0;\n"
        "    }\n"
        "    if (!hbpe_id_vec_reserve(out, cnt)) return 0;\n"
        "    const uint8_t *src = sc->arena + slot->out_off;\n"
        "    int32_t *dst = out->buf + out->len;\n"
        "    if (cnt <= 8) {\n"
        "        for (uint16_t i = 0; i < cnt; i++) {\n"
        "            int32_t v = 0;\n"
        "            memcpy(&v, src + (size_t)i * sizeof(int32_t), sizeof(int32_t));\n"
        "            dst[i] = v;\n"
        "        }\n"
        "    } else {\n"
        "        hbpe_memcpy(dst, src, (size_t)cnt * sizeof(int32_t));\n"
        "    }\n"
        "    out->len += cnt;\n"
        "    return 1;\n"
        "}"
    )
    out = _replace_once(c_src, old_emit, new_emit, "hyp_112:cache_emit_hit")
    out = _replace_once(
        out,
        "        if (plen <= 8) {\n            memcpy(&key_or_hash, piece, plen);",
        "        if (plen <= 8) {\n            key_or_hash = pack_small_piece_key(piece, plen);",
        "hyp_112:encode_bytelevel_piece",
    )
    out = _replace_once(
        out,
        "        if (clen <= 8) {\n            memcpy(&key_or_hash, chunk, clen);",
        "        if (clen <= 8) {\n            key_or_hash = pack_small_piece_key(chunk, clen);",
        "hyp_112:encode_gemma_chunk",
    )
    return out


def apply_patch_hyp_33(c_src: str) -> str:
    """Faithfully apply `hyp_cpu_tok_batching_and_arrow_33` to `hbpe_bpe_batch.c`.

    Replaces mutex-guarded `CHUNK=256` claiming in `tok_phase1_worker` with cache-line-isolated
    atomic `__atomic_fetch_add` (portable mutex fallback + single-thread fast path), adaptive
    grain `clamp(num_rows / (num_threads * 16), 256, 4096)`, and synchronized atomic failure
    propagation.
    """
    old_struct = (
        "    pthread_mutex_t lock;\n"
        "    int64_t next_row;\n"
        "    int32_t failed;\n"
        "\n"
        "    uint8_t *row_status;\n"
        "    uint8_t *row_tid;\n"
        "    size_t *row_local_off;\n"
        "    int64_t *row_len;\n"
        "\n"
        "    id_vec_t *thread_vecs;\n"
        "\n"
        "    int64_t *out_offsets64;\n"
        "    int32_t *flat_ids;\n"
        "} tok_ctx_t;"
    )
    new_struct = (
        "    int64_t grain;\n"
        "    uint8_t *row_status;\n"
        "    uint8_t *row_tid;\n"
        "    size_t *row_local_off;\n"
        "    int64_t *row_len;\n"
        "    id_vec_t *thread_vecs;\n"
        "    int64_t *out_offsets64;\n"
        "    int32_t *flat_ids;\n"
        "\n"
        "    uint8_t _pad_claim0[64];\n"
        "    pthread_mutex_t lock;\n"
        "    int64_t next_row;\n"
        "    int32_t failed;\n"
        "    uint8_t _pad_claim1[64];\n"
        "} tok_ctx_t;\n"
        "\n"
        "static inline int32_t tok_load_failed(tok_ctx_t *ctx) {\n"
        "#if defined(__GNUC__) || defined(__clang__)\n"
        "    return __atomic_load_n(&ctx->failed, __ATOMIC_ACQUIRE);\n"
        "#else\n"
        "    pthread_mutex_lock(&ctx->lock);\n"
        "    int32_t f = ctx->failed;\n"
        "    pthread_mutex_unlock(&ctx->lock);\n"
        "    return f;\n"
        "#endif\n"
        "}\n"
        "\n"
        "static inline void tok_set_failed(tok_ctx_t *ctx) {\n"
        "#if defined(__GNUC__) || defined(__clang__)\n"
        "    __atomic_store_n(&ctx->failed, 1, __ATOMIC_RELEASE);\n"
        "#else\n"
        "    pthread_mutex_lock(&ctx->lock);\n"
        "    ctx->failed = 1;\n"
        "    pthread_mutex_unlock(&ctx->lock);\n"
        "#endif\n"
        "}\n"
        "\n"
        "static inline int64_t tok_claim_chunk(tok_ctx_t *ctx, int64_t grain) {\n"
        "    if (ctx->num_threads == 1) {\n"
        "        int64_t s = ctx->next_row;\n"
        "        if (s >= ctx->num_rows) return ctx->num_rows;\n"
        "        int64_t rem = ctx->num_rows - s;\n"
        "        ctx->next_row = s + (rem < grain ? rem : grain);\n"
        "        return s;\n"
        "    }\n"
        "#if defined(__GNUC__) || defined(__clang__)\n"
        "    return __atomic_fetch_add(&ctx->next_row, grain, __ATOMIC_RELAXED);\n"
        "#else\n"
        "    pthread_mutex_lock(&ctx->lock);\n"
        "    int64_t s = ctx->next_row;\n"
        "    if (s < ctx->num_rows) {\n"
        "        int64_t rem = ctx->num_rows - s;\n"
        "        ctx->next_row = s + (rem < grain ? rem : grain);\n"
        "    }\n"
        "    pthread_mutex_unlock(&ctx->lock);\n"
        "    return s;\n"
        "#endif\n"
        "}"
    )

    old_worker_head = (
        "    if (!hbpe_scratch_init(&sc)) {\n"
        "        pthread_mutex_lock(&ctx->lock);\n"
        "        ctx->failed = 1;\n"
        "        pthread_mutex_unlock(&ctx->lock);\n"
        "        hbpe_scratch_free(&sc);\n"
        "        return NULL;\n"
        "    }\n"
        "    id_vec_t *vec = &ctx->thread_vecs[tid];\n"
        "    size_t init_cap = hbpe_worker_vec_initial_cap(ctx->num_rows, ctx->num_threads);\n"
        "    if (!hbpe_id_vec_reserve(vec, init_cap)) {\n"
        "        pthread_mutex_lock(&ctx->lock);\n"
        "        ctx->failed = 1;\n"
        "        pthread_mutex_unlock(&ctx->lock);\n"
        "        hbpe_scratch_free(&sc);\n"
        "        return NULL;\n"
        "    }\n"
        "    const int64_t CHUNK = 256;\n"
        "\n"
        "    for (;;) {\n"
        "        int64_t start_r = 0;\n"
        "        pthread_mutex_lock(&ctx->lock);\n"
        "        if (ctx->failed || ctx->next_row >= ctx->num_rows) {\n"
        "            pthread_mutex_unlock(&ctx->lock);\n"
        "            break;\n"
        "        }\n"
        "        start_r = ctx->next_row;\n"
        "        ctx->next_row = (start_r + CHUNK < ctx->num_rows) ? (start_r + CHUNK) : ctx->num_rows;\n"
        "        pthread_mutex_unlock(&ctx->lock);\n"
        "\n"
        "        int64_t end_r = (start_r + CHUNK < ctx->num_rows) ? (start_r + CHUNK) : ctx->num_rows;"
    )
    new_worker_head = (
        "    if (!hbpe_scratch_init(&sc)) {\n"
        "        tok_set_failed(ctx);\n"
        "        hbpe_scratch_free(&sc);\n"
        "        return NULL;\n"
        "    }\n"
        "    id_vec_t *vec = &ctx->thread_vecs[tid];\n"
        "    size_t init_cap = hbpe_worker_vec_initial_cap(ctx->num_rows, ctx->num_threads);\n"
        "    if (!hbpe_id_vec_reserve(vec, init_cap)) {\n"
        "        tok_set_failed(ctx);\n"
        "        hbpe_scratch_free(&sc);\n"
        "        return NULL;\n"
        "    }\n"
        "    const int64_t grain = ctx->grain;\n"
        "\n"
        "    for (;;) {\n"
        "        if (tok_load_failed(ctx)) break;\n"
        "        int64_t start_r = tok_claim_chunk(ctx, grain);\n"
        "        if (start_r >= ctx->num_rows) break;\n"
        "        int64_t rem = ctx->num_rows - start_r;\n"
        "        int64_t end_r = start_r + (rem < grain ? rem : grain);"
    )

    old_fail = (
        "            if (!ok) {\n"
        "                pthread_mutex_lock(&ctx->lock);\n"
        "                ctx->failed = 1;\n"
        "                pthread_mutex_unlock(&ctx->lock);\n"
        "                hbpe_scratch_free(&sc);\n"
        "                return NULL;\n"
        "            }"
    )
    new_fail = (
        "            if (!ok) {\n"
        "                tok_set_failed(ctx);\n"
        "                hbpe_scratch_free(&sc);\n"
        "                return NULL;\n"
        "            }"
    )

    old_init = (
        "    ctx.num_threads = num_threads;\n"
        "    pthread_mutex_init(&ctx.lock, NULL);"
    )
    new_init = (
        "    ctx.num_threads = num_threads;\n"
        "    int64_t grain = num_rows / ((int64_t)num_threads * 16);\n"
        "    if (grain < 256) grain = 256;\n"
        "    if (grain > 4096) grain = 4096;\n"
        "    ctx.grain = grain;\n"
        "    pthread_mutex_init(&ctx.lock, NULL);"
    )

    old_spawn_fail = (
        "        if (pthread_create(&threads[t], NULL, tok_phase1_worker, &wargs[t]) != 0) {\n"
        "            pthread_mutex_lock(&ctx.lock);\n"
        "            ctx.failed = 1;\n"
        "            pthread_mutex_unlock(&ctx.lock);\n"
        "            break;\n"
        "        }"
    )
    new_spawn_fail = (
        "        if (pthread_create(&threads[t], NULL, tok_phase1_worker, &wargs[t]) != 0) {\n"
        "            tok_set_failed(&ctx);\n"
        "            break;\n"
        "        }"
    )

    out = _replace_once(c_src, old_struct, new_struct, "hyp_33:tok_ctx_t")
    out = _replace_once(out, old_worker_head, new_worker_head, "hyp_33:tok_phase1_worker_claim")
    out = _replace_once(out, old_fail, new_fail, "hyp_33:tok_phase1_worker_fail")
    out = _replace_once(out, old_init, new_init, "hyp_33:ctx_grain_init")
    out = _replace_once(out, old_spawn_fail, new_spawn_fail, "hyp_33:spawn_fail")
    return out


LIVE_REJECTION_SPECS: list[dict[str, Any]] = [
    {
        "hypothesis_id": "hyp_cpu16_shared_bpe_tokenize_112",
        "rel_path": "halo/data/pipeline/native_bpe/csrc/hbpe_bpe_core.c",
        "target_stage": "tokenize_batch_ms",
        "patch_fn": apply_patch_hyp_112,
        "patch_summary": (
            "Added strict-aliasing-safe constant-size pack_small_piece_key(p, len) for len in [1, 8] "
            "in encode_bytelevel_piece and encode_gemma_chunk, plus constant 4-byte memcpy loop for "
            "out_count <= 8 in cache_emit_hit."
        ),
    },
    {
        "hypothesis_id": "hyp_cpu_tok_batching_and_arrow_33",
        "rel_path": "halo/data/pipeline/native_bpe/csrc/hbpe_bpe_batch.c",
        "target_stage": "tokenize_batch_ms",
        "patch_fn": apply_patch_hyp_33,
        "patch_summary": (
            "Replaced mutex-guarded CHUNK=256 claiming in tok_phase1_worker with cache-line-isolated "
            "__atomic_fetch_add, adaptive grain clamp(num_rows/(num_threads*16), 256, 4096), and "
            "atomic failure synchronization."
        ),
    },
]


@contextlib.contextmanager
def detached_worktree(halo_repo: Path, ref: str, wt_base: Path, tag: str) -> Iterator[Path]:
    """Create a temporary detached git worktree under `wt_base` and ALWAYS remove it cleanly on exit."""
    wt_base.mkdir(parents=True, exist_ok=True)
    wt_path = wt_base / f"tmp_ar_cal_{tag}_{uuid.uuid4().hex[:8]}"
    res = subprocess.run(
        ["git", "-C", str(halo_repo), "worktree", "add", "--detach", str(wt_path), ref],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"git worktree add failed for {ref}: {res.stderr.strip()}")
    try:
        yield wt_path
    finally:
        rm = subprocess.run(
            ["git", "-C", str(halo_repo), "worktree", "remove", "--force", str(wt_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if rm.returncode != 0 and wt_path.exists():
            shutil.rmtree(wt_path, ignore_errors=True)
        subprocess.run(
            ["git", "-C", str(halo_repo), "worktree", "prune"],
            capture_output=True,
            text=True,
            check=False,
        )


def _infer_target_stage_from_atom(atom_id: str) -> str:
    aid = atom_id.lower()
    if "cold_compile" in aid:
        return "cold_compile_ms"
    if "bfd_pack" in aid or "pack" in aid:
        return "pack_bfd_ms"
    if "load" in aid:
        return "load_tokenizer_ms"
    if "snappy" in aid:
        return "snappy_ms"
    if "bpe" in aid or "tok" in aid:
        return "tokenize_batch_ms"
    return "total_ms"


def load_db_judged_hypotheses_ro(db_path: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Read judged hypotheses and all already-measured empirical T0 verdicts from `memory.db` (strictly READ-ONLY)."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        judged_meta: dict[str, dict[str, Any]] = {}
        for row in conn.execute(
            """
            SELECT h.id, h.atom_id, h.title, h.status, h.target_file, h.judge_call_id,
                   h.judge_provider, h.stage_gain_pct, h.confidence,
                   p.model AS judge_model, p.evidence_summary AS judge_evidence
            FROM hypotheses h
            JOIN provider_calls p ON h.judge_call_id = p.id
            WHERE h.judge_call_id IS NOT NULL
            ORDER BY h.id
            """
        ):
            parsed = parse_judge_decision(row["judge_evidence"])
            judged_meta[row["id"]] = {
                "hypothesis_id": row["id"],
                "atom_id": row["atom_id"],
                "lane_group": "cpu16" if "cpu" in row["id"].lower() or "cpu" in row["atom_id"].lower() else "gpu",
                "title": row["title"],
                "db_status": row["status"],
                "target_file": row["target_file"],
                "judge_call_id": row["judge_call_id"],
                "judge_provider": row["judge_provider"],
                "judge_model": row["judge_model"],
                "judge_approved": parsed["approve"],
                "judge_adjusted_stage_gain_pct": parsed["adjusted_stage_gain_pct"],
                "judge_confidence": parsed["adjusted_confidence"],
                "judge_critique_excerpt": parsed["critique"][:280],
            }

        # Pull latest empirically measured experiment per judged hypothesis (exclude lint-only synth rows)
        latest_exp: dict[str, dict[str, Any]] = {}
        for row in conn.execute(
            """
            SELECT e.id, e.hypothesis_id, e.atom_id, e.tier, e.verdict, e.delta_pct,
                   e.passed_correctness, e.correctness, e.baseline_val, e.result_val,
                   e.paired_stats_json, e.created_at
            FROM experiments e
            JOIN hypotheses h ON e.hypothesis_id = h.id
            WHERE h.judge_call_id IS NOT NULL
              AND e.verdict IN ('T0_WIN_PROVISIONAL', 'T0_WIN', 'PROVISIONAL_WIN', 'WIN',
                                'T0_KILLED', 'T0_NEUTRAL_NO_GAIN', 'T0_FAILED', 'VOID_NUMERICS')
            ORDER BY e.created_at ASC, e.id ASC
            """
        ):
            latest_exp[row["hypothesis_id"]] = dict(row)

        db_records: list[dict[str, Any]] = []
        for hyp_id, exp in sorted(latest_exp.items()):
            meta = judged_meta.get(hyp_id)
            if not meta or meta["judge_approved"] is None:
                continue
            target_stage = _infer_target_stage_from_atom(meta["atom_id"])
            paired_stats_obj: dict[str, Any] = {}
            try:
                paired_stats_obj = json.loads(exp.get("paired_stats_json") or "{}")
            except json.JSONDecodeError:
                paired_stats_obj = {}

            st_entry = paired_stats_obj.get(target_stage) if isinstance(paired_stats_obj, dict) else None
            tot_entry = paired_stats_obj.get("total_ms") if isinstance(paired_stats_obj, dict) else None
            delta_pct = float(exp["delta_pct"]) if exp["delta_pct"] is not None else 0.0

            stage_speedup = float(st_entry["speedup"]) if isinstance(st_entry, dict) and "speedup" in st_entry else round(1.0 / max(1.0 - delta_pct / 100.0, 1e-6), 4)
            stage_delta_pct = float(st_entry["delta_pct"]) if isinstance(st_entry, dict) and "delta_pct" in st_entry else delta_pct
            total_speedup = float(tot_entry["speedup"]) if isinstance(tot_entry, dict) and "speedup" in tot_entry else round(1.0 / max(1.0 - delta_pct / 100.0, 1e-6), 4)
            total_delta_pct = float(tot_entry["delta_pct"]) if isinstance(tot_entry, dict) and "delta_pct" in tot_entry else delta_pct

            verdict = str(exp["verdict"])
            parity_ok = bool(exp["passed_correctness"])
            empirical_win = (verdict in EMPIRICAL_VERDICTS_WIN) and parity_ok
            outcome = classify_judge_outcome(judge_approved=bool(meta["judge_approved"]), empirical_win=empirical_win)

            db_records.append(
                {
                    **meta,
                    "source": "memory_db_t0_verdict",
                    "experiment_id": exp["id"],
                    "tier": exp["tier"],
                    "target_stage": target_stage,
                    "measured_stage_speedup": round(stage_speedup, 4),
                    "measured_stage_delta_pct": round(stage_delta_pct, 3),
                    "measured_total_speedup": round(total_speedup, 4),
                    "measured_total_delta_pct": round(total_delta_pct, 3),
                    "parity_ok": parity_ok,
                    "correctness_note": exp["correctness"],
                    "empirical_verdict": verdict,
                    "empirical_win": empirical_win,
                    "calibration_outcome": outcome,
                    "judge_agreed": outcome in ("true_reject", "true_accept"),
                    "paired_by_stage": paired_stats_obj if paired_stats_obj else None,
                }
            )
        return judged_meta, db_records
    finally:
        conn.close()


def measure_warm_tokenize_stage_paired(
    base_wt: Path,
    cand_wt: Path,
    *,
    num_rows: int = 40000,
    num_threads: int = 16,
    pretok_mode: str = "o200k",
    warm_repeats: int = 15,
) -> tuple[dict[str, Any], bool]:
    """Run high-repeat interleaved warm-library `hbpe_tokenize_batch` timing free of compile-burst jitter."""
    compiler = harness._find_compiler()
    with tempfile.TemporaryDirectory(prefix="ar_cal_warm_") as td:
        tok_p = harness.build_synthetic_bpe_tokenizer_json(
            Path(td) / "tokenizer.json",
            num_merges=16384,
            pretok_mode=pretok_mode,
        )
        eos_id = json.loads(tok_p.read_text(encoding="utf-8"))["added_tokens"][0]["id"]
        corpus_bytes, corpus_offsets = harness.build_deterministic_corpus(num_rows=num_rows)
        c_data = (ctypes.c_uint8 * len(corpus_bytes)).from_buffer_copy(corpus_bytes)
        c_offs = (ctypes.c_int64 * len(corpus_offsets))(*corpus_offsets)
        n_rows = len(corpus_offsets) - 1

        blib, btmp, _, _ = harness.compile_and_load_native_bpe(base_wt, compiler=compiler, werror=True)
        clib, ctmp, _, _ = harness.compile_and_load_native_bpe(cand_wt, compiler=compiler, werror=True)
        err = ctypes.create_string_buffer(512)
        btok = blib.hbpe_load_tokenizer(str(tok_p).encode("utf-8"), num_threads, err, 512)
        ctok = clib.hbpe_load_tokenizer(str(tok_p).encode("utf-8"), num_threads, err, 512)
        try:
            if not btok or not ctok:
                raise RuntimeError("hbpe_load_tokenizer failed in warm stage calibration")

            def _run_once(lib: ctypes.CDLL, tok_ptr: int, capture_sha: bool) -> tuple[float, str | None]:
                t0 = time.perf_counter()
                res_p = lib.hbpe_tokenize_batch(
                    tok_ptr, None, ctypes.byref(c_offs), ctypes.byref(c_data),
                    0, n_rows, 1, 4096, eos_id, 1, num_threads, 1,
                )
                dt = (time.perf_counter() - t0) * 1000.0
                if not res_p or res_p.contents.err != 0:
                    raise RuntimeError("hbpe_tokenize_batch failed in warm stage calibration")
                sha: str | None = None
                if capture_sha:
                    tr = res_p.contents
                    ids_b = ctypes.string_at(tr.flat_ids, int(tr.total_tokens) * 4)
                    sha = hashlib.sha256(ids_b).hexdigest()[:16]
                lib.hbpe_free_tok_result(res_p, 1)
                return dt, sha

            # Warm up both libraries equally
            _, base_sha = _run_once(blib, btok, capture_sha=True)
            _, cand_sha = _run_once(clib, ctok, capture_sha=True)
            for _ in range(2):
                _run_once(blib, btok, capture_sha=False)
                _run_once(clib, ctok, capture_sha=False)

            base_ms: list[float] = []
            cand_ms: list[float] = []
            for i in range(warm_repeats):
                if i % 2 == 0:
                    b_dt, _ = _run_once(blib, btok, capture_sha=False)
                    c_dt, _ = _run_once(clib, ctok, capture_sha=False)
                else:
                    c_dt, _ = _run_once(clib, ctok, capture_sha=False)
                    b_dt, _ = _run_once(blib, btok, capture_sha=False)
                base_ms.append(b_dt)
                cand_ms.append(c_dt)
            return paired_stats(base_ms, cand_ms), (base_sha == cand_sha)
        finally:
            if btok:
                blib.hbpe_free_tokenizer(btok)
            if ctok:
                clib.hbpe_free_tokenizer(ctok)
            btmp.cleanup()
            ctmp.cleanup()


def measure_live_cpu16_rejection(
    spec: dict[str, Any],
    meta: dict[str, Any],
    *,
    base_wt: Path,
    halo_repo: Path,
    wt_base: Path,
    base_ref: str,
    repeats: int,
    num_rows: int,
    num_threads: int,
    pretok_mode: str,
    warm_repeats: int = 15,
) -> dict[str, Any]:
    """Apply a faithful C99 patch in an isolated detached worktree and measure paired interleaved T0 vs `base_wt`."""
    hyp_id = spec["hypothesis_id"]
    rel_path = spec["rel_path"]
    target_stage = spec["target_stage"]
    patch_fn: Callable[[str], str] = spec["patch_fn"]

    with detached_worktree(halo_repo, base_ref, wt_base, tag=hyp_id[-12:]) as cand_wt:
        target_file = cand_wt / rel_path
        orig_src = target_file.read_text(encoding="utf-8")
        patched_src = patch_fn(orig_src)
        target_file.write_text(patched_src, encoding="utf-8")

        diff_res = subprocess.run(
            ["git", "-C", str(cand_wt), "diff", "--stat"],
            capture_output=True,
            text=True,
            check=False,
        )
        t0_res = harness.run_paired_cpu16_t0(
            base_wt,
            cand_wt,
            repeats=repeats,
            num_rows=num_rows,
            num_threads=num_threads,
            pretok_mode=pretok_mode,
        )
        warm_stats: dict[str, Any] | None = None
        warm_parity_ok = True
        if target_stage == "tokenize_batch_ms" and warm_repeats > 0:
            warm_stats, warm_parity_ok = measure_warm_tokenize_stage_paired(
                base_wt,
                cand_wt,
                num_rows=num_rows,
                num_threads=num_threads,
                pretok_mode=pretok_mode,
                warm_repeats=warm_repeats,
            )

    full_parity_ok = bool(t0_res["parity_ok"]) and warm_parity_ok
    t0_for_eval = dict(t0_res, parity_ok=full_parity_ok)
    empirical_win, verdict, st_spd, st_delta, tot_spd, tot_delta = evaluate_empirical_t0_win(
        t0_for_eval,
        target_stage=target_stage,
        min_stage_gain_pct=2.0 if warm_stats is not None else 1.0,
        warm_stage_stats=warm_stats,
    )
    judge_approved = bool(meta["judge_approved"])
    outcome = classify_judge_outcome(judge_approved=judge_approved, empirical_win=empirical_win)

    return {
        **meta,
        "source": "live_cpu16_t0_calibration",
        "experiment_id": f"cal_t0_{hyp_id}",
        "tier": "T0",
        "target_stage": target_stage,
        "patch_summary": spec["patch_summary"],
        "diff_stat": diff_res.stdout.strip(),
        "measured_stage_speedup": round(st_spd, 4),
        "measured_stage_delta_pct": round(st_delta, 3),
        "measured_stage_source": f"warm_interleaved_{warm_repeats}x" if warm_stats is not None else f"cold_harness_{repeats}x",
        "measured_total_speedup": round(tot_spd, 4),
        "measured_total_delta_pct": round(tot_delta, 3),
        "parity_ok": full_parity_ok,
        "correctness_note": "BIT_EXACT_SHA256_PASS" if full_parity_ok else "SHA256_PARITY_MISMATCH",
        "empirical_verdict": verdict,
        "empirical_win": empirical_win,
        "calibration_outcome": outcome,
        "judge_agreed": outcome in ("true_reject", "true_accept"),
        "base_medians_ms": t0_res["base_medians_ms"],
        "cand_medians_ms": t0_res["cand_medians_ms"],
        "base_digests": t0_res["base_digests"],
        "cand_digests": t0_res["cand_digests"],
        "paired_by_stage": t0_res["paired_by_stage"],
        "warm_target_stage_paired": warm_stats,
    }


def run_calibration(
    *,
    halo_repo: Path = DEFAULT_HALO_REPO,
    wt_base: Path = DEFAULT_WORKTREE_BASE,
    memory_db: Path = DEFAULT_MEMORY_DB,
    base_ref: str = DEFAULT_BASE_REF,
    repeats: int = 5,
    num_rows: int = 40000,
    num_threads: int = 16,
    pretok_mode: str = "o200k",
    warm_repeats: int = 15,
) -> dict[str, Any]:
    """Run live CPU16 rejection calibration and merge with read-only `memory.db` measured T0 verdicts."""
    judged_meta, db_records = load_db_judged_hypotheses_ro(memory_db)

    live_records: list[dict[str, Any]] = []
    with detached_worktree(halo_repo, base_ref, wt_base, tag="base") as base_wt:
        for spec in LIVE_REJECTION_SPECS:
            hyp_id = spec["hypothesis_id"]
            if hyp_id not in judged_meta:
                raise RuntimeError(f"Expected hypothesis {hyp_id!r} with judge_call_id in {memory_db}")
            rec = measure_live_cpu16_rejection(
                spec,
                judged_meta[hyp_id],
                base_wt=base_wt,
                halo_repo=halo_repo,
                wt_base=wt_base,
                base_ref=base_ref,
                repeats=repeats,
                num_rows=num_rows,
                num_threads=num_threads,
                pretok_mode=pretok_mode,
                warm_repeats=warm_repeats,
            )
            live_records.append(rec)

    live_ids = {r["hypothesis_id"] for r in live_records}
    all_records = live_records + [r for r in db_records if r["hypothesis_id"] not in live_ids]
    cpu16_records = [r for r in all_records if r["lane_group"] == "cpu16"]
    rejection_records = [r for r in all_records if not r["judge_approved"]]

    all_db_rejections = [h for h in judged_meta.values() if h["judge_approved"] is False]
    unmeasured_gpu_rejections = sorted(
        h["hypothesis_id"]
        for h in all_db_rejections
        if h["hypothesis_id"] not in {r["hypothesis_id"] for r in all_records}
    )

    # Verify Halo main checkout is completely spotless after worktree cleanup
    status_res = subprocess.run(
        ["git", "-C", str(halo_repo), "status", "--short"],
        capture_output=True,
        text=True,
        check=False,
    )
    halo_status_clean = (status_res.returncode == 0) and (status_res.stdout.strip() == "")

    summary_all = compute_calibration_metrics(all_records)
    summary_cpu16 = compute_calibration_metrics(cpu16_records)
    summary_rejections = compute_calibration_metrics(rejection_records)

    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_ref": base_ref,
        "memory_db_read_only": str(memory_db),
        "halo_main_checkout_clean": halo_status_clean,
        "harness_config": {
            "repeats": repeats,
            "warm_repeats": warm_repeats,
            "num_rows": num_rows,
            "num_threads": num_threads,
            "pretok_mode": pretok_mode,
        },
        "summary_all": summary_all,
        "summary_cpu16": summary_cpu16,
        "summary_judge_rejections_only": summary_rejections,
        "s3_r4_status": {
            "cpu16_judge_rejections_in_db": sum(1 for h in all_db_rejections if h["lane_group"] == "cpu16"),
            "cpu16_judge_rejections_measured": sum(1 for r in rejection_records if r["lane_group"] == "cpu16"),
            "total_judge_rejections_measured": summary_rejections["total_calibrated"],
            "s3_r4_target_rejections": 3,
            "unmeasured_gpu_judge_rejections_pending_gpu_slot": unmeasured_gpu_rejections,
        },
        "records": all_records,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Calibrate judge rejections against empirical CPU16 T0 paired measurements")
    p.add_argument("--halo-repo", default=str(DEFAULT_HALO_REPO))
    p.add_argument("--wt-base", default=str(DEFAULT_WORKTREE_BASE))
    p.add_argument("--memory-db", default=str(DEFAULT_MEMORY_DB))
    p.add_argument("--base-ref", default=DEFAULT_BASE_REF)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--warm-repeats", type=int, default=15)
    p.add_argument("--num-rows", type=int, default=40000)
    p.add_argument("--num-threads", type=int, default=16)
    p.add_argument("--pretok-mode", choices=("o200k", "cl100k", "mistral"), default="o200k")
    p.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    args = p.parse_args()

    report = run_calibration(
        halo_repo=Path(args.halo_repo),
        wt_base=Path(args.wt_base),
        memory_db=Path(args.memory_db),
        base_ref=args.base_ref,
        repeats=args.repeats,
        warm_repeats=args.warm_repeats,
        num_rows=args.num_rows,
        num_threads=args.num_threads,
        pretok_mode=args.pretok_mode,
    )
    txt = json.dumps(report, indent=2)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
