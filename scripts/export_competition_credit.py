#!/usr/bin/env python3
"""Export Phase 3 competition credit artifacts strictly read-only from memory.db.

Generates three artifacts in `--out-dir` (default:
`./artifacts/credit_pack/`):
  1. `partner_tracks_manifest_draft.json` (T18): verified competition partner usage only.
  2. `platforms_used_and_scoreboard.md` (T20): DB-derived honest writeup & scoreboard.
  3. `trajectories_secret_scan.json` (T19 prep): secret/IP/port/key audit across
     artifacts and git-tracked engine files.

Optional `--pack-clean-tar <out.tar.gz>` bundles ONLY 0-hit secret-free verified
reports plus `partner_tracks_manifest_draft.json` and `platforms_used_and_scoreboard.md`.

STRICT SAFETY: `memory.db` is ALWAYS opened read-only via SQLite URI `?mode=ro`
with `PRAGMA query_only = ON`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import tarfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Official Halo competition partner best-use slugs (Halo README.md).
ALLOWED_COMPETITION_PARTNERS: frozenset[str] = frozenset(
    {"modal", "baseten", "nebius", "openrouter", "firecrawl", "lovable", "white-circle"}
)

# Providers that are strictly non-partner tools and MUST NEVER appear in partner_tracks,
# even if legacy DB rows mislabeled their partner_track column.
NON_PARTNER_PROVIDERS: frozenset[str] = frozenset(
    {
        "tavily",
        "local_splash",
        "splash",
        "local_fleet",
        "openai",
        "codex",
        "claude",
        "agy",
        "local",
    }
)

NON_PARTNER_TRACK_LABELS: frozenset[str] = frozenset(
    {
        "tavily_search",
        "web_search",
        "local_splash",
        "local_fleet",
        "independent_judge",
        "independent_judge_direct",
    }
)

_BINARY_SUFFIXES: frozenset[str] = frozenset(
    {
        ".pyc",
        ".pyo",
        ".bundle",
        ".db",
        ".db-wal",
        ".db-shm",
        ".so",
        ".dylib",
        ".o",
        ".a",
        ".bin",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".pdf",
        ".tar",
        ".gz",
        ".tgz",
        ".zip",
        ".whl",
        ".parquet",
        ".pt",
        ".pth",
        ".safetensors",
    }
)

_HYP_IN_QUERY_RE = re.compile(r"HYPOTHESIS\s*\(([^)]+)\)")
_GEOMEAN_RE = re.compile(r"\bgeomean\s*=\s*(\d+\.\d+)x\b", re.IGNORECASE)
_POINT_SPEEDUP_RE = re.compile(
    r"\b(\d+(?:k\d+|x(?:\d+|max)))\s*=\s*(\d+\.\d+)x(?:\s+(outside noise|raw))?",
    re.IGNORECASE,
)

# Secret-scan rules (raw secret values are NEVER written verbatim into scan reports).
_IPV4_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])"
    r"(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r"(?![A-Za-z0-9_.-])"
)

SECRET_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "raw_ip_private",
        "Raw private RFC-1918 IPv4 address (10.x / 172.16-31.x / 192.168/16)",
        re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"),
    ),
    (
        "raw_ip_other",
        "Other non-loopback raw IPv4 address",
        _IPV4_RE,
    ),
    (
        "ssh_port",
        "Non-standard SSH port flag or assignment",
        re.compile(r"(?:(?:-p|port\s*[=:])\s*)(?:[1-9]\d{3,4})\b", re.IGNORECASE),
    ),
    (
        "api_key_sk",
        "API key with sk- prefix",
        re.compile(r"\bsk-(?:or-v1-|proj-|ant-|live-|test-)?[A-Za-z0-9_-]{8,}\b"),
    ),
    (
        "api_key_tvly",
        "Tavily API key (tvly- prefix)",
        re.compile(r"\btvly-[A-Za-z0-9_-]{6,}\b"),
    ),
    (
        "api_key_fc",
        "Firecrawl API key (fc- prefix)",
        re.compile(r"\bfc-[A-Za-z0-9_-]{6,}\b"),
    ),
    (
        "api_key_aiza",
        "Google API key (AIza prefix)",
        re.compile(r"\bAIza[0-9A-Za-z_-]{12,}\b"),
    ),
    (
        "api_key_ghp",
        "GitHub personal access token (ghp_ prefix)",
        re.compile(r"\bghp_[A-Za-z0-9]{12,}\b"),
    ),
    (
        "bearer_token",
        "HTTP Bearer credential token",
        re.compile(
            r"Bearer\s+(?!(?:resource_metadata|realm|error|scope)\b)"
            r"(?=[A-Za-z0-9._+/=-]*(?:[0-9._+/=-]|[A-Z]))"
            r"[A-Za-z0-9._+/=-]{8,}"
        ),
    ),
    (
        "ssh_private_key_path",
        "Private SSH key filename reference",
        re.compile(r"\b(?:id_ed25519|id_rsa)\b"),
    ),
    (
        "private_key_block",
        "PEM PRIVATE KEY block header",
        re.compile(r"-----BEGIN\s+[A-Z0-9 ]*PRIVATE KEY-----"),
    ),
)

_LOOPBACK_IPS: frozenset[str] = frozenset({"127.0.0.1", "0.0.0.0"})


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def open_db_readonly(db_path: str | Path) -> sqlite3.Connection:
    """Open SQLite database strictly read-only via URI `?mode=ro` + `PRAGMA query_only=ON`."""
    resolved = Path(db_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"SQLite DB not found: {resolved}")
    uri = f"{resolved.as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    return conn


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    try:
        rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
        return {str(r["name"]) for r in rows}
    except sqlite3.OperationalError:
        return set()


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table,),
    ).fetchone()
    return row is not None


def load_target_cfg_readonly(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        return {}
    text = p.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        try:
            import yaml  # type: ignore

            data = yaml.safe_load(text)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}


def _is_firecrawl_v1_410(row: dict[str, Any]) -> bool:
    prov = str(row.get("provider") or "").lower()
    if prov != "firecrawl":
        return False
    status = str(row.get("status") or "").lower()
    ev = str(row.get("evidence_summary") or "")
    if status == "retired_v1_410":
        return True
    return status != "ok" and ("410" in ev or "/v1/" in ev or "ENDPOINT_REMOVED" in ev)


def _classify_partner(provider: str, raw_partner_track: str) -> tuple[str | None, str, str]:
    """Return `(verified_partner_slug_or_None, normalized_label, exclusion_reason)`.

    Strictly enforces Halo README partner rules:
    - Tavily NEVER maps to `nebius` (Nebius requires Token Factory).
    - `local_splash`, `local_fleet`, direct `openai`, etc. NEVER enter `partner_tracks`.
    - `nebius` ONLY counts when `provider` is explicitly a Nebius Token Factory provider.
    """
    prov = provider.strip().lower()
    raw_pt = raw_partner_track.strip().lower()

    if prov == "tavily":
        return (
            None,
            "tavily_search",
            "Web search tool; NOT Nebius Token Factory (Halo README restricts `nebius` to Nebius Token Factory).",
        )
    if prov in ("local_splash", "splash", "local_fleet") or raw_pt in (
        "local_splash",
        "local_fleet",
    ):
        return (
            None,
            prov or raw_pt,
            "Local/internal inference or routing backend; not an official Halo competition partner track.",
        )
    if prov == "openai":
        return (
            None,
            "openai_direct",
            "Direct OpenAI judge lane is not in Halo's partner best-use list (0 OK direct calls; routed via OpenRouter).",
        )
    if prov in ("openrouter", "openai_via_openrouter"):
        return ("openrouter", "openrouter", "")
    if prov in ("firecrawl", "firecrawl_alexandria"):
        return ("firecrawl", "firecrawl", "")
    if prov.startswith("nebius"):
        return ("nebius", "nebius", "")
    if prov in NON_PARTNER_PROVIDERS or raw_pt in NON_PARTNER_TRACK_LABELS:
        return (None, raw_pt or prov, "Non-partner tool excluded from competition partner_tracks.")
    if raw_pt == "nebius":
        return (
            None,
            prov or "non_nebius_tool",
            "Excluded from `nebius`: provider is not Nebius Token Factory.",
        )
    if raw_pt in ALLOWED_COMPETITION_PARTNERS:
        return (raw_pt, raw_pt, "")
    return (None, raw_pt or prov or "unknown", "Not in official Halo competition partner best-use list.")


def _build_call_linkages(
    conn: sqlite3.Connection,
    calls: list[dict[str, Any]],
) -> tuple[dict[int, set[str]], dict[str, set[str]], dict[str, set[str]]]:
    """Map provider_call_id -> hypothesis_ids, hypothesis_id -> patch_commits, hypothesis_id -> experiment_ids."""
    call_to_hyps: dict[int, set[str]] = defaultdict(set)
    known_hyps: set[str] = set()

    if _table_exists(conn, "hypotheses"):
        hcols = _table_columns(conn, "hypotheses")
        sel = ["id"]
        if "provider_call_ids" in hcols:
            sel.append("provider_call_ids")
        if "judge_call_id" in hcols:
            sel.append("judge_call_id")
        for r in conn.execute(f"SELECT {', '.join(sel)} FROM hypotheses").fetchall():
            hid = str(r["id"])
            known_hyps.add(hid)
            if "provider_call_ids" in hcols and r["provider_call_ids"]:
                try:
                    cids = json.loads(str(r["provider_call_ids"]))
                    if isinstance(cids, list):
                        for cid in cids:
                            try:
                                call_to_hyps[int(cid)].add(hid)
                            except (TypeError, ValueError):
                                pass
                except json.JSONDecodeError:
                    pass
            if "judge_call_id" in hcols and r["judge_call_id"] is not None:
                try:
                    call_to_hyps[int(r["judge_call_id"])].add(hid)
                except (TypeError, ValueError):
                    pass

    # Also resolve direct HYPOTHESIS (<id>) references in synthesize_patch / repair_patch queries
    for c in calls:
        cid = int(c["id"])
        qt = str(c.get("query_or_target") or "")
        for m in _HYP_IN_QUERY_RE.findall(qt):
            cand = m.strip()
            if cand in known_hyps:
                call_to_hyps[cid].add(cand)

    hyp_to_patches: dict[str, set[str]] = defaultdict(set)
    hyp_to_exps: dict[str, set[str]] = defaultdict(set)
    if _table_exists(conn, "experiments"):
        ecols = _table_columns(conn, "experiments")
        sel = ["id", "hypothesis_id"]
        if "patch_commit" in ecols:
            sel.append("patch_commit")
        for r in conn.execute(f"SELECT {', '.join(sel)} FROM experiments").fetchall():
            hid = str(r["hypothesis_id"] or "")
            eid = str(r["id"] or "")
            if hid and eid:
                hyp_to_exps[hid].add(eid)
            if hid and "patch_commit" in ecols:
                pc = str(r["patch_commit"] or "").strip()
                if pc:
                    hyp_to_patches[hid].add(pc[:8])

    return call_to_hyps, hyp_to_patches, hyp_to_exps


def _collect_links_for_calls(
    call_ids: list[int],
    call_to_hyps: dict[int, set[str]],
    hyp_to_patches: dict[str, set[str]],
    hyp_to_exps: dict[str, set[str]],
) -> tuple[list[str], list[str], list[str]]:
    hyps: set[str] = set()
    patches: set[str] = set()
    exps: set[str] = set()
    for cid in call_ids:
        for hid in call_to_hyps.get(cid, ()):
            hyps.add(hid)
            patches.update(hyp_to_patches.get(hid, ()))
            exps.update(hyp_to_exps.get(hid, ()))
    return sorted(hyps), sorted(patches), sorted(exps)


def build_partner_tracks_manifest(
    conn: sqlite3.Connection,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build T18 `partner_tracks_manifest_draft.json` strictly from `provider_calls`."""
    calls: list[dict[str, Any]] = []
    if _table_exists(conn, "provider_calls"):
        cols = _table_columns(conn, "provider_calls")
        want = [
            "id",
            "provider",
            "partner_track",
            "action",
            "model",
            "atom_id",
            "query_or_target",
            "evidence_summary",
            "chars_or_tokens",
            "status",
            "created_at",
        ]
        sel = [c for c in want if c in cols]
        order = "ORDER BY id ASC" if "id" in cols else ""
        calls = [dict(r) for r in conn.execute(f"SELECT {', '.join(sel)} FROM provider_calls {order}").fetchall()]

    call_to_hyps, hyp_to_patches, hyp_to_exps = _build_call_linkages(conn, calls)

    partner_calls: dict[str, list[dict[str, Any]]] = defaultdict(list)
    excluded_buckets: dict[tuple[str, str], dict[str, Any]] = {}

    for row in calls:
        prov = str(row.get("provider") or "")
        raw_pt = str(row.get("partner_track") or "")
        slug, norm_label, reason = _classify_partner(prov, raw_pt)
        if slug is not None:
            partner_calls[slug].append(row)
        else:
            key = (prov, norm_label)
            b = excluded_buckets.setdefault(
                key,
                {
                    "provider": prov,
                    "normalized_label": norm_label,
                    "raw_partner_tracks_seen": set(),
                    "ok_calls": 0,
                    "error_calls": 0,
                    "fallback_calls": 0,
                    "ok_volume": 0,
                    "exclusion_reason": reason,
                },
            )
            if raw_pt:
                b["raw_partner_tracks_seen"].add(raw_pt)
            st = str(row.get("status") or "ok").lower()
            vol = int(row.get("chars_or_tokens") or 0)
            if st == "ok":
                b["ok_calls"] += 1
                b["ok_volume"] += vol
            elif "fallback" in st:
                b["fallback_calls"] += 1
            else:
                b["error_calls"] += 1

    partners_out: dict[str, dict[str, Any]] = {}

    # 1. Firecrawl detailed split (historical /v1 HTTP 410 vs post-/v2 live health)
    if "firecrawl" in partner_calls:
        fc_rows = sorted(
            partner_calls["firecrawl"],
            key=lambda r: (str(r.get("created_at") or ""), int(r.get("id") or 0)),
        )
        main_rows = [r for r in fc_rows if str(r.get("provider") or "").lower() == "firecrawl"]
        alex_rows = [r for r in fc_rows if str(r.get("provider") or "").lower() == "firecrawl_alexandria"]

        last_v1_idx = -1
        for i, r in enumerate(main_rows):
            if _is_firecrawl_v1_410(r):
                last_v1_idx = i

        hist_v1_410 = 0
        pre_v2_ok = 0
        pre_v2_chars = 0
        v2_ok = 0
        v2_err = 0
        v2_chars = 0
        explicit_v2_ok = 0
        explicit_v2_err = 0
        by_action: dict[str, dict[str, Any]] = {}
        ok_call_ids: list[int] = []
        all_call_ids: list[int] = []

        for i, r in enumerate(main_rows):
            cid = int(r.get("id") or 0)
            all_call_ids.append(cid)
            act = str(r.get("action") or "unknown")
            st = str(r.get("status") or "ok").lower()
            vol = int(r.get("chars_or_tokens") or 0)
            ev = str(r.get("evidence_summary") or "")
            is_v1 = _is_firecrawl_v1_410(r)
            is_explicit_v2 = act.startswith("v2_") or ev.startswith("[v2]")
            is_post_v2_window = is_explicit_v2 or (last_v1_idx >= 0 and i > last_v1_idx)

            ab = by_action.setdefault(act, {"ok_calls": 0, "error_calls": 0, "chars": 0})
            if st == "ok":
                ok_call_ids.append(cid)
                ab["ok_calls"] += 1
                ab["chars"] += vol
                if is_post_v2_window:
                    v2_ok += 1
                    v2_chars += vol
                else:
                    pre_v2_ok += 1
                    pre_v2_chars += vol
                if is_explicit_v2:
                    explicit_v2_ok += 1
            else:
                ab["error_calls"] += 1
                if is_v1:
                    hist_v1_410 += 1
                else:
                    v2_err += 1
                    if is_explicit_v2:
                        explicit_v2_err += 1

        alex_ok = sum(1 for r in alex_rows if str(r.get("status") or "").lower() == "ok")
        alex_unavail = len(alex_rows) - alex_ok
        alex_chars = sum(
            int(r.get("chars_or_tokens") or 0)
            for r in alex_rows
            if str(r.get("status") or "").lower() == "ok"
        )
        for r in alex_rows:
            cid = int(r.get("id") or 0)
            all_call_ids.append(cid)
            if str(r.get("status") or "").lower() == "ok":
                ok_call_ids.append(cid)

        total_ok = pre_v2_ok + v2_ok + alex_ok
        total_err = hist_v1_410 + v2_err
        v2_total = v2_ok + v2_err
        v2_rate = round(v2_ok / v2_total, 4) if v2_total > 0 else None
        ok_hyps, ok_patches, ok_exps = _collect_links_for_calls(
            ok_call_ids, call_to_hyps, hyp_to_patches, hyp_to_exps
        )
        timestamps = [str(r.get("created_at") or "") for r in fc_rows if r.get("created_at")]

        if total_ok > 0:
            partners_out["firecrawl"] = {
                "partner_track": "firecrawl",
                "role": "Web discovery (/v2/search) and documentation extraction (/v2/scrape) for autonomous optimization research",
                "ok_calls": total_ok,
                "error_calls": total_err,
                "historical_v1_410_errors": hist_v1_410,
                "pre_v2_ok_calls": pre_v2_ok,
                "v2_ok_calls": v2_ok,
                "v2_error_calls": v2_err,
                "v2_ok_rate": v2_rate,
                "v2_ok_rate_pct": round(v2_rate * 100.0, 2) if v2_rate is not None else None,
                "explicit_v2_action_ok_calls": explicit_v2_ok,
                "explicit_v2_action_error_calls": explicit_v2_err,
                "alexandria": {
                    "ok_calls": alex_ok,
                    "unavailable_calls": alex_unavail,
                    "ok_chars": alex_chars,
                },
                "volume_unit": "chars",
                "ok_volume_chars": pre_v2_chars + v2_chars + alex_chars,
                "pre_v2_volume_chars": pre_v2_chars,
                "v2_volume_chars": v2_chars,
                "by_action": dict(sorted(by_action.items())),
                "linked_hypothesis_ids": ok_hyps,
                "linked_patch_commits": ok_patches,
                "linked_experiment_ids": ok_exps,
                "date_range_utc": {
                    "first_call": min(timestamps) if timestamps else "",
                    "last_call": max(timestamps) if timestamps else "",
                },
            }

    # 2. OpenRouter detailed split (teachers vs openai_via_openrouter judge)
    if "openrouter" in partner_calls:
        or_rows = sorted(
            partner_calls["openrouter"],
            key=lambda r: (str(r.get("created_at") or ""), int(r.get("id") or 0)),
        )
        teacher_rows = [r for r in or_rows if str(r.get("provider") or "").lower() == "openrouter"]
        judge_rows = [r for r in or_rows if str(r.get("provider") or "").lower() == "openai_via_openrouter"]

        def _summarize_or_lane(rows_in: list[dict[str, Any]], provider_name: str) -> dict[str, Any]:
            ok_n = 0
            err_n = 0
            ok_toks = 0
            by_model: dict[str, dict[str, Any]] = {}
            by_action: dict[str, dict[str, Any]] = {}
            ok_cids: list[int] = []
            for r in rows_in:
                cid = int(r.get("id") or 0)
                st = str(r.get("status") or "ok").lower()
                vol = int(r.get("chars_or_tokens") or 0)
                model = str(r.get("model") or "unspecified")
                act = str(r.get("action") or "unknown")
                mb = by_model.setdefault(model, {"ok_calls": 0, "error_calls": 0, "tokens": 0, "actions": set()})
                ab = by_action.setdefault(act, {"ok_calls": 0, "error_calls": 0, "tokens": 0})
                mb["actions"].add(act)
                if st == "ok":
                    ok_n += 1
                    ok_toks += vol
                    ok_cids.append(cid)
                    mb["ok_calls"] += 1
                    mb["tokens"] += vol
                    ab["ok_calls"] += 1
                    ab["tokens"] += vol
                else:
                    err_n += 1
                    mb["error_calls"] += 1
                    ab["error_calls"] += 1
            for mb in by_model.values():
                mb["actions"] = sorted(mb["actions"])
            hyps, patches, exps = _collect_links_for_calls(ok_cids, call_to_hyps, hyp_to_patches, hyp_to_exps)
            return {
                "provider": provider_name,
                "ok_calls": ok_n,
                "error_calls": err_n,
                "ok_volume_tokens": ok_toks,
                "by_model": dict(sorted(by_model.items())),
                "by_action": dict(sorted(by_action.items())),
                "linked_hypothesis_ids": hyps,
                "linked_patch_commits": patches,
                "linked_experiment_ids": exps,
            }

        teachers_summary = _summarize_or_lane(teacher_rows, "openrouter")
        judge_summary = _summarize_or_lane(judge_rows, "openai_via_openrouter")
        direct_openai_fallbacks = sum(
            b["fallback_calls"]
            for (prov, _), b in excluded_buckets.items()
            if prov.lower() == "openai"
        )
        judge_summary["direct_openai_fallback_triggers"] = direct_openai_fallbacks

        total_ok = teachers_summary["ok_calls"] + judge_summary["ok_calls"]
        total_err = teachers_summary["error_calls"] + judge_summary["error_calls"]
        total_toks = teachers_summary["ok_volume_tokens"] + judge_summary["ok_volume_tokens"]
        all_hyps = sorted(set(teachers_summary["linked_hypothesis_ids"]) | set(judge_summary["linked_hypothesis_ids"]))
        all_patches = sorted(set(teachers_summary["linked_patch_commits"]) | set(judge_summary["linked_patch_commits"]))
        all_exps = sorted(set(teachers_summary["linked_experiment_ids"]) | set(judge_summary["linked_experiment_ids"]))
        timestamps = [str(r.get("created_at") or "") for r in or_rows if r.get("created_at")]

        if total_ok > 0:
            partners_out["openrouter"] = {
                "partner_track": "openrouter",
                "role": (
                    "Multi-teacher hypothesis invention, patch/T0-harness synthesis, patch repair, "
                    "and independent judge fallback routing"
                ),
                "ok_calls": total_ok,
                "error_calls": total_err,
                "volume_unit": "tokens",
                "ok_volume_tokens": total_toks,
                "teachers": teachers_summary,
                "judge_via_openrouter": judge_summary,
                "linked_hypothesis_ids": all_hyps,
                "linked_patch_commits": all_patches,
                "linked_experiment_ids": all_exps,
                "date_range_utc": {
                    "first_call": min(timestamps) if timestamps else "",
                    "last_call": max(timestamps) if timestamps else "",
                },
            }

    # 3. Any other allowlisted partner that genuinely has > 0 OK calls
    for slug in sorted(partner_calls.keys()):
        if slug in ("firecrawl", "openrouter"):
            continue
        rows_in = partner_calls[slug]
        ok_cids = [int(r.get("id") or 0) for r in rows_in if str(r.get("status") or "").lower() == "ok"]
        if not ok_cids:
            continue
        ok_n = len(ok_cids)
        err_n = len(rows_in) - ok_n
        ok_vol = sum(
            int(r.get("chars_or_tokens") or 0)
            for r in rows_in
            if str(r.get("status") or "").lower() == "ok"
        )
        hyps, patches, exps = _collect_links_for_calls(ok_cids, call_to_hyps, hyp_to_patches, hyp_to_exps)
        timestamps = [str(r.get("created_at") or "") for r in rows_in if r.get("created_at")]
        partners_out[slug] = {
            "partner_track": slug,
            "ok_calls": ok_n,
            "error_calls": err_n,
            "ok_volume": ok_vol,
            "linked_hypothesis_ids": hyps,
            "linked_patch_commits": patches,
            "linked_experiment_ids": exps,
            "date_range_utc": {
                "first_call": min(timestamps) if timestamps else "",
                "last_call": max(timestamps) if timestamps else "",
            },
        }

    verified_tracks = sorted(partners_out.keys())
    excluded_list = []
    for _, b in sorted(excluded_buckets.items()):
        excluded_list.append(
            {
                "provider": b["provider"],
                "normalized_label": b["normalized_label"],
                "raw_partner_tracks_seen": sorted(b["raw_partner_tracks_seen"]),
                "ok_calls": b["ok_calls"],
                "error_calls": b["error_calls"],
                "fallback_calls": b["fallback_calls"],
                "ok_volume": b["ok_volume"],
                "exclusion_reason": b["exclusion_reason"],
            }
        )

    return {
        "schema_version": "1.0",
        "generated_at": utcnow(),
        "source_db": Path(db_path).name if db_path else "memory.db",
        "owner_signoff_required": True,
        "policy": {
            "halo_readme_allowed_partners": sorted(ALLOWED_COMPETITION_PARTNERS),
            "inclusion_rule": "Official Halo competition partner with >0 OK calls in provider_calls.",
            "nebius_rule": "Requires genuine Nebius Token Factory calls; Tavily web search is strictly excluded.",
            "excluded_internal_backends": ["local_splash", "local_fleet", "tavily", "openai_direct"],
        },
        "partner_tracks": verified_tracks,
        "partners": partners_out,
        "excluded_non_partner_tools": excluded_list,
        "non_partner_exclusion_checks": {
            "nebius_included": "nebius" in verified_tracks,
            "local_splash_included": "local_splash" in verified_tracks,
            "local_fleet_included": "local_fleet" in verified_tracks,
            "tavily_included": "tavily" in verified_tracks or "tavily_search" in verified_tracks,
        },
    }


def _parse_experiment_point_metrics(
    exp: dict[str, Any],
    target_cfg: dict[str, Any] | None,
) -> dict[str, Any]:
    """Extract scored geomean, k-of-n point coverage, raw speedups, and outside-noise speedups."""
    tier = str(exp.get("tier") or "")
    scored_points = list((target_cfg or {}).get("scored_points") or [])
    n_total = len(scored_points)
    res_val = str(exp.get("result_val") or "")
    ps_raw = exp.get("paired_stats_json") or "{}"
    try:
        ps = json.loads(ps_raw) if isinstance(ps_raw, str) else (ps_raw if isinstance(ps_raw, dict) else {})
    except json.JSONDecodeError:
        ps = {}

    geomean: float | None = None
    if isinstance(ps.get("geomean"), (int, float)) and float(ps["geomean"]) > 0:
        geomean = float(ps["geomean"])
    else:
        m_gm = _GEOMEAN_RE.search(res_val)
        if m_gm:
            geomean = float(m_gm.group(1))

    scored_pts_map: dict[str, float] = {}
    if isinstance(ps.get("point_speedups"), dict):
        for k, v in ps["point_speedups"].items():
            try:
                scored_pts_map[str(k)] = float(v)
            except (TypeError, ValueError):
                pass

    raw_pts_map: dict[str, float] = {}
    if isinstance(ps.get("raw_point_speedups"), dict):
        for k, v in ps["raw_point_speedups"].items():
            try:
                raw_pts_map[str(k)] = float(v)
            except (TypeError, ValueError):
                pass

    regex_pts: list[tuple[str, float, str]] = []
    for pt_label, val_s, tag in _POINT_SPEEDUP_RE.findall(res_val):
        try:
            regex_pts.append((pt_label, float(val_s), tag.lower().strip()))
        except ValueError:
            pass

    pts_measured = ps.get("points_measured")
    if not isinstance(pts_measured, int) or pts_measured <= 0:
        if scored_pts_map:
            pts_measured = len(scored_pts_map)
        elif raw_pts_map:
            pts_measured = len(raw_pts_map)
        elif regex_pts:
            pts_measured = len(regex_pts)
        else:
            pts_measured = 0

    pts_outside = ps.get("points_outside_noise")
    outside_items: list[str] = []
    if scored_pts_map:
        for k, v in scored_pts_map.items():
            if abs(v - 1.0) > 1e-6:
                outside_items.append(f"{k}={v:.4f}x")
    elif regex_pts:
        for k, v, tag in regex_pts:
            if tag == "outside noise":
                outside_items.append(f"{k}={v:.4f}x")

    if not isinstance(pts_outside, int):
        if scored_pts_map:
            pts_outside = len(outside_items)
        elif regex_pts:
            pts_outside = len(outside_items)
        else:
            pts_outside = None

    if tier in ("T1", "T2") and pts_measured > 0:
        coverage_str = f"{pts_measured} of {n_total}" if n_total > 0 else f"{pts_measured} of ?"
    else:
        coverage_str = "n/a"

    if raw_pts_map:
        raw_str = ", ".join(f"{k}={v:.4f}x" for k, v in raw_pts_map.items())
    elif regex_pts:
        raw_str = ", ".join(f"{k}={v:.4f}x" for k, v, _ in regex_pts)
    elif scored_pts_map:
        raw_str = "not separately logged (scored pts: " + ", ".join(
            f"{k}={v:.4f}x" for k, v in scored_pts_map.items()
        ) + ")"
    else:
        raw_str = res_val or "n/a"

    if tier in ("T1", "T2") and pts_measured > 0:
        if isinstance(pts_outside, int):
            if outside_items:
                outside_str = f"{pts_outside} of {pts_measured} ({', '.join(outside_items)})"
            else:
                outside_str = f"{pts_outside} of {pts_measured}"
        else:
            outside_str = "unverified"
    else:
        outside_str = "n/a (T0)"

    return {
        "geomean": geomean,
        "geomean_str": f"{geomean:.4f}x" if geomean is not None else "n/a",
        "points_measured": pts_measured,
        "total_scored_points": n_total,
        "coverage_str": coverage_str,
        "raw_speedups_str": raw_str,
        "outside_noise_str": outside_str,
        "points_outside_noise": pts_outside,
    }


def _compute_cost_accounting_ro(conn: sqlite3.Connection) -> dict[str, Any]:
    """Read-only cost accounting from `provider_calls` and `experiments` (ESTIMATED rates)."""
    llm_providers = {"openrouter", "openai_via_openrouter", "openai"}
    llm_tokens = 0
    tavily_ok = 0
    firecrawl_ok = 0
    if _table_exists(conn, "provider_calls"):
        for r in conn.execute("SELECT provider, status, chars_or_tokens FROM provider_calls").fetchall():
            if str(r["status"] or "").lower() != "ok":
                continue
            p = str(r["provider"] or "").lower()
            vol = int(r["chars_or_tokens"] or 0)
            if p in llm_providers:
                llm_tokens += vol
            elif p == "tavily":
                tavily_ok += 1
            elif p in ("firecrawl", "firecrawl_alexandria"):
                firecrawl_ok += 1

    llm_usd = round((llm_tokens / 1_000_000.0) * 5.0, 4)
    tavily_usd = round(tavily_ok * 0.008, 4)
    firecrawl_usd = round(firecrawl_ok * 0.005, 4)
    total_usd = round(llm_usd + tavily_usd + firecrawl_usd, 4)

    t1_t2_runs = 0
    if _table_exists(conn, "experiments"):
        ecols = _table_columns(conn, "experiments")
        if "pod_alias" in ecols:
            t1_t2_runs = int(
                conn.execute(
                    "SELECT COUNT(*) FROM experiments "
                    "WHERE tier IN ('T1', 'T2') AND COALESCE(pod_alias, '') NOT IN ('', 'local', 'local_synth')"
                ).fetchone()[0]
            )
        else:
            t1_t2_runs = int(
                conn.execute("SELECT COUNT(*) FROM experiments WHERE tier IN ('T1', 'T2')").fetchone()[0]
            )
    est_pod_minutes = t1_t2_runs * 45
    return {
        "llm_tokens_ok": llm_tokens,
        "tavily_ok_calls": tavily_ok,
        "firecrawl_ok_calls": firecrawl_ok,
        "llm_est_usd": llm_usd,
        "tavily_est_usd": tavily_usd,
        "firecrawl_est_usd": firecrawl_usd,
        "total_est_usd": total_usd,
        "t1_t2_pod_runs": t1_t2_runs,
        "est_pod_minutes": est_pod_minutes,
        "rates_note": "ESTIMATED blended public rates: LLM $5/1M tokens, Tavily $0.008/ok call, Firecrawl $0.005/ok call, T1 run ~45 pod-min.",
    }


def _compute_scoreboard_ro(conn: sqlite3.Connection) -> dict[str, Any]:
    """Read-only deduplicated scoreboard separating autonomous vs seeded/team work."""
    hcols = _table_columns(conn, "hypotheses") if _table_exists(conn, "hypotheses") else set()
    ecols = _table_columns(conn, "experiments") if _table_exists(conn, "experiments") else set()

    has_h_origin = "origin" in hcols
    has_h_audit = "origin_audit" in hcols
    has_e_origin = "origin" in ecols
    has_e_scope = "promotion_scope" in ecols
    has_e_repair = "repair_turns" in ecols

    hyps: list[dict[str, Any]] = []
    if _table_exists(conn, "hypotheses"):
        hyps = [dict(r) for r in conn.execute("SELECT * FROM hypotheses ORDER BY created_at ASC").fetchall()]

    exps: list[dict[str, Any]] = []
    if _table_exists(conn, "experiments"):
        if _table_exists(conn, "atoms"):
            exps = [
                dict(r)
                for r in conn.execute(
                    "SELECT e.*, a.target AS atom_target "
                    "FROM experiments e LEFT JOIN atoms a ON e.atom_id = a.id "
                    "ORDER BY e.created_at ASC"
                ).fetchall()
            ]
        else:
            exps = [dict(r) for r in conn.execute("SELECT * FROM experiments ORDER BY created_at ASC").fetchall()]

    hyp_by_id = {str(h["id"]): h for h in hyps}
    for e in exps:
        h = hyp_by_id.get(str(e.get("hypothesis_id") or "")) or {}
        e["_origin"] = str(e.get("origin") or h.get("origin") or "manual") if has_e_origin or has_h_origin else "manual"
        e["_origin_audit"] = str(h.get("origin_audit") or ("seeded" if e["_origin"] != "autoresearch_autonomous" else "unaudited")) if has_h_audit else "unaudited"
        e["_promotion_scope"] = str(e.get("promotion_scope") or "none") if has_e_scope else "none"
        e["_repair_turns"] = int(e.get("repair_turns") or 0) if has_e_repair else 0

    auto_hyps = [h for h in hyps if (str(h.get("origin") or "seeded") == "autoresearch_autonomous")] if has_h_origin else []
    non_auto_hyps = [h for h in hyps if h not in auto_hyps]

    auto_exps = [e for e in exps if e["_origin"] == "autoresearch_autonomous"]
    non_auto_exps = [e for e in exps if e["_origin"] != "autoresearch_autonomous"]

    auto_patch_commits = {
        str(e.get("patch_commit") or "").strip()[:8]
        for e in auto_exps
        if e.get("tier") == "T0"
        and e.get("verdict") == "T0_PATCH_READY_FOR_T1"
        and str(e.get("patch_commit") or "").strip()
    }
    auto_repair_commits = {
        str(e.get("patch_commit") or "").strip()[:8]
        for e in auto_exps
        if e.get("tier") == "T0"
        and e.get("verdict") == "T0_PATCH_READY_FOR_T1"
        and e["_repair_turns"] > 0
        and str(e.get("patch_commit") or "").strip()
    }
    auto_t0_kills = [
        e
        for e in auto_exps
        if e.get("tier") == "T0"
        and e.get("verdict") != "T0_SYNTHESIS_FAILED"
        and any(tok in str(e.get("verdict") or "") for tok in ("KILL", "FAIL", "REJECT", "VOID"))
    ]
    auto_t0_nulls = [
        e
        for e in auto_exps
        if e.get("tier") == "T0" and "NEUTRAL" in str(e.get("verdict") or "")
    ]

    auto_prov_win_hyps = sorted(
        {str(e["hypothesis_id"]) for e in auto_exps if e["_promotion_scope"] == "provisional_only"}
    )
    auto_official_win_hyps = sorted(
        {str(e["hypothesis_id"]) for e in auto_exps if e["_promotion_scope"] == "official_champion"}
    )
    seeded_prov_win_hyps = sorted(
        {str(e["hypothesis_id"]) for e in non_auto_exps if e["_promotion_scope"] == "provisional_only"}
    )
    seeded_official_win_hyps = sorted(
        {str(e["hypothesis_id"]) for e in non_auto_exps if e["_promotion_scope"] == "official_champion"}
    )

    # Origin x origin_audit breakdown across ALL hypotheses
    origin_audit_matrix: dict[tuple[str, str], dict[str, Any]] = {}
    for h in hyps:
        orig = str(h.get("origin") or "seeded") if has_h_origin else "seeded"
        oa = str(h.get("origin_audit") or "").strip() if has_h_audit else ""
        if not oa:
            oa = "unaudited" if orig == "autoresearch_autonomous" else "seeded"
        st = str(h.get("status") or "unknown")
        bucket = origin_audit_matrix.setdefault(
            (orig, oa),
            {"origin": orig, "origin_audit": oa, "total": 0, "by_status": defaultdict(int), "hypothesis_ids": []},
        )
        bucket["total"] += 1
        bucket["by_status"][st] += 1
        bucket["hypothesis_ids"].append(str(h["id"]))

    # Causal provenance violations check
    causal_violations: list[str] = []
    for e in exps:
        h = hyp_by_id.get(str(e.get("hypothesis_id") or ""))
        if h is None or str(e.get("created_at") or "") < str(h.get("created_at") or ""):
            causal_violations.append(str(e["id"]))

    return {
        "hyps": hyps,
        "hyp_by_id": hyp_by_id,
        "exps": exps,
        "auto_hyps": auto_hyps,
        "non_auto_hyps": non_auto_hyps,
        "auto_exps": auto_exps,
        "non_auto_exps": non_auto_exps,
        "auto_patches_synthesized": len(auto_patch_commits),
        "auto_repair_recoveries": len(auto_repair_commits),
        "auto_t0_kills": auto_t0_kills,
        "auto_t0_nulls": auto_t0_nulls,
        "auto_prov_win_hyps": auto_prov_win_hyps,
        "auto_official_win_hyps": auto_official_win_hyps,
        "seeded_prov_win_hyps": seeded_prov_win_hyps,
        "seeded_official_win_hyps": seeded_official_win_hyps,
        "origin_audit_matrix": origin_audit_matrix,
        "causal_violations": causal_violations,
    }


def _md_escape(text: str) -> str:
    return str(text or "").replace("|", "\\|").replace("\n", " ").strip()


def build_platforms_used_and_scoreboard_md(
    conn: sqlite3.Connection,
    manifest: dict[str, Any],
    target_cfg: dict[str, Any] | None = None,
) -> str:
    """Build T20 `platforms_used_and_scoreboard.md` following every TASKLIST.md §3 checkbox."""
    targets_map = (target_cfg or {}).get("targets") or {}
    sb = _compute_scoreboard_ro(conn)
    cost = _compute_cost_accounting_ro(conn)

    atoms: list[dict[str, Any]] = []
    if _table_exists(conn, "atoms"):
        atoms = [dict(r) for r in conn.execute("SELECT * FROM atoms ORDER BY target, id").fetchall()]
    lessons: list[dict[str, Any]] = []
    if _table_exists(conn, "lessons"):
        lessons = [dict(r) for r in conn.execute("SELECT * FROM lessons ORDER BY lesson_type, lesson_key").fetchall()]

    active_atoms = [a for a in atoms if str(a.get("status") or "") != "superseded"]
    superseded_atoms = [a for a in atoms if str(a.get("status") or "") == "superseded"]

    lines: list[str] = [
        "# Halo AutoResearch — Platforms Used & DB-Generated Scoreboard",
        "",
        f"Generated: `{utcnow()}` | Source DB: `{manifest.get('source_db', 'memory.db')}` (read-only) | "
        f"Causal provenance violations (`exp < hyp` or orphan FK): **{len(sb['causal_violations'])}** (`MEASURED`)",
        "",
        "Evidence labels used throughout this document (per `TASKLIST.md` §3):",
        "- `MEASURED`: directly queried from SQLite `memory.db` (`provider_calls`, `hypotheses`, `experiments`, `atoms`, `lessons`).",
        "- `REPORTED`: governance/hardware status from `target.yaml` or `TASKLIST.md` (owner holds, EP8 host availability, Halo README partner rules).",
        "- `ESTIMATED`: blended API spend, pod-minute estimates, and unmeasured judge/engine E2E gain projections (never counted as results).",
        "",
        "---",
        "",
        "## 1. Platforms Used (Competition Partner Draft — T18)",
        "",
        f"Verified `partner_tracks` (`MEASURED`, Halo README allowlist with `> 0` OK calls): "
        f"`{json.dumps(manifest['partner_tracks'])}`",
        "",
        "| Partner Track | Role | Live OK Calls (`MEASURED`) | Errors (`MEASURED`) | Volume (`MEASURED`) | Linked Hypotheses | Linked Patch Commits |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    partners = manifest.get("partners") or {}
    if partners:
        for slug in manifest["partner_tracks"]:
            p = partners[slug]
            if slug == "firecrawl":
                vol_str = f"{p['ok_volume_chars']:,} chars"
                err_str = f"{p['error_calls']} (historical `/v1` 410: {p['historical_v1_410_errors']}; post-`/v2`: {p['v2_error_calls']})"
            elif slug == "openrouter":
                vol_str = f"{p['ok_volume_tokens']:,} tokens"
                err_str = str(p["error_calls"])
            else:
                vol_str = f"{int(p.get('ok_volume') or 0):,}"
                err_str = str(p.get("error_calls", 0))
            lines.append(
                f"| `{slug}` | {_md_escape(p.get('role', slug))} | {p['ok_calls']} | {err_str} | "
                f"{vol_str} | {len(p.get('linked_hypothesis_ids') or [])} | {len(p.get('linked_patch_commits') or [])} |"
            )
    else:
        lines.append("| *(none)* | No verified partner calls with >0 OK rows | 0 | 0 | 0 | 0 | 0 |")

    if "openrouter" in partners:
        orp = partners["openrouter"]
        t_lane = orp["teachers"]
        j_lane = orp["judge_via_openrouter"]
        lines.extend([
            "",
            "### OpenRouter Breakdown: Teachers vs Judge (`MEASURED`)",
            "",
            "| Lane | Provider Column | OK Calls | Errors | Tokens (`MEASURED`) | Models Used | Linked Hypotheses |",
            "|---|---|---:|---:|---:|---|---:|",
            f"| Teachers (invent/synth/repair/t0-bench) | `openrouter` | {t_lane['ok_calls']} | {t_lane['error_calls']} | "
            f"{t_lane['ok_volume_tokens']:,} | {_md_escape(', '.join(t_lane['by_model'].keys()) or 'none')} | "
            f"{len(t_lane['linked_hypothesis_ids'])} |",
            f"| Independent judge fallback | `openai_via_openrouter` | {j_lane['ok_calls']} | {j_lane['error_calls']} | "
            f"{j_lane['ok_volume_tokens']:,} | {_md_escape(', '.join(j_lane['by_model'].keys()) or 'none')} | "
            f"{len(j_lane['linked_hypothesis_ids'])} |",
        ])

    if "firecrawl" in partners:
        fcp = partners["firecrawl"]
        v2_pct = f"{fcp['v2_ok_rate_pct']:.1f}%" if fcp.get("v2_ok_rate_pct") is not None else "n/a"
        lines.extend([
            "",
            "### Firecrawl Health Split: Retired `/v1/scrape` HTTP 410 vs Post-`/v2` (`MEASURED`)",
            "",
            f"- Historical retired `/v1/scrape` HTTP 410 errors: **{fcp['historical_v1_410_errors']}** calls (0 chars).",
            f"- Pre-migration `/v1` OK scrapes: **{fcp['pre_v2_ok_calls']}** calls ({fcp['pre_v2_volume_chars']:,} chars).",
            f"- Post-`/v2` window health: **{fcp['v2_ok_calls']}** OK / **{fcp['v2_error_calls']}** errors "
            f"(**{v2_pct}** OK rate; {fcp['v2_volume_chars']:,} chars; explicit `v2_*` action OK calls: {fcp['explicit_v2_action_ok_calls']}).",
            f"- Optional Alexandria lane: {fcp['alexandria']['ok_calls']} OK / {fcp['alexandria']['unavailable_calls']} unavailable.",
        ])

    excluded = manifest.get("excluded_non_partner_tools") or []
    lines.extend([
        "",
        "### Non-Partner Tools Excluded from `partner_tracks` (`MEASURED`)",
        "",
        "| Provider | Normalized Label | OK Calls | Errors | Fallbacks | Volume | Exclusion Reason (`REPORTED`) |",
        "|---|---|---:|---:|---:|---:|---|",
    ])
    if excluded:
        for ex in excluded:
            lines.append(
                f"| `{ex['provider']}` | `{ex['normalized_label']}` | {ex['ok_calls']} | {ex['error_calls']} | "
                f"{ex['fallback_calls']} | {ex['ok_volume']:,} | {_md_escape(ex['exclusion_reason'])} |"
            )
    else:
        lines.append("| *(none)* | — | 0 | 0 | 0 | 0 | — |")
    lines.append(
        "- Explicit attribution check (`MEASURED`): `nebius` is **not** claimed (0 Nebius Token Factory calls; "
        "Tavily web search is never attributed to Nebius). Internal/local backends (`local_splash`, `local_fleet`) "
        "are never included in `partner_tracks`."
    )

    # Section 2: Scoreboard
    lines.extend([
        "",
        "---",
        "",
        "## 2. Scoreboard: Autonomous vs Seeded/Team (Deduplicated by `hypothesis_id`, `MEASURED`)",
        "",
        "Seeded, team-aligned, and hunt-derived wins are kept strictly separate and are **never** counted as autonomous wins.",
        "",
        "| Metric | Engine Autonomous (`autoresearch_autonomous`) | Seeded / Team / Manual (Separate) | Label |",
        "|---|---:|---:|---|",
        f"| Hypotheses generated | {len(sb['auto_hyps'])} | {len(sb['non_auto_hyps'])} | `MEASURED` |",
        f"| Patches synthesized (unique commits, T0 ready) | {sb['auto_patches_synthesized']} (repair recoveries: {sb['auto_repair_recoveries']}) | "
        f"{len({str(e.get('patch_commit') or '').strip()[:8] for e in sb['non_auto_exps'] if e.get('tier') == 'T0' and e.get('verdict') == 'T0_PATCH_READY_FOR_T1' and str(e.get('patch_commit') or '').strip()})} | `MEASURED` |",
        f"| T0 kills (dead-end eliminations) | {len(sb['auto_t0_kills'])} | "
        f"{sum(1 for e in sb['non_auto_exps'] if e.get('tier') == 'T0' and e.get('verdict') != 'T0_SYNTHESIS_FAILED' and any(t in str(e.get('verdict') or '') for t in ('KILL', 'FAIL', 'REJECT', 'VOID')))} | `MEASURED` |",
        f"| T0 honest nulls (`T0_NEUTRAL_NO_GAIN`) | {len(sb['auto_t0_nulls'])} | "
        f"{sum(1 for e in sb['non_auto_exps'] if e.get('tier') == 'T0' and 'NEUTRAL' in str(e.get('verdict') or ''))} | `MEASURED` |",
        f"| Provisional T1 wins (unique `hypothesis_id`) | **{len(sb['auto_prov_win_hyps'])}** | **{len(sb['seeded_prov_win_hyps'])}** | `MEASURED` |",
        f"| Official T2 champion wins (locked entry) | **{len(sb['auto_official_win_hyps'])}** | **{len(sb['seeded_official_win_hyps'])}** | `MEASURED` |",
        f"| Active / superseded bottleneck atoms | {len(active_atoms)} active (+ {len(superseded_atoms)} superseded) | — | `MEASURED` |",
        f"| Recorded experiments / lessons | {len(sb['exps'])} experiments / {len(lessons)} lessons | — | `MEASURED` |",
    ])

    # Per-target coverage table
    atom_by_target: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for a in active_atoms:
        atom_by_target[str(a.get("target") or "unknown")].append(a)
    all_targets = sorted(set(atom_by_target.keys()) | set(targets_map.keys()))
    lines.extend([
        "",
        "### Per-Target Coverage (`MEASURED` from `atoms`, `hypotheses`, `experiments`; `scored_points` from `target.yaml`)",
        "",
        "| Target | nproc | Scored Points (`n`) | Active Atoms | Unprofiled Atoms | Auto Hyps | Auto T0 Kills/Nulls | Auto T1 Wins | Seeded T1 Wins |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for tgt in all_targets:
        tcfg = targets_map.get(tgt) or {}
        t_atoms = atom_by_target.get(tgt, [])
        t_atom_ids = {str(a["id"]) for a in t_atoms}
        unprof = sum(
            1
            for a in t_atoms
            if any(k in str(a.get("measurement_source") or "").lower() for k in ("unmeasured", "static"))
        )
        t_auto_hyps = sum(1 for h in sb["auto_hyps"] if str(h.get("atom_id") or "") in t_atom_ids)
        t_auto_kn = sum(
            1
            for e in (sb["auto_t0_kills"] + sb["auto_t0_nulls"])
            if str(e.get("atom_target") or "") == tgt
        )
        t_auto_w = len(
            {
                str(e["hypothesis_id"])
                for e in sb["auto_exps"]
                if str(e.get("atom_target") or "") == tgt and e["_promotion_scope"] == "provisional_only"
            }
        )
        t_seed_w = len(
            {
                str(e["hypothesis_id"])
                for e in sb["non_auto_exps"]
                if str(e.get("atom_target") or "") == tgt and e["_promotion_scope"] == "provisional_only"
            }
        )
        nproc_val = tcfg.get("nproc")
        nproc_str = str(nproc_val) if nproc_val is not None else "—"
        n_pts = len(tcfg.get("scored_points") or [])
        lines.append(
            f"| `{tgt}` | {nproc_str} | {n_pts if n_pts else '—'} | {len(t_atoms)} | {unprof} | "
            f"{t_auto_hyps} | {t_auto_kn} | {t_auto_w} | {t_seed_w} |"
        )

    # Section 3: Origin & Contamination Audit Breakdown
    lines.extend([
        "",
        "---",
        "",
        "## 3. Origin & Contamination Audit (`origin` x `origin_audit`, `MEASURED`)",
        "",
        "Every hypothesis is tagged with both its generation `origin` and its context contamination class (`origin_audit`:",
        "`blind_autonomous`, `hint_guided`, `team_informed`, `seeded`, or `unaudited`). Only `blind_autonomous` runs had no",
        "team/hunt notes or prescribed solution hints in their research context.",
        "",
        "| Origin | `origin_audit` | Count (`MEASURED`) | Status Breakdown |",
        "|---|---|---:|---|",
    ])
    for (_, _), bucket in sorted(sb["origin_audit_matrix"].items()):
        st_str = ", ".join(f"{k}={v}" for k, v in sorted(bucket["by_status"].items()))
        lines.append(
            f"| `{bucket['origin']}` | `{bucket['origin_audit']}` | {bucket['total']} | `{st_str}` |"
        )

    # Section 4: Measured T1 / T2 Experiments (Geomean, k of n, raw vs outside-noise)
    t1_t2_exps = [e for e in sb["exps"] if str(e.get("tier") or "") in ("T1", "T2")]
    lines.extend([
        "",
        "---",
        "",
        "## 4. Measured T1 / T2 Experiments (Point Coverage `k of n`, Raw vs Outside-Noise Separated, `MEASURED`)",
        "",
        f"Autonomous T1/T2 wins: **{len(sb['auto_prov_win_hyps']) + len(sb['auto_official_win_hyps'])}**. "
        f"Seeded/team provisional T1 wins (kept separate): **{len(sb['seeded_prov_win_hyps'])}** unique hypotheses "
        f"across {len(t1_t2_exps)} T1/T2 run row(s). None is landed in a locked competition entry yet.",
        "",
        "| Experiment ID | Target | Origin / `origin_audit` | Commit (`patch` vs `base`) | Coverage (`k of n`) | Scored Geomean (`MEASURED`) | Outside-Noise Points (`MEASURED`) | Raw Point Speedups (`MEASURED`) | Verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    if t1_t2_exps:
        for e in t1_t2_exps:
            tgt = str(e.get("atom_target") or "unknown")
            pm = _parse_experiment_point_metrics(e, targets_map.get(tgt))
            p_sha = str(e.get("patch_commit") or "")[:8] or "—"
            b_sha = str(e.get("parent_commit") or "")[:8] or "—"
            lines.append(
                f"| `{e['id']}` | `{tgt}` | `{e['_origin']}` / `{e['_origin_audit']}` | "
                f"`{p_sha}` vs `{b_sha}` | {pm['coverage_str']} | **{pm['geomean_str']}** | "
                f"{_md_escape(pm['outside_noise_str'])} | {_md_escape(pm['raw_speedups_str'])} | **{e['verdict']}** |"
            )
    else:
        lines.append("| *(none)* | — | — | — | — | — | — | — | — |")

    # Section 5: Kills, Nulls, and Negative Knowledge
    kill_null_exps = [
        e
        for e in sb["exps"]
        if any(tok in str(e.get("verdict") or "") for tok in ("KILL", "FAIL", "VOID", "NEUTRAL", "REJECT"))
    ]
    lines.extend([
        "",
        "---",
        "",
        "## 5. Kills, Honest Nulls, and Negative Knowledge (`MEASURED`)",
        "",
        "### Measured Experiment Kills & Nulls (from `experiments`)",
        "",
        "| Experiment ID | Tier | Target | Origin / `origin_audit` | Patch | Verdict | Baseline | Measured Result | Correctness / Cause |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    if kill_null_exps:
        for e in kill_null_exps:
            tgt = str(e.get("atom_target") or "unknown")
            p_sha = str(e.get("patch_commit") or "")[:8] or "—"
            lines.append(
                f"| `{e['id']}` | `{e['tier']}` | `{tgt}` | `{e['_origin']}` / `{e['_origin_audit']}` | "
                f"`{p_sha}` | **{e['verdict']}** | {_md_escape(e.get('baseline_val', ''))} | "
                f"{_md_escape(e.get('result_val', ''))} | {_md_escape(e.get('correctness', ''))} |"
            )
    else:
        lines.append("| *(none)* | — | — | — | — | — | — | — | — |")

    neg_lessons = [
        ls for ls in lessons if str(ls.get("lesson_type") or "").lower() in ("failure", "limit", "env_trap")
    ]
    lines.extend([
        "",
        f"### Recorded Negative-Knowledge & Limit Lessons ({len(neg_lessons)} rows in `lessons`, `MEASURED`)",
        "",
    ])
    for ls in neg_lessons:
        lines.append(
            f"- **[{str(ls.get('lesson_type') or '').upper()} · `{ls.get('model_family')}` · `{ls.get('lesson_key')}`]** "
            f"{_md_escape(ls.get('summary', ''))} *(ref: `{ls.get('source_ref', '')}`)*"
        )

    # Section 6: Blocked, Held, and Unmeasured Items
    t1_measured_hyps = {str(e["hypothesis_id"]) for e in t1_t2_exps}
    t0_kill_null_hyps = {str(e["hypothesis_id"]) for e in kill_null_exps}
    unmeasured_patches: list[dict[str, Any]] = []
    seen_patch_hyps: set[str] = set()
    for e in reversed(sb["exps"]):
        hid = str(e.get("hypothesis_id") or "")
        if (
            e.get("tier") == "T0"
            and e.get("verdict") == "T0_PATCH_READY_FOR_T1"
            and hid not in t1_measured_hyps
            and hid not in t0_kill_null_hyps
            and hid not in seen_patch_hyps
        ):
            seen_patch_hyps.add(hid)
            h = sb["hyp_by_id"].get(hid) or {}
            unmeasured_patches.append(
                {
                    "hypothesis_id": hid,
                    "target": str(e.get("atom_target") or "unknown"),
                    "origin": e["_origin"],
                    "origin_audit": e["_origin_audit"],
                    "patch_commit": str(e.get("patch_commit") or "")[:8],
                    "e2e_est_pct": float(h.get("expected_e2e_gain_pct") or 0.0),
                    "correctness": str(e.get("correctness") or ""),
                    "title": str(h.get("title") or ""),
                }
            )

    approved_pending = [
        h for h in sb["hyps"] if str(h.get("status") or "") == "approved"
    ]

    # Dynamically derive blocked/held target summaries purely from DB + target.yaml (no hardcoded numbers)
    blocked_bullets: list[str] = []
    if "gpu_inkling_sft" in targets_map or "gpu_inkling_sft" in atom_by_target:
        ink_t1 = [e for e in t1_t2_exps if str(e.get("atom_target") or "") == "gpu_inkling_sft"]
        ink_t1_notes: list[str] = []
        for e in ink_t1:
            pm = _parse_experiment_point_metrics(e, targets_map.get("gpu_inkling_sft"))
            p_sha = str(e.get("patch_commit") or "")[:8] or str(e["id"])
            unmeas = max(pm["total_scored_points"] - pm["points_measured"], 0)
            ink_t1_notes.append(
                f"`{p_sha}` (geomean {pm['geomean_str']}, coverage {pm['coverage_str']}, {unmeas} unmeasured)"
            )
        ink_unmeas = [up["patch_commit"] or up["hypothesis_id"] for up in unmeasured_patches if up["target"] == "gpu_inkling_sft"]
        ink_t1_str = "; ".join(ink_t1_notes) if ink_t1_notes else "no T1 rows"
        ink_unmeas_str = ", ".join(f"`{x}`" for x in sorted(ink_unmeas)) if ink_unmeas else "none"
        blocked_bullets.append(
            f"- **`opt-inkling` (`gpu_inkling_sft`) — Owner Hold (`REPORTED` per `TASKLIST.md`):** "
            f"Provisional T1 runs (`MEASURED`): {ink_t1_str}. "
            f"Unmeasured lint-only / parked patches in DB (`MEASURED`, count={len(ink_unmeas)}): {ink_unmeas_str}."
        )

    m4_targets = [t for t in all_targets if "mistral4" in t]
    if m4_targets:
        m4_atoms = [a for t in m4_targets for a in atom_by_target.get(t, [])]
        m4_unprof = sum(
            1
            for a in m4_atoms
            if any(k in str(a.get("measurement_source") or "").lower() for k in ("unmeasured", "static"))
        )
        m4_zero_share = sum(1 for a in m4_atoms if float(a.get("runtime_share") or 0.0) == 0.0)
        m4_unmeas = [up["patch_commit"] or up["hypothesis_id"] for up in unmeasured_patches if up["target"] in m4_targets]
        m4_nprocs = sorted({int((targets_map.get(t) or {}).get("nproc") or 0) for t in m4_targets if (targets_map.get(t) or {}).get("nproc")})
        nproc_desc = f"nproc={m4_nprocs[0]}" if len(m4_nprocs) == 1 else f"nprocs={m4_nprocs}"
        m4_patch_str = ", ".join(f"`{x}`" for x in sorted(m4_unmeas)) if m4_unmeas else "none"
        blocked_bullets.append(
            f"- **`Mistral4` ({', '.join(f'`{t}`' for t in m4_targets)}) — Blocked on 8-GPU EP8 Host (`REPORTED`, {nproc_desc} in `target.yaml`):** "
            f"Unmeasured lint-only patches (`MEASURED`, count={len(m4_unmeas)}): {m4_patch_str}. "
            f"Active Mistral4 atoms (`MEASURED`): {len(m4_atoms)} total, {m4_unprof} unprofiled, {m4_zero_share} with 0.00% static share."
        )

    other_unprofiled_targets: list[str] = []
    for tgt in all_targets:
        if tgt in ("gpu_inkling_sft", "cpu16_shared_engine", "cpu_inkling_prep") or "mistral4" in tgt:
            continue
        t_atoms = atom_by_target.get(tgt, [])
        t_exps = [e for e in sb["exps"] if str(e.get("atom_target") or "") == tgt]
        if t_atoms and not t_exps and all(
            any(k in str(a.get("measurement_source") or "").lower() for k in ("unmeasured", "static"))
            for a in t_atoms
        ):
            other_unprofiled_targets.append(f"`{tgt}` ({len(t_atoms)} atoms)")
    if other_unprofiled_targets:
        blocked_bullets.append(
            f"- **Other statically mapped targets (0 measured profiles, 0 experiments, `MEASURED`):** "
            f"{', '.join(other_unprofiled_targets)}."
        )

    if "cpu16_shared_engine" in targets_map or "cpu16_shared_engine" in atom_by_target:
        cpu_cfg = targets_map.get("cpu16_shared_engine") or {}
        shared_rows = cpu_cfg.get("shared_rows") or []
        cpu_kills = sum(1 for e in sb["auto_t0_kills"] if str(e.get("atom_target") or "") == "cpu16_shared_engine")
        cpu_nulls = sum(1 for e in sb["auto_t0_nulls"] if str(e.get("atom_target") or "") == "cpu16_shared_engine")
        cpu_pending = [up["patch_commit"] or up["hypothesis_id"] for up in unmeasured_patches if up["target"] == "cpu16_shared_engine"]
        cpu_approved = [
            str(h["id"])
            for h in approved_pending
            if str(h.get("atom_id") or "") in {str(a["id"]) for a in atom_by_target.get("cpu16_shared_engine", [])}
        ]
        blocked_bullets.append(
            f"- **Active unblocked track (`cpu16_shared_engine`, `REPORTED` {len(shared_rows) or 'shared'} rows in `target.yaml`):** "
            f"`MEASURED` autonomous T0 kills={cpu_kills}, T0 honest nulls={cpu_nulls}, "
            f"unmeasured patches={len(cpu_pending)} ({', '.join(f'`{x}`' for x in sorted(cpu_pending)) or 'none'}), "
            f"approved hypotheses pending synthesis={len(cpu_approved)}."
        )

    lines.extend([
        "",
        "---",
        "",
        "## 6. Blocked, Held, and Unmeasured Items (`MEASURED` DB state + `REPORTED` holds)",
        "",
        *(blocked_bullets or ["- No blocked or held targets recorded."]),
        "",
        "### Lint-Only / Unmeasured Synthesized Patches (`MEASURED` status; E2E gain is `ESTIMATED`, not a result)",
        "",
        "| Hypothesis ID | Target | Origin / `origin_audit` | Patch | Engine E2E Est. (`ESTIMATED`) | Static Gate Status (`MEASURED`) |",
        "|---|---|---|---|---:|---|",
    ])
    if unmeasured_patches:
        for up in sorted(unmeasured_patches, key=lambda x: (x["target"], x["hypothesis_id"])):
            lines.append(
                f"| `{up['hypothesis_id']}` | `{up['target']}` | `{up['origin']}` / `{up['origin_audit']}` | "
                f"`{up['patch_commit'] or '—'}` | {up['e2e_est_pct']:.2f}% | {_md_escape(up['correctness'])} |"
            )
    else:
        lines.append("| *(none)* | — | — | — | — | — |")

    if approved_pending:
        lines.extend([
            "",
            "### Approved Hypotheses Pending Synthesis/Measurement (`MEASURED`)",
            "",
        ])
        for h in approved_pending:
            lines.append(
                f"- `{h['id']}` (`{h.get('origin', 'unknown')}` / `{h.get('origin_audit', 'unaudited')}`): "
                f"{_md_escape(h.get('title', ''))} (engine E2E `ESTIMATED`: {float(h.get('expected_e2e_gain_pct') or 0.0):.2f}%)."
            )

    # Section 7: Cost Accounting
    n_auto_hyps = len(sb["auto_hyps"])
    n_patches = sb["auto_patches_synthesized"]
    n_auto_wins = len(sb["auto_prov_win_hyps"])
    n_all_wins = n_auto_wins + len(sb["seeded_prov_win_hyps"])
    usd_per_hyp = f"${cost['total_est_usd'] / n_auto_hyps:.4f}" if n_auto_hyps else "n/a"
    usd_per_patch = f"${cost['total_est_usd'] / n_patches:.4f}" if n_patches else "n/a"
    usd_per_auto_win = f"${cost['total_est_usd'] / n_auto_wins:.4f}" if n_auto_wins else "n/a (0 autonomous wins)"
    usd_per_any_win = f"${cost['total_est_usd'] / n_all_wins:.4f}" if n_all_wins else "n/a"

    lines.extend([
        "",
        "---",
        "",
        "## 7. Cost Accounting (`MEASURED` volume, `ESTIMATED` USD & pod-minutes)",
        "",
        f"- Basis: {cost['rates_note']}",
        f"- LLM OK tokens (`MEASURED`): **{cost['llm_tokens_ok']:,}** -> `ESTIMATED` **${cost['llm_est_usd']:.4f}**",
        f"- Tavily OK calls (`MEASURED`): **{cost['tavily_ok_calls']}** -> `ESTIMATED` **${cost['tavily_est_usd']:.4f}**",
        f"- Firecrawl OK calls (`MEASURED`): **{cost['firecrawl_ok_calls']}** -> `ESTIMATED` **${cost['firecrawl_est_usd']:.4f}**",
        f"- Total API spend (`ESTIMATED`): **${cost['total_est_usd']:.4f}**",
        f"- Pod T1/T2 runs (`MEASURED`): **{cost['t1_t2_pod_runs']}** -> `ESTIMATED` **{cost['est_pod_minutes']} pod-minutes**",
        f"- Unit costs (`ESTIMATED`): {usd_per_hyp}/auto-hyp | {usd_per_patch}/auto-patch | {usd_per_auto_win}/auto-win | {usd_per_any_win}/any-T1-win",
        "",
    ])

    return "\n".join(lines)


def _is_binary_file(path: Path) -> bool:
    if path.suffix.lower() in _BINARY_SUFFIXES:
        return True
    try:
        with path.open("rb") as fh:
            chunk = fh.read(8192)
        return b"\x00" in chunk
    except OSError:
        return True


def _mask_match(rule_id: str, value: str) -> str:
    if rule_id.startswith("raw_ip_"):
        parts = value.split(".")
        return f"{parts[0]}.{parts[1]}.x.x" if len(parts) == 4 else "<IP_REDACTED>"
    if rule_id == "ssh_port":
        return "<SSH_PORT_REDACTED>"
    if rule_id == "private_key_block":
        return "<PRIVATE_KEY_HEADER_REDACTED>"
    if rule_id == "ssh_private_key_path":
        return "<SSH_KEY_PATH_REDACTED>"
    if len(value) <= 6:
        return "<SECRET_REDACTED>"
    return f"{value[:4]}***({len(value)}c)"


def scan_text_for_secrets(text: str) -> list[dict[str, Any]]:
    """Scan text for raw IPs, pod SSH ports, API keys, bearer tokens, and private key paths.

    Returns masked match records so scan outputs never echo raw secret values.
    """
    hits: list[dict[str, Any]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        matched_spans_ip: set[tuple[int, int]] = set()
        for rule_id, _desc, rx in SECRET_RULES:
            for m in rx.finditer(line):
                val = m.group(0)
                span = (m.start(), m.end())
                if rule_id == "raw_ip_private":
                    matched_spans_ip.add(span)
                elif rule_id == "raw_ip_other":
                    if val in _LOOPBACK_IPS or span in matched_spans_ip:
                        continue
                hits.append(
                    {
                        "rule": rule_id,
                        "line": lineno,
                        "masked": _mask_match(rule_id, val),
                    }
                )
    return hits


def scan_file_for_secrets(path: Path) -> tuple[bool, list[dict[str, Any]]]:
    """Return `(is_binary_skipped, hits)` for a single file."""
    if _is_binary_file(path):
        return True, []
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return True, []
    return False, scan_text_for_secrets(text)


_SKIP_DIRS: frozenset[str] = frozenset({".git", "__pycache__", ".pytest_cache", ".ruff_cache"})


def _iter_regular_files_no_symlinks(root: Path) -> list[Path]:
    found: list[Path] = []
    if not root.exists():
        return found
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames if d not in _SKIP_DIRS and not (Path(dirpath) / d).is_symlink()
        )
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            if not p.is_symlink() and p.is_file():
                found.append(p)
    return found


def _iter_tracked_repo_files(repo_root: Path) -> list[Path]:
    if not repo_root.exists():
        return []
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), "ls-files", "-z"],
            capture_output=True,
            check=False,
        )
        if res.returncode == 0:
            files: list[Path] = []
            for raw in res.stdout.split(b"\x00"):
                if not raw:
                    continue
                rel = raw.decode("utf-8", errors="replace")
                p = repo_root / rel
                if p.is_file() and not p.is_symlink():
                    files.append(p)
            return sorted(files)
    except FileNotFoundError:
        pass
    # Fallback when scanning a non-git temp directory (e.g. unit tests)
    return [
        p
        for p in _iter_regular_files_no_symlinks(repo_root)
        if ".git" not in p.parts and "__pycache__" not in p.parts
    ]


def scan_trajectories_and_repo(
    artifacts_root: Path,
    repo_root: Path,
    exclude_paths: set[Path] | None = None,
) -> dict[str, Any]:
    """Scan artifact files and git-tracked repo files, reporting clean vs flagged counts and legacy dirs."""
    excl = {p.resolve() for p in (exclude_paths or set())}
    hits_by_rule: dict[str, int] = {r[0]: 0 for r in SECRET_RULES}
    files_by_rule: dict[str, int] = {r[0]: 0 for r in SECRET_RULES}

    def _scan_set(files: list[Path], base: Path, is_repo: bool) -> dict[str, Any]:
        scanned = 0
        binary_skipped = 0
        clean = 0
        flagged_details: list[dict[str, Any]] = []
        dir_flagged_counts: dict[str, dict[str, Any]] = {}
        all_top_dirs: set[str] = set()

        for p in files:
            if p.resolve() in excl:
                continue
            rel = str(p.relative_to(base))
            top_dir = rel.split("/", 1)[0] if "/" in rel else "."
            if top_dir != ".":
                all_top_dirs.add(top_dir)
            is_bin, hits = scan_file_for_secrets(p)
            if is_bin:
                binary_skipped += 1
                continue
            scanned += 1
            if not hits:
                clean += 1
                continue
            rule_counts: dict[str, int] = defaultdict(int)
            for h in hits:
                rule_counts[h["rule"]] += 1
                hits_by_rule[h["rule"]] += 1
            for rid in rule_counts:
                files_by_rule[rid] += 1
            detail: dict[str, Any] = {
                "path": rel,
                "rules": sorted(rule_counts.keys()),
                "counts_by_rule": dict(sorted(rule_counts.items())),
                "total_matches": len(hits),
                "sample_hits": hits[:5],
            }
            if is_repo:
                detail["is_test_file"] = rel.startswith("tests/") or "/tests/" in rel
            else:
                detail["top_dir"] = top_dir
                slot = dir_flagged_counts.setdefault(
                    top_dir, {"dir": top_dir, "flagged_files": 0, "rules": set()}
                )
                slot["flagged_files"] += 1
                slot["rules"].update(rule_counts.keys())
            flagged_details.append(detail)

        res_dict: dict[str, Any] = {
            "root": str(base),
            "files_scanned": scanned,
            "binary_skipped": binary_skipped,
            "clean_files": clean,
            "flagged_files": len(flagged_details),
            "flagged_file_details": flagged_details,
        }
        if not is_repo:
            flagged_dirs = [
                {
                    "dir": d["dir"],
                    "flagged_files": d["flagged_files"],
                    "rules": sorted(d["rules"]),
                }
                for d in sorted(dir_flagged_counts.values(), key=lambda x: x["dir"])
            ]
            flagged_dir_names = {d["dir"] for d in flagged_dirs}
            res_dict["flagged_legacy_dirs"] = flagged_dirs
            res_dict["clean_artifact_dirs"] = sorted(all_top_dirs - flagged_dir_names)
        return res_dict

    art_scan = _scan_set(_iter_regular_files_no_symlinks(artifacts_root), artifacts_root, is_repo=False)
    repo_scan = _scan_set(_iter_tracked_repo_files(repo_root), repo_root, is_repo=True)

    return {
        "schema_version": "1.0",
        "generated_at": utcnow(),
        "rules": [{"id": rid, "description": desc} for rid, desc, _ in SECRET_RULES],
        "summary": {
            "total_files_scanned": art_scan["files_scanned"] + repo_scan["files_scanned"],
            "total_binary_skipped": art_scan["binary_skipped"] + repo_scan["binary_skipped"],
            "total_clean_files": art_scan["clean_files"] + repo_scan["clean_files"],
            "total_flagged_files": art_scan["flagged_files"] + repo_scan["flagged_files"],
            "hits_by_rule": hits_by_rule,
            "files_by_rule": files_by_rule,
        },
        "artifacts_scan": art_scan,
        "repo_tracked_scan": repo_scan,
    }


def _is_verified_report_dir(name: str) -> bool:
    return name.endswith("_report") or "honest_review" in name


def _is_verified_root_receipt(path: Path) -> bool:
    if path.suffix.lower() != ".json":
        return False
    name = path.name
    return (
        name.startswith("sm120_")
        or name.startswith("cpu16_t0_")
        or name.startswith("t0_cpu16_")
    )


def pack_clean_tarball(
    out_tar: Path,
    artifacts_root: Path,
    credit_pack_dir: Path,
) -> dict[str, Any]:
    """Bundle ONLY 0-hit secret-free verified reports + manifest draft + scoreboard markdown.

    Fail-closed: raises `ValueError` if either generated credit-pack deliverable has any
    secret hit, and excludes every report directory or file with >= 1 secret hit.
    """
    required_files = [
        credit_pack_dir / "partner_tracks_manifest_draft.json",
        credit_pack_dir / "platforms_used_and_scoreboard.md",
    ]
    to_pack: list[tuple[Path, str]] = []

    for req in required_files:
        if not req.is_file():
            raise FileNotFoundError(f"Required credit-pack artifact missing: {req}")
        is_bin, hits = scan_file_for_secrets(req)
        if is_bin or hits:
            raise ValueError(
                f"Refusing to pack tarball: {req.name} failed 0-hit secret scan ({len(hits)} hits)"
            )
        to_pack.append((req, f"phase3_credit_pack/{req.name}"))

    skipped_flagged_dirs: list[str] = []
    skipped_flagged_files: list[str] = []

    if artifacts_root.is_dir():
        for entry in sorted(artifacts_root.iterdir(), key=lambda p: p.name):
            if entry.is_symlink():
                continue
            if entry.resolve() == credit_pack_dir.resolve():
                continue
            if entry.is_dir() and _is_verified_report_dir(entry.name):
                dir_files = _iter_regular_files_no_symlinks(entry)
                if not dir_files:
                    continue
                dir_clean = True
                dir_candidates: list[tuple[Path, str]] = []
                for f in dir_files:
                    is_bin, hits = scan_file_for_secrets(f)
                    if is_bin:
                        continue
                    if hits:
                        dir_clean = False
                        skipped_flagged_files.append(str(f.relative_to(artifacts_root)))
                    else:
                        rel = str(f.relative_to(artifacts_root))
                        dir_candidates.append((f, f"verified_reports/{rel}"))
                if dir_clean:
                    to_pack.extend(dir_candidates)
                else:
                    skipped_flagged_dirs.append(entry.name)
            elif entry.is_file() and _is_verified_root_receipt(entry):
                is_bin, hits = scan_file_for_secrets(entry)
                if not is_bin and not hits:
                    to_pack.append((entry, f"verified_receipts/{entry.name}"))
                elif hits:
                    skipped_flagged_files.append(entry.name)

    # Final fail-closed 0-hit re-verification pass over every selected file
    for src, arcname in to_pack:
        _, hits = scan_file_for_secrets(src)
        if hits:
            raise ValueError(f"Fail-closed secret scan violation on {arcname}: {len(hits)} hits")

    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz") as tf:
        for src, arcname in sorted(to_pack, key=lambda x: x[1]):
            tf.add(src, arcname=arcname, recursive=False)

    sha256 = hashlib.sha256(out_tar.read_bytes()).hexdigest()
    return {
        "tarball_path": str(out_tar),
        "sha256": sha256,
        "packed_file_count": len(to_pack),
        "packed_members": [arc for _, arc in sorted(to_pack, key=lambda x: x[1])],
        "secret_hits_in_tarball": 0,
        "skipped_flagged_report_dirs": sorted(skipped_flagged_dirs),
        "skipped_flagged_files": sorted(skipped_flagged_files),
    }


def run_export(
    *,
    db_path: Path,
    target_cfg_path: Path | None,
    artifacts_root: Path,
    repo_root: Path,
    out_dir: Path,
    pack_clean_tar: Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    target_cfg = load_target_cfg_readonly(target_cfg_path)

    conn = open_db_readonly(db_path)
    try:
        manifest = build_partner_tracks_manifest(conn, db_path=db_path)
        scoreboard_md = build_platforms_used_and_scoreboard_md(conn, manifest, target_cfg=target_cfg)
    finally:
        conn.close()

    manifest_path = out_dir / "partner_tracks_manifest_draft.json"
    scoreboard_path = out_dir / "platforms_used_and_scoreboard.md"
    scan_path = out_dir / "trajectories_secret_scan.json"

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    scoreboard_path.write_text(scoreboard_md, encoding="utf-8")

    # Exclude only the scan report itself and any output tarball from the scan
    exclude = {scan_path}
    if pack_clean_tar is not None:
        exclude.add(pack_clean_tar)

    scan_report = scan_trajectories_and_repo(
        artifacts_root=artifacts_root,
        repo_root=repo_root,
        exclude_paths=exclude,
    )
    scan_path.write_text(json.dumps(scan_report, indent=2) + "\n", encoding="utf-8")

    result: dict[str, Any] = {
        "manifest_path": str(manifest_path),
        "scoreboard_path": str(scoreboard_path),
        "secret_scan_path": str(scan_path),
        "partner_tracks": manifest["partner_tracks"],
        "secret_scan_summary": scan_report["summary"],
        "artifacts_flagged_legacy_dirs": [
            d["dir"] for d in scan_report["artifacts_scan"]["flagged_legacy_dirs"]
        ],
    }

    if pack_clean_tar is not None:
        result["clean_tarball"] = pack_clean_tarball(
            out_tar=pack_clean_tar,
            artifacts_root=artifacts_root,
            credit_pack_dir=out_dir,
        )

    return result


def main(argv: list[str] | None = None) -> int:
    default_repo = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Export Phase 3 competition credit pack strictly read-only from memory.db."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=default_repo / "memory.db",
        help="Path to SQLite memory.db (opened strictly read-only).",
    )
    parser.add_argument(
        "--target-cfg",
        type=Path,
        default=default_repo / "target.yaml",
        help="Path to target.yaml for scored point counts.",
    )
    parser.add_argument(
        "--artifacts-root",
        type=Path,
        default=Path("./artifacts"),
        help="Artifacts directory to scan for secrets and verified reports.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=default_repo,
        help="AutoResearch git repo root for tracked-file secret scan.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("./artifacts/credit_pack"),
        help="Output directory for generated competition credit artifacts.",
    )
    parser.add_argument(
        "--pack-clean-tar",
        type=Path,
        default=None,
        help="Optional output .tar.gz path bundling ONLY 0-hit secret-free verified reports + credit pack.",
    )
    args = parser.parse_args(argv)

    summary = run_export(
        db_path=args.db,
        target_cfg_path=args.target_cfg,
        artifacts_root=args.artifacts_root,
        repo_root=args.repo_root,
        out_dir=args.out_dir,
        pack_clean_tar=args.pack_clean_tar,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
