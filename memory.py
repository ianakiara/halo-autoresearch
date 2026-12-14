"""SQLite research memory & strict provenance ledger for HALO AutoResearch v3.2.

Fixes audit #8: expected_e2e_gain_pct weights stage gain by BOTH runtime_share AND
fraction of scored benchmark points affected (`affected_points / total_scored_points`)
so single-regime levers (e.g. QKVR <=2048) are NOT scored on 8192x1 runtime share!
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB = Path(__file__).resolve().parent / "memory.db"
DEFAULT_TARGET_CFG = Path(__file__).resolve().parent / "target.yaml"

_STRICT_CPU_LANES = frozenset({"tokenization", "data_processing", "cpu"})
_CPU_TRAITS = frozenset({"cpu_data_prep", "cpu16_pinned", "native_c99_bpe", "bfd_packing", "parquet_io"})
_CPU_PACKING_HINTS = ("trl", "bfd", "pyarrow", "cpu", "c99", "parquet", "submit/opt-inkling")
_COMPOUND_FILLER_TOKENS = frozenset({"all", "models", "model", "gpus", "gpu"})
_UNIVERSAL_GPU_TRANSFER_TAGS = frozenset({"triton_sm120", "sm120", "triton", "gc", "gpu_all"})
_POD_ENV_FIELDS = frozenset(
    {"HOST", "PORT", "USER", "SSH_KEY", "PYTHON", "NUM_GPUS", "REMOTE_REPO", "REMOTE_BUNDLE", "REMOTE_SCRATCH", "ROLE"}
)
_POD_INT_FIELDS = frozenset({"port", "num_gpus"})
_INKLING_ONLY_RE = re.compile(
    r"\b(attnres|attn_res|attention_residual|messagegate|message_gate|msggate|msg_gate|"
    r"shortconv|short_conv|dynamic_short_?conv|causal_conv1d|relative_position_bias|"
    r"inkling2_loop|inkling2_attn_res|inkling2_softcap|inkling2_conv|inkling2_relative_flex|"
    r"submit/opt-inkling)\b",
    re.IGNORECASE,
)


def _json_list_str(val: Any) -> str:
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return json.dumps(parsed)
        except json.JSONDecodeError:
            pass
        return json.dumps([v.strip() for v in re.split(r"[,;]+", val) if v.strip()])
    if isinstance(val, (list, tuple, set)):
        return json.dumps(list(val))
    return "[]"


def _parse_transfer_tokens(raw: str) -> set[str]:
    text = (raw or "").strip()
    if not text:
        return set()
    if text.startswith("["):
        try:
            arr = json.loads(text)
            if isinstance(arr, list):
                return {str(x).strip().lower() for x in arr if str(x).strip()}
        except json.JSONDecodeError:
            pass
    return {tok.strip().lower() for tok in re.split(r"[,;\s]+", text) if tok.strip()}


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_yaml_or_json(path: str | Path) -> Any:
    text = Path(path).read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        import yaml  # type: ignore

        return yaml.safe_load(text)


def load_target_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load `target.yaml`, deep-merge optional gitignored sibling `pods.local.yaml`, and apply `AR_POD_*` env overrides."""
    cfg_path = Path(path) if path is not None else DEFAULT_TARGET_CFG
    cfg = dict(load_yaml_or_json(cfg_path) or {})
    pods: dict[str, dict[str, Any]] = {
        str(k): dict(v) for k, v in (cfg.get("pods") or {}).items() if isinstance(v, dict)
    }

    local_pods_path = cfg_path.parent / "pods.local.yaml"
    if local_pods_path.exists():
        overlay = load_yaml_or_json(local_pods_path) or {}
        if isinstance(overlay, dict):
            ov_pods = overlay.get("pods") if isinstance(overlay.get("pods"), dict) else {}
            for alias, pdata in ov_pods.items():
                if isinstance(pdata, dict):
                    merged = dict(pods.get(alias) or {})
                    merged.update({k: v for k, v in pdata.items() if v is not None})
                    pods[str(alias)] = merged

    # Apply environment overrides like AR_POD_A_HOST, AR_POD_B_PORT, AR_POD_B_SSH_KEY, AR_POD_B_NUM_GPUS
    # Match known multi-word field suffixes explicitly (longest-first) so group 1 does not greedily eat `_SSH` / `_NUM`.
    fields_alt = "|".join(sorted(_POD_ENV_FIELDS, key=len, reverse=True))
    env_pat = re.compile(rf"^AR_(POD_[A-Z0-9_]+)_({fields_alt})$")
    for k, val in os.environ.items():
        if not val:
            continue
        m = env_pat.match(k)
        if not m:
            continue
        alias_upper, field_upper = m.group(1), m.group(2)
        alias = alias_upper.lower()
        field = field_upper.lower()
        merged = dict(pods.get(alias) or {})
        if field in _POD_INT_FIELDS:
            try:
                merged[field] = int(val)
            except ValueError:
                continue
        else:
            merged[field] = val
        pods[alias] = merged

    # Expand `${ENV_VAR}` placeholders (e.g. `${POD_A_HOST}`) and `~` in `ssh_key` on every pod entry.
    placeholder_re = re.compile(r"\$\{([A-Z0-9_]+)\}")
    for alias, pdata in pods.items():
        for field, fval in list(pdata.items()):
            if isinstance(fval, str):
                expanded = placeholder_re.sub(lambda m: os.environ.get(m.group(1), m.group(0)), fval)
                if field == "ssh_key":
                    expanded = os.path.expanduser(expanded)
                pdata[field] = expanded

    cfg["pods"] = pods
    return cfg


SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS atoms (
    id TEXT PRIMARY KEY,
    target TEXT NOT NULL,
    workload_key TEXT NOT NULL,
    lane TEXT NOT NULL,
    operation TEXT NOT NULL,
    runtime_share REAL NOT NULL DEFAULT 0.0,
    measurement_source TEXT NOT NULL DEFAULT 'unmeasured_estimate',
    profile_commit TEXT DEFAULT '',
    bound TEXT NOT NULL,
    theoretical_headroom TEXT NOT NULL,
    target_files TEXT NOT NULL,
    hot_symbols TEXT DEFAULT '[]',
    affected_workloads TEXT NOT NULL,
    point_coverage_fraction REAL NOT NULL DEFAULT 1.0,
    correctness_contract TEXT NOT NULL,
    previous_attempts TEXT DEFAULT '[]',
    dependencies TEXT DEFAULT '[]',
    priority_score REAL DEFAULT 0.0,
    status TEXT DEFAULT 'open',
    notes TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS imported_sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    provider TEXT NOT NULL,
    category TEXT NOT NULL,
    title TEXT NOT NULL,
    url TEXT UNIQUE NOT NULL,
    chars_extracted INTEGER DEFAULT 0,
    imported_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS provider_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    provider TEXT NOT NULL,
    partner_track TEXT NOT NULL,
    action TEXT NOT NULL,
    model TEXT DEFAULT '',
    atom_id TEXT DEFAULT '',
    query_or_target TEXT NOT NULL,
    evidence_summary TEXT NOT NULL,
    raw_artifact_path TEXT DEFAULT '',
    chars_or_tokens INTEGER DEFAULT 0,
    status TEXT DEFAULT 'ok',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hypotheses (
    id TEXT PRIMARY KEY,
    atom_id TEXT NOT NULL,
    op_type TEXT NOT NULL CHECK(op_type IN ('invent', 'mutate', 'repair', 'combine')),
    title TEXT NOT NULL,
    mechanism TEXT NOT NULL,
    target_file TEXT DEFAULT '',
    target_symbols TEXT DEFAULT '[]',
    stage_gain_pct REAL NOT NULL,
    expected_e2e_gain_pct REAL NOT NULL,
    confidence REAL NOT NULL,
    experiment_cost REAL NOT NULL,
    priority REAL NOT NULL,
    provider_call_ids TEXT DEFAULT '[]',
    judge_call_id INTEGER,
    judge_provider TEXT DEFAULT '',
    status TEXT DEFAULT 'queued',
    created_at TEXT NOT NULL,
    FOREIGN KEY(atom_id) REFERENCES atoms(id)
);

CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    hypothesis_id TEXT NOT NULL,
    atom_id TEXT NOT NULL,
    lane TEXT NOT NULL,
    tier TEXT NOT NULL CHECK(tier IN ('T0', 'T1', 'T2')),
    hypothesis TEXT NOT NULL,
    mechanism TEXT NOT NULL,
    evidence TEXT NOT NULL,
    engine_commit TEXT DEFAULT '',
    parent_commit TEXT NOT NULL,
    patch_commit TEXT DEFAULT '',
    git_state TEXT NOT NULL CHECK(git_state IN ('baseline', 'provisional', 'champion', 'reverted', 'diagnostic')),
    pod_alias TEXT DEFAULT 'local',
    env_fingerprint TEXT NOT NULL,
    linter_ok INTEGER,
    correctness TEXT NOT NULL,
    passed_correctness INTEGER NOT NULL,
    baseline_val TEXT NOT NULL,
    result_val TEXT NOT NULL,
    delta_pct REAL DEFAULT 0.0,
    paired_stats_json TEXT DEFAULT '{}',
    gc_pauses INTEGER DEFAULT 0,
    verdict TEXT NOT NULL,
    lesson TEXT NOT NULL,
    next_idea TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY(hypothesis_id) REFERENCES hypotheses(id),
    FOREIGN KEY(atom_id) REFERENCES atoms(id)
);

CREATE TABLE IF NOT EXISTS lessons (
    lesson_key TEXT PRIMARY KEY,
    lane TEXT NOT NULL,
    operation TEXT NOT NULL,
    model_family TEXT NOT NULL,
    lesson_type TEXT NOT NULL CHECK(lesson_type IN ('win', 'failure', 'limit', 'hardware_rule', 'env_trap')),
    summary TEXT NOT NULL,
    transferable_to TEXT DEFAULT 'all',
    source_experiment_id TEXT DEFAULT '',
    source_ref TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


class ResearchMemory:
    def __init__(self, db_path: str | Path = DEFAULT_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()
        self.conn.commit()

    def _init_schema(self) -> None:
        """Create core tables and apply idempotent schema migrations."""
        self.conn.executescript(SCHEMA)
        self._migrate_v33()
        self._migrate_v36_multimodel()
        self._migrate_v41_audit_and_costs()

    def _migrate_v41_audit_and_costs(self) -> None:
        """Non-destructive idempotent migrations for v4.1 origin-contamination auditing on hypotheses."""
        hyp_cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(hypotheses)").fetchall()}
        if "context_sha" not in hyp_cols:
            self.conn.execute("ALTER TABLE hypotheses ADD COLUMN context_sha TEXT DEFAULT ''")
        if "origin_audit" not in hyp_cols:
            self.conn.execute("ALTER TABLE hypotheses ADD COLUMN origin_audit TEXT DEFAULT ''")
        if "origin_audit_notes" not in hyp_cols:
            self.conn.execute("ALTER TABLE hypotheses ADD COLUMN origin_audit_notes TEXT DEFAULT ''")

    def _migrate_v33(self) -> None:
        """Non-destructive idempotent migrations for v3.3 autonomous loop attribution."""
        exp_cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(experiments)").fetchall()}
        if "origin" not in exp_cols:
            self.conn.execute("ALTER TABLE experiments ADD COLUMN origin TEXT DEFAULT 'manual'")
        if "promotion_scope" not in exp_cols:
            self.conn.execute("ALTER TABLE experiments ADD COLUMN promotion_scope TEXT DEFAULT 'none'")
        if "repair_turns" not in exp_cols:
            self.conn.execute("ALTER TABLE experiments ADD COLUMN repair_turns INTEGER DEFAULT 0")
        hyp_cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(hypotheses)").fetchall()}
        if "origin" not in hyp_cols:
            self.conn.execute("ALTER TABLE hypotheses ADD COLUMN origin TEXT DEFAULT 'seeded'")
        if "test_commands" not in hyp_cols:
            self.conn.execute("ALTER TABLE hypotheses ADD COLUMN test_commands TEXT DEFAULT '[]'")
        atom_cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(atoms)").fetchall()}
        if "test_commands" not in atom_cols:
            self.conn.execute("ALTER TABLE atoms ADD COLUMN test_commands TEXT DEFAULT '[]'")

    def _migrate_v36_multimodel(self) -> None:
        """Non-destructive idempotent migrations for multi-model architecture metadata on atoms."""
        atom_cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(atoms)").fetchall()}
        if "model_family" not in atom_cols:
            self.conn.execute("ALTER TABLE atoms ADD COLUMN model_family TEXT DEFAULT ''")
        if "architecture_traits" not in atom_cols:
            self.conn.execute("ALTER TABLE atoms ADD COLUMN architecture_traits TEXT DEFAULT '[]'")

    def close(self) -> None:
        self.conn.close()

    def upsert_atom_from_profile(self, atom: dict[str, Any]) -> bool:
        """Insert atom or refresh measured profile fields WITHOUT resetting status."""
        now = utcnow()
        exists = self.conn.execute(
            "SELECT status, model_family, architecture_traits FROM atoms WHERE id=?",
            (atom["id"],),
        ).fetchone()
        model_family = str(atom.get("model_family") or "")
        has_traits = "architecture_traits" in atom and atom.get("architecture_traits") is not None
        arch_traits_json = _json_list_str(atom.get("architecture_traits")) if has_traits else "[]"
        if exists is None:
            cur = self.conn.execute(
                """
                INSERT INTO atoms (
                    id, target, workload_key, lane, operation, runtime_share, measurement_source,
                    profile_commit, bound, theoretical_headroom, target_files, hot_symbols,
                    affected_workloads, point_coverage_fraction, correctness_contract,
                    previous_attempts, dependencies, priority_score, status, notes, test_commands,
                    model_family, architecture_traits, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    atom["id"],
                    atom["target"],
                    atom["workload_key"],
                    atom["lane"],
                    atom["operation"],
                    float(atom.get("runtime_share", 0.0)),
                    atom.get("measurement_source", "unmeasured_estimate"),
                    atom.get("profile_commit", ""),
                    atom.get("bound", "unknown"),
                    atom.get("theoretical_headroom", ""),
                    json.dumps(atom.get("target_files", [])),
                    json.dumps(atom.get("hot_symbols", [])),
                    json.dumps(atom.get("affected_workloads", [])),
                    float(atom.get("point_coverage_fraction", 1.0)),
                    atom.get("correctness_contract", ""),
                    json.dumps(atom.get("previous_attempts", [])),
                    json.dumps(atom.get("dependencies", [])),
                    float(atom.get("priority_score", 0.0)),
                    atom.get("status", "open"),
                    atom.get("notes", ""),
                    json.dumps(atom.get("test_commands", [])),
                    model_family,
                    arch_traits_json,
                    now,
                    now,
                ),
            )
            self.conn.commit()
            return cur.rowcount > 0
        eff_family = model_family or str(exists["model_family"] or "")
        eff_traits = arch_traits_json if has_traits else str(exists["architecture_traits"] or "[]")
        self.conn.execute(
            """
            UPDATE atoms SET
                workload_key=?, runtime_share=?, measurement_source=?, profile_commit=?,
                theoretical_headroom=?, target_files=?, hot_symbols=?, affected_workloads=?,
                point_coverage_fraction=?, priority_score=?, test_commands=?,
                model_family=?, architecture_traits=?, updated_at=?
            WHERE id=?
            """,
            (
                atom["workload_key"],
                float(atom.get("runtime_share", 0.0)),
                atom.get("measurement_source", "unmeasured_estimate"),
                atom.get("profile_commit", ""),
                atom.get("theoretical_headroom", ""),
                json.dumps(atom.get("target_files", [])),
                json.dumps(atom.get("hot_symbols", [])),
                json.dumps(atom.get("affected_workloads", [])),
                float(atom.get("point_coverage_fraction", 1.0)),
                float(atom.get("priority_score", 0.0)),
                json.dumps(atom.get("test_commands", [])),
                eff_family,
                eff_traits,
                now,
                atom["id"],
            ),
        )
        if atom.get("status") == "external_blocker":
            self.conn.execute("UPDATE atoms SET status='external_blocker' WHERE id=?", (atom["id"],))
        self.conn.commit()
        return False

    def seed_atom_idempotent(self, atom: dict[str, Any]) -> bool:
        now = utcnow()
        cur = self.conn.execute(
            """
            INSERT OR IGNORE INTO atoms (
                id, target, workload_key, lane, operation, runtime_share, measurement_source,
                profile_commit, bound, theoretical_headroom, target_files, hot_symbols,
                affected_workloads, point_coverage_fraction, correctness_contract,
                previous_attempts, dependencies, priority_score, status, notes, test_commands,
                model_family, architecture_traits, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                atom["id"],
                atom["target"],
                atom["workload_key"],
                atom["lane"],
                atom["operation"],
                float(atom.get("runtime_share", 0.0)),
                atom.get("measurement_source", "unmeasured_estimate"),
                atom.get("profile_commit", ""),
                atom.get("bound", "unknown"),
                atom.get("theoretical_headroom", ""),
                json.dumps(atom.get("target_files", [])),
                json.dumps(atom.get("hot_symbols", [])),
                json.dumps(atom.get("affected_workloads", [])),
                float(atom.get("point_coverage_fraction", 1.0)),
                atom.get("correctness_contract", ""),
                json.dumps(atom.get("previous_attempts", [])),
                json.dumps(atom.get("dependencies", [])),
                float(atom.get("priority_score", 0.0)),
                atom.get("status", "open"),
                atom.get("notes", ""),
                json.dumps(atom.get("test_commands", [])),
                str(atom.get("model_family") or ""),
                _json_list_str(atom.get("architecture_traits")),
                now,
                now,
            ),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def import_source_idempotent(
        self, provider: str, category: str, title: str, url: str, chars_extracted: int
    ) -> bool:
        cur = self.conn.execute(
            """
            INSERT OR IGNORE INTO imported_sources (
                provider, category, title, url, chars_extracted, imported_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (provider, category, title, url, int(chars_extracted), utcnow()),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def log_provider_call(
        self,
        provider: str,
        partner_track: str,
        action: str,
        query_or_target: str,
        evidence_summary: str,
        *,
        model: str = "",
        atom_id: str = "",
        raw_artifact_path: str = "",
        chars_or_tokens: int = 0,
        status: str = "ok",
    ) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO provider_calls (
                provider, partner_track, action, model, atom_id, query_or_target,
                evidence_summary, raw_artifact_path, chars_or_tokens, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                provider,
                partner_track,
                action,
                model,
                atom_id,
                query_or_target[:500],
                evidence_summary[:2000],
                raw_artifact_path,
                int(chars_or_tokens),
                status,
                utcnow(),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def add_hypothesis(self, hyp: dict[str, Any], *, overwrite: bool = False) -> bool:
        """Compute point-coverage-weighted E2E gain:
        expected_e2e_gain_pct = stage_gain_pct * (runtime_share / 100) * point_coverage_fraction.
        """
        atom = self.conn.execute(
            "SELECT runtime_share, point_coverage_fraction FROM atoms WHERE id=?", (hyp["atom_id"],)
        ).fetchone()
        if atom is None:
            raise ValueError(f"Unknown atom_id: {hyp['atom_id']}")
        share = float(atom["runtime_share"])
        cov = float(atom["point_coverage_fraction"])
        stage_gain = float(hyp["stage_gain_pct"])
        if hyp.get("expected_e2e_gain_pct") is not None:
            e2e_gain = float(hyp["expected_e2e_gain_pct"])
        else:
            e2e_gain = stage_gain * (share / 100.0) * cov if share > 0 else stage_gain * cov
        conf = max(0.0, min(1.0, float(hyp["confidence"])))
        cost = max(0.1, float(hyp["experiment_cost"]))
        prio = (e2e_gain * conf) / cost
        verb = "INSERT OR REPLACE" if overwrite else "INSERT OR IGNORE"
        orig_ts = None
        if overwrite:
            prev = self.conn.execute("SELECT created_at FROM hypotheses WHERE id=?", (hyp["id"],)).fetchone()
            if prev is not None and prev["created_at"]:
                orig_ts = prev["created_at"]
        cur = self.conn.execute(
            f"""
            {verb} INTO hypotheses (
                id, atom_id, op_type, title, mechanism, target_file, target_symbols,
                stage_gain_pct, expected_e2e_gain_pct, confidence, experiment_cost,
                priority, provider_call_ids, judge_call_id, judge_provider, status,
                origin, test_commands, context_sha, origin_audit, origin_audit_notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                hyp["id"],
                hyp["atom_id"],
                hyp["op_type"],
                hyp["title"],
                hyp["mechanism"],
                hyp.get("target_file", ""),
                json.dumps(hyp.get("target_symbols", [])),
                round(stage_gain, 3),
                round(e2e_gain, 3),
                round(conf, 3),
                round(cost, 3),
                round(prio, 4),
                json.dumps(hyp.get("provider_call_ids", [])),
                hyp.get("judge_call_id"),
                hyp.get("judge_provider", ""),
                hyp.get("status", "queued"),
                hyp.get("origin", "seeded"),
                json.dumps(hyp.get("test_commands", [])),
                str(hyp.get("context_sha") or ""),
                str(hyp.get("origin_audit") or ("seeded" if hyp.get("origin", "seeded") != "autoresearch_autonomous" else "")),
                str(hyp.get("origin_audit_notes") or ""),
                orig_ts or utcnow(),
            ),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def record_experiment(self, exp: dict[str, Any]) -> None:
        hyp_row = self.conn.execute("SELECT created_at FROM hypotheses WHERE id=?", (exp["hypothesis_id"],)).fetchone()
        if hyp_row is None:
            raise ValueError(
                f"CAUSAL_PROVENANCE_VOID: hypothesis_id `{exp['hypothesis_id']}` does not exist in hypotheses table"
            )
        linter_val = None if exp.get("linter_ok") is None else (1 if exp["linter_ok"] else 0)
        self.conn.execute(
            """
            INSERT OR REPLACE INTO experiments (
                id, hypothesis_id, atom_id, lane, tier, hypothesis, mechanism, evidence,
                engine_commit, parent_commit, patch_commit, git_state, pod_alias,
                env_fingerprint, linter_ok, correctness, passed_correctness,
                baseline_val, result_val, delta_pct, paired_stats_json, gc_pauses,
                verdict, lesson, next_idea, origin, promotion_scope, repair_turns, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                exp["id"],
                exp["hypothesis_id"],
                exp["atom_id"],
                exp["lane"],
                exp["tier"],
                exp["hypothesis"],
                exp["mechanism"],
                exp["evidence"],
                exp.get("engine_commit", ""),
                exp["parent_commit"],
                exp.get("patch_commit", ""),
                exp["git_state"],
                exp.get("pod_alias", "local"),
                json.dumps(exp.get("env_fingerprint", {})),
                linter_val,
                exp["correctness"],
                1 if exp.get("passed_correctness", False) else 0,
                str(exp["baseline_val"]),
                str(exp["result_val"]),
                float(exp.get("delta_pct", 0.0)),
                json.dumps(exp.get("paired_stats", {})),
                int(exp.get("gc_pauses", 0)),
                exp["verdict"],
                exp["lesson"],
                exp.get("next_idea", ""),
                exp.get("origin", "manual"),
                exp.get("promotion_scope", "none"),
                int(exp.get("repair_turns", 0)),
                utcnow(),
            ),
        )
        self.conn.commit()

    def upsert_lesson(
        self,
        lesson_key: str,
        lane: str,
        operation: str,
        model_family: str,
        lesson_type: str,
        summary: str,
        *,
        transferable_to: str = "all",
        source_experiment_id: str = "",
        source_ref: str = "",
    ) -> None:
        now = utcnow()
        self.conn.execute(
            """
            INSERT INTO lessons (
                lesson_key, lane, operation, model_family, lesson_type, summary,
                transferable_to, source_experiment_id, source_ref, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(lesson_key) DO UPDATE SET
                lane=excluded.lane,
                operation=excluded.operation,
                model_family=excluded.model_family,
                lesson_type=excluded.lesson_type,
                summary=excluded.summary,
                transferable_to=excluded.transferable_to,
                source_experiment_id=excluded.source_experiment_id,
                source_ref=excluded.source_ref,
                updated_at=excluded.updated_at
            """,
            (
                lesson_key,
                lane,
                operation,
                model_family,
                lesson_type,
                summary,
                transferable_to,
                source_experiment_id,
                source_ref,
                now,
                now,
            ),
        )
        self.conn.commit()

    def top_atoms(self, target: str | None = None, limit: int = 25) -> list[dict[str, Any]]:
        if target:
            rows = self.conn.execute(
                "SELECT * FROM atoms WHERE target=? ORDER BY runtime_share DESC LIMIT ?",
                (target, limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM atoms ORDER BY target, runtime_share DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def summary_counts(self) -> dict[str, int]:
        out = {}
        for tbl in ("atoms", "imported_sources", "provider_calls", "hypotheses", "experiments", "lessons"):
            out[tbl] = int(self.conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
        return out

    def relevant_lessons(
        self,
        lane: str,
        operation: str,
        *,
        model_family: str = "",
        architecture_traits: list[str] | None = None,
        target: str = "",
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Return architecture-scoped & trait-transferable lessons without cross-family leakage.

        Matches lessons for the same `model_family` OR whose `transferable_to` overlaps
        `architecture_traits` or generalizable tags (`all`, `triton_sm120`, `all_sm120_models`, `moe`).
        Detects CPU mode via `target.startswith("cpu_")` / CPU traits / strict CPU lanes (never treating
        GPU `packing` lanes like Mistral4 GRPO as CPU!). Never leaks Inkling-only lessons into non-Inkling targets.
        """
        req_lane = (lane or "").strip().lower()
        req_op = (operation or "").strip().lower()
        req_family = (model_family or "").strip().lower()
        req_target = (target or "").strip().lower()
        traits_explicit = architecture_traits is not None
        req_traits = {str(t).strip().lower() for t in (architecture_traits or []) if str(t).strip()}
        req_traits_expanded: set[str] = set(req_traits)
        for tr in list(req_traits):
            for part in tr.split("_"):
                if part:
                    req_traits_expanded.add(part)
        if req_family:
            req_traits_expanded.add(req_family)

        req_is_cpu = bool(
            req_target.startswith("cpu_")
            or bool(req_traits & _CPU_TRAITS)
            or (req_lane in _STRICT_CPU_LANES)
            or (
                req_lane == "packing"
                and not req_target.startswith("gpu_")
                and not (req_traits_expanded & {"gpu", "sm120", "triton", "grpo", "mla", "moe"})
                and any(k in req_op for k in _CPU_PACKING_HINTS)
            )
        )

        rows = self.conn.execute("SELECT * FROM lessons ORDER BY updated_at DESC").fetchall()
        scored: list[tuple[int, str, dict[str, Any]]] = []
        for r in rows:
            d = dict(r)
            row_lane = str(d.get("lane") or "").strip().lower()
            row_op = str(d.get("operation") or "").strip().lower()
            row_family = str(d.get("model_family") or "").strip().lower()
            row_type = str(d.get("lesson_type") or "").strip().lower()
            trans_tokens = _parse_transfer_tokens(str(d.get("transferable_to") or ""))
            blob = f"{d.get('lesson_key', '')} {d.get('operation', '')} {d.get('summary', '')}"
            blob_lower = blob.lower()
            row_is_cpu = bool(
                row_lane in _STRICT_CPU_LANES
                or (row_lane == "packing" and any(k in blob_lower for k in _CPU_PACKING_HINTS))
            )

            # Never mix CPU-only and GPU-only lessons unless exact operation match
            op_exact = bool(req_op and row_op == req_op)
            if req_lane and row_lane and (req_is_cpu != row_is_cpu) and not op_exact:
                continue

            # Strictly prevent Inkling-only mechanisms from leaking into non-Inkling families
            if req_family and req_family != "inkling2":
                m_ink = _INKLING_ONLY_RE.search(blob)
                if m_ink:
                    tok = m_ink.group(0).lower()
                    # Only allow if the target explicitly declares that mechanism in architecture_traits
                    if tok not in req_traits and tok.replace("_", "") not in {t.replace("_", "") for t in req_traits}:
                        continue

            same_family = bool(req_family and row_family == req_family)
            is_all = "all" in trans_tokens
            direct_trait = bool(trans_tokens & req_traits)
            compound_trait = False
            compound_universal_gpu = False
            for tok in trans_tokens:
                if "_" in tok:
                    parts = [p for p in tok.split("_") if p and p not in _COMPOUND_FILLER_TOKENS]
                    if parts and all(p in req_traits_expanded for p in parts):
                        compound_trait = True
                        break
                    if (not req_is_cpu) and parts and all(p in _UNIVERSAL_GPU_TRANSFER_TAGS for p in parts):
                        compound_universal_gpu = True
            universal_gpu = (not req_is_cpu) and (
                bool(trans_tokens & _UNIVERSAL_GPU_TRANSFER_TAGS) or compound_universal_gpu
            )
            moe_transfer = (
                (not req_is_cpu)
                and bool(trans_tokens & {"moe", "sm120_moe"})
                and (
                    "moe" in req_traits_expanded
                    or (not traits_explicit)
                    or any(k in req_op for k in ("moe", "grouped_mm", "expert"))
                )
            )

            # Determine model/trait eligibility
            if req_family or traits_explicit:
                compatible = same_family or direct_trait or compound_trait or universal_gpu or moe_transfer or is_all
                if not compatible:
                    continue

            lane_match = bool(req_lane and row_lane == req_lane)
            op_substr = bool(req_op and row_op and (req_op in row_op or row_op in req_op))
            # Generic `all` lessons must match lane, operation, or be a hardware_rule/env_trap
            if (
                is_all
                and not (same_family or direct_trait or compound_trait or universal_gpu or moe_transfer)
                and not (lane_match or op_exact or op_substr or row_type in ("hardware_rule", "env_trap"))
            ):
                continue

            score = 0
            if same_family:
                score += 40
            if op_exact:
                score += 35
            elif op_substr:
                score += 18
            if lane_match:
                score += 20
            if direct_trait or compound_trait:
                score += 16
            if universal_gpu or moe_transfer:
                score += 12
            if is_all:
                score += 5
            if row_type == "hardware_rule":
                score += 4
            if score <= 0:
                continue
            scored.append((score, str(d.get("updated_at") or ""), d))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[: max(0, int(limit))]]

    def _scoreboard_slice(self, target: str | None = None) -> dict[str, Any]:
        if target:
            auto_hyps = int(
                self.conn.execute(
                    "SELECT COUNT(*) FROM hypotheses h JOIN atoms a ON h.atom_id=a.id "
                    "WHERE h.origin='autoresearch_autonomous' AND a.target=?",
                    (target,),
                ).fetchone()[0]
            )
            auto_exps = [
                dict(r)
                for r in self.conn.execute(
                    "SELECT e.id, e.hypothesis_id, e.tier, e.verdict, e.promotion_scope, e.delta_pct, "
                    "e.repair_turns, e.patch_commit, e.parent_commit "
                    "FROM experiments e JOIN atoms a ON e.atom_id=a.id "
                    "WHERE e.origin='autoresearch_autonomous' AND a.target=? ORDER BY e.created_at",
                    (target,),
                ).fetchall()
            ]
            seeded_wins = [
                dict(r)
                for r in self.conn.execute(
                    "SELECT e.id, e.hypothesis_id, e.tier, e.verdict, e.promotion_scope, e.delta_pct, "
                    "e.patch_commit, e.parent_commit "
                    "FROM experiments e JOIN atoms a ON e.atom_id=a.id "
                    "WHERE COALESCE(e.origin, '') != 'autoresearch_autonomous' AND a.target=? "
                    "AND e.promotion_scope IN ('provisional_only', 'official_champion') ORDER BY e.created_at",
                    (target,),
                ).fetchall()
            ]
        else:
            auto_hyps = int(
                self.conn.execute("SELECT COUNT(*) FROM hypotheses WHERE origin='autoresearch_autonomous'").fetchone()[0]
            )
            auto_exps = [
                dict(r)
                for r in self.conn.execute(
                    "SELECT id, hypothesis_id, tier, verdict, promotion_scope, delta_pct, repair_turns, patch_commit, parent_commit "
                    "FROM experiments WHERE origin='autoresearch_autonomous' ORDER BY created_at"
                ).fetchall()
            ]
            seeded_wins = [
                dict(r)
                for r in self.conn.execute(
                    "SELECT id, hypothesis_id, tier, verdict, promotion_scope, delta_pct, patch_commit, parent_commit "
                    "FROM experiments WHERE COALESCE(origin, '') != 'autoresearch_autonomous' "
                    "AND promotion_scope IN ('provisional_only', 'official_champion') ORDER BY created_at"
                ).fetchall()
            ]

        synth_ready_commits = {
            str(e["patch_commit"])
            for e in auto_exps
            if e["tier"] == "T0" and e["verdict"] == "T0_PATCH_READY_FOR_T1" and str(e.get("patch_commit") or "").strip()
        }
        repair_recovery_commits = {
            str(e["patch_commit"])
            for e in auto_exps
            if e["tier"] == "T0"
            and e["verdict"] == "T0_PATCH_READY_FOR_T1"
            and int(e.get("repair_turns") or 0) > 0
            and str(e.get("patch_commit") or "").strip()
        }
        patches_synthesized = len(synth_ready_commits)
        repair_recoveries = len(repair_recovery_commits)
        t0_kills = sum(
            1
            for e in auto_exps
            if e["tier"] == "T0"
            and e["verdict"] != "T0_SYNTHESIS_FAILED"
            and ("FAIL" in e["verdict"] or "REJECT" in e["verdict"] or "KILL" in e["verdict"] or "VOID" in e["verdict"])
        )
        provisional_wins = [e for e in auto_exps if e.get("promotion_scope") == "provisional_only"]
        official_wins = [e for e in auto_exps if e.get("promotion_scope") == "official_champion"]
        unique_auto_prov_hyps = sorted({e["hypothesis_id"] for e in provisional_wins if e.get("hypothesis_id")})
        unique_seeded_prov_hyps = sorted(
            {
                w["hypothesis_id"]
                for w in seeded_wins
                if w.get("promotion_scope") == "provisional_only" and w.get("hypothesis_id")
            }
        )
        unique_official_hyps = sorted({e["hypothesis_id"] for e in official_wins if e.get("hypothesis_id")})
        return {
            "autonomous_hypotheses": auto_hyps,
            "autonomous_experiments": len(auto_exps),
            "patches_synthesized": patches_synthesized,
            "repair_recoveries": repair_recoveries,
            "t0_kills": t0_kills,
            "autonomous_provisional_wins": len(unique_auto_prov_hyps),
            "autonomous_provisional_win_runs": len(provisional_wins),
            "autonomous_provisional_win_hypotheses": unique_auto_prov_hyps,
            "seeded_provisional_wins": len(unique_seeded_prov_hyps),
            "official_champion_wins": len(unique_official_hyps),
            "provisional_win_ids": [w["id"] for w in provisional_wins],
        }

    def autonomous_scoreboard(self, target: str | None = None) -> dict[str, Any]:
        """Track strictly what AutoResearch ITSELF discovered, coded, repaired, and won,
        separating genuinely autonomous wins from seeded/re-verified levers without multiplying unmatched runs.

        Supports optional `target` filtering and always includes a per-target `by_target` breakdown
        (each deduplicated by unique `hypothesis_id`).
        """
        note = (
            "Counts are deduplicated by unique hypothesis_id (rebasing/re-measuring one lever counts as 1 win, not 2). "
            "Authoritative cumulative speedup requires a direct stacked compare.py measurement against the reference base."
        )
        if target:
            sliced = self._scoreboard_slice(target)
            return {
                **sliced,
                "target": target,
                "by_target": {target: dict(sliced)},
                "note": note,
            }

        overall = self._scoreboard_slice(None)
        targets = [
            str(r["target"])
            for r in self.conn.execute("SELECT DISTINCT target FROM atoms ORDER BY target").fetchall()
            if r["target"]
        ]
        by_target = {tgt: self._scoreboard_slice(tgt) for tgt in targets}
        return {
            **overall,
            "by_target": by_target,
            "note": note,
        }

    def cost_accounting(self) -> dict[str, Any]:
        """T12: Estimate token/call/USD/pod-minute costs per hypothesis, patch, and win directly from SQLite.

        `local_splash` (self-hosted local models) and `local_fleet` (subscription lanes) are strictly priced at
        $0.00 direct API spend while still reporting their tokens/calls transparently in `local_tokens`/`fleet_calls`.
        """
        # Conservative blended unit estimates (USD): OpenRouter LLM ~$5/1M tokens, Tavily ~$0.008/call, Firecrawl ~$0.005/ok call
        llm_providers = {"openrouter", "openai_via_openrouter", "openai"}
        rows = [dict(r) for r in self.conn.execute("SELECT provider, status, chars_or_tokens FROM provider_calls").fetchall()]
        llm_tokens = 0
        tavily_ok = 0
        firecrawl_ok = 0
        local_tokens = 0
        local_calls = 0
        fleet_calls = 0
        fleet_tokens = 0
        for r in rows:
            if r["status"] != "ok":
                continue
            p = str(r["provider"] or "")
            vol = int(r["chars_or_tokens"] or 0)
            if p in llm_providers:
                llm_tokens += vol
            elif p == "tavily":
                tavily_ok += 1
            elif p in ("firecrawl", "firecrawl_alexandria"):
                firecrawl_ok += 1
            elif p == "local_splash":
                local_calls += 1
                local_tokens += vol
            elif p == "local_fleet":
                fleet_calls += 1
                fleet_tokens += vol

        llm_usd = round((llm_tokens / 1_000_000.0) * 5.0, 4)
        tavily_usd = round(tavily_ok * 0.008, 4)
        firecrawl_usd = round(firecrawl_ok * 0.005, 4)
        total_est_usd = round(llm_usd + tavily_usd + firecrawl_usd, 4)

        sb = self.autonomous_scoreboard()
        n_auto_hyps = max(int(sb.get("autonomous_hypotheses") or 0), 0)
        n_patches = max(int(sb.get("patches_synthesized") or 0), 0)
        n_auto_wins = max(int(sb.get("autonomous_provisional_wins") or 0), 0)
        n_all_wins = n_auto_wins + max(int(sb.get("seeded_provisional_wins") or 0), 0)

        # Count T1/T2 pod experiments (~45 min per 3-pt compare.py x3 run)
        t1_t2_runs = int(
            self.conn.execute(
                "SELECT COUNT(*) FROM experiments WHERE tier IN ('T1', 'T2') AND COALESCE(pod_alias, '') NOT IN ('', 'local', 'local_synth')"
            ).fetchone()[0]
        )
        est_pod_minutes = t1_t2_runs * 45

        audit_rows = self.conn.execute(
            "SELECT COALESCE(NULLIF(origin_audit, ''), 'unaudited') AS oa, COUNT(*) AS n "
            "FROM hypotheses WHERE origin='autoresearch_autonomous' GROUP BY oa ORDER BY oa"
        ).fetchall()
        by_origin_audit = {str(r["oa"]): int(r["n"]) for r in audit_rows}

        return {
            "estimation_basis": "blended_public_rates(llm=$5/1M_tok, tavily=$0.008/ok_call, firecrawl=$0.005/ok_call, local_splash=$0, local_fleet=$0_api, t1_run=45_pod_min)",
            "llm_tokens_ok": llm_tokens,
            "local_tokens": local_tokens,
            "local_calls": local_calls,
            "fleet_calls": fleet_calls,
            "fleet_tokens": fleet_tokens,
            "tavily_ok_calls": tavily_ok,
            "firecrawl_ok_calls": firecrawl_ok,
            "llm_est_usd": llm_usd,
            "tavily_est_usd": tavily_usd,
            "firecrawl_est_usd": firecrawl_usd,
            "total_est_usd": total_est_usd,
            "t1_t2_pod_runs": t1_t2_runs,
            "est_pod_minutes": est_pod_minutes,
            "est_usd_per_auto_hypothesis": round(total_est_usd / n_auto_hyps, 4) if n_auto_hyps else None,
            "est_usd_per_synthesized_patch": round(total_est_usd / n_patches, 4) if n_patches else None,
            "est_usd_per_auto_win": round(total_est_usd / n_auto_wins, 4) if n_auto_wins else None,
            "est_usd_per_any_t1_win": round(total_est_usd / n_all_wins, 4) if n_all_wins else None,
            "autonomous_by_origin_audit": by_origin_audit,
        }

    def partner_usage_export(self) -> dict[str, Any]:
        """T18: Strict competition partner-track usage export (ONLY real verified Halo partners actually used).

        Per Halo README.md:107, `nebius` requires Nebius Token Factory — Tavily is NEVER credited as `nebius`.
        """
        allowed_partners = {"modal", "baseten", "nebius", "openrouter", "firecrawl", "lovable", "white-circle"}
        rows = [
            dict(r)
            for r in self.conn.execute(
                "SELECT provider, partner_track, status, COUNT(*) AS calls, SUM(chars_or_tokens) AS volume "
                "FROM provider_calls GROUP BY provider, partner_track, status ORDER BY provider, status"
            ).fetchall()
        ]
        by_partner: dict[str, dict[str, Any]] = {}
        excluded_non_partner: list[dict[str, Any]] = []
        for r in rows:
            prov = str(r["provider"] or "")
            pt = str(r["partner_track"] or "")
            # Hard guards: Tavily NEVER maps to Nebius; local_splash & local_fleet are NEVER competition partner tracks
            if prov == "tavily":
                pt = "tavily_search"
            elif prov == "local_splash":
                pt = "local_self_hosted"
            elif prov == "local_fleet":
                pt = "subscription_fleet"
            elif prov in ("openrouter", "openai_via_openrouter"):
                pt = "openrouter"
            elif prov in ("firecrawl", "firecrawl_alexandria"):
                pt = "firecrawl"

            if pt in allowed_partners:
                slot = by_partner.setdefault(
                    pt,
                    {"partner_track": pt, "ok_calls": 0, "error_calls": 0, "fallback_calls": 0, "ok_volume": 0, "providers": []},
                )
                if prov not in slot["providers"]:
                    slot["providers"].append(prov)
                if r["status"] == "ok":
                    slot["ok_calls"] += int(r["calls"] or 0)
                    slot["ok_volume"] += int(r["volume"] or 0)
                elif "fallback" in str(r["status"]):
                    slot["fallback_calls"] += int(r["calls"] or 0)
                else:
                    slot["error_calls"] += int(r["calls"] or 0)
            else:
                excluded_non_partner.append(
                    {"provider": prov, "label": pt, "status": r["status"], "calls": int(r["calls"] or 0)}
                )

        verified_tracks = sorted(pt for pt, info in by_partner.items() if info["ok_calls"] > 0)
        return {
            "generated_at": utcnow(),
            "partner_tracks": verified_tracks,
            "by_partner": {k: by_partner[k] for k in verified_tracks},
            "excluded_non_partner_tools": excluded_non_partner,
            "compliance_note": "Strictly derived from provider_calls OK rows. Tavily web search is excluded from Nebius (Nebius requires Token Factory per README.md:107).",
        }
