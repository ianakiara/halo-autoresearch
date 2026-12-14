"""Hermetic unit tests for Phase 3 competition credit export (`scripts/export_competition_credit.py`)."""
from __future__ import annotations

import json
import sqlite3
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import export_competition_credit as ecc  # noqa: E402


SCHEMA_SQL = """
CREATE TABLE atoms (
    id TEXT PRIMARY KEY,
    target TEXT NOT NULL,
    workload_key TEXT NOT NULL,
    lane TEXT NOT NULL,
    operation TEXT NOT NULL,
    runtime_share REAL NOT NULL DEFAULT 0.0,
    measurement_source TEXT NOT NULL DEFAULT 'unmeasured_estimate',
    status TEXT DEFAULT 'open',
    created_at TEXT NOT NULL
);

CREATE TABLE provider_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    provider TEXT NOT NULL,
    partner_track TEXT NOT NULL,
    action TEXT NOT NULL,
    model TEXT DEFAULT '',
    atom_id TEXT DEFAULT '',
    query_or_target TEXT NOT NULL,
    evidence_summary TEXT NOT NULL,
    chars_or_tokens INTEGER DEFAULT 0,
    status TEXT DEFAULT 'ok',
    created_at TEXT NOT NULL
);

CREATE TABLE hypotheses (
    id TEXT PRIMARY KEY,
    atom_id TEXT NOT NULL,
    title TEXT NOT NULL,
    expected_e2e_gain_pct REAL NOT NULL DEFAULT 0.0,
    priority REAL NOT NULL DEFAULT 0.0,
    provider_call_ids TEXT DEFAULT '[]',
    judge_call_id INTEGER,
    judge_provider TEXT DEFAULT '',
    status TEXT DEFAULT 'queued',
    origin TEXT DEFAULT 'seeded',
    origin_audit TEXT DEFAULT '',
    context_sha TEXT DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE experiments (
    id TEXT PRIMARY KEY,
    hypothesis_id TEXT NOT NULL,
    atom_id TEXT NOT NULL,
    lane TEXT NOT NULL,
    tier TEXT NOT NULL,
    parent_commit TEXT NOT NULL,
    patch_commit TEXT DEFAULT '',
    pod_alias TEXT DEFAULT 'local',
    correctness TEXT NOT NULL,
    passed_correctness INTEGER NOT NULL DEFAULT 0,
    baseline_val TEXT NOT NULL,
    result_val TEXT NOT NULL,
    delta_pct REAL DEFAULT 0.0,
    paired_stats_json TEXT DEFAULT '{}',
    verdict TEXT NOT NULL,
    origin TEXT DEFAULT 'manual',
    promotion_scope TEXT DEFAULT 'none',
    repair_turns INTEGER DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE lessons (
    lesson_key TEXT PRIMARY KEY,
    lane TEXT NOT NULL,
    operation TEXT NOT NULL,
    model_family TEXT NOT NULL,
    lesson_type TEXT NOT NULL,
    summary TEXT NOT NULL,
    source_ref TEXT DEFAULT ''
);
"""


def _seed_temp_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(SCHEMA_SQL)

    conn.executemany(
        "INSERT INTO atoms (id, target, workload_key, lane, operation, runtime_share, measurement_source, status, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("atom_ink_ar", "gpu_inkling_sft", "gpu_8192x1", "backward_update", "attnres", 6.05, "parsed_dedup:profile", "open", "2026-12-10T01:00:00Z"),
            ("atom_ink_gmm", "gpu_inkling_sft", "gpu_8192x1", "forward", "grouped_mm", 20.78, "parsed_dedup:profile", "open", "2026-12-10T01:00:00Z"),
            ("atom_ink_h8", "gpu_inkling_sft", "gpu_8192x1", "memory", "bias_rebuild", 18.0, "team_halo116_h8", "open", "2026-12-10T01:00:00Z"),
            ("atom_m4_grpo", "gpu_mistral4_grpo", "gpu_6144x8", "execution", "packed_unlock", 0.0, "static_arch_map:f82b", "open", "2026-12-10T01:00:00Z"),
            ("atom_cpu_cc", "cpu16_shared_engine", "cpu16_6rows", "execution", "cold_compile", 79.4, "e0_measured", "open", "2026-12-10T01:00:00Z"),
            ("atom_cpu_bfd", "cpu16_shared_engine", "cpu16_6rows", "packing", "bfd_pack", 2.5, "e0_measured", "open", "2026-12-10T01:00:00Z"),
        ],
    )

    # Provider calls covering:
    # - legacy tavily mislabeled as nebius -> MUST NOT yield nebius
    # - local_splash & local_fleet -> MUST be excluded from partner_tracks
    # - Firecrawl: 1 pre-v2 ok, 2 historical /v1/scrape HTTP 410 errors, 3 post-/v2 ok, 1 post-/v2 error
    # - OpenRouter teachers (invent, synth, repair) + openai_via_openrouter judge + direct openai fallback trigger
    conn.executemany(
        "INSERT INTO provider_calls (id, provider, partner_track, action, model, atom_id, query_or_target, evidence_summary, chars_or_tokens, status, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (1, "tavily", "nebius", "search:advanced", "", "atom_ink_h8", "sm120 bias", "summary", 12000, "ok", "2026-12-10T03:00:00Z"),
            (2, "local_splash", "local_splash", "chat", "qwen-local", "atom_cpu_cc", "local test", "ok", 5000, "ok", "2026-12-10T03:01:00Z"),
            (3, "local_fleet", "local_fleet", "route", "sol-high", "atom_cpu_cc", "route test", "ok", 4000, "ok", "2026-12-10T03:02:00Z"),
            (4, "firecrawl", "firecrawl", "scrape", "", "atom_ink_h8", "https://example.org/pre", "pre-v2 ok", 10000, "ok", "2026-12-10T04:00:00Z"),
            (5, "firecrawl", "firecrawl", "scrape_error", "", "atom_ink_h8", "https://example.org/err1", 'HTTP 410 from https://api.firecrawl.dev/v1/scrape: {"code":"ENDPOINT_REMOVED"}', 0, "error", "2026-12-10T15:00:00Z"),
            (6, "firecrawl", "firecrawl", "scrape_error", "", "atom_ink_h8", "https://example.org/err2", 'HTTP 410 from https://api.firecrawl.dev/v1/scrape: {"code":"ENDPOINT_REMOVED"}', 0, "error", "2026-12-10T15:01:00Z"),
            (7, "firecrawl", "firecrawl", "v2_scrape", "", "atom_cpu_cc", "https://example.org/v2a", "[v2] doc a", 25000, "ok", "2026-12-11T01:00:00Z"),
            (8, "firecrawl", "firecrawl", "v2_scrape", "", "atom_cpu_cc", "https://example.org/v2b", "[v2] doc b", 15000, "ok", "2026-12-11T01:01:00Z"),
            (9, "firecrawl", "firecrawl", "v2_scrape", "", "atom_cpu_bfd", "https://example.org/v2c", "[v2] doc c", 5000, "ok", "2026-12-11T01:02:00Z"),
            (10, "firecrawl", "firecrawl", "v2_scrape", "", "atom_cpu_bfd", "https://example.org/v2fail", "Firecrawl /v2 scrape failed: HTTP 500", 0, "error", "2026-12-11T01:03:00Z"),
            (11, "openrouter", "openrouter", "invent_hypothesis", "google/gemini-4-hydrogen@high", "atom_cpu_cc", "invent cpu", "hyp text", 30000, "ok", "2026-12-11T01:04:00Z"),
            (12, "openai", "independent_judge", "judge_hypothesis_fallback_trigger", "gpt-6.2-sol", "atom_cpu_cc", "judge", "Direct OpenAI unavailable", 0, "fallback_to_openrouter", "2026-12-11T01:05:00Z"),
            (13, "openai_via_openrouter", "openrouter", "judge_hypothesis_fallback", "openai/gpt-6.2-sol@high", "atom_cpu_cc", "judge", "verdict", 12000, "ok", "2026-12-11T01:05:05Z"),
            (14, "openrouter", "openrouter", "synthesize_patch", "google/gemini-4-hydrogen@high", "atom_cpu_cc", "HYPOTHESIS (hyp_auto_cpu_kill): compile -O1", "diff", 22000, "ok", "2026-12-11T01:06:00Z"),
            (15, "openrouter", "openrouter", "synthesize_patch", "deepseek/deepseek-v4.1-flash@medium", "atom_ink_ar", "HYPOTHESIS (hyp_seeded_attnres): pass2 elim", "diff", 18000, "ok", "2026-12-10T14:00:00Z"),
            (16, "openrouter", "openrouter", "invent_hypothesis", "google/gemini-4-hydrogen@high", "atom_m4_grpo", "invent m4", "hyp m4", 20000, "ok", "2026-12-10T22:00:00Z"),
            (17, "openai", "independent_judge", "judge_hypothesis_fallback_trigger", "gpt-6.2-sol", "atom_m4_grpo", "judge", "Direct OpenAI unavailable", 0, "fallback_to_openrouter", "2026-12-10T22:01:00Z"),
            (18, "openai_via_openrouter", "openrouter", "judge_hypothesis_fallback", "openai/gpt-6.2-sol@high", "atom_m4_grpo", "judge", "verdict", 9000, "ok", "2026-12-10T22:01:05Z"),
            # Nebius error-only call (0 OK) must NOT qualify nebius
            (19, "nebius_token_factory", "nebius", "chat", "nebius/llama", "atom_cpu_cc", "test", "HTTP 503", 0, "error", "2026-12-11T01:10:00Z"),
        ],
    )

    conn.executemany(
        "INSERT INTO hypotheses (id, atom_id, title, expected_e2e_gain_pct, priority, provider_call_ids, judge_call_id, judge_provider, status, origin, origin_audit, context_sha, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("hyp_seeded_attnres", "atom_ink_ar", "AttnRes pass-2 elim", 2.42, 2.23, "[]", None, "", "t1_promoted", "seeded", "seeded", "aaa111", "2026-12-10T10:00:00Z"),
            ("hyp_seeded_h4", "atom_ink_gmm", "HALO-107 X1 h4", 2.49, 2.12, "[]", None, "team_aligned_h4", "t1_promoted", "seeded", "seeded", "bbb222", "2026-12-10T11:00:00Z"),
            ("hyp_auto_h8", "atom_ink_h8", "h8 saved_tensors bias rebuild", 0.04, 0.01, "[1, 4, 5, 6]", None, "openai_via_openrouter", "rejected", "autoresearch_autonomous", "team_informed", "ccc333", "2026-12-10T16:00:00Z"),
            ("hyp_auto_m4", "atom_m4_grpo", "Mistral4 GRPO packed unlock", 20.0, 4.33, "[16]", 18, "openai_via_openrouter", "synthesized", "autoresearch_autonomous", "hint_guided", "ddd444", "2026-12-10T22:02:00Z"),
            ("hyp_auto_cpu_kill", "atom_cpu_cc", "Compile C99 TUs at -O1", 11.91, 5.95, "[7, 8, 11]", 13, "openai_via_openrouter", "rejected", "autoresearch_autonomous", "blind_autonomous", "eee555", "2026-12-11T01:05:10Z"),
            ("hyp_auto_cpu_null", "atom_cpu_bfd", "BFD Phase 2 bin balance", 0.13, 0.04, "[9]", None, "openai_via_openrouter", "rejected", "autoresearch_autonomous", "blind_autonomous", "fff666", "2026-12-11T01:07:00Z"),
        ],
    )

    conn.executemany(
        "INSERT INTO experiments (id, hypothesis_id, atom_id, lane, tier, parent_commit, patch_commit, pod_alias, correctness, passed_correctness, baseline_val, result_val, delta_pct, paired_stats_json, verdict, origin, promotion_scope, repair_turns, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                "exp_t1_attnres",
                "hyp_seeded_attnres",
                "atom_ink_ar",
                "backward_update",
                "T1",
                "d35b145230df",
                "4b8c546fb845",
                "pod_b",
                "PASS",
                1,
                "base=d35b1452",
                "geomean=1.0069x pts={'seq 1k, batch 1': 1.0, 'seq 2k, batch 1': 1.0, 'seq 8k, batch 1': 1.0209}",
                0.69,
                json.dumps(
                    {
                        "geomean": 1.0069,
                        "points_measured": 3,
                        "points_outside_noise": 1,
                        "point_speedups": {"seq 1k, batch 1": 1.0, "seq 2k, batch 1": 1.0, "seq 8k, batch 1": 1.0209},
                    }
                ),
                "PROVISIONAL_WIN",
                "seeded",
                "provisional_only",
                0,
                "2026-12-10T19:00:00Z",
            ),
            (
                "exp_t1_h4",
                "hyp_seeded_h4",
                "atom_ink_gmm",
                "forward",
                "T1",
                "d35b145230df",
                "e2e7758de11f",
                "pod_b",
                "PASS",
                1,
                "base=d35b1452",
                "geomean=1.0055x (1k1=1.0166x outside noise, 2k1=1.0010x raw, 8k1=0.9933x raw)",
                0.55,
                "{}",
                "PROVISIONAL_WIN",
                "seeded",
                "provisional_only",
                0,
                "2026-12-10T19:30:00Z",
            ),
            (
                "exp_synth_h4_short",
                "hyp_seeded_h4",
                "atom_ink_gmm",
                "forward",
                "T0",
                "d35b145230df",
                "e2e7758d",
                "local",
                "LINT_OK",
                0,
                "d35b1452",
                "branch=ar/h4",
                0.0,
                "{}",
                "T0_PATCH_READY_FOR_T1",
                "seeded",
                "none",
                0,
                "2026-12-10T18:00:00Z",
            ),
            (
                "exp_t0_h8_kill",
                "hyp_auto_h8",
                "atom_ink_h8",
                "memory",
                "T0",
                "d35b145230df",
                "1cb33324",
                "pod_b",
                "T0_PROBE_FAIL(+49.5MiB,+1.33%_loss)",
                0,
                "bwd_peak=2394.94MiB",
                "bwd_peak=2444.44MiB",
                -2.07,
                "{}",
                "T0_KILLED",
                "autoresearch_autonomous",
                "none",
                0,
                "2026-12-10T20:00:00Z",
            ),
            (
                "exp_synth_m4",
                "hyp_auto_m4",
                "atom_m4_grpo",
                "execution",
                "T0",
                "f82b8c72",
                "dd4060b9",
                "local_synth",
                "LOCAL_STATIC_OK",
                0,
                "f82b8c72",
                "branch=ar/m4_grpo",
                0.0,
                "{}",
                "T0_PATCH_READY_FOR_T1",
                "autoresearch_autonomous",
                "none",
                0,
                "2026-12-10T22:50:00Z",
            ),
            (
                "exp_synth_cpu_kill",
                "hyp_auto_cpu_kill",
                "atom_cpu_cc",
                "execution",
                "T0",
                "7cddea44",
                "6645a36d13be",
                "local_synth",
                "LOCAL_STATIC_OK",
                0,
                "7cddea44",
                "branch=ar/cpu_o1",
                0.0,
                "{}",
                "T0_PATCH_READY_FOR_T1",
                "autoresearch_autonomous",
                "none",
                1,
                "2026-12-11T01:06:30Z",
            ),
            (
                "exp_t0_cpu_kill",
                "hyp_auto_cpu_kill",
                "atom_cpu_cc",
                "execution",
                "T0",
                "7cddea44",
                "6645a36d13be",
                "local_cpu16_t0",
                "BIT_EXACT_SHA256_PASS_BUT_SPEED_REGRESSED",
                1,
                "compile=356.39ms, tok=63.82ms",
                "compile=356.47ms, tok=89.09ms (0.716x)",
                -5.08,
                "{}",
                "T0_KILLED",
                "autoresearch_autonomous",
                "none",
                0,
                "2026-12-11T01:08:00Z",
            ),
            (
                "exp_t0_cpu_null",
                "hyp_auto_cpu_null",
                "atom_cpu_bfd",
                "packing",
                "T0",
                "7cddea44",
                "c2e84d1fd5e8",
                "local_cpu16_t0",
                "BIT_EXACT_SHA256_PASS_NO_STAGE_GAIN",
                1,
                "pack_bfd=10.173ms",
                "pack_bfd=10.334ms (0.9844x)",
                -1.58,
                "{}",
                "T0_NEUTRAL_NO_GAIN",
                "autoresearch_autonomous",
                "none",
                0,
                "2026-12-11T01:09:00Z",
            ),
        ],
    )

    conn.executemany(
        "INSERT INTO lessons (lesson_key, lane, operation, model_family, lesson_type, summary, source_ref) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("backward_update:fa4_sm120_relbias_killed:limit", "backward_update", "flex", "inkling2", "limit", "FA4 BACKEND='FLASH' killed on trainable relative_position_bias.", "t0:receipt"),
            ("memory:h8_killed:failure", "memory", "bias_rebuild", "inkling2", "failure", "h8 saved_tensors_hooks killed: 0 MiB saved, +49.5 MiB bwd peak.", "podq:p10k"),
        ],
    )

    conn.commit()
    conn.close()


class TestCompetitionCreditExport(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.db_path = self.tmp / "memory.db"
        _seed_temp_db(self.db_path)

        self.target_cfg_path = self.tmp / "target.yaml"
        self.target_cfg_path.write_text(
            json.dumps(
                {
                    "targets": {
                        "gpu_inkling_sft": {
                            "nproc": 1,
                            "scored_points": ["1024x1", "1024x8", "2048x1", "2048x5", "4096x1", "4096x2", "8192x1"],
                        },
                        "gpu_mistral4_grpo": {"nproc": 8, "scored_points": ["6144x8"]},
                        "cpu16_shared_engine": {
                            "nproc": 0,
                            "scored_points": ["full_sample"],
                            "shared_rows": ["r1", "r2", "r3", "r4", "r5", "r6"],
                        },
                    }
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_open_db_readonly_blocks_writes(self) -> None:
        conn = ecc.open_db_readonly(self.db_path)
        try:
            cnt = conn.execute("SELECT COUNT(*) FROM provider_calls").fetchone()[0]
            self.assertEqual(cnt, 19)
            with self.assertRaises(sqlite3.OperationalError):
                conn.execute("DELETE FROM provider_calls WHERE id = 1")
        finally:
            conn.close()

    def test_partner_manifest_excludes_nebius_local_splash_local_fleet_and_splits_firecrawl_openrouter(self) -> None:
        conn = ecc.open_db_readonly(self.db_path)
        try:
            manifest = ecc.build_partner_tracks_manifest(conn, db_path=self.db_path)
        finally:
            conn.close()

        # Strictly ONLY firecrawl + openrouter qualify
        self.assertEqual(manifest["partner_tracks"], ["firecrawl", "openrouter"])
        self.assertNotIn("nebius", manifest["partner_tracks"])
        self.assertNotIn("local_splash", manifest["partner_tracks"])
        self.assertNotIn("local_fleet", manifest["partner_tracks"])
        self.assertNotIn("tavily", manifest["partner_tracks"])
        self.assertFalse(manifest["non_partner_exclusion_checks"]["nebius_included"])
        self.assertFalse(manifest["non_partner_exclusion_checks"]["local_splash_included"])
        self.assertFalse(manifest["non_partner_exclusion_checks"]["local_fleet_included"])

        # Excluded non-partner tools explicitly recorded (including tavily mislabeled as nebius)
        excluded_by_prov = {x["provider"]: x for x in manifest["excluded_non_partner_tools"]}
        self.assertIn("tavily", excluded_by_prov)
        self.assertEqual(excluded_by_prov["tavily"]["normalized_label"], "tavily_search")
        self.assertIn("nebius", excluded_by_prov["tavily"]["raw_partner_tracks_seen"])
        self.assertIn("local_splash", excluded_by_prov)
        self.assertIn("local_fleet", excluded_by_prov)
        self.assertIn("openai", excluded_by_prov)
        self.assertEqual(excluded_by_prov["openai"]["fallback_calls"], 2)

        # Firecrawl split: 2 historical /v1 HTTP 410 errors, 1 pre-v2 ok, 3 post-v2 ok, 1 post-v2 error -> 75.0% v2_ok_rate
        fc = manifest["partners"]["firecrawl"]
        self.assertEqual(fc["ok_calls"], 4)
        self.assertEqual(fc["error_calls"], 3)
        self.assertEqual(fc["historical_v1_410_errors"], 2)
        self.assertEqual(fc["pre_v2_ok_calls"], 1)
        self.assertEqual(fc["v2_ok_calls"], 3)
        self.assertEqual(fc["v2_error_calls"], 1)
        self.assertEqual(fc["v2_ok_rate"], 0.75)
        self.assertEqual(fc["ok_volume_chars"], 55000)
        self.assertIn("hyp_auto_cpu_kill", fc["linked_hypothesis_ids"])
        self.assertIn("6645a36d", fc["linked_patch_commits"])

        # OpenRouter split: teachers vs judge_via_openrouter
        orr = manifest["partners"]["openrouter"]
        self.assertEqual(orr["ok_calls"], 6)
        self.assertEqual(orr["ok_volume_tokens"], 111000)
        self.assertEqual(orr["teachers"]["ok_calls"], 4)
        self.assertEqual(orr["teachers"]["ok_volume_tokens"], 90000)
        self.assertEqual(orr["judge_via_openrouter"]["ok_calls"], 2)
        self.assertEqual(orr["judge_via_openrouter"]["ok_volume_tokens"], 21000)
        self.assertEqual(orr["judge_via_openrouter"]["direct_openai_fallback_triggers"], 2)
        self.assertIn("hyp_seeded_attnres", orr["teachers"]["linked_hypothesis_ids"])
        self.assertIn("hyp_auto_cpu_kill", orr["teachers"]["linked_hypothesis_ids"])
        self.assertIn("4b8c546f", orr["teachers"]["linked_patch_commits"])

    def test_genuine_nebius_token_factory_ok_call_is_included_only_when_ok(self) -> None:
        # Insert a real OK Nebius Token Factory call on a copy DB
        conn_rw = sqlite3.connect(str(self.db_path))
        conn_rw.execute(
            "INSERT INTO provider_calls (provider, partner_track, action, model, atom_id, query_or_target, evidence_summary, chars_or_tokens, status, created_at) "
            "VALUES ('nebius_token_factory', 'nebius', 'chat', 'meta-llama/llama-4', 'atom_cpu_cc', 'prompt', 'resp', 4200, 'ok', '2026-12-11T02:00:00Z')"
        )
        conn_rw.commit()
        conn_rw.close()

        conn = ecc.open_db_readonly(self.db_path)
        try:
            manifest = ecc.build_partner_tracks_manifest(conn, db_path=self.db_path)
        finally:
            conn.close()
        self.assertEqual(manifest["partner_tracks"], ["firecrawl", "nebius", "openrouter"])
        self.assertEqual(manifest["partners"]["nebius"]["ok_calls"], 1)
        self.assertEqual(manifest["partners"]["nebius"]["ok_volume"], 4200)

    def test_markdown_scoreboard_has_coverage_origin_audit_kills_nulls_and_zero_hype(self) -> None:
        cfg = ecc.load_target_cfg_readonly(self.target_cfg_path)
        conn = ecc.open_db_readonly(self.db_path)
        try:
            manifest = ecc.build_partner_tracks_manifest(conn, db_path=self.db_path)
            md = ecc.build_platforms_used_and_scoreboard_md(conn, manifest, target_cfg=cfg)
        finally:
            conn.close()

        # Evidence labels
        self.assertIn("`MEASURED`", md)
        self.assertIn("`REPORTED`", md)
        self.assertIn("`ESTIMATED`", md)

        # Coverage k of n and raw vs outside-noise separation
        self.assertIn("3 of 7", md)
        self.assertIn("1.0069x", md)
        self.assertIn("1.0055x", md)
        self.assertIn("1 of 3 (1k1=1.0166x)", md)
        self.assertIn("1k1=1.0166x, 2k1=1.0010x, 8k1=0.9933x", md)

        # Autonomous vs seeded separation (seeded wins MUST NOT count as autonomous)
        self.assertIn("| Provisional T1 wins (unique `hypothesis_id`) | **0** | **2** | `MEASURED` |", md)

        # Origin & origin_audit contamination breakdown
        self.assertIn("`blind_autonomous`", md)
        self.assertIn("`hint_guided`", md)
        self.assertIn("`team_informed`", md)
        self.assertIn("`seeded`", md)

        # Kills, nulls, and blocked/held items
        self.assertIn("exp_t0_h8_kill", md)
        self.assertIn("exp_t0_cpu_kill", md)
        self.assertIn("exp_t0_cpu_null", md)
        self.assertIn("FA4 BACKEND='FLASH' killed", md)
        self.assertIn("Owner Hold", md)
        self.assertIn("Blocked on 8-GPU EP8 Host", md)

        # Zero hype adjectives
        hype_words = (
            "breakthrough",
            "revolutionary",
            "massive",
            "impressive",
            "blazing",
            "stunning",
            "game-changing",
            "spectacular",
        )
        lower_md = md.lower()
        for hw in hype_words:
            self.assertNotIn(hw, lower_md)

        # Generated markdown & manifest JSON themselves pass 0-hit secret scan
        self.assertEqual(ecc.scan_text_for_secrets(md), [])
        self.assertEqual(ecc.scan_text_for_secrets(json.dumps(manifest, indent=2)), [])

    def test_secret_scanner_catches_leaks_and_passes_clean_docs(self) -> None:
        clean_doc = (
            "# Clean report\n"
            "Local loopback 127.0.0.1 and 0.0.0.0 are safe.\n"
            "OAuth challenge: WWW-Authenticate: Bearer resource_metadata=\"https://example.org/mcp\"\n"
            "Python f-string: Authorization: Bearer {self._access_token}\n"
            "Geomean: 1.0069x (3 of 7 points).\n"
        )
        self.assertEqual(ecc.scan_text_for_secrets(clean_doc), [])

        # Assemble synthetic credential strings dynamically so static secret
        # scanners (gitleaks / trufflehog) never flag test fixtures.
        fake_sk = "-".join(["sk", "or", "v1", "testfixture" + "0" * 8])
        fake_tvly = "-".join(["tvly", "testfixture" + "0" * 6])
        fake_fc = "-".join(["fc", "testfixture" + "0" * 6])
        fake_aiza = "AIza" + "SyTestFixture" + "0" * 10
        fake_ghp = "ghp_" + "TestFixture" + "0" * 10
        fake_jwt = "eyJ" + "hbGciOiJIUzI1NiJ9." + "eyJ0ZXN0IjoxfQ"
        leaky_doc = (
            "host=198.51.100.5\n"
            "remote_host=203.0.113.99 port=22222\n"
            "lan=10.23.45.42\n"
            f"key1={fake_sk}\n"
            f"key2={fake_tvly}\n"
            f"key3={fake_fc}\n"
            f"key4={fake_aiza}\n"
            f"key5={fake_ghp}\n"
            f"auth=Bearer {fake_jwt}\n"
            "ssh_key=~/.ssh/id_ed25519\n"
            "-----BEGIN OPENSSH PRIVATE KEY-----\n"
        )
        hits = ecc.scan_text_for_secrets(leaky_doc)
        rules_hit = {h["rule"] for h in hits}
        expected_rules = {
            "raw_ip_other",
            "raw_ip_private",
            "ssh_port",
            "api_key_sk",
            "api_key_tvly",
            "api_key_fc",
            "api_key_aiza",
            "api_key_ghp",
            "bearer_token",
            "ssh_private_key_path",
            "private_key_block",
        }
        self.assertEqual(rules_hit, expected_rules)
        # Ensure raw secrets are NEVER echoed in masked fields
        for h in hits:
            self.assertNotIn("testfixture00000000", h["masked"])
            self.assertNotIn("198.51.100.5", h["masked"])
            self.assertNotIn("22222", h["masked"])

    def test_run_export_and_pack_clean_tar_excludes_flagged_legacy_dirs(self) -> None:
        art_root = self.tmp / "artifacts"
        repo_root = self.tmp / "repo"
        out_dir = art_root / "phase3_credit_pack"
        tar_path = self.tmp / "clean_bundle.tar.gz"

        # Clean report dir + clean receipt
        clean_rep = art_root / "20261211T013927Z_report"
        clean_rep.mkdir(parents=True)
        (clean_rep / "provenance_and_ledger.md").write_text("# Verified Clean Report\nGeomean 1.0069x.\n", encoding="utf-8")

        clean_rev = art_root / "20261211T0145Z_honest_review"
        clean_rev.mkdir(parents=True)
        (clean_rev / "REVIEW.md").write_text("# Honest Review\n0 autonomous wins.\n", encoding="utf-8")

        (art_root / "t0_cpu16_clean.json").write_text('{"verdict": "T0_NEUTRAL_NO_GAIN"}\n', encoding="utf-8")

        # Legacy dirty report dir (contains raw IP + synthetic API key)
        fake_leaky_key = "-".join(["sk", "proj", "leakytest" + "0" * 6])
        dirty_rep = art_root / "20261210T033159Z_report"
        dirty_rep.mkdir(parents=True)
        (dirty_rep / "provenance_and_ledger.md").write_text("Clean half\n", encoding="utf-8")
        (dirty_rep / "ledger_summary.json").write_text(
            json.dumps({"host": "198.51.100.5", "key": fake_leaky_key}) + "\n", encoding="utf-8"
        )

        # Simulated repo files
        repo_root.mkdir(parents=True)
        (repo_root / "clean_module.py").write_text("x = 1\n", encoding="utf-8")
        (repo_root / "leaky_cfg.yaml").write_text("ip: 203.0.113.20\n", encoding="utf-8")

        summary = ecc.run_export(
            db_path=self.db_path,
            target_cfg_path=self.target_cfg_path,
            artifacts_root=art_root,
            repo_root=repo_root,
            out_dir=out_dir,
            pack_clean_tar=tar_path,
        )

        self.assertEqual(summary["partner_tracks"], ["firecrawl", "openrouter"])
        self.assertEqual(summary["artifacts_flagged_legacy_dirs"], ["20261210T033159Z_report"])

        scan_data = json.loads((out_dir / "trajectories_secret_scan.json").read_text(encoding="utf-8"))
        self.assertEqual(scan_data["artifacts_scan"]["flagged_files"], 1)
        self.assertEqual(scan_data["repo_tracked_scan"]["flagged_files"], 1)
        # Scan file itself must not leak raw secret values
        scan_raw_text = (out_dir / "trajectories_secret_scan.json").read_text(encoding="utf-8")
        self.assertNotIn(fake_leaky_key, scan_raw_text)
        self.assertNotIn("198.51.100.5", scan_raw_text)

        # Clean tarball checks
        tar_info = summary["clean_tarball"]
        self.assertEqual(tar_info["secret_hits_in_tarball"], 0)
        self.assertEqual(tar_info["skipped_flagged_report_dirs"], ["20261210T033159Z_report"])
        self.assertTrue(tar_path.is_file())

        with tarfile.open(tar_path, "r:gz") as tf:
            names = tf.getnames()
            self.assertIn("phase3_credit_pack/partner_tracks_manifest_draft.json", names)
            self.assertIn("phase3_credit_pack/platforms_used_and_scoreboard.md", names)
            self.assertIn("verified_reports/20261211T013927Z_report/provenance_and_ledger.md", names)
            self.assertIn("verified_reports/20261211T0145Z_honest_review/REVIEW.md", names)
            self.assertIn("verified_receipts/t0_cpu16_clean.json", names)
            # Dirty legacy report dir must be completely excluded
            for n in names:
                self.assertNotIn("20261210T033159Z_report", n)
                member = tf.extractfile(n)
                assert member is not None
                content = member.read().decode("utf-8")
                self.assertEqual(ecc.scan_text_for_secrets(content), [])

    def test_pack_clean_tar_fails_closed_if_credit_pack_has_secret(self) -> None:
        art_root = self.tmp / "artifacts_failclosed"
        credit_dir = art_root / "phase3_credit_pack"
        credit_dir.mkdir(parents=True)
        fake_bad_key = "-".join(["sk", "proj", "badtest" + "0" * 6])
        (credit_dir / "partner_tracks_manifest_draft.json").write_text(
            json.dumps({"leak": fake_bad_key}) + "\n", encoding="utf-8"
        )
        (credit_dir / "platforms_used_and_scoreboard.md").write_text("# Clean\n", encoding="utf-8")

        with self.assertRaises(ValueError):
            ecc.pack_clean_tarball(
                out_tar=self.tmp / "should_fail.tar.gz",
                artifacts_root=art_root,
                credit_pack_dir=credit_dir,
            )


if __name__ == "__main__":
    unittest.main()
