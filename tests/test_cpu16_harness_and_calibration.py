#!/usr/bin/env python3
"""Hermetic pure-Python unit tests for `cpu16_t0_harness.py` and `scripts/calibrate_judge_rejections.py`."""
from __future__ import annotations

import base64
import json
import sqlite3
import sys
import tempfile
import time
import unittest
import zlib
from pathlib import Path
from unittest import mock

AUTORESEARCH_DIR = Path(__file__).resolve().parent.parent
if str(AUTORESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(AUTORESEARCH_DIR))
SCRIPTS_DIR = AUTORESEARCH_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import calibrate_judge_rejections as cal  # noqa: E402
import cpu16_t0_harness as harness  # noqa: E402


class TestCpu16HarnessHelpers(unittest.TestCase):
    def test_pretok_mode_builders_cover_o200k_cl100k_mistral(self) -> None:
        seen_regexes: dict[str, str] = {}
        with tempfile.TemporaryDirectory() as td:
            for mode in ("o200k", "cl100k", "mistral"):
                out_p = Path(td) / f"tok_{mode}.json"
                built = harness.build_synthetic_bpe_tokenizer_json(out_p, num_merges=256, pretok_mode=mode)
                self.assertEqual(built, out_p)
                doc = json.loads(out_p.read_text(encoding="utf-8"))
                self.assertEqual(doc["model"]["type"], "BPE")
                self.assertGreaterEqual(len(doc["model"]["merges"]), 256)
                self.assertEqual(doc["added_tokens"][0]["content"], "<|endoftext|>")
                pretoks = doc["pre_tokenizer"]["pretokenizers"]
                self.assertEqual(pretoks[0]["type"], "Split")
                self.assertEqual(pretoks[1]["type"], "ByteLevel")
                rx = pretoks[0]["pattern"]["Regex"]
                self.assertEqual(rx, harness.PRETOK_REGEXES[mode])
                seen_regexes[mode] = rx

            # All three pre-tokenizer regexes must be distinct
            self.assertEqual(len(set(seen_regexes.values())), 3)

            with self.assertRaises(ValueError):
                harness.build_synthetic_bpe_tokenizer_json(Path(td) / "bad.json", num_merges=64, pretok_mode="unknown")

    def test_snappy_block_roundtrip_all_tag_paths(self) -> None:
        cases = [
            b"",
            b"x",
            b"ab",
            b"xyz",
            bytes((i * 73 + 19) & 0xFF for i in range(512)),  # incompressible >60B literals
            b"A" * 512,  # single-byte RLE (offset == 1)
            b"abc" * 200,  # overlapping periodic match (1 < offset < copy_len)
            b"0123456789abcdef" * 16 + bytes((i * 37) & 0xFF for i in range(3000)) + b"0123456789abcdef" * 16,  # >2047 offset
        ]
        for raw in cases:
            comp = harness.snappy_compress_block(raw)
            decoded = harness.snappy_decompress_block_py(comp, expected_len=len(raw))
            self.assertEqual(decoded, raw)

        # Verify length-mismatch guard rejects bad header expectation
        comp_sample = harness.snappy_compress_block(b"hello world " * 20)
        with self.assertRaises(ValueError):
            harness.snappy_decompress_block_py(comp_sample, expected_len=len(b"hello world " * 20) + 1)

        # Verify 64 KiB Parquet-style Snappy page generator round-trips bit-exactly with matching SHA-256
        pages, expected_sha, total_bytes = harness.build_snappy_test_pages(
            num_distinct=4,
            page_bytes=65536,
            total_pages=8,
        )
        self.assertEqual(len(pages), 8)
        self.assertEqual(total_bytes, 8 * 65536)
        import hashlib

        h = hashlib.sha256()
        for comp, raw_len in pages:
            self.assertEqual(raw_len, 65536)
            self.assertLess(len(comp), raw_len)  # realistic text compresses cleanly
            dec = harness.snappy_decompress_block_py(comp, expected_len=raw_len)
            self.assertEqual(len(dec), 65536)
            h.update(dec)
        self.assertEqual(h.hexdigest()[:16], expected_sha)

    def test_per_tu_compile_timing_structure_and_straggler_detection(self) -> None:
        fake_lut_bytes = bytes([0] * (4352 + 36864))
        fake_lut_b64 = base64.b64encode(zlib.compress(fake_lut_bytes)).decode("ascii")

        # Simulated per-TU sleep durations (seconds) with hbpe_parquet.c as clear straggler
        tu_delays = {
            "hbpe_json_parse.c": 0.008,
            "hbpe_json_build.c": 0.004,
            "hbpe_pretok.c": 0.006,
            "hbpe_bpe_core.c": 0.007,
            "hbpe_bpe_batch.c": 0.003,
            "hbpe_snappy.c": 0.002,
            "hbpe_parquet.c": 0.035,
            "hbpe_bfd.c": 0.004,
        }

        class _FakePopen:
            def __init__(self, cmd: list[str], **_kw: object) -> None:
                c_arg = next(a for a in cmd if a.endswith(".c"))
                self._src = Path(c_arg).name
                self.returncode = 0

            def communicate(self) -> tuple[str, str]:
                time.sleep(tu_delays[self._src])
                return "", ""

        class _FakeLinkRes:
            returncode = 0
            stderr = ""

        class _FakeLib:
            def __init__(self) -> None:
                self.hbpe_init_unicode_lut = mock.Mock(return_value=1)
                self.hbpe_load_tokenizer = mock.Mock()
                self.hbpe_free_tokenizer = mock.Mock()
                self.hbpe_tokenize_batch = mock.Mock()
                self.hbpe_free_tok_result = mock.Mock()
                self.hbpe_pack_bfd = mock.Mock()
                self.hbpe_free_pack_result = mock.Mock()
                self.hbpe_snappy_decompress = mock.Mock()

        with tempfile.TemporaryDirectory() as td:
            wt = Path(td)
            csrc = wt / "halo" / "data" / "pipeline" / "native_bpe" / "csrc"
            csrc.mkdir(parents=True)
            for name, _ in harness._DEFAULT_TU_SPECS:
                (csrc / name).write_text("/* stub */\n", encoding="utf-8")

            with (
                mock.patch.object(harness, "_extract_tu_specs", return_value=list(harness._DEFAULT_TU_SPECS)),
                mock.patch.object(harness, "_extract_unicode_lut_b64", return_value=fake_lut_b64),
                mock.patch.object(harness.subprocess, "Popen", side_effect=_FakePopen),
                mock.patch.object(harness.subprocess, "run", return_value=_FakeLinkRes()),
                mock.patch.object(harness.ctypes, "CDLL", return_value=_FakeLib()),
            ):
                # Test backwards-compatible 4-tuple API + profile_out
                prof_out: dict[str, object] = {}
                lib, tmpdir, compile_ms, tu_count = harness.compile_and_load_native_bpe(
                    wt,
                    compiler="cc",
                    werror=True,
                    profile_out=prof_out,
                )
                tmpdir.cleanup()
                self.assertIsNotNone(lib)
                self.assertEqual(tu_count, 8)
                self.assertGreater(compile_ms, 0.0)
                self.assertEqual(prof_out["critical_path_tu"], "hbpe_parquet.c")
                self.assertEqual(set(prof_out["tu_compile_ms"].keys()), set(tu_delays.keys()))
                self.assertGreater(prof_out["tu_compile_ms"]["hbpe_parquet.c"], prof_out["tu_compile_ms"]["hbpe_snappy.c"])
                self.assertIn("link_ms", prof_out)

                # Test standalone profile_tu_compile_times helper
                summary = harness.profile_tu_compile_times(wt, compiler="cc", werror=True, repeats=2)
                self.assertEqual(summary["repeats"], 2)
                self.assertEqual(summary["tu_count"], 8)
                self.assertEqual(summary["critical_path_tu"], "hbpe_parquet.c")
                self.assertEqual(len(summary["tu_compile_ms"]), 8)
                self.assertGreaterEqual(summary["link_ms"], 0.0)

    def test_run_paired_cpu16_t0_backwards_compatible_keys_and_parity(self) -> None:
        def _fake_pass(wt: Path, *_args: object, **_kw: object) -> dict[str, object]:
            is_cand = wt.name == "cand"
            tok_ms = 55.0 if is_cand else 60.0
            compile_ms = 300.0
            load_ms = 2.0
            snappy_ms = 1.5
            bfd_ms = 10.0
            return {
                "tu_count": 8,
                "tu_compile_ms": {
                    "hbpe_json_parse.c": 180.0,
                    "hbpe_json_build.c": 90.0,
                    "hbpe_pretok.c": 110.0,
                    "hbpe_bpe_core.c": 140.0,
                    "hbpe_bpe_batch.c": 95.0,
                    "hbpe_snappy.c": 65.0,
                    "hbpe_parquet.c": 165.0,
                    "hbpe_bfd.c": 85.0,
                },
                "tu_opt_flags": dict(harness._DEFAULT_TU_SPECS),
                "link_ms": 42.0,
                "dlopen_lut_ms": 18.0,
                "critical_path_tu": "hbpe_json_parse.c",
                "cold_compile_ms": compile_ms,
                "load_tokenizer_ms": load_ms,
                "snappy_ms": snappy_ms,
                "tokenize_batch_ms": tok_ms,
                "pack_bfd_ms": bfd_ms,
                "total_ms": compile_ms + load_ms + snappy_ms + tok_ms + bfd_ms,
                "digests": {
                    "snappy_pages": 64,
                    "snappy_bytes": 4194304,
                    "snappy_ok": True,
                    "snappy_out_sha256": "aaaa1111bbbb2222",
                    "num_out_rows": 100,
                    "total_tokens": 5000,
                    "num_fallback": 0,
                    "num_rejected": 0,
                    "tok_ids_sha256": "1111222233334444",
                    "tok_offsets_sha256": "5555666677778888",
                    "bfd_num_bins": 2,
                    "bfd_total_tokens": 5000,
                    "bfd_total_pieces": 100,
                    "bfd_ids_sha256": "9999aaaabbbbcccc",
                    "bfd_seq_lens_sha256": "ddddeeeeffff0000",
                },
            }

        with (
            mock.patch.object(harness, "_find_compiler", return_value="cc"),
            mock.patch.object(harness, "build_snappy_test_pages", return_value=([(b"\x00", 0)], "aaaa1111bbbb2222", 0)),
            mock.patch.object(harness, "run_single_worktree_pass", side_effect=_fake_pass),
        ):
            res = harness.run_paired_cpu16_t0(
                Path("/tmp/base"),
                Path("/tmp/cand"),
                repeats=3,
                num_rows=100,
                num_threads=4,
                pretok_mode="mistral",
            )
        # Backwards-compatible keys
        for k in (
            "base_medians_ms",
            "cand_medians_ms",
            "parity_ok",
            "speedup",
            "paired_by_stage",
            "base_digests",
            "cand_digests",
        ):
            self.assertIn(k, res)
        for st_k in ("cold_compile_ms", "load_tokenizer_ms", "tokenize_batch_ms", "pack_bfd_ms", "total_ms", "snappy_ms"):
            self.assertIn(st_k, res["base_medians_ms"])
            self.assertIn(st_k, res["paired_by_stage"])
        # New fields
        self.assertEqual(res["pretok_mode"], "mistral")
        self.assertEqual(res["critical_path_tu"], "hbpe_json_parse.c")
        self.assertEqual(res["link_ms"], 42.0)
        self.assertEqual(res["snappy_ms"], 1.5)
        self.assertEqual(len(res["tu_compile_ms"]), 8)
        self.assertIn("paired_tu_compile_ms", res)
        self.assertTrue(res["parity_ok"])
        self.assertGreater(res["speedup"], 1.0)


class TestJudgeCalibration(unittest.TestCase):
    def test_classify_judge_outcome_all_four_cells(self) -> None:
        self.assertEqual(cal.classify_judge_outcome(judge_approved=False, empirical_win=False), "true_reject")
        self.assertEqual(cal.classify_judge_outcome(judge_approved=False, empirical_win=True), "false_reject")
        self.assertEqual(cal.classify_judge_outcome(judge_approved=True, empirical_win=True), "true_accept")
        self.assertEqual(cal.classify_judge_outcome(judge_approved=True, empirical_win=False), "false_accept")

    def test_compute_calibration_metrics_exact_agreement_math(self) -> None:
        records = [
            {"calibration_outcome": "true_reject"},
            {"calibration_outcome": "true_reject"},
            {"calibration_outcome": "false_reject"},
            {"calibration_outcome": "true_accept"},
            {"calibration_outcome": "false_accept"},
            {"calibration_outcome": "false_accept"},
        ]
        m = cal.compute_calibration_metrics(records)
        self.assertEqual(m["total_calibrated"], 6)
        self.assertEqual(m["agreements"], 3)
        self.assertEqual(m["disagreements"], 3)
        self.assertAlmostEqual(m["agreement_rate"], 0.5)
        self.assertEqual(m["judge_rejections_measured"], 3)
        self.assertAlmostEqual(m["rejection_agreement_rate"], round(2 / 3, 4))
        self.assertAlmostEqual(m["false_reject_rate"], round(1 / 3, 4))
        self.assertEqual(m["judge_approvals_measured"], 3)
        self.assertAlmostEqual(m["approval_agreement_rate"], round(1 / 3, 4))
        self.assertAlmostEqual(m["false_accept_rate"], round(2 / 3, 4))

        # Empty input must not divide by zero
        empty = cal.compute_calibration_metrics([])
        self.assertEqual(empty["total_calibrated"], 0)
        self.assertIsNone(empty["agreement_rate"])
        self.assertIsNone(empty["rejection_agreement_rate"])

        # Unknown outcome must raise
        with self.assertRaises(ValueError):
            cal.compute_calibration_metrics([{"calibration_outcome": "bogus"}])

    def test_parse_judge_decision_full_and_truncated(self) -> None:
        full = json.dumps({
            "approve": False,
            "adjusted_stage_gain_pct": 0.5,
            "adjusted_confidence": 0.2,
            "critique": "Unsupported speedup claim.",
        })
        p1 = cal.parse_judge_decision(full)
        self.assertFalse(p1["approve"])
        self.assertEqual(p1["adjusted_stage_gain_pct"], 0.5)
        self.assertEqual(p1["adjusted_confidence"], 0.2)
        self.assertIn("Unsupported", p1["critique"])

        truncated = '{\n  "approve": true,\n  "adjusted_stage_gain_pct": 5.0,\n  "adjusted_confidence": 0.6,\n  "critique": "Truncated'
        p2 = cal.parse_judge_decision(truncated)
        self.assertTrue(p2["approve"])
        self.assertEqual(p2["adjusted_stage_gain_pct"], 5.0)
        self.assertEqual(p2["adjusted_confidence"], 0.6)

        p3 = cal.parse_judge_decision("")
        self.assertIsNone(p3["approve"])

    def test_evaluate_empirical_t0_win_verdicts(self) -> None:
        win_res = {
            "parity_ok": True,
            "speedup": 1.03,
            "paired_by_stage": {
                "tokenize_batch_ms": {"speedup": 1.08, "delta_pct": 7.4, "significant": True},
                "total_ms": {"speedup": 1.03, "delta_pct": 2.9, "significant": True},
            },
        }
        win, verdict, st_spd, _, _, _ = cal.evaluate_empirical_t0_win(win_res, target_stage="tokenize_batch_ms")
        self.assertTrue(win)
        self.assertEqual(verdict, "T0_WIN_PROVISIONAL")
        self.assertAlmostEqual(st_spd, 1.08)

        neutral_res = {
            "parity_ok": True,
            "speedup": 1.002,
            "paired_by_stage": {
                "tokenize_batch_ms": {"speedup": 1.005, "delta_pct": 0.5, "significant": False},
                "total_ms": {"speedup": 1.002, "delta_pct": 0.2, "significant": False},
            },
        }
        win2, verdict2, *_ = cal.evaluate_empirical_t0_win(neutral_res, target_stage="tokenize_batch_ms")
        self.assertFalse(win2)
        self.assertEqual(verdict2, "T0_NEUTRAL_NO_GAIN")

        killed_res = {
            "parity_ok": True,
            "speedup": 0.94,
            "paired_by_stage": {
                "tokenize_batch_ms": {"speedup": 0.88, "delta_pct": -13.6, "significant": True},
                "total_ms": {"speedup": 0.94, "delta_pct": -6.3, "significant": True},
            },
        }
        win3, verdict3, *_ = cal.evaluate_empirical_t0_win(killed_res, target_stage="tokenize_batch_ms")
        self.assertFalse(win3)
        self.assertEqual(verdict3, "T0_KILLED")

        parity_fail = dict(win_res, parity_ok=False)
        win4, verdict4, *_ = cal.evaluate_empirical_t0_win(parity_fail, target_stage="tokenize_batch_ms")
        self.assertFalse(win4)
        self.assertEqual(verdict4, "T0_FAILED")

        # Negative t_stat beyond -t_crit kills even when paired_stats sets one-sided significant=False
        one_sided_regress = {
            "parity_ok": True,
            "speedup": 0.96,
            "paired_by_stage": {
                "tokenize_batch_ms": {"speedup": 0.91, "delta_pct": -9.8, "significant": False, "t_stat": -4.2, "t_crit": 2.78},
                "total_ms": {"speedup": 0.96, "delta_pct": -4.1, "significant": False, "t_stat": -1.5, "t_crit": 2.78},
            },
        }
        win5, verdict5, *_ = cal.evaluate_empirical_t0_win(one_sided_regress, target_stage="tokenize_batch_ms")
        self.assertFalse(win5)
        self.assertEqual(verdict5, "T0_KILLED")

        # Warm-stage paired stats override noisy cold-stage stats while preserving parity_ok check
        win6, verdict6, st_spd6, *_ = cal.evaluate_empirical_t0_win(
            neutral_res,
            target_stage="tokenize_batch_ms",
            warm_stage_stats={"speedup": 1.15, "delta_pct": 13.0, "significant": True, "t_stat": 10.5, "t_crit": 2.2},
        )
        self.assertTrue(win6)
        self.assertEqual(verdict6, "T0_WIN_PROVISIONAL")
        self.assertAlmostEqual(st_spd6, 1.15)

    def test_patch_appliers_transform_once_and_reject_missing_anchors(self) -> None:
        core_stub = (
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
            "}\n"
            "        if (plen <= 8) {\n            memcpy(&key_or_hash, piece, plen);\n"
            "        if (clen <= 8) {\n            memcpy(&key_or_hash, chunk, clen);\n"
        )
        patched_112 = cal.apply_patch_hyp_112(core_stub)
        self.assertIn("pack_small_piece_key(piece, plen)", patched_112)
        self.assertIn("pack_small_piece_key(chunk, clen)", patched_112)
        self.assertIn("if (cnt <= 8)", patched_112)
        with self.assertRaises(RuntimeError):
            cal.apply_patch_hyp_112(patched_112)

        batch_stub = (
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
            "} tok_ctx_t;\n"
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
            "        int64_t end_r = (start_r + CHUNK < ctx->num_rows) ? (start_r + CHUNK) : ctx->num_rows;\n"
            "            if (!ok) {\n"
            "                pthread_mutex_lock(&ctx->lock);\n"
            "                ctx->failed = 1;\n"
            "                pthread_mutex_unlock(&ctx->lock);\n"
            "                hbpe_scratch_free(&sc);\n"
            "                return NULL;\n"
            "            }\n"
            "    ctx.num_threads = num_threads;\n"
            "    pthread_mutex_init(&ctx.lock, NULL);\n"
            "        if (pthread_create(&threads[t], NULL, tok_phase1_worker, &wargs[t]) != 0) {\n"
            "            pthread_mutex_lock(&ctx.lock);\n"
            "            ctx.failed = 1;\n"
            "            pthread_mutex_unlock(&ctx.lock);\n"
            "            break;\n"
            "        }\n"
        )
        patched_33 = cal.apply_patch_hyp_33(batch_stub)
        self.assertIn("__atomic_fetch_add(&ctx->next_row, grain", patched_33)
        self.assertIn("_pad_claim0[64]", patched_33)
        self.assertIn("ctx.grain = grain;", patched_33)
        with self.assertRaises(RuntimeError):
            cal.apply_patch_hyp_33(patched_33)

    def test_load_db_judged_hypotheses_ro_excludes_lint_only_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "mem.db"
            conn = sqlite3.connect(db_path)
            conn.executescript(
                """
                CREATE TABLE provider_calls (
                    id INTEGER PRIMARY KEY, model TEXT, evidence_summary TEXT
                );
                CREATE TABLE hypotheses (
                    id TEXT PRIMARY KEY, atom_id TEXT, title TEXT, status TEXT,
                    target_file TEXT, judge_call_id INTEGER, judge_provider TEXT,
                    stage_gain_pct REAL, confidence REAL
                );
                CREATE TABLE experiments (
                    id TEXT PRIMARY KEY, hypothesis_id TEXT, atom_id TEXT, tier TEXT,
                    verdict TEXT, delta_pct REAL, passed_correctness INTEGER,
                    correctness TEXT, baseline_val TEXT, result_val TEXT,
                    paired_stats_json TEXT, created_at TEXT
                );
                INSERT INTO provider_calls VALUES
                    (1, 'openai/gpt-6.2-sol@high', '{"approve": true, "adjusted_stage_gain_pct": 10.0, "adjusted_confidence": 0.5, "critique": "ok"}'),
                    (2, 'openai/gpt-6.2-sol@high', '{"approve": false, "adjusted_stage_gain_pct": 0.0, "adjusted_confidence": 0.2, "critique": "no"}');
                INSERT INTO hypotheses VALUES
                    ('hyp_cpu16_test_1', 'cpu16_shared_cold_compile', 'Test 1', 'rejected', 'engine.py', 1, 'openrouter', 10.0, 0.5),
                    ('hyp_cpu16_test_2', 'cpu16_shared_bpe_tokenize', 'Test 2', 'rejected', 'core.c', 2, 'openrouter', 0.0, 0.2);
                INSERT INTO experiments VALUES
                    ('exp_lint', 'hyp_cpu16_test_1', 'cpu16_shared_cold_compile', 'T0', 'T0_PATCH_READY_FOR_T1', 0.0, 0, 'SYNTH', '', '', '{}', '2026-12-11T01:00:00Z'),
                    ('exp_real', 'hyp_cpu16_test_1', 'cpu16_shared_cold_compile', 'T0', 'T0_KILLED', -5.0, 1, 'SHA_OK', '', '', '{"cold_compile_ms": {"speedup": 0.99, "delta_pct": -1.0}, "total_ms": {"speedup": 0.95, "delta_pct": -5.0}}', '2026-12-11T02:00:00Z');
                """
            )
            conn.commit()
            conn.close()

            judged_meta, db_records = cal.load_db_judged_hypotheses_ro(db_path)
            self.assertEqual(set(judged_meta.keys()), {"hyp_cpu16_test_1", "hyp_cpu16_test_2"})
            self.assertEqual(len(db_records), 1)
            rec = db_records[0]
            self.assertEqual(rec["hypothesis_id"], "hyp_cpu16_test_1")
            self.assertEqual(rec["calibration_outcome"], "false_accept")
            self.assertFalse(rec["judge_agreed"])
            self.assertAlmostEqual(rec["measured_stage_speedup"], 0.99)


if __name__ == "__main__":
    unittest.main()
