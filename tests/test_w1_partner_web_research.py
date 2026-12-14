"""Hermetic recorded-response tests for DAG W1 (Firecrawl-first + Tavily merge + public-web guard)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine
import providers
from memory import ResearchMemory
from providers import (
    ProviderHTTPError,
    ProviderHub,
    assert_public_web_query,
    assert_public_web_url,
    canonicalize_web_url,
)
from scripts.export_competition_credit import build_partner_tracks_manifest

def test_provider_keys_come_from_environment() -> None:
    with mock.patch.dict(
        "os.environ",
        {
            "OPENROUTER_API_KEY": "  openrouter-placeholder  ",
            "FIRECRAWL_API_KEY": "firecrawl-placeholder",
            "TAVILY_API_KEY": "tavily-placeholder",
            "OPENAI_API_KEY": "  ",
        },
        clear=True,
    ):
        assert providers.get_secret("OPENROUTER_API_KEY") == "openrouter-placeholder"
        assert providers.get_secret("FIRECRAWL_API_KEY") == "firecrawl-placeholder"
        assert providers.get_secret("TAVILY_API_KEY") == "tavily-placeholder"
        with unittest.TestCase().assertRaisesRegex(
            RuntimeError, "API_KEY_MISSING: set OPENAI_API_KEY"
        ):
            providers.get_secret("OPENAI_API_KEY")


RECORDED_FIRECRAWL_SEARCH = {
    "success": True,
    "data": {
        "web": [
            {
                "url": "https://arxiv.org/abs/2404.10830?utm_source=search",
                "title": "Fast Sequence Packing & BPE Optimization",
                "description": "Technical paper on packing and SIMD pretokenization.",
            },
            {
                "url": "https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html",
                "title": "GCC Optimize Options",
                "description": "Parallel compilation and -O1/-O2 codegen tradeoffs.",
            },
            {
                "url": "http://127.0.0.1:8080/internal-leak",
                "title": "Should Be Filtered By Public Guard",
                "description": "Unsafe loopback URL must never be kept or scraped.",
            },
        ]
    },
}

RECORDED_TAVILY_SEARCH = {
    "answer": "Splitting large C99 translation units across cores reduces cold compile latency.",
    "results": [
        {
            "url": "https://arxiv.org/abs/2404.10830/",
            "title": "Fast Sequence Packing & BPE Optimization (Duplicate Canonical)",
            "content": "Overlapping canonical URL with trailing slash.",
        },
        {
            "url": "https://github.com/apache/arrow/issues/12345",
            "title": "Parallel Arrow IPC stream writes",
            "content": "Using multiple zero-copy IPC stream sinks scales across cores.",
        },
    ],
}

RECORDED_FIRECRAWL_SCRAPE = {
    "success": True,
    "data": {
        "markdown": "# Technical Paper\nParallel C99 compilation and zero-copy Arrow IPC streaming.",
        "metadata": {"title": "Technical Paper"},
    },
}


def _seed_atom(mem: ResearchMemory, atom_id: str = "cpu16_shared_cold_compile") -> None:
    mem.seed_atom_idempotent(
        {
            "id": atom_id,
            "target": "cpu16_shared_engine",
            "workload_key": "whole_sample",
            "lane": "execution",
            "operation": "native_c99_cold_compile",
            "runtime_share": 29.9,
            "measurement_source": "measured_x86:test",
            "bound": "compile_wall",
            "theoretical_headroom": "Split translation units across 16 cores",
            "target_files": ["halo/data/pipeline/native_bpe/engine.py"],
            "affected_workloads": ["whole_sample"],
            "correctness_contract": "Bit-exact batch_digests",
            "priority_score": 95.0,
        }
    )


class TestW1PartnerWebResearch(unittest.TestCase):
    def test_public_web_guard_blocks_private_paths_ips_secrets_tickets_and_code(self) -> None:
        bad_queries = [
            "",
            "line1\nline2",
            "optimize /home/example/halo/engine.py",
            "check pod 198.51.100.30 latency",
            "query 10.23.45.5 internal service",
            "benchmark localhost:8000 server",
            "training2 podq job status",
            "key " + "-".join(["sk", "testfixture" + "0" * 8]) + " test",
            "token " + "-".join(["tvly", "testfixture" + "0" * 8]) + " test",
            "token " + "-".join(["fc", "testfixture" + "0" * 8]) + " test",
            "token " + "hf_" + "testfixture" + "0" * 10,
            "ssh key id_ed25519 config",
            "HALO-134 internal optimization",
            "sealed_labels evaluation leak",
            "def encode_ascii_segment(x): pass",
            "#include <stdint.h> fast bpe",
            "static inline int foo(void)",
        ]
        for q in bad_queries:
            with self.subTest(query=q):
                with self.assertRaises(ValueError) as ctx:
                    assert_public_web_query(q)
                self.assertIn("PUBLIC_WEB_GUARD_VIOLATION", str(ctx.exception))

        good_queries = [
            "C99 parallel translation unit compilation GCC 13 optimization",
            "PyArrow IPC stream parallel write benchmark",
            "Triton Blackwell SM120 grouped GEMM tiling",
        ]
        for q in good_queries:
            self.assertEqual(assert_public_web_query(q), q)

        bad_urls = [
            "file:///home/example/secret.txt",
            "http://localhost:8000/v1/models",
            "http://127.0.0.1/admin",
            "http://10.23.45.2/internal",
            "https://198.51.100.30:22222/metrics",
            "https://host.internal/api",
            "https://example.com/docs?api_key=secret123",
            "https://example.com/HALO-134/report",
        ]
        for u in bad_urls:
            with self.subTest(url=u):
                with self.assertRaises(ValueError) as ctx:
                    assert_public_web_url(u)
                self.assertIn("PUBLIC_WEB_GUARD_VIOLATION", str(ctx.exception))

        self.assertEqual(
            canonicalize_web_url("https://ARXIV.ORG/abs/2404.10830/?utm_source=x#top"),
            "https://arxiv.org/abs/2404.10830",
        )

    def test_guard_blocks_before_secret_lookup_or_http(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = ResearchMemory(Path(td) / "memory.db")
            hub = ProviderHub(mem, Path(td) / "traces")
            with (
                mock.patch.object(providers, "get_secret", side_effect=AssertionError("must not read secret")),
                mock.patch.object(providers, "_http_json", side_effect=AssertionError("must not call HTTP")),
            ):
                with self.assertRaises(ValueError):
                    hub.firecrawl_search(f"HALO-134 {Path('/Users') / 'example/path'}")
                with self.assertRaises(ValueError):
                    hub.tavily_search("def secret_fn(x): return 1")
                with self.assertRaises(ValueError):
                    hub.firecrawl_scrape("http://127.0.0.1:8000/status")
            mem.close()

    def test_firecrawl_primary_tavily_secondary_dedup_source_tags_and_credit_link(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "memory.db"
            trace_dir = Path(td) / "traces"
            mem = ResearchMemory(db_path)
            _seed_atom(mem)
            hub = ProviderHub(mem, trace_dir)

            call_order: list[str] = []

            def fake_secret(svc: str) -> str:
                return f"dummy-secret-{svc.lower()}"

            def fake_http(url: str, payload=None, headers=None, method="POST", timeout=60):
                call_order.append(url)
                if url == "https://api.firecrawl.dev/v2/search":
                    return RECORDED_FIRECRAWL_SEARCH
                if url == "https://api.tavily.com/search":
                    return RECORDED_TAVILY_SEARCH
                if url == "https://api.firecrawl.dev/v2/scrape":
                    return RECORDED_FIRECRAWL_SCRAPE
                raise AssertionError(f"Unexpected URL: {url}")

            with (
                mock.patch.object(providers, "get_secret", side_effect=fake_secret),
                mock.patch.object(providers, "_http_json", side_effect=fake_http),
            ):
                res = engine.run_partner_web_research(
                    hub,
                    mem,
                    "C99 parallel translation unit compilation GCC 13",
                    atom_id="cpu16_shared_cold_compile",
                    offline=False,
                )

            # 1. Firecrawl /v2/search called FIRST, Tavily SECOND, then top-2 Firecrawl /v2/scrape
            self.assertEqual(call_order[0], "https://api.firecrawl.dev/v2/search")
            self.assertEqual(call_order[1], "https://api.tavily.com/search")
            self.assertEqual(call_order[2:], ["https://api.firecrawl.dev/v2/scrape", "https://api.firecrawl.dev/v2/scrape"])

            # 2. Deduplicated + unsafe loopback URL dropped + source tags preserved
            pages = res["discovered_pages"]
            self.assertEqual(len(pages), 3)
            by_canon = {p["canonical_url"]: p for p in pages}
            self.assertEqual(by_canon["https://arxiv.org/abs/2404.10830"]["source"], "firecrawl+tavily")
            self.assertEqual(by_canon["https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html"]["source"], "firecrawl")
            self.assertEqual(by_canon["https://github.com/apache/arrow/issues/12345"]["source"], "tavily")
            self.assertNotIn("http://127.0.0.1:8080/internal-leak", by_canon)

            # Top-2 technical pages (arxiv + github) scraped via Firecrawl /v2/scrape
            scraped = [p for p in pages if p["scraped"]]
            self.assertEqual(len(scraped), 2)
            self.assertTrue(all(p["scrape_call_id"] is not None for p in scraped))

            # 3. Every call logged in provider_calls with exact partner_track (Tavily NEVER partner)
            rows = [dict(r) for r in mem.conn.execute("SELECT * FROM provider_calls ORDER BY id").fetchall()]
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]["provider"], "firecrawl")
            self.assertEqual(rows[0]["partner_track"], "firecrawl")
            self.assertEqual(rows[0]["action"], "v2_search")
            self.assertEqual(rows[1]["provider"], "tavily")
            self.assertEqual(rows[1]["partner_track"], "tavily_search")
            self.assertEqual(rows[2]["action"], "v2_scrape")
            self.assertEqual(rows[3]["action"], "v2_scrape")

            # Verify no dummy secret ever leaked into SQLite rows or trace files
            for r in rows:
                self.assertNotIn("dummy-secret-", json.dumps(r))
            for tf in trace_dir.glob("*"):
                self.assertNotIn("dummy-secret-", tf.read_text(encoding="utf-8"))

            # 4. Firecrawl health & hypothesis provenance linkage
            health = hub.firecrawl_v2_health()
            self.assertEqual(health["v2_ok"], 3)  # 1 v2_search + 2 v2_scrape
            self.assertEqual(health["v2_errors"], 0)

            mem.add_hypothesis(
                {
                    "id": "hyp_w1_linked_test",
                    "atom_id": "cpu16_shared_cold_compile",
                    "op_type": "invent",
                    "title": "Split C99 TUs for parallel compile",
                    "mechanism": "Balance TUs across cores",
                    "target_file": "halo/data/pipeline/native_bpe/engine.py",
                    "target_symbols": ["_TU_SPECS"],
                    "stage_gain_pct": 30.0,
                    "confidence": 0.8,
                    "experiment_cost": 1.0,
                    "provider_call_ids": list(res["provider_call_ids"]),
                    "status": "approved",
                    "origin": "autoresearch_autonomous",
                }
            )
            hyp_row = mem.conn.execute("SELECT provider_call_ids FROM hypotheses WHERE id='hyp_w1_linked_test'").fetchone()
            linked_ids = json.loads(hyp_row["provider_call_ids"])
            self.assertEqual(linked_ids, [rows[0]["id"], rows[1]["id"], rows[2]["id"], rows[3]["id"]])

            # Credit manifest attributes Firecrawl cleanly and excludes Tavily from partner_tracks
            manifest = build_partner_tracks_manifest(mem.conn)
            self.assertEqual(manifest["partner_tracks"], ["firecrawl"])
            self.assertEqual(manifest["partners"]["firecrawl"]["v2_ok_calls"], 3)
            self.assertIn("hyp_w1_linked_test", manifest["partners"]["firecrawl"]["linked_hypothesis_ids"])
            excluded_provs = {x["provider"] for x in manifest["excluded_non_partner_tools"]}
            self.assertIn("tavily", excluded_provs)
            self.assertNotIn("nebius", manifest["partner_tracks"])
            mem.close()

    def test_offline_skips_both_firecrawl_and_tavily(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = ResearchMemory(Path(td) / "memory.db")
            _seed_atom(mem)
            hub = ProviderHub(mem, Path(td) / "traces")
            with (
                mock.patch.object(providers, "get_secret", side_effect=AssertionError("offline must not read secrets")),
                mock.patch.object(providers, "_http_json", side_effect=AssertionError("offline must not call HTTP")),
            ):
                res = engine.run_partner_web_research(
                    hub,
                    mem,
                    "C99 parallel translation unit compilation GCC 13",
                    atom_id="cpu16_shared_cold_compile",
                    offline=True,
                )
            self.assertTrue(res["offline"])
            self.assertIsNone(res["firecrawl_search_id"])
            self.assertIsNone(res["tavily_search_id"])
            self.assertEqual(res["provider_call_ids"], [])
            self.assertEqual(res["discovered_pages"], [])
            self.assertEqual(mem.conn.execute("SELECT COUNT(*) FROM provider_calls").fetchone()[0], 0)
            mem.close()

    def test_graceful_fallback_when_one_search_provider_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = ResearchMemory(Path(td) / "memory.db")
            _seed_atom(mem)
            hub = ProviderHub(mem, Path(td) / "traces")

            def fake_http(url: str, payload=None, headers=None, method="POST", timeout=60):
                if url == "https://api.firecrawl.dev/v2/search":
                    raise ProviderHTTPError(503, url, "temporary outage")
                if url == "https://api.tavily.com/search":
                    return RECORDED_TAVILY_SEARCH
                if url == "https://api.firecrawl.dev/v2/scrape":
                    return RECORDED_FIRECRAWL_SCRAPE
                raise AssertionError(url)

            with (
                mock.patch.object(providers, "get_secret", return_value="dummy-key"),
                mock.patch.object(providers, "_http_json", side_effect=fake_http),
            ):
                res = engine.run_partner_web_research(
                    hub,
                    mem,
                    "PyArrow IPC parallel stream write optimization",
                    atom_id="cpu16_shared_cold_compile",
                    offline=False,
                )
            self.assertIsNone(res["firecrawl_search_id"])
            self.assertIsNotNone(res["tavily_search_id"])
            self.assertEqual(len(res["discovered_pages"]), 2)
            self.assertTrue(all(p["source"] == "tavily" for p in res["discovered_pages"]))
            self.assertEqual(len(res["firecrawl_scrape_ids"]), 2)
            mem.close()

    def test_alexandria_documented_v2_search_and_terms_required_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = ResearchMemory(Path(td) / "memory.db")
            _seed_atom(mem)
            hub = ProviderHub(mem, Path(td) / "traces")
            seen_calls: list[tuple[str, dict]] = []

            def fake_http(url: str, payload=None, headers=None, method="POST", timeout=60):
                seen_calls.append((url, dict(payload or {})))
                if url == "https://api.firecrawl.dev/v2/search":
                    return {
                        "success": True,
                        "data": {
                            "web": [{"url": "https://arxiv.org/abs/2404.10830", "title": "Paper"}],
                            "tools": [
                                {
                                    "provider": "stackexchange-com",
                                    "capability": "questions/accepted_answers",
                                    "description": "Accepted answers by topic.",
                                }
                            ],
                            "additionalResults": [
                                {
                                    "type": "vertical",
                                    "data": {
                                        "url": "https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html",
                                        "title": "GCC Optimize Options",
                                        "summary": "Optimization flags.",
                                    },
                                }
                            ],
                        },
                    }
                if url == "https://api.firecrawl.dev/v2/scrape":
                    raise ProviderHTTPError(
                        403,
                        url,
                        '{"code":"THIRD_PARTY_DATA_TERMS_REQUIRED","termsUrl":"https://firecrawl.dev/terms"}',
                    )
                raise AssertionError(url)

            with (
                mock.patch.object(providers, "get_secret", return_value="dummy-key"),
                mock.patch.object(providers, "_http_json", side_effect=fake_http),
            ):
                cid, res = hub.firecrawl_alexandria_discover(
                    "GCC 13 parallel C99 translation unit compilation",
                    atom_id="cpu16_shared_cold_compile",
                )
                ecid, eres = hub.firecrawl_alexandria_execute(
                    "example_papers",
                    "search",
                    {"query": "C99 parallel compile"},
                    atom_id="cpu16_shared_cold_compile",
                )

            self.assertGreater(cid, 0)
            self.assertEqual(seen_calls[0][0], "https://api.firecrawl.dev/v2/search")
            self.assertEqual(
                seen_calls[0][1]["sources"],
                ["web", "alexandria"],
            )
            self.assertTrue(res["available"])
            self.assertEqual(len(res["alexandria"]), 1)
            self.assertEqual(len(res["additionalResults"]), 1)
            self.assertEqual(seen_calls[1][0], "https://api.firecrawl.dev/v2/scrape")
            self.assertEqual(seen_calls[1][1]["alexandria"]["provider"], "example_papers")
            self.assertGreater(ecid, 0)
            self.assertFalse(eres["available"])
            self.assertTrue(eres["terms_required"])
            row = mem.conn.execute("SELECT status FROM provider_calls WHERE id=?", (ecid,)).fetchone()
            self.assertEqual(row["status"], "terms_required")
            mem.close()


if __name__ == "__main__":
    unittest.main()
