# halo-autoresearch

Evidence-driven autonomous optimization engine built for the White Circle Halo competition and its [Halo](https://github.com/whitecircle/halo) training and data-processing framework.

## Architecture & Optimization Loop

```mermaid
flowchart LR
  P[1. Measure Profile<br/>Real x86 per-TU / GPU kernel buckets] --> A[2. Bottleneck Atoms<br/>Measured share & headroom]
  A --> W[3. Web Research<br/>Firecrawl /v2/search web+alexandria + /v2/scrape<br/>+ Tavily secondary, public-terms guard]
  W --> I[4. Invent & Evolve<br/>Multi-model teachers + SQLite memory]
  I --> J[5. Independent Judge<br/>Symbol existence + hardware facts gate]
  J --> S[6. Isolated Patch Synthesis<br/>Git worktree + linter + repair loop]
  S --> T0[7. T0 Screen<br/>Strict C99 -Werror + sanitizers + bit-exact parity]
  T0 --> T1[8. Official compare.py A/B<br/>Paired interleaved + judging.is_within_noise]
  T1 --> C[9. Stack Gate<br/>combine --drop-one + re-profile]
  C --> A
```

## Partner & Provider Callers (Auditable Source Links)

| Role | Provider | Implementation |
|---|---|---|
| Primary web discovery + Alexandria + extraction | **Firecrawl** (`/v2/search` `sources=["web","alexandria"]`, `/v2/scrape`) | `providers.py` (`ProviderHub.firecrawl_search`, `firecrawl_scrape`, `firecrawl_alexandria_discover`, `firecrawl_alexandria_execute`), wired in `engine.py` (`run_partner_web_research`) |
| Multi-teacher invention, synthesis & judge fallback | **OpenRouter** (`/api/v1/chat/completions`) | `providers.py` (`ProviderHub.openrouter_chat`, `openai_judge`) |
| Secondary non-partner web search | **Tavily** (`tavily_search`, strictly excluded from `partner_tracks`) | `providers.py` (`ProviderHub.tavily_search`) |
| Public-terms-only security guard | Built-in pre-call filter (blocks local paths, private IPs, tokens, ticket/sealed markers, raw code) | `providers.py` (`assert_public_web_query`, `assert_public_web_url`) |

## Platforms and spend

The frozen research ledger records the following spend estimates at list rates.

| Platform | Research use | Estimated spend |
|---|---|---:|
| OpenRouter | 71 calls (1.87M tokens) for hypotheses, patch synthesis and repair, and T0 benchmark development | ~$9.33 |
| Firecrawl | Web search and page scraping | ~$0.21 |
| Tavily | Secondary web search | ~$0.42 |

These calls contributed zero shipped changes to the CPU optimization entries. Platform use is disclosed only, with no partner-track claim.

Two pages from another team's public opt-mistral writeup were fetched during research and were not used in the entries.

## Timeline (RO8 — Honest Provenance)

`halo-autoresearch` ran on top of an already-optimized Halo CPU16 codebase — gains prior to AutoResearch belong to the team, and AutoResearch's measured share is tracked separately on identical hardware (no mixed-host claims):

- **2026-12-10 03:21Z–03:41Z**: Engine initialized and first live research call logged (`v3.x`).
- **2026-12-11 02:45Z**: `v4.1` architecture landed (Phase 0 honesty audit, 10-target / 7-family support, CPU16 3-mode harness, judge calibration).
- **Pre-AutoResearch CPU16 base**: Stock Halo -> locked baseline (`82fcae31`, `15.58x` vs stock on lock host) -> `HALO-133` (`5cb1e1dc`) -> `HALO-134` Wave-1.
- **2026-12-11 05:18Z–05:49Z (Autonomous CPU16 Colab `v5e1` EPYC 7B13, 16 pinned cores)**:
  - AutoResearch validated an experimental **multi-TU C99 compile split** (`e3ab61e7`, 14-TU) at `1.0750x` (`+7.50%`, `x5` `compare.py`, byte-exact `batch_digests`) standalone on `HALO-133`. Other team lanes supplied the 16-TU split (`408d020d` / `df7c8b9a`) for `HALO-134` Wave-1 (screen jump `1.2280x -> 1.4984x` vs `HALO-133`; final per-row credit strictly via pre-registered LOO + add-one arms on `v5e1`).
  - Confirmed 8-stream Arrow IPC write (`ec9ca8c3`, `1.0749x` standalone; overlapped `HALO-134` `io_scatter`, dropped from stack).
  - Caught `-13.05%` pure-ASCII stage regression (`25239056`) before promotion.
- **2026-12-11 17:20Z–17:52Z (web research & ledger freeze)**:
  - Wired Firecrawl `/v2/search` (`sources=["web","alexandria"]`) + `/v2/scrape` + Tavily deduplication under public-terms-only guard (`W1`, `W3`, `W2`).
  - `W2` hypothesis `#239` (citing Firecrawl `#237`, arXiv `1902.08318v7`) synthesized zero-repair (`8e480186`) and passed local Mac stage T0 (`seeded a stage-level idea, unshipped` — never claimed as an x86 speedup).
  - Froze partner ledger (`B3`, `2026-12-11 17:52:41Z`; OpenRouter `71` OK calls / `1.87M` tokens, Firecrawl `58` OK calls including `16` free Alexandria searches, Tavily `52` OK non-partner calls).

## Quickstart & Local Verification (Zero API Keys Required)

```bash
# 1. Run the complete hermetic unit test suite (no bytecode artifacts)
python3 -B -m pytest -q tests

# 2. Verify syntax & lint
python3 -B -m py_compile engine.py colab_executor.py providers.py memory.py mapper.py synthesizer.py benchmarks.py experiments.py
```

Live provider calls read their keys from `OPENROUTER_API_KEY`, `FIRECRAWL_API_KEY`, `TAVILY_API_KEY`, and `OPENAI_API_KEY`. The optional `local_fleet` backend accepts a compatible `fleet.mjs` via `AR_FLEET_SCRIPT` or `local_fleet.script` in `target.yaml`.

## Reproducing a Local CPU16 T0 Benchmark Against an External Halo Checkout

Halo is **never vendored** in this repository; point `target.yaml` (or CLI `--halo-repo`) at an external Halo checkout:

```bash
python3 cpu16_t0_harness.py --help

# Optional labelled demo against stock Halo (offline / reproducible example — NO competition claim):
python3 cpu16_t0_harness.py --halo-repo /path/to/halo --base-ref HEAD --head-ref HEAD --rows 4000 --repeats 3

# Inspect engine target status & ledger summary
python3 engine.py report --target cpu16_shared_engine
```

## Provenance & Sanitization

- Raw `memory.db`, local SSH host configs (`pods.local.yaml`), API keys, and personal agent transcripts are strictly excluded from this repository.
- Frozen, sanitized provenance metadata from our competition campaign lives under `provenance/` (`b3_partner_ledger_frozen.json`, `sanitized_provenance_export.json`).

## License

MIT License — see `LICENSE`.
