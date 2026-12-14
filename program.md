# HALO AutoResearch v4.1 — Program & Operating Contract

## Mission
Operate an autonomous, evidence-driven, architecture-aware optimization engine that discovers, implements, validates, and compounds measurable, reproducible, merge-ready performance improvements to **Halo** across **9 registered competition targets spanning 7 distinct model families** (plus generic introspection for any arbitrary row in `scripts/benchmarks/reference/rows.yaml`):
- **Inkling-2 (`inkling2`)**: `gpu_inkling_sft` (1-GPU LoRA looped transformer + AttnRes + ShortConv + relative FlexAttention + MoE) and `cpu_inkling_prep` (16-CPU native C99 BPE/BFD/Parquet data prep).
- **Mistral-Small-4 (`mistral4`)**: `gpu_mistral4_sft` and `gpu_mistral4_grpo` (119B composite VLM, MLA + YaRN interleaved RoPE + Llama-4 query scale + EP8 MoE + shared expert + Offline GRPO DAPO).
- **Muse-Glimmer-30B (`muse_glimmer`)**: `gpu_muse_glimmer_sft` (1-GPU LoRA r64, 29.78B dense composite VLM, 3:1 sliding RoPE / full NoPE, sigmoid-gated attention output, `(1+w)` sandwich norms, 202k-vocab scaled+softcapped head).
- **Nemotron-3.5-Lightning (`nemotron_h`)**: `gpu_nemotron35_sft` (EP8 full FT, 52-layer hybrid 23 Mamba-2 SSM + 23 gateless ReLU² MoE + 6 NoPE attention layers, `fp32_grad_reduce`, 131k-vocab FP32-logits FLCE).
- **Gemma-4-26B-A4B (`gemma4`)**: `gpu_gemma4_sft` (EP8 full FT, `sdpa_flex_sliding` d256 sliding + d512 global KV-shared attention, BF16 sibling-router MoE + parallel dense GeGLU MLP, GC off, softcapped composite head).
- **GPT-OSS-20B (`gpt_oss`)**: `gpu_gptoss_sft` (node-local EP8 full FT, alternating sliding/full attention with `reset_sinks`, de-interleaved biased MoE + clamped SwiGLU, `aux_loss` balancing, 201k-vocab FLCE).
- **Qwen3-4B (`qwen3`)**: `gpu_qwen3_4b_sft` (1-GPU dense full FT, GC off, upstream Liger delegation + 152k-vocab FLCE, 100 steps, FA2 on SM120).

**Architecture introspection prevents re-inventing shipped work. Bottleneck atoms drive experiments. Empirical paired results are the ultimate judge.**

---

## Core Loop
1. **Lock & Introspect**: pin environment, immutable `baseline` ref, per-target `champion_commit`, and correctness contracts. `arch_profiler.py` inspects each target at its git ref via `rows.yaml`, target config YAML, and AST/code scans (`introspect_halo_target`) to extract verified `architecture_facts`, `architecture_traits`, `existing_optimizations`, and verified files/tests with zero cross-model leakage.
2. **Map & Profile**: map all 8 optimization lanes (`data`, `tokenization`, `packing`, `cpu_runtime`, `memory`, `forward`, `backward_update`, `execution`) into concrete **bottleneck atoms**:
   - With live Kineto profiles (`profile_model_generic.py`, default `--warmup-steps 8`, 16 architecture buckets, wrapper-deduplicated): populate measured `runtime_share` and `measurement_source = parsed_dedup:<file>@<commit>`.
   - Before a target's first live profile: emit honest `runtime_share = 0.0` and `measurement_source = static_arch_map:<ref[:8]>` ranked by verified architectural surface priority — never fabricated percentages.
3. **Research** (when headroom or implementation details are missing):
   - **Tavily**: architecture-scoped web discovery and extraction (`partner_track="tavily_search"` — never conflated with Nebius Token Factory).
   - **Firecrawl** (`/v2` scrape & search, tracking `/v2` health separately from retired `/v1` HTTP 410 errors; optional Alexandria discovery degrades cleanly to `status="unavailable"` if unavailable): deep technical spec extraction.
4. **Invent & Evolve** (**OpenRouter** specialist teachers): apply one of four GEPA-inspired operations:
   - `invent` — derive a genuinely new optimization from the target's real architecture, math, and profiling.
   - `mutate` — refine a promising patch or near-win.
   - `repair` — fix syntax/lint/test/review defects without abandoning a sound mechanism.
   - `combine` — compose compatible validated wins into a stacked candidate, followed by `--drop-one` interaction ablation so any non-contributing or negatively interacting constituent lever is isolated and pruned before promotion.
5. **Select & Review** (**OpenAI** independent judge with environment credentials + OpenRouter):
   - Measured hypotheses rank by:
     `Expected E2E Gain = stage_gain_pct * (runtime_share / 100) * point_coverage_fraction`
     `Priority = (Expected E2E Gain * Confidence) / Experiment Cost`
   - Measured-first selection: atoms with live profile measurements (`runtime_share > 0`, non-`static_arch_map:*`) ALWAYS rank strictly above unprofiled static atoms (`runtime_share == 0.0`, `static_arch_map:*`), while unprofiled targets still preserve clean architectural priority ordering and per-lane exploration bonus. Static atom `theoretical_headroom` stays strictly factual (observed profile numbers + code surfaces only — never prescribing solution code).
   - Strict provenance: only hypotheses backed by live provider + judge calls carry autonomous origin; pre-seeded ideas are labeled `origin="seeded"`.
6. **Execute in Isolation (3-Tier Validation Funnel + Closed-Loop `podq-watch` Daemon)**:
   Every candidate runs in an isolated `git worktree` behind the static patch linter and shared `podq` GPU/CPU lock; `podq-watch` runs as a closed-loop daemon that monitors queued remote jobs, ingests receipts automatically, and triggers reflection/promotion without manual polling:
   - **T0 (Autonomous Paired Microbench & Parity)**: unit/CPU tests + autonomously synthesized standalone paired kernel/layer microbenchmark + exact numerical parity + roofline check. Supported on 1-GPU SM120 pods (`pod_b`) even for `nproc=8` EP8 targets (`t0_single_gpu_proxy_supported: true`), while explicitly NEVER claiming multi-GPU E2E throughput.
   - **T1 (Paired Representative End-to-End)**: paired alternating repeats (`t1_repeats=3`) vs current provisional/champion on representative points; requires `t1_min_gain_ratio >= 1.005` AND `t1_require_outside_noise: true` (outside launch-to-launch noise) to promote to `provisional`.
   - **T2 (Official Multi-Repeat `compare.py` Gate)**: full official `scripts/benchmarks/reference/compare.py` with `MIN_REPEATS = 3` (no `relaxed_repeats` shortcut) on all scored points vs immutable `baseline`. Targets with `nproc > pod.num_gpus` (e.g. EP8 targets on 1-GPU pods) fail closed at T2 until an `>= nproc`-GPU host is provisioned.
7. **Reflect & Compound**: every experiment records paired statistics, VRAM delta, GC/noise telemetry, verdict, structured lesson, and `next_idea` in `memory.db`, linking `Provider call -> Evidence -> Hypothesis -> Patch -> Measured result`.

---

## Non-Negotiable Reliability Contract (VOID Gates)
A gate does not merely warn — it **VOIDS** the run:
1. **Environment parity:** capture image/venv digest, torch/cuda/triton versions, native extensions (`causal_conv1d`, `quack`, `cutlass`, `flash_attn`, `fla`), and fail on unexpected reference fallbacks.
2. **Numerics:** enforce official `batch_digests`, `step1_loss`, `loss_band`, `loss_mean`, `finite_loss`, and exact kernel/gradient parity.
3. **Workload identity:** identical dataset, seed, config, and total work across base and candidate.
4. **Portability:** guard arch-specific flags (`-march=native`, `-mavx*`, SM100-only `tcgen05` / >99 KiB SMEM on SM120) with runtime capability checks and portable fallbacks.
5. **Noise & GC diagnostics:** paired alternating runs on matched seeds, zero-variance-safe t-stat, per-step p50/p95, launch-to-launch spread, and Python GC pause counts.
6. **Isolation & Secrets:** serialize remote GPU access via shared `podq` locking, isolate edits in per-experiment git worktrees, and keep live pod IPs/ports/SSH paths out of tracked `target.yaml` (override via gitignored `pods.local.yaml` or env vars).
7. **Integrity:** `scripts/benchmarks/reference/` is strictly read-only; no unauthorized dependency files; no internal ticket IDs in code or commit messages.
8. **Reproduction:** every promoted `champion` reproduces cleanly from a fresh checkout on hardware matching `target.nproc`, reporting all scored points including slowdowns.
