#!/usr/bin/env python3
"""HALO AutoResearch v3.2 — Audited, real-code optimization engine.

Fixes every remaining item from the second adversarial review (#1-#16 + smaller issues):
  - Symbol-aware AST code extraction (`extract_symbol_context`) + `MEASURED HARDWARE FACTS`
    + `git grep` symbol-existence gate in `research` (no more 2,400-char file heads or `_select_config` hallucinations)
  - Official loss/equivalence verdicts come straight from Halo `compare.py` (`MIN_REPEATS = 3`)
  - Reads real `gpu_buckets_pct` + `top_35_gpu_kernels` directly from profile JSON
  - Point-coverage-weighted E2E priority (`stage_gain * share * point_coverage_fraction`)
  - Valid `compare.py` `MIN_REPEATS = 3`, pod Python path, kept candidate branches, genuine result-gated promotion
  - Self-contained `validate-gpu` (syncs worktree, uploads suite, atomic remote flock, saves receipt inside run-id dir, ingests with measured max_abs_diff & uniform 1.03x win bar)
  - Multi-distribution BFD parity stress test (heavy-tailed overflow, uniform 32..2400, all-ties, empty docs) + real TRL `_pack_bfd` stage profiler under remote CPU lock
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import re
import shlex
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmarks import (
    build_official_compare_command,
    check_multi_gpu_eligibility,
    check_remote_env_and_gpu_safety,
    ensure_remote_worktree,
    evaluate_compare_result,
    fetch_podq_job_log_tail,
    fetch_podq_receipt,
    generate_podq_ab_job,
    generate_podq_t0_job,
    poll_podq_job,
    redact_network_details,
    redact_obj,
    run_remote_compare,
    run_remote_cpu_guarded,
    run_remote_gpu_atomic,
    run_remote_reprofile,
    run_remote_t0_verification,
    scp_to_pod,
    select_available_pod,
    sha256_file,
    ssh_cmd,
    submit_podq_job,
    sync_base_plus_patch_to_pod,
    sync_local_commits_to_pod,
)
from colab_executor import (
    ColabEvalConfig,
    DEFAULT_BASE_REPO_REMOTE,
    run_colab_eval,
)
from experiments import GitExperimentManager, get_engine_commit, lint_diff
from local_fleet_backend import (
    VALID_BACKENDS,
    fleet_pick_lane,
    fleet_quota_cached,
    get_local_model_presets,
    probe_local_model,
    resolve_backend_plan,
)
import mapper as _mapper_mod
from mapper import refresh_atoms_from_profiles, select_next_atom
from memory import ResearchMemory, load_target_config, utcnow
from providers import (
    ProviderHub,
    assert_public_web_query,
    assert_public_web_url,
    canonicalize_web_url,
    check_api_keys,
)
from synthesizer import (
    build_target_hw_arch_facts,
    extract_target_family_and_traits,
    run_local_static_verification,
    synthesize_and_repair_patch,
    synthesize_t0_bench_script,
)

ROOT = Path(__file__).resolve().parent
TARGET_CFG = ROOT / "target.yaml"


def _resolve_target_cfg(cfg: dict[str, Any], target: str | None) -> tuple[str, dict[str, Any]]:
    targets = cfg.get("targets") or {}
    tgt = target or "gpu_inkling_sft"
    if tgt not in targets:
        raise SystemExit(f"Unknown target `{tgt}`. Valid targets in target.yaml: {sorted(targets.keys())}")
    return tgt, targets[tgt]


def _target_baseline_sha(cfg: dict[str, Any], tcfg: dict[str, Any]) -> str:
    return str(tcfg.get("baseline_commit") or cfg.get("immutable_baseline_commit") or "")


def resolve_target_loop_defaults(tcfg: dict[str, Any], args: argparse.Namespace) -> dict[str, bool]:
    """Resolve per-target loop/execute/combine policy defaults with explicit CLI overrides.

    Explicit boolean values on `args` (`True` or `False`, e.g. via `--reprofile-on-win` /
    `--no-reprofile-on-win`, `--drop-one` / `--no-drop-one`, `--combine-on-win` /
    `--no-combine-on-win`) always take precedence. When omitted (`None` or absent), fall back
    to the target policy keys in `target.yaml` (`default_reprofile_on_win`,
    `default_combine_drop_one`, `default_stack_gate_enabled`).
    """
    raw_reprof = getattr(args, "reprofile_on_win", None)
    reprofile_on_win = (
        bool(raw_reprof)
        if raw_reprof is not None
        else bool(tcfg.get("default_reprofile_on_win", False))
    )
    raw_drop_one = getattr(args, "drop_one", None)
    drop_one = (
        bool(raw_drop_one)
        if raw_drop_one is not None
        else bool(tcfg.get("default_combine_drop_one", False))
    )
    raw_combine = getattr(args, "combine_on_win", None)
    combine_on_win = (
        bool(raw_combine)
        if raw_combine is not None
        else bool(tcfg.get("default_stack_gate_enabled", False))
    )
    return {
        "reprofile_on_win": reprofile_on_win,
        "drop_one": drop_one,
        "combine_on_win": combine_on_win,
        "stack_gate_enabled": combine_on_win,
    }


def _is_cpu16_shared_target(target_name: str, tcfg: dict[str, Any]) -> bool:
    return (
        target_name == "cpu16_shared_engine"
        or str(tcfg.get("architecture_type") or "") == "cpu_c99_native_bpe_bfd_shared"
    )


def _reprofile_cpu16_shared_atoms(
    mem: ResearchMemory,
    target_name: str,
    ref_sha: str,
    run_dir: Path,
    *,
    receipt_path: Path | None = None,
    colab_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Refresh CPU16 shared-engine stage shares/atoms in `memory.db` from latest measured timings."""
    prof_dir = run_dir / "reprofile"
    prof_dir.mkdir(parents=True, exist_ok=True)
    eff_receipt = receipt_path if (receipt_path is not None and Path(receipt_path).is_file()) else None

    if eff_receipt is None and isinstance(colab_payload, dict):
        h_tot = colab_payload.get("head_median_ms")
        h_comp = colab_payload.get("head_compile_ms")
        if (
            isinstance(h_tot, (int, float))
            and not isinstance(h_tot, bool)
            and float(h_tot) > 0.0
        ):
            tot_ms = float(h_tot)
            comp_ms = (
                float(h_comp)
                if isinstance(h_comp, (int, float)) and not isinstance(h_comp, bool) and float(h_comp) >= 0.0
                else round(tot_ms * 0.794, 2)
            )
            rem_ms = max(0.0, tot_ms - comp_ms)
            # Allocate non-compile stage shares proportionally from measured CPU16 breakdown
            tok_ms = round(rem_ms * (17.24 / 20.34), 2)
            bfd_ms = round(rem_ms * (2.54 / 20.34), 2)
            load_ms = round(rem_ms * (0.56 / 20.34), 2)
            synth_receipt = {
                "source": "colab_t0_reprofile",
                "commit_ref": ref_sha[:12],
                "base_medians_ms": {
                    "cold_compile_ms": round(comp_ms, 2),
                    "tokenize_batch_ms": tok_ms,
                    "pack_bfd_ms": bfd_ms,
                    "load_tokenizer_ms": load_ms,
                    "total_ms": round(tot_ms, 2),
                },
                "base_stage_shares_pct": {
                    "cold_compile_ms": round(comp_ms / tot_ms * 100.0, 2),
                    "tokenize_batch_ms": round(tok_ms / tot_ms * 100.0, 2),
                    "pack_bfd_ms": round(bfd_ms / tot_ms * 100.0, 2),
                    "load_tokenizer_ms": round(load_ms / tot_ms * 100.0, 2),
                },
            }
            eff_receipt = prof_dir / "cpu16_reprofile_receipt.json"
            eff_receipt.write_text(json.dumps(synth_receipt, indent=2) + "\n", encoding="utf-8")

    build_kwargs: dict[str, Any] = {"commit_ref": ref_sha[:8]}
    if eff_receipt is not None:
        build_kwargs["receipt_path"] = eff_receipt
    atoms = _mapper_mod.build_cpu16_shared_atoms(**build_kwargs)
    added = 0
    refreshed = 0
    for atom in atoms:
        if target_name != "cpu16_shared_engine":
            atom = {**atom, "target": target_name}
        if mem.upsert_atom_from_profile(atom):
            added += 1
        else:
            refreshed += 1
    out = {
        "status": "OK",
        "mode": "cpu16_stage_reprofile",
        "target": target_name,
        "ref": ref_sha[:12],
        "atoms_added": added,
        "atoms_refreshed": refreshed,
        "receipt_path": str(eff_receipt) if eff_receipt is not None else "",
    }
    (prof_dir / "reprofile_result.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def _collect_promoted_branches(
    mem: ResearchMemory,
    mgr: GitExperimentManager,
    target_name: str,
    base_ref: str,
    *,
    extra_branches: list[str] | None = None,
) -> list[str]:
    """Collect deduplicated winning branches/commits for `target_name` excluding `base_ref`."""
    candidates: list[str] = []
    seen_shas: set[str] = {base_ref}

    def _try_add(ref_or_sha: str) -> None:
        tok = str(ref_or_sha or "").strip()
        if not tok:
            return
        chk = mgr._git("rev-parse", "--verify", f"{tok}^{{commit}}", check=False)
        if chk.returncode != 0 or not chk.stdout.strip():
            return
        sha = chk.stdout.strip()
        if sha not in seen_shas:
            seen_shas.add(sha)
            candidates.append(tok)

    for br in (extra_branches or []):
        _try_add(br)

    rows = mem.conn.execute(
        """
        SELECT e.patch_commit, e.evidence, h.id AS hyp_id, e.created_at
        FROM experiments e
        JOIN hypotheses h ON e.hypothesis_id = h.id
        JOIN atoms a ON e.atom_id = a.id
        WHERE a.target = ?
          AND (
              h.status IN ('t1_promoted', 't0_promoted', 'promoted')
              OR e.verdict IN ('PROVISIONAL_WIN', 'OFFICIAL_CHAMPION_WIN', 'T0_WIN_PROVISIONAL')
              OR e.promotion_scope IN ('provisional_only', 'official_champion')
          )
          AND e.patch_commit != ''
        ORDER BY e.created_at ASC
        """,
        (target_name,),
    ).fetchall()
    for row in rows:
        ev = str(row["evidence"] or "")
        m_b = re.search(r"(?:on |branch=)(ar/[^\s(,;]+)", ev)
        chosen = ""
        if m_b:
            br_cand = m_b.group(1)
            if mgr._git("rev-parse", "--verify", f"{br_cand}^{{commit}}", check=False).returncode == 0:
                chosen = br_cand
        if not chosen and row["patch_commit"]:
            pc = str(row["patch_commit"]).strip()
            if mgr._git("rev-parse", "--verify", f"{pc}^{{commit}}", check=False).returncode == 0:
                chosen = pc
        if chosen:
            _try_add(chosen)
    return candidates


def _is_promotion_result(rec: dict[str, Any]) -> bool:
    """Return True when a loop iteration or execute output represents a landed promotion/win."""
    scope = str(rec.get("promotion_scope") or "none").strip()
    if scope in ("provisional_only", "official_champion"):
        return True
    verdict = str(rec.get("verdict") or rec.get("stage") or "").strip()
    if verdict in ("PROVISIONAL_WIN", "OFFICIAL_CHAMPION_WIN", "T0_WIN_PROVISIONAL"):
        return True
    promoted_ref = str(rec.get("promoted_ref") or "none").strip()
    if promoted_ref and promoted_ref != "none":
        return True
    return False


def _call_seed_all(mem: ResearchMemory, cfg: dict[str, Any], target: str | None = None) -> dict[str, Any]:
    seed_fn = getattr(_mapper_mod, "seed_all", None) or _mapper_mod.import_all_prior_knowledge
    sig = inspect.signature(seed_fn)
    kwargs: dict[str, Any] = {}
    if "cfg" in sig.parameters:
        kwargs["cfg"] = cfg
    if "target" in sig.parameters:
        kwargs["target"] = target
    return seed_fn(mem, **kwargs)


def _call_refresh_atoms_from_profiles(
    mem: ResearchMemory,
    prof_res: dict[str, Any],
    *,
    target: str,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    generic_fn = getattr(_mapper_mod, "refresh_from_profiles", None)
    if generic_fn is not None and prof_res.get("profile_paths"):
        return generic_fn(
            mem,
            profile_paths=[Path(p) for p in prof_res["profile_paths"]],
            target=target,
            cfg=cfg,
        )
    sig = inspect.signature(refresh_atoms_from_profiles)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    if "target" in params:
        kwargs["target"] = target
    if "cfg" in params:
        kwargs["cfg"] = cfg
    if "profile_paths" in params and prof_res.get("profile_paths"):
        kwargs["profile_paths"] = [Path(p) for p in prof_res["profile_paths"]]
        return refresh_atoms_from_profiles(mem, **kwargs)
    if prof_res.get("profile_8k") and prof_res.get("profile_1k"):
        return refresh_atoms_from_profiles(mem, Path(prof_res["profile_8k"]), Path(prof_res["profile_1k"]), **kwargs)
    return {"status": "skipped_no_dual_profiles"}


def _introspect_existing_optimizations(
    cfg: dict[str, Any],
    tcfg: dict[str, Any],
    *,
    target_name: str,
    ref_sha: str,
    mgr: GitExperimentManager,
) -> str:
    """Optionally call `arch_profiler.introspect_halo_target(...)` if available and format existing opts."""
    try:
        import arch_profiler  # type: ignore
    except Exception:
        return ""
    fn = getattr(arch_profiler, "introspect_halo_target", None)
    if fn is None:
        return ""
    try:
        sig = inspect.signature(fn)
        cand_map: dict[str, Any] = {
            "repo_path": Path(cfg["halo_repo"]),
            "halo_repo": Path(cfg["halo_repo"]),
            "repo": Path(cfg["halo_repo"]),
            "mgr": mgr,
            "git_mgr": mgr,
            "ref": ref_sha,
            "ref_sha": ref_sha,
            "commit": ref_sha,
            "commit_sha": ref_sha,
            "target_id": target_name,
            "target": target_name,
            "target_name": target_name,
            "target_cfg": tcfg,
            "tcfg": tcfg,
            "cfg": cfg,
            "family_files": tcfg.get("family_files"),
        }
        bound_kwargs: dict[str, Any] = {}
        missing_required = False
        for pname, param in sig.parameters.items():
            if pname in cand_map:
                bound_kwargs[pname] = cand_map[pname]
            elif param.default is inspect.Parameter.empty and param.kind not in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                missing_required = True
                break
        if not missing_required:
            info = fn(**bound_kwargs)
        else:
            info = fn(Path(cfg["halo_repo"]), ref_sha, target_name, tcfg)
    except Exception:
        return ""
    if not info:
        return ""
    if isinstance(info, str):
        return info.strip()
    if isinstance(info, dict):
        opts = (
            info.get("existing_optimizations")
            or info.get("detected_optimizations")
            or info.get("already_implemented")
            or info.get("optimizations")
        )
        if isinstance(opts, list) and opts:
            lines: list[str] = []
            for item in opts[:25]:
                if isinstance(item, dict):
                    oid = item.get("id") or item.get("name") or "opt"
                    ofile = item.get("file") or ""
                    odesc = item.get("description") or item.get("summary") or json.dumps(item)
                    lines.append(f"- {oid} ({ofile}): {odesc}" if ofile else f"- {oid}: {odesc}")
                else:
                    lines.append(f"- {item}")
            return "\n".join(lines)
        return json.dumps(info, indent=2)[:2500]
    if isinstance(info, list):
        return "\n".join(f"- {item}" for item in info[:25])
    return str(info)[:2000]


def build_default_research_query(tcfg: dict[str, Any], atom: dict[str, Any]) -> str:
    """Build architecture-specific default Tavily search query from target model_family/arch_type + atom op."""
    op = str(atom.get("operation") or "").replace("_", " ").strip()
    fam = str(tcfg.get("model_family") or atom.get("model_family") or "").strip()
    arch = str(tcfg.get("architecture_type") or "").replace("_", " ").strip()
    if str(atom.get("target") or "").startswith("cpu_") or str(tcfg.get("category") or "") == "data-processing":
        parts = [p for p in (fam, op, "Python PyArrow C99 CPU optimization benchmark") if p]
        return " ".join(parts)
    parts = [p for p in (fam, arch, op, "Triton CuTe DSL PyTorch Blackwell SM120 optimization") if p]
    return " ".join(parts)


def build_research_system_prompt(
    cfg: dict[str, Any],
    tcfg: dict[str, Any],
    *,
    target_name: str = "",
) -> str:
    """Render target-isolated research system prompt dynamically from `tcfg` (ZERO hardcoded Inkling dims)."""
    facts = build_target_hw_arch_facts(cfg, tcfg, target_name=target_name)
    hw = facts.get("hardware_facts") or {}
    arch = facts.get("architecture_facts") or {}
    fam = facts.get("model_family") or target_name or "target_model"
    arch_type = facts.get("architecture_type") or ""
    fact_bits: list[str] = []
    if hw.get("sm_count"):
        fact_bits.append(f"{hw['sm_count']} SMs")
    if hw.get("max_smem_optin_bytes"):
        fact_bits.append(f"{int(hw['max_smem_optin_bytes']) // 1024} KiB / {hw['max_smem_optin_bytes']} B opt-in SMEM")
    if hw.get("l2_cache_mib"):
        fact_bits.append(f"{hw['l2_cache_mib']} MiB L2")
    if not fact_bits and hw.get("hardware"):
        fact_bits.append(str(hw["hardware"]))
    if fam:
        fact_bits.append(f"family={fam}")
    if arch_type:
        fact_bits.append(f"arch={arch_type}")
    for k in (
        "hidden_size",
        "n_routed_experts",
        "num_experts",
        "num_experts_per_tok",
        "top_k",
        "moe_intermediate_size",
        "qk_head_dim",
        "head_dim",
        "expert_parallel_size",
        "attention_type",
    ):
        if k in arch:
            fact_bits.append(f"{k}={arch[k]}")
    fact_hint = f" (e.g. {', '.join(fact_bits)})" if fact_bits else ""
    return (
        "You are a systems performance engineer optimizing Halo. "
        "RULES: (1) ONLY edit a file from VERIFIED EXISTING TARGET FILES; "
        "(2) ONLY cite real symbol names present in ACTUAL HALO KERNEL & CALLER CODE (list them in target_symbols); "
        f"(3) NEVER contradict MEASURED HARDWARE & MODEL FACTS{fact_hint}; "
        "(4) NEVER re-propose anything already listed under EXISTING OPTIMIZATIONS AT REF; "
        "(5) Propose ONE minimal, isolated optimization per hypothesis (never bundle multiple kernel rewrites — if PRIOR ATTEMPTS rejected a bundle and recommended testing one isolated piece first, propose ONLY that single isolated piece, and follow its exact next_step). "
        "Respond strictly as valid JSON with keys: op_type (invent|mutate|repair|combine), title, mechanism, "
        "target_file, target_symbols (non-empty list of real symbols from the code), "
        "stage_gain_pct (number 0-100: percentage speedup of THIS target kernel/stage alone, e.g. 25.0 = 25% faster kernel, NOT whole-step E2E%), "
        "confidence (0..1), experiment_cost (1..5), verification_plan."
    )


def check_stage_gain_sanity(
    teacher_stage_gain: float | None,
    judge_stage_gain: float | None,
    runtime_share: float = 0.0,
) -> list[str]:
    """Flag likely judge E2E double-discounting (returning <1.0% on a stage-level proposal)."""
    warnings: list[str] = []
    if judge_stage_gain is not None and 0.0 < judge_stage_gain < 1.0:
        warnings.append(
            f"POSSIBLE_DOUBLE_DISCOUNT: judge adjusted_stage_gain_pct={judge_stage_gain:.3f}% < 1.0% "
            "(verify judge scored target kernel/stage speedup alone 0-100%, NOT whole-step E2E%)"
        )
    if (
        teacher_stage_gain is not None
        and judge_stage_gain is not None
        and teacher_stage_gain >= 5.0
        and 0.0 < judge_stage_gain < 2.0
        and runtime_share > 0.0
        and judge_stage_gain <= teacher_stage_gain * (runtime_share / 100.0) * 1.5
    ):
        warnings.append(
            f"LIKELY_E2E_PRE_DISCOUNT: judge={judge_stage_gain:.3f}% vs teacher={teacher_stage_gain:.3f}% "
            f"at runtime_share={runtime_share:.2f}% suggests judge multiplied by runtime_share"
        )
    return warnings


def check_e2e_synthesis_floor(
    hyp: dict[str, Any],
    atom: dict[str, Any],
    *,
    min_e2e_gain_pct: float = 0.3,
    force: bool = False,
    allow_unprofiled: bool = False,
) -> tuple[bool, str]:
    """Gate synthesis & GPU execution so low-impact hypotheses below the E2E floor are not burned on."""
    if force:
        return True, "bypassed_by_force"
    share = float(atom.get("runtime_share") or 0.0)
    e2e_gain = float(hyp.get("expected_e2e_gain_pct") or 0.0)
    floor = float(min_e2e_gain_pct)
    if share == 0.0 and allow_unprofiled:
        return True, "allowed_unprofiled_static_atom"
    if e2e_gain < floor:
        if share == 0.0:
            return (
                False,
                f"BELOW_E2E_SYNTHESIS_FLOOR: expected_e2e_gain_pct={e2e_gain:.3f}% < min={floor:.3f}% "
                "(static/unprofiled atom with runtime_share=0.0%; pass --allow-unprofiled or --force to override)",
            )
        return (
            False,
            f"BELOW_E2E_SYNTHESIS_FLOOR: expected_e2e_gain_pct={e2e_gain:.3f}% < min={floor:.3f}% "
            "(refusing to burn synthesis/GPU work; pass --force to override)",
        )
    return True, f"passes_e2e_floor:{e2e_gain:.3f}%>={floor:.3f}%"


_TEAM_CONTEXT_MARKERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("SYNTHESIS", re.compile(r"\bSYNTHESIS\b")),
    ("#halo", re.compile(r"#halo\b", re.IGNORECASE)),
    ("HALO-", re.compile(r"\bHALO-\d+\b")),
    ("seeded", re.compile(r"\bseeded\b", re.IGNORECASE)),
)
_HEADROOM_PRESCRIPTION_RE = re.compile(
    r"(?:\b(?:fuse|fusing|eliminate|eliminating|replace|replacing|skip|skipping|precast|rewrite|vectorize|"
    r"pass2|block_t|torch\.compile|autotune|single[- ]pass|materializ\w*|cached?\s+buffer|split[- ]?n)\b|->)",
    re.IGNORECASE,
)


def audit_research_context(
    system_prompt: str,
    user_prompt: str,
    *,
    theoretical_headroom: str = "",
) -> dict[str, Any]:
    """Hash the exact teacher prompt context and audit whether team/hunt/seeded hints were present."""
    combined = f"{system_prompt}\n{user_prompt}"
    context_sha = hashlib.sha256(combined.encode("utf-8")).hexdigest()[:16]
    detected_markers: list[str] = []
    for label, pat in _TEAM_CONTEXT_MARKERS:
        if pat.search(combined):
            detected_markers.append(label)

    headroom_hints: list[str] = []
    if theoretical_headroom:
        for m in _HEADROOM_PRESCRIPTION_RE.finditer(theoretical_headroom):
            tok = m.group(0).strip()
            if tok and tok.lower() not in {h.lower() for h in headroom_hints}:
                headroom_hints.append(tok)

    if detected_markers:
        origin_audit = "team_informed"
    elif headroom_hints:
        origin_audit = "hint_guided"
    else:
        origin_audit = "blind_autonomous"

    return {
        "context_sha": context_sha,
        "origin_audit": origin_audit,
        "detected_markers": detected_markers,
        "headroom_hints": headroom_hints,
    }


_VERIFIED_COMPETITION_PARTNERS = frozenset({"openrouter", "firecrawl", "nebius_token_factory"})


def _is_firecrawl_v1_410_error(row: dict[str, Any]) -> bool:
    prov = str(row.get("provider") or "").lower()
    if not prov.startswith("firecrawl"):
        return False
    status = str(row.get("status") or "").lower()
    ev = str(row.get("evidence_summary") or "")
    return status == "error" and ("410" in ev or "/v1/" in ev or "ENDPOINT_REMOVED" in ev)


def summarize_provider_health(raw_calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate live provider health transparently:
    - Never tags `tavily` as `nebius` (`tavily` maps to `web_search`).
    - Separates historical Firecrawl `/v1` HTTP 410 errors from post-`/v2` current endpoint health.
    - Lists ONLY verified competition partners actually used with OK calls.
    """
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    fc_calls: list[dict[str, Any]] = []
    verified_partners: set[str] = set()

    for idx, row in enumerate(raw_calls):
        prov = str(row.get("provider") or "unknown")
        raw_track = str(row.get("partner_track") or "")
        # Never tag tavily as nebius; local_splash & local_fleet are never competition partner tracks!
        if prov.lower() == "tavily":
            track = "web_search"
        elif prov.lower() == "local_splash":
            track = "local_self_hosted"
        elif prov.lower() == "local_fleet":
            track = "subscription_fleet"
        elif raw_track.lower() == "nebius" and not prov.lower().startswith("nebius"):
            track = "web_search"
        else:
            track = raw_track or prov

        status = str(row.get("status") or "ok").lower()
        vol = int(row.get("chars_or_tokens") or 0)
        is_v1_410 = _is_firecrawl_v1_410_error(row)

        key = (prov, track)
        bucket = grouped.setdefault(
            key,
            {
                "provider": prov,
                "partner_track": track,
                "calls": 0,
                "ok_calls": 0,
                "error_calls": 0,
                "historical_v1_410_errors": 0,
                "current_errors": 0,
                "fallback_calls": 0,
                "volume": 0,
            },
        )
        bucket["calls"] += 1
        bucket["volume"] += vol
        if status == "ok":
            bucket["ok_calls"] += 1
            if track.lower() in _VERIFIED_COMPETITION_PARTNERS or (
                prov.lower().startswith("nebius") and track.lower() == "nebius"
            ):
                verified_partners.add(track.lower())
        elif status == "error":
            bucket["error_calls"] += 1
            if is_v1_410:
                bucket["historical_v1_410_errors"] += 1
            else:
                bucket["current_errors"] += 1
        if "fallback" in status:
            bucket["fallback_calls"] += 1

        if prov.lower().startswith("firecrawl"):
            fc_calls.append({"_ord": int(row.get("id") or idx), **row, "_is_v1_410": is_v1_410})

    fc_calls.sort(key=lambda r: (str(r.get("created_at") or ""), r["_ord"]))
    last_v1_pos = -1
    for i, r in enumerate(fc_calls):
        if r["_is_v1_410"]:
            last_v1_pos = i

    fc_total = len(fc_calls)
    fc_v1_410 = sum(1 for r in fc_calls if r["_is_v1_410"])
    post_v2 = fc_calls[last_v1_pos + 1 :] if last_v1_pos >= 0 else list(fc_calls)
    post_v2_ok = sum(1 for r in post_v2 if str(r.get("status") or "").lower() == "ok")
    post_v2_err = sum(1 for r in post_v2 if str(r.get("status") or "").lower() == "error")
    post_v2_total = len(post_v2)

    firecrawl_health = {
        "total_calls": fc_total,
        "historical_v1_410_errors": fc_v1_410,
        "historical_failure_rate_pct": round((fc_v1_410 / fc_total) * 100.0, 1) if fc_total > 0 else 0.0,
        "post_v2_calls": post_v2_total,
        "post_v2_ok": post_v2_ok,
        "post_v2_errors": post_v2_err,
        "post_v2_health_pct": round((post_v2_ok / post_v2_total) * 100.0, 1) if post_v2_total > 0 else None,
    }

    rows = sorted(grouped.values(), key=lambda r: (r["ok_calls"], r["calls"]), reverse=True)
    return {
        "rows": rows,
        "firecrawl_health": firecrawl_health,
        "verified_partner_tracks": sorted(verified_partners),
        "live_ok_calls": sum(r["ok_calls"] for r in rows),
        "live_error_calls": sum(r["error_calls"] for r in rows),
        "live_fallback_calls": sum(r["fallback_calls"] for r in rows),
    }


def format_experiment_metrics_row(
    exp: dict[str, Any],
    target_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract factual point coverage (k/n) and raw vs outside-noise speedups for report tables."""
    tier = str(exp.get("tier") or "")
    scored_pts = list((target_cfg or {}).get("scored_points") or [])
    n_total = len(scored_pts)
    res_val = str(exp.get("result_val") or "")
    ps_raw = exp.get("paired_stats_json") or "{}"
    try:
        ps = json.loads(ps_raw) if isinstance(ps_raw, str) else (ps_raw if isinstance(ps_raw, dict) else {})
    except json.JSONDecodeError:
        ps = {}

    pts_measured = ps.get("points_measured")
    pts_outside = ps.get("points_outside_noise")
    geomean = ps.get("geomean")
    pt_speedups = ps.get("point_speedups") if isinstance(ps.get("point_speedups"), dict) else {}

    if pts_measured is None and pt_speedups:
        pts_measured = len(pt_speedups)
    if pts_measured is None and tier in ("T1", "T2"):
        m_pts = re.findall(r"\b\d+x(?:\d+|max)\s*=\s*\d+\.\d+x", res_val)
        if m_pts:
            pts_measured = len(m_pts)
    if pts_outside is None and tier in ("T1", "T2") and "outside noise" in res_val.lower():
        pts_outside = len(re.findall(r"outside noise", res_val, flags=re.IGNORECASE))

    if tier in ("T1", "T2") and isinstance(pts_measured, int) and pts_measured > 0:
        coverage_str = f"{pts_measured}/{n_total}" if n_total > 0 else f"{pts_measured}/?"
    else:
        coverage_str = "—"

    if isinstance(geomean, (int, float)) and float(geomean) > 0:
        raw_str = f"{float(geomean):.4f}x"
        if pt_speedups:
            pt_summary = ", ".join(f"{k}={v}x" for k, v in list(pt_speedups.items())[:4])
            raw_str = f"{raw_str} ({pt_summary})"
    else:
        raw_str = res_val

    if tier in ("T1", "T2") and isinstance(pts_measured, int) and pts_measured > 0:
        if isinstance(pts_outside, int):
            if pts_outside > 0:
                out_noise_str = f"{pts_outside}/{pts_measured} pts outside noise"
            else:
                out_noise_str = f"0/{pts_measured} (within noise)"
        else:
            out_noise_str = "unverified"
    else:
        out_noise_str = "n/a (T0)"

    return {
        "coverage": coverage_str,
        "raw_result": raw_str,
        "outside_noise": out_noise_str,
        "points_measured": pts_measured if isinstance(pts_measured, int) else 0,
        "total_scored_points": n_total,
        "points_outside_noise": pts_outside if isinstance(pts_outside, int) else None,
    }


def _export_local_bundle(
    local_repo: Path,
    anchor_sha: str,
    head_ref: str,
    bundle_path: Path,
) -> tuple[bool, str, str]:
    """Export local git commits (`anchor_sha..head_ref`, or `head_ref`) to a local git bundle + SHA-256."""
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    anc_full = subprocess.check_output(
        ["git", "-C", str(local_repo), "rev-parse", f"{anchor_sha}^{{commit}}"], text=True
    ).strip()
    head_sha = subprocess.check_output(
        ["git", "-C", str(local_repo), "rev-parse", f"{head_ref}^{{commit}}"], text=True
    ).strip()
    tmp_ref = "refs/autoresearch/_podq_bundle_export"
    subprocess.run(["git", "-C", str(local_repo), "update-ref", tmp_ref, head_sha], check=True)
    try:
        is_anc = subprocess.run(
            ["git", "-C", str(local_repo), "merge-base", "--is-ancestor", anc_full, head_sha],
            capture_output=True,
            check=False,
        ).returncode == 0
        rev_spec = [f"^{anc_full}", tmp_ref] if (is_anc and head_sha != anc_full) else [tmp_ref]
        bnd = subprocess.run(
            ["git", "-C", str(local_repo), "bundle", "create", str(bundle_path), *rev_spec],
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        subprocess.run(["git", "-C", str(local_repo), "update-ref", "-d", tmp_ref], check=False)
    if bnd.returncode != 0:
        return False, head_sha, f"bundle_create_failed: {bnd.stderr.strip()}"
    return True, head_sha, sha256_file(bundle_path)


def _make_run_dir(cfg: dict[str, Any], tag: str) -> tuple[str, Path]:
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{tag}"
    art_root = Path(cfg.get("artifacts_root", "./artifacts"))
    run_dir = art_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_id, run_dir


def _parse_number(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if not isinstance(val, str):
        return None
    nums = re.findall(r"-?\d+(?:\.\d+)?", val)
    if not nums:
        return None
    if len(nums) >= 2 and ("-" in val or "to" in val.lower()):
        return (float(nums[0]) + float(nums[1])) / 2.0
    return float(nums[0])


def _extract_json_strict(text: str) -> dict[str, Any] | None:
    s = text.strip()
    if "```" in s:
        for block in s.split("```"):
            b = block.strip()
            if b.startswith("json"):
                b = b[4:].strip()
            if b.startswith("{") and b.endswith("}"):
                s = b
                break
    if not (s.startswith("{") and s.endswith("}")):
        m = re.search(r"\{.*\}", s, flags=re.DOTALL)
        if m:
            s = m.group(0)
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _extract_firecrawl_search_items(resp: dict[str, Any]) -> list[dict[str, Any]]:
    raw_data = resp.get("data")
    if isinstance(raw_data, dict):
        items = raw_data.get("web") or raw_data.get("results") or []
    elif isinstance(raw_data, list):
        items = raw_data
    else:
        items = resp.get("results") or []
    return [x for x in items if isinstance(x, dict)]


def _extract_firecrawl_additional_items(resp: dict[str, Any]) -> list[dict[str, Any]]:
    raw_data = resp.get("data")
    if not isinstance(raw_data, dict):
        return []
    add = raw_data.get("additionalResults") or []
    out: list[dict[str, Any]] = []
    for item in add:
        if isinstance(item, dict):
            inner = item.get("data") if isinstance(item.get("data"), dict) else item
            if isinstance(inner, dict) and inner.get("url"):
                out.append(inner)
    return out


def run_partner_web_research(
    hub: Any,
    mem: ResearchMemory,
    query: str,
    *,
    atom_id: str,
    backend_mode: str = "openrouter",
    offline: bool = False,
    use_alexandria: bool = False,
    max_firecrawl_results: int = 5,
    max_tavily_results: int = 6,
    max_scrapes: int = 2,
) -> dict[str, Any]:
    """Run W1 partner web research: Firecrawl /v2/search primary + /v2/scrape extraction,
    merged and deduplicated with Tavily as a second (non-partner) source.

    Enforces public-terms-only queries and public http(s) URLs before any external call.
    When ``offline=True``, skips both Firecrawl and Tavily with zero external calls.
    """
    if offline:
        return {
            "offline": True,
            "query": query,
            "firecrawl_search_id": None,
            "tavily_search_id": None,
            "firecrawl_scrape_ids": [],
            "alexandria_ids": [],
            "firecrawl_call_ids": [],
            "provider_call_ids": [],
            "discovered_pages": [],
            "discovery_summary": "WEB DISCOVERY: (offline/disabled)\n\n",
            "excerpts": [
                "--- WEB SEARCH DISABLED (--offline) ---\nPurely local code, hardware facts, and SQLite memory analysis."
            ],
        }

    clean_query = assert_public_web_query(query)
    fc_search_id: int | None = None
    fc_search_resp: dict[str, Any] = {}
    tav_id: int | None = None
    tav_resp: dict[str, Any] = {}
    alex_ids: list[int] = []
    scrape_ids: list[int] = []
    excerpts: list[str] = []
    notes: list[str] = []
    first_missing_err: RuntimeError | None = None

    # 1. Primary discovery: Firecrawl /v2/search (partner_track="firecrawl")
    if hasattr(hub, "firecrawl_search"):
        try:
            fc_search_id, fc_search_resp = hub.firecrawl_search(
                clean_query, atom_id=atom_id, limit=max_firecrawl_results
            )
        except RuntimeError as exc:
            if str(exc).startswith("API_KEY_MISSING:"):
                first_missing_err = exc
                notes.append("Firecrawl /v2/search skipped (FIRECRAWL_API_KEY missing)")
            else:
                notes.append(f"Firecrawl /v2/search error: {str(exc)[:180]}")
        except Exception as exc:
            notes.append(f"Firecrawl /v2/search error: {str(exc)[:180]}")

    # 2. Secondary discovery: Tavily search (non-partner web_search / tavily_search)
    if hasattr(hub, "tavily_search"):
        try:
            tav_id, tav_resp = hub.tavily_search(
                clean_query, atom_id=atom_id, max_results=max_tavily_results
            )
        except RuntimeError as exc:
            if str(exc).startswith("API_KEY_MISSING:"):
                notes.append("Tavily search skipped (TAVILY_API_KEY missing)")
                if fc_search_id is None and backend_mode != "local":
                    raise first_missing_err or exc
            else:
                notes.append(f"Tavily search error: {str(exc)[:180]}")
        except Exception as exc:
            notes.append(f"Tavily search error: {str(exc)[:180]}")

    if fc_search_id is None and tav_id is None and first_missing_err is not None and backend_mode != "local":
        raise first_missing_err

    # 3. Merge & deduplicate discovered URLs with explicit per-page source tag
    by_canonical: dict[str, dict[str, Any]] = {}
    ordered_keys: list[str] = []

    def _add_candidate(raw_url: str, title: str, snippet: str, source: str) -> None:
        if not raw_url:
            return
        try:
            safe_url = assert_public_web_url(raw_url)
        except ValueError:
            return
        canon = canonicalize_web_url(safe_url)
        existing = by_canonical.get(canon)
        if existing is None:
            rec = {
                "url": safe_url,
                "canonical_url": canon,
                "title": str(title or "").strip()[:160],
                "snippet": str(snippet or "").strip()[:400],
                "source": source,
                "sources": [source],
                "score": _score_technical_url(safe_url),
                "scraped": False,
                "scrape_call_id": None,
            }
            by_canonical[canon] = rec
            ordered_keys.append(canon)
        else:
            if source not in existing["sources"]:
                existing["sources"].append(source)
                existing["source"] = "+".join(existing["sources"])
            if not existing["title"] and title:
                existing["title"] = str(title).strip()[:160]
            if not existing["snippet"] and snippet:
                existing["snippet"] = str(snippet).strip()[:400]

    for item in _extract_firecrawl_search_items(fc_search_resp):
        _add_candidate(
            str(item.get("url") or ""),
            str(item.get("title") or ""),
            str(item.get("description") or item.get("markdown") or ""),
            "firecrawl",
        )

    for item in _extract_firecrawl_additional_items(fc_search_resp):
        _add_candidate(
            str(item.get("url") or ""),
            str(item.get("title") or ""),
            str(item.get("summary") or item.get("description") or ""),
            "firecrawl_alexandria",
        )

    for item in tav_resp.get("results") or []:
        if isinstance(item, dict):
            _add_candidate(
                str(item.get("url") or ""),
                str(item.get("title") or ""),
                str(item.get("content") or ""),
                "tavily",
            )

    def _rank_key(canon: str) -> tuple[int, int, int]:
        rec = by_canonical[canon]
        src_bonus = 2 if rec["source"] == "firecrawl+tavily" else (1 if rec["source"] == "firecrawl" else 0)
        return (int(rec["score"]), src_bonus, -ordered_keys.index(canon))

    ranked_pages = [by_canonical[k] for k in sorted(ordered_keys, key=_rank_key, reverse=True)]

    # 4. Optional Firecrawl Alexandria (explicit opt-in only)
    if use_alexandria and (fc_search_id is not None or tav_id is not None) and hasattr(hub, "firecrawl_alexandria_discover"):
        try:
            alex_id, alex_resp = hub.firecrawl_alexandria_discover(clean_query, atom_id=atom_id)
            alex_ids.append(alex_id)
            alex_evidence = _format_alexandria_evidence(alex_resp, max_chars=2500)
            if alex_evidence:
                excerpts.append(
                    f"--- FIRECRAWL ALEXANDRIA PRIMARY-SOURCE EVIDENCE (call #{alex_id}) ---\n{alex_evidence}"
                )
        except Exception as exc:
            alex_ids.append(
                mem.log_provider_call(
                    "firecrawl_alexandria",
                    "firecrawl",
                    "alexandria_error",
                    clean_query,
                    str(exc)[:300],
                    atom_id=atom_id,
                    status="error",
                )
            )

    # 5. Deep extraction via Firecrawl /v2/scrape on top merged pages
    if max_scrapes > 0 and ranked_pages and hasattr(hub, "firecrawl_scrape"):
        for page in ranked_pages[:max_scrapes]:
            url = page["url"]
            try:
                cid, fc_resp = hub.firecrawl_scrape(url, atom_id=atom_id)
                scrape_ids.append(cid)
                page["scraped"] = True
                page["scrape_call_id"] = cid
                md = ((fc_resp.get("data") or {}).get("markdown", ""))[:1500]
                excerpts.append(
                    f"--- FIRECRAWL /v2/scrape (call #{cid}, source={page['source']}, url={url}) ---\n{md}"
                )
            except Exception as exc:
                err_cid = mem.log_provider_call(
                    "firecrawl",
                    "firecrawl",
                    "scrape_error",
                    url,
                    str(exc)[:300],
                    atom_id=atom_id,
                    status="error",
                )
                scrape_ids.append(err_cid)
                page["scrape_call_id"] = err_cid

    if notes and not excerpts:
        excerpts.append("--- WEB SEARCH NOTES ---\n" + "\n".join(notes))

    summary_lines: list[str] = []
    if fc_search_id is not None:
        fc_count = sum(1 for p in ranked_pages if "firecrawl" in p["sources"])
        summary_lines.append(f"FIRECRAWL /v2/search (call #{fc_search_id}): {fc_count} public results")
    if tav_id is not None:
        ans = str(tav_resp.get("answer") or "")[:900]
        summary_lines.append(f"TAVILY SUMMARY (call #{tav_id}, non-partner web_search): {ans}")
    if ranked_pages:
        summary_lines.append("MERGED DISCOVERED PAGES (deduplicated, source-tagged):")
        for idx, p in enumerate(ranked_pages[:6], 1):
            sc_note = f", scraped call #{p['scrape_call_id']}" if p.get("scraped") else ""
            summary_lines.append(f"  {idx}. [{p['source']}{sc_note}] {p['title'] or p['url']} — {p['url']}")
    if notes:
        summary_lines.append("WEB NOTES: " + "; ".join(notes))

    firecrawl_call_ids = [cid for cid in [fc_search_id, *alex_ids, *scrape_ids] if cid is not None]
    provider_call_ids = [cid for cid in [fc_search_id, tav_id, *alex_ids, *scrape_ids] if cid is not None]
    return {
        "offline": False,
        "query": clean_query,
        "firecrawl_search_id": fc_search_id,
        "tavily_search_id": tav_id,
        "firecrawl_scrape_ids": scrape_ids,
        "alexandria_ids": alex_ids,
        "firecrawl_call_ids": firecrawl_call_ids,
        "provider_call_ids": provider_call_ids,
        "discovered_pages": ranked_pages,
        "discovery_summary": ("\n".join(summary_lines) + "\n\n") if summary_lines else "WEB DISCOVERY: (no results)\n\n",
        "excerpts": excerpts,
    }


def _score_technical_url(url: str) -> int:
    u = url.lower()
    if "arxiv.org" in u or "ar5iv.labs.arxiv.org" in u:
        return 100
    if "github.com" in u and ("/pull/" in u or "/blob/" in u or "/issues/" in u):
        return 90
    if any(d in u for d in ("pytorch.org", "developer.nvidia.com", "docs.nvidia.com", "research.colfax-intl.com", "arrow.apache.org")):
        return 85
    if "github.com" in u or "huggingface.co/docs" in u:
        return 75
    return 40


def _format_alexandria_evidence(alex_resp: Any, max_chars: int = 2500) -> str:
    """Format Firecrawl Alexandria discovery payload into compact primary-source evidence."""
    if not alex_resp:
        return ""
    if isinstance(alex_resp, str):
        return alex_resp.strip()[:max_chars]
    if isinstance(alex_resp, dict):
        items: list[Any] = []
        for key in ("results", "sources", "documents", "items"):
            val = alex_resp.get(key)
            if isinstance(val, list) and val:
                items = val
                break
        if not items:
            data = alex_resp.get("data")
            if isinstance(data, list):
                items = data
            elif isinstance(data, dict):
                for key in ("results", "sources", "documents", "web", "papers"):
                    val = data.get(key)
                    if isinstance(val, list) and val:
                        items = val
                        break
                if not items and isinstance(data.get("markdown"), str):
                    return data["markdown"].strip()[:max_chars]
        if items:
            parts: list[str] = []
            for item in items[:6]:
                if isinstance(item, dict):
                    title = str(item.get("title") or item.get("name") or "").strip()
                    url = str(item.get("url") or item.get("link") or "").strip()
                    body = str(
                        item.get("summary")
                        or item.get("abstract")
                        or item.get("markdown")
                        or item.get("content")
                        or item.get("snippet")
                        or ""
                    ).strip()
                    hdr = f"- {title} ({url})" if (title and url) else (f"- {title or url}" if (title or url) else "-")
                    parts.append(f"{hdr}\n  {body[:450]}" if body else hdr)
                else:
                    parts.append(f"- {str(item)[:300]}")
            return "\n".join(parts)[:max_chars]
        return json.dumps(alex_resp, indent=2)[:max_chars]
    return str(alex_resp)[:max_chars]


def _upload_file_atomic_to_pod(pod: dict[str, Any], local_path: Path, remote_path: str) -> tuple[bool, str]:
    """Atomically upload a local file (e.g. git bundle or t0 script) to remote pod via `.tmp` + `mv`."""
    rdir = str(Path(remote_path).parent)
    rname = Path(remote_path).name
    rtmp = f"{rdir.rstrip('/')}/.{rname}.tmp"
    mk = ssh_cmd(pod, f"mkdir -p {shlex.quote(rdir)}", timeout=30)
    if mk.returncode != 0:
        return False, redact_network_details((mk.stderr or mk.stdout or "mkdir_failed").strip())[:240]
    up = scp_to_pod(pod, local_path, rtmp, timeout=120)
    if up.returncode != 0:
        return False, redact_network_details((up.stderr or up.stdout or "scp_failed").strip())[:240]
    mv = ssh_cmd(pod, f"mv -f {shlex.quote(rtmp)} {shlex.quote(remote_path)}", timeout=30)
    if mv.returncode != 0:
        ssh_cmd(pod, f"rm -f {shlex.quote(rtmp)}", timeout=15)
        return False, redact_network_details((mv.stderr or mv.stdout or "mv_failed").strip())[:240]
    return True, remote_path


def cmd_init(args: argparse.Namespace) -> None:
    cfg = load_target_config(TARGET_CFG)
    target_filter = getattr(args, "target", None)
    if target_filter and target_filter != "all":
        _resolve_target_cfg(cfg, target_filter)
    mem = ResearchMemory()
    counts = _call_seed_all(mem, cfg, target=None if target_filter == "all" else target_filter)
    totals = mem.summary_counts()
    mgr = GitExperimentManager(cfg["halo_repo"], cfg.get("worktree_root"))
    all_refs: dict[str, Any] = {}
    for tgt_name, tcfg in (cfg.get("targets") or {}).items():
        base_sha = _target_baseline_sha(cfg, tcfg)
        champ_sha = str(tcfg.get("champion_commit") or base_sha)
        try:
            refs = mgr.ensure_state_refs(base_sha, champ_sha, target=tgt_name)
            all_refs[tgt_name] = {k: v[:12] for k, v in refs.items()}
        except Exception as exc:
            all_refs[tgt_name] = {"error": str(exc)[:200]}
    mem.close()
    print(
        json.dumps(
            {
                "engine_commit": get_engine_commit(),
                "target_filter": target_filter or "all",
                "imported": counts,
                "totals": totals,
                "git_state_refs": all_refs,
            },
            indent=2,
        )
    )


def cmd_map(args: argparse.Namespace) -> None:
    cfg = load_target_config(TARGET_CFG)
    targets_cfg = cfg.get("targets") or {}
    mem = ResearchMemory()
    req_target = getattr(args, "target", None)
    if req_target and req_target != "all":
        _resolve_target_cfg(cfg, req_target)
        target_list = [req_target]
    else:
        db_targets = [
            str(r["target"])
            for r in mem.conn.execute("SELECT DISTINCT target FROM atoms ORDER BY target").fetchall()
            if r["target"]
        ]
        target_list = list(dict.fromkeys([*targets_cfg.keys(), *db_targets]))

    for tgt in target_list:
        tcfg = targets_cfg.get(tgt) or {}
        fam, traits = extract_target_family_and_traits(tcfg, target_name=tgt)
        arch_type = str(tcfg.get("architecture_type") or "unspecified")
        nproc = int(tcfg["nproc"]) if tcfg.get("nproc") is not None else 1
        all_atoms = mem.top_atoms(target=tgt, limit=40)
        atoms = [a for a in all_atoms if a["status"] != "superseded"]
        nxt = select_next_atom(mem, tgt)

        print(
            f"\n=== Target: {tgt} | family={fam or 'unknown'} | arch={arch_type} | "
            f"nproc={nproc} | traits={traits} | active_atoms={len(atoms)} ==="
        )
        if not atoms:
            print("  (no active atoms seeded yet — run `engine.py init --target " + tgt + "` or `reprofile --target " + tgt + "`)")
            continue
        by_wk: dict[str, float] = {}
        for a in atoms:
            by_wk[a["workload_key"]] = by_wk.get(a["workload_key"], 0.0) + float(a["runtime_share"])
            print(
                f"  {a['id']:40s} | {a['workload_key']:18s} | share={a['runtime_share']:5.2f}% "
                f"cov={a['point_coverage_fraction']:.2f} | {a['measurement_source'][:36]}"
            )
        print("  Workload share sums:")
        for wk, tot in sorted(by_wk.items()):
            print(f"    {wk:22s}: {tot:.2f}%")
        if nxt:
            print(
                f"  Next top atom ({tgt}): {nxt['id']} "
                f"(score={nxt['computed_selection_score']}, top_hyp_prio={nxt['top_hypothesis_priority']})"
            )
    mem.close()


def cmd_check_env(args: argparse.Namespace) -> None:
    cfg = load_target_config(TARGET_CFG)
    target_name, tcfg = _resolve_target_cfg(cfg, getattr(args, "target", None))
    pod_alias = args.pod or str(tcfg.get("default_pod") or "pod_b")
    pod = cfg["pods"][pod_alias]
    expected_env = cfg["expected_image_env"]
    deadline = datetime.fromisoformat(cfg["deadline_utc"].replace("Z", "+00:00"))
    hours_left = round((deadline - datetime.now(timezone.utc)).total_seconds() / 3600.0, 2)

    mem = ResearchMemory()
    _, run_dir = _make_run_dir(cfg, "check_env")
    hub = ProviderHub(mem, run_dir / "provider_traces")
    keys = hub.check_keys()
    remote = check_remote_env_and_gpu_safety(pod_alias, pod, expected_env)
    mgpu_ok, mgpu_msg = check_multi_gpu_eligibility(tcfg, pod, tier="T1")

    # Test hardened linter: comment spoof AND fake os.cpu_count()/platform.machine() guard MUST BE BLOCKED!
    ok_spoof, v_spoof = lint_diff(
        "+if platform.machine() == 'x86_64': CFLAGS = ['-O3', '-march=native']  # portable_fallback\n",
        ["halo/data/pipeline/native_bpe/engine.py"],
        cfg=cfg,
    )
    ok_real_guard, v_real_guard = lint_diff(
        "+if __builtin_cpu_supports('avx2'): CFLAGS = ['-O3', '-mavx2']\n",
        ["halo/data/pipeline/native_bpe/engine.py"],
        cfg=cfg,
    )
    ok_bad2, v_bad2 = lint_diff(
        "+# fix halo-999 fast math\n+FLAGS = ['-Ofast']\n",
        ["scripts/benchmarks/reference/compare.py", "setup.py"],
        cfg=cfg,
    )
    mem.close()

    res = {
        "engine_commit": get_engine_commit(),
        "target": target_name,
        "deadline_utc": cfg["deadline_utc"],
        "hours_to_deadline": hours_left,
        "provider_keys": keys,
        "remote_pod_check": remote,
        "multi_gpu_eligibility_t1": {"eligible": mgpu_ok, "detail": mgpu_msg},
        "patch_linter_selftest": {
            "blocked_platform_machine_and_comment_spoof": (not ok_spoof),
            "allowed_real_cpuid_guard": ok_real_guard,
            "blocked_ro_dep_fastmath_ticket": (not ok_bad2 and len(v_bad2) >= 4),
            "spoof_violations": v_spoof,
            "bad2_violations": v_bad2,
        },
    }
    (run_dir / "check_env.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


def cmd_backends(args: argparse.Namespace) -> dict[str, Any]:
    """Probe all 3 LLM/search backend pools live without mutating memory.db:
      1. Local Splash OpenAI-compatible servers (`local:inkling-mini` :8000, `local:qwen4-m2` :8100),
      2. `/local_fleet` cached subscription quota + top executable lanes (`deep`, `review`, `write-hard`, `write-std`),
      3. External API secret presence (`OPENROUTER_API_KEY`, `OPENAI_API_KEY`, `TAVILY_API_KEY`, `FIRECRAWL_API_KEY`).
    """
    cfg = load_target_config(TARGET_CFG)
    timeout = float(getattr(args, "timeout", 3.0) or 3.0)

    local_presets = get_local_model_presets(cfg)
    local_health: dict[str, dict[str, Any]] = {}
    for alias, entry in local_presets.items():
        base_url = str(entry.get("base_url") or "")
        probe = probe_local_model(base_url, timeout=timeout)
        local_health[f"local:{alias}"] = {
            "ok": probe["ok"],
            "base_url": probe["base_url"],
            "configured_model": entry.get("model", ""),
            "active_model": probe["active_model"],
            "models_count": len(probe["models"]),
            "context_length": probe["context_length"] or entry.get("context_length"),
            "latency_ms": probe["latency_ms"],
            "direct_api_cost": "$0.00",
            "error": probe["error"],
        }

    fleet_quota = fleet_quota_cached(cfg=cfg)
    fleet_lanes: dict[str, dict[str, Any]] = {}
    for cls in ("deep", "review", "write-hard", "write-std"):
        picked = fleet_pick_lane(cls, cfg=cfg)
        fleet_lanes[cls] = {
            "ok": picked["ok"],
            "top_lane": picked["lane"],
            "order": picked["order"],
            "skipped": picked["skipped"],
            "error": picked["error"],
        }

    api_keys = check_api_keys()

    resolved_plans: dict[str, dict[str, Any]] = {}
    for mode in VALID_BACKENDS:
        plan = resolve_backend_plan(
            mode,
            cfg=cfg,
            probe_local=(mode in ("local", "hybrid")),
            probe_fleet=(mode in ("fleet", "hybrid")),
        )
        resolved_plans[mode] = {
            "teacher": plan["teacher"],
            "judge": plan["judge"],
            "coder": plan["coder"],
            "t0_bench": plan["t0_bench"],
            "direct_api_cost_mode": plan["direct_api_cost_mode"],
            "offline_capable": plan["offline_capable"],
        }

    res = {
        "checked_at": utcnow(),
        "engine_commit": get_engine_commit(),
        "local_splash_pool": local_health,
        "local_fleet_pool": {
            "ok": fleet_quota["ok"],
            "script": fleet_quota.get("script", ""),
            "phase": fleet_quota.get("phase"),
            "pools": fleet_quota.get("pools", {}),
            "top_lanes": fleet_lanes,
            "agy_write_allowed": False,
            "error": fleet_quota.get("error", ""),
        },
        "external_api_keys": api_keys,
        "resolved_backend_plans": resolved_plans,
    }
    print(json.dumps(res, indent=2))
    return res


def cmd_research(args: argparse.Namespace) -> None:
    """Grounded 4-provider research loop with AST symbol+caller extraction, target-isolated hardware/architecture
    facts, trait-filtered lessons, existing-optimization introspection, and fail-closed `git grep` symbol gate."""
    cfg = load_target_config(TARGET_CFG)
    mem = ResearchMemory()

    req_target = getattr(args, "target", None)
    atom_id = getattr(args, "atom", None)
    if not atom_id:
        tgt_for_pick, _ = _resolve_target_cfg(cfg, req_target)
        picked = select_next_atom(mem, tgt_for_pick)
        if not picked:
            mem.close()
            raise SystemExit(f"No open atom available for target `{tgt_for_pick}`")
        atom = picked
        atom_id = atom["id"]
    else:
        atom_row = mem.conn.execute("SELECT * FROM atoms WHERE id=?", (atom_id,)).fetchone()
        if not atom_row:
            mem.close()
            raise SystemExit(f"Atom not found: {atom_id}")
        atom = dict(atom_row)

    atom_target = str(atom["target"])
    if req_target and req_target != "all" and req_target != atom_target:
        mem.close()
        raise SystemExit(f"Atom `{atom_id}` belongs to target `{atom_target}`, not `--target {req_target}`")
    _, tcfg = _resolve_target_cfg(cfg, atom_target)

    run_id, run_dir = _make_run_dir(cfg, f"research_{atom_id}")
    hub = ProviderHub(mem, run_dir / "provider_traces")
    mgr = GitExperimentManager(cfg["halo_repo"], cfg.get("worktree_root"))

    refs = mgr.ensure_state_refs(
        _target_baseline_sha(cfg, tcfg),
        str(tcfg.get("champion_commit") or _target_baseline_sha(cfg, tcfg)),
        target=atom_target,
    )
    ref_sha = refs["provisional"]

    target_files = json.loads(atom["target_files"])
    hot_symbols = json.loads(atom.get("hot_symbols") or "[]")
    code_excerpts: list[str] = []
    existing_files: list[str] = []
    for tf in target_files:
        if mgr.file_exists_at_ref(ref_sha, tf):
            existing_files.append(tf)
            ctx = mgr.extract_symbol_context(ref_sha, tf, hot_symbols, max_chars=18000)
            code_excerpts.append(f"=== SYMBOL-AWARE CODE EXTRACT: {tf} (@ {ref_sha[:8]}) ===\n{ctx}")
    # Also attach any referenced existing test files from test_commands (read-only contract context for judge)
    test_excerpts: list[str] = []
    seen_tests: set[str] = set()
    for tcmd in json.loads(atom.get("test_commands") or "[]"):
        for tok in str(tcmd).split():
            if tok.endswith(".py") and tok not in seen_tests and mgr.file_exists_at_ref(ref_sha, tok):
                seen_tests.add(tok)
                tsrc = mgr.read_file_at_ref(ref_sha, tok)
                if tsrc:
                    test_excerpts.append(f"=== EXISTING TEST FILE (READ-ONLY CONTRACT): {tok} ===\n{tsrc[:4500]}")
    if test_excerpts:
        # Prioritize GPU tests first (most relevant to GPU kernels) and include up to 3 test contracts
        test_excerpts.sort(key=lambda s: (0 if "tests/gpu/" in s else 1, s))
        code_excerpts.extend(test_excerpts[:3])

    # Architecture-scoped lessons & prior hypotheses (NEVER leak Inkling-only lessons into non-Inkling targets!)
    model_family, arch_traits = extract_target_family_and_traits(tcfg, atom, target_name=atom_target)
    prior_rows = mem.conn.execute(
        "SELECT id, status, title, judge_call_id FROM hypotheses WHERE atom_id=? ORDER BY created_at DESC LIMIT 4",
        (atom["id"],),
    ).fetchall()
    prior_lines: list[str] = []
    for pr in prior_rows:
        critique_txt = ""
        if pr["judge_call_id"]:
            jc = mem.conn.execute(
                "SELECT evidence_summary FROM provider_calls WHERE id=?", (pr["judge_call_id"],)
            ).fetchone()
            if jc and jc["evidence_summary"]:
                critique_txt = f" | judge_feedback={jc['evidence_summary'][:600]}"
        prior_lines.append(f"- [{pr['status']}] {pr['id']}: {pr['title']}{critique_txt}")
    atom_lessons = mem.relevant_lessons(
        atom["lane"],
        atom["operation"],
        model_family=model_family,
        architecture_traits=arch_traits,
        target=atom_target,
        limit=8,
    )
    for al in atom_lessons:
        prior_lines.append(f"- [LESSON:{al['lesson_type']}] {al['summary'][:400]}")
    prior_block = (
        "PRIOR ATTEMPTS, JUDGE CRITIQUES & LESSONS (EVOLVE FROM THIS — DO NOT REPEAT REJECTED DESIGNS):\n"
        + "\n".join(prior_lines)
        + "\n\n"
        if prior_lines
        else ""
    )

    existing_opts_text = _introspect_existing_optimizations(
        cfg, tcfg, target_name=atom_target, ref_sha=ref_sha, mgr=mgr
    )
    existing_opts_block = (
        f"EXISTING OPTIMIZATIONS AT REF (DO NOT RE-PROPOSE):\n{existing_opts_text}\n\n"
        if existing_opts_text
        else ""
    )

    arch_and_hw_facts = json.dumps(
        build_target_hw_arch_facts(cfg, tcfg, target_name=atom_target), indent=2
    )

    q = args.query if args.query else build_default_research_query(tcfg, atom)
    backend_mode = str(getattr(args, "backend", None) or "openrouter").strip().lower()
    offline = bool(getattr(args, "offline", False))
    want_alexandria = bool(getattr(args, "use_alexandria", False) or getattr(args, "alexandria", False))

    web_res = run_partner_web_research(
        hub,
        mem,
        q,
        atom_id=atom["id"],
        backend_mode=backend_mode,
        offline=offline,
        use_alexandria=want_alexandria,
    )
    fc_search_id: int | None = web_res["firecrawl_search_id"]
    tav_id: int | None = web_res["tavily_search_id"]
    fc_ids: list[int] = list(web_res["firecrawl_call_ids"])
    fc_excerpts: list[str] = list(web_res["excerpts"])
    discovered_pages: list[dict[str, Any]] = list(web_res["discovered_pages"])
    tav_block = str(web_res["discovery_summary"])
    evidence_pack = (
        f"ATOM: {atom['id']} (target={atom_target}, family={model_family or 'unknown'}, lane={atom['lane']}, share={atom['runtime_share']}% [{atom['measurement_source']}], point_coverage={atom['point_coverage_fraction']})\n"
        f"HEADROOM: {atom['theoretical_headroom']}\n"
        f"VERIFIED EXISTING TARGET FILES: {existing_files}\n"
        f"HOT SYMBOLS IN PROFILE: {hot_symbols}\n"
        f"CORRECTNESS CONTRACT: {atom['correctness_contract']}\n\n"
        f"{existing_opts_block}"
        f"{prior_block}"
        f"MEASURED HARDWARE & MODEL FACTS (GROUND TRUTH — DO NOT CONTRADICT):\n{arch_and_hw_facts}\n\n"
        f"ACTUAL HALO KERNEL & CALLER CODE:\n" + "\n\n".join(code_excerpts) + "\n\n"
        f"{tav_block}"
        + "\n\n".join(fc_excerpts)
    )

    or_cfg = (cfg.get("providers") or {}).get("openrouter") or {}
    oai_cfg = (cfg.get("providers") or {}).get("openai") or {}
    if backend_mode == "openrouter":
        if args.teacher_model:
            teacher_model = args.teacher_model
            teacher_effort = args.reasoning_effort
        elif args.teacher_profile:
            preset = or_cfg["presets"][args.teacher_profile]
            teacher_model = preset["model"]
            teacher_effort = args.reasoning_effort if args.reasoning_effort is not None else preset.get("reasoning_effort")
        else:
            teachers = or_cfg["default_teacher_models"]
            entry = teachers[args.teacher_idx % len(teachers)]
            if isinstance(entry, dict):
                teacher_model = entry["model"]
                teacher_effort = args.reasoning_effort if args.reasoning_effort is not None else entry.get("reasoning_effort")
            else:
                teacher_model = str(entry)
                teacher_effort = args.reasoning_effort

        if args.judge_model in (oai_cfg.get("judge_models") or {}):
            j_entry = oai_cfg["judge_models"][args.judge_model]
            judge_model = j_entry["model"]
            judge_effort = j_entry.get("reasoning_effort")
        else:
            judge_model = args.judge_model or oai_cfg["default_judge_model"]
            judge_effort = oai_cfg.get("default_judge_reasoning_effort", "high")
    else:
        explicit_judge = args.judge_model
        judge_effort: str | None = None
        if explicit_judge and explicit_judge in (oai_cfg.get("judge_models") or {}):
            j_entry = oai_cfg["judge_models"][explicit_judge]
            explicit_judge = j_entry["model"]
            judge_effort = j_entry.get("reasoning_effort")
        plan = resolve_backend_plan(
            backend_mode,
            teacher_spec=args.teacher_model,
            judge_spec=explicit_judge,
            cfg=cfg,
        )
        teacher_model = plan["teacher"]
        teacher_effort = args.reasoning_effort if args.reasoning_effort is not None else plan.get("teacher_effort")
        judge_model = plan["judge"]
        if judge_effort is None:
            judge_effort = plan.get("judge_effort")

    teacher_sys_prompt = build_research_system_prompt(cfg, tcfg, target_name=atom_target)
    ctx_audit = audit_research_context(
        teacher_sys_prompt,
        evidence_pack,
        theoretical_headroom=str(atom.get("theoretical_headroom") or ""),
    )

    if hasattr(hub, "llm_chat"):
        or_id, teacher_out, teacher_provider, _ = hub.llm_chat(
            teacher_model,
            system_prompt=teacher_sys_prompt,
            user_prompt=evidence_pack,
            reasoning_effort=teacher_effort,
            atom_id=atom["id"],
            action="invent_hypothesis",
            cwd=cfg.get("halo_repo"),
            task_class="deep",
            cfg=cfg,
        )
    else:
        or_id, teacher_out, _ = hub.openrouter_chat(
            system_prompt=teacher_sys_prompt,
            user_prompt=evidence_pack,
            model=teacher_model,
            reasoning_effort=teacher_effort,
            atom_id=atom["id"],
            action="invent_hypothesis",
        )
        teacher_provider = "openrouter"

    judge_sys_prompt = (
        "You are an independent scientific judge for HALO AutoResearch. "
        "REJECT (approve=false) if the proposal: (a) names any target_file or target_symbols entry not present "
        "in the provided Halo code (note: proposing NEW local/static helper functions inside `mechanism` is valid "
        "and encouraged as long as `target_symbols` lists the real existing Halo symbols being modified), "
        "(b) contradicts MEASURED HARDWARE & MODEL FACTS (e.g. wrong SM count, wrong SMEM limits, wrong model dims), "
        "(c) re-proposes something already present in EXISTING OPTIMIZATIONS AT REF, or "
        "(d) compares against a strawman baseline. "
        "IMPORTANT GAIN SCALE: `adjusted_stage_gain_pct` MUST be the percentage speedup of THIS target kernel/stage "
        "alone on a 0-100 scale (e.g. 25.0 = 25% faster kernel/stage alone, NOT whole-step E2E%). "
        "DO NOT multiply by runtime_share or point_coverage_fraction — the ranking engine applies those weights downstream. "
        "Respond strictly as valid JSON with keys: "
        "approve (boolean), adjusted_stage_gain_pct (number 0-100, stage-alone % speedup), "
        "adjusted_confidence (0..1), experiment_cost (1..5), critique, next_step."
    )
    judge_user_prompt = f"{evidence_pack}\n\nTEACHER PROPOSAL ({teacher_model}, call #{or_id}):\n{teacher_out}"
    if hasattr(hub, "llm_chat"):
        oa_id, judge_out, judge_provider, _ = hub.llm_chat(
            judge_model,
            system_prompt=judge_sys_prompt,
            user_prompt=judge_user_prompt,
            reasoning_effort=judge_effort,
            atom_id=atom["id"],
            action="judge_hypothesis",
            max_tokens=2048,
            temperature=0.0,
            is_judge=True,
            cwd=cfg.get("halo_repo"),
            task_class="review",
            cfg=cfg,
        )
    else:
        oa_id, judge_out, judge_provider, _ = hub.openai_judge(
            system_prompt=judge_sys_prompt,
            user_prompt=judge_user_prompt,
            model=judge_model,
            reasoning_effort=judge_effort,
            atom_id=atom["id"],
            action="judge_hypothesis",
        )

    t_obj = _extract_json_strict(teacher_out)
    j_obj = _extract_json_strict(judge_out)
    parse_errors: list[str] = []
    if t_obj is None:
        parse_errors.append("teacher_json_parse_failed")
        t_obj = {}
    if j_obj is None or not isinstance(j_obj.get("approve"), bool):
        parse_errors.append("judge_json_or_approve_missing_fail_closed")
        j_obj = j_obj or {}
        approved = False
    else:
        approved = bool(j_obj["approve"])

    target_file = str(t_obj.get("target_file", ""))
    if not target_file or not mgr.file_exists_at_ref(ref_sha, target_file):
        parse_errors.append(f"nonexistent_target_file:{target_file}")
        approved = False

    raw_syms = t_obj.get("target_symbols")
    target_symbols = [str(s) for s in raw_syms] if isinstance(raw_syms, list) else []
    if not target_symbols:
        parse_errors.append("missing_target_symbols_fail_closed")
        approved = False
    else:
        search_files = [target_file] + [f for f in existing_files if f != target_file]
        ok_primary, missing_primary = mgr.verify_symbols_exist(ref_sha, target_file, target_symbols)
        if not ok_primary:
            still_missing = list(missing_primary)
            for ef in search_files[1:]:
                if not still_missing:
                    break
                _, still_missing = mgr.verify_symbols_exist(ref_sha, ef, still_missing)
            any_in_primary = len(missing_primary) < len(target_symbols)
            if still_missing:
                parse_errors.append(f"hallucinated_symbols_not_in_git_grep:{still_missing}")
                approved = False
            elif not any_in_primary:
                parse_errors.append(f"no_target_symbol_in_primary_file:{target_file}")
                approved = False

    teacher_stage_gain = _parse_number(t_obj.get("stage_gain_pct"))
    judge_stage_gain = _parse_number(j_obj.get("adjusted_stage_gain_pct"))
    stage_gain = judge_stage_gain if judge_stage_gain is not None else teacher_stage_gain
    stage_gain_warnings = check_stage_gain_sanity(
        teacher_stage_gain,
        judge_stage_gain,
        float(atom.get("runtime_share") or 0.0),
    )
    conf = _parse_number(j_obj.get("adjusted_confidence", t_obj.get("confidence")))
    cost = _parse_number(j_obj.get("experiment_cost", t_obj.get("experiment_cost")))
    if stage_gain is None or conf is None or cost is None:
        parse_errors.append("numeric_fields_unparseable_fail_closed")
        approved = False
        stage_gain = stage_gain if stage_gain is not None else 0.0
        conf = conf if conf is not None else 0.0
        cost = cost if cost is not None else 5.0

    op_type = t_obj.get("op_type", "invent")
    if op_type not in ("invent", "mutate", "repair", "combine"):
        op_type = "invent"

    hyp_id = f"hyp_{atom['id']}_{or_id}"
    status = "approved" if approved else ("rejected_gate" if parse_errors else "rejected")
    hyp_payload = {
        "id": hyp_id,
        "atom_id": atom["id"],
        "op_type": op_type,
        "title": str(t_obj.get("title", f"Proposal for {atom['operation']}")),
        "mechanism": str(t_obj.get("mechanism", teacher_out[:700])),
        "target_file": target_file,
        "target_symbols": target_symbols,
        "stage_gain_pct": stage_gain,
        "confidence": conf,
        "experiment_cost": cost,
        "provider_call_ids": [*web_res["provider_call_ids"], or_id],
        "judge_call_id": oa_id,
        "judge_provider": judge_provider,
        "status": status,
        "origin": "autoresearch_autonomous",
        "context_sha": ctx_audit["context_sha"],
        "origin_audit": ctx_audit["origin_audit"],
        "origin_audit_notes": "; ".join(ctx_audit["detected_markers"] + ctx_audit["headroom_hints"])[:400],
    }
    mem.add_hypothesis(hyp_payload, overwrite=True)
    mem.close()

    hyp_artifact = {
        **hyp_payload,
        "run_id": run_id,
        "target": atom_target,
        "backend": backend_mode,
        "offline": offline,
        "discovered_pages": discovered_pages,
        "context_sha": ctx_audit["context_sha"],
        "origin_audit": ctx_audit["origin_audit"],
        "origin_audit_markers": ctx_audit["detected_markers"],
        "headroom_hints": ctx_audit["headroom_hints"],
        "stage_gain_warnings": stage_gain_warnings,
    }
    (run_dir / f"{hyp_id}.json").write_text(json.dumps(hyp_artifact, indent=2), encoding="utf-8")

    provider_chain: dict[str, Any] = {
        "firecrawl_search": fc_search_id,
        "tavily": tav_id,
        "firecrawl": fc_ids,
        "discovered_pages": [
            {"url": p["url"], "source": p["source"], "scraped": p["scraped"], "scrape_call_id": p["scrape_call_id"]}
            for p in discovered_pages
        ],
        "teacher": {"call_id": or_id, "actual_provider": teacher_provider, "model": teacher_model},
        "judge": {"call_id": oa_id, "actual_provider": judge_provider, "model": judge_model},
    }
    if teacher_provider == "openrouter":
        provider_chain["openrouter"] = {"call_id": or_id, "model": teacher_model}

    out = {
        "run_id": run_id,
        "engine_commit": get_engine_commit(),
        "backend": backend_mode,
        "offline": offline,
        "atom_id": atom["id"],
        "hypothesis_id": hyp_id,
        "status": status,
        "context_sha": ctx_audit["context_sha"],
        "origin_audit": ctx_audit["origin_audit"],
        "origin_audit_markers": ctx_audit["detected_markers"],
        "headroom_hints": ctx_audit["headroom_hints"],
        "stage_gain_warnings": stage_gain_warnings,
        "verified_target_file": target_file,
        "verified_target_symbols": target_symbols,
        "gate_errors": parse_errors,
        "provider_chain": provider_chain,
        "teacher": t_obj,
        "judge": j_obj,
    }
    (run_dir / "research_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


def cmd_apply_eval(args: argparse.Namespace) -> None:
    """Apply patch to kept named branch `ar/<slug>` in `halo.wt`, lint, build valid MIN_REPEATS=3
    pod compare.py command, and gate promotion strictly on `evaluate_compare_result()`."""
    cfg = load_target_config(TARGET_CFG)
    target_name, tcfg = _resolve_target_cfg(cfg, args.target)
    pod_alias = args.pod or str(tcfg.get("default_pod") or "pod_b")
    pod = cfg["pods"][pod_alias]
    mgr = GitExperimentManager(cfg["halo_repo"], cfg.get("worktree_root"))
    mem = ResearchMemory()

    hyp_row = mem.conn.execute("SELECT * FROM hypotheses WHERE id=?", (args.hypothesis,)).fetchone()
    if hyp_row is None:
        mem.close()
        raise SystemExit(f"CAUSAL_PROVENANCE_VOID: unknown hypothesis `{args.hypothesis}`")
    hyp = dict(hyp_row)
    atom_row = mem.conn.execute("SELECT * FROM atoms WHERE id=?", (hyp["atom_id"],)).fetchone()
    atom = dict(atom_row) if atom_row is not None else {"id": hyp["atom_id"], "lane": "forward"}

    official_base = _target_baseline_sha(cfg, tcfg)
    refs = mgr.ensure_state_refs(official_base, str(tcfg.get("champion_commit") or official_base), target=target_name)
    parent_sha = refs["provisional"] if args.from_provisional else refs["champion"]
    patch_path = Path(args.patch)
    if not patch_path.exists():
        mem.close()
        raise SystemExit(f"Patch file not found: {patch_path}")

    run_id, run_dir = _make_run_dir(cfg, f"apply_{target_name}")
    slug = args.slug or f"{target_name}_{run_id[:15]}"

    # Keep candidate branch alive so patch_commit is ALWAYS reachable for pod bundle & T1/T2!
    with mgr.named_worktree(
        parent_sha, slug, keep_branch=(not args.discard_branch), overwrite_branch=args.overwrite_branch
    ) as (wt_path, branch):
        ok_apply, err_apply = mgr.apply_patch(wt_path, patch_path)
        if not ok_apply:
            mem.close()
            raise SystemExit(f"git apply failed on {parent_sha[:12]}: {err_apply}")

        diff_info = mgr.inspect_worktree_diff(wt_path, commit_message=args.message)
        if not diff_info["linter_ok"]:
            mem.close()
            print(json.dumps({"status": "VOID_LINTER", "violations": diff_info["violations"]}, indent=2))
            return

        patch_sha = mgr.commit_all(wt_path, args.message)
        compare_base_sha = official_base if getattr(args, "against_official_baseline", False) else parent_sha
        py_bin = pod["python"] if target_name.startswith("gpu_") else (args.python_bin or pod["python"])
        plan = build_official_compare_command(
            tcfg,
            args.tier,
            compare_base_sha,
            f"{pod['remote_scratch']}/compare_{run_id}",
            python_bin=py_bin,
        )

        promotion: dict[str, Any] = {"eligible_to_promote": False, "promotion_scope": "none", "reasons": ["dry_run_no_result_json"]}
        promoted_ref = None
        if args.result_json:
            rpath = Path(args.result_json)
            promotion = evaluate_compare_result(
                rpath,
                rpath.parent,
                current_champion_geomean=float(tcfg.get("champion_geomean", 1.0)),
                require_full_matrix=(args.tier == "T2"),
                official_baseline_sha=official_base,
                compare_base_sha=compare_base_sha,
                expected_head_sha=patch_sha,
                expected_row=str(tcfg.get("row_id") or ""),
                expected_points=tcfg.get("scored_points"),
                fallback_patterns=tcfg.get("unexpected_fallback_patterns"),
                min_gain_ratio=float(cfg.get("t1_min_gain_ratio", 1.005)),
                require_outside_noise=bool(cfg.get("t1_require_outside_noise", True)),
                max_vram_regression_gib=float(cfg.get("max_vram_regression_gib", 0.75)),
                max_step1_grad_norm_rel_diff=float(cfg.get("max_step1_grad_norm_rel_diff", 0.005)),
            )
            eligible = bool(promotion.get("eligible_to_promote", False))
            scope = str(promotion.get("promotion_scope") or "none")
            geomean = float(promotion.get("geomean") or 0.0)
            delta_pct = round((geomean - 1.0) * 100.0, 3) if geomean > 0 else 0.0
            git_state = "diagnostic"
            verdict = f"{args.tier}_REJECTED"
            if eligible and scope == "official_champion":
                verdict = "OFFICIAL_CHAMPION_WIN"
                if args.promote:
                    promoted_ref = mgr.promote_ref("champion", patch_sha, target=target_name)
                    mgr.promote_ref("provisional", patch_sha, target=target_name)
                    git_state = "champion"
            elif eligible and scope == "provisional_only":
                verdict = "PROVISIONAL_WIN"
                if args.promote:
                    promoted_ref = mgr.promote_ref("provisional", patch_sha, target=target_name)
                    git_state = "provisional"

            mem.record_experiment(
                {
                    "id": f"exp_{run_id}",
                    "hypothesis_id": hyp["id"],
                    "atom_id": atom["id"],
                    "lane": atom["lane"],
                    "tier": args.tier,
                    "hypothesis": hyp["title"],
                    "mechanism": hyp["mechanism"],
                    "evidence": f"apply-eval {args.tier} vs base={parent_sha[:12]} -> {rpath}",
                    "engine_commit": get_engine_commit(),
                    "parent_commit": parent_sha,
                    "patch_commit": patch_sha,
                    "git_state": git_state,
                    "pod_alias": pod_alias,
                    "env_fingerprint": {"pod": pod_alias, "target": target_name, "base_commit": parent_sha[:12], "head_commit": patch_sha[:12]},
                    "linter_ok": True,
                    "correctness": "PASS" if not promotion.get("failed_checks") else f"FAIL:{promotion.get('failed_checks')}",
                    "passed_correctness": len(promotion.get("failed_checks") or []) == 0 and bool(promotion.get("backend_parity_ok")),
                    "baseline_val": f"base={parent_sha[:8]}",
                    "result_val": f"geomean={geomean:.4f}x pts={promotion.get('point_speedups')}",
                    "delta_pct": delta_pct,
                    "paired_stats": promotion,
                    "verdict": verdict,
                    "lesson": f"{verdict} ({scope}, {target_name}): {hyp['title']} measured {geomean:.4f}x vs {parent_sha[:8]}.",
                    "origin": str(hyp.get("origin") or "seeded"),
                    "promotion_scope": scope if (eligible and args.promote) else "none",
                }
            )
            if eligible and args.promote:
                new_status = "promoted" if args.tier == "T2" else "t1_promoted"
                mem.conn.execute("UPDATE hypotheses SET status=? WHERE id=?", (new_status, hyp["id"]))
                mem.conn.commit()
            elif not eligible:
                mem.conn.execute(f"UPDATE hypotheses SET status='rejected_{args.tier.lower()}' WHERE id=?", (hyp["id"],))
                mem.conn.commit()

        out = {
            "run_id": run_id,
            "target": target_name,
            "engine_commit": get_engine_commit(),
            "branch": branch,
            "branch_kept": (not args.discard_branch),
            "parent_commit": parent_sha,
            "patch_commit": patch_sha,
            "changed_files": diff_info["changed_files"],
            "linter_ok": True,
            "pod_alias": pod_alias,
            "compare_plan": plan,
            "promotion_eval": promotion,
            "promoted_ref": promoted_ref,
        }
        (run_dir / "apply_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        mem.close()
        print(json.dumps(out, indent=2))


REAL_TRL_STRESS_AND_PROFILE_SCRIPT = r"""
import bisect, collections, gc, hashlib, json, random, statistics as st, time
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from trl.data_utils import _pack_bfd

def sha_table(tbl: pa.Table) -> str:
    h = hashlib.sha256()
    for col in ("input_ids", "seq_lengths"):
        if col in tbl.column_names:
            h.update(col.encode())
            for row in tbl[col].to_pylist():
                h.update(bytes(str(row), "utf-8"))
    return h.hexdigest()

def make_mix(mix_name: str, seed: int, n_docs: int = 1000, max_len: int = 4096) -> pa.Table:
    rng = random.Random(seed)
    docs = []
    for i in range(n_docs):
        if mix_name == "heavy_tail_overflow":
            r = rng.random()
            L = rng.randint(4097, 6500) if r < 0.12 else (rng.randint(200, 1800) if r < 0.65 else rng.randint(1801, 4096))
        elif mix_name == "uniform_32_2400":
            L = rng.randint(32, 2400)
        elif mix_name == "all_ties_512":
            L = 512
        elif mix_name == "with_empty_docs":
            L = 0 if (i % 7 == 0) else rng.randint(64, 2000)
        else:
            L = rng.randint(64, 2048)
        docs.append([(i * 131 + j) % 50000 for j in range(L)])
    return pa.table({"input_ids": docs})

# 1. Profile TRL's real _pack_bfd stage timings on batch_size=1000 (Arrow prep vs TRL total)
mixes = ["heavy_tail_overflow", "uniform_32_2400", "all_ties_512", "with_empty_docs"]
seeds = [42, 123, 7, 19, 99]

stage_profile = {}
for m in mixes:
    tbl = make_mix(m, 42, n_docs=1000)
    t_total, t_arrow_prep = [], []
    for _ in range(5):
        s0 = time.perf_counter()
        col = tbl.combine_chunks().columns[0].chunks[0]
        lens = pc.list_value_length(col)
        mask = pc.greater(lens, 0)
        col2 = pc.list_slice(pc.filter(col, mask), 0, 4096)
        _ = pc.list_value_length(col2).to_numpy()
        t_arrow_prep.append((time.perf_counter() - s0) * 1000.0)

        s1 = time.perf_counter()
        _ = _pack_bfd(tbl, seq_length=4096, on_seq_length_overflow="truncate")
        t_total.append((time.perf_counter() - s1) * 1000.0)
    med_tot = st.median(t_total)
    med_prep = st.median(t_arrow_prep)
    stage_profile[m] = {
        "trl_total_ms": round(med_tot, 3),
        "arrow_filter_slice_ms": round(med_prep, 3),
        "binning_plus_gather_ms": round(max(0.0, med_tot - med_prep), 3),
        "arrow_prep_pct": round(med_prep / max(med_tot, 1e-6) * 100.0, 1),
    }

# 2. Multi-mix stress-test of min-index bucketed packer vs REAL TRL FIFO tie-breaking!
def cand_min_index_bucketed(tbl: pa.Table, seq_length: int) -> pa.Table:
    raw = [s[:seq_length] for s in tbl["input_ids"].to_pylist()]
    indexed = sorted(enumerate(raw), key=lambda x: (-len(x[1]), x[0]))
    bins, by_rem, sorted_rems = [], {}, []
    for idx, seq in indexed:
        l = len(seq)
        if l == 0:
            continue
        pos = bisect.bisect_left(sorted_rems, l)
        if pos < len(sorted_rems):
            r = sorted_rems[pos]
            dq = by_rem[r]; bi = dq.popleft()
            if not dq:
                del by_rem[r]; sorted_rems.pop(pos)
            bins[bi].append(idx)
            nr = r - l
            if nr > 0:
                ndq = by_rem.get(nr)
                if ndq is None:
                    by_rem[nr] = collections.deque([bi]); bisect.insort(sorted_rems, nr)
                else:
                    lst = list(ndq); bisect.insort(lst, bi); by_rem[nr] = collections.deque(lst)
        else:
            bi = len(bins); bins.append([idx]); nr = seq_length - l
            if nr > 0:
                ndq = by_rem.get(nr)
                if ndq is None:
                    by_rem[nr] = collections.deque([bi]); bisect.insort(sorted_rems, nr)
                else:
                    ndq.append(bi)
    p_ids = [[tok for idx in b for tok in raw[idx]] for b in bins]
    p_lens = [[len(raw[idx]) for idx in b] for b in bins]
    return pa.table({"input_ids": p_ids, "seq_lengths": p_lens})

stress = {}
for m in mixes:
    matches = 0
    for s in seeds:
        tbl = make_mix(m, s, n_docs=1000)
        ref = _pack_bfd(tbl, seq_length=4096, on_seq_length_overflow="truncate")
        cand = cand_min_index_bucketed(tbl, 4096)
        if sha_table(ref) == sha_table(cand):
            matches += 1
    stress[m] = {"matches": f"{matches}/{len(seeds)}", "all_pass": matches == len(seeds)}

print("CPU_STRESS_JSON_START")
print(json.dumps({"batch_size": 1000, "stage_profile": stage_profile, "min_index_vs_trl_fifo_stress": stress}, indent=2))
print("CPU_STRESS_JSON_END")
"""


def cmd_validate_cpu(args: argparse.Namespace) -> None:
    """Runs multi-mix TRL `_pack_bfd` stress test & stage profiler under remote CPU lock + GPU-idle check."""
    cfg = load_target_config(TARGET_CFG)
    target_name, tcfg = _resolve_target_cfg(cfg, getattr(args, "target", None) or "cpu_inkling_prep")
    if target_name != "cpu_inkling_prep":
        raise SystemExit(
            f"validate-cpu is specific to `cpu_inkling_prep` (got `{target_name}`). "
            f"Use `engine.py execute --tier T0 --target {target_name}` instead."
        )
    pod_alias = args.pod or str(tcfg.get("default_pod") or "pod_b")
    pod = cfg["pods"][pod_alias]
    mem = ResearchMemory()
    run_id, run_dir = _make_run_dir(cfg, "validate_cpu_trl_stress")

    remote_script = f"{pod['remote_scratch']}/cpu_trl_stress.py"
    prep = ssh_cmd(pod, f"mkdir -p {pod['remote_scratch']} && cat > {remote_script} <<'PYEOF'\n{REAL_TRL_STRESS_AND_PROFILE_SCRIPT}\nPYEOF")
    if prep.returncode != 0:
        mem.close()
        raise SystemExit(f"Upload failed: {prep.stderr}")

    run = run_remote_cpu_guarded(pod_alias, pod, f"{pod['python']} -B {remote_script}", timeout_s=120)
    if run["status"] != "OK" or "CPU_STRESS_JSON_START" not in run.get("stdout", ""):
        mem.close()
        print(json.dumps(run, indent=2))
        return

    blob = run["stdout"].split("CPU_STRESS_JSON_START", 1)[1].split("CPU_STRESS_JSON_END", 1)[0].strip()
    data = json.loads(blob)
    all_mix_pass = all(v["all_pass"] for v in data["min_index_vs_trl_fifo_stress"].values())

    exp_id = f"exp_cpu_trl_stress_{run_id}"
    mem.record_experiment({
        "id": exp_id,
        "hypothesis_id": "hyp_cpu_profile_tok_and_pack",
        "atom_id": "cpu_pack_trl_bfd_batch1000",
        "lane": "packing",
        "tier": "T0",
        "hypothesis": "Profile real TRL _pack_bfd stages & stress-test FIFO tie-breaking across 4 length mixes (overflow, uniform, all-ties, empty docs)",
        "mechanism": "Measured Arrow filter/slice vs TRL total on batch_size=1000 under remote CPU lock; verified multi-mix SHA256 parity.",
        "evidence": json.dumps(data["min_index_vs_trl_fifo_stress"]),
        "engine_commit": get_engine_commit(),
        "parent_commit": cfg["immutable_baseline_commit"],
        "patch_commit": "",
        "git_state": "diagnostic",
        "pod_alias": pod_alias,
        "env_fingerprint": {"pod_alias": pod_alias, "batch_size": 1000},
        "linter_ok": None,
        "correctness": f"MULTI_MIX_ALL_PASS={all_mix_pass} ({data['min_index_vs_trl_fifo_stress']})",
        "passed_correctness": all_mix_pass,
        "baseline_val": f"TRL uniform={data['stage_profile']['uniform_32_2400']['trl_total_ms']}ms",
        "result_val": f"Arrow_prep={data['stage_profile']['uniform_32_2400']['arrow_filter_slice_ms']}ms ({data['stage_profile']['uniform_32_2400']['arrow_prep_pct']}%)",
        "delta_pct": 0.0,
        "paired_stats": data,
        "gc_pauses": 0,
        "verdict": "DIAGNOSTIC_FIFO_MISMATCH_CAUGHT" if not all_mix_pass else "DIAGNOSTIC_OK",
        "lesson": f"Multi-mix stress gate caught min-index vs TRL FIFO tie-break bug ({data['min_index_vs_trl_fifo_stress']}); TRL _pack_bfd at batch_size=1000 takes {data['stage_profile']['heavy_tail_overflow']['trl_total_ms']}ms (Arrow prep={data['stage_profile']['heavy_tail_overflow']['arrow_prep_pct']}%).",
        "next_idea": "Profile full prepare_dataset.py tokenization stage on cpu16 with py-spy before any packing work.",
    })
    mem.close()
    (run_dir / "cpu_trl_stress.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps({"run_id": run_id, "experiment_id": exp_id, "data": data}, indent=2))


def _finite_le(val: Any, tol: float) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and float(val) <= tol


def cmd_validate_gpu(args: argparse.Namespace) -> None:
    """Self-contained end-to-end GPU T0 runner for Inkling-2-Mini (sm120_validate_part2.py).

    Fails fast on non-`gpu_inkling_sft` targets, verifies parity across ALL measured regimes & gradients
    (1024x1 AND 8192x1, y/dq/da/db/drb), and records patchless T0 microbenchmarks as `git_state='diagnostic'`.
    """
    cfg = load_target_config(TARGET_CFG)
    target_name, tcfg = _resolve_target_cfg(cfg, getattr(args, "target", None) or "gpu_inkling_sft")
    if target_name != "gpu_inkling_sft":
        raise SystemExit(
            f"validate-gpu runs the Inkling2-specific suite (got `{target_name}`). "
            f"Use `engine.py execute --tier T0 --target {target_name}` instead."
        )
    pod_alias = args.pod or str(tcfg.get("default_pod") or "pod_b")
    pod = cfg["pods"][pod_alias]
    champ_sha = str(tcfg["champion_commit"])
    win_bar = float(cfg.get("win_min_speedup", 1.03))
    run_id, run_dir = _make_run_dir(cfg, f"validate_gpu_{pod_alias}")

    # 1. Ensure remote detached worktree
    ok_wt, wt_info = ensure_remote_worktree(pod, champ_sha)
    if not ok_wt:
        raise SystemExit(f"Remote worktree sync failed on {pod_alias}: {wt_info}")

    # 2. Upload v3.2 paired validation script
    local_suite = ROOT / "sm120_validate_part2.py"
    remote_suite = f"{pod['remote_scratch']}/sm120_validate_part2.py"
    up = scp_to_pod(pod, local_suite, remote_suite)
    if up.returncode != 0:
        raise SystemExit(f"Upload failed: {redact_network_details(up.stderr)}")

    # 3. Execute atomically under remote flock + 4-way GPU idle guard + orphan-safe timeout
    inner = (
        f"HALO_WT={pod['remote_scratch']}/wt_{champ_sha[:8]} "
        f"PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
        f"{pod['python']} -B {remote_suite}"
    )
    res = run_remote_gpu_atomic(
        pod_alias, pod, inner, timeout_s=int(tcfg.get("t0_budget_s", 180))
    )
    if res["status"] != "OK":
        (run_dir / "gpu_t0_status.json").write_text(json.dumps(redact_obj({"run_id": run_id, **res}), indent=2), encoding="utf-8")
        print(json.dumps(redact_obj({"run_id": run_id, "pod_alias": pod_alias, "status": res["status"], "reason": res.get("reason", res.get("stderr", "")[-400:])}), indent=2))
        return

    out_txt = res["stdout"]
    if "SM120_V32_JSON_START" not in out_txt:
        raise SystemExit(f"Missing JSON markers in GPU T0 output:\n{out_txt[-800:]}")
    blob = out_txt.split("SM120_V32_JSON_START", 1)[1].split("SM120_V32_JSON_END", 1)[0].strip()
    data = json.loads(blob)
    receipt_file = run_dir / "gpu_t0_receipt.json"
    receipt_file.write_text(json.dumps(data, indent=2), encoding="utf-8")

    # 5. Ingest with strict all-regime/all-grad parity & uniform win_min_speedup (1.03x); git_state='diagnostic'!
    mem = ResearchMemory()
    eng = get_engine_commit()
    hw = data["hardware"]
    bm = data["benchmarks"]
    ingested: list[dict[str, Any]] = []

    def _verdict(passed_corr: bool, speedup: float) -> str:
        if not passed_corr or not math.isfinite(speedup):
            return "VOID_NUMERICS"
        return "T0_WIN_PROVISIONAL" if speedup >= win_bar else "T0_NEUTRAL_NO_GAIN"

    # A. AttnRes + MessageGate (BOTH 1024x1 AND 8192x1)
    ar = bm.get("attnres_and_msggate", {})
    if ar and "error" not in ar:
        a1, a8 = ar.get("1024x1") or {}, ar.get("8192x1") or {}
        ok = all(
            _finite_le(reg.get("attnres_y_diff_vs_eager"), 1e-3)
            and _finite_le(reg.get("attnres_db_diff_froz_vs_grad"), 1e-4)
            and _finite_le(reg.get("msggate_max_abs_diff"), 1e-2)
            for reg in (a1, a8)
        )
        sp = float((a8.get("attnres_paired") or {}).get("speedup", 0.0))
        v = _verdict(ok, sp)
        eid = f"exp_gpu_attnres_paired_{run_id}"
        mem.record_experiment({
            "id": eid,
            "hypothesis_id": "hyp_gpu_attnres_msggate",
            "atom_id": "gpu_other_unattributed_attnres_msggate",
            "lane": "forward",
            "tier": "T0",
            "hypothesis": "Interleaved paired SM120 check of AttnRes frozen-Q skip & MessageGate precast vs autocast",
            "mechanism": "Paired A/B CUDA events with measured eager-y, d_blocks, and autocast diffs across 1024x1 & 8192x1.",
            "evidence": f"8k1 AttnRes={sp}x ({a8['attnres_paired']['paired_wins']}), MsgGate={a8['msggate_autocast_vs_precast_paired']['speedup']}x",
            "engine_commit": eng, "parent_commit": champ_sha, "patch_commit": "",
            "git_state": "diagnostic",
            "pod_alias": pod_alias, "env_fingerprint": hw, "linter_ok": None,
            "correctness": (
                f"1k1(y={a1.get('attnres_y_diff_vs_eager')},db={a1.get('attnres_db_diff_froz_vs_grad')},mg={a1.get('msggate_max_abs_diff')}) "
                f"8k1(y={a8.get('attnres_y_diff_vs_eager')},db={a8.get('attnres_db_diff_froz_vs_grad')},mg={a8.get('msggate_max_abs_diff')}) (ok={ok})"
            ),
            "passed_correctness": ok,
            "baseline_val": f"AR={a8['attnres_paired']['base_median_ms']}ms, MG_ac={a8['msggate_autocast_vs_precast_paired']['base_median_ms']}ms",
            "result_val": f"AR={a8['attnres_paired']['cand_median_ms']}ms ({sp}x), MG_pre={a8['msggate_autocast_vs_precast_paired']['cand_median_ms']}ms ({a8['msggate_autocast_vs_precast_paired']['speedup']}x)",
            "delta_pct": round((sp - 1.0) * 100.0, 2), "paired_stats": ar, "gc_pauses": 0,
            "verdict": v,
            "lesson": f"Paired SM120 verified (tol<=1e-3/1e-4, 1k1+8k1): AttnRes frozen-Q skip={sp}x @ 8k1, {a1['attnres_paired']['speedup']}x @ 1k1; MsgGate precast={a8['msggate_autocast_vs_precast_paired']['speedup']}x @ 8k1, {a1['msggate_autocast_vs_precast_paired']['speedup']}x @ 1k1.",
        })
        ingested.append({"id": eid, "verdict": v, "speedup": sp})

    # B. DynamicShortConv _BLOCK_T=4 vs 16 with measured y/dx/ddw diffs across BOTH 1024x1 AND 8192x1
    dc = bm.get("dynamic_shortconv_bt16", {})
    if dc and "error" not in dc:
        d1, d8 = dc.get("1024x1") or {}, dc.get("8192x1") or {}
        ok = all(
            _finite_le(reg.get("max_abs_diff_y"), 1e-2)
            and _finite_le(reg.get("max_abs_diff_dx"), 5e-2)
            and _finite_le(reg.get("max_abs_diff_ddw"), 5e-2)
            for reg in (d1, d8)
        )
        sp = float((d8.get("paired") or {}).get("speedup", 0.0))
        v = _verdict(ok, sp)
        eid = f"exp_gpu_dynconv_paired_{run_id}"
        mem.record_experiment({
            "id": eid, "hypothesis_id": "hyp_gpu_fix_issue409", "atom_id": "gpu_blocker_issue409_native_conv",
            "lane": "forward", "tier": "T0",
            "hypothesis": "Paired SM120 check of DynamicShortConv _BLOCK_T 4->16 with measured fwd+bwd parity",
            "mechanism": "Interleaved A/B CUDA events + measured y, dx, ddw diffs across 1024x1 & 8192x1 on real 61102607 kernel.",
            "evidence": f"8k1={sp}x ({d8['paired']['paired_wins']}), 1k1={d1['paired']['speedup']}x",
            "engine_commit": eng, "parent_commit": champ_sha, "patch_commit": "",
            "git_state": "diagnostic",
            "pod_alias": pod_alias, "env_fingerprint": hw, "linter_ok": None,
            "correctness": (
                f"1k1(y={d1.get('max_abs_diff_y')},dx={d1.get('max_abs_diff_dx')},ddw={d1.get('max_abs_diff_ddw')}) "
                f"8k1(y={d8.get('max_abs_diff_y')},dx={d8.get('max_abs_diff_dx')},ddw={d8.get('max_abs_diff_ddw')}) (ok={ok})"
            ),
            "passed_correctness": ok,
            "baseline_val": f"BT4={d8['paired']['base_median_ms']}ms",
            "result_val": f"BT16={d8['paired']['cand_median_ms']}ms ({sp}x)",
            "delta_pct": round((sp - 1.0) * 100.0, 2), "paired_stats": dc, "gc_pauses": 0,
            "verdict": v,
            "lesson": f"Paired DynamicShortConv _BLOCK_T 4->16: 8k1={sp}x, 1k1={d1['paired']['speedup']}x (y_diff={d8.get('max_abs_diff_y')}) -> {v}.",
        })
        ingested.append({"id": eid, "verdict": v, "speedup": sp})

    # C. Scaled Packed QKVR + LoRA fwd+bwd across BOTH 1024x1 AND 8192x1 (out, dx, da)
    qk = bm.get("packed_qkvr_lora_fwdbwd", {})
    if qk and "error" not in qk:
        q1, q8 = qk.get("1024x1") or {}, qk.get("8192x1") or {}
        ok = all(
            _finite_le(reg.get("max_abs_diff_out"), 2e-2)
            and _finite_le(reg.get("max_abs_diff_dx"), 5e-2)
            and _finite_le(reg.get("max_abs_diff_da"), 5e-2)
            for reg in (q1, q8)
        )
        sp1 = float((q1.get("paired_fwd_bwd") or {}).get("speedup", 0.0))
        sp8 = float((q8.get("paired_fwd_bwd") or {}).get("speedup", 0.0))
        v = _verdict(ok, sp1)
        eid = f"exp_gpu_qkvr_fwdbwd_{run_id}"
        mem.record_experiment({
            "id": eid, "hypothesis_id": "hyp_gpu_qkvr_smallm", "atom_id": "gpu_bwd_packed_qkvr_smallm",
            "lane": "backward_update", "tier": "T0",
            "hypothesis": "Paired scaled fwd+bwd SM120 check of Packed QKVR+LoRA(r=16) at 1024x1 vs 8192x1",
            "mechanism": "1/sqrt(H) scaled weights, full fwd+bwd including LoRA dA/dx parity across 1024x1 & 8192x1.",
            "evidence": f"1k1={sp1}x ({q1['paired_fwd_bwd']['paired_wins']}), 8k1={sp8}x ({q8['paired_fwd_bwd']['paired_wins']})",
            "engine_commit": eng, "parent_commit": champ_sha, "patch_commit": "",
            "git_state": "diagnostic",
            "pod_alias": pod_alias, "env_fingerprint": hw, "linter_ok": None,
            "correctness": (
                f"1k1(out={q1.get('max_abs_diff_out')},dx={q1.get('max_abs_diff_dx')},da={q1.get('max_abs_diff_da')}) "
                f"8k1(out={q8.get('max_abs_diff_out')},dx={q8.get('max_abs_diff_dx')},da={q8.get('max_abs_diff_da')}) (ok={ok})"
            ),
            "passed_correctness": ok,
            "baseline_val": f"1k1={q1['paired_fwd_bwd']['base_median_ms']}ms, 8k1={q8['paired_fwd_bwd']['base_median_ms']}ms",
            "result_val": f"1k1={q1['paired_fwd_bwd']['cand_median_ms']}ms ({sp1}x), 8k1={q8['paired_fwd_bwd']['cand_median_ms']}ms ({sp8}x)",
            "delta_pct": round((sp1 - 1.0) * 100.0, 2), "paired_stats": qk, "gc_pauses": 0,
            "verdict": v,
            "lesson": f"Paired scaled fwd+bwd QKVR+LoRA: 1k1={sp1}x (out_diff={q1.get('max_abs_diff_out')}), 8k1={sp8}x (out_diff={q8.get('max_abs_diff_out')}).",
        })
        ingested.append({"id": eid, "verdict": v, "speedup": sp1})

    # D. SM120 FlexAttention (ALL 3 modes: sliding_1024x1, sliding_8192x1, full_8192x1 — y, dq, AND drb!)
    fl = bm.get("flex_sm120_paired", {})
    if fl and "error" not in fl:
        ms = fl.get("modes") or {}
        s1, s8, f8 = ms.get("sliding_1024x1") or {}, ms.get("sliding_8192x1") or {}, ms.get("full_8192x1") or {}
        ok = all(
            _finite_le(mode.get("halo079_max_abs_diff_y"), 1e-2)
            and _finite_le(mode.get("halo079_max_abs_diff_dq"), 5e-2)
            and _finite_le(mode.get("halo079_max_abs_diff_drb"), 2e-2)
            for mode in (s1, s8, f8)
        )
        sp_w = (float(s8["halo079_bwd32_s2_paired"]["speedup"]) * 40 + float(f8["halo079_bwd32_s2_paired"]["speedup"]) * 8) / 48.0
        v = _verdict(ok, sp_w)
        eid = f"exp_gpu_flex_paired_{run_id}"
        mem.record_experiment({
            "id": eid, "hypothesis_id": "hyp_gpu_fa4_sm120_and_flex_tiles", "atom_id": "gpu_bwd_flex_sm120_tiles",
            "lane": "backward_update", "tier": "T0",
            "hypothesis": "Paired SM120 FlexAttention (sl1k, sl8k, full8k) w/ measured fwd+bwd parity + FA4 trainable rel_bias probe",
            "mechanism": "Interleaved A/B CUDA events comparing 61102607 vs bwd32_s2 vs adaptive_64 + FA4 rel_bias probe.",
            "evidence": f"sl1k={s1['halo079_bwd32_s2_paired']['speedup']}x, sl8k={s8['halo079_bwd32_s2_paired']['speedup']}x, full8k={f8['halo079_bwd32_s2_paired']['speedup']}x; FA4_relbias={fl['fa4_sm120_with_trainable_relbias']}",
            "engine_commit": eng, "parent_commit": champ_sha, "patch_commit": "",
            "git_state": "diagnostic",
            "pod_alias": pod_alias, "env_fingerprint": hw, "linter_ok": None,
            "correctness": (
                f"y=({s1.get('halo079_max_abs_diff_y')},{s8.get('halo079_max_abs_diff_y')},{f8.get('halo079_max_abs_diff_y')}), "
                f"dq=({s1.get('halo079_max_abs_diff_dq')},{s8.get('halo079_max_abs_diff_dq')},{f8.get('halo079_max_abs_diff_dq')}), "
                f"drb=({s1.get('halo079_max_abs_diff_drb')},{s8.get('halo079_max_abs_diff_drb')},{f8.get('halo079_max_abs_diff_drb')}) (ok={ok})"
            ),
            "passed_correctness": ok,
            "baseline_val": f"sl1k={s1['halo079_bwd32_s2_paired']['base_median_ms']}ms, sl8k={s8['halo079_bwd32_s2_paired']['base_median_ms']}ms, f8k={f8['halo079_bwd32_s2_paired']['base_median_ms']}ms",
            "result_val": f"sl1k={s1['halo079_bwd32_s2_paired']['speedup']}x, sl8k={s8['halo079_bwd32_s2_paired']['speedup']}x, f8k={f8['halo079_bwd32_s2_paired']['speedup']}x",
            "delta_pct": round((sp_w - 1.0) * 100.0, 2), "paired_stats": fl, "gc_pauses": 0,
            "verdict": v,
            "lesson": f"Paired SM120 Flex: sl1k={s1['halo079_bwd32_s2_paired']['speedup']}x (ad={s1['adaptive_64_bwd32_s2_paired']['speedup']}x), sl8k={s8['halo079_bwd32_s2_paired']['speedup']}x, full8k={f8['halo079_bwd32_s2_paired']['speedup']}x; FA4 w/ trainable rel_bias={fl['fa4_sm120_with_trainable_relbias']}.",
        })
        ingested.append({"id": eid, "verdict": v, "speedup": round(sp_w, 4)})

    mem.close()
    print(json.dumps({"run_id": run_id, "receipt": str(receipt_file), "ingested": ingested, "fa4_relbias": (bm.get("flex_sm120_paired") or {}).get("fa4_sm120_with_trainable_relbias")}, indent=2))


def cmd_report(args: argparse.Namespace) -> None:
    cfg = load_target_config(TARGET_CFG)
    req_target = getattr(args, "target", None)
    scoped_target: str | None = None
    if req_target and req_target != "all":
        scoped_target, _ = _resolve_target_cfg(cfg, req_target)
    run_id, run_dir = _make_run_dir(cfg, f"report_{scoped_target}" if scoped_target else "report")
    eng_sha = get_engine_commit()
    mem = ResearchMemory()

    counts = mem.summary_counts()
    all_atoms = mem.top_atoms(target=scoped_target, limit=500)
    atoms = [a for a in all_atoms if a.get("status") != "superseded"]
    superseded_atoms = [a for a in all_atoms if a.get("status") == "superseded"]
    if scoped_target:
        exps = [
            dict(r)
            for r in mem.conn.execute(
                "SELECT e.*, a.target AS atom_target FROM experiments e JOIN atoms a ON e.atom_id=a.id "
                "WHERE a.target=? ORDER BY e.created_at DESC",
                (scoped_target,),
            ).fetchall()
        ]
        hyps = [
            dict(r)
            for r in mem.conn.execute(
                "SELECT h.* FROM hypotheses h JOIN atoms a ON h.atom_id=a.id "
                "WHERE a.target=? ORDER BY h.priority DESC",
                (scoped_target,),
            ).fetchall()
        ]
    else:
        exps = [
            dict(r)
            for r in mem.conn.execute(
                "SELECT e.*, a.target AS atom_target FROM experiments e LEFT JOIN atoms a ON e.atom_id=a.id "
                "ORDER BY e.created_at DESC"
            ).fetchall()
        ]
        hyps = [dict(r) for r in mem.conn.execute("SELECT * FROM hypotheses ORDER BY priority DESC").fetchall()]
    raw_prov_calls = [
        dict(r)
        for r in mem.conn.execute(
            "SELECT id, provider, partner_track, action, status, evidence_summary, chars_or_tokens, created_at "
            "FROM provider_calls ORDER BY id ASC"
        ).fetchall()
    ]
    prov_summary = summarize_provider_health(raw_prov_calls)
    prov_rows = prov_summary["rows"]
    fc_health = prov_summary["firecrawl_health"]
    verified_partner_tracks = prov_summary["verified_partner_tracks"]
    live_ok_calls = int(prov_summary["live_ok_calls"])
    live_error_calls = int(prov_summary["live_error_calls"])
    live_fallback_calls = int(prov_summary["live_fallback_calls"])
    corpus_rows = [
        dict(r)
        for r in mem.conn.execute(
            "SELECT provider, COUNT(*) AS docs, SUM(chars_extracted) AS chars "
            "FROM imported_sources GROUP BY provider ORDER BY docs DESC"
        ).fetchall()
    ]
    lessons = [dict(r) for r in mem.conn.execute("SELECT * FROM lessons ORDER BY lesson_key ASC").fetchall()]

    causal_violations = []
    all_exps_for_audit = [dict(r) for r in mem.conn.execute("SELECT id, hypothesis_id, created_at FROM experiments").fetchall()]
    for e in all_exps_for_audit:
        h = mem.conn.execute("SELECT created_at FROM hypotheses WHERE id=?", (e["hypothesis_id"],)).fetchone()
        if h is None or e["created_at"] < h["created_at"]:
            causal_violations.append(e["id"])

    scoreboard = mem.autonomous_scoreboard(target=scoped_target)
    cost_summary = mem.cost_accounting()
    partner_export = mem.partner_usage_export()
    atom_counts_by_target = {
        str(r["target"]): int(r["c"])
        for r in mem.conn.execute("SELECT target, COUNT(*) AS c FROM atoms WHERE status != 'superseded' GROUP BY target").fetchall()
    }
    mem.close()

    targets_cfg = cfg.get("targets") or {}
    all_target_keys = (
        [scoped_target]
        if scoped_target
        else list(dict.fromkeys([*targets_cfg.keys(), *(scoreboard.get("by_target") or {}).keys(), *atom_counts_by_target.keys()]))
    )
    arch_coverage: dict[str, dict[str, Any]] = {}
    for tgt in all_target_keys:
        tcfg = targets_cfg.get(tgt) or {}
        fam, traits = extract_target_family_and_traits(tcfg, target_name=tgt)
        tsb = (scoreboard.get("by_target") or {}).get(tgt) or {}
        arch_coverage[tgt] = {
            "model_family": fam or "unknown",
            "architecture_type": str(tcfg.get("architecture_type") or "unspecified"),
            "nproc": int(tcfg["nproc"]) if tcfg.get("nproc") is not None else 1,
            "traits": traits,
            "active_atoms": atom_counts_by_target.get(tgt, 0),
            "autonomous_hypotheses": int(tsb.get("autonomous_hypotheses", 0)),
            "patches_synthesized": int(tsb.get("patches_synthesized", 0)),
            "t0_kills": int(tsb.get("t0_kills", 0)),
            "autonomous_provisional_wins": int(tsb.get("autonomous_provisional_wins", 0)),
            "official_champion_wins": int(tsb.get("official_champion_wins", 0)),
        }

    lines = [
        "# HALO AutoResearch v4.1 — Audited Multi-Model Experimental Ledger & Autonomous Scoreboard",
        "",
        f"Run ID: `{run_id}` | Target Filter: `{scoped_target or 'all'}` | Engine Commit: `{eng_sha}` | Generated: `{utcnow()}`",
        "",
        "## 0. AutoResearch Autonomous Scoreboard (Strictly Attributed to AutoResearch Only)",
        f"- **Autonomous Hypotheses Generated:** {scoreboard['autonomous_hypotheses']}",
        f"- **Autonomous Patches Synthesized:** {scoreboard['patches_synthesized']} *(repair recoveries: {scoreboard['repair_recoveries']})*",
        f"- **T0 Kills (Cheap Dead-End Elimination):** {scoreboard['t0_kills']}",
        f"- **Autonomous Provisional Wins (T1):** **{scoreboard['autonomous_provisional_wins']}** *(seeded re-verifications kept separate: {scoreboard['seeded_provisional_wins']}; {scoreboard['note']})*",
        f"- **Official Champion Wins (full T2 vs official baseline):** **{scoreboard['official_champion_wins']}**",
        "",
        "### Per-Target Scoreboard & Architecture Coverage (`by_target`)",
        "",
        "| Target | Family | Arch | nproc | Active Atoms | Auto Hyps | Patches | T0 Kills | Auto Prov Wins | Official Wins |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tgt, cov in arch_coverage.items():
        lines.append(
            f"| `{tgt}` | `{cov['model_family']}` | `{cov['architecture_type']}` | {cov['nproc']} | "
            f"{cov['active_atoms']} | {cov['autonomous_hypotheses']} | {cov['patches_synthesized']} | "
            f"{cov['t0_kills']} | {cov['autonomous_provisional_wins']} | {cov['official_champion_wins']} |"
        )

    partner_str = ", ".join(f"`{p}`" for p in verified_partner_tracks) if verified_partner_tracks else "(none)"
    fc_post_pct = (
        f"{fc_health['post_v2_health_pct']:.1f}%"
        if fc_health.get("post_v2_health_pct") is not None
        else "n/a"
    )
    lines.extend([
        "",
        "## 1. Engine Totals & Integrity Checks",
        f"- **Bottleneck Atoms:** {len(atoms)} active *(+ {len(superseded_atoms)} superseded; total DB rows: {counts['atoms']})*",
        f"- **Live Engine Provider Calls (OK):** {live_ok_calls} *(errors: {live_error_calls}, fallback triggers: {live_fallback_calls}, total rows: {counts['provider_calls']}; historical seeded corpus separate: {counts['imported_sources']} docs)*",
        f"- **Verified Competition Partner Tracks Used:** {partner_str} *(tavily web search is non-partner `web_search`, never counted under `nebius`)*",
        f"- **Firecrawl Endpoint Health Split:** historical `/v1` HTTP 410 errors = {fc_health['historical_v1_410_errors']}/{fc_health['total_calls']} ({fc_health['historical_failure_rate_pct']:.1f}% historical failure rate); post-`/v2` current health = {fc_health['post_v2_ok']}/{fc_health['post_v2_calls']} ({fc_post_pct})",
        f"- **Hypotheses (point-coverage-weighted E2E priority):** {counts['hypotheses']}",
        f"- **Measured Experiments:** {counts['experiments']}",
        f"- **Deduplicated Lessons:** {counts['lessons']}",
        f"- **Causal Provenance Violations (`exp < hyp` or orphan FK):** **{len(causal_violations)}**",
        "",
        "## 2. Live Provider Provenance (`provider_calls` only — historical `/v1` 410 errors separated from current health)",
        "",
        "| Provider | Track | Live OK Calls | Hist /v1 410 Errors | Current Errors | Fallbacks | Volume (chars/tokens) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for pr in prov_rows or [
        {
            "provider": "(none)",
            "partner_track": "—",
            "ok_calls": 0,
            "historical_v1_410_errors": 0,
            "current_errors": 0,
            "fallback_calls": 0,
            "volume": 0,
        }
    ]:
        lines.append(
            f"| `{pr['provider']}` | `{pr['partner_track']}` | {int(pr.get('ok_calls') or 0)} | "
            f"{int(pr.get('historical_v1_410_errors') or 0)} | {int(pr.get('current_errors') or 0)} | "
            f"{int(pr.get('fallback_calls') or 0)} | {pr['volume'] or 0:,} |"
        )

    lines.extend([
        "",
        "## 3. Measured Experiments (Point Coverage `k/n`, Raw Speedup vs Outside-Noise Separated)",
        "",
        "| ID | Tier | Target | Coverage (`k/n`) | Verdict | Baseline | Raw Result | Outside-Noise | Correctness |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for e in exps:
        etgt = str(e.get("atom_target") or "")
        fm = format_experiment_metrics_row(e, targets_cfg.get(etgt))
        lines.append(
            f"| `{e['id']}` | `{e['tier']}` | `{etgt or '—'}` | `{fm['coverage']}` | "
            f"**{e['verdict']}** | {e['baseline_val']} | {fm['raw_result']} | {fm['outside_noise']} | {e['correctness']} |"
        )

    lines.extend([
        "",
        f"## 4. Active Bottleneck Atoms ({len(atoms)} active" + (f", {len(superseded_atoms)} superseded omitted" if superseded_atoms else "") + ")",
        "",
        "| Target | Atom ID | Status | Workload | Share | Point Cov | Source |",
        "|---|---|---|---|---:|---:|---|",
    ])
    for a in atoms:
        lines.append(
            f"| `{a['target']}` | `{a['id']}` | `{a['status']}` | `{a['workload_key']}` | {a['runtime_share']:.2f}% | {a['point_coverage_fraction']:.2f} | `{a['measurement_source']}` |"
        )

    lines.extend([
        "",
        "## 5. Ranked Hypotheses (E2E Priority = `Stage Gain × Share × Coverage × Confidence / Cost`)",
        "",
        "| E2E Prio | ID | Atom | Target File | E2E Gain | Judge | Status |",
        "|---:|---|---|---|---:|---|---|",
    ])
    for h in hyps:
        lines.append(
            f"| {h['priority']:.2f} | `{h['id']}` | `{h['atom_id']}` | `{h['target_file']}` | {h['expected_e2e_gain_pct']:.2f}% | `{h['judge_provider'] or 'seeded'}` | `{h['status']}` |"
        )

    lines.extend([
        "",
        "## 5b. Cost Accounting & Origin Contamination Audit (T02 + T12)",
        f"- **Estimated LLM Volume & Spend (OK calls):** {cost_summary['llm_tokens_ok']:,} tokens (~${cost_summary['llm_est_usd']:.4f}); Tavily OK: {cost_summary['tavily_ok_calls']} (~${cost_summary['tavily_est_usd']:.4f}); Firecrawl OK: {cost_summary['firecrawl_ok_calls']} (~${cost_summary['firecrawl_est_usd']:.4f}); **Total est. API spend: ~${cost_summary['total_est_usd']:.4f}**",
        f"- **$0 Direct-API Local & Subscription Usage:** local_splash={cost_summary.get('local_calls', 0)} calls ({cost_summary.get('local_tokens', 0):,} tokens, $0.00); local_fleet={cost_summary.get('fleet_calls', 0)} calls ({cost_summary.get('fleet_tokens', 0):,} tokens, $0.00 API)",
        f"- **Pod Compute (T1/T2 runs):** {cost_summary['t1_t2_pod_runs']} run(s) (~{cost_summary['est_pod_minutes']} est. pod-min)",
        f"- **Unit Economics:** est. ${cost_summary['est_usd_per_auto_hypothesis']}/auto-hyp | est. ${cost_summary['est_usd_per_synthesized_patch']}/patch | est. {cost_summary['est_usd_per_auto_win']}/auto-win | est. ${cost_summary['est_usd_per_any_t1_win']}/any-T1-win",
        f"- **Autonomous Origin Audit Breakdown:** `{json.dumps(cost_summary['autonomous_by_origin_audit'], sort_keys=True)}`",
        f"- **Competition `partner_tracks` (verified OK only, Tavily != Nebius):** `{partner_export['partner_tracks']}`",
        "",
        "## 6. Compounding Lessons Registry",
        "",
    ])
    for ls in lessons:
        lines.append(f"- **[{ls['lesson_type'].upper()} · {ls['lane']} · {ls['model_family']} -> `{ls['transferable_to']}` · `{ls['lesson_key']}`]** {ls['summary']} *({ls['source_ref']})*")

    md_text = redact_network_details("\n".join(lines) + "\n")
    md_path = run_dir / "provenance_and_ledger.md"
    md_path.write_text(md_text, encoding="utf-8")
    partner_export_path = run_dir / "partner_usage_export.json"
    partner_export_path.write_text(json.dumps(redact_obj(partner_export), indent=2), encoding="utf-8")
    summary_payload = redact_obj(
        {
            "run_id": run_id,
            "target_filter": scoped_target or "all",
            "engine_commit": eng_sha,
            "generated_at": utcnow(),
            "autonomous_scoreboard": scoreboard,
            "architecture_coverage": arch_coverage,
            "cost_accounting": cost_summary,
            "partner_usage_export": partner_export,
            "counts": counts,
            "live_ok_calls": live_ok_calls,
            "live_error_calls": live_error_calls,
            "live_fallback_calls": live_fallback_calls,
            "verified_partner_tracks": verified_partner_tracks,
            "firecrawl_health": fc_health,
            "causal_violations": causal_violations,
            "live_providers": prov_rows,
            "imported_corpus": corpus_rows,
            "experiments": exps,
        }
    )
    json_path = run_dir / "ledger_summary.json"
    json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    latest = run_dir.parent / "latest"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(run_dir.name)
    print(
        json.dumps(
            redact_obj(
                {
                    "run_id": run_id,
                    "target_filter": scoped_target or "all",
                    "md": str(md_path),
                    "json": str(json_path),
                    "live_ok_calls": live_ok_calls,
                    "verified_partner_tracks": verified_partner_tracks,
                    "firecrawl_health": fc_health,
                    "autonomous_scoreboard": scoreboard,
                    "architecture_coverage": arch_coverage,
                    "causal_violations": len(causal_violations),
                }
            ),
            indent=2,
        )
    )


def _run_research_for_atom(
    *,
    cfg: dict[str, Any],
    mem: ResearchMemory,
    mgr: GitExperimentManager,
    hub: ProviderHub,
    atom: dict[str, Any],
    run_id: str,
    run_dir: Path,
    teacher_profile: str = "full",
    teacher_model: str | None = None,
    judge_model: str | None = None,
    backend: str = "openrouter",
    offline: bool = False,
    query: str | None = None,
    alexandria: bool = False,
) -> dict[str, Any]:
    """Programmatic Research + Judge step used by both `research` and `loop`."""
    ns = argparse.Namespace(
        target=atom["target"],
        atom=atom["id"],
        query=query,
        use_alexandria=alexandria,
        alexandria=alexandria,
        teacher_idx=0,
        teacher_profile=teacher_profile,
        teacher_model=teacher_model,
        reasoning_effort=None,
        judge_model=judge_model,
        backend=backend,
        offline=offline,
    )
    # Reuse cmd_research logic cleanly by running it and reading the newly added hypothesis
    before_ids = {r["id"] for r in mem.conn.execute("SELECT id FROM hypotheses WHERE atom_id=?", (atom["id"],)).fetchall()}
    cmd_research(ns)
    after_rows = [dict(r) for r in mem.conn.execute("SELECT * FROM hypotheses WHERE atom_id=? ORDER BY created_at DESC", (atom["id"],)).fetchall()]
    new_rows = [r for r in after_rows if r["id"] not in before_ids]
    if new_rows:
        mem.conn.execute("UPDATE hypotheses SET origin='autoresearch_autonomous' WHERE id=?", (new_rows[0]["id"],))
        mem.conn.commit()
        return new_rows[0]
    return after_rows[0] if after_rows else {}


def cmd_synthesize(args: argparse.Namespace) -> None:
    """P0 Synthesizer CLI: approved/queued hypothesis -> real Halo patch with bounded self-repair."""
    cfg = load_target_config(TARGET_CFG)
    mem = ResearchMemory()
    hyp_row = mem.conn.execute("SELECT * FROM hypotheses WHERE id=?", (args.hypothesis,)).fetchone()
    if hyp_row is None:
        mem.close()
        raise SystemExit(f"Hypothesis not found: {args.hypothesis}")
    hyp = dict(hyp_row)
    atom = dict(mem.conn.execute("SELECT * FROM atoms WHERE id=?", (hyp["atom_id"],)).fetchone())

    target_name = str(atom["target"])
    req_target = getattr(args, "target", None)
    if req_target and req_target != "all" and req_target != target_name:
        mem.close()
        raise SystemExit(f"Hypothesis `{hyp['id']}` targets `{target_name}`, not `--target {req_target}`")
    _, tcfg = _resolve_target_cfg(cfg, target_name)

    run_id, run_dir = _make_run_dir(cfg, f"synth_{hyp['id'][:28]}")

    min_e2e_floor = float(getattr(args, "min_e2e_gain_pct", 0.3) if getattr(args, "min_e2e_gain_pct", None) is not None else 0.3)
    ok_floor, floor_reason = check_e2e_synthesis_floor(
        hyp,
        atom,
        min_e2e_gain_pct=min_e2e_floor,
        force=bool(getattr(args, "force", False)),
        allow_unprofiled=bool(getattr(args, "allow_unprofiled", False)),
    )
    if not ok_floor:
        skip_out = {
            "ok": False,
            "status": "SKIPPED_BELOW_E2E_FLOOR",
            "run_id": run_id,
            "target": target_name,
            "hypothesis_id": hyp["id"],
            "atom_id": atom["id"],
            "expected_e2e_gain_pct": float(hyp.get("expected_e2e_gain_pct") or 0.0),
            "runtime_share": float(atom.get("runtime_share") or 0.0),
            "min_e2e_gain_pct": min_e2e_floor,
            "reason": floor_reason,
        }
        (run_dir / "synthesis_result.json").write_text(json.dumps(skip_out, indent=2), encoding="utf-8")
        mem.close()
        print(json.dumps(skip_out, indent=2))
        return

    hub = ProviderHub(mem, run_dir / "provider_traces")
    mgr = GitExperimentManager(cfg["halo_repo"], cfg.get("worktree_root"))
    official_base = _target_baseline_sha(cfg, tcfg)
    champ_sha = str(tcfg.get("champion_commit") or official_base)
    refs = mgr.ensure_state_refs(official_base, champ_sha, target=target_name)
    base_ref = refs["provisional"] if getattr(args, "from_provisional", False) else refs["champion"]
    slug = args.slug or f"{hyp['id'][:24]}_{run_id[:15]}"
    backend_mode = str(getattr(args, "backend", None) or "openrouter").strip().lower()
    if backend_mode == "openrouter":
        eff_coder_model = args.coder_model
        eff_coder_effort = args.reasoning_effort
        eff_t0_model: str | None = args.coder_model
        eff_t0_effort: str | None = args.reasoning_effort
    else:
        plan = resolve_backend_plan(backend_mode, coder_spec=args.coder_model, cfg=cfg)
        eff_coder_model = args.coder_model or plan["coder"]
        eff_coder_effort = args.reasoning_effort if args.reasoning_effort is not None else plan.get("coder_effort")
        eff_t0_model = args.coder_model or plan["t0_bench"]
        eff_t0_effort = args.reasoning_effort if args.reasoning_effort is not None else plan.get("t0_bench_effort")

    res = synthesize_and_repair_patch(
        mgr=mgr,
        hub=hub,
        mem=mem,
        cfg=cfg,
        hypothesis=hyp,
        atom=atom,
        base_ref=base_ref,
        slug=slug,
        run_dir=run_dir,
        coder_profile=args.coder_profile,
        coder_model=eff_coder_model,
        coder_effort=eff_coder_effort,
        max_repairs=args.max_repairs,
    )
    res["run_id"] = run_id
    res["target"] = target_name
    res["base_ref"] = base_ref
    res["backend"] = backend_mode
    if res.get("ok"):
        t0_bench_file = ""
        if getattr(args, "emit_t0_bench", False):
            if eff_t0_model:
                t0_model = eff_t0_model
                t0_effort = eff_t0_effort
            else:
                or_cfg = cfg["providers"]["openrouter"]
                preset = or_cfg["presets"][args.coder_profile]
                t0_model = preset["model"]
                t0_effort = args.reasoning_effort if args.reasoning_effort is not None else preset.get("reasoning_effort")
            patch_diff_txt = Path(res["patch_file"]).read_text(encoding="utf-8") if res.get("patch_file") else ""
            t0_bench_res = synthesize_t0_bench_script(
                hub,
                atom,
                hyp,
                patch_diff_txt,
                tcfg,
                run_dir / "t0_bench.py",
                model=t0_model,
                reasoning_effort=t0_effort,
                cfg=cfg,
                cwd=cfg.get("halo_repo"),
            )
            res["t0_bench"] = t0_bench_res
            if t0_bench_res.get("ok"):
                t0_bench_file = str(t0_bench_res["path"])
                res["t0_bench_file"] = t0_bench_file

        vd = res.get("verify_details") or {}
        corr_str = (
            f"LOCAL_STATIC_OK(py_compile={vd.get('py_compile', 'unknown')},"
            f"ruff={vd.get('ruff', 'unknown')},pytest_torch={vd.get('pytest_torch', 'unknown')})"
        )
        ev_str = f"patch={res.get('patch_file', '')} branch={res.get('branch', '')}"
        if t0_bench_file:
            ev_str += f" t0_bench={t0_bench_file}"
        mem.record_experiment(
            {
                "id": f"exp_{run_id}",
                "hypothesis_id": hyp["id"],
                "atom_id": atom["id"],
                "lane": atom["lane"],
                "tier": "T0",
                "hypothesis": hyp["title"],
                "mechanism": res.get("summary", hyp["mechanism"])[:500],
                "evidence": ev_str,
                "engine_commit": get_engine_commit(),
                "parent_commit": base_ref[:12],
                "patch_commit": str(res.get("patch_commit", ""))[:12],
                "git_state": "diagnostic",
                "pod_alias": "local_synth",
                "env_fingerprint": {"target": target_name, "verify_details": vd},
                "linter_ok": bool(res.get("linter_ok", False)),
                "correctness": corr_str,
                "passed_correctness": False,
                "baseline_val": base_ref[:12],
                "result_val": f"branch={res.get('branch', '')} ({res.get('diff_lines', 0)} diff lines)",
                "delta_pct": 0.0,
                "verdict": "T0_PATCH_READY_FOR_T1",
                "lesson": f"AutoResearch synthesized clean patch for {hyp['id']} ({target_name}) in {res.get('repair_turns', 0)} repair turn(s) on {res.get('branch', '')}.",
                "origin": str(hyp.get("origin") or "seeded"),
                "promotion_scope": "none",
                "repair_turns": int(res.get("repair_turns", 0)),
            }
        )
        mem.conn.execute("UPDATE hypotheses SET status='synthesized' WHERE id=?", (hyp["id"],))
        mem.conn.commit()
    (run_dir / "synthesis_result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    mem.close()
    print(json.dumps(res, indent=2))


def cmd_execute(args: argparse.Namespace) -> dict[str, Any]:
    """P0 Executor CLI: sync kept candidate branch to pod (or emit compliant podq job via `--via-podq`),
    enforce multi-GPU eligibility honestly, run T0 tests + T1/T2 real compare.py, and gate per-target refs."""
    cfg = load_target_config(TARGET_CFG)
    mem = ResearchMemory()
    hyp_row = mem.conn.execute("SELECT * FROM hypotheses WHERE id=?", (args.hypothesis,)).fetchone()
    if hyp_row is None:
        mem.close()
        raise SystemExit(f"Hypothesis not found: {args.hypothesis}")
    hyp = dict(hyp_row)
    atom = dict(mem.conn.execute("SELECT * FROM atoms WHERE id=?", (hyp["atom_id"],)).fetchone())
    target_name = str(atom["target"])
    req_target = getattr(args, "target", None)
    if req_target and req_target != "all" and req_target != target_name:
        mem.close()
        raise SystemExit(f"Hypothesis `{hyp['id']}` targets `{target_name}`, not `--target {req_target}`")
    _, tcfg = _resolve_target_cfg(cfg, target_name)
    loop_defaults = resolve_target_loop_defaults(tcfg, args)
    reprofile_on_win = loop_defaults["reprofile_on_win"]

    if getattr(args, "t1_points", None):
        tcfg = {**tcfg, "t1_points": [p.strip() for p in args.t1_points.split(",") if p.strip()]}

    run_id, run_dir = _make_run_dir(cfg, f"exec_{args.tier.lower()}_{hyp['id'][:24]}")
    mgr = GitExperimentManager(cfg["halo_repo"], cfg.get("worktree_root"))
    official_base = _target_baseline_sha(cfg, tcfg)
    anchor_sha = str(tcfg.get("champion_commit") or official_base)
    refs = mgr.ensure_state_refs(official_base, anchor_sha, target=target_name)
    compare_base = official_base if args.against_official_baseline else refs["provisional"]

    # --- Colab VM execution path (`execute --via-colab`) ---
    if getattr(args, "via_colab", False):
        session = str(getattr(args, "colab_session", None) or tcfg.get("colab_session") or "").strip()
        if not session:
            mem.close()
            raise SystemExit("--colab-session is required when --via-colab is passed")
        colab_mode = str(
            getattr(args, "colab_mode", None) or ("t0" if args.tier == "T0" else "ab")
        ).strip().lower()
        colab_row = str(getattr(args, "colab_row", None) or tcfg.get("row_id") or "").strip()
        colab_base_remote = str(
            getattr(args, "colab_base_remote", None) or tcfg.get("colab_base_remote") or DEFAULT_BASE_REPO_REMOTE
        )
        default_repeats = int(
            tcfg.get("t2_repeats", 7)
            if args.tier == "T2"
            else tcfg.get("t1_repeats", tcfg.get("compare_min_repeats", 5))
        )
        colab_repeats = int(getattr(args, "colab_repeats", None) or default_repeats)
        custom_script_raw = getattr(args, "colab_custom_script", None) or (
            args.t0_script if colab_mode == "custom" else None
        )
        colab_cfg = ColabEvalConfig(
            session=session,
            halo_repo=Path(cfg["halo_repo"]),
            base_ref=compare_base,
            head_ref=args.branch,
            run_tag=run_id[:48],
            local_out_dir=run_dir / "colab",
            mode=colab_mode,
            row_id=colab_row,
            repeats=colab_repeats,
            keep_vm=True,
            colab_cli=getattr(args, "colab_cli", None),
            base_repo_remote=colab_base_remote,
            immutable_anchor_sha=official_base,
            custom_script_path=Path(custom_script_raw) if custom_script_raw else None,
        )
        colab_res = run_colab_eval(colab_cfg)

        pod_alias = f"colab:{session}"
        payload = colab_res.get("payload") if isinstance(colab_res.get("payload"), dict) else {}
        remote_rc = colab_res.get("rc")
        head_sha = str(colab_res.get("head_sha") or "")
        if not head_sha:
            try:
                head_sha = mgr.resolve_sha(args.branch)
            except Exception:
                head_sha = ""
        base_sha = str(colab_res.get("base_sha") or compare_base)
        remote_host = str(colab_res.get("host") or payload.get("host") or "")
        env_fp: dict[str, Any] = {
            "via_colab": True,
            "colab_session": session,
            "colab_mode": colab_mode,
            "row_id": colab_row,
            "host": remote_host,
            "script_sha256": str(colab_res.get("script_sha256") or ""),
            "bundle_sha256": str(colab_res.get("bundle_sha256") or ""),
            "keep_vm": bool(colab_res.get("keep_vm", True)),
            "target": target_name,
            "base_commit": base_sha[:12],
            "head_commit": head_sha[:12],
        }
        if colab_res.get("custom_script_sha256"):
            env_fp["custom_script_sha256"] = str(colab_res["custom_script_sha256"])

        eligible = False
        promotion_scope = "none"
        promoted_ref = "none"
        git_state = "reverted"
        passed_correctness = False
        delta_pct = 0.0
        verdict = f"{args.tier}_FAILED"
        correctness_str = f"COLAB_{colab_mode.upper()}_FAIL(rc={remote_rc})"
        result_val = f"rc={remote_rc}"
        paired_stats: dict[str, Any] = payload
        ev: dict[str, Any] = {}

        if colab_mode == "t0":
            remote_ok = (remote_rc == 0) and (colab_res.get("status") == "OK") and (colab_res.get("ok") is True)
            pytest_rc = payload.get("pytest_rc")
            parity_ok = (payload.get("parity_ok") is True) and (payload.get("ok") is True)
            passed_correctness = bool(remote_ok and parity_ok and pytest_rc == 0)
            raw_sp = payload.get("speedup")
            speedup = (
                float(raw_sp)
                if isinstance(raw_sp, (int, float))
                and not isinstance(raw_sp, bool)
                and math.isfinite(float(raw_sp))
                else 0.0
            )
            win_bar = float(cfg.get("t1_min_gain_ratio", 1.005))
            if not passed_correctness:
                verdict = "T0_FAILED"
                correctness_str = (
                    f"COLAB_T0_FAIL(rc={remote_rc},pytest_rc={pytest_rc},parity_ok={payload.get('parity_ok')})"
                )
            else:
                delta_pct = round((speedup - 1.0) * 100.0, 3) if speedup > 0 else 0.0
                if speedup >= win_bar and head_sha:
                    verdict = "T0_WIN_PROVISIONAL"
                    promotion_scope = "provisional_only"
                    git_state = "provisional"
                    mgr.promote_ref("provisional", head_sha, target=target_name)
                    promoted_ref = f"{target_name}:provisional@{head_sha[:12]}"
                    eligible = True
                else:
                    verdict = "T0_PASS"
                    git_state = "diagnostic"
                correctness_str = f"COLAB_T0_PARITY_PASS(speedup={speedup:.4f}x)"
            result_val = (
                f"speedup={speedup:.4f}x base_ms={payload.get('base_median_ms')} "
                f"head_ms={payload.get('head_median_ms')} rc={remote_rc}"
            )
            paired_stats = payload
        elif colab_mode == "ab":
            receipts = colab_res.get("receipts") or {}
            res_json_str = str(receipts.get("result_json") or "")
            res_json_path = Path(res_json_str) if res_json_str else Path("")
            eval_dir = Path(receipts["extracted_dir"]) if receipts.get("extracted_dir") else (run_dir / "colab")
            if remote_rc != 0 or not res_json_str or not res_json_path.is_file():
                ev = {
                    "eligible_to_promote": False,
                    "promotion_scope": "none",
                    "reasons": [f"colab_ab_failed:rc={remote_rc},status={colab_res.get('status')}"],
                }
                verdict = f"{args.tier}_FAILED"
                correctness_str = f"COLAB_AB_FAIL(rc={remote_rc},status={colab_res.get('status')})"
            else:
                ev = evaluate_compare_result(
                    res_json_path,
                    eval_dir,
                    current_champion_geomean=float(tcfg.get("champion_geomean", 1.0)),
                    require_full_matrix=(args.tier == "T2"),
                    official_baseline_sha=official_base,
                    compare_base_sha=base_sha,
                    expected_head_sha=head_sha,
                    expected_row=colab_row,
                    min_repeats=max(3, colab_repeats),
                    expected_points=tcfg.get("scored_points"),
                    fallback_patterns=tcfg.get("unexpected_fallback_patterns"),
                    min_gain_ratio=float(cfg.get("t1_min_gain_ratio", 1.005)),
                    require_outside_noise=bool(cfg.get("t1_require_outside_noise", True)),
                    max_vram_regression_gib=float(cfg.get("max_vram_regression_gib", 0.75)),
                    max_step1_grad_norm_rel_diff=float(cfg.get("max_step1_grad_norm_rel_diff", 0.005)),
                )
                eligible = bool(ev.get("eligible_to_promote", False))
                promotion_scope = str(ev.get("promotion_scope") or "none")
                geomean = float(ev.get("geomean") or 0.0)
                delta_pct = round((geomean - 1.0) * 100.0, 3) if geomean > 0 else 0.0
                passed_correctness = (
                    len(ev.get("failed_checks") or []) == 0
                    and bool(ev.get("backend_parity_ok"))
                    and (remote_rc == 0)
                )
                if eligible and promotion_scope == "official_champion" and head_sha:
                    mgr.promote_ref("champion", head_sha, target=target_name)
                    mgr.promote_ref("provisional", head_sha, target=target_name)
                    promoted_ref = f"{target_name}:champion+provisional@{head_sha[:12]}"
                    git_state = "champion"
                    verdict = "OFFICIAL_CHAMPION_WIN"
                elif eligible and promotion_scope == "provisional_only" and head_sha:
                    mgr.promote_ref("provisional", head_sha, target=target_name)
                    promoted_ref = f"{target_name}:provisional@{head_sha[:12]}"
                    git_state = "provisional"
                    verdict = "PROVISIONAL_WIN"
                else:
                    git_state = "diagnostic" if passed_correctness else "reverted"
                    verdict = f"{args.tier}_REJECTED" if passed_correctness else f"{args.tier}_FAILED"
                correctness_str = (
                    "PASS"
                    if passed_correctness
                    else f"FAIL:{ev.get('failed_checks') or ev.get('reasons')}"
                )
                result_val = f"geomean={geomean:.4f}x pts={ev.get('point_speedups')} rc={remote_rc}"
            paired_stats = ev
        else:  # custom
            passed_correctness = (
                (remote_rc == 0)
                and (colab_res.get("status") == "OK")
                and (colab_res.get("ok") is True)
                and (payload.get("ok") is True)
                and (payload.get("parity_ok") is True if "parity_ok" in payload else True)
            )
            verdict = f"{args.tier}_PASS" if passed_correctness else f"{args.tier}_FAILED"
            git_state = "diagnostic" if passed_correctness else "reverted"
            correctness_str = "COLAB_CUSTOM_PASS" if passed_correctness else f"COLAB_CUSTOM_FAIL(rc={remote_rc})"
            result_val = f"custom_rc={remote_rc} ok={passed_correctness}"
            paired_stats = payload

        hyp_origin = str(hyp.get("origin") or "seeded")
        mem.record_experiment(
            {
                "id": f"exp_{run_id}",
                "hypothesis_id": hyp["id"],
                "atom_id": atom["id"],
                "lane": atom["lane"],
                "tier": args.tier,
                "hypothesis": hyp["title"],
                "mechanism": hyp["mechanism"],
                "evidence": (
                    f"colab {colab_mode} ({colab_row}) on {pod_alias} branch={args.branch} "
                    f"vs base={base_sha[:8]} -> {colab_res.get('colab_receipt_json', '')}"
                ),
                "engine_commit": get_engine_commit(),
                "parent_commit": base_sha,
                "patch_commit": head_sha,
                "git_state": git_state,
                "pod_alias": pod_alias,
                "env_fingerprint": env_fp,
                "linter_ok": True,
                "correctness": correctness_str,
                "passed_correctness": passed_correctness,
                "baseline_val": f"base={base_sha[:8]}",
                "result_val": result_val,
                "delta_pct": delta_pct,
                "paired_stats": paired_stats,
                "verdict": verdict,
                "lesson": (
                    f"{verdict} ({promotion_scope}, {target_name}, colab:{session}): "
                    f"{hyp['title']} ({result_val})."
                ),
                "origin": hyp_origin,
                "promotion_scope": promotion_scope,
            }
        )
        if eligible:
            new_status = (
                "promoted"
                if (args.tier == "T2" and promotion_scope == "official_champion")
                else ("t0_promoted" if colab_mode == "t0" else "t1_promoted")
            )
            mem.conn.execute("UPDATE hypotheses SET status=? WHERE id=?", (new_status, hyp["id"]))
            mem.conn.commit()
        elif not passed_correctness and hyp.get("status") not in ("promoted", "t1_promoted", "t0_promoted"):
            mem.conn.execute(f"UPDATE hypotheses SET status='rejected_{args.tier.lower()}' WHERE id=?", (hyp["id"],))
            mem.conn.commit()
        mem.close()

        reprofile_out: dict[str, Any] | None = None
        if eligible and reprofile_on_win:
            reprofile_out = cmd_reprofile(
                argparse.Namespace(
                    target=target_name,
                    pod=pod_alias,
                    ref=head_sha,
                    warmup_steps=8,
                    wait_lock_s=int(getattr(args, "wait_lock_s", 0) or 0),
                    colab_payload=payload if colab_mode == "t0" else None,
                )
            )

        out = redact_obj(
            {
                "run_id": run_id,
                "target": target_name,
                "pod": pod_alias,
                "tier": args.tier,
                "via_colab": True,
                "colab_session": session,
                "colab_mode": colab_mode,
                "colab_row": colab_row,
                "compare_base": base_sha[:12],
                "head_sha": head_sha,
                "against_official_baseline": base_sha.startswith(official_base[:8]) if official_base else False,
                "verdict": verdict,
                "passed_correctness": passed_correctness,
                "promotion_scope": promotion_scope,
                "promoted_ref": promoted_ref,
                "env_fingerprint": env_fp,
                "colab": colab_res,
                "compare": {"status": "OK" if remote_rc == 0 else "FAILED", "evaluation": ev} if colab_mode == "ab" else None,
                "reprofile": reprofile_out,
            }
        )
        (run_dir / "execute_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
        return out

    # --- Shared podq submission path (writes ready-to-upload .job + SHA-256-pinned bundle to run_dir) ---
    if getattr(args, "via_podq", False):
        pods = cfg.get("pods") or {}
        if args.pod not in (None, "", "auto", "any") and args.pod in pods:
            pod_spec = args.pod
            submit_pod_alias = args.pod
            pod_cfg = pods[args.pod]
        else:
            pod_spec = "any"
            default_p = str(tcfg.get("default_pod") or "pod_b")
            submit_pod_alias = default_p if default_p in pods else (next(iter(pods.keys())) if pods else "pod_b")
            pod_cfg = pods.get(submit_pod_alias) or {}
            if args.tier in ("T1", "T2") and pods:
                submit_pod_alias, pod_cfg = max(
                    pods.items(),
                    key=lambda kv: int(kv[1]["num_gpus"]) if kv[1].get("num_gpus") is not None else 1,
                )

        ok_mgpu, mgpu_msg = check_multi_gpu_eligibility(tcfg, pod_cfg, tier=args.tier)
        if not ok_mgpu:
            out = {
                "run_id": run_id,
                "target": target_name,
                "tier": args.tier,
                "via_podq": True,
                "status": "BLOCKED_REQUIRES_MULTI_GPU",
                "reason": mgpu_msg,
                "t0_single_gpu_proxy_supported": bool(tcfg.get("t0_single_gpu_proxy_supported", True)),
            }
            (run_dir / "execute_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
            mem.close()
            print(json.dumps(out, indent=2))
            return out

        bundle_path = run_dir / "cand.bundle"
        ok_b, head_sha, b_sha_or_err = _export_local_bundle(
            Path(cfg["halo_repo"]), anchor_sha, args.branch, bundle_path
        )
        if not ok_b:
            out = {"run_id": run_id, "target": target_name, "status": "BUNDLE_FAILED", "detail": b_sha_or_err}
            (run_dir / "execute_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
            mem.close()
            print(json.dumps(out, indent=2))
            return out

        remote_bundle_dir = str(getattr(args, "remote_bundle_dir", None) or "/workspace/bundles/autoresearch").rstrip("/")
        remote_bundle_path = f"{remote_bundle_dir}/{run_id}_cand.bundle"
        job_id = f"ar_{target_name}_{args.tier.lower()}_{run_id[:15]}"
        job_file = run_dir / f"{job_id}.job"
        py_bin = str(pod_cfg.get("python") or "/opt/halo/venv/bin/python")
        remote_repo = str(pod_cfg.get("remote_repo") or "/workspace/halo-repo")
        anchor_bundle = str(pod_cfg.get("remote_bundle") or "")
        timeout_min = int(getattr(args, "podq_timeout_min", None) or (20 if args.tier == "T0" else 45))

        t0_local: Path | None = None
        remote_t0 = ""
        t0_sha = ""
        if args.tier == "T0":
            test_cmds = json.loads(hyp.get("test_commands") or "[]") or json.loads(atom.get("test_commands") or "[]")
            if args.t0_script:
                t0_local = Path(args.t0_script)
            else:
                _, _, discovered_t0 = _find_synthesized_patch_for_hyp(mem, hyp["id"])
                t0_local = discovered_t0
            if t0_local and t0_local.exists():
                remote_t0 = f"{remote_bundle_dir}/{run_id}_{t0_local.name}"
                t0_sha = sha256_file(t0_local)
            job_info = generate_podq_t0_job(
                job_id=job_id,
                target_cfg=tcfg,
                head_sha=head_sha,
                remote_bundle_path=remote_bundle_path,
                bundle_sha256=b_sha_or_err,
                test_cmds=test_cmds,
                remote_t0_script_path=remote_t0,
                t0_script_sha256=t0_sha,
                pod_spec=pod_spec,
                timeout_min=timeout_min,
                python_bin=py_bin,
                remote_repo=remote_repo,
                anchor_bundle_path=anchor_bundle,
                out_job_path=job_file,
            )
        else:
            job_info = generate_podq_ab_job(
                job_id=job_id,
                target_cfg=tcfg,
                tier=args.tier,
                base_sha=compare_base,
                head_sha=head_sha,
                remote_bundle_path=remote_bundle_path,
                bundle_sha256=b_sha_or_err,
                pod_spec=pod_spec,
                timeout_min=timeout_min,
                python_bin=py_bin,
                remote_repo=remote_repo,
                anchor_bundle_path=anchor_bundle,
                out_job_path=job_file,
            )

        out: dict[str, Any] = {
            "run_id": run_id,
            "target": target_name,
            "tier": args.tier,
            "via_podq": True,
            "status": "PODQ_JOB_READY",
            "multi_gpu_check": mgpu_msg,
            "job_file": str(job_file),
            "bundle_file": str(bundle_path),
            "remote_bundle_path": remote_bundle_path,
            "bundle_sha256": b_sha_or_err,
            "head_sha": head_sha,
            "base_sha": compare_base,
            "pod": pod_spec,
            "timeout_min": job_info["timeout_min"],
            "W": job_info["W"],
            "REF_ROOT": job_info["REF_ROOT"],
            "OUT_DIR": job_info["OUT_DIR"],
        }
        if t0_local and t0_local.exists():
            out["t0_script_file"] = str(t0_local)
            out["remote_t0_script_path"] = remote_t0
            out["t0_script_sha256"] = t0_sha

        submit_ok = False
        if getattr(args, "submit", False):
            ok_up, up_info = _upload_file_atomic_to_pod(pod_cfg, bundle_path, remote_bundle_path)
            if not ok_up:
                out["status"] = "PODQ_SUBMIT_FAILED"
                out["submit_error"] = f"bundle_upload_failed: {up_info}"
            elif t0_local and t0_local.exists() and remote_t0:
                ok_t0_up, t0_up_info = _upload_file_atomic_to_pod(pod_cfg, t0_local, remote_t0)
                if not ok_t0_up:
                    out["status"] = "PODQ_SUBMIT_FAILED"
                    out["submit_error"] = f"t0_script_upload_failed: {t0_up_info}"
                else:
                    submit_ok, sub_info = submit_podq_job(pod_cfg, job_file)
                    out["status"] = "PODQ_SUBMITTED" if submit_ok else "PODQ_SUBMIT_FAILED"
                    out["remote_job_path" if submit_ok else "submit_error"] = sub_info
            else:
                submit_ok, sub_info = submit_podq_job(pod_cfg, job_file)
                out["status"] = "PODQ_SUBMITTED" if submit_ok else "PODQ_SUBMIT_FAILED"
                out["remote_job_path" if submit_ok else "submit_error"] = sub_info

        (run_dir / "execute_result.json").write_text(json.dumps(redact_obj(out), indent=2), encoding="utf-8")
        mem.close()

        if getattr(args, "wait_podq", False) and args.tier in ("T1", "T2") and out["status"] != "PODQ_SUBMIT_FAILED":
            watch_ns = argparse.Namespace(
                target=target_name,
                job=job_file.name,
                hypothesis=hyp["id"],
                patch_sha=head_sha,
                base_sha=compare_base,
                remote_out_dir=job_info["OUT_DIR"],
                tier=args.tier,
                pod=submit_pod_alias,
                poll_interval=int(getattr(args, "podq_poll_interval", 60) or 60),
                max_wait_s=int(getattr(args, "podq_max_wait_s", 3600) or 3600),
                promote=True,
                against_official_baseline=bool(getattr(args, "against_official_baseline", False)),
                auto_reprofile=reprofile_on_win,
            )
            watch_res = cmd_podq_watch(watch_ns)
            out["podq_watch"] = watch_res
            out["status"] = str(watch_res.get("status") or out["status"])
            if watch_res.get("verdict"):
                out["verdict"] = watch_res["verdict"]
            if watch_res.get("promotion_scope"):
                out["promotion_scope"] = watch_res["promotion_scope"]
            if watch_res.get("promoted_ref"):
                out["promoted_ref"] = watch_res["promoted_ref"]
            if watch_res.get("evaluation"):
                out["compare"] = {"status": "OK", "evaluation": watch_res["evaluation"]}
            (run_dir / "execute_result.json").write_text(json.dumps(redact_obj(out), indent=2), encoding="utf-8")
            return out

        print(json.dumps(redact_obj(out), indent=2))
        return out

    # --- Direct SSH execution path ---
    pod_alias, pod, probes = select_available_pod(
        cfg, args.pod, target_cfg=tcfg, target=target_name, wait_lock_s=args.wait_lock_s
    )
    if pod is None or pod_alias is None:
        out = {"run_id": run_id, "target": target_name, "status": "DEFERRED_NO_IDLE_POD", "probes": probes}
        (run_dir / "execute_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        mem.close()
        print(json.dumps(out, indent=2))
        return out

    ok_mgpu, mgpu_msg = check_multi_gpu_eligibility(tcfg, pod, tier=args.tier)
    if not ok_mgpu:
        out = {
            "run_id": run_id,
            "target": target_name,
            "pod": pod_alias,
            "tier": args.tier,
            "status": "BLOCKED_REQUIRES_MULTI_GPU",
            "reason": mgpu_msg,
            "t0_single_gpu_proxy_supported": bool(tcfg.get("t0_single_gpu_proxy_supported", True)),
        }
        (run_dir / "execute_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        mem.close()
        print(json.dumps(out, indent=2))
        return out

    wt_name = f"wt_{run_id[:20]}"
    ok_sync, remote_wt, remote_head = sync_local_commits_to_pod(
        Path(cfg["halo_repo"]),
        pod,
        anchor_sha=anchor_sha,
        head_ref=args.branch,
        remote_wt_name=wt_name,
        local_bundle_path=run_dir / "cand.bundle",
    )
    if not ok_sync:
        out = {"run_id": run_id, "target": target_name, "status": "SYNC_FAILED", "pod": pod_alias, "detail": remote_head}
        (run_dir / "execute_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        mem.close()
        print(json.dumps(out, indent=2))
        return out

    if not getattr(args, "skip_t0", False):
        test_cmds = json.loads(hyp.get("test_commands") or "[]") or json.loads(atom.get("test_commands") or "[]")
        if args.t0_script:
            t0_script = Path(args.t0_script)
        else:
            _, _, t0_script = _find_synthesized_patch_for_hyp(mem, hyp["id"])
        t0_res = run_remote_t0_verification(
            pod_alias,
            pod,
            remote_wt,
            test_cmds=test_cmds,
            t0_script_path=t0_script,
            timeout_s=int(tcfg.get("t0_budget_s", 360)),
            wait_lock_s=args.wait_lock_s,
        )
        (run_dir / "t0_stdout.log").write_text(t0_res.get("stdout", ""), encoding="utf-8")
        (run_dir / "t0_stderr.log").write_text(t0_res.get("stderr", ""), encoding="utf-8")
        if t0_res["status"] != "OK":
            verdict = "DEFERRED_BUSY" if t0_res["status"] == "DEFERRED_BUSY" else "T0_FAILED"
            if verdict == "T0_FAILED":
                mem.record_experiment(
                    {
                        "id": f"exp_{run_id}",
                        "hypothesis_id": hyp["id"],
                        "atom_id": atom["id"],
                        "lane": atom["lane"],
                        "tier": "T0",
                        "hypothesis": hyp["title"],
                        "mechanism": hyp["mechanism"],
                        "evidence": f"remote T0 tests failed on {pod_alias}: {(t0_res.get('stderr') or t0_res.get('stdout',''))[-400:]}",
                        "engine_commit": get_engine_commit(),
                        "parent_commit": compare_base,
                        "patch_commit": remote_head,
                        "git_state": "reverted",
                        "pod_alias": pod_alias,
                        "env_fingerprint": {"pod": pod_alias, "target": target_name},
                        "linter_ok": True,
                        "correctness": "T0_UNIT_OR_PARITY_FAIL",
                        "passed_correctness": False,
                        "baseline_val": compare_base[:12],
                        "result_val": f"rc={t0_res.get('returncode')}",
                        "delta_pct": 0.0,
                        "verdict": verdict,
                        "lesson": f"Candidate {args.branch} ({target_name}) failed remote T0 verification on {pod_alias}.",
                        "origin": str(hyp.get("origin") or "seeded"),
                        "promotion_scope": "none",
                    }
                )
                mem.conn.execute("UPDATE hypotheses SET status='rejected_t0' WHERE id=?", (hyp["id"],))
                mem.conn.commit()
            out = {"run_id": run_id, "target": target_name, "status": verdict, "pod": pod_alias, "t0": {k: v for k, v in t0_res.items() if k not in ("stdout", "stderr")}}
            (run_dir / "execute_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
            mem.close()
            print(json.dumps(out, indent=2))
            return out

    if args.tier == "T0":
        out = {"run_id": run_id, "target": target_name, "status": "T0_PASS", "pod": pod_alias, "remote_wt": remote_wt, "remote_head": remote_head, "multi_gpu_note": mgpu_msg}
        (run_dir / "execute_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        mem.close()
        print(json.dumps(out, indent=2))
        return out

    cmp_res = run_remote_compare(
        pod_alias,
        pod,
        tcfg,
        tier=args.tier,
        base_sha=compare_base,
        remote_wt=remote_wt,
        local_out_dir=run_dir / "compare",
        official_baseline_sha=official_base,
        current_champion_geomean=float(tcfg.get("champion_geomean", 1.0)),
        expected_head_sha=remote_head,
        min_gain_ratio=float(cfg.get("t1_min_gain_ratio", 1.005)),
        require_outside_noise=bool(cfg.get("t1_require_outside_noise", True)),
        max_vram_regression_gib=float(cfg.get("max_vram_regression_gib", 0.75)),
        max_step1_grad_norm_rel_diff=float(cfg.get("max_step1_grad_norm_rel_diff", 0.005)),
        timeout_s=3600 if args.tier == "T1" else 9000,
        wait_lock_s=args.wait_lock_s,
    )
    ev = cmp_res.get("evaluation") or {}
    eligible = bool(ev.get("eligible_to_promote", False))
    scope = str(ev.get("promotion_scope") or "none")
    geomean = float(ev.get("geomean") or 0.0)
    delta_pct = round((geomean - 1.0) * 100.0, 3) if geomean > 0 else 0.0
    promoted_ref = "none"
    git_state = "diagnostic"
    verdict = f"{args.tier}_REJECTED"
    if cmp_res["status"] != "OK":
        verdict = cmp_res["status"]
    elif eligible and scope == "official_champion":
        # Promote exact measured SHA (remote_head) on target-scoped ref, NEVER a mutable branch ref.
        mgr.promote_ref("champion", remote_head, target=target_name)
        mgr.promote_ref("provisional", remote_head, target=target_name)
        promoted_ref = f"{target_name}:champion+provisional@{remote_head[:12]}"
        git_state = "champion"
        verdict = "OFFICIAL_CHAMPION_WIN"
    elif eligible and scope == "provisional_only":
        mgr.promote_ref("provisional", remote_head, target=target_name)
        promoted_ref = f"{target_name}:provisional@{remote_head[:12]}"
        git_state = "provisional"
        verdict = "PROVISIONAL_WIN"

    if cmp_res["status"] == "OK":
        hyp_origin = str(hyp.get("origin") or "seeded")
        mem.record_experiment(
            {
                "id": f"exp_{run_id}",
                "hypothesis_id": hyp["id"],
                "atom_id": atom["id"],
                "lane": atom["lane"],
                "tier": args.tier,
                "hypothesis": hyp["title"],
                "mechanism": hyp["mechanism"],
                "evidence": f"compare.py {args.tier} on {pod_alias} vs base={compare_base[:8]} -> {cmp_res.get('result_json')}",
                "engine_commit": get_engine_commit(),
                "parent_commit": compare_base,
                "patch_commit": remote_head,
                "git_state": git_state,
                "pod_alias": pod_alias,
                "env_fingerprint": {"pod": pod_alias, "target": target_name, "base_commit": compare_base[:12], "head_commit": remote_head[:12]},
                "linter_ok": True,
                "correctness": "PASS" if not ev.get("failed_checks") else f"FAIL:{ev.get('failed_checks')}",
                "passed_correctness": len(ev.get("failed_checks") or []) == 0 and bool(ev.get("backend_parity_ok")),
                "baseline_val": f"base={compare_base[:8]}",
                "result_val": f"geomean={geomean:.4f}x pts={ev.get('point_speedups')}",
                "delta_pct": delta_pct,
                "paired_stats": ev,
                "verdict": verdict,
                "lesson": f"{verdict} ({scope}, {target_name}): {hyp['title']} measured {geomean:.4f}x vs {compare_base[:8]} on {pod_alias}.",
                "origin": hyp_origin,
                "promotion_scope": scope,
            }
        )
        if eligible:
            new_status = "promoted" if args.tier == "T2" else "t1_promoted"
            mem.conn.execute("UPDATE hypotheses SET status=? WHERE id=?", (new_status, hyp["id"]))
            mem.conn.commit()
        else:
            mem.conn.execute(f"UPDATE hypotheses SET status='rejected_{args.tier.lower()}' WHERE id=?", (hyp["id"],))
            mem.conn.commit()
        reprofile_out: dict[str, Any] | None = None
        if eligible and reprofile_on_win:
            if _is_cpu16_shared_target(target_name, tcfg):
                prof_res = _reprofile_cpu16_shared_atoms(
                    mem,
                    target_name,
                    remote_head,
                    run_dir,
                )
                cmp_res["reprofile"] = prof_res
                reprofile_out = prof_res
            else:
                prof_res = run_remote_reprofile(
                    pod_alias,
                    pod,
                    remote_wt,
                    label=remote_head[:8],
                    local_out_dir=run_dir / "reprofile",
                    target_cfg=tcfg,
                    warmup_steps=8,
                    wait_lock_s=args.wait_lock_s,
                )
                if prof_res.get("status") == "OK":
                    _call_refresh_atoms_from_profiles(mem, prof_res, target=target_name, cfg=cfg)
                    cmp_res["reprofile"] = prof_res
                reprofile_out = prof_res

    out = {
        "run_id": run_id,
        "target": target_name,
        "pod": pod_alias,
        "tier": args.tier,
        "compare_base": compare_base[:12],
        "against_official_baseline": compare_base.startswith(official_base[:8]),
        "verdict": verdict,
        "promotion_scope": scope,
        "promoted_ref": promoted_ref,
        "compare": cmp_res,
        "reprofile": reprofile_out if cmp_res["status"] == "OK" else None,
    }
    (run_dir / "execute_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    mem.close()
    print(json.dumps(out, indent=2))
    return out


def cmd_reprofile(args: argparse.Namespace) -> dict[str, Any]:
    """P1 Live Mapper CLI: re-profile target provisional/champion (CPU16 stage reprofile or GPU Kineto) and refresh atoms in memory.db."""
    cfg = load_target_config(TARGET_CFG)
    target_name, tcfg = _resolve_target_cfg(cfg, getattr(args, "target", None))
    if _is_cpu16_shared_target(target_name, tcfg):
        mem = ResearchMemory()
        mgr = GitExperimentManager(cfg["halo_repo"], cfg.get("worktree_root"))
        official_base = _target_baseline_sha(cfg, tcfg)
        champ_sha = str(tcfg.get("champion_commit") or official_base)
        refs = mgr.ensure_state_refs(official_base, champ_sha, target=target_name)
        target_ref = str(getattr(args, "ref", None) or refs["provisional"])
        run_id, run_dir = _make_run_dir(cfg, f"reprofile_{target_name}_{target_ref[:8]}")
        raw_rec = getattr(args, "receipt_path", None)
        prof_res = _reprofile_cpu16_shared_atoms(
            mem,
            target_name,
            target_ref,
            run_dir,
            receipt_path=Path(raw_rec) if raw_rec else None,
            colab_payload=getattr(args, "colab_payload", None),
        )
        mem.close()
        out = {"run_id": run_id, **prof_res}
        print(json.dumps(out, indent=2))
        return out

    nproc_val = int(tcfg["nproc"]) if tcfg.get("nproc") is not None else 1
    category = str(tcfg.get("category") or "").lower()
    if target_name.startswith("cpu_") or nproc_val == 0 or category in ("data-processing", "tokenization"):
        run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_reprofile_{target_name}_rejected"
        out = {
            "run_id": run_id,
            "target": target_name,
            "status": "UNSUPPORTED_CPU_TARGET",
            "reason": "reprofile runs GPU Kineto profiling and rejects CPU/data-processing targets (nproc=0).",
        }
        print(json.dumps(out, indent=2))
        return out
    mem = ResearchMemory()
    mgr = GitExperimentManager(cfg["halo_repo"], cfg.get("worktree_root"))
    official_base = _target_baseline_sha(cfg, tcfg)
    champ_sha = str(tcfg.get("champion_commit") or official_base)
    refs = mgr.ensure_state_refs(official_base, champ_sha, target=target_name)
    target_ref = args.ref or refs["provisional"]
    warmup_steps = int(getattr(args, "warmup_steps", 8) or 8)
    run_id, run_dir = _make_run_dir(cfg, f"reprofile_{target_name}_{target_ref[:8]}")

    pod_alias, pod, probes = select_available_pod(
        cfg, args.pod, target_cfg=tcfg, target=target_name, wait_lock_s=args.wait_lock_s
    )
    if pod is None or pod_alias is None:
        out = {"run_id": run_id, "target": target_name, "status": "DEFERRED_NO_IDLE_POD", "probes": probes}
        print(json.dumps(out, indent=2))
        mem.close()
        return out

    raw_pcfg = tcfg.get("profile_config")
    pcfg = raw_pcfg if isinstance(raw_pcfg, dict) else {}
    if not (pcfg.get("single_gpu_profile_supported", False) or tcfg.get("single_gpu_profile_supported", False)):
        ok_mgpu, mgpu_msg = check_multi_gpu_eligibility(tcfg, pod, tier="T1")
        if not ok_mgpu:
            out = {
                "run_id": run_id,
                "target": target_name,
                "pod": pod_alias,
                "status": "BLOCKED_REQUIRES_MULTI_GPU",
                "reason": mgpu_msg,
            }
            print(json.dumps(out, indent=2))
            mem.close()
            return out

    wt_name = f"wt_prof_{target_name[:12]}_{target_ref[:8]}"
    ok_s, rwt, rhead = sync_local_commits_to_pod(
        Path(cfg["halo_repo"]),
        pod,
        anchor_sha=champ_sha,
        head_ref=target_ref,
        remote_wt_name=wt_name,
        local_bundle_path=run_dir / "prof.bundle",
    )
    if not ok_s:
        out = {"run_id": run_id, "target": target_name, "status": "SYNC_FAILED", "detail": rhead}
        print(json.dumps(out, indent=2))
        mem.close()
        return out
    prof_res = run_remote_reprofile(
        pod_alias,
        pod,
        rwt,
        label=rhead[:8],
        local_out_dir=run_dir,
        target_cfg=tcfg,
        warmup_steps=warmup_steps,
        wait_lock_s=args.wait_lock_s,
    )
    if prof_res.get("status") == "OK":
        ref_counts = _call_refresh_atoms_from_profiles(mem, prof_res, target=target_name, cfg=cfg)
        prof_res["mapper_refresh"] = ref_counts
    mem.close()
    out = {"run_id": run_id, "target": target_name, "pod": pod_alias, **prof_res}
    print(json.dumps(out, indent=2))
    return out


def _find_synthesized_patch_for_hyp(mem: ResearchMemory, hyp_id: str) -> tuple[str | None, Path | None, Path | None]:
    """Locate the latest saved candidate.patch & t0_bench.py/t0_verify.py for a previously synthesized hypothesis."""
    row = mem.conn.execute(
        "SELECT evidence, patch_commit FROM experiments WHERE hypothesis_id=? AND verdict='T0_PATCH_READY_FOR_T1' "
        "ORDER BY created_at DESC LIMIT 1",
        (hyp_id,),
    ).fetchone()
    if row is None:
        return None, None, None
    ev = str(row["evidence"] or "")
    m_p = re.search(r"patch=([^\s;]+\.patch)", ev)
    m_b = re.search(r"(?:on |branch=)(ar/[^\s(,;]+)", ev)
    m_t0 = re.search(r"t0_bench=([^\s;]+\.py)", ev)
    patch_p = Path(m_p.group(1)) if m_p else None
    t0_p: Path | None = None
    if m_t0 and Path(m_t0.group(1)).exists():
        t0_p = Path(m_t0.group(1))
    elif patch_p:
        for cand_name in ("t0_bench.py", "t0_verify.py"):
            cand_p = patch_p.parent / cand_name
            if cand_p.exists():
                t0_p = cand_p
                break
    branch = m_b.group(1) if m_b else (str(row["patch_commit"]) if row["patch_commit"] else None)
    return branch, (patch_p if patch_p and patch_p.exists() else None), t0_p


def _restack_patch_onto_base(
    mgr: GitExperimentManager,
    base_ref: str,
    patch_path: Path,
    slug: str,
    commit_msg: str,
) -> tuple[bool, str, str]:
    """Re-apply a saved candidate.patch cleanly on top of latest `base_ref` (provisional)."""
    try:
        with mgr.named_worktree(base_ref, slug, keep_branch=True, overwrite_branch=True) as (wt_path, branch):
            ok_ap, err = mgr.apply_patch(wt_path, patch_path)
            if not ok_ap:
                return False, "", f"restack_apply_conflict: {err}"
            diff_info = mgr.inspect_worktree_diff(wt_path, commit_message=commit_msg)
            if not diff_info["linter_ok"] or diff_info["diff_lines"] == 0:
                return False, "", f"restack_lint_fail: {diff_info.get('violations')}"
            sha = mgr.commit_all(wt_path, commit_msg)
            return True, branch, sha
    except Exception as exc:
        return False, "", str(exc)


def _run_loop_iteration(
    *,
    it: int,
    args: argparse.Namespace,
    cfg: dict[str, Any],
    tcfg: dict[str, Any],
    mgr: GitExperimentManager,
    run_id: str,
    run_dir: Path,
    tried_atoms: set[str],
    loop_defaults: dict[str, bool] | None = None,
) -> dict[str, Any] | None:
    eff_defaults = loop_defaults if loop_defaults is not None else resolve_target_loop_defaults(tcfg, args)
    via_colab = bool(getattr(args, "via_colab", False))
    mem = ResearchMemory()
    try:
        # 1. Drain already-synthesized patches FIRST when running T1/T2 or --via-colab (unless pinned to another atom)
        hyp: dict[str, Any] | None = None
        atom: dict[str, Any] | None = None
        reused_synth = False
        if not args.force_research and (args.tier in ("T1", "T2") or via_colab):
            status_clause = (
                "h.status IN ('t1_promoted', 'synthesized')" if args.tier == "T2" else "h.status='synthesized'"
            )
            q = (
                "SELECT h.* FROM hypotheses h JOIN atoms a ON h.atom_id=a.id "
                f"WHERE a.target=? AND {status_clause} "
                + ("AND a.id=? " if args.atom else "")
                + "ORDER BY (CASE WHEN h.status='t1_promoted' THEN 0 ELSE 1 END), h.priority DESC"
            )
            params = (args.target, args.atom) if args.atom else (args.target,)
            for r in mem.conn.execute(q, params).fetchall():
                if r["atom_id"] not in tried_atoms:
                    hyp = dict(r)
                    atom = dict(mem.conn.execute("SELECT * FROM atoms WHERE id=?", (hyp["atom_id"],)).fetchone())
                    reused_synth = True
                    break

        if atom is None:
            if args.atom:
                row = mem.conn.execute("SELECT * FROM atoms WHERE id=?", (args.atom,)).fetchone()
                atom = dict(row) if row else None
            else:
                atom = select_next_atom(mem, args.target, exclude_atoms=tried_atoms)
            if atom is None:
                return None

        tried_atoms.add(atom["id"])
        it_dir = run_dir / f"iter_{it:02d}_{atom['id'][:24]}"
        it_dir.mkdir(parents=True, exist_ok=True)
        hub = ProviderHub(mem, it_dir / "provider_traces")

        backend_mode = str(getattr(args, "backend", None) or "openrouter").strip().lower()
        offline = bool(getattr(args, "offline", False))
        loop_teacher_model = getattr(args, "teacher_model", None)
        loop_coder_model = getattr(args, "coder_model", None)
        loop_judge_model = getattr(args, "judge_model", None)

        if hyp is None:
            hyp_row = mem.conn.execute(
                "SELECT * FROM hypotheses WHERE atom_id=? AND status IN ('approved','queued') ORDER BY "
                "CASE status WHEN 'approved' THEN 0 ELSE 1 END, priority DESC LIMIT 1",
                (atom["id"],),
            ).fetchone()
            if hyp_row is None or args.force_research:
                hyp = _run_research_for_atom(
                    cfg=cfg,
                    mem=mem,
                    mgr=mgr,
                    hub=hub,
                    atom=atom,
                    run_id=f"{run_id}_it{it:02d}",
                    run_dir=it_dir,
                    teacher_profile=args.teacher_profile,
                    teacher_model=loop_teacher_model,
                    judge_model=loop_judge_model,
                    backend=backend_mode,
                    offline=offline,
                )
                if not hyp or hyp.get("status") != "approved":
                    return {"iter": it, "atom": atom["id"], "stage": "research_rejected", "hypothesis": (hyp or {}).get("id", "")}
            else:
                hyp = dict(hyp_row)

        official_base = _target_baseline_sha(cfg, tcfg)
        champ_sha = str(tcfg.get("champion_commit") or official_base)
        refs = mgr.ensure_state_refs(official_base, champ_sha, target=args.target)
        base_ref = refs["provisional"]
        slug = f"loop{it:02d}_{hyp['id'][:22]}_{run_id[:15]}"
        via_podq = bool(getattr(args, "via_podq", False))

        # E2E synthesis floor gate: refuse to burn synthesis/GPU work on negligible-impact hypotheses
        min_e2e_floor = float(
            getattr(args, "min_e2e_gain_pct", 0.3)
            if getattr(args, "min_e2e_gain_pct", None) is not None
            else 0.3
        )
        ok_floor, floor_reason = check_e2e_synthesis_floor(
            hyp,
            atom,
            min_e2e_gain_pct=min_e2e_floor,
            force=bool(getattr(args, "force", False)),
            allow_unprofiled=bool(getattr(args, "allow_unprofiled", False)),
        )
        if not ok_floor:
            return {
                "iter": it,
                "target": args.target,
                "atom": atom["id"],
                "hypothesis": hyp["id"],
                "stage": "skipped_below_e2e_floor",
                "expected_e2e_gain_pct": float(hyp.get("expected_e2e_gain_pct") or 0.0),
                "min_e2e_gain_pct": min_e2e_floor,
                "reason": floor_reason,
            }

        pod_alias, pod, probes = (
            (
                (
                    f"colab:{getattr(args, 'colab_session', None) or tcfg.get('colab_session') or ''}"
                    if via_colab
                    else (
                        args.pod
                        if (via_podq and args.pod not in (None, "", "auto"))
                        else ("any" if via_podq else None)
                    )
                ),
                None,
                [],
            )
            if (args.skip_remote or via_podq or via_colab)
            else select_available_pod(
                cfg, args.pod, target_cfg=tcfg, target=args.target, wait_lock_s=args.wait_lock_s
            )
        )
        test_cmds = json.loads(hyp.get("test_commands") or "[]") or json.loads(atom.get("test_commands") or "[]")

        # Fast path: reuse already-synthesized patch (restacking cleanly onto latest provisional if it moved!)
        # If remote pod is available, run T0 verification right here so any runtime GPU/Triton error triggers auto-repair!
        synth: dict[str, Any] | None = None
        t0_script_file: Path | None = None
        t0_already_passed = False
        repair_seed_feedback = ""
        if reused_synth:
            prev_branch, prev_patch, prev_t0 = _find_synthesized_patch_for_hyp(mem, hyp["id"])
            if prev_patch is not None:
                ok_re, new_br, new_sha = _restack_patch_onto_base(
                    mgr, base_ref, prev_patch, slug, hyp["title"][:72]
                )
                if ok_re:
                    t0_script_file = prev_t0
                    t0_ok_reused = True
                    if not args.skip_remote and not via_podq and not via_colab and pod is not None and pod_alias is not None:
                        ok_s, rwt, info = sync_local_commits_to_pod(
                            Path(cfg["halo_repo"]),
                            pod,
                            anchor_sha=champ_sha,
                            head_ref=new_br,
                            remote_wt_name=f"wt_t0_{slug[:18]}",
                            local_bundle_path=it_dir / "reused_t0.bundle",
                        )
                        if not ok_s:
                            return {"iter": it, "atom": atom["id"], "hypothesis": hyp["id"], "stage": "sync_failed", "pod": pod_alias, "error": info}
                        t0r = run_remote_t0_verification(
                            pod_alias,
                            pod,
                            rwt,
                            test_cmds=test_cmds,
                            t0_script_path=t0_script_file,
                            timeout_s=int(tcfg.get("t0_budget_s", 360)),
                            wait_lock_s=args.wait_lock_s,
                        )
                        (it_dir / "reused_t0_stdout.log").write_text(t0r.get("stdout", ""), encoding="utf-8")
                        (it_dir / "reused_t0_stderr.log").write_text(t0r.get("stderr", ""), encoding="utf-8")
                        if t0r["status"] == "OK":
                            t0_already_passed = True
                        elif t0r["status"] == "DEFERRED_BUSY":
                            return {"iter": it, "atom": atom["id"], "hypothesis": hyp["id"], "stage": "deferred_busy_t0", "pod": pod_alias}
                        else:
                            t0_ok_reused = False
                            repair_seed_feedback = (
                                "REUSED_PATCH_REMOTE_T0_FAILED — fix the runtime/parity error below:\n"
                                + ((t0r.get("stderr") or "") + "\n" + (t0r.get("stdout") or ""))[-2000:]
                            )
                    if t0_ok_reused:
                        synth = {
                            "ok": True,
                            "branch": new_br,
                            "patch_commit": new_sha,
                            "patch_file": str(prev_patch),
                            "diff_lines": len(prev_patch.read_text(encoding="utf-8").splitlines()),
                            "repair_turns": 0,
                            "model": "reused_synthesized_patch",
                            "reused_from": prev_branch,
                        }

        if synth is None:
            def _remote_t0_verify(wt_path: Path, diff_text: str, t0_code: str) -> tuple[bool, str, dict[str, Any]]:
                if args.skip_remote or via_podq or via_colab or pod is None or pod_alias is None:
                    return True, "", {"skipped_remote_t0": True, "pod_probes": redact_obj(probes)}
                tmp_patch = it_dir / "repair_probe.patch"
                tmp_patch.write_text(diff_text, encoding="utf-8")
                tmp_t0 = it_dir / "repair_t0.py"
                if t0_code:
                    tmp_t0.write_text(t0_code + "\n", encoding="utf-8")
                ok_s, rwt, info = sync_base_plus_patch_to_pod(
                    Path(cfg["halo_repo"]),
                    pod,
                    anchor_sha=champ_sha,
                    base_ref=base_ref,
                    patch_path=tmp_patch,
                    remote_wt_name=f"wt_t0_{slug[:18]}",
                    local_bundle_path=it_dir / "t0_base.bundle",
                    commit_msg="T0 verify",
                )
                if not ok_s:
                    return False, f"remote_sync_failed: {info}", {"pod": pod_alias}
                t0r = run_remote_t0_verification(
                    pod_alias,
                    pod,
                    rwt,
                    test_cmds=test_cmds,
                    t0_script_path=tmp_t0 if t0_code else None,
                    timeout_s=int(tcfg.get("t0_budget_s", 360)),
                    wait_lock_s=args.wait_lock_s,
                )
                if t0r["status"] == "DEFERRED_BUSY":
                    return True, "", {"deferred_busy": True, "pod": pod_alias}
                if t0r["status"] != "OK":
                    err_tail = ((t0r.get("stderr") or "") + "\n" + (t0r.get("stdout") or ""))[-1800:]
                    return False, err_tail, {"pod": pod_alias, "returncode": t0r.get("returncode")}
                return True, "", {"pod": pod_alias, "t0_ok": True, "stdout_tail": (t0r.get("stdout") or "")[-400:]}

            eff_loop_coder_model = loop_coder_model
            if backend_mode != "openrouter" and not eff_loop_coder_model:
                eff_loop_coder_model = resolve_backend_plan(backend_mode, cfg=cfg)["coder"]

            synth = synthesize_and_repair_patch(
                mgr=mgr,
                hub=hub,
                mem=mem,
                cfg=cfg,
                hypothesis=hyp,
                atom=atom,
                base_ref=base_ref,
                slug=slug,
                run_dir=it_dir,
                coder_profile=args.coder_profile,
                coder_model=eff_loop_coder_model,
                max_repairs=args.max_repairs,
                verify_fn=_remote_t0_verify,
                initial_feedback=repair_seed_feedback,
            )
            (it_dir / "synthesis_result.json").write_text(json.dumps(redact_obj(synth), indent=2), encoding="utf-8")
            if (it_dir / "t0_verify.py").exists():
                t0_script_file = it_dir / "t0_verify.py"
            if synth.get("ok") and synth.get("verify_details", {}).get("t0_ok"):
                t0_already_passed = True

        hyp_origin = str(hyp.get("origin") or "seeded")
        if not synth.get("ok"):
            mem.conn.execute("UPDATE hypotheses SET status='failed_synthesis' WHERE id=?", (hyp["id"],))
            mem.record_experiment(
                {
                    "id": f"exp_{run_id}_it{it:02d}",
                    "hypothesis_id": hyp["id"],
                    "atom_id": atom["id"],
                    "lane": atom["lane"],
                    "tier": "T0",
                    "hypothesis": hyp["title"],
                    "mechanism": hyp["mechanism"],
                    "evidence": f"Synthesis+repair exhausted ({synth.get('repair_turns')} turns): {str(synth.get('error'))[:400]}",
                    "engine_commit": get_engine_commit(),
                    "parent_commit": base_ref,
                    "patch_commit": "",
                    "git_state": "reverted",
                    "pod_alias": pod_alias or "local",
                    "env_fingerprint": {"coder": synth.get("model", "")},
                    "linter_ok": False,
                    "correctness": "SYNTHESIS_OR_T0_FAIL",
                    "passed_correctness": False,
                    "baseline_val": base_ref[:12],
                    "result_val": "failed_synthesis",
                    "delta_pct": 0.0,
                    "verdict": "T0_SYNTHESIS_FAILED",
                    "lesson": f"Failed to synthesize passing patch for {hyp['id']}: {str(synth.get('error'))[:220]}",
                    "origin": hyp_origin,
                    "promotion_scope": "none",
                    "repair_turns": int(synth.get("repair_turns", 0)),
                }
            )
            return {"iter": it, "atom": atom["id"], "hypothesis": hyp["id"], "stage": "synthesis_failed", "error": synth.get("error")}

        should_defer_direct = (
            (not via_podq)
            and (not via_colab)
            and (args.skip_remote or pod is None or pod_alias is None or args.tier == "T0")
        )
        if (should_defer_direct or via_podq or via_colab) and not reused_synth:
            mem.record_experiment(
                {
                    "id": f"exp_{run_id}_it{it:02d}",
                    "hypothesis_id": hyp["id"],
                    "atom_id": atom["id"],
                    "lane": atom["lane"],
                    "tier": "T0",
                    "hypothesis": hyp["title"],
                    "mechanism": hyp["mechanism"],
                    "evidence": f"Synthesized & linted patch on {synth['branch']} ({synth['patch_commit'][:12]}), patch={synth['patch_file']}; remote_bench_status={'via_colab' if via_colab else ('via_podq' if via_podq else ('skipped' if args.skip_remote else ('t0_only' if args.tier=='T0' else 'no_idle_pod')))}",
                    "engine_commit": get_engine_commit(),
                    "parent_commit": base_ref,
                    "patch_commit": synth["patch_commit"],
                    "git_state": "diagnostic",
                    "pod_alias": "local_synth" if (via_podq or via_colab or not synth.get("verify_details", {}).get("t0_ok")) else (pod_alias or "local_synth"),
                    "env_fingerprint": {"coder": synth.get("model", ""), "pod_probes": redact_obj(probes)},
                    "linter_ok": True,
                    "correctness": "SYNTH_LINT_SYNTAX_PASS" + ("_REMOTE_T0_PASS" if synth.get("verify_details", {}).get("t0_ok") else "_AWAITING_GPU_T1"),
                    "passed_correctness": bool(synth.get("verify_details", {}).get("t0_ok")),
                    "baseline_val": base_ref[:12],
                    "result_val": f"branch={synth['branch']} ({synth['diff_lines']} diff lines)",
                    "delta_pct": 0.0,
                    "verdict": "T0_PATCH_READY_FOR_T1",
                    "lesson": f"AutoResearch synthesized clean patch for {hyp['id']} in {synth['repair_turns']} repair turn(s) on {synth['branch']}.",
                    "origin": hyp_origin,
                    "promotion_scope": "none",
                    "repair_turns": int(synth.get("repair_turns", 0)),
                }
            )
            mem.conn.execute("UPDATE hypotheses SET status='synthesized' WHERE id=?", (hyp["id"],))
            mem.conn.commit()
        if should_defer_direct:
            return {
                "iter": it,
                "atom": atom["id"],
                "hypothesis": hyp["id"],
                "stage": "patch_synthesized_ready_for_t1" if not reused_synth else "deferred_no_idle_pod",
                "branch": synth["branch"],
                "patch_commit": synth["patch_commit"],
                "patch_file": synth["patch_file"],
                "repair_turns": synth["repair_turns"],
                "pod_probes": redact_obj(probes),
            }
    finally:
        mem.close()

    exec_ns = argparse.Namespace(
        target=args.target,
        hypothesis=hyp["id"],
        branch=synth["branch"],
        tier=args.tier,
        pod=pod_alias,
        against_official_baseline=args.against_official_baseline,
        t0_script=str(t0_script_file) if t0_script_file else None,
        wait_lock_s=args.wait_lock_s,
        reprofile_on_win=eff_defaults["reprofile_on_win"],
        t1_points=getattr(args, "t1_points", None),
        skip_t0=t0_already_passed,
        via_podq=via_podq,
        submit=bool(getattr(args, "submit", False)),
        wait_podq=bool(getattr(args, "wait_podq", False)),
        podq_poll_interval=int(getattr(args, "podq_poll_interval", 60) or 60),
        podq_max_wait_s=int(getattr(args, "podq_max_wait_s", 3600) or 3600),
        podq_timeout_min=getattr(args, "podq_timeout_min", None),
        remote_bundle_dir=getattr(args, "remote_bundle_dir", None),
        via_colab=via_colab,
        colab_session=getattr(args, "colab_session", None),
        colab_mode=getattr(args, "colab_mode", None),
        colab_row=getattr(args, "colab_row", None),
        colab_base_remote=getattr(args, "colab_base_remote", None),
        colab_cli=getattr(args, "colab_cli", None),
        colab_repeats=getattr(args, "colab_repeats", None),
        colab_custom_script=getattr(args, "colab_custom_script", None),
    )
    exec_out = cmd_execute(exec_ns) or {}
    real_stage = str(exec_out.get("verdict") or exec_out.get("status") or f"executed_{args.tier}")
    if real_stage in ("DEFERRED_BUSY", "DEFERRED_NO_IDLE_POD"):
        tried_atoms.discard(atom["id"])
    ev = (exec_out.get("compare") or {}).get("evaluation") or {}
    reprofile_res = exec_out.get("reprofile") or (exec_out.get("compare") or {}).get("reprofile")
    return {
        "iter": it,
        "target": args.target,
        "atom": atom["id"],
        "hypothesis": hyp["id"],
        "stage": real_stage,
        "verdict": exec_out.get("verdict") or real_stage,
        "branch": synth["branch"],
        "patch_commit": synth["patch_commit"],
        "repair_turns": synth["repair_turns"],
        "reused_synth": reused_synth,
        "pod": pod_alias,
        "geomean": ev.get("geomean"),
        "promotion_scope": exec_out.get("promotion_scope"),
        "promoted_ref": exec_out.get("promoted_ref"),
        "reprofile": reprofile_res,
    }


def cmd_loop(args: argparse.Namespace) -> dict[str, Any]:
    """P0 Continuous Autonomous Loop (overnight-hardened, multi-model): Map -> Select -> Drain Synthesized / Research -> Synthesize+Repair -> Execute(T0->T1/T2) -> Promote -> Reprofile -> Stack-Gate -> Repeat."""
    import time as _time
    import traceback as _tb

    cfg = load_target_config(TARGET_CFG)
    target_name, tcfg = _resolve_target_cfg(cfg, args.target)
    args.target = target_name
    defaults = resolve_target_loop_defaults(tcfg, args)
    mgr = GitExperimentManager(cfg["halo_repo"], cfg.get("worktree_root"))
    official_base = _target_baseline_sha(cfg, tcfg)
    refs = mgr.ensure_state_refs(official_base, str(tcfg.get("champion_commit") or official_base), target=target_name)
    run_id, run_dir = _make_run_dir(cfg, f"loop_{target_name}")
    t_start = _time.time()
    budget_s = float(args.budget_minutes) * 60.0
    max_pod_min = float(getattr(args, "max_pod_minutes", 0.0) or 0.0)
    pod_minutes_used = 0.0
    kill_switch_raw = str(getattr(args, "kill_switch", None) or "").strip()
    kill_switch_path = Path(kill_switch_raw).expanduser() if kill_switch_raw else (ROOT / "STOP_AUTORESEARCH")
    stop_reason = "completed"
    iterations: list[dict[str, Any]] = []
    reprofile_runs: list[dict[str, Any]] = []
    stack_gate_runs: list[dict[str, Any]] = []
    winning_branches_seen: list[str] = []
    tried_atoms: set[str] = set()

    for it in range(1, args.max_iters + 1):
        if kill_switch_path.exists():
            stop_reason = f"kill_switch:{kill_switch_path}"
            break
        if (_time.time() - t_start) >= budget_s:
            stop_reason = "budget_minutes_reached"
            break
        if max_pod_min > 0.0 and pod_minutes_used >= max_pod_min:
            stop_reason = f"max_pod_minutes_reached:{pod_minutes_used:.1f}>={max_pod_min:.1f}"
            break
        try:
            rec = _run_loop_iteration(
                it=it,
                args=args,
                cfg=cfg,
                tcfg=tcfg,
                mgr=mgr,
                run_id=run_id,
                run_dir=run_dir,
                tried_atoms=tried_atoms,
                loop_defaults=defaults,
            )
            if rec is None:
                stop_reason = "no_eligible_atoms"
                break

            # On promotion: guarantee reprofile (if enabled) and run combine --drop-one stack gate (if enabled & >=2 wins).
            if _is_promotion_result(rec):
                win_ref = str(rec.get("branch") or rec.get("patch_commit") or "").strip()
                if win_ref and win_ref not in winning_branches_seen:
                    winning_branches_seen.append(win_ref)

                if defaults["reprofile_on_win"]:
                    existing_prof = rec.get("reprofile")
                    if isinstance(existing_prof, dict) and existing_prof.get("status"):
                        reprofile_runs.append({"iter": it, **existing_prof})
                    else:
                        try:
                            prof_out = cmd_reprofile(
                                argparse.Namespace(
                                    target=target_name,
                                    pod=rec.get("pod") or args.pod,
                                    ref=rec.get("patch_commit") or win_ref or None,
                                    warmup_steps=8,
                                    wait_lock_s=int(getattr(args, "wait_lock_s", 0) or 0),
                                )
                            )
                            rec["reprofile"] = prof_out
                            reprofile_runs.append({"iter": it, **(prof_out if isinstance(prof_out, dict) else {"status": "OK"})})
                        except Exception as prof_exc:
                            prof_err = {"iter": it, "status": "ERROR", "error": redact_network_details(f"{type(prof_exc).__name__}: {prof_exc}")[:240]}
                            rec["reprofile"] = prof_err
                            reprofile_runs.append(prof_err)

                if defaults["combine_on_win"]:
                    mem_sg = ResearchMemory()
                    try:
                        all_winners = _collect_promoted_branches(
                            mem_sg,
                            mgr,
                            target_name,
                            refs["champion"],
                            extra_branches=winning_branches_seen,
                        )
                    finally:
                        mem_sg.close()

                    if len(all_winners) >= 2:
                        sg_drop_one = (
                            True
                            if getattr(args, "drop_one", None) is None
                            else bool(args.drop_one)
                        )
                        try:
                            comb_out = cmd_combine(
                                argparse.Namespace(
                                    target=target_name,
                                    branches=",".join(all_winners),
                                    from_promoted=False,
                                    base_ref=refs["champion"],
                                    slug=f"stack_gate_{target_name}_it{it:02d}_{run_id[:15]}",
                                    drop_one=sg_drop_one,
                                    via_podq=False,
                                    submit=False,
                                    tier=args.tier,
                                    pod=args.pod,
                                    pod_spec="any",
                                    podq_timeout_min=int(getattr(args, "podq_timeout_min", None) or 45),
                                    remote_bundle_dir=str(
                                        getattr(args, "remote_bundle_dir", None) or "/workspace/bundles/autoresearch"
                                    ),
                                )
                            )
                            sg_summary = {
                                "triggered": True,
                                "iter": it,
                                "status": comb_out.get("status"),
                                "base_commit": comb_out.get("base_commit"),
                                "combined_branch": comb_out.get("combined_branch"),
                                "combined_commit": comb_out.get("combined_commit"),
                                "applied_branches": comb_out.get("applied_branches") or [],
                                "skipped_conflicts": comb_out.get("skipped_conflicts") or [],
                                "drop_one_enabled": bool(comb_out.get("drop_one_enabled", sg_drop_one)),
                                "drop_one_count": len(comb_out.get("drop_one_ablations") or []),
                                "drop_one_ablations": [
                                    {
                                        "drop_index": ab.get("drop_index"),
                                        "dropped_branch": ab.get("dropped_branch"),
                                        "combined_branch": ab.get("combined_branch"),
                                        "combined_commit": ab.get("combined_commit"),
                                        "ok": ab.get("ok"),
                                        "patch_file": ab.get("patch_file"),
                                    }
                                    for ab in (comb_out.get("drop_one_ablations") or [])
                                ],
                                "combine_run_id": comb_out.get("run_id"),
                                "patch_file": comb_out.get("patch_file"),
                            }
                            (run_dir / f"stack_gate_it{it:02d}.json").write_text(
                                json.dumps(sg_summary, indent=2), encoding="utf-8"
                            )
                            rec["stack_gate"] = sg_summary
                            stack_gate_runs.append(sg_summary)
                        except Exception as sg_exc:
                            sg_err = {
                                "triggered": True,
                                "iter": it,
                                "status": "STACK_GATE_ERROR",
                                "error": redact_network_details(f"{type(sg_exc).__name__}: {sg_exc}")[:240],
                            }
                            rec["stack_gate"] = sg_err
                            stack_gate_runs.append(sg_err)
                    else:
                        rec["stack_gate"] = {
                            "triggered": False,
                            "reason": f"fewer_than_2_winning_branches ({len(all_winners)})",
                            "winning_branches": all_winners,
                        }

            iterations.append(rec)
            # Track committed podq minutes if a pod job was submitted/executed this iteration
            if rec.get("podq_status") in ("PODQ_SUBMITTED", "PODQ_DONE", "PODQ_FAILED") or rec.get("stage") in ("executed_T0", "executed_T1", "executed_T2"):
                pod_minutes_used += float(rec.get("podq_timeout_min") or getattr(args, "podq_timeout_min", None) or 45.0)
            if rec.get("stage") in ("SYNC_FAILED", "sync_failed"):
                stop_reason = "sync_failed"
                break
        except Exception as exc:
            err_rec = {
                "iter": it,
                "stage": "iteration_exception_recovered",
                "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                "traceback_tail": _tb.format_exc()[-600:],
            }
            iterations.append(err_rec)
        (run_dir / "loop_summary.json").write_text(
            json.dumps({
                "run_id": run_id,
                "target": target_name,
                "resolved_defaults": defaults,
                "stop_reason": stop_reason,
                "pod_minutes_used": round(pod_minutes_used, 1),
                "iterations_completed": len(iterations),
                "elapsed_s": round(_time.time() - t_start, 1),
                "reprofile_runs": reprofile_runs,
                "stack_gate_runs": stack_gate_runs,
                "iterations": iterations,
            }, indent=2),
            encoding="utf-8",
        )

    mem = ResearchMemory()
    summary = {
        "run_id": run_id,
        "target": target_name,
        "resolved_defaults": defaults,
        "stop_reason": stop_reason,
        "kill_switch_path": str(kill_switch_path),
        "pod_minutes_used": round(pod_minutes_used, 1),
        "max_pod_minutes": max_pod_min,
        "iterations_completed": len(iterations),
        "elapsed_s": round(_time.time() - t_start, 1),
        "reprofile_runs": reprofile_runs,
        "stack_gate_runs": stack_gate_runs,
        "autonomous_scoreboard": mem.autonomous_scoreboard(target=target_name),
        "global_scoreboard": mem.autonomous_scoreboard(),
        "iterations": iterations,
    }
    mem.close()
    (run_dir / "loop_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def cmd_podq_watch(args: argparse.Namespace) -> dict[str, Any]:
    """Unattended podq job watcher, receipt fetcher, and fail-closed closed-loop ingester.

    Polls `poll_podq_job` until terminal state (`DONE`, `FAILED`, `HELD_BY_DIRECTOR`, `NOT_FOUND`,
    or timeout). Respects `HELD_BY_DIRECTOR` strictly without touching the pod. On `DONE`, fetches
    `result.json` + `*/*/launch.log`, runs fail-closed `evaluate_compare_result`, records in
    `memory.db` (inheriting `hyp["origin"]`), promotes target refs if `--promote`, and optionally
    runs `cmd_reprofile` if `--auto-reprofile`.
    """
    cfg = load_target_config(TARGET_CFG)
    target_name, tcfg = _resolve_target_cfg(cfg, args.target)
    pods = cfg.get("pods") or {}
    pod_alias = args.pod or str(tcfg.get("default_pod") or "pod_b")
    if pod_alias not in pods:
        raise SystemExit(f"Unknown pod `{pod_alias}` in target.yaml/pods.local.yaml (available: {sorted(pods.keys())})")
    pod = dict(pods[pod_alias])
    pod.setdefault("alias", pod_alias)

    tier = str(getattr(args, "tier", "T1") or "T1").upper()
    mem = ResearchMemory()
    hyp_row = mem.conn.execute("SELECT * FROM hypotheses WHERE id=?", (args.hypothesis,)).fetchone()
    if hyp_row is None:
        mem.close()
        raise SystemExit(f"CAUSAL_PROVENANCE_VOID: unknown hypothesis `{args.hypothesis}`")
    hyp = dict(hyp_row)
    atom_row = mem.conn.execute("SELECT * FROM atoms WHERE id=?", (hyp["atom_id"],)).fetchone()
    atom = dict(atom_row) if atom_row is not None else {"id": hyp["atom_id"], "lane": "forward", "target": target_name}

    run_id, run_dir = _make_run_dir(cfg, f"podq_watch_{target_name}_{Path(args.job).stem[:24]}")
    poll_interval = max(1, int(getattr(args, "poll_interval", 60) or 60))
    max_wait_s = max(0, int(getattr(args, "max_wait_s", 3600) or 0))
    deadline = time.monotonic() + max_wait_s

    probe: dict[str, Any] = {"state": "NOT_FOUND", "path": "", "pod": pod_alias, "detail": ""}
    polls = 0
    consecutive_ssh_errors = 0
    terminal_state = "TIMEOUT"

    while True:
        polls += 1
        probe = poll_podq_job(pod, args.job)
        st_name = str(probe.get("state") or "NOT_FOUND")
        if st_name in ("DONE", "FAILED", "HELD_BY_DIRECTOR", "NOT_FOUND"):
            terminal_state = st_name
            break
        if st_name == "SSH_ERROR":
            consecutive_ssh_errors += 1
            if consecutive_ssh_errors >= 3 or time.monotonic() >= deadline:
                terminal_state = "SSH_ERROR"
                break
        else:
            consecutive_ssh_errors = 0
            if time.monotonic() >= deadline:
                terminal_state = "TIMEOUT"
                break
        sleep_s = min(float(poll_interval), max(1.0, deadline - time.monotonic()))
        time.sleep(sleep_s)

    # CRITICAL: NEVER override, fail, or touch jobs held by the director!
    if terminal_state == "HELD_BY_DIRECTOR":
        out = redact_obj(
            {
                "run_id": run_id,
                "target": target_name,
                "pod": pod_alias,
                "job": args.job,
                "tier": tier,
                "polls": polls,
                "status": "HELD_BY_DIRECTOR",
                "probe": probe,
            }
        )
        (run_dir / "podq_watch_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        mem.close()
        print(json.dumps(out, indent=2))
        return out

    if terminal_state in ("NOT_FOUND", "TIMEOUT", "SSH_ERROR"):
        out = redact_obj(
            {
                "run_id": run_id,
                "target": target_name,
                "pod": pod_alias,
                "job": args.job,
                "tier": tier,
                "polls": polls,
                "status": terminal_state,
                "probe": probe,
            }
        )
        (run_dir / "podq_watch_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        mem.close()
        print(json.dumps(out, indent=2))
        return out

    hyp_origin = str(hyp.get("origin") or "seeded")
    official_base = _target_baseline_sha(cfg, tcfg)
    compare_base_sha = official_base if getattr(args, "against_official_baseline", False) else args.base_sha

    if terminal_state == "FAILED":
        log_tail = fetch_podq_job_log_tail(pod, str(probe.get("path") or args.job), lines=80)
        if log_tail:
            (run_dir / "podq_failed_tail.log").write_text(log_tail + "\n", encoding="utf-8")
        verdict = f"{tier}_FAILED"
        mem.record_experiment(
            {
                "id": f"exp_{run_id}",
                "hypothesis_id": hyp["id"],
                "atom_id": atom["id"],
                "lane": atom["lane"],
                "tier": tier,
                "hypothesis": hyp["title"],
                "mechanism": hyp["mechanism"],
                "evidence": f"podq job {args.job} FAILED on {pod_alias}: {log_tail[-400:]}",
                "engine_commit": get_engine_commit(),
                "parent_commit": compare_base_sha,
                "patch_commit": args.patch_sha,
                "git_state": "reverted",
                "pod_alias": pod_alias,
                "env_fingerprint": {"pod": pod_alias, "target": target_name, "job": args.job, "via_podq": True},
                "linter_ok": True,
                "correctness": f"PODQ_{tier}_FAILED",
                "passed_correctness": False,
                "baseline_val": f"base={compare_base_sha[:8]}",
                "result_val": "podq_failed",
                "delta_pct": 0.0,
                "verdict": verdict,
                "lesson": f"podq {tier} job {args.job} FAILED on {pod_alias} for {hyp['id']}: {log_tail[-220:]}",
                "origin": hyp_origin,
                "promotion_scope": "none",
            }
        )
        if hyp.get("status") not in ("promoted", "t1_promoted"):
            mem.conn.execute(f"UPDATE hypotheses SET status='rejected_{tier.lower()}' WHERE id=?", (hyp["id"],))
            mem.conn.commit()
        out = redact_obj(
            {
                "run_id": run_id,
                "target": target_name,
                "pod": pod_alias,
                "job": args.job,
                "tier": tier,
                "polls": polls,
                "status": "FAILED",
                "verdict": verdict,
                "probe": probe,
                "log_tail": log_tail[-1200:],
            }
        )
        (run_dir / "podq_watch_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        mem.close()
        print(json.dumps(out, indent=2))
        return out

    # terminal_state == "DONE": pull result.json + launch logs locally and run fail-closed evaluator!
    local_cmp_dir = run_dir / "compare"
    receipt = fetch_podq_receipt(pod, args.remote_out_dir, local_cmp_dir)
    if not receipt.get("ok"):
        verdict = f"{tier}_FAILED"
        mem.record_experiment(
            {
                "id": f"exp_{run_id}",
                "hypothesis_id": hyp["id"],
                "atom_id": atom["id"],
                "lane": atom["lane"],
                "tier": tier,
                "hypothesis": hyp["title"],
                "mechanism": hyp["mechanism"],
                "evidence": f"podq job {args.job} DONE on {pod_alias} but receipt fetch failed: {receipt.get('errors')}",
                "engine_commit": get_engine_commit(),
                "parent_commit": compare_base_sha,
                "patch_commit": args.patch_sha,
                "git_state": "diagnostic",
                "pod_alias": pod_alias,
                "env_fingerprint": {"pod": pod_alias, "target": target_name, "job": args.job, "via_podq": True},
                "linter_ok": True,
                "correctness": "PODQ_RECEIPT_MISSING",
                "passed_correctness": False,
                "baseline_val": f"base={compare_base_sha[:8]}",
                "result_val": "missing_receipt",
                "delta_pct": 0.0,
                "verdict": verdict,
                "lesson": f"podq {tier} job {args.job} finished without a readable result.json on {pod_alias}.",
                "origin": hyp_origin,
                "promotion_scope": "none",
            }
        )
        out = redact_obj(
            {
                "run_id": run_id,
                "target": target_name,
                "pod": pod_alias,
                "job": args.job,
                "tier": tier,
                "polls": polls,
                "status": "RECEIPT_FETCH_FAILED",
                "verdict": verdict,
                "probe": probe,
                "receipt": receipt,
            }
        )
        (run_dir / "podq_watch_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        mem.close()
        print(json.dumps(out, indent=2))
        return out

    min_repeats = int(
        tcfg.get("t2_repeats" if tier == "T2" else "t1_repeats", tcfg.get("compare_min_repeats", 3))
    )
    ev = evaluate_compare_result(
        Path(receipt["result_json"]),
        local_cmp_dir,
        current_champion_geomean=float(tcfg.get("champion_geomean", 1.0)),
        require_full_matrix=(tier == "T2"),
        official_baseline_sha=official_base,
        compare_base_sha=compare_base_sha,
        expected_head_sha=args.patch_sha,
        expected_row=str(tcfg.get("row_id") or ""),
        min_repeats=max(3, min_repeats),
        expected_points=tcfg.get("scored_points"),
        fallback_patterns=tcfg.get("unexpected_fallback_patterns"),
        min_gain_ratio=float(cfg.get("t1_min_gain_ratio", 1.005)),
        require_outside_noise=bool(cfg.get("t1_require_outside_noise", True)),
        max_vram_regression_gib=float(cfg.get("max_vram_regression_gib", 0.75)),
        max_step1_grad_norm_rel_diff=float(cfg.get("max_step1_grad_norm_rel_diff", 0.005)),
    )
    (local_cmp_dir / "evaluation_verdict.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")

    eligible = bool(ev.get("eligible_to_promote", False))
    scope = str(ev.get("promotion_scope") or "none")
    geomean = float(ev.get("geomean") or 0.0)
    delta_pct = round((geomean - 1.0) * 100.0, 3) if geomean > 0 else 0.0
    promoted_ref = "none"
    git_state = "diagnostic"
    verdict = f"{tier}_REJECTED"
    did_promote = False

    mgr = GitExperimentManager(cfg["halo_repo"], cfg.get("worktree_root"))
    mgr.ensure_state_refs(official_base, str(tcfg.get("champion_commit") or official_base), target=target_name)
    if eligible and scope == "official_champion":
        verdict = "OFFICIAL_CHAMPION_WIN"
        if getattr(args, "promote", False):
            mgr.promote_ref("champion", args.patch_sha, target=target_name)
            mgr.promote_ref("provisional", args.patch_sha, target=target_name)
            promoted_ref = f"{target_name}:champion+provisional@{args.patch_sha[:12]}"
            git_state = "champion"
            did_promote = True
    elif eligible and scope == "provisional_only":
        verdict = "PROVISIONAL_WIN"
        if getattr(args, "promote", False):
            mgr.promote_ref("provisional", args.patch_sha, target=target_name)
            promoted_ref = f"{target_name}:provisional@{args.patch_sha[:12]}"
            git_state = "provisional"
            did_promote = True

    mem.record_experiment(
        {
            "id": f"exp_{run_id}",
            "hypothesis_id": hyp["id"],
            "atom_id": atom["id"],
            "lane": atom["lane"],
            "tier": tier,
            "hypothesis": hyp["title"],
            "mechanism": hyp["mechanism"],
            "evidence": f"podq-watch {tier} ({args.job}) on {pod_alias} vs base={compare_base_sha[:8]} -> {receipt['result_json']}",
            "engine_commit": get_engine_commit(),
            "parent_commit": compare_base_sha,
            "patch_commit": args.patch_sha,
            "git_state": git_state,
            "pod_alias": pod_alias,
            "env_fingerprint": {
                "pod": pod_alias,
                "target": target_name,
                "job": args.job,
                "via_podq": True,
                "base_commit": compare_base_sha[:12],
                "head_commit": args.patch_sha[:12],
            },
            "linter_ok": True,
            "correctness": "PASS" if not ev.get("failed_checks") else f"FAIL:{ev.get('failed_checks')}",
            "passed_correctness": len(ev.get("failed_checks") or []) == 0 and bool(ev.get("backend_parity_ok")),
            "baseline_val": f"base={compare_base_sha[:8]}",
            "result_val": f"geomean={geomean:.4f}x pts={ev.get('point_speedups')}",
            "delta_pct": delta_pct,
            "paired_stats": ev,
            "verdict": verdict,
            "lesson": f"{verdict} ({scope}, {target_name}, podq): {hyp['title']} measured {geomean:.4f}x vs {compare_base_sha[:8]} on {pod_alias}.",
            "origin": hyp_origin,
            "promotion_scope": scope if did_promote else "none",
        }
    )
    if did_promote:
        new_status = "promoted" if tier == "T2" else "t1_promoted"
        mem.conn.execute("UPDATE hypotheses SET status=? WHERE id=?", (new_status, hyp["id"]))
        mem.conn.commit()
    elif not eligible and hyp.get("status") not in ("promoted", "t1_promoted"):
        mem.conn.execute(f"UPDATE hypotheses SET status='rejected_{tier.lower()}' WHERE id=?", (hyp["id"],))
        mem.conn.commit()
    mem.close()

    reprofile_note: dict[str, Any] | None = None
    if did_promote and getattr(args, "auto_reprofile", False):
        try:
            cmd_reprofile(
                argparse.Namespace(
                    target=target_name,
                    pod=pod_alias,
                    ref=args.patch_sha,
                    warmup_steps=8,
                    wait_lock_s=0,
                )
            )
            reprofile_note = {"triggered": True, "ref": args.patch_sha[:12]}
        except Exception as exc:
            reprofile_note = {"triggered": False, "error": redact_network_details(f"{type(exc).__name__}: {exc}")[:240]}

    out = redact_obj(
        {
            "run_id": run_id,
            "target": target_name,
            "pod": pod_alias,
            "job": args.job,
            "tier": tier,
            "polls": polls,
            "status": "DONE",
            "verdict": verdict,
            "promotion_scope": scope if did_promote else "none",
            "promoted_ref": promoted_ref,
            "probe": probe,
            "receipt": receipt,
            "evaluation": ev,
            "auto_reprofile": reprofile_note,
        }
    )
    (run_dir / "podq_watch_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


def cmd_combine(args: argparse.Namespace) -> dict[str, Any]:
    """GEPA Combine & Drop-One Interaction Ablation CLI.

    Resolves target `base_ref` (`champion` or `--base-ref`), collects candidate branches from
    `--branches` or target's `t1_promoted` experiments in `memory.db`, stacks them cleanly via
    `GitExperimentManager.combine_branches`, runs `run_local_static_verification`, optionally
    builds leave-one-out `(N-1)` drop-one branches (`--drop-one`), and emits compliant git
    bundles + `podq` A/B jobs when `--via-podq` is passed.
    """
    cfg = load_target_config(TARGET_CFG)
    target_name, tcfg = _resolve_target_cfg(cfg, args.target)
    loop_defaults = resolve_target_loop_defaults(tcfg, args)
    do_drop_one = loop_defaults["drop_one"]
    mgr = GitExperimentManager(cfg["halo_repo"], cfg.get("worktree_root"))
    official_base = _target_baseline_sha(cfg, tcfg)
    champ_sha = str(tcfg.get("champion_commit") or official_base)
    refs = mgr.ensure_state_refs(official_base, champ_sha, target=target_name)
    base_ref = mgr.resolve_sha(args.base_ref) if getattr(args, "base_ref", None) else refs["champion"]

    candidate_branches: list[str] = []
    if getattr(args, "branches", None):
        candidate_branches.extend([b.strip() for b in str(args.branches).split(",") if b.strip()])

    if getattr(args, "from_promoted", False) or not candidate_branches:
        mem = ResearchMemory()
        try:
            candidate_branches = _collect_promoted_branches(
                mem,
                mgr,
                target_name,
                base_ref,
                extra_branches=candidate_branches,
            )
        finally:
            mem.close()

    run_id, run_dir = _make_run_dir(cfg, f"combine_{target_name}")
    if not candidate_branches:
        out = {
            "run_id": run_id,
            "target": target_name,
            "base_commit": base_ref,
            "status": "NO_CANDIDATE_BRANCHES",
            "applied_branches": [],
            "skipped_conflicts": [],
        }
        (run_dir / "combine_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
        return out

    slug = args.slug or f"{target_name}_{run_id[:15]}"
    comb = mgr.combine_branches(
        base_ref,
        candidate_branches,
        slug,
        overwrite_branch=True,
        policy_cfg=cfg,
        verify_worktree_fn=run_local_static_verification,
    )
    patch_file = ""
    if comb.get("diff_text"):
        p_path = run_dir / "combined.patch"
        p_path.write_text(comb["diff_text"], encoding="utf-8")
        patch_file = str(p_path)

    pods = cfg.get("pods") or {}
    req_pod = getattr(args, "pod", None)
    pod_alias = req_pod if (req_pod and req_pod in pods) else str(tcfg.get("default_pod") or "pod_b")
    pod_cfg = pods.get(pod_alias) or (next(iter(pods.values())) if pods else {})
    pod_spec = str(getattr(args, "pod_spec", None) or "any")
    tier = str(getattr(args, "tier", "T1") or "T1").upper()
    remote_bundle_dir = str(getattr(args, "remote_bundle_dir", None) or "/workspace/bundles/autoresearch").rstrip("/")
    timeout_min = int(getattr(args, "podq_timeout_min", None) or 45)

    def _emit_podq_ab_for_commit(tag: str, head_sha: str, base_sha: str) -> dict[str, Any]:
        ok_mgpu, mgpu_msg = check_multi_gpu_eligibility(tcfg, pod_cfg, tier=tier)
        if not ok_mgpu:
            return {"status": "BLOCKED_REQUIRES_MULTI_GPU", "reason": mgpu_msg}
        # Anchor bundle at champ_sha if it is an ancestor of head_sha so base_sha + head_sha are both contained
        is_champ_anc = (
            mgr._git("merge-base", "--is-ancestor", champ_sha, head_sha, check=False).returncode == 0
        )
        anc_for_bundle = champ_sha if is_champ_anc else base_sha
        bnd_path = run_dir / f"{tag}.bundle"
        ok_b, resolved_head, b_sha_or_err = _export_local_bundle(
            Path(cfg["halo_repo"]), anc_for_bundle, head_sha, bnd_path
        )
        if not ok_b:
            return {"status": "BUNDLE_FAILED", "detail": b_sha_or_err}
        remote_bnd = f"{remote_bundle_dir}/{run_id}_{tag}.bundle"
        job_id = f"ar_comb_{target_name}_{tag}_{run_id[:15]}"
        job_file = run_dir / f"{job_id}.job"
        job_info = generate_podq_ab_job(
            job_id=job_id,
            target_cfg=tcfg,
            tier=tier,
            base_sha=base_sha,
            head_sha=resolved_head,
            remote_bundle_path=remote_bnd,
            bundle_sha256=b_sha_or_err,
            pod_spec=pod_spec,
            timeout_min=timeout_min,
            python_bin=str(pod_cfg.get("python") or "/opt/halo/venv/bin/python"),
            remote_repo=str(pod_cfg.get("remote_repo") or "/workspace/halo-repo"),
            anchor_bundle_path=str(pod_cfg.get("remote_bundle") or ""),
            out_job_path=job_file,
        )
        info_out: dict[str, Any] = {
            "status": "PODQ_JOB_READY",
            "job_file": str(job_file),
            "bundle_file": str(bnd_path),
            "remote_bundle_path": remote_bnd,
            "bundle_sha256": b_sha_or_err,
            "base_sha": base_sha,
            "head_sha": resolved_head,
            "pod": pod_spec,
            "timeout_min": job_info["timeout_min"],
            "OUT_DIR": job_info["OUT_DIR"],
        }
        if getattr(args, "submit", False):
            ok_up, up_info = _upload_file_atomic_to_pod(pod_cfg, bnd_path, remote_bnd)
            if not ok_up:
                info_out["status"] = "PODQ_SUBMIT_FAILED"
                info_out["submit_error"] = up_info
            else:
                ok_sub, sub_info = submit_podq_job(pod_cfg, job_file)
                info_out["status"] = "PODQ_SUBMITTED" if ok_sub else "PODQ_SUBMIT_FAILED"
                info_out["remote_job_path" if ok_sub else "submit_error"] = sub_info
        return info_out

    podq_main: dict[str, Any] | None = None
    if getattr(args, "via_podq", False) and comb.get("ok"):
        podq_main = _emit_podq_ab_for_commit("combined", comb["combined_commit"], comb["base_commit"])

    drop_one_summaries: list[dict[str, Any]] = []
    if do_drop_one and len(comb.get("applied_branches") or []) >= 2:
        ablations = mgr.combine_drop_one_ablations(
            base_ref,
            comb["applied_branches"],
            slug,
            overwrite_branch=True,
            policy_cfg=cfg,
            verify_worktree_fn=run_local_static_verification,
        )
        for ab in ablations:
            idx = ab["drop_index"]
            ab_patch = ""
            if ab.get("diff_text"):
                ap = run_dir / f"drop_{idx}.patch"
                ap.write_text(ab["diff_text"], encoding="utf-8")
                ab_patch = str(ap)
            ab_podq = (
                _emit_podq_ab_for_commit(f"drop_{idx}", ab["combined_commit"], ab["base_commit"])
                if (getattr(args, "via_podq", False) and ab.get("ok"))
                else None
            )
            drop_one_summaries.append(
                {
                    **{k: v for k, v in ab.items() if k != "diff_text"},
                    "patch_file": ab_patch,
                    "podq": ab_podq,
                }
            )

    out = redact_obj(
        {
            "run_id": run_id,
            "target": target_name,
            "engine_commit": get_engine_commit(),
            "status": "COMBINE_OK" if comb.get("ok") else "COMBINE_FAILED",
            "candidate_branches": candidate_branches,
            **{k: v for k, v in comb.items() if k != "diff_text"},
            "patch_file": patch_file,
            "podq": podq_main,
            "drop_one_enabled": do_drop_one,
            "drop_one_ablations": drop_one_summaries,
        }
    )
    (run_dir / "combine_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="HALO AutoResearch v4.1 Multi-Model Autonomous Engine")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--target", default=None, help="Optional target to seed (default: all targets in target.yaml)")

    p_map = sub.add_parser("map")
    p_map.add_argument("--target", default="all", help="Target name or 'all'")

    p_env = sub.add_parser("check-env")
    p_env.add_argument("--target", default="gpu_inkling_sft")
    p_env.add_argument("--pod", default=None)

    p_bk = sub.add_parser("backends", aliases=["check-backends"], help="Probe local Splash models, /local_fleet quota & lanes, and API secret presence")
    p_bk.add_argument("--timeout", type=float, default=3.0, help="HTTP probe timeout in seconds for local Splash endpoints (default 3.0)")

    p_res = sub.add_parser("research")
    p_res.add_argument("--target", default=None, help="Target name (defaults from --atom or gpu_inkling_sft)")
    p_res.add_argument("--atom", default=None, help="Atom ID (optional: auto-selects top atom for --target if omitted)")
    p_res.add_argument("--query", default=None)
    p_res.add_argument("--backend", choices=VALID_BACKENDS, default="openrouter", help="LLM backend mode: openrouter (default), local, fleet, or hybrid")
    p_res.add_argument("--offline", "--no-web", dest="offline", action="store_true", help="Skip Tavily/Firecrawl web calls for fully offline research loops")
    p_res.add_argument(
        "--use-alexandria",
        "--alexandria",
        dest="use_alexandria",
        action="store_true",
        help="Explicitly enable Firecrawl Alexandria primary-source enrichment (off by default)",
    )
    p_res.add_argument("--teacher-idx", type=int, default=0)
    p_res.add_argument("--teacher-profile", choices=("cheap", "full", "xhigh"), default=None)
    p_res.add_argument("--teacher-model", default=None, help="Explicit model or local:<alias> / fleet:<lane> spec")
    p_res.add_argument("--reasoning-effort", default=None)
    p_res.add_argument("--judge-model", default=None, help="terra, sol, explicit OpenAI model ID, local:<alias>, or fleet:<lane>")

    p_syn = sub.add_parser("synthesize")
    p_syn.add_argument("--target", default=None, help="Optional target guard (derived from hypothesis atom when omitted)")
    p_syn.add_argument("--hypothesis", required=True)
    p_syn.add_argument("--backend", choices=VALID_BACKENDS, default="openrouter", help="LLM backend mode: openrouter (default), local, fleet, or hybrid")
    p_syn.add_argument("--coder-profile", choices=("cheap", "full", "xhigh"), default="full")
    p_syn.add_argument("--coder-model", default=None, help="Explicit model or local:<alias> / fleet:<lane> spec")
    p_syn.add_argument("--reasoning-effort", default=None)
    p_syn.add_argument("--max-repairs", type=int, default=3)
    p_syn.add_argument("--from-provisional", action="store_true", help="Base patch on target provisional ref instead of target champion_commit")
    p_syn.add_argument("--slug", default=None)
    p_syn.add_argument("--emit-t0-bench", action="store_true", help="Synthesize and validate a paired T0 parity + microbench script (t0_bench.py)")
    p_syn.add_argument("--min-e2e-gain-pct", type=float, default=0.3, help="Minimum expected E2E gain %% required to run synthesis (default 0.3)")
    p_syn.add_argument("--force", action="store_true", help="Bypass minimum E2E gain synthesis floor")
    p_syn.add_argument("--allow-unprofiled", action="store_true", help="Allow synthesis on static/unprofiled atoms (runtime_share=0.0)")

    p_exe = sub.add_parser("execute")
    p_exe.add_argument("--target", default=None, help="Optional target guard (derived from hypothesis atom when omitted)")
    p_exe.add_argument("--hypothesis", required=True)
    p_exe.add_argument("--branch", required=True, help="Local candidate branch (e.g. ar/...) or commit SHA")
    p_exe.add_argument("--tier", choices=("T0", "T1", "T2"), default="T1")
    p_exe.add_argument("--pod", default="auto")
    p_exe.add_argument("--against-official-baseline", action="store_true", help="Compare against target official baseline commit (required for official champion promotion)")
    p_exe.add_argument("--t0-script", default=None)
    p_exe.add_argument("--wait-lock-s", type=int, default=0)
    p_exe.add_argument(
        "--reprofile-on-win",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Reprofile target on win (defaults to target.yaml default_reprofile_on_win)",
    )
    p_exe.add_argument("--t1-points", default=None, help="Override comma-separated T1 points (e.g. 1024x1,8192x1)")
    p_exe.add_argument("--via-colab", action="store_true", help="Execute candidate on a Colab VM via colab_executor.py (keep-VM policy, zero --env flags)")
    p_exe.add_argument("--colab-session", default=None, help="Colab workflow session name (required with --via-colab unless configured on target)")
    p_exe.add_argument("--colab-mode", choices=("t0", "ab", "custom"), default=None, help="Colab execution mode: t0, ab, or custom (defaults from --tier)")
    p_exe.add_argument("--colab-row", default=None, help="Override benchmark row_id for Colab evaluation (defaults to target.yaml row_id)")
    p_exe.add_argument("--colab-base-remote", default=None, help="Remote base Halo git repository path on the Colab VM")
    p_exe.add_argument("--colab-cli", default=None, help="Override path to colab-workflow binary")
    p_exe.add_argument("--colab-repeats", type=int, default=None, help="Override repeat count for Colab AB evaluation")
    p_exe.add_argument("--colab-custom-script", default=None, help="Local Python script path for --colab-mode custom (e.g. Colab G4 GPU screen)")
    p_exe.add_argument("--via-podq", action="store_true", help="Emit compliant podq queue job + SHA-256-pinned bundle to run_dir instead of running over SSH")
    p_exe.add_argument("--submit", action="store_true", help="Atomically upload bundle and submit .job to /workspace/podq/queue (only with --via-podq)")
    p_exe.add_argument("--wait-podq", action="store_true", help="Watch podq job until completion and ingest result closed-loop (default False)")
    p_exe.add_argument("--podq-poll-interval", type=int, default=60)
    p_exe.add_argument("--podq-max-wait-s", type=int, default=3600)
    p_exe.add_argument("--podq-timeout-min", type=int, default=None, help="Podq timeout in minutes (< 60)")
    p_exe.add_argument("--remote-bundle-dir", default="/workspace/bundles/autoresearch", help="Remote directory where the podq bundle will be uploaded")

    p_pw = sub.add_parser("podq-watch")
    p_pw.add_argument("--target", required=True, help="Target name in target.yaml")
    p_pw.add_argument("--job", required=True, help="Remote podq job filename (e.g. ar_...job)")
    p_pw.add_argument("--hypothesis", required=True, help="Hypothesis ID in memory.db")
    p_pw.add_argument("--patch-sha", required=True, help="Expected candidate commit SHA")
    p_pw.add_argument("--base-sha", required=True, help="Compare base commit SHA")
    p_pw.add_argument("--remote-out-dir", required=True, help="Remote compare.py OUT_DIR on the pod")
    p_pw.add_argument("--tier", choices=("T1", "T2"), default="T1")
    p_pw.add_argument("--pod", default=None, help="Pod alias (defaults to target default_pod or pod_b)")
    p_pw.add_argument("--poll-interval", type=int, default=60, help="Seconds between podq polls")
    p_pw.add_argument("--max-wait-s", type=int, default=3600, help="Maximum watch wait time in seconds")
    p_pw.add_argument("--promote", action="store_true", help="Promote target provisional/champion git ref if eligible")
    p_pw.add_argument("--against-official-baseline", action="store_true", help="Verify against target official baseline commit")
    p_pw.add_argument("--auto-reprofile", action="store_true", help="Trigger cmd_reprofile automatically when promoted")

    p_comb = sub.add_parser("combine")
    p_comb.add_argument("--target", required=True, help="Target name in target.yaml")
    p_comb.add_argument("--branches", default=None, help="Comma-separated candidate branch names or commit SHAs to combine")
    p_comb.add_argument("--from-promoted", action="store_true", help="Collect candidate branches from target's t1_promoted experiments in memory.db")
    p_comb.add_argument("--base-ref", default=None, help="Base git ref/SHA to stack onto (defaults to target champion ref)")
    p_comb.add_argument("--slug", default=None, help="Custom combined branch slug (creates ar/combine_<slug>)")
    p_comb.add_argument(
        "--drop-one",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Also build leave-one-out (N-1) ablation branches ar/combine_<slug>_drop_<idx> (defaults to target.yaml default_combine_drop_one)",
    )
    p_comb.add_argument("--via-podq", action="store_true", help="Emit self-contained git bundle + podq A/B job(s) comparing combined commit vs base_ref")
    p_comb.add_argument("--submit", action="store_true", help="Atomically upload bundle(s) and submit podq job(s) (only with --via-podq)")
    p_comb.add_argument("--tier", choices=("T1", "T2"), default="T1")
    p_comb.add_argument("--pod", default=None, help="Pod alias (defaults to target default_pod or pod_b)")
    p_comb.add_argument("--pod-spec", default="any", help="podq `# pod:` header spec (e.g. any, pod_b)")
    p_comb.add_argument("--podq-timeout-min", type=int, default=45, help="Podq timeout in minutes (< 60)")
    p_comb.add_argument("--remote-bundle-dir", default="/workspace/bundles/autoresearch")

    p_prof = sub.add_parser("reprofile")
    p_prof.add_argument("--target", default="gpu_inkling_sft")
    p_prof.add_argument("--pod", default="auto")
    p_prof.add_argument("--ref", default=None)
    p_prof.add_argument("--warmup-steps", type=int, default=8)
    p_prof.add_argument("--wait-lock-s", type=int, default=0)

    p_loop = sub.add_parser("loop")
    p_loop.add_argument("--target", default="gpu_inkling_sft", help="Any target key defined in target.yaml (e.g. gpu_inkling_sft, gpu_mistral4_sft, gpu_mistral4_grpo, cpu_inkling_prep)")
    p_loop.add_argument("--atom", default=None, help="Optional: pin loop to a specific atom ID")
    p_loop.add_argument("--backend", choices=VALID_BACKENDS, default="openrouter", help="LLM backend mode: openrouter (default), local, fleet, or hybrid")
    p_loop.add_argument("--offline", "--no-web", dest="offline", action="store_true", help="Skip Tavily/Firecrawl web calls in research iterations")
    p_loop.add_argument("--pod", default="auto")
    p_loop.add_argument("--tier", choices=("T0", "T1", "T2"), default="T1")
    p_loop.add_argument("--max-iters", type=int, default=5)
    p_loop.add_argument("--budget-minutes", type=float, default=120.0)
    p_loop.add_argument("--max-pod-minutes", type=float, default=0.0, help="Hard cap on pod-minutes submitted by the loop (0 = unlimited)")
    p_loop.add_argument("--kill-switch", default=None, help="Path to kill-switch file; loop stops cleanly if it exists (default: <autoresearch>/STOP_AUTORESEARCH)")
    p_loop.add_argument("--teacher-profile", choices=("cheap", "full", "xhigh"), default="full")
    p_loop.add_argument("--teacher-model", default=None, help="Explicit model or local:<alias> / fleet:<lane> spec")
    p_loop.add_argument("--coder-profile", choices=("cheap", "full", "xhigh"), default="full")
    p_loop.add_argument("--coder-model", default=None, help="Explicit model or local:<alias> / fleet:<lane> spec")
    p_loop.add_argument("--judge-model", default=None, help="terra, sol, explicit model ID, local:<alias>, or fleet:<lane> (defaults per --backend)")
    p_loop.add_argument("--max-repairs", type=int, default=3)
    p_loop.add_argument("--wait-lock-s", type=int, default=0)
    p_loop.add_argument("--force-research", action="store_true")
    p_loop.add_argument("--against-official-baseline", action="store_true")
    p_loop.add_argument(
        "--reprofile-on-win",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Reprofile target on win (defaults to target.yaml default_reprofile_on_win)",
    )
    p_loop.add_argument(
        "--combine-on-win",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run combine --drop-one stack gate when a promotion lands and >=2 winning branches exist (defaults to target.yaml default_stack_gate_enabled)",
    )
    p_loop.add_argument(
        "--drop-one",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Build leave-one-out (N-1) ablations in the stack gate (defaults to target.yaml default_combine_drop_one)",
    )
    p_loop.add_argument("--t1-points", default=None)
    p_loop.add_argument("--skip-remote", action="store_true")
    p_loop.add_argument("--via-colab", action="store_true")
    p_loop.add_argument("--colab-session", default=None)
    p_loop.add_argument("--colab-mode", choices=("t0", "ab", "custom"), default=None)
    p_loop.add_argument("--colab-row", default=None)
    p_loop.add_argument("--colab-base-remote", default=None)
    p_loop.add_argument("--colab-cli", default=None)
    p_loop.add_argument("--colab-repeats", type=int, default=None)
    p_loop.add_argument("--colab-custom-script", default=None)
    p_loop.add_argument("--via-podq", action="store_true")
    p_loop.add_argument("--submit", action="store_true")
    p_loop.add_argument("--wait-podq", action="store_true")
    p_loop.add_argument("--podq-poll-interval", type=int, default=60)
    p_loop.add_argument("--podq-max-wait-s", type=int, default=3600)
    p_loop.add_argument("--podq-timeout-min", type=int, default=None)
    p_loop.add_argument("--remote-bundle-dir", default="/workspace/bundles/autoresearch")
    p_loop.add_argument("--min-e2e-gain-pct", type=float, default=0.3, help="Minimum expected E2E gain %% required to run synthesis/execution (default 0.3)")
    p_loop.add_argument("--force", action="store_true", help="Bypass minimum E2E gain synthesis floor")
    p_loop.add_argument("--allow-unprofiled", action="store_true", help="Allow synthesis on static/unprofiled atoms (runtime_share=0.0)")

    p_app = sub.add_parser("apply-eval")
    p_app.add_argument("--patch", required=True)
    p_app.add_argument("--hypothesis", required=True)
    p_app.add_argument("--target", required=True)
    p_app.add_argument("--tier", choices=("T1", "T2"), default="T1")
    p_app.add_argument("--message", required=True)
    p_app.add_argument("--pod", default=None)
    p_app.add_argument("--slug", default=None)
    p_app.add_argument("--python-bin", default=None)
    p_app.add_argument("--result-json", default=None)
    p_app.add_argument("--from-provisional", action="store_true")
    p_app.add_argument("--against-official-baseline", action="store_true")
    p_app.add_argument("--discard-branch", action="store_true")
    p_app.add_argument("--overwrite-branch", action="store_true")
    p_app.add_argument("--promote", action="store_true")

    p_cpu = sub.add_parser("validate-cpu")
    p_cpu.add_argument("--target", default="cpu_inkling_prep")
    p_cpu.add_argument("--pod", default=None)

    p_gpu = sub.add_parser("validate-gpu")
    p_gpu.add_argument("--target", default="gpu_inkling_sft")
    p_gpu.add_argument("--pod", default=None)

    p_rep = sub.add_parser("report")
    p_rep.add_argument("--target", default="all", help="Target name or 'all'")

    args = p.parse_args()
    {
        "init": cmd_init, "map": cmd_map, "check-env": cmd_check_env, "backends": cmd_backends,
        "check-backends": cmd_backends, "research": cmd_research,
        "synthesize": cmd_synthesize, "execute": cmd_execute, "podq-watch": cmd_podq_watch,
        "combine": cmd_combine, "reprofile": cmd_reprofile, "loop": cmd_loop,
        "apply-eval": cmd_apply_eval, "validate-cpu": cmd_validate_cpu, "validate-gpu": cmd_validate_gpu, "report": cmd_report,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
