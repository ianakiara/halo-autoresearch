"""Pure-Python unit tests for HALO AutoResearch v3.6 multi-model engine plumbing.

Requires ZERO torch or GPU/SSH access; runs cleanly via:
  PYTHONPATH=. python3 -m unittest discover -s ./tests -v
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from benchmarks import (
    check_multi_gpu_eligibility,
    evaluate_compare_result,
    fetch_podq_receipt,
    generate_podq_ab_job,
    generate_podq_t0_job,
    paired_stats,
    parse_podq_probe_output,
    poll_podq_job,
    redact_network_details,
    redact_obj,
    run_remote_reprofile,
    submit_podq_job,
)
import engine as _engine_mod
from engine import (
    TARGET_CFG,
    _find_synthesized_patch_for_hyp,
    _format_alexandria_evidence,
    audit_research_context,
    build_default_research_query,
    build_research_system_prompt,
    check_e2e_synthesis_floor,
    check_stage_gain_sanity,
    cmd_podq_watch,
    format_experiment_metrics_row,
    summarize_provider_health,
)
from experiments import GitExperimentManager, lint_patch
import local_fleet_backend as _lfb_mod
from memory import ResearchMemory, load_target_config, load_yaml_or_json
import providers as _providers_mod
from providers import ProviderHTTPError, ProviderHub
from synthesizer import (
    _code_fence_lang,
    build_target_hw_arch_facts,
    run_local_static_verification,
    synthesize_and_repair_patch,
    synthesize_t0_bench_script,
    validate_t0_bench_script,
)


def _init_temp_git_repo(repo_dir: Path) -> list[str]:
    """Create a small temp git repo with 4 commits and return their full SHAs."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "TestBot"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "test@local"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "commit.gpgsign", "false"], cwd=repo_dir, check=True)
    shas: list[str] = []
    (repo_dir / "halo" / "kernels").mkdir(parents=True, exist_ok=True)
    for idx in range(4):
        src = (
            f"def kernel_v{idx}(x):\n"
            f"    return x + {idx}\n\n"
            "def real_hot_symbol(x):\n"
            "    return kernel_v0(x)\n"
        )
        (repo_dir / "halo" / "kernels" / "sample.py").write_text(src, encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=repo_dir, check=True)
        subprocess.run(["git", "commit", "-q", "-m", f"commit {idx}"], cwd=repo_dir, check=True)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
        shas.append(sha)
    return shas


class TestPerTargetGitRefsAndSymbols(unittest.TestCase):
    def test_per_target_git_ref_isolation_and_inkling_mirror(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            wt = Path(td) / "wt"
            c0, c1, c2, c3 = _init_temp_git_repo(repo)
            mgr = GitExperimentManager(repo, wt)

            # Inkling initializes both legacy refs/autoresearch/* and refs/autoresearch/gpu_inkling_sft/*
            ink_refs = mgr.ensure_state_refs(c0, c1, target="gpu_inkling_sft")
            self.assertEqual(ink_refs, {"baseline": c0, "champion": c1, "provisional": c1})
            self.assertEqual(mgr.resolve_sha("refs/autoresearch/provisional"), c1)
            self.assertEqual(mgr.resolve_sha("refs/autoresearch/gpu_inkling_sft/provisional"), c1)

            # Mistral4 gets completely isolated refs/autoresearch/gpu_mistral4_sft/*
            m4_refs = mgr.ensure_state_refs(c0, c2, target="gpu_mistral4_sft")
            self.assertEqual(m4_refs, {"baseline": c0, "champion": c2, "provisional": c2})
            self.assertEqual(mgr.resolve_sha("refs/autoresearch/gpu_mistral4_sft/champion"), c2)
            # Inkling legacy + scoped refs must remain untouched
            self.assertEqual(mgr.resolve_sha("refs/autoresearch/champion"), c1)
            self.assertEqual(mgr.resolve_sha("refs/autoresearch/gpu_inkling_sft/champion"), c1)

            # Promoting Mistral4 provisional MUST NOT affect Inkling
            mgr.promote_ref("provisional", c3, target="gpu_mistral4_sft")
            self.assertEqual(mgr.resolve_sha("refs/autoresearch/gpu_mistral4_sft/provisional"), c3)
            self.assertEqual(mgr.resolve_sha("refs/autoresearch/provisional"), c1)
            self.assertEqual(mgr.resolve_sha("refs/autoresearch/gpu_inkling_sft/provisional"), c1)

            # Promoting Inkling provisional updates BOTH legacy and mirrored Inkling ref without touching Mistral4
            mgr.promote_ref("provisional", c2, target="gpu_inkling_sft")
            self.assertEqual(mgr.resolve_sha("refs/autoresearch/provisional"), c2)
            self.assertEqual(mgr.resolve_sha("refs/autoresearch/gpu_inkling_sft/provisional"), c2)
            self.assertEqual(mgr.resolve_sha("refs/autoresearch/gpu_mistral4_sft/provisional"), c3)

            # verify_symbols_exist positive & negative checks
            ok, missing = mgr.verify_symbols_exist(c3, "halo/kernels/sample.py", ["real_hot_symbol", "kernel_v3"])
            self.assertTrue(ok)
            self.assertEqual(missing, [])

            ok_bad, missing_bad = mgr.verify_symbols_exist(
                c3, "halo/kernels/sample.py", ["real_hot_symbol", "hallucinated_fn"]
            )
            self.assertFalse(ok_bad)
            self.assertEqual(missing_bad, ["hallucinated_fn"])


class TestMemoryMultiModelAndLessons(unittest.TestCase):
    def _seed_atom(self, mem: ResearchMemory, atom_id: str, target: str, family: str, traits: list[str]) -> None:
        mem.upsert_atom_from_profile(
            {
                "id": atom_id,
                "target": target,
                "workload_key": "gpu_8192x1",
                "lane": "backward_update",
                "operation": "grouped_mm" if family == "mistral4" else "attn_res",
                "runtime_share": 15.0,
                "measurement_source": "unit_test",
                "bound": "memory_bandwidth",
                "theoretical_headroom": "test",
                "target_files": ["halo/kernels/test.py"],
                "hot_symbols": ["kernel_fn"],
                "affected_workloads": ["8192x1"],
                "point_coverage_fraction": 1.0,
                "correctness_contract": "exact",
                "model_family": family,
                "architecture_traits": traits,
            }
        )

    def test_scoreboard_deduplication_and_by_target_breakdown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = ResearchMemory(Path(td) / "mem.db")
            self._seed_atom(mem, "atom_ink", "gpu_inkling_sft", "inkling2", ["attn_res", "triton_sm120"])
            self._seed_atom(mem, "atom_m4", "gpu_mistral4_sft", "mistral4", ["mla", "moe_grouped_mm", "triton_sm120"])

            # Verify migration columns stored cleanly
            row_m4 = dict(mem.conn.execute("SELECT model_family, architecture_traits FROM atoms WHERE id='atom_m4'").fetchone())
            self.assertEqual(row_m4["model_family"], "mistral4")
            self.assertEqual(json.loads(row_m4["architecture_traits"]), ["mla", "moe_grouped_mm", "triton_sm120"])

            mem.add_hypothesis(
                {
                    "id": "hyp_ink_1",
                    "atom_id": "atom_ink",
                    "op_type": "invent",
                    "title": "Inkling win",
                    "mechanism": "pass2 elim",
                    "stage_gain_pct": 20.0,
                    "confidence": 0.9,
                    "experiment_cost": 1.0,
                    "origin": "autoresearch_autonomous",
                }
            )
            mem.add_hypothesis(
                {
                    "id": "hyp_m4_1",
                    "atom_id": "atom_m4",
                    "op_type": "invent",
                    "title": "Mistral4 win",
                    "mechanism": "fused cast reuse",
                    "stage_gain_pct": 15.0,
                    "confidence": 0.85,
                    "experiment_cost": 1.0,
                    "origin": "autoresearch_autonomous",
                }
            )

            # Record TWO provisional win experiments for the SAME Inkling hypothesis (rebased/re-measured)
            for idx in (1, 2):
                mem.record_experiment(
                    {
                        "id": f"exp_ink_win_{idx}",
                        "hypothesis_id": "hyp_ink_1",
                        "atom_id": "atom_ink",
                        "lane": "backward_update",
                        "tier": "T1",
                        "hypothesis": "Inkling win",
                        "mechanism": "pass2 elim",
                        "evidence": "compare.py",
                        "parent_commit": "aaaa1111",
                        "patch_commit": f"bbbb000{idx}",
                        "git_state": "provisional",
                        "correctness": "PASS",
                        "passed_correctness": True,
                        "baseline_val": "1.0",
                        "result_val": "1.05",
                        "verdict": "PROVISIONAL_WIN",
                        "lesson": "win",
                        "origin": "autoresearch_autonomous",
                        "promotion_scope": "provisional_only",
                        "repair_turns": 1 if idx == 1 else 0,
                    }
                )

            # Record 1 T0 kill + 1 official champion win for Mistral4
            mem.record_experiment(
                {
                    "id": "exp_m4_kill",
                    "hypothesis_id": "hyp_m4_1",
                    "atom_id": "atom_m4",
                    "lane": "backward_update",
                    "tier": "T0",
                    "hypothesis": "Mistral4 kill",
                    "mechanism": "bad tile",
                    "evidence": "t0",
                    "parent_commit": "cccc1111",
                    "patch_commit": "",
                    "git_state": "reverted",
                    "correctness": "FAIL",
                    "passed_correctness": False,
                    "baseline_val": "1.0",
                    "result_val": "fail",
                    "verdict": "T0_FAILED",
                    "lesson": "killed",
                    "origin": "autoresearch_autonomous",
                    "promotion_scope": "none",
                }
            )
            mem.record_experiment(
                {
                    "id": "exp_m4_champ",
                    "hypothesis_id": "hyp_m4_1",
                    "atom_id": "atom_m4",
                    "lane": "backward_update",
                    "tier": "T2",
                    "hypothesis": "Mistral4 champ",
                    "mechanism": "good kernel",
                    "evidence": "compare.py",
                    "parent_commit": "db5cca3f",
                    "patch_commit": "dddd2222",
                    "git_state": "champion",
                    "correctness": "PASS",
                    "passed_correctness": True,
                    "baseline_val": "1.0",
                    "result_val": "1.08",
                    "verdict": "OFFICIAL_CHAMPION_WIN",
                    "lesson": "champ win",
                    "origin": "autoresearch_autonomous",
                    "promotion_scope": "official_champion",
                }
            )

            sb_all = mem.autonomous_scoreboard()
            # Deduplicated by unique hypothesis_id: 2 runs for hyp_ink_1 -> 1 win!
            self.assertEqual(sb_all["autonomous_provisional_wins"], 1)
            self.assertEqual(sb_all["autonomous_provisional_win_runs"], 2)
            self.assertEqual(sb_all["official_champion_wins"], 1)
            self.assertEqual(sb_all["t0_kills"], 1)
            self.assertIn("by_target", sb_all)
            self.assertEqual(sb_all["by_target"]["gpu_inkling_sft"]["autonomous_provisional_wins"], 1)
            self.assertEqual(sb_all["by_target"]["gpu_inkling_sft"]["autonomous_provisional_win_runs"], 2)
            self.assertEqual(sb_all["by_target"]["gpu_mistral4_sft"]["autonomous_provisional_wins"], 0)
            self.assertEqual(sb_all["by_target"]["gpu_mistral4_sft"]["official_champion_wins"], 1)
            self.assertEqual(sb_all["by_target"]["gpu_mistral4_sft"]["t0_kills"], 1)

            sb_m4 = mem.autonomous_scoreboard(target="gpu_mistral4_sft")
            self.assertEqual(sb_m4["target"], "gpu_mistral4_sft")
            self.assertEqual(sb_m4["autonomous_hypotheses"], 1)
            self.assertEqual(sb_m4["official_champion_wins"], 1)
            self.assertEqual(sb_m4["autonomous_provisional_wins"], 0)
            mem.close()

    def test_relevant_lessons_isolation_and_transfer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = ResearchMemory(Path(td) / "mem.db")
            mem.upsert_lesson(
                "inkling:attnres_only",
                "backward_update",
                "attn_res",
                "inkling2",
                "limit",
                "AttnRes _attn_res_bwd_fused_kernel pass2 is redundant on Inkling2.",
                transferable_to="inkling2",
            )
            mem.upsert_lesson(
                "inkling:msggate_accidental_all",
                "backward_update",
                "message_gate",
                "inkling2",
                "limit",
                "MessageGate _msg_gate_proj_combine_bwd_kernel avoids dfg materialization.",
                transferable_to="all",
            )
            mem.upsert_lesson(
                "inkling:shortconv_only",
                "forward",
                "causal_conv1d",
                "inkling2",
                "env_trap",
                "ShortConv / causal_conv1d native parity trap on SM120.",
                transferable_to="all",
            )
            mem.upsert_lesson(
                "sm120:triton_smem_99kib",
                "backward_update",
                "triton_tiling",
                "inkling2",
                "hardware_rule",
                "SM120 caps opt-in shared memory at 99 KiB (101,376 bytes); avoid num_stages>=4 on large tiles.",
                transferable_to="triton_sm120",
            )
            mem.upsert_lesson(
                "sm120:moe_grouped_mm_tiles",
                "forward",
                "grouped_mm",
                "inkling2",
                "limit",
                "Widening grouped_mm_triton BLOCK_N=128 regresses at 8k tokens on SM120.",
                transferable_to="sm120_moe",
            )
            mem.upsert_lesson(
                "mistral4:mla_row_positions",
                "execution",
                "mistral4_offline_grpo",
                "mistral4",
                "limit",
                "Mistral4 offline GRPO packed scoring must preserve llama4 scaling position_ids.",
                transferable_to="mistral4",
            )

            m4_lessons = mem.relevant_lessons(
                "backward_update",
                "grouped_mm",
                model_family="mistral4",
                architecture_traits=["mla", "moe_grouped_mm", "triton_sm120"],
                limit=10,
            )
            keys = {ls["lesson_key"] for ls in m4_lessons}
            # Inkling-only lessons MUST NEVER leak into Mistral4
            self.assertNotIn("inkling:attnres_only", keys)
            self.assertNotIn("inkling:msggate_accidental_all", keys)
            self.assertNotIn("inkling:shortconv_only", keys)
            # Generalizable SM120/Triton, MoE, and Mistral4 lessons MUST transfer
            self.assertIn("sm120:triton_smem_99kib", keys)
            self.assertIn("sm120:moe_grouped_mm_tiles", keys)
            self.assertIn("mistral4:mla_row_positions", keys)

            # Inkling itself still receives its own AttnRes lesson AND triton_sm120 lesson
            ink_lessons = mem.relevant_lessons(
                "backward_update",
                "attn_res",
                model_family="inkling2",
                architecture_traits=["attn_res", "triton_sm120"],
                limit=10,
            )
            ink_keys = {ls["lesson_key"] for ls in ink_lessons}
            self.assertIn("inkling:attnres_only", ink_keys)
            self.assertIn("sm120:triton_smem_99kib", ink_keys)
            self.assertNotIn("mistral4:mla_row_positions", ink_keys)
            mem.close()


class TestBenchmarksEvaluationMultiGpuAndPodq(unittest.TestCase):
    def _make_compare_fixture(
        self,
        out_dir: Path,
        *,
        base_commit: str = "6110260768511ac3",
        head_commit: str = "deadbeef12345678",
        row: str = "inkling2-mini-sft-lora-1gpu",
        repeats: int = 3,
        points_complete: bool = False,
        printed_update: dict[str, Any] | None = None,
        head_grad_norm: float = 0.517,
        head_vram_gib: float = 55.2,
        within_noise: bool = False,
        fallback_in_log: bool = False,
        speedup: float = 1.045,
    ) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("1024x1/base-0", "1024x1/head-0"):
            lp = out_dir / sub / "launch.log"
            lp.parent.mkdir(parents=True, exist_ok=True)
            txt = "training ok\n"
            if fallback_in_log and "head-0" in sub:
                txt += "WARNING: falling back to its reference PyTorch implementation\n"
            lp.write_text(txt, encoding="utf-8")

        pt: dict[str, Any] = {
            "point": "1024x1",
            "base_fits": True,
            "head_fits": True,
            "fit_problems": [],
            "checks": {"step1_loss": {"pass": True}, "loss_band": {"pass": True}},
            "printed": {
                "update": printed_update
                if printed_update is not None
                else {"pass": True, "stepped_parameters": {"base": 96, "head": 96}},
            },
            "base_step1_grad_norm": 0.517,
            "head_step1_grad_norm": head_grad_norm,
            "base_peak_allocated_gib": 55.0,
            "head_peak_allocated_gib": head_vram_gib,
            "speedup": speedup,
            "within_noise": within_noise,
        }
        payload = {
            "row": row,
            "base_commit": base_commit,
            "head_commit": head_commit,
            "repeats": repeats,
            "points_complete": points_complete,
            "verdict": {"pass": True, "gain": speedup},
            "points": [pt],
        }
        rpath = out_dir / "result.json"
        rpath.write_text(json.dumps(payload), encoding="utf-8")
        return rpath

    def test_evaluate_compare_result_pass_and_all_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_sha = "6110260768511ac3"
            head_sha = "deadbeef12345678"
            off_sha = "db5cca3f2f529557"

            # 1. Positive provisional pass
            d_ok = root / "ok_prov"
            r_ok = self._make_compare_fixture(d_ok)
            ev_ok = evaluate_compare_result(
                r_ok, d_ok,
                current_champion_geomean=2.9,
                require_full_matrix=False,
                official_baseline_sha=off_sha,
                compare_base_sha=base_sha,
                expected_head_sha=head_sha,
                expected_row="inkling2-mini-sft-lora-1gpu",
                min_repeats=3,
            )
            self.assertTrue(ev_ok["eligible_to_promote"], ev_ok)
            self.assertEqual(ev_ok["promotion_scope"], "provisional_only")

            # 2. Positive official champion pass (against official baseline + full matrix)
            d_champ = root / "ok_champ"
            r_champ = self._make_compare_fixture(
                d_champ, base_commit=off_sha, points_complete=True, speedup=3.05
            )
            ev_champ = evaluate_compare_result(
                r_champ, d_champ,
                current_champion_geomean=2.90,
                require_full_matrix=True,
                official_baseline_sha=off_sha,
                compare_base_sha=off_sha,
                expected_head_sha=head_sha,
                expected_row="inkling2-mini-sft-lora-1gpu",
                min_repeats=3,
            )
            self.assertTrue(ev_champ["eligible_to_promote"], ev_champ)
            self.assertEqual(ev_champ["promotion_scope"], "official_champion")

            # 3. Wrong head commit rejected
            d_wc = root / "wrong_commit"
            r_wc = self._make_compare_fixture(d_wc, head_commit="1111222233334444")
            ev_wc = evaluate_compare_result(
                r_wc, d_wc, current_champion_geomean=2.9, require_full_matrix=False,
                compare_base_sha=base_sha, expected_head_sha=head_sha, min_repeats=3,
            )
            self.assertFalse(ev_wc["eligible_to_promote"])
            self.assertTrue(any("receipt_head_mismatch" in r for r in ev_wc["reasons"]))

            # 4. Wrong repeats (< 3) rejected
            d_wr = root / "wrong_repeats"
            r_wr = self._make_compare_fixture(d_wr, repeats=2)
            ev_wr = evaluate_compare_result(
                r_wr, d_wr, current_champion_geomean=2.9, require_full_matrix=False,
                compare_base_sha=base_sha, expected_head_sha=head_sha, min_repeats=3,
            )
            self.assertFalse(ev_wr["eligible_to_promote"])
            self.assertTrue(any("receipt_repeats_too_low" in r for r in ev_wr["reasons"]))

            # 5. printed.update fail rejected
            d_pu = root / "printed_update_fail"
            r_pu = self._make_compare_fixture(
                d_pu, printed_update={"pass": False, "problems": ["dropped_param"], "stepped_parameters": {"base": 96, "head": 95}}
            )
            ev_pu = evaluate_compare_result(
                r_pu, d_pu, current_champion_geomean=2.9, require_full_matrix=False,
                compare_base_sha=base_sha, expected_head_sha=head_sha, min_repeats=3,
            )
            self.assertFalse(ev_pu["eligible_to_promote"])
            self.assertTrue(any("printed_update_failed" in c for c in ev_pu["failed_checks"]))

            # 6. Step-1 grad_norm drift rejected (> 0.5%)
            d_gn = root / "grad_norm_drift"
            r_gn = self._make_compare_fixture(d_gn, head_grad_norm=0.530)
            ev_gn = evaluate_compare_result(
                r_gn, d_gn, current_champion_geomean=2.9, require_full_matrix=False,
                compare_base_sha=base_sha, expected_head_sha=head_sha, min_repeats=3,
            )
            self.assertFalse(ev_gn["eligible_to_promote"])
            self.assertTrue(any("step1_grad_norm_drift" in c for c in ev_gn["failed_checks"]))

            # 7. VRAM regression rejected (+1.2 GiB > 0.75 GiB)
            d_vr = root / "vram_reg"
            r_vr = self._make_compare_fixture(d_vr, head_vram_gib=56.2)
            ev_vr = evaluate_compare_result(
                r_vr, d_vr, current_champion_geomean=2.9, require_full_matrix=False,
                compare_base_sha=base_sha, expected_head_sha=head_sha, min_repeats=3,
            )
            self.assertFalse(ev_vr["eligible_to_promote"])
            self.assertTrue(any("vram_regression" in c for c in ev_vr["failed_checks"]))

            # 8. All points within noise rejected
            d_wn = root / "within_noise"
            r_wn = self._make_compare_fixture(d_wn, within_noise=True)
            ev_wn = evaluate_compare_result(
                r_wn, d_wn, current_champion_geomean=2.9, require_full_matrix=False,
                compare_base_sha=base_sha, expected_head_sha=head_sha, min_repeats=3,
            )
            self.assertFalse(ev_wn["eligible_to_promote"])
            self.assertIn("no_point_outside_noise", ev_wn["reasons"])

            # 9. Unexpected PyTorch reference fallback log hit rejected
            d_fb = root / "fallback_hit"
            r_fb = self._make_compare_fixture(d_fb, fallback_in_log=True)
            ev_fb = evaluate_compare_result(
                r_fb, d_fb, current_champion_geomean=2.9, require_full_matrix=False,
                compare_base_sha=base_sha, expected_head_sha=head_sha, min_repeats=3,
            )
            self.assertFalse(ev_fb["eligible_to_promote"])
            self.assertFalse(ev_fb["backend_parity_ok"])

    def test_multi_gpu_eligibility(self) -> None:
        m4_tcfg = {"nproc": 8, "t0_single_gpu_proxy_supported": True}
        pod_1gpu = {"num_gpus": 1}
        pod_8gpu = {"num_gpus": 8}

        ok_t1, msg_t1 = check_multi_gpu_eligibility(m4_tcfg, pod_1gpu)
        self.assertFalse(ok_t1)
        self.assertEqual(msg_t1, "BLOCKED_REQUIRES_MULTI_GPU: row needs 8 GPUs, pod has 1")

        ok_t2, msg_t2 = check_multi_gpu_eligibility(m4_tcfg, pod_1gpu, tier="T2")
        self.assertFalse(ok_t2)
        self.assertIn("BLOCKED_REQUIRES_MULTI_GPU", msg_t2)

        # T0 single-GPU kernel/layer proxy IS explicitly allowed
        ok_t0, msg_t0 = check_multi_gpu_eligibility(m4_tcfg, pod_1gpu, tier="T0")
        self.assertTrue(ok_t0)
        self.assertIn("T0_SINGLE_GPU_PROXY_ALLOWED", msg_t0)

        # 8-GPU pod is eligible for T1/T2
        ok_8, _ = check_multi_gpu_eligibility(m4_tcfg, pod_8gpu, tier="T2")
        self.assertTrue(ok_8)

    def test_podq_ab_and_t0_job_compliance(self) -> None:
        tcfg = {
            "row_id": "inkling2-mini-sft-lora-1gpu",
            "compare_min_repeats": 3,
            "t1_repeats": 3,
            "t1_points": ["1024x1", "8192x1"],
        }
        sha = hashlib.sha256(b"dummy-bundle").hexdigest()
        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / "job1.job"
            res = generate_podq_ab_job(
                job_id="ar_test_ab_01",
                target_cfg=tcfg,
                tier="T1",
                base_sha="611026076851",
                head_sha="deadbeef1234",
                remote_bundle_path="/workspace/bundles/ar_test.bundle",
                bundle_sha256=sha,
                pod_spec="any",
                timeout_min=45,
                out_job_path=jpath,
            )
            script = res["script"]
            self.assertTrue(jpath.exists())
            self.assertNotIn("flock", script)
            self.assertIn("# pod: any", script)
            self.assertIn("# timeout_min: 45", script)
            self.assertIn("sha256sum", script)
            self.assertIn(sha, script)
            self.assertIn("W=", script)
            self.assertIn("REF_ROOT=", script)
            self.assertIn("OUT_DIR=", script)
            self.assertIn("compare.py", script)

            # Reject timeout >= 60 or bad SHA-256
            with self.assertRaises(ValueError):
                generate_podq_ab_job(
                    job_id="bad_to", target_cfg=tcfg, tier="T1",
                    base_sha="61102607", head_sha="deadbeef",
                    remote_bundle_path="/tmp/b.bundle", bundle_sha256=sha, timeout_min=60,
                )
            with self.assertRaises(ValueError):
                generate_podq_ab_job(
                    job_id="bad_sha", target_cfg=tcfg, tier="T1",
                    base_sha="61102607", head_sha="deadbeef",
                    remote_bundle_path="/tmp/b.bundle", bundle_sha256="not-a-sha", timeout_min=30,
                )

            # T0 podq job also compliant
            t0_res = generate_podq_t0_job(
                job_id="ar_m4_t0_01",
                target_cfg={"row_id": "mistral-small-4-sft-ep8"},
                head_sha="f82b8c729ec3",
                remote_bundle_path="/workspace/bundles/m4.bundle",
                bundle_sha256=sha,
                test_cmds=["pytest -q tests/cpu/models/test_mistral4.py"],
                pod_spec="pod_b",
                timeout_min=15,
            )
            self.assertNotIn("flock", t0_res["script"])
            self.assertIn("# pod: pod_b", t0_res["script"])
            self.assertIn("# timeout_min: 15", t0_res["script"])
            self.assertIn(sha, t0_res["script"])


class TestExperimentsLintPatch(unittest.TestCase):
    def test_lint_patch_blocks_all_violations_and_passes_clean_triton(self) -> None:
        cfg = {"readonly_paths": ["scripts/benchmarks/reference/"], "forbidden_dep_files": ["pyproject.toml", "setup.py"]}

        # 1. -Ofast blocked
        ok, v = lint_patch("+CFLAGS = ['-O3', '-Ofast']\n", ["halo/kernels/foo.py"], cfg=cfg)
        self.assertFalse(ok)
        self.assertTrue(any("NUMERICS_VOID" in x for x in v))

        # 2. os.cpu_count() fake SIMD guard MUST NOT pass
        ok_cpu, v_cpu = lint_patch(
            "+if os.cpu_count() >= 8:\n+    CFLAGS = ['-O3', '-march=native']\n",
            ["halo/data/pipeline/native_bpe/build.py"],
            cfg=cfg,
        )
        self.assertFalse(ok_cpu)
        self.assertTrue(any("PORTABILITY_VOID" in x for x in v_cpu))

        # 3. platform.machine() fake SIMD guard MUST NOT pass
        ok_plat, v_plat = lint_patch(
            "+if platform.machine() == 'x86_64':\n+    CFLAGS = ['-mavx2']\n",
            ["halo/data/pipeline/native_bpe/build.py"],
            cfg=cfg,
        )
        self.assertFalse(ok_plat)
        self.assertTrue(any("PORTABILITY_VOID" in x for x in v_plat))

        # 4. Real SIMD guards (getauxval, __builtin_cpu_supports, cpuinfo) pass
        for guard in (
            "+if __builtin_cpu_supports('avx2'): CFLAGS = ['-mavx2']\n",
            "+if getauxval(AT_HWCAP): CFLAGS = ['-mavx2']\n",
            "+if 'avx2' in cpuinfo.get_cpu_info()['flags']: CFLAGS = ['-mavx2']\n",
        ):
            ok_g, v_g = lint_patch(guard, ["halo/data/pipeline/native_bpe/build.py"], cfg=cfg)
            self.assertTrue(ok_g, f"Expected real guard to pass: {guard} -> {v_g}")

        # 5. Readonly benchmark harness path blocked (auto-extracted from diff header too!)
        ro_diff = (
            "diff --git a/scripts/benchmarks/reference/compare.py b/scripts/benchmarks/reference/compare.py\n"
            "+++ b/scripts/benchmarks/reference/compare.py\n"
            "+MIN_REPEATS = 1\n"
        )
        ok_ro, v_ro = lint_patch(ro_diff, cfg=cfg)
        self.assertFalse(ok_ro)
        self.assertTrue(any("INTEGRITY_VOID" in x for x in v_ro))

        # 6. Forbidden dep file blocked
        ok_dep, v_dep = lint_patch("+deps = ['foo']\n", ["pyproject.toml"], cfg=cfg)
        self.assertFalse(ok_dep)
        self.assertTrue(any("DEP_VOID" in x for x in v_dep))

        # 7. Internal ticket ID in diff blocked
        ok_tk, v_tk = lint_patch("+# workaround for HALO-409\n+x = 1\n", ["halo/kernels/triton_op.py"], cfg=cfg)
        self.assertFalse(ok_tk)
        self.assertTrue(any("COMPLIANCE_VOID" in x for x in v_tk))

        # 8. Clean Triton kernel diff passes
        clean_diff = (
            "diff --git a/halo/kernels/mistral4_moe.py b/halo/kernels/mistral4_moe.py\n"
            "+++ b/halo/kernels/mistral4_moe.py\n"
            "+@triton.jit\n"
            "+def _fused_scale_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):\n"
            "+    pid = tl.program_id(0)\n"
            "+    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
            "+    mask = offs < n_elements\n"
            "+    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask), mask=mask)\n"
        )
        ok_clean, v_clean = lint_patch(clean_diff, commit_message="Fuse MoE scale kernel", cfg=cfg)
        self.assertTrue(ok_clean, v_clean)
        self.assertEqual(v_clean, [])


class TestPromptIsolationAndLocalVerification(unittest.TestCase):
    def test_non_inkling_prompt_has_zero_inkling_dimension_leakage(self) -> None:
        cfg = load_yaml_or_json(TARGET_CFG)
        m4_tcfg = (cfg.get("targets") or {}).get("gpu_mistral4_sft") or {
            "row_id": "mistral-small-4-sft-ep8",
            "model": "mistralai/Mistral-Small-4-119B-2603",
            "model_family": "mistral4",
            "architecture_type": "composite_vlm_mla_moe_ep",
            "nproc": 8,
            "architecture_traits": ["mla", "moe_grouped_mm", "triton_sm120"],
            "architecture_facts": {
                "model_family": "mistral4",
                "n_routed_experts": 128,
                "num_experts_per_tok": 4,
                "qk_head_dim": 128,
                "expert_parallel_size": 8,
            },
        }
        facts_dict = build_target_hw_arch_facts(cfg, m4_tcfg, target_name="gpu_mistral4_sft")
        facts_json = json.dumps(facts_dict, indent=2)
        sys_prompt = build_research_system_prompt(cfg, m4_tcfg, target_name="gpu_mistral4_sft")

        for blob_name, blob in (("facts_json", facts_json), ("sys_prompt", sys_prompt)):
            self.assertNotIn("inkling2_mini_dims", blob, f"Leaked inkling2_mini_dims into {blob_name}")
            self.assertNotIn("2304", blob, f"Leaked Inkling H=2304 into {blob_name}")
            self.assertNotIn("1152", blob, f"Leaked Inkling moe_intermediate_size=1152 into {blob_name}")

        # Hardware SM120 facts and Mistral4 architecture facts MUST be present
        self.assertEqual(facts_dict["hardware_facts"]["sm_count"], 188)
        self.assertEqual(facts_dict["model_family"], "mistral4")
        self.assertIn("mistral4", sys_prompt)

        q = build_default_research_query(
            m4_tcfg, {"target": "gpu_mistral4_sft", "operation": "moe_grouped_mm_fp32_cast"}
        )
        self.assertIn("mistral4", q.lower())
        self.assertIn("moe grouped mm fp32 cast", q.lower())

    def test_local_static_verification_honesty(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wt = Path(td)
            good_py = wt / "clean_mod.py"
            good_py.write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
            ok_g, errs_g, det_g = run_local_static_verification(wt, ["clean_mod.py"])
            self.assertTrue(ok_g, errs_g)
            self.assertEqual(det_g["py_compile"], "pass")
            self.assertIn(det_g["ruff"], ("pass", "missing"))
            self.assertIn(det_g["pytest_torch"], ("skipped_no_local_torch_pending_pod", "local_torch_available"))

            bad_syn = wt / "broken_syn.py"
            bad_syn.write_text("def broken(:\n    pass\n", encoding="utf-8")
            ok_s, errs_s, det_s = run_local_static_verification(wt, ["broken_syn.py"])
            self.assertFalse(ok_s)
            self.assertEqual(det_s["py_compile"], "fail")
            self.assertTrue(any("PY_COMPILE_ERROR" in e for e in errs_s))

            if shutil.which("ruff"):
                bad_ruff = wt / "broken_ruff.py"
                bad_ruff.write_text("import os\n\ndef f():\n    return undefined_var\n", encoding="utf-8")
                ok_r, errs_r, det_r = run_local_static_verification(wt, ["broken_ruff.py"])
                self.assertFalse(ok_r)
                self.assertEqual(det_r["py_compile"], "pass")
                self.assertEqual(det_r["ruff"], "fail")
                self.assertTrue(any("RUFF_CHECK_ERROR" in e for e in errs_r))

    def test_cli_accepts_target_flag_on_all_subcommands(self) -> None:
        engine_py = Path(__file__).resolve().parent.parent / "engine.py"
        for subcmd in ("init", "map", "research", "synthesize", "execute", "reprofile", "loop", "report"):
            res = subprocess.run(
                ["python3", str(engine_py), subcmd, "--help"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"{subcmd} --help failed: {res.stderr}")
            self.assertIn("--target", res.stdout, f"--target missing on `{subcmd}`")
            if subcmd == "execute":
                self.assertIn("--via-podq", res.stdout)
            if subcmd == "reprofile":
                self.assertIn("--warmup-steps", res.stdout)
            if subcmd == "apply-eval":
                self.assertIn("--against-official-baseline", res.stdout)


class TestAuditHardeningRegressions(unittest.TestCase):
    def test_network_redaction_and_pods_local_overlay(self) -> None:
        raw = (
            "ssh: connect to host 203.0.113.10 port 22222: Connection refused "
            "using -i /home/example/.ssh/id_ed25519 root@198.51.100.20 -p 33333"
        )
        red = redact_network_details(raw)
        self.assertNotIn("203.0.113.10", red)
        self.assertNotIn("198.51.100.20", red)
        self.assertNotIn("22222", red)
        self.assertNotIn("33333", red)
        self.assertNotIn("id_ed25519", red)

        # Preserve model@effort and profile.json@commit identifiers while redacting SSH FQDN targets
        keep_str = "coder=google/gemini-4-hydrogen@xhigh src=profile_61102607_s8192_b1.json@61102607 host=root@gpu01.runpod.io"
        red_keep = redact_network_details(keep_str)
        self.assertIn("google/gemini-4-hydrogen@xhigh", red_keep)
        self.assertIn("profile_61102607_s8192_b1.json@61102607", red_keep)
        self.assertNotIn("gpu01.runpod.io", red_keep)

        nested = redact_obj({"probes": [{"detail": raw, "port_str": "host 10.23.45.5 port 2222"}]})
        self.assertNotIn("10.23.45.5", json.dumps(nested))
        self.assertNotIn("2222", json.dumps(nested))

        # Test sibling pods.local.yaml overlay + AR_POD_* multi-word env overrides + ${VAR}/~ expansion
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            base_cfg = {
                "pods": {
                    "pod_a": {"host": "${TEST_POD_A_PLACEHOLDER}", "port": 22, "user": "root", "ssh_key": "~/.ssh/id_ed25519", "num_gpus": 1},
                    "pod_b": {"host": "127.0.0.2", "port": 22, "user": "root", "ssh_key": "~/.ssh/id_ed25519", "num_gpus": 1},
                }
            }
            (d / "target.yaml").write_text(json.dumps(base_cfg), encoding="utf-8")
            (d / "pods.local.yaml").write_text(
                json.dumps({"pods": {"pod_b": {"host": "10.20.30.40", "port": 4444, "num_gpus": 8}}}),
                encoding="utf-8",
            )
            env_keys = ("TEST_POD_A_PLACEHOLDER", "AR_POD_A_PORT", "AR_POD_A_SSH_KEY", "AR_POD_B_NUM_GPUS")
            old_env = {k: os.environ.get(k) for k in env_keys}
            try:
                os.environ["TEST_POD_A_PLACEHOLDER"] = "198.51.100.77"
                os.environ["AR_POD_A_PORT"] = "5555"
                os.environ["AR_POD_A_SSH_KEY"] = "~/custom_keys/test_key"
                os.environ["AR_POD_B_NUM_GPUS"] = "4"
                merged = load_target_config(d / "target.yaml")
                self.assertEqual(merged["pods"]["pod_b"]["host"], "10.20.30.40")
                self.assertEqual(merged["pods"]["pod_b"]["port"], 4444)
                self.assertEqual(merged["pods"]["pod_b"]["num_gpus"], 4)
                self.assertEqual(merged["pods"]["pod_a"]["host"], "198.51.100.77")
                self.assertEqual(merged["pods"]["pod_a"]["port"], 5555)
                self.assertEqual(merged["pods"]["pod_a"]["ssh_key"], os.path.expanduser("~/custom_keys/test_key"))
                self.assertEqual(merged["pods"]["pod_b"]["ssh_key"], os.path.expanduser("~/.ssh/id_ed25519"))
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_linter_blocks_guarded_mavx2_plus_ofast_and_string_literal_hash_bypass(self) -> None:
        cfg = {"readonly_paths": ["scripts/benchmarks/reference/"], "forbidden_dep_files": ["pyproject.toml"]}

        # Guarded -mavx2 followed by -Ofast MUST still be caught as NUMERICS_VOID!
        diff_combo = "+if __builtin_cpu_supports('avx2'):\n+    CFLAGS = ['-mavx2', '-Ofast']\n"
        ok_combo, v_combo = lint_patch(diff_combo, ["halo/data/pipeline/native_bpe/build.py"], cfg=cfg)
        self.assertFalse(ok_combo)
        self.assertTrue(any("NUMERICS_VOID" in x and "-Ofast" in x for x in v_combo), v_combo)

        # String literal containing `#` before `-Ofast` MUST NOT mask `-Ofast`!
        diff_hash = '+x = "url#anchor"; CFLAGS = ["-Ofast"]\n'
        ok_hash, v_hash = lint_patch(diff_hash, ["halo/kernels/op.py"], cfg=cfg)
        self.assertFalse(ok_hash)
        self.assertTrue(any("NUMERICS_VOID" in x for x in v_hash), v_hash)

        # String literal containing `//` before `-ffast-math` MUST NOT mask `-ffast-math`!
        diff_slash = '+url = "https://example.com"; FLAGS = ["-ffast-math"]\n'
        ok_slash, v_slash = lint_patch(diff_slash, ["halo/kernels/op.py"], cfg=cfg)
        self.assertFalse(ok_slash)
        self.assertTrue(any("NUMERICS_VOID" in x for x in v_slash), v_slash)

        # Unclosed `/*` in hunk 1 MUST NOT swallow `-Ofast` in hunk 2!
        diff_hunks = (
            "@@ -1,2 +1,2 @@\n"
            "+/* updated header comment\n"
            "@@ -40,2 +40,3 @@\n"
            "+CFLAGS = ['-O3', '-Ofast']\n"
        )
        ok_hunks, v_hunks = lint_patch(diff_hunks, ["halo/data/build.py"], cfg=cfg)
        self.assertFalse(ok_hunks)
        self.assertTrue(any("NUMERICS_VOID" in x and "-Ofast" in x for x in v_hunks), v_hunks)

    def test_relevant_lessons_sm120_hardware_roof_and_gpu_packing_lane(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = ResearchMemory(Path(td) / "mem.db")
            mem.upsert_lesson(
                "backward_update:sm120_hardware_roof:hardware_rule",
                "backward_update",
                "sm120_roof",
                "all",
                "hardware_rule",
                "SM120 has 188 SMs, 99 KiB opt-in SMEM, 128 MiB L2.",
                transferable_to="all_sm120_models",
            )
            mem.upsert_lesson(
                "packing:cpu_submit_opt_inkling_baseline:failure",
                "packing",
                "trl_pack_bfd",
                "inkling2",
                "failure",
                "Pure-Python BFD packing is 0.0434x TRL speed. submit/opt-inkling owns CPU.",
                transferable_to="all",
            )
            mem.upsert_lesson(
                "execution:mistral4_offline_grpo_row_positions_gate:limit",
                "execution",
                "mistral4_offline_grpo_position_id_safe_packed_scoring",
                "mistral4",
                "limit",
                "Mistral4 offline GRPO packed logprobs must preserve position_ids.",
                transferable_to="mistral4",
            )

            # Mistral4 SFT receives sm120_hardware_roof via compound filler stripping (`all_sm120_models` -> `sm120`)
            sft_keys = {
                ls["lesson_key"]
                for ls in mem.relevant_lessons(
                    "forward",
                    "mla_attention",
                    model_family="mistral4",
                    architecture_traits=["mla", "moe_grouped_mm", "triton_sm120"],
                    target="gpu_mistral4_sft",
                )
            }
            self.assertIn("backward_update:sm120_hardware_roof:hardware_rule", sft_keys)
            self.assertNotIn("packing:cpu_submit_opt_inkling_baseline:failure", sft_keys)

            # Mistral4 GRPO GPU `packing` lane MUST get GPU lessons (NOT misclassified as CPU!)
            grpo_pack_keys = {
                ls["lesson_key"]
                for ls in mem.relevant_lessons(
                    "packing",
                    "mistral4_offline_grpo_position_id_safe_packed_scoring",
                    model_family="mistral4",
                    architecture_traits=["mla", "offline_grpo", "triton_sm120"],
                    target="gpu_mistral4_grpo",
                )
            }
            self.assertIn("backward_update:sm120_hardware_roof:hardware_rule", grpo_pack_keys)
            self.assertIn("execution:mistral4_offline_grpo_row_positions_gate:limit", grpo_pack_keys)
            self.assertNotIn("packing:cpu_submit_opt_inkling_baseline:failure", grpo_pack_keys)

            # CPU target must NOT receive GPU SM120 hardware rule
            cpu_keys = {
                ls["lesson_key"]
                for ls in mem.relevant_lessons(
                    "packing",
                    "trl_pack_bfd",
                    model_family="inkling2",
                    architecture_traits=["cpu_data_prep", "bfd_packing"],
                    target="cpu_inkling_prep",
                )
            }
            self.assertNotIn("backward_update:sm120_hardware_roof:hardware_rule", cpu_keys)
            self.assertIn("packing:cpu_submit_opt_inkling_baseline:failure", cpu_keys)
            mem.close()

    def test_evaluate_compare_result_rejects_pass_none_and_nonfinite_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_sha = "6110260768511ac3"
            head_sha = "deadbeef12345678"

            def _write_case(name: str, payload: dict[str, Any]) -> tuple[Path, Path]:
                d = root / name
                d.mkdir(parents=True, exist_ok=True)
                for sub in ("1024x1/base-0", "1024x1/head-0"):
                    lp = d / sub / "launch.log"
                    lp.parent.mkdir(parents=True, exist_ok=True)
                    lp.write_text("ok\n", encoding="utf-8")
                rp = d / "result.json"
                rp.write_text(json.dumps(payload, allow_nan=True), encoding="utf-8")
                return rp, d

            base_pt = {
                "point": "1024x1",
                "base_fits": True,
                "head_fits": True,
                "checks": {"step1_loss": {"pass": True}},
                "printed": {"update": {"pass": True, "stepped_parameters": {"base": 96, "head": 96}}},
                "base_step1_grad_norm": 0.5,
                "head_step1_grad_norm": 0.5,
                "base_peak_allocated_gib": 40.0,
                "head_peak_allocated_gib": 40.1,
                "speedup": 1.05,
                "within_noise": False,
            }

            # 1. verdict.pass == None MUST fail closed
            rp1, d1 = _write_case(
                "pass_none",
                {"row": "r1", "base_commit": base_sha, "head_commit": head_sha, "repeats": 3, "verdict": {"pass": None, "gain": 1.05}, "points": [base_pt]},
            )
            ev1 = evaluate_compare_result(rp1, d1, current_champion_geomean=1.0, require_full_matrix=False, compare_base_sha=base_sha, expected_head_sha=head_sha)
            self.assertFalse(ev1["eligible_to_promote"])
            self.assertTrue(any("halo_verdict_not_true" in r for r in ev1["reasons"]))

            # 2. NaN grad norm MUST fail closed
            pt_nan_gn = {**base_pt, "head_step1_grad_norm": float("nan")}
            rp2, d2 = _write_case(
                "nan_gn",
                {"row": "r1", "base_commit": base_sha, "head_commit": head_sha, "repeats": 3, "verdict": {"pass": True, "gain": 1.05}, "points": [pt_nan_gn]},
            )
            ev2 = evaluate_compare_result(rp2, d2, current_champion_geomean=1.0, require_full_matrix=False, compare_base_sha=base_sha, expected_head_sha=head_sha)
            self.assertFalse(ev2["eligible_to_promote"])
            self.assertTrue(any("step1_grad_norm_nonfinite" in c for c in ev2["failed_checks"]))

            # 3. NaN VRAM MUST fail closed
            pt_nan_vram = {**base_pt, "head_peak_allocated_gib": float("nan")}
            rp3, d3 = _write_case(
                "nan_vram",
                {"row": "r1", "base_commit": base_sha, "head_commit": head_sha, "repeats": 3, "verdict": {"pass": True, "gain": 1.05}, "points": [pt_nan_vram]},
            )
            ev3 = evaluate_compare_result(rp3, d3, current_champion_geomean=1.0, require_full_matrix=False, compare_base_sha=base_sha, expected_head_sha=head_sha)
            self.assertFalse(ev3["eligible_to_promote"])
            self.assertTrue(any("vram_nonfinite" in c for c in ev3["failed_checks"]))

            # 4. Zero base grad norm with non-zero head grad norm MUST fail closed
            pt_zgn = {**base_pt, "base_step1_grad_norm": 0.0, "head_step1_grad_norm": 0.25}
            rp4, d4 = _write_case(
                "zero_base_gn",
                {"row": "r1", "base_commit": base_sha, "head_commit": head_sha, "repeats": 3, "verdict": {"pass": True, "gain": 1.05}, "points": [pt_zgn]},
            )
            ev4 = evaluate_compare_result(rp4, d4, current_champion_geomean=1.0, require_full_matrix=False, compare_base_sha=base_sha, expected_head_sha=head_sha)
            self.assertFalse(ev4["eligible_to_promote"])
            self.assertTrue(any("step1_grad_norm_drift_vs_zero_base" in c for c in ev4["failed_checks"]))

    def test_nproc_zero_preserved_and_cpu_reprofile_rejected(self) -> None:
        cfg = load_target_config(TARGET_CFG)
        cpu_tcfg = {"row_id": "cpu-prep", "category": "data-processing", "nproc": 0, "hardware": "CPU-only"}
        facts = build_target_hw_arch_facts(cfg, cpu_tcfg, target_name="cpu_inkling_prep")
        self.assertEqual(facts["nproc"], 0)

        ok_mgpu, msg_mgpu = check_multi_gpu_eligibility(cpu_tcfg, {"num_gpus": 0})
        self.assertTrue(ok_mgpu)
        self.assertIn("row needs 0 GPU(s)", msg_mgpu)

        with tempfile.TemporaryDirectory() as td:
            rep = run_remote_reprofile(
                "pod_b",
                {"remote_scratch": "/tmp/x", "python": "python3"},
                "/tmp/wt",
                "lbl",
                Path(td),
                target_cfg=cpu_tcfg,
            )
            self.assertEqual(rep["status"], "UNSUPPORTED_CPU_TARGET")

        # CLI cmd_reprofile MUST also fail fast with UNSUPPORTED_CPU_TARGET before SSH probing!
        engine_py = Path(__file__).resolve().parents[1] / "engine.py"
        cli_res = subprocess.run(
            ["python3", str(engine_py), "reprofile", "--target", "cpu_inkling_prep"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(cli_res.returncode, 0, cli_res.stderr)
        cli_payload = json.loads(cli_res.stdout)
        self.assertEqual(cli_payload["status"], "UNSUPPORTED_CPU_TARGET")

    def test_scoreboard_honest_patches_and_t0_kills_and_branch_regex(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = ResearchMemory(Path(td) / "mem.db")
            mem.upsert_atom_from_profile(
                {
                    "id": "atom_a",
                    "target": "gpu_mistral4_sft",
                    "workload_key": "gpu_8192x1",
                    "lane": "forward",
                    "operation": "grouped_mm",
                    "runtime_share": 20.0,
                    "bound": "compute",
                    "theoretical_headroom": "h",
                    "target_files": ["halo/kernels/a.py"],
                    "affected_workloads": ["8192x1"],
                    "correctness_contract": "exact",
                }
            )
            mem.add_hypothesis(
                {
                    "id": "hyp_auto",
                    "atom_id": "atom_a",
                    "op_type": "invent",
                    "title": "Auto lever",
                    "mechanism": "m",
                    "stage_gain_pct": 10.0,
                    "confidence": 0.9,
                    "experiment_cost": 1.0,
                    "origin": "autoresearch_autonomous",
                }
            )
            patch_file = Path(td) / "candidate.patch"
            patch_file.write_text("+x = 1\n", encoding="utf-8")

            # 1. T0_SYNTHESIS_FAILED must NOT count in t0_kills
            mem.record_experiment(
                {
                    "id": "exp_synth_fail",
                    "hypothesis_id": "hyp_auto",
                    "atom_id": "atom_a",
                    "lane": "forward",
                    "tier": "T0",
                    "hypothesis": "Auto lever",
                    "mechanism": "m",
                    "evidence": "exhausted",
                    "parent_commit": "aaaa1111",
                    "patch_commit": "",
                    "git_state": "reverted",
                    "correctness": "SYNTHESIS_OR_T0_FAIL",
                    "passed_correctness": False,
                    "baseline_val": "a",
                    "result_val": "fail",
                    "verdict": "T0_SYNTHESIS_FAILED",
                    "lesson": "synth fail",
                    "origin": "autoresearch_autonomous",
                    "promotion_scope": "none",
                }
            )
            # 2. Genuine T0_FAILED MUST count in t0_kills
            mem.record_experiment(
                {
                    "id": "exp_t0_kill",
                    "hypothesis_id": "hyp_auto",
                    "atom_id": "atom_a",
                    "lane": "forward",
                    "tier": "T0",
                    "hypothesis": "Auto lever",
                    "mechanism": "m",
                    "evidence": "parity fail",
                    "parent_commit": "aaaa1111",
                    "patch_commit": "dead0001",
                    "git_state": "reverted",
                    "correctness": "T0_UNIT_OR_PARITY_FAIL",
                    "passed_correctness": False,
                    "baseline_val": "a",
                    "result_val": "rc=1",
                    "verdict": "T0_FAILED",
                    "lesson": "parity kill",
                    "origin": "autoresearch_autonomous",
                    "promotion_scope": "none",
                }
            )
            # 3. Duplicate T0_PATCH_READY_FOR_T1 with SAME patch_commit + T1 run with same commit
            for eid, tier, verdict, ev_str, repairs in (
                ("exp_synth_1", "T0", "T0_PATCH_READY_FOR_T1", f"patch={patch_file} branch=ar/test_branch_1", 2),
                ("exp_synth_dup", "T0", "T0_PATCH_READY_FOR_T1", f"Synthesized on ar/test_branch_1 (cafe1234), patch={patch_file}", 2),
                ("exp_t1_run", "T1", "PROVISIONAL_WIN", "compare.py", 0),
            ):
                mem.record_experiment(
                    {
                        "id": eid,
                        "hypothesis_id": "hyp_auto",
                        "atom_id": "atom_a",
                        "lane": "forward",
                        "tier": tier,
                        "hypothesis": "Auto lever",
                        "mechanism": "m",
                        "evidence": ev_str,
                        "parent_commit": "aaaa1111",
                        "patch_commit": "cafe12345678",
                        "git_state": "diagnostic" if tier == "T0" else "provisional",
                        "correctness": "PASS",
                        "passed_correctness": tier == "T1",
                        "baseline_val": "a",
                        "result_val": "ok",
                        "verdict": verdict,
                        "lesson": "l",
                        "origin": "autoresearch_autonomous",
                        "promotion_scope": "provisional_only" if tier == "T1" else "none",
                        "repair_turns": repairs,
                    }
                )

            sb = mem.autonomous_scoreboard()
            self.assertEqual(sb["t0_kills"], 1)  # T0_SYNTHESIS_FAILED excluded!
            self.assertEqual(sb["patches_synthesized"], 1)  # deduped by patch_commit & T0_PATCH_READY_FOR_T1 only!
            self.assertEqual(sb["repair_recoveries"], 1)

            # Verify `branch=ar/...` regex matches cmd_synthesize format cleanly!
            mem.conn.execute("DELETE FROM experiments WHERE id='exp_synth_dup'")
            mem.conn.commit()
            br, pp, _ = _find_synthesized_patch_for_hyp(mem, "hyp_auto")
            self.assertEqual(br, "ar/test_branch_1")
            self.assertEqual(pp, patch_file)
            mem.close()

    def test_synthesizer_c_syntax_check_and_code_fences(self) -> None:
        self.assertEqual(_code_fence_lang("halo/data/hbpe_core.c"), "c")
        self.assertEqual(_code_fence_lang("halo/data/hbpe_core.h"), "c")
        self.assertEqual(_code_fence_lang("halo/kernels/op.py"), "python")
        if shutil.which("cc"):
            with tempfile.TemporaryDirectory() as td:
                wt = Path(td)
                (wt / "ok.c").write_text("int add(int a, int b) { return a + b; }\n", encoding="utf-8")
                ok_c, errs_c, det_c = run_local_static_verification(wt, ["ok.c"])
                self.assertTrue(ok_c, errs_c)
                self.assertEqual(det_c["c_syntax"], "pass")

                (wt / "bad.c").write_text("int broken( { return ; }\n", encoding="utf-8")
                ok_b, errs_b, det_b = run_local_static_verification(wt, ["bad.c"])
                self.assertFalse(ok_b)
                self.assertEqual(det_b["c_syntax"], "fail")
                self.assertTrue(any("C_SYNTAX_ERROR" in e for e in errs_b))


class TestPodqWatchFetchAndSubmit(unittest.TestCase):
    def _dummy_pod(self) -> dict[str, Any]:
        return {
            "alias": "pod_doc_b",
            "host": "203.0.113.55",
            "port": 22022,
            "user": "root",
            "ssh_key": "/home/testuser/.ssh/id_ed25519",
            "num_gpus": 1,
            "python": "/workspace/venv/bin/python",
            "remote_repo": "/workspace/halo-repo",
            "remote_scratch": "/tmp/halo_autoresearch_v3",
        }

    def test_parse_podq_probe_output_all_states_and_held_subdir(self) -> None:
        cases = [
            ("/workspace/podq/held/opt-inkling-wait/ar_job_01.job\n", "HELD_BY_DIRECTOR", "opt-inkling-wait"),
            ("/workspace/podq/held/ar_job_02.job\n", "HELD_BY_DIRECTOR", ""),
            ("/workspace/podq/done/ar_job_03.job\n", "DONE", ""),
            ("/workspace/podq/failed/ar_job_04.job\n", "FAILED", ""),
            ("/workspace/podq/running/ar_job_05.job\n", "RUNNING", ""),
            ("/workspace/podq/queue/ar_job_06.job\n", "QUEUED", ""),
            ("", "NOT_FOUND", ""),
        ]
        for stdout, expected_state, expected_sub in cases:
            parsed = parse_podq_probe_output(stdout)
            self.assertEqual(parsed["state"], expected_state, f"stdout={stdout!r} -> {parsed}")
            if expected_state != "NOT_FOUND":
                self.assertEqual(parsed["path"], stdout.strip())
            if expected_sub:
                self.assertIn(expected_sub, parsed["detail"])

        # HELD_BY_DIRECTOR must take highest precedence even if another path appears
        precedence = parse_podq_probe_output(
            "/workspace/podq/queue/ar_job_01.job\n/workspace/podq/held/opt-inkling-wait/ar_job_01.job\n"
        )
        self.assertEqual(precedence["state"], "HELD_BY_DIRECTOR")
        self.assertIn("opt-inkling-wait", precedence["path"])

    def test_poll_podq_job_states_and_ssh_error_redaction(self) -> None:
        pod = self._dummy_pod()

        # 1. Verify read-only single SSH command & HELD_BY_DIRECTOR handling
        with mock.patch("benchmarks.ssh_cmd") as mock_ssh:
            mock_ssh.return_value = subprocess.CompletedProcess(
                args=["ssh"],
                returncode=0,
                stdout="/workspace/podq/held/opt-inkling-wait/ar_ink_t1.job\n",
                stderr="",
            )
            res = poll_podq_job(pod, "ar_ink_t1.job")
            self.assertEqual(res["state"], "HELD_BY_DIRECTOR")
            self.assertEqual(res["pod"], "pod_doc_b")
            self.assertEqual(mock_ssh.call_count, 1)
            sent_cmd = mock_ssh.call_args[0][1]
            # Strictly read-only probe: NEVER mutates held/ or queue/
            for forbidden in ("mv ", "rm ", "touch ", "chmod "):
                self.assertNotIn(forbidden, sent_cmd)

        # 2. Verify DONE / FAILED / RUNNING / QUEUED via mocked ssh_cmd
        for bucket, exp_state in (
            ("done", "DONE"),
            ("failed", "FAILED"),
            ("running", "RUNNING"),
            ("queue", "QUEUED"),
        ):
            with mock.patch("benchmarks.ssh_cmd") as mock_ssh:
                mock_ssh.return_value = subprocess.CompletedProcess(
                    args=["ssh"],
                    returncode=0,
                    stdout=f"/workspace/podq/{bucket}/ar_test.job\n",
                    stderr="",
                )
                res = poll_podq_job(pod, "ar_test.job")
                self.assertEqual(res["state"], exp_state)

        # 3. Verify SSH_ERROR redacts IP, port, and SSH key path
        with mock.patch("benchmarks.ssh_cmd") as mock_ssh:
            mock_ssh.return_value = subprocess.CompletedProcess(
                args=["ssh"],
                returncode=255,
                stdout="",
                stderr="ssh: connect to host 203.0.113.55 port 22022: Connection refused (-i /home/testuser/.ssh/id_ed25519)",
            )
            res = poll_podq_job(pod, "ar_test.job")
            self.assertEqual(res["state"], "SSH_ERROR")
            self.assertNotIn("203.0.113.55", res["detail"])
            self.assertNotIn("22022", res["detail"])
            self.assertNotIn("id_ed25519", res["detail"])

        # 4. Verify TimeoutExpired maps cleanly to SSH_ERROR
        with mock.patch("benchmarks.ssh_cmd", side_effect=subprocess.TimeoutExpired(cmd="ssh", timeout=30)):
            res_to = poll_podq_job(pod, "ar_test.job")
            self.assertEqual(res_to["state"], "SSH_ERROR")

    def test_fetch_podq_receipt_and_submit_podq_job_mocked(self) -> None:
        pod = self._dummy_pod()
        base_sha = "6110260768511ac3"
        head_sha = "deadbeef12345678"

        # Build an in-memory tar archive with valid launch logs + a traversal attempt
        tar_buf = io.BytesIO()
        with tarfile.open(fileobj=tar_buf, mode="w") as tf:
            for arc_name, body in (
                ("1024x1/base-0/launch.log", b"base ok\n"),
                ("1024x1/head-0/launch.log", b"head ok\n"),
                ("../escape.log", b"should never be extracted\n"),
            ):
                ti = tarfile.TarInfo(name=arc_name)
                ti.size = len(body)
                tf.addfile(ti, io.BytesIO(body))
        tar_bytes = tar_buf.getvalue()

        result_payload = {
            "row": "inkling2-mini-sft-lora-1gpu",
            "base_commit": base_sha,
            "head_commit": head_sha,
            "repeats": 3,
            "points_complete": False,
            "verdict": {"pass": True, "gain": 1.04},
            "points": [
                {
                    "point": "1024x1",
                    "base_fits": True,
                    "head_fits": True,
                    "fit_problems": [],
                    "checks": {"step1_loss": {"pass": True}},
                    "printed": {"update": {"pass": True, "stepped_parameters": {"base": 96, "head": 96}}},
                    "base_step1_grad_norm": 0.5,
                    "head_step1_grad_norm": 0.5,
                    "base_peak_allocated_gib": 50.0,
                    "head_peak_allocated_gib": 50.1,
                    "speedup": 1.04,
                    "within_noise": False,
                }
            ],
        }

        def _fake_scp_from_pod(_pod: dict[str, Any], _rpath: str, lpath: Path, timeout: int = 60) -> subprocess.CompletedProcess[str]:
            lpath.parent.mkdir(parents=True, exist_ok=True)
            lpath.write_text(json.dumps(result_payload), encoding="utf-8")
            return subprocess.CompletedProcess(args=["scp"], returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as td:
            local_dir = Path(td) / "receipt"
            with (
                mock.patch("benchmarks.scp_from_pod", side_effect=_fake_scp_from_pod),
                mock.patch(
                    "benchmarks.subprocess.run",
                    return_value=subprocess.CompletedProcess(args=["ssh"], returncode=0, stdout=tar_bytes, stderr=b""),
                ),
            ):
                rec = fetch_podq_receipt(pod, "/tmp/halo_podq/job1/out", local_dir)
                self.assertTrue(rec["ok"], rec)
                self.assertEqual(rec["launch_log_count"], 2)
                self.assertTrue(rec["fallback_audit"]["backend_parity_ok"])
                self.assertFalse((Path(td) / "escape.log").exists())

                ev = evaluate_compare_result(
                    Path(rec["result_json"]),
                    local_dir,
                    current_champion_geomean=2.9,
                    require_full_matrix=False,
                    compare_base_sha=base_sha,
                    expected_head_sha=head_sha,
                    expected_row="inkling2-mini-sft-lora-1gpu",
                    min_repeats=3,
                )
                self.assertTrue(ev["eligible_to_promote"], ev)
                self.assertTrue(ev["backend_parity_ok"])

            # Verify atomic .tmp upload + mv in submit_podq_job
            job_file = Path(td) / "ar_submit_test.job"
            job_file.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
            with (
                mock.patch("benchmarks.ssh_cmd") as mock_ssh,
                mock.patch("benchmarks.scp_to_pod") as mock_scp,
            ):
                mock_ssh.return_value = subprocess.CompletedProcess(args=["ssh"], returncode=0, stdout="", stderr="")
                mock_scp.return_value = subprocess.CompletedProcess(args=["scp"], returncode=0, stdout="", stderr="")
                ok_sub, remote_final = submit_podq_job(pod, job_file)
                self.assertTrue(ok_sub, remote_final)
                self.assertEqual(remote_final, "/workspace/podq/queue/ar_submit_test.job")
                uploaded_remote = mock_scp.call_args[0][2]
                self.assertTrue(uploaded_remote.endswith(".tmp"))
                mv_cmd = mock_ssh.call_args_list[-1][0][1]
                self.assertIn("mv -f", mv_cmd)
                self.assertIn("/workspace/podq/queue/ar_submit_test.job", mv_cmd)

    def test_cmd_podq_watch_held_failed_and_done_closed_loop(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            wt = root / "wt"
            c0, c1, c2, _c3 = _init_temp_git_repo(repo)
            db_path = root / "mem.db"
            cfg_path = root / "target.yaml"
            cfg_obj = {
                "halo_repo": str(repo),
                "worktree_root": str(wt),
                "artifacts_root": str(root / "artifacts"),
                "immutable_baseline_commit": c0,
                "t1_min_gain_ratio": 1.005,
                "t1_require_outside_noise": True,
                "max_vram_regression_gib": 0.75,
                "max_step1_grad_norm_rel_diff": 0.005,
                "targets": {
                    "gpu_inkling_sft": {
                        "row_id": "inkling2-mini-sft-lora-1gpu",
                        "baseline_commit": c0,
                        "champion_commit": c1,
                        "champion_geomean": 2.9,
                        "default_pod": "pod_b",
                        "compare_min_repeats": 3,
                        "t1_repeats": 3,
                    }
                },
                "pods": {
                    "pod_b": {
                        "host": "198.51.100.42",
                        "port": 22022,
                        "user": "root",
                        "ssh_key": "~/.ssh/id_ed25519",
                        "num_gpus": 1,
                        "python": "python3",
                        "remote_repo": "/workspace/halo-repo",
                        "remote_scratch": "/tmp/halo_ar",
                    }
                },
            }
            cfg_path.write_text(json.dumps(cfg_obj), encoding="utf-8")

            mem = ResearchMemory(db_path)
            mem.upsert_atom_from_profile(
                {
                    "id": "atom_watch_1",
                    "target": "gpu_inkling_sft",
                    "workload_key": "gpu_8192x1",
                    "lane": "backward_update",
                    "operation": "attn_res",
                    "runtime_share": 12.0,
                    "bound": "memory_bandwidth",
                    "theoretical_headroom": "test",
                    "target_files": ["halo/kernels/sample.py"],
                    "affected_workloads": ["8192x1"],
                    "correctness_contract": "exact",
                }
            )
            mem.add_hypothesis(
                {
                    "id": "hyp_watch_1",
                    "atom_id": "atom_watch_1",
                    "op_type": "invent",
                    "title": "Watch closed loop test",
                    "mechanism": "fuse kernel",
                    "stage_gain_pct": 10.0,
                    "confidence": 0.9,
                    "experiment_cost": 1.0,
                    "status": "synthesized",
                    "origin": "autoresearch_autonomous",
                }
            )
            mem.close()

            def _make_ns(**overrides: Any) -> Any:
                base = dict(
                    target="gpu_inkling_sft",
                    job="ar_watch_1.job",
                    hypothesis="hyp_watch_1",
                    patch_sha=c2,
                    base_sha=c1,
                    remote_out_dir="/tmp/halo_podq/ar_watch_1/out",
                    tier="T1",
                    pod="pod_b",
                    poll_interval=1,
                    max_wait_s=5,
                    promote=True,
                    against_official_baseline=False,
                    auto_reprofile=False,
                )
                base.update(overrides)
                return _engine_mod.argparse.Namespace(**base)

            def _open_temp_mem() -> ResearchMemory:
                return ResearchMemory(db_path)

            # A. HELD_BY_DIRECTOR returns cleanly without touching DB or git refs
            with (
                contextlib.redirect_stdout(io.StringIO()),
                mock.patch.object(_engine_mod, "TARGET_CFG", cfg_path),
                mock.patch.object(_engine_mod, "ResearchMemory", side_effect=_open_temp_mem),
                mock.patch.object(
                    _engine_mod,
                    "poll_podq_job",
                    return_value={"state": "HELD_BY_DIRECTOR", "path": "/workspace/podq/held/opt-inkling-wait/ar_watch_1.job", "pod": "pod_b", "detail": "held"},
                ),
            ):
                res_held = cmd_podq_watch(_make_ns())
                self.assertEqual(res_held["status"], "HELD_BY_DIRECTOR")
                m_chk = ResearchMemory(db_path)
                self.assertEqual(m_chk.summary_counts()["experiments"], 0)
                m_chk.close()

            # B. FAILED records T1_FAILED inheriting origin
            with (
                contextlib.redirect_stdout(io.StringIO()),
                mock.patch.object(_engine_mod, "TARGET_CFG", cfg_path),
                mock.patch.object(_engine_mod, "ResearchMemory", side_effect=_open_temp_mem),
                mock.patch.object(
                    _engine_mod,
                    "poll_podq_job",
                    return_value={"state": "FAILED", "path": "/workspace/podq/failed/ar_watch_1.job", "pod": "pod_b", "detail": "failed"},
                ),
                mock.patch.object(_engine_mod, "fetch_podq_job_log_tail", return_value="RuntimeError: OOM"),
            ):
                res_fail = cmd_podq_watch(_make_ns())
                self.assertEqual(res_fail["status"], "FAILED")
                self.assertEqual(res_fail["verdict"], "T1_FAILED")
                m_chk = ResearchMemory(db_path)
                exp_row = dict(m_chk.conn.execute("SELECT verdict, origin FROM experiments ORDER BY created_at DESC LIMIT 1").fetchone())
                self.assertEqual(exp_row["verdict"], "T1_FAILED")
                self.assertEqual(exp_row["origin"], "autoresearch_autonomous")
                m_chk.close()

            # C. DONE fetches receipt, evaluates locally, promotes provisional ref & records PROVISIONAL_WIN
            def _fake_fetch_receipt(_pod: dict[str, Any], _rdir: str, local_dir: Path, **_kw: Any) -> dict[str, Any]:
                local_dir.mkdir(parents=True, exist_ok=True)
                for sub in ("1024x1/base-0", "1024x1/head-0"):
                    lp = local_dir / sub / "launch.log"
                    lp.parent.mkdir(parents=True, exist_ok=True)
                    lp.write_text("ok\n", encoding="utf-8")
                rp = local_dir / "result.json"
                rp.write_text(
                    json.dumps(
                        {
                            "row": "inkling2-mini-sft-lora-1gpu",
                            "base_commit": c1,
                            "head_commit": c2,
                            "repeats": 3,
                            "points_complete": False,
                            "verdict": {"pass": True, "gain": 1.05},
                            "points": [
                                {
                                    "point": "1024x1",
                                    "base_fits": True,
                                    "head_fits": True,
                                    "fit_problems": [],
                                    "checks": {"step1_loss": {"pass": True}},
                                    "printed": {"update": {"pass": True, "stepped_parameters": {"base": 96, "head": 96}}},
                                    "base_step1_grad_norm": 0.5,
                                    "head_step1_grad_norm": 0.5,
                                    "base_peak_allocated_gib": 50.0,
                                    "head_peak_allocated_gib": 50.1,
                                    "speedup": 1.05,
                                    "within_noise": False,
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                return {"ok": True, "result_json": str(rp), "local_dir": str(local_dir), "launch_log_count": 2, "errors": []}

            with (
                contextlib.redirect_stdout(io.StringIO()),
                mock.patch.object(_engine_mod, "TARGET_CFG", cfg_path),
                mock.patch.object(_engine_mod, "ResearchMemory", side_effect=_open_temp_mem),
                mock.patch.object(
                    _engine_mod,
                    "poll_podq_job",
                    return_value={"state": "DONE", "path": "/workspace/podq/done/ar_watch_1.job", "pod": "pod_b", "detail": "done"},
                ),
                mock.patch.object(_engine_mod, "fetch_podq_receipt", side_effect=_fake_fetch_receipt),
            ):
                res_done = cmd_podq_watch(_make_ns(promote=True))
                self.assertEqual(res_done["status"], "DONE")
                self.assertEqual(res_done["verdict"], "PROVISIONAL_WIN")
                self.assertEqual(res_done["promotion_scope"], "provisional_only")
                mgr = GitExperimentManager(repo, wt)
                self.assertEqual(mgr.resolve_sha("refs/autoresearch/gpu_inkling_sft/provisional"), c2)
                m_chk = ResearchMemory(db_path)
                hyp_st = m_chk.conn.execute("SELECT status FROM hypotheses WHERE id='hyp_watch_1'").fetchone()["status"]
                self.assertEqual(hyp_st, "t1_promoted")
                m_chk.close()


class TestGepaCombineAndDropOne(unittest.TestCase):
    def _make_feature_branch(
        self,
        mgr: GitExperimentManager,
        base_sha: str,
        slug: str,
        files: dict[str, str],
        commit_msg: str,
    ) -> str:
        with mgr.named_worktree(base_sha, slug, keep_branch=True, overwrite_branch=True) as (wt_path, branch):
            for rel, content in files.items():
                fp = wt_path / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(content, encoding="utf-8")
            mgr.commit_all(wt_path, commit_msg)
            return branch

    def test_combine_branches_clean_conflict_isolation_and_drop_one(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            wt = Path(td) / "wt"
            shas = _init_temp_git_repo(repo)
            base_sha = shas[-1]
            mgr = GitExperimentManager(repo, wt)
            policy_cfg = {
                "readonly_paths": ["scripts/benchmarks/reference/"],
                "forbidden_dep_files": ["pyproject.toml"],
            }

            br_a = self._make_feature_branch(
                mgr,
                base_sha,
                "feat_a",
                {"halo/kernels/feat_a.py": "def opt_a(x: int) -> int:\n    return x * 2\n"},
                "Add clean kernel optimization A",
            )
            br_b = self._make_feature_branch(
                mgr,
                base_sha,
                "feat_b",
                {"halo/kernels/feat_b.py": "def opt_b(x: int) -> int:\n    return x + 4\n"},
                "Add clean kernel optimization B",
            )
            br_c = self._make_feature_branch(
                mgr,
                base_sha,
                "feat_c",
                {"halo/kernels/feat_c.py": "def opt_c(x: int) -> int:\n    return x - 1\n"},
                "Add clean kernel optimization C",
            )
            # Conflict branch edits exact same file as br_a with incompatible lines
            br_conflict = self._make_feature_branch(
                mgr,
                base_sha,
                "feat_conflict",
                {"halo/kernels/feat_a.py": "def opt_a(x: int) -> int:\n    return x * 999\n"},
                "Conflicting change on feat_a",
            )

            # (a) 2 non-conflicting branches stack cleanly + linter passes
            res_ab = mgr.combine_branches(base_sha, [br_a, br_b], "ab_clean", policy_cfg=policy_cfg)
            self.assertTrue(res_ab["ok"], res_ab)
            self.assertTrue(res_ab["linter_ok"])
            self.assertEqual(res_ab["violations"], [])
            self.assertEqual(res_ab["combined_branch"], "ar/combine_ab_clean")
            self.assertEqual(res_ab["applied_branches"], [br_a, br_b])
            self.assertEqual(res_ab["skipped_conflicts"], [])
            self.assertEqual(sorted(res_ab["changed_files"]), ["halo/kernels/feat_a.py", "halo/kernels/feat_b.py"])
            self.assertGreater(res_ab["diff_lines"], 0)
            self.assertTrue(mgr.file_exists_at_ref(res_ab["combined_commit"], "halo/kernels/feat_a.py"))
            self.assertTrue(mgr.file_exists_at_ref(res_ab["combined_commit"], "halo/kernels/feat_b.py"))

            # (b) 1 conflicting branch cleanly aborted & reported in skipped_conflicts while the other 2/3 still stack
            res_conf = mgr.combine_branches(
                base_sha,
                [br_a, br_conflict, br_b, br_c],
                "abc_with_conflict",
                policy_cfg=policy_cfg,
            )
            self.assertTrue(res_conf["ok"], res_conf)
            self.assertTrue(res_conf["linter_ok"])
            self.assertEqual(res_conf["applied_branches"], [br_a, br_b, br_c])
            self.assertEqual(len(res_conf["skipped_conflicts"]), 1)
            self.assertEqual(res_conf["skipped_conflicts"][0]["branch"], br_conflict)
            self.assertIn("halo/kernels/feat_a.py", res_conf["skipped_conflicts"][0]["conflicting_files"])
            self.assertEqual(
                sorted(res_conf["changed_files"]),
                ["halo/kernels/feat_a.py", "halo/kernels/feat_b.py", "halo/kernels/feat_c.py"],
            )

            # (c) Drop-one leave-one-out subsets work cleanly
            ablations = mgr.combine_drop_one_ablations(
                base_sha,
                res_conf["applied_branches"],
                "abc_with_conflict",
                policy_cfg=policy_cfg,
            )
            self.assertEqual(len(ablations), 3)
            expected_files_per_drop = [
                ["halo/kernels/feat_b.py", "halo/kernels/feat_c.py"],
                ["halo/kernels/feat_a.py", "halo/kernels/feat_c.py"],
                ["halo/kernels/feat_a.py", "halo/kernels/feat_b.py"],
            ]
            for idx, (ab, exp_files) in enumerate(zip(ablations, expected_files_per_drop)):
                self.assertTrue(ab["ok"], ab)
                self.assertEqual(ab["combined_branch"], f"ar/combine_abc_with_conflict_drop_{idx}")
                self.assertEqual(sorted(ab["changed_files"]), exp_files)

            # (d) Combined diff linter enforcement rejects -Ofast
            br_bad = self._make_feature_branch(
                mgr,
                base_sha,
                "feat_bad",
                {"halo/kernels/bad.py": "CFLAGS = ['-O3', '-Ofast']\n"},
                "Unsafe fast math flag",
            )
            res_bad = mgr.combine_branches(base_sha, [br_a, br_bad], "bad_lint", policy_cfg=policy_cfg)
            self.assertFalse(res_bad["ok"])
            self.assertFalse(res_bad["linter_ok"])
            self.assertTrue(any("NUMERICS_VOID" in v for v in res_bad["violations"]))


class TestT0BenchScriptValidatorAndSynthesizer(unittest.TestCase):
    VALID_T0_SCRIPT = """import json
import statistics
import torch
from halo.kernels.sample import real_hot_symbol


def main() -> None:
    x = torch.randn(16, 16)
    ref = x + 0
    out = real_hot_symbol(x)
    max_abs_diff = float((out - ref).abs().max().item())
    torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)
    base_ms = []
    cand_ms = []
    for _ in range(5):
        s0 = torch.cuda.Event(enable_timing=True)
        e0 = torch.cuda.Event(enable_timing=True)
        s0.record()
        _ = x + 0
        e0.record()
        torch.cuda.synchronize()
        base_ms.append(s0.elapsed_time(e0))

        s1 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        s1.record()
        _ = real_hot_symbol(x)
        e1.record()
        torch.cuda.synchronize()
        cand_ms.append(s1.elapsed_time(e1))
    b_med = statistics.median(base_ms)
    c_med = statistics.median(cand_ms)
    print(json.dumps({"parity_ok": True, "speedup": b_med / max(c_med, 1e-6), "max_abs_diff": max_abs_diff}))


if __name__ == "__main__":
    main()
"""

    def test_validate_t0_bench_script_accepts_valid_and_rejects_invalid(self) -> None:
        ok, errs = validate_t0_bench_script(
            self.VALID_T0_SCRIPT,
            expected_symbols=["real_hot_symbol"],
            target_files=["halo/kernels/sample.py"],
        )
        self.assertTrue(ok, errs)
        self.assertEqual(errs, [])

        # 1. Syntax error rejected
        ok_syn, errs_syn = validate_t0_bench_script("def broken(:\n    pass\n")
        self.assertFalse(ok_syn)
        self.assertTrue(any("SYNTAX_ERROR" in e for e in errs_syn), errs_syn)

        # 2. Missing halo. import rejected
        no_halo = """import json
import statistics
import time

def main() -> None:
    t0 = time.perf_counter()
    max_abs_diff = 0.0
    dt = statistics.median([time.perf_counter() - t0])
    print(json.dumps({"parity_ok": True, "speedup": 1.0 + dt, "max_abs_diff": max_abs_diff}))
"""
        ok_nh, errs_nh = validate_t0_bench_script(no_halo)
        self.assertFalse(ok_nh)
        self.assertTrue(any("MISSING_HALO_IMPORT" in e for e in errs_nh), errs_nh)

        # 3. Missing parity check rejected (comments cannot spoof AST!)
        no_parity = """import json
import statistics
import time
from halo.kernels.sample import real_hot_symbol

def main() -> None:
    # assert_close is only in a comment
    t0 = time.perf_counter()
    _ = real_hot_symbol(1)
    dt = statistics.median([time.perf_counter() - t0])
    print(json.dumps({"parity_ok": True, "speedup": 1.0 + dt}))
"""
        ok_np, errs_np = validate_t0_bench_script(no_parity)
        self.assertFalse(ok_np)
        self.assertTrue(any("MISSING_PARITY_CHECK" in e for e in errs_np), errs_np)

        # 4. Missing timing rejected
        no_timing = """import json
import math
from halo.kernels.sample import real_hot_symbol

def main() -> None:
    val = real_hot_symbol(1.0)
    assert math.isfinite(val)
    print(json.dumps({"parity_ok": True, "speedup": 1.0}))
"""
        ok_nt, errs_nt = validate_t0_bench_script(no_timing)
        self.assertFalse(ok_nt)
        self.assertTrue(any("MISSING_PAIRED_TIMING" in e for e in errs_nt), errs_nt)

        # 5. Missing JSON output rejected
        no_json = """import math
import time
from halo.kernels.sample import real_hot_symbol

def main() -> None:
    t0 = time.perf_counter()
    val = real_hot_symbol(1.0)
    assert math.isfinite(val)
    print(time.perf_counter() - t0)
"""
        ok_nj, errs_nj = validate_t0_bench_script(no_json)
        self.assertFalse(ok_nj)
        self.assertTrue(any("MISSING_JSON_OUTPUT" in e for e in errs_nj), errs_nj)
        self.assertTrue(any("parity_ok" in e for e in errs_nj), errs_nj)
        self.assertTrue(any("speedup" in e for e in errs_nj), errs_nj)

        # 6. Ruff F/E9 error rejected when ruff is installed
        if shutil.which("ruff"):
            bad_ruff = self.VALID_T0_SCRIPT.replace("import json\n", "import json\nimport unused_fake_mod\n")
            ok_rf, errs_rf = validate_t0_bench_script(bad_ruff)
            self.assertFalse(ok_rf)
            self.assertTrue(any("RUFF_F_E9_ERROR" in e for e in errs_rf), errs_rf)

    def test_synthesize_t0_bench_script_repairs_invalid_first_draft(self) -> None:
        bad_draft = "```python\nimport json\nfrom halo.kernels.sample import real_hot_symbol\nprint(real_hot_symbol(1))\n```"
        good_draft = f"```python\n{self.VALID_T0_SCRIPT}\n```"

        class _FakeProviders:
            def __init__(self) -> None:
                self.calls = 0

            def openrouter_chat(self, **_kwargs: Any) -> tuple[int, str, dict[str, Any]]:
                self.calls += 1
                if self.calls == 1:
                    return 101, bad_draft, {}
                return 102, good_draft, {}

        with tempfile.TemporaryDirectory() as td:
            out_py = Path(td) / "t0_bench.py"
            res = synthesize_t0_bench_script(
                _FakeProviders(),  # type: ignore[arg-type]
                atom={"id": "atom_1", "target": "gpu_inkling_sft", "target_files": ["halo/kernels/sample.py"], "hot_symbols": ["real_hot_symbol"], "correctness_contract": "exact"},
                hyp={"id": "hyp_1", "title": "Optimize sample", "mechanism": "fuse", "target_file": "halo/kernels/sample.py", "target_symbols": ["real_hot_symbol"]},
                patch_diff="+def real_hot_symbol(x): return x\n",
                target_cfg={"model_family": "inkling2", "architecture_facts": {"hidden_size": 2304}},
                out_path=out_py,
            )
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["repair_turns"], 1)
            self.assertEqual(res["provider_call_ids"], [101, 102])
            self.assertTrue(out_py.exists())
            self.assertEqual(res["sha256"], hashlib.sha256(out_py.read_bytes()).hexdigest())


class TestCliV41SubcommandsAndAlexandria(unittest.TestCase):
    def test_cli_help_for_combine_podq_watch_and_v41_flags(self) -> None:
        engine_py = Path(__file__).resolve().parent.parent / "engine.py"
        expected_flags = {
            "combine": ["--target", "--branches", "--from-promoted", "--slug", "--drop-one", "--via-podq", "--tier", "--pod", "--pod-spec"],
            "podq-watch": [
                "--target", "--job", "--hypothesis", "--patch-sha", "--base-sha",
                "--remote-out-dir", "--tier", "--pod", "--poll-interval", "--max-wait-s",
                "--promote", "--against-official-baseline", "--auto-reprofile",
            ],
            "synthesize": ["--emit-t0-bench", "--min-e2e-gain-pct", "--force", "--allow-unprofiled"],
            "research": ["--use-alexandria"],
            "execute": ["--wait-podq", "--submit", "--via-podq"],
            "loop": ["--wait-podq", "--submit", "--via-podq", "--min-e2e-gain-pct", "--force", "--allow-unprofiled"],
        }
        for subcmd, flags in expected_flags.items():
            res = subprocess.run(
                ["python3", str(engine_py), subcmd, "--help"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"{subcmd} --help failed: {res.stderr}")
            for fl in flags:
                self.assertIn(fl, res.stdout, f"{fl} missing in `{subcmd} --help`")

    def test_alexandria_formatter_and_v41_report_header(self) -> None:
        formatted = _format_alexandria_evidence(
            {
                "results": [
                    {
                        "title": "FlashAttention-4 SM120 Notes",
                        "url": "https://arxiv.org/abs/2501.00001",
                        "summary": "Tile scheduling for Blackwell SM120 shared memory.",
                    }
                ]
            }
        )
        self.assertIn("FlashAttention-4 SM120 Notes", formatted)
        self.assertIn("https://arxiv.org/abs/2501.00001", formatted)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_path = root / "mem.db"
            cfg_path = root / "target.yaml"
            cfg_path.write_text(
                json.dumps(
                    {
                        "artifacts_root": str(root / "artifacts"),
                        "targets": {"gpu_inkling_sft": {"model_family": "inkling2", "architecture_type": "moe", "nproc": 1}},
                        "pods": {},
                    }
                ),
                encoding="utf-8",
            )
            ResearchMemory(db_path).close()
            with (
                contextlib.redirect_stdout(io.StringIO()),
                mock.patch.object(_engine_mod, "TARGET_CFG", cfg_path),
                mock.patch.object(_engine_mod, "ResearchMemory", side_effect=lambda: ResearchMemory(db_path)),
            ):
                _engine_mod.cmd_report(_engine_mod.argparse.Namespace(target="all"))
            latest_md = root / "artifacts" / "latest" / "provenance_and_ledger.md"
            self.assertTrue(latest_md.exists())
            self.assertIn("HALO AutoResearch v4.1", latest_md.read_text(encoding="utf-8"))

    def test_cmd_combine_with_drop_one_and_via_podq_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            wt = root / "wt"
            shas = _init_temp_git_repo(repo)
            base_sha = shas[0]
            champ_sha = shas[-1]
            mgr = GitExperimentManager(repo, wt)
            for slug, fname, code in (
                ("c_a", "halo/kernels/c_a.py", "def ka(x: int) -> int:\n    return x + 1\n"),
                ("c_b", "halo/kernels/c_b.py", "def kb(x: int) -> int:\n    return x + 2\n"),
            ):
                with mgr.named_worktree(champ_sha, slug, keep_branch=True, overwrite_branch=True) as (wtp, _br):
                    fp = wtp / fname
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    fp.write_text(code, encoding="utf-8")
                    mgr.commit_all(wtp, f"Add {slug}")

            cfg_path = root / "target.yaml"
            cfg_path.write_text(
                json.dumps(
                    {
                        "halo_repo": str(repo),
                        "worktree_root": str(wt),
                        "artifacts_root": str(root / "artifacts"),
                        "immutable_baseline_commit": base_sha,
                        "readonly_paths": ["scripts/benchmarks/reference/"],
                        "forbidden_dep_files": ["pyproject.toml"],
                        "targets": {
                            "gpu_inkling_sft": {
                                "row_id": "inkling2-mini-sft-lora-1gpu",
                                "baseline_commit": base_sha,
                                "champion_commit": champ_sha,
                                "compare_min_repeats": 3,
                                "t1_repeats": 3,
                                "t1_points": ["1024x1", "8192x1"],
                                "default_pod": "pod_b",
                                "nproc": 1,
                            }
                        },
                        "pods": {
                            "pod_b": {
                                "host": "192.0.2.10",
                                "port": 22022,
                                "user": "root",
                                "ssh_key": "~/.ssh/id_ed25519",
                                "num_gpus": 1,
                                "python": "/workspace/venv/bin/python",
                                "remote_repo": "/workspace/halo-repo",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            ns = _engine_mod.argparse.Namespace(
                target="gpu_inkling_sft",
                branches="ar/c_a,ar/c_b",
                from_promoted=False,
                base_ref=None,
                slug="e2e_ab",
                drop_one=True,
                via_podq=True,
                submit=False,
                tier="T1",
                pod="pod_b",
                pod_spec="any",
                podq_timeout_min=45,
                remote_bundle_dir="/workspace/bundles/autoresearch",
            )
            with (
                contextlib.redirect_stdout(io.StringIO()),
                mock.patch.object(_engine_mod, "TARGET_CFG", cfg_path),
            ):
                out = _engine_mod.cmd_combine(ns)
            self.assertEqual(out["status"], "COMBINE_OK", out)
            self.assertEqual(out["combined_branch"], "ar/combine_e2e_ab")
            self.assertEqual(out["podq"]["status"], "PODQ_JOB_READY")
            self.assertTrue(Path(out["podq"]["job_file"]).exists())
            self.assertTrue(Path(out["podq"]["bundle_file"]).exists())
            self.assertEqual(len(out["drop_one_ablations"]), 2)
            for idx, ab in enumerate(out["drop_one_ablations"]):
                self.assertEqual(ab["combined_branch"], f"ar/combine_e2e_ab_drop_{idx}")
                self.assertEqual(ab["podq"]["status"], "PODQ_JOB_READY")
                self.assertTrue(Path(ab["podq"]["job_file"]).exists())


class TestPhase0HonestyAndGuardrails(unittest.TestCase):
    def test_stage_gain_sanity_flags_double_discount(self) -> None:
        warns = check_stage_gain_sanity(teacher_stage_gain=12.0, judge_stage_gain=0.7, runtime_share=6.5)
        self.assertTrue(any("POSSIBLE_DOUBLE_DISCOUNT" in w for w in warns), warns)
        self.assertTrue(any("LIKELY_E2E_PRE_DISCOUNT" in w for w in warns), warns)

        clean = check_stage_gain_sanity(teacher_stage_gain=25.0, judge_stage_gain=20.0, runtime_share=10.0)
        self.assertEqual(clean, [])

    def test_e2e_synthesis_floor_blocks_low_gain_and_honors_overrides(self) -> None:
        low_hyp = {"expected_e2e_gain_pct": 0.046}
        prof_atom = {"runtime_share": 6.5}
        static_atom = {"runtime_share": 0.0}

        ok_low, msg_low = check_e2e_synthesis_floor(low_hyp, prof_atom)
        self.assertFalse(ok_low)
        self.assertIn("BELOW_E2E_SYNTHESIS_FLOOR", msg_low)

        ok_force, msg_force = check_e2e_synthesis_floor(low_hyp, prof_atom, force=True)
        self.assertTrue(ok_force)
        self.assertEqual(msg_force, "bypassed_by_force")

        ok_static_no, msg_static_no = check_e2e_synthesis_floor({"expected_e2e_gain_pct": 0.0}, static_atom)
        self.assertFalse(ok_static_no)
        self.assertIn("allow-unprofiled", msg_static_no)

        ok_static_yes, msg_static_yes = check_e2e_synthesis_floor(
            {"expected_e2e_gain_pct": 0.0}, static_atom, allow_unprofiled=True
        )
        self.assertTrue(ok_static_yes)
        self.assertEqual(msg_static_yes, "allowed_unprofiled_static_atom")

        ok_pass, _ = check_e2e_synthesis_floor({"expected_e2e_gain_pct": 0.45}, prof_atom, min_e2e_gain_pct=0.3)
        self.assertTrue(ok_pass)

    def test_cmd_synthesize_enforces_e2e_floor_without_calling_coder(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            wt = root / "wt"
            shas = _init_temp_git_repo(repo)
            db_path = root / "mem.db"
            cfg_path = root / "target.yaml"
            cfg_path.write_text(
                json.dumps(
                    {
                        "halo_repo": str(repo),
                        "worktree_root": str(wt),
                        "artifacts_root": str(root / "artifacts"),
                        "immutable_baseline_commit": shas[0],
                        "targets": {
                            "gpu_inkling_sft": {
                                "row_id": "inkling2-mini-sft-lora-1gpu",
                                "baseline_commit": shas[0],
                                "champion_commit": shas[-1],
                            }
                        },
                        "pods": {},
                    }
                ),
                encoding="utf-8",
            )
            mem = ResearchMemory(db_path)
            mem.upsert_atom_from_profile(
                {
                    "id": "atom_tiny",
                    "target": "gpu_inkling_sft",
                    "workload_key": "gpu_8192x1",
                    "lane": "forward",
                    "operation": "tiny_op",
                    "runtime_share": 6.5,
                    "bound": "memory_bandwidth",
                    "theoretical_headroom": "measured share only",
                    "target_files": ["halo/kernels/sample.py"],
                    "affected_workloads": ["8192x1"],
                    "correctness_contract": "exact",
                }
            )
            mem.add_hypothesis(
                {
                    "id": "hyp_tiny_0046",
                    "atom_id": "atom_tiny",
                    "op_type": "invent",
                    "title": "Negligible gain hyp",
                    "mechanism": "minor tweak",
                    "stage_gain_pct": 0.7,
                    "confidence": 0.8,
                    "experiment_cost": 1.0,
                    "status": "approved",
                    "origin": "autoresearch_autonomous",
                }
            )
            mem.close()

            ns = _engine_mod.argparse.Namespace(
                target="gpu_inkling_sft",
                hypothesis="hyp_tiny_0046",
                coder_profile="full",
                coder_model=None,
                reasoning_effort=None,
                max_repairs=1,
                from_provisional=False,
                slug=None,
                emit_t0_bench=False,
                min_e2e_gain_pct=0.3,
                force=False,
                allow_unprofiled=False,
            )
            buf = io.StringIO()
            with (
                contextlib.redirect_stdout(buf),
                mock.patch.object(_engine_mod, "TARGET_CFG", cfg_path),
                mock.patch.object(_engine_mod, "ResearchMemory", side_effect=lambda: ResearchMemory(db_path)),
                mock.patch.object(_engine_mod, "synthesize_and_repair_patch") as mock_synth,
            ):
                _engine_mod.cmd_synthesize(ns)
                mock_synth.assert_not_called()
            payload = json.loads(buf.getvalue())
            self.assertFalse(payload["ok"])
            self.assertEqual(payload["status"], "SKIPPED_BELOW_E2E_FLOOR")

    def test_audit_research_context_origin_audit_and_context_sha(self) -> None:
        clean = audit_research_context(
            "System prompt for kernel profiling.",
            "ATOM: gpu_op | runtime_share=12.0% | kernel source code only.",
            theoretical_headroom="12% step share, memory-bandwidth bound at 1.45 TB/s.",
        )
        self.assertEqual(clean["origin_audit"], "blind_autonomous")
        self.assertEqual(len(clean["context_sha"]), 16)
        self.assertEqual(clean["detected_markers"], [])
        self.assertEqual(clean["headroom_hints"], [])

        team = audit_research_context(
            "System prompt",
            "Notes from #halo SYNTHESIS doc for HALO-409 and seeded baseline.",
            theoretical_headroom="12% share",
        )
        self.assertEqual(team["origin_audit"], "team_informed")
        for marker in ("SYNTHESIS", "#halo", "HALO-", "seeded"):
            self.assertIn(marker, team["detected_markers"])
        self.assertNotEqual(team["context_sha"], clean["context_sha"])

        guided = audit_research_context(
            "System prompt",
            "ATOM: gpu_op | runtime_share=12.0%",
            theoretical_headroom="Fuse pass2 into single-pass kernel -> eliminate intermediate buffer.",
        )
        self.assertEqual(guided["origin_audit"], "hint_guided")
        self.assertTrue(len(guided["headroom_hints"]) >= 2)

    def test_cmd_research_context_audit_and_explicit_only_alexandria(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            wt = root / "wt"
            shas = _init_temp_git_repo(repo)
            db_path = root / "mem.db"
            cfg_path = root / "target.yaml"
            cfg_path.write_text(
                json.dumps(
                    {
                        "halo_repo": str(repo),
                        "worktree_root": str(wt),
                        "artifacts_root": str(root / "artifacts"),
                        "immutable_baseline_commit": shas[0],
                        "measured_sm120_facts": {"sm_count": 188, "max_smem_optin_bytes": 101376, "l2_cache_mib": 128.0},
                        "targets": {
                            "gpu_inkling_sft": {
                                "row_id": "inkling2-mini-sft-lora-1gpu",
                                "model_family": "inkling2",
                                "architecture_type": "moe",
                                "baseline_commit": shas[0],
                                "champion_commit": shas[-1],
                            }
                        },
                        "pods": {},
                        "providers": {
                            "openrouter": {
                                "presets": {"cheap": {"model": "test/coder", "reasoning_effort": "low"}},
                                "default_teacher_models": [{"model": "test/teacher", "reasoning_effort": "low"}],
                            },
                            "openai": {
                                "default_judge_model": "gpt-6.1-terra",
                                "default_judge_reasoning_effort": "high",
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            mem = ResearchMemory(db_path)
            mem.upsert_atom_from_profile(
                {
                    "id": "atom_res_1",
                    "target": "gpu_inkling_sft",
                    "workload_key": "gpu_8192x1",
                    "lane": "forward",
                    "operation": "sample_op",
                    "runtime_share": 15.0,
                    "bound": "memory_bandwidth",
                    "theoretical_headroom": "15% runtime share at 8192x1",
                    "target_files": ["halo/kernels/sample.py"],
                    "hot_symbols": ["real_hot_symbol"],
                    "affected_workloads": ["8192x1"],
                    "correctness_contract": "exact",
                }
            )
            mem.close()

            captured_teacher_prompts: list[str] = []
            captured_judge_sys: list[str] = []
            alex_calls: list[str] = []

            class _FakeHub:
                def __init__(self, _mem: ResearchMemory, _adir: Path) -> None:
                    self._cid = 0

                def tavily_search(self, _q: str, **_kw: Any) -> tuple[int, dict[str, Any]]:
                    self._cid += 1
                    # Return 0 technical URLs to prove Alexandria does NOT auto-trigger without --use-alexandria
                    return self._cid, {"answer": "summary", "results": [{"url": "https://example.com/blog"}]}

                def firecrawl_alexandria_discover(self, q: str, **_kw: Any) -> tuple[int, dict[str, Any]]:
                    alex_calls.append(q)
                    self._cid += 1
                    return self._cid, {"results": [{"title": "Primary Paper", "url": "https://arxiv.org/abs/2501.12345", "summary": "Key insight."}]}

                def firecrawl_scrape(self, _u: str, **_kw: Any) -> tuple[int, dict[str, Any]]:
                    self._cid += 1
                    return self._cid, {"data": {"markdown": "scraped"}}

                def openrouter_chat(self, system_prompt: str, user_prompt: str, **_kw: Any) -> tuple[int, str, dict[str, Any]]:
                    captured_teacher_prompts.append(user_prompt)
                    self._cid += 1
                    body = json.dumps(
                        {
                            "op_type": "invent",
                            "title": "Vectorize sample kernel",
                            "mechanism": "reduce loads",
                            "target_file": "halo/kernels/sample.py",
                            "target_symbols": ["real_hot_symbol"],
                            "stage_gain_pct": 18.0,
                            "confidence": 0.85,
                            "experiment_cost": 1.0,
                            "verification_plan": "t0",
                        }
                    )
                    return self._cid, body, {}

                def openai_judge(self, system_prompt: str, user_prompt: str, **_kw: Any) -> tuple[int, str, str, dict[str, Any]]:
                    captured_judge_sys.append(system_prompt)
                    self._cid += 1
                    body = json.dumps(
                        {
                            "approve": True,
                            "adjusted_stage_gain_pct": 0.7,
                            "adjusted_confidence": 0.8,
                            "experiment_cost": 1.0,
                            "critique": "ok",
                            "next_step": "test",
                        }
                    )
                    return self._cid, body, "openai_direct", {}

            base_ns = dict(
                target="gpu_inkling_sft",
                atom="atom_res_1",
                query=None,
                use_alexandria=False,
                teacher_idx=0,
                teacher_profile="cheap",
                teacher_model=None,
                reasoning_effort=None,
                judge_model=None,
            )

            # 1. Default run (use_alexandria=False): Alexandria MUST NOT auto-trigger
            buf1 = io.StringIO()
            with (
                contextlib.redirect_stdout(buf1),
                mock.patch.object(_engine_mod, "TARGET_CFG", cfg_path),
                mock.patch.object(_engine_mod, "ResearchMemory", side_effect=lambda: ResearchMemory(db_path)),
                mock.patch.object(_engine_mod, "ProviderHub", _FakeHub),
            ):
                _engine_mod.cmd_research(_engine_mod.argparse.Namespace(**base_ns))
            res1 = json.loads(buf1.getvalue())
            self.assertEqual(alex_calls, [])
            self.assertEqual(len(res1["context_sha"]), 16)
            self.assertEqual(res1["origin_audit"], "blind_autonomous")
            self.assertTrue(any("POSSIBLE_DOUBLE_DISCOUNT" in w for w in res1["stage_gain_warnings"]))
            self.assertIn("0-100", captured_judge_sys[0])
            self.assertIn("NOT whole-step E2E%", captured_judge_sys[0])
            hyp_art = root / "artifacts" / res1["run_id"] / f"{res1['hypothesis_id']}.json"
            self.assertTrue(hyp_art.exists())
            hyp_art_data = json.loads(hyp_art.read_text(encoding="utf-8"))
            self.assertEqual(hyp_art_data["context_sha"], res1["context_sha"])
            self.assertEqual(hyp_art_data["origin_audit"], "blind_autonomous")

            # 2. Explicit --use-alexandria=True: Alexandria IS called, evidence appended, call_id recorded
            buf2 = io.StringIO()
            with (
                contextlib.redirect_stdout(buf2),
                mock.patch.object(_engine_mod, "TARGET_CFG", cfg_path),
                mock.patch.object(_engine_mod, "ResearchMemory", side_effect=lambda: ResearchMemory(db_path)),
                mock.patch.object(_engine_mod, "ProviderHub", _FakeHub),
            ):
                _engine_mod.cmd_research(_engine_mod.argparse.Namespace(**{**base_ns, "use_alexandria": True}))
            res2 = json.loads(buf2.getvalue())
            self.assertEqual(len(alex_calls), 1)
            self.assertIn("Primary Paper", captured_teacher_prompts[-1])
            self.assertIn(2, res2["provider_chain"]["firecrawl"])

    def test_provider_health_separates_firecrawl_v1_410_and_never_tags_tavily_nebius(self) -> None:
        raw_calls: list[dict[str, Any]] = [
            {"id": 1, "provider": "tavily", "partner_track": "nebius", "status": "ok", "evidence_summary": "ok", "chars_or_tokens": 500, "created_at": "2026-12-10T03:00:00Z"},
            {"id": 2, "provider": "openrouter", "partner_track": "openrouter", "status": "ok", "evidence_summary": "ok", "chars_or_tokens": 2000, "created_at": "2026-12-10T03:01:00Z"},
        ]
        # 6 early OK + 20 historical /v1 HTTP 410 errors + 2 post-/v2 OK calls (28 total -> 71.4% hist fail, 100% post-v2)
        cid = 10
        for _ in range(6):
            raw_calls.append({"id": cid, "provider": "firecrawl", "partner_track": "firecrawl", "status": "ok", "evidence_summary": "ok", "chars_or_tokens": 1000, "created_at": "2026-12-10T04:00:00Z"})
            cid += 1
        for _ in range(20):
            raw_calls.append({"id": cid, "provider": "firecrawl", "partner_track": "firecrawl", "status": "error", "evidence_summary": "HTTP 410 from https://api.firecrawl.dev/v1/scrape: ENDPOINT_REMOVED", "chars_or_tokens": 0, "created_at": "2026-12-10T20:00:00Z"})
            cid += 1
        for _ in range(2):
            raw_calls.append({"id": cid, "provider": "firecrawl", "partner_track": "firecrawl", "status": "ok", "evidence_summary": "v2 scrape ok", "chars_or_tokens": 1500, "created_at": "2026-12-10T22:51:00Z"})
            cid += 1

        summary = summarize_provider_health(raw_calls)
        self.assertEqual(summary["verified_partner_tracks"], ["firecrawl", "openrouter"])
        self.assertNotIn("nebius", summary["verified_partner_tracks"])

        tav_rows = [r for r in summary["rows"] if r["provider"] == "tavily"]
        self.assertEqual(len(tav_rows), 1)
        self.assertEqual(tav_rows[0]["partner_track"], "web_search")
        self.assertNotEqual(tav_rows[0]["partner_track"], "nebius")

        fc = summary["firecrawl_health"]
        self.assertEqual(fc["total_calls"], 28)
        self.assertEqual(fc["historical_v1_410_errors"], 20)
        self.assertEqual(fc["historical_failure_rate_pct"], 71.4)
        self.assertEqual(fc["post_v2_calls"], 2)
        self.assertEqual(fc["post_v2_ok"], 2)
        self.assertEqual(fc["post_v2_health_pct"], 100.0)

    def test_cmd_report_transparent_provider_split_coverage_and_no_tavily_nebius(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_path = root / "mem.db"
            cfg_path = root / "target.yaml"
            cfg_path.write_text(
                json.dumps(
                    {
                        "artifacts_root": str(root / "artifacts"),
                        "targets": {
                            "gpu_inkling_sft": {
                                "model_family": "inkling2",
                                "architecture_type": "moe",
                                "nproc": 1,
                                "scored_points": ["1024x1", "1024x8", "2048x1", "2048x5", "4096x1", "4096x2", "8192x1"],
                            }
                        },
                        "pods": {},
                    }
                ),
                encoding="utf-8",
            )
            mem = ResearchMemory(db_path)
            mem.log_provider_call("tavily", "nebius", "search:advanced", "q", "ans", chars_or_tokens=400, status="ok")
            mem.log_provider_call("openrouter", "openrouter", "invent", "q", "ans", chars_or_tokens=900, status="ok")
            mem.log_provider_call("firecrawl", "firecrawl", "scrape_error", "u", "HTTP 410 from https://api.firecrawl.dev/v1/scrape: ENDPOINT_REMOVED", status="error")
            mem.log_provider_call("firecrawl", "firecrawl", "scrape", "u", "ok v2", chars_or_tokens=800, status="ok")
            mem.upsert_atom_from_profile(
                {
                    "id": "atom_r1",
                    "target": "gpu_inkling_sft",
                    "workload_key": "gpu_8192x1",
                    "lane": "backward_update",
                    "operation": "attn_res",
                    "runtime_share": 15.0,
                    "bound": "memory_bandwidth",
                    "theoretical_headroom": "15% share",
                    "target_files": ["halo/kernels/sample.py"],
                    "affected_workloads": ["8192x1"],
                    "correctness_contract": "exact",
                }
            )
            mem.add_hypothesis(
                {
                    "id": "hyp_r1",
                    "atom_id": "atom_r1",
                    "op_type": "invent",
                    "title": "Test win",
                    "mechanism": "m",
                    "stage_gain_pct": 10.0,
                    "confidence": 0.9,
                    "experiment_cost": 1.0,
                    "origin": "autoresearch_autonomous",
                }
            )
            mem.record_experiment(
                {
                    "id": "exp_r1",
                    "hypothesis_id": "hyp_r1",
                    "atom_id": "atom_r1",
                    "lane": "backward_update",
                    "tier": "T1",
                    "hypothesis": "Test win",
                    "mechanism": "m",
                    "evidence": "compare.py",
                    "parent_commit": "aaaa1111",
                    "patch_commit": "bbbb2222",
                    "git_state": "provisional",
                    "correctness": "PASS",
                    "passed_correctness": True,
                    "baseline_val": "base=aaaa1111",
                    "result_val": "geomean=1.0120x",
                    "paired_stats": {
                        "geomean": 1.012,
                        "points_measured": 2,
                        "points_outside_noise": 1,
                        "point_speedups": {"1024x1": 1.002, "8192x1": 1.022},
                    },
                    "verdict": "PROVISIONAL_WIN",
                    "lesson": "win",
                    "origin": "autoresearch_autonomous",
                    "promotion_scope": "provisional_only",
                }
            )
            mem.close()

            with (
                contextlib.redirect_stdout(io.StringIO()),
                mock.patch.object(_engine_mod, "TARGET_CFG", cfg_path),
                mock.patch.object(_engine_mod, "ResearchMemory", side_effect=lambda: ResearchMemory(db_path)),
            ):
                _engine_mod.cmd_report(_engine_mod.argparse.Namespace(target="all"))

            md_text = (root / "artifacts" / "latest" / "provenance_and_ledger.md").read_text(encoding="utf-8")
            summary_json = json.loads((root / "artifacts" / "latest" / "ledger_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary_json["verified_partner_tracks"], ["firecrawl", "openrouter"])
            self.assertNotIn("| `tavily` | `nebius` |", md_text)
            self.assertIn("| `tavily` | `web_search` |", md_text)
            self.assertIn("post-`/v2` current health = 1/1 (100.0%)", md_text)
            self.assertIn("`2/7`", md_text)
            self.assertIn("1/2 pts outside noise", md_text)

    def test_format_experiment_metrics_row_coverage_and_noise_separation(self) -> None:
        tcfg = {"scored_points": ["1024x1", "1024x8", "2048x1", "2048x5", "4096x1", "4096x2", "8192x1"]}
        r_t2 = format_experiment_metrics_row(
            {
                "tier": "T2",
                "result_val": "geomean=3.05x",
                "paired_stats_json": json.dumps({"geomean": 3.05, "points_measured": 7, "points_outside_noise": 7}),
            },
            tcfg,
        )
        self.assertEqual(r_t2["coverage"], "7/7")
        self.assertEqual(r_t2["outside_noise"], "7/7 pts outside noise")

        r_noise = format_experiment_metrics_row(
            {
                "tier": "T1",
                "result_val": "geomean=1.001x",
                "paired_stats_json": json.dumps({"geomean": 1.001, "points_measured": 2, "points_outside_noise": 0}),
            },
            tcfg,
        )
        self.assertEqual(r_noise["coverage"], "2/7")
        self.assertEqual(r_noise["outside_noise"], "0/2 (within noise)")

        r_t0 = format_experiment_metrics_row({"tier": "T0", "result_val": "rc=0", "paired_stats_json": "{}"}, tcfg)
        self.assertEqual(r_t0["coverage"], "—")
        self.assertEqual(r_t0["outside_noise"], "n/a (T0)")


class TestProviderErrorsFallbacksAndPipelineStages(unittest.TestCase):
    def test_provider_hub_error_timeout_and_fallback_injection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mem = ResearchMemory(root / "mem.db")
            hub = ProviderHub(mem, root / "traces")

            # 1. HTTP 401 on direct OpenAI triggers narrow fallback to openai_via_openrouter
            with (
                mock.patch.object(_providers_mod, "get_secret", return_value="fake-key"),
                mock.patch.object(
                    _providers_mod,
                    "_http_json",
                    side_effect=[
                        ProviderHTTPError(401, "https://api.openai.com/v1/chat/completions", "invalid key"),
                        {"choices": [{"message": {"content": '{"approve": true}'}}], "usage": {"total_tokens": 50}},
                    ],
                ),
            ):
                _cid, content, prov_lbl, _ = hub.openai_judge("sys", "usr")
                self.assertEqual(prov_lbl, "openai_via_openrouter")
                self.assertIn("approve", content)

            # 2. HTTP 404 MUST NOT silently fallback — raises ProviderHTTPError
            with (
                mock.patch.object(_providers_mod, "get_secret", return_value="fake-key"),
                mock.patch.object(
                    _providers_mod,
                    "_http_json",
                    side_effect=ProviderHTTPError(404, "https://api.openai.com/v1/chat/completions", "not found"),
                ),
            ):
                with self.assertRaises(ProviderHTTPError) as ctx:
                    hub.openai_judge("sys", "usr")
                self.assertEqual(ctx.exception.status_code, 404)

            # 3. Timeout propagates cleanly without silent fallback
            with (
                mock.patch.object(_providers_mod, "get_secret", return_value="fake-key"),
                mock.patch.object(_providers_mod, "_http_json", side_effect=TimeoutError("read timed out")),
            ):
                with self.assertRaises(TimeoutError):
                    hub.openai_judge("sys", "usr")

            # 4. Firecrawl HTTP 410 propagates cleanly
            with (
                mock.patch.object(_providers_mod, "get_secret", return_value="fake-key"),
                mock.patch.object(
                    _providers_mod,
                    "_http_json",
                    side_effect=ProviderHTTPError(410, "https://api.firecrawl.dev/v1/scrape", "ENDPOINT_REMOVED"),
                ),
            ):
                with self.assertRaises(ProviderHTTPError) as ctx_fc:
                    hub.firecrawl_scrape("https://example.com")
                self.assertEqual(ctx_fc.exception.status_code, 410)
            mem.close()

    def test_synthesizer_self_repair_on_provider_timeout_and_bad_search_block(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            wt = root / "wt"
            shas = _init_temp_git_repo(repo)
            mgr = GitExperimentManager(repo, wt)
            mem = ResearchMemory(root / "mem.db")
            run_dir = root / "run"
            run_dir.mkdir()

            class _FlakyHub:
                def __init__(self) -> None:
                    self.attempt = 0

                def openrouter_chat(self, **_kw: Any) -> tuple[int, str, dict[str, Any]]:
                    self.attempt += 1
                    if self.attempt == 1:
                        raise TimeoutError("transient openrouter timeout")
                    if self.attempt == 2:
                        return 11, json.dumps({"commit_message": "bad", "summary": "s", "edits": [{"file": "halo/kernels/sample.py", "search": "NONEXISTENT_LINE", "replace": "x = 1"}]}), {}
                    return (
                        12,
                        json.dumps(
                            {
                                "commit_message": "Optimize real_hot_symbol fast path",
                                "summary": "Inline addition",
                                "edits": [
                                    {
                                        "file": "halo/kernels/sample.py",
                                        "search": "def real_hot_symbol(x):\n    return kernel_v0(x)",
                                        "replace": "def real_hot_symbol(x):\n    return x + 0",
                                    }
                                ],
                                "t0_verify_script": "",
                            }
                        ),
                        {},
                    )

            cfg = {
                "measured_sm120_facts": {"sm_count": 188},
                "targets": {"gpu_inkling_sft": {"model_family": "inkling2", "architecture_facts": {"hidden_size": 2304}}},
                "providers": {"openrouter": {"presets": {"full": {"model": "test/coder", "reasoning_effort": "high"}}}},
            }
            res = synthesize_and_repair_patch(
                mgr=mgr,
                hub=_FlakyHub(),  # type: ignore[arg-type]
                mem=mem,
                cfg=cfg,
                hypothesis={"id": "hyp_rep", "title": "Opt", "mechanism": "inline", "target_file": "halo/kernels/sample.py", "target_symbols": ["real_hot_symbol"]},
                atom={"id": "atom_rep", "target": "gpu_inkling_sft", "lane": "forward", "operation": "sample", "runtime_share": 10.0, "bound": "compute", "correctness_contract": "exact", "target_files": ["halo/kernels/sample.py"], "hot_symbols": ["real_hot_symbol"]},
                base_ref=shas[-1],
                slug="repair_test",
                run_dir=run_dir,
                max_repairs=3,
            )
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["repair_turns"], 2)
            self.assertEqual(res["branch"], "ar/repair_test")
            self.assertTrue(Path(res["patch_file"]).exists())
            mem.close()

    def test_paired_stats_significance_and_edge_cases(self) -> None:
        self.assertEqual(paired_stats([], []), {"k": 0, "significant": False})
        s1 = paired_stats([10.0], [8.0])
        self.assertEqual(s1["k"], 1)
        self.assertFalse(s1["significant"])
        self.assertAlmostEqual(s1["speedup"], 1.25, places=4)

        s_sig = paired_stats([10.0, 10.1, 10.0, 9.9, 10.0], [8.0, 8.1, 8.0, 7.9, 8.0])
        self.assertTrue(s_sig["significant"])
        self.assertEqual(s_sig["wins"], 5)

        s_noisy = paired_stats([10.0, 10.0, 10.0, 10.0], [10.5, 9.5, 10.5, 9.5])
        self.assertFalse(s_noisy["significant"])

        s_higher = paired_stats([100.0, 101.0, 99.0, 100.0], [120.0, 121.0, 119.0, 120.0], lower_is_better=False)
        self.assertTrue(s_higher["significant"])
        self.assertGreater(s_higher["speedup"], 1.15)

    def test_cmd_execute_via_podq_t0_autowires_t0_bench_and_respects_submit_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            wt = root / "wt"
            shas = _init_temp_git_repo(repo)
            mgr = GitExperimentManager(repo, wt)
            with mgr.named_worktree(shas[-1], "t0_cand", keep_branch=True, overwrite_branch=True) as (wtp, cand_br):
                (wtp / "halo" / "kernels" / "t0_add.py").write_text("def f(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
                cand_sha = mgr.commit_all(wtp, "Add t0_add")

            db_path = root / "mem.db"
            synth_dir = root / "synth_art"
            synth_dir.mkdir()
            patch_p = synth_dir / "candidate.patch"
            patch_p.write_text("+x = 1\n", encoding="utf-8")
            t0_bench_p = synth_dir / "t0_bench.py"
            t0_bench_p.write_text("print('t0 bench')\n", encoding="utf-8")

            mem = ResearchMemory(db_path)
            mem.upsert_atom_from_profile(
                {
                    "id": "atom_t0",
                    "target": "gpu_mistral4_sft",
                    "workload_key": "gpu_8192x1",
                    "lane": "forward",
                    "operation": "grouped_mm",
                    "runtime_share": 20.0,
                    "bound": "compute",
                    "theoretical_headroom": "20% share",
                    "target_files": ["halo/kernels/sample.py"],
                    "affected_workloads": ["8192x1"],
                    "correctness_contract": "exact",
                }
            )
            mem.add_hypothesis(
                {
                    "id": "hyp_t0",
                    "atom_id": "atom_t0",
                    "op_type": "invent",
                    "title": "M4 T0 proxy",
                    "mechanism": "kernel",
                    "stage_gain_pct": 10.0,
                    "confidence": 0.9,
                    "experiment_cost": 1.0,
                    "origin": "autoresearch_autonomous",
                }
            )
            mem.record_experiment(
                {
                    "id": "exp_t0_synth",
                    "hypothesis_id": "hyp_t0",
                    "atom_id": "atom_t0",
                    "lane": "forward",
                    "tier": "T0",
                    "hypothesis": "M4 T0 proxy",
                    "mechanism": "kernel",
                    "evidence": f"patch={patch_p} branch={cand_br} t0_bench={t0_bench_p}",
                    "parent_commit": shas[-1][:12],
                    "patch_commit": cand_sha[:12],
                    "git_state": "diagnostic",
                    "correctness": "LOCAL_STATIC_OK",
                    "passed_correctness": False,
                    "baseline_val": shas[-1][:12],
                    "result_val": f"branch={cand_br}",
                    "verdict": "T0_PATCH_READY_FOR_T1",
                    "lesson": "ready",
                    "origin": "autoresearch_autonomous",
                    "promotion_scope": "none",
                }
            )
            mem.close()

            cfg_path = root / "target.yaml"
            cfg_path.write_text(
                json.dumps(
                    {
                        "halo_repo": str(repo),
                        "worktree_root": str(wt),
                        "artifacts_root": str(root / "artifacts"),
                        "immutable_baseline_commit": shas[0],
                        "targets": {
                            "gpu_mistral4_sft": {
                                "row_id": "mistral-small-4-sft-ep8",
                                "nproc": 8,
                                "t0_single_gpu_proxy_supported": True,
                                "baseline_commit": shas[0],
                                "champion_commit": shas[-1],
                                "default_pod": "pod_b",
                            }
                        },
                        "pods": {
                            "pod_b": {
                                "host": "192.0.2.15",
                                "port": 22022,
                                "user": "root",
                                "ssh_key": "~/.ssh/id_ed25519",
                                "num_gpus": 1,
                                "python": "/workspace/venv/bin/python",
                                "remote_repo": "/workspace/halo-repo",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            ns = _engine_mod.argparse.Namespace(
                target="gpu_mistral4_sft",
                hypothesis="hyp_t0",
                branch=cand_br,
                tier="T0",
                pod="pod_b",
                against_official_baseline=False,
                t0_script=None,
                wait_lock_s=0,
                reprofile_on_win=False,
                t1_points=None,
                via_podq=True,
                submit=False,
                wait_podq=False,
                podq_timeout_min=20,
                remote_bundle_dir="/workspace/bundles/autoresearch",
            )
            with (
                contextlib.redirect_stdout(io.StringIO()),
                mock.patch.object(_engine_mod, "TARGET_CFG", cfg_path),
                mock.patch.object(_engine_mod, "ResearchMemory", side_effect=lambda: ResearchMemory(db_path)),
                mock.patch.object(_engine_mod, "submit_podq_job") as mock_submit,
            ):
                out = _engine_mod.cmd_execute(ns)
                mock_submit.assert_not_called()

            self.assertEqual(out["status"], "PODQ_JOB_READY")
            self.assertEqual(out["t0_script_file"], str(t0_bench_p))
            job_txt = Path(out["job_file"]).read_text(encoding="utf-8")
            self.assertIn(out["t0_script_sha256"], job_txt)
            self.assertIn("T0_SCRIPT_SHA256_MISMATCH", job_txt)

            # With submit=True, atomic upload + submit_podq_job IS called
            ns_sub = _engine_mod.argparse.Namespace(**{**vars(ns), "submit": True})
            with (
                contextlib.redirect_stdout(io.StringIO()),
                mock.patch.object(_engine_mod, "TARGET_CFG", cfg_path),
                mock.patch.object(_engine_mod, "ResearchMemory", side_effect=lambda: ResearchMemory(db_path)),
                mock.patch.object(_engine_mod, "_upload_file_atomic_to_pod", return_value=(True, "/remote/ok")) as mock_up,
                mock.patch.object(_engine_mod, "submit_podq_job", return_value=(True, "/workspace/podq/queue/job.job")) as mock_submit2,
            ):
                out_sub = _engine_mod.cmd_execute(ns_sub)
                self.assertEqual(out_sub["status"], "PODQ_SUBMITTED")
                self.assertEqual(mock_up.call_count, 2)  # bundle + t0_bench.py
                mock_submit2.assert_called_once()


class TestV41MultiArchHonestyCostAndCpu16(unittest.TestCase):
    def test_all_10_targets_seed_and_zero_inkling_leakage_across_7_families(self) -> None:
        from mapper import seed_all, select_next_atom

        cfg = load_target_config(TARGET_CFG)
        expected_targets = {
            "cpu_inkling_prep",
            "cpu16_shared_engine",
            "gpu_inkling_sft",
            "gpu_mistral4_sft",
            "gpu_mistral4_grpo",
            "gpu_muse_glimmer_sft",
            "gpu_nemotron35_sft",
            "gpu_gemma4_sft",
            "gpu_gptoss_sft",
            "gpu_qwen3_4b_sft",
        }
        self.assertTrue(expected_targets.issubset(set((cfg.get("targets") or {}).keys())))

        with tempfile.TemporaryDirectory() as td:
            mem = ResearchMemory(Path(td) / "all10.db")
            res = seed_all(mem, cfg=cfg)
            self.assertGreaterEqual(len(res["targets_seeded"]), 10)
            for tgt in ("gpu_muse_glimmer_sft", "gpu_nemotron35_sft", "gpu_gemma4_sft", "gpu_gptoss_sft", "gpu_qwen3_4b_sft"):
                rows = mem.conn.execute("SELECT id, model_family, theoretical_headroom, target_files FROM atoms WHERE target=?", (tgt,)).fetchall()
                self.assertGreaterEqual(len(rows), 4, f"Missing atoms for {tgt}")
                for r in rows:
                    blob = f"{r['id']} {r['theoretical_headroom']} {r['target_files']}".lower()
                    self.assertNotIn("inkling2", blob)
                    self.assertNotIn("attn_res", blob)
                    self.assertNotIn("shortconv", blob)
            # Measured atoms must rank strictly above unprofiled static_arch_map atoms
            top_atom = select_next_atom(mem, target="cpu16_shared_engine")
            self.assertIsNotNone(top_atom)
            self.assertGreater(float(top_atom["runtime_share"]), 0.0)
            mem.close()

    def test_memory_v41_origin_audit_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = ResearchMemory(Path(td) / "v41.db")
            mem.upsert_atom_from_profile(
                {
                    "id": "atom_blind",
                    "target": "cpu16_shared_engine",
                    "workload_key": "cpu16_shared_40k",
                    "lane": "tokenization",
                    "operation": "bpe",
                    "runtime_share": 17.24,
                    "point_coverage_fraction": 1.0,
                    "model_family": "cpu16_native_bpe",
                    "architecture_traits": ["cpu_data_prep"],
                }
            )
            mem.add_hypothesis(
                {
                    "id": "hyp_blind_1",
                    "atom_id": "atom_blind",
                    "op_type": "invent",
                    "title": "Blind test",
                    "mechanism": "Clean test",
                    "stage_gain_pct": 15.0,
                    "confidence": 0.8,
                    "experiment_cost": 1.0,
                    "origin": "autoresearch_autonomous",
                    "context_sha": "abcdef0123456789",
                    "origin_audit": "blind_autonomous",
                    "origin_audit_notes": "zero markers",
                }
            )
            row = dict(mem.conn.execute("SELECT context_sha, origin_audit, origin_audit_notes FROM hypotheses WHERE id='hyp_blind_1'").fetchone())
            self.assertEqual(row["context_sha"], "abcdef0123456789")
            self.assertEqual(row["origin_audit"], "blind_autonomous")
            self.assertEqual(row["origin_audit_notes"], "zero markers")
            mem.close()

    def test_cost_accounting_and_partner_usage_export_excludes_tavily_from_nebius(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = ResearchMemory(Path(td) / "cost.db")
            mem.log_provider_call("tavily", "nebius", "search", "q", "ev", chars_or_tokens=500, status="ok")
            mem.log_provider_call("openrouter", "openrouter", "invent", "q", "ev", chars_or_tokens=200_000, status="ok")
            mem.log_provider_call("openai_via_openrouter", "openrouter", "judge", "q", "ev", chars_or_tokens=50_000, status="ok")
            mem.log_provider_call("firecrawl", "firecrawl", "scrape_error", "u", "HTTP 410", chars_or_tokens=0, status="error")
            mem.log_provider_call("firecrawl", "firecrawl", "v2_scrape", "u", "md", chars_or_tokens=12_000, status="ok")
            mem.log_provider_call("openai", "independent_judge", "judge_fb", "q", "401", chars_or_tokens=0, status="fallback_to_openrouter")

            pe = mem.partner_usage_export()
            self.assertEqual(pe["partner_tracks"], ["firecrawl", "openrouter"])
            self.assertNotIn("nebius", pe["partner_tracks"])
            self.assertEqual(pe["by_partner"]["openrouter"]["ok_calls"], 2)
            self.assertEqual(pe["by_partner"]["openrouter"]["ok_volume"], 250_000)
            self.assertEqual(pe["by_partner"]["firecrawl"]["ok_calls"], 1)
            self.assertEqual(pe["by_partner"]["firecrawl"]["error_calls"], 1)

            ca = mem.cost_accounting()
            self.assertEqual(ca["llm_tokens_ok"], 250_000)
            self.assertEqual(ca["tavily_ok_calls"], 1)
            self.assertEqual(ca["firecrawl_ok_calls"], 1)
            self.assertGreater(ca["total_est_usd"], 1.0)
            mem.close()

    def test_providers_tavily_partner_track_and_firecrawl_v2_health(self) -> None:
        import providers as _prov_mod

        with tempfile.TemporaryDirectory() as td:
            mem = ResearchMemory(Path(td) / "prov.db")
            hub = _prov_mod.ProviderHub(mem, Path(td) / "traces")
            with (
                mock.patch.object(_prov_mod, "get_secret", return_value="dummy-key"),
                mock.patch.object(_prov_mod, "_http_json", return_value={"results": [{"title": "T", "url": "https://example.org", "content": "ok"}]}),
            ):
                cid, _ = hub.tavily_search("c99 bpe optimization", atom_id="a1")
            row = dict(mem.conn.execute("SELECT provider, partner_track, status FROM provider_calls WHERE id=?", (cid,)).fetchone())
            self.assertEqual(row["provider"], "tavily")
            self.assertEqual(row["partner_track"], "tavily_search")
            self.assertNotEqual(row["partner_track"], "nebius")

            # Historical v1 HTTP 410 vs healthy v2 calls
            mem.log_provider_call("firecrawl", "firecrawl", "scrape_error", "u1", "HTTP 410 from https://api.firecrawl.dev/v1/scrape", status="error")
            mem.log_provider_call("firecrawl", "firecrawl", "v2_scrape", "u2", "ok md", chars_or_tokens=4096, status="ok")
            fh = hub.firecrawl_v2_health()
            self.assertGreaterEqual(fh["v2_ok"], 1)
            self.assertEqual(fh["v2_errors"], 0)
            self.assertGreaterEqual(fh["retired_v1_410"], 1)
            mem.close()

    def test_providers_alexandria_unavailable_fails_gracefully(self) -> None:
        import providers as _prov_mod

        with tempfile.TemporaryDirectory() as td:
            mem = ResearchMemory(Path(td) / "alex.db")
            hub = _prov_mod.ProviderHub(mem, Path(td) / "traces")
            with (
                mock.patch.object(_prov_mod, "get_secret", return_value="dummy-key"),
                mock.patch.object(
                    _prov_mod, "_http_json", side_effect=_prov_mod.ProviderHTTPError(404, "https://api.firecrawl.dev/v2/alexandria/discover", "not found")
                ),
            ):
                cid, resp = hub.firecrawl_alexandria_discover("bpe", atom_id="a1")
            self.assertFalse(resp["available"])
            row = dict(mem.conn.execute("SELECT status FROM provider_calls WHERE id=?", (cid,)).fetchone())
            self.assertEqual(row["status"], "unavailable")
            mem.close()

    def test_cpu16_t0_harness_pure_python_helpers(self) -> None:
        import cpu16_t0_harness as _c16

        with tempfile.TemporaryDirectory() as td:
            tok_p = _c16.build_synthetic_bpe_tokenizer_json(Path(td) / "tok.json", num_merges=512)
            tok_d = json.loads(tok_p.read_text(encoding="utf-8"))
            self.assertEqual(tok_d["model"]["type"], "BPE")
            self.assertGreaterEqual(len(tok_d["model"]["merges"]), 512)
            self.assertEqual(len(tok_d["added_tokens"]), 1)

            c_bytes, c_offs = _c16.build_deterministic_corpus(num_rows=120)
            self.assertEqual(len(c_offs), 121)
            self.assertEqual(c_offs[-1], len(c_bytes))
            # Verify truncation-triggering long documents (>12KB) exist
            max_row_len = max(c_offs[i + 1] - c_offs[i] for i in range(120))
            self.assertGreater(max_row_len, 12000)

    def test_cpu16_shared_engine_atoms_have_zero_prescriptive_hints(self) -> None:
        from mapper import build_cpu16_shared_atoms

        atoms = build_cpu16_shared_atoms()
        self.assertEqual(len(atoms), 4)
        for a in atoms:
            audit = _engine_mod.audit_research_context(
                system_prompt="You are a compiler engineer.",
                user_prompt=f"HEADROOM: {a['theoretical_headroom']}",
                theoretical_headroom=a["theoretical_headroom"],
            )
            self.assertEqual(
                audit["origin_audit"],
                "blind_autonomous",
                f"Atom {a['id']} leaked hints/markers: {audit}",
            )

    def test_target_yaml_has_zero_nebius_or_raw_pod_secrets(self) -> None:
        raw_txt = TARGET_CFG.read_text(encoding="utf-8")
        self.assertNotIn('"nebius"', raw_txt)
        ips = re.findall(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", raw_txt)
        non_loopback = [ip for ip in ips if ip != "127.0.0.1"]
        self.assertEqual(non_loopback, [], f"Non-loopback IP(s) found in target.yaml: {non_loopback}")
        cfg = json.loads(raw_txt)
        self.assertEqual(cfg["providers"]["tavily"]["partner_track"], "tavily_search")
        for alias, entry in (cfg.get("local_models", {}).get("presets") or {}).items():
            self.assertTrue(
                str(entry.get("base_url", "")).startswith("http://127.0.0.1:"),
                f"Local model preset `{alias}` must use loopback 127.0.0.1 only: {entry}",
            )
        self.assertFalse(cfg.get("local_fleet", {}).get("allow_agy_write", True))


class TestLocalSplashAndFleetRouterBackends(unittest.TestCase):
    def test_resolve_backend_plan_all_four_modes_and_local_fallback(self) -> None:
        cfg = load_target_config(TARGET_CFG)

        # 1. openrouter preserves existing OpenRouter + OpenAI defaults
        p_or = _lfb_mod.resolve_backend_plan("openrouter", cfg=cfg, probe_local=False, probe_fleet=False)
        self.assertEqual(p_or["backend"], "openrouter")
        self.assertEqual(p_or["teacher"], "google/gemini-4-hydrogen")
        self.assertEqual(p_or["judge"], "gpt-6.1-terra")
        self.assertEqual(p_or["coder"], "google/gemini-4-hydrogen")

        # 2a. local selects qwen4-m2 when :8100 is healthy
        with mock.patch.object(
            _lfb_mod,
            "probe_local_model",
            side_effect=lambda url, **_kw: {"ok": ":8100" in url, "base_url": url, "models": ["m"], "active_model": "m", "error": ""},
        ):
            p_loc_m2 = _lfb_mod.resolve_backend_plan("local", cfg=cfg, probe_local=True, probe_fleet=False)
        self.assertEqual(p_loc_m2["teacher"], "local:qwen4-m2")
        self.assertEqual(p_loc_m2["judge"], "local:qwen4-m2")
        self.assertEqual(p_loc_m2["coder"], "local:qwen4-m2")
        self.assertTrue(p_loc_m2["offline_capable"])

        # 2b. local falls back to inkling-mini when M2 tunnel (:8100) is down
        with mock.patch.object(
            _lfb_mod,
            "probe_local_model",
            side_effect=lambda url, **_kw: {"ok": ":8000" in url, "base_url": url, "models": ["ink"], "active_model": "ink", "error": "" if ":8000" in url else "conn refused"},
        ):
            p_loc_fb = _lfb_mod.resolve_backend_plan("local", cfg=cfg, probe_local=True, probe_fleet=False)
        self.assertEqual(p_loc_fb["teacher"], "local:inkling-mini")
        self.assertEqual(p_loc_fb["judge"], "local:inkling-mini")
        self.assertEqual(p_loc_fb["coder"], "local:inkling-mini")

        # 3. fleet honors codex:sol-max first (owner rule 2026-11-29) and cross-harness agy:neon-high judge
        def _fake_pick(cls: str, **_kw: Any) -> dict[str, Any]:
            if cls == "deep":
                return {"ok": True, "lane": "codex:sol-max", "order": ["codex:sol-max", "agy:neon-high"], "skipped": [], "error": ""}
            if cls == "review":
                return {"ok": True, "lane": "codex:sol-max", "order": ["codex:sol-max", "agy:neon-high"], "skipped": [], "error": ""}
            return {"ok": True, "lane": "codex:sol-max", "order": ["codex:sol-max"], "skipped": [], "error": ""}

        with mock.patch.object(_lfb_mod, "fleet_pick_lane", side_effect=_fake_pick):
            p_flt = _lfb_mod.resolve_backend_plan("fleet", cfg=cfg, probe_local=False, probe_fleet=True)
        self.assertEqual(p_flt["teacher"], "fleet:codex:sol-max")
        self.assertEqual(p_flt["coder"], "fleet:codex:sol-max")
        self.assertEqual(p_flt["judge"], "fleet:agy:neon-high")

        # 4. hybrid pairs local teacher/t0_bench with fleet codex:sol-max judge & coder
        with (
            mock.patch.object(
                _lfb_mod,
                "probe_local_model",
                return_value={"ok": True, "base_url": "http://127.0.0.1:8100/v1", "models": ["q4"], "active_model": "q4", "error": ""},
            ),
            mock.patch.object(_lfb_mod, "fleet_pick_lane", side_effect=_fake_pick),
        ):
            p_hyb = _lfb_mod.resolve_backend_plan("hybrid", cfg=cfg, probe_local=True, probe_fleet=True)
        self.assertEqual(p_hyb["teacher"], "local:qwen4-m2")
        self.assertEqual(p_hyb["t0_bench"], "local:qwen4-m2")
        self.assertEqual(p_hyb["judge"], "fleet:codex:sol-max")
        self.assertEqual(p_hyb["coder"], "fleet:codex:sol-max")

        with self.assertRaises(ValueError):
            _lfb_mod.resolve_backend_plan("invalid_backend", cfg=cfg)

    def test_local_openai_chat_mocked_http_handles_reasoning_content(self) -> None:
        fake_resp_body = json.dumps(
            {
                "id": "chatcmpl-local-1",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '{"ok": true}',
                            "reasoning_content": "step 1: verify SM120 shared memory limit",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165},
            }
        ).encode("utf-8")

        captured_req: dict[str, Any] = {}

        class _FakeHTTPResp:
            def __enter__(self) -> "_FakeHTTPResp":
                return self

            def __exit__(self, *_a: Any) -> None:
                return None

            def read(self) -> bytes:
                return fake_resp_body

        def _fake_urlopen(req: Any, timeout: int = 0) -> _FakeHTTPResp:
            captured_req["url"] = req.full_url
            captured_req["timeout"] = timeout
            captured_req["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeHTTPResp()

        with mock.patch.object(_lfb_mod.urllib.request, "urlopen", side_effect=_fake_urlopen):
            content, usage, raw = _lfb_mod.local_openai_chat(
                "http://127.0.0.1:8100/v1",
                "unsloth/Qwen4-35B-A3B-GGUF:Q8_0",
                "sys prompt",
                "user prompt",
                max_tokens=1024,
                temperature=0.1,
                timeout=30,
            )

        self.assertEqual(captured_req["url"], "http://127.0.0.1:8100/v1/chat/completions")
        self.assertEqual(captured_req["body"]["model"], "unsloth/Qwen4-35B-A3B-GGUF:Q8_0")
        self.assertEqual(content, '{"ok": true}')
        self.assertEqual(usage["total_tokens"], 165)
        self.assertEqual(usage["cost_usd"], 0.0)
        self.assertIn("SM120", usage["reasoning_content"])
        self.assertEqual(raw["id"], "chatcmpl-local-1")

    def test_probe_local_model_and_env_overrides(self) -> None:
        models_body = json.dumps(
            {
                "object": "list",
                "data": [
                    {"id": "thinkingmachines/Inkling-2-Mini", "context_length": 262144},
                    {"id": "pi", "parent": "thinkingmachines/Inkling-2-Mini", "default": True},
                ],
            }
        ).encode("utf-8")

        class _FakeHTTPResp:
            def __enter__(self) -> "_FakeHTTPResp":
                return self

            def __exit__(self, *_a: Any) -> None:
                return None

            def read(self) -> bytes:
                return models_body

        with mock.patch.object(_lfb_mod.urllib.request, "urlopen", return_value=_FakeHTTPResp()):
            res = _lfb_mod.probe_local_model("http://127.0.0.1:8000/v1", timeout=2.0)
        self.assertTrue(res["ok"])
        self.assertEqual(res["active_model"], "thinkingmachines/Inkling-2-Mini")
        self.assertEqual(res["context_length"], 262144)
        self.assertEqual(res["models"], ["thinkingmachines/Inkling-2-Mini", "pi"])

        # Env override test
        with mock.patch.dict(
            os.environ,
            {
                "AR_LOCAL_QWEN4_M2_URL": "http://127.0.0.1:9100/v1",
                "AR_LOCAL_QWEN4_M2_MODEL": "custom/qwen4-test",
            },
            clear=False,
        ):
            presets = _lfb_mod.get_local_model_presets(cfg={})
            self.assertEqual(presets["qwen4-m2"]["base_url"], "http://127.0.0.1:9100/v1")
            self.assertEqual(presets["qwen4-m2"]["model"], "custom/qwen4-test")
            alias, burl, mdl = _lfb_mod.parse_local_spec("local:qwen4-m2", cfg={})
            self.assertEqual((alias, burl, mdl), ("qwen4-m2", "http://127.0.0.1:9100/v1", "custom/qwen4-test"))

        # Explicit URL|model form
        alias2, burl2, mdl2 = _lfb_mod.parse_local_spec("local:http://127.0.0.1:8000/v1|my-model")
        self.assertEqual((alias2, burl2, mdl2), ("custom", "http://127.0.0.1:8000/v1", "my-model"))

    def test_fleet_exec_prompt_never_passes_write_to_agy_and_handles_report_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_fleet = root / "fleet.mjs"
            fake_fleet.write_text("// fake fleet\n", encoding="utf-8")
            report_md = root / "fleet-report.md"
            report_md.write_text('{"approve": true, "adjusted_stage_gain_pct": 12.0}\n', encoding="utf-8")

            seen_cmds: list[list[str]] = []

            def _fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
                seen_cmds.append(list(cmd))
                # Verify prompt file exists and contains both system + user prompt
                pf_idx = cmd.index("--prompt-file") + 1
                pf_txt = Path(cmd[pf_idx]).read_text(encoding="utf-8")
                self.assertIn("SYS_MARKER", pf_txt)
                self.assertIn("USR_MARKER", pf_txt)
                if "agy:neon-high" in cmd:
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout=f"See complete report at {report_md}",
                        stderr="[fleet] agy:neon-high ok in 4s · 321 tokens\n[fleet] trace 0123456789abcdef0123456789abcdef span 0123456789abcdef\n",
                    )
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout='{"ok": true}',
                    stderr="[fleet] codex:sol-max ok in 6s · 789 tokens\n",
                )

            with mock.patch.object(_lfb_mod.subprocess, "run", side_effect=_fake_run):
                # 1. agy:neon-high strictly read-only (NEVER passes --write) and loads fleet-report.md
                content_agy, meta_agy = _lfb_mod.fleet_exec_prompt(
                    "agy:neon-high",
                    "SYS_MARKER",
                    "USR_MARKER",
                    cwd=root,
                    task_class="review",
                    timeout_min=10,
                    fleet_script=fake_fleet,
                )
                self.assertIn("--write" not in seen_cmds[-1] and "ok" or "", "ok")
                self.assertNotIn("--write", seen_cmds[-1])
                self.assertEqual(seen_cmds[-1][:4], ["node", str(fake_fleet), "exec", "agy:neon-high"])
                self.assertTrue(meta_agy["read_only"])
                self.assertTrue(meta_agy["report_file_used"])
                self.assertEqual(meta_agy["reported_tokens"], 321)
                self.assertEqual(meta_agy["trace_id"], "0123456789abcdef0123456789abcdef")
                self.assertIn('"approve": true', content_agy)

                # 2. codex:sol-max also strictly read-only
                content_cdx, meta_cdx = _lfb_mod.fleet_exec_prompt(
                    "fleet:codex:sol-max",
                    "SYS_MARKER",
                    "USR_MARKER",
                    cwd=root,
                    task_class="deep",
                    timeout_min=12,
                    fleet_script=fake_fleet,
                )
                self.assertNotIn("--write", seen_cmds[-1])
                self.assertEqual(meta_cdx["lane"], "codex:sol-max")
                self.assertEqual(meta_cdx["total_tokens"], 789)
                self.assertEqual(content_cdx, '{"ok": true}')

            # 3. Attempting write=True on agy:* MUST fail closed immediately
            with self.assertRaises(ValueError) as ctx_agy_w:
                _lfb_mod.fleet_exec_prompt(
                    "agy:neon-high", "sys", "usr", cwd=root, fleet_script=fake_fleet, write=True
                )
            self.assertIn("AGY_WRITE_FORBIDDEN", str(ctx_agy_w.exception))

            # 4. Attempting self:* MUST fail closed
            with self.assertRaises(ValueError):
                _lfb_mod.fleet_exec_prompt("self:opus-high", "sys", "usr", cwd=root, fleet_script=fake_fleet)

    def test_fleet_pick_lane_and_quota_cached_resilience(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing_script = Path(td) / "nonexistent_fleet.mjs"
            q_miss = _lfb_mod.fleet_quota_cached(fleet_script=missing_script)
            self.assertFalse(q_miss["ok"])
            self.assertFalse(q_miss["available"])

            p_miss = _lfb_mod.fleet_pick_lane("deep", fleet_script=missing_script)
            self.assertFalse(p_miss["ok"])
            self.assertEqual(p_miss["lane"], "")

            fake_script = Path(td) / "fleet.mjs"
            fake_script.write_text("// ok\n", encoding="utf-8")
            pick_payload = json.dumps(
                {
                    "class": "deep",
                    "order": ["self:opus-high", "codex:sol-max", "agy:neon-high"],
                    "skipped": [],
                    "lean": "external",
                    "phase": "late week",
                }
            )
            with mock.patch.object(
                _lfb_mod.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(["node"], 0, stdout=pick_payload, stderr=""),
            ):
                picked = _lfb_mod.fleet_pick_lane("deep", fleet_script=fake_script)
            self.assertTrue(picked["ok"])
            # Skips self:opus-high and picks codex:sol-max first!
            self.assertEqual(picked["lane"], "codex:sol-max")
            self.assertEqual(picked["order"], ["codex:sol-max", "agy:neon-high"])

    def test_provider_hub_llm_chat_routes_local_fleet_and_openrouter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mem = ResearchMemory(root / "mem.db")
            hub = ProviderHub(mem, root / "traces")

            # 1. local:* routes to local_splash ($0, partner_track=local_self_hosted)
            with mock.patch.object(
                _providers_mod,
                "local_openai_chat",
                return_value=('{"local": 1}', {"total_tokens": 420, "reasoning_content": "thought", "cost_usd": 0.0}, {}),
            ) as mock_loc:
                cid1, txt1, lbl1, _ = hub.llm_chat("local:qwen4-m2", "sys", "usr", atom_id="a1", action="invent")
                mock_loc.assert_called_once()
            self.assertEqual(lbl1, "local_splash")
            self.assertEqual(txt1, '{"local": 1}')
            row1 = dict(mem.conn.execute("SELECT provider, partner_track, chars_or_tokens FROM provider_calls WHERE id=?", (cid1,)).fetchone())
            self.assertEqual(row1, {"provider": "local_splash", "partner_track": "local_self_hosted", "chars_or_tokens": 420})

            # 2. fleet:* routes to local_fleet ($0 OpenRouter cost, partner_track=subscription_fleet)
            with mock.patch.object(
                _providers_mod,
                "fleet_exec_prompt",
                return_value=('{"approve": true}', {"lane": "codex:sol-max", "total_tokens": 900, "read_only": True, "cost_usd": 0.0}),
            ) as mock_flt:
                cid2, txt2, lbl2, _ = hub.llm_chat("fleet:codex:sol-max", "sys", "usr", atom_id="a1", action="judge", is_judge=True)
                mock_flt.assert_called_once()
                self.assertEqual(mock_flt.call_args.kwargs["task_class"], "review")
            self.assertEqual(lbl2, "local_fleet:codex:sol-max")
            self.assertEqual(txt2, '{"approve": true}')
            row2 = dict(mem.conn.execute("SELECT provider, partner_track, model, chars_or_tokens FROM provider_calls WHERE id=?", (cid2,)).fetchone())
            self.assertEqual(
                row2,
                {"provider": "local_fleet", "partner_track": "subscription_fleet", "model": "codex:sol-max", "chars_or_tokens": 900},
            )

            # 3. standard model routes to openrouter_chat (or openai_judge when is_judge=True)
            with (
                mock.patch.object(_providers_mod, "get_secret", return_value="fake-key"),
                mock.patch.object(
                    _providers_mod,
                    "_http_json",
                    return_value={"choices": [{"message": {"content": "or_reply"}}], "usage": {"total_tokens": 111}},
                ),
            ):
                _cid3, txt3, lbl3, _ = hub.llm_chat("google/gemini-4-hydrogen", "sys", "usr", atom_id="a1")
                self.assertEqual((txt3, lbl3), ("or_reply", "openrouter"))
                _cid4, txt4, lbl4, _ = hub.llm_chat("gpt-6.1-terra", "sys", "usr", atom_id="a1", is_judge=True)
                self.assertEqual((txt4, lbl4), ("or_reply", "openai_direct"))
            mem.close()

    def test_cost_accounting_zero_usd_and_partner_export_excludes_local_and_fleet(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mem = ResearchMemory(Path(td) / "zero_cost.db")
            # Even if someone logs a bad partner_track on local_splash/local_fleet, hard guards must exclude them!
            mem.log_provider_call("local_splash", "local_self_hosted", "invent", "q", "ev", model="qwen4-m2", chars_or_tokens=150_000, status="ok")
            mem.log_provider_call("local_fleet", "subscription_fleet", "judge", "q", "ev", model="codex:sol-max", chars_or_tokens=80_000, status="ok")
            mem.log_provider_call("local_splash", "openrouter", "spoof_test", "q", "ev", chars_or_tokens=50_000, status="ok")
            mem.log_provider_call("local_fleet", "firecrawl", "spoof_test", "q", "ev", chars_or_tokens=20_000, status="ok")

            ca = mem.cost_accounting()
            self.assertEqual(ca["llm_tokens_ok"], 0)
            self.assertEqual(ca["llm_est_usd"], 0.0)
            self.assertEqual(ca["total_est_usd"], 0.0)
            self.assertEqual(ca["local_tokens"], 200_000)
            self.assertEqual(ca["local_calls"], 2)
            self.assertEqual(ca["fleet_calls"], 2)
            self.assertEqual(ca["fleet_tokens"], 100_000)

            pe = mem.partner_usage_export()
            self.assertEqual(pe["partner_tracks"], [])
            self.assertEqual(pe["by_partner"], {})
            excluded_provs = {row["provider"] for row in pe["excluded_non_partner_tools"]}
            self.assertEqual(excluded_provs, {"local_splash", "local_fleet"})

            # Also verify summarize_provider_health excludes both from verified_partner_tracks
            raw_rows = [dict(r) for r in mem.conn.execute("SELECT * FROM provider_calls").fetchall()]
            hp = summarize_provider_health(raw_rows)
            self.assertEqual(hp["verified_partner_tracks"], [])
            mem.close()

    def test_synthesizer_and_t0_bench_support_local_and_fleet_specs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            wt = root / "wt"
            shas = _init_temp_git_repo(repo)
            mgr = GitExperimentManager(repo, wt)
            mem = ResearchMemory(root / "mem.db")
            hub = ProviderHub(mem, root / "traces")
            run_dir = root / "run"
            run_dir.mkdir()

            patch_json = json.dumps(
                {
                    "commit_message": "Inline real_hot_symbol fast path",
                    "summary": "Direct add without helper call",
                    "edits": [
                        {
                            "file": "halo/kernels/sample.py",
                            "search": "def real_hot_symbol(x):\n    return kernel_v0(x)",
                            "replace": "def real_hot_symbol(x):\n    return x + 0",
                        }
                    ],
                    "t0_verify_script": "",
                }
            )
            cfg = {
                "measured_sm120_facts": {"sm_count": 188},
                "targets": {"gpu_inkling_sft": {"model_family": "inkling2", "architecture_facts": {"hidden_size": 2304}}},
                "providers": {"openrouter": {"presets": {"full": {"model": "test/coder", "reasoning_effort": "high"}}}},
            }
            atom = {
                "id": "atom_lf",
                "target": "gpu_inkling_sft",
                "lane": "forward",
                "operation": "sample",
                "runtime_share": 10.0,
                "bound": "compute",
                "correctness_contract": "exact",
                "target_files": ["halo/kernels/sample.py"],
                "hot_symbols": ["real_hot_symbol"],
            }
            hyp = {
                "id": "hyp_lf",
                "title": "Inline sample",
                "mechanism": "inline",
                "target_file": "halo/kernels/sample.py",
                "target_symbols": ["real_hot_symbol"],
            }

            # 1. Patch synthesis via fleet:codex:sol-max
            with mock.patch.object(
                _providers_mod,
                "fleet_exec_prompt",
                return_value=(patch_json, {"lane": "codex:sol-max", "total_tokens": 600, "read_only": True, "cost_usd": 0.0}),
            ) as mock_flt:
                res_patch = synthesize_and_repair_patch(
                    mgr=mgr,
                    hub=hub,
                    mem=mem,
                    cfg=cfg,
                    hypothesis=hyp,
                    atom=atom,
                    base_ref=shas[-1],
                    slug="fleet_synth",
                    run_dir=run_dir,
                    coder_model="fleet:codex:sol-max",
                    max_repairs=1,
                )
                mock_flt.assert_called_once()
            self.assertTrue(res_patch["ok"], res_patch)
            self.assertEqual(res_patch["model"], "fleet:codex:sol-max")

            # 2. T0 bench synthesis via local:qwen4-m2
            good_t0 = f"```python\n{TestT0BenchScriptValidatorAndSynthesizer.VALID_T0_SCRIPT}\n```"
            with mock.patch.object(
                _providers_mod,
                "local_openai_chat",
                return_value=(good_t0, {"total_tokens": 350, "reasoning_content": "", "cost_usd": 0.0}, {}),
            ) as mock_loc:
                res_t0 = synthesize_t0_bench_script(
                    hub,
                    atom,
                    hyp,
                    "+def real_hot_symbol(x): return x + 0\n",
                    {"model_family": "inkling2", "architecture_facts": {"hidden_size": 2304}},
                    run_dir / "t0_bench.py",
                    model="local:qwen4-m2",
                    reasoning_effort=None,
                    cfg=cfg,
                )
                mock_loc.assert_called_once()
            self.assertTrue(res_t0["ok"], res_t0)
            self.assertEqual(res_t0["model"], "local:qwen4-m2")
            self.assertEqual(mem.cost_accounting()["total_est_usd"], 0.0)
            self.assertEqual(mem.partner_usage_export()["partner_tracks"], [])
            mem.close()

    def test_cli_backends_help_and_backend_flags_on_research_synthesize_loop(self) -> None:
        engine_py = Path(__file__).resolve().parent.parent / "engine.py"
        for subcmd in ("backends", "check-backends"):
            res = subprocess.run(["python3", str(engine_py), subcmd, "--help"], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"{subcmd} --help failed: {res.stderr}")
            self.assertIn("--timeout", res.stdout)

        for subcmd in ("research", "synthesize", "loop"):
            res = subprocess.run(["python3", str(engine_py), subcmd, "--help"], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"{subcmd} --help failed: {res.stderr}")
            self.assertIn("--backend", res.stdout, f"--backend missing on {subcmd}")
            for mode in ("openrouter", "local", "fleet", "hybrid"):
                self.assertIn(mode, res.stdout)
            if subcmd in ("research", "loop"):
                self.assertIn("--offline", res.stdout)
                self.assertIn("--no-web", res.stdout)

    def test_cmd_research_offline_local_backend_skips_web_and_uses_local_splash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            wt = root / "wt"
            shas = _init_temp_git_repo(repo)
            db_path = root / "mem.db"
            cfg_path = root / "target.yaml"
            cfg_path.write_text(
                json.dumps(
                    {
                        "halo_repo": str(repo),
                        "worktree_root": str(wt),
                        "artifacts_root": str(root / "artifacts"),
                        "immutable_baseline_commit": shas[0],
                        "measured_sm120_facts": {"sm_count": 188, "max_smem_optin_bytes": 101376, "l2_cache_mib": 128.0},
                        "targets": {
                            "gpu_inkling_sft": {
                                "row_id": "inkling2-mini-sft-lora-1gpu",
                                "model_family": "inkling2",
                                "architecture_type": "moe",
                                "baseline_commit": shas[0],
                                "champion_commit": shas[-1],
                            }
                        },
                        "pods": {},
                        "providers": {"openrouter": {"presets": {}, "default_teacher_models": []}, "openai": {}},
                        "local_models": {
                            "default_alias": "qwen4-m2",
                            "fallback_alias": "inkling-mini",
                            "presets": {
                                "inkling-mini": {"base_url": "http://127.0.0.1:8000/v1", "model": "thinkingmachines/Inkling-2-Mini"},
                                "qwen4-m2": {"base_url": "http://127.0.0.1:8100/v1", "model": "unsloth/Qwen4-35B-A3B-GGUF:Q8_0"},
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            mem = ResearchMemory(db_path)
            mem.upsert_atom_from_profile(
                {
                    "id": "atom_offline_1",
                    "target": "gpu_inkling_sft",
                    "workload_key": "gpu_8192x1",
                    "lane": "forward",
                    "operation": "sample_op",
                    "runtime_share": 15.0,
                    "bound": "memory_bandwidth",
                    "theoretical_headroom": "15% runtime share at 8192x1",
                    "target_files": ["halo/kernels/sample.py"],
                    "hot_symbols": ["real_hot_symbol"],
                    "affected_workloads": ["8192x1"],
                    "correctness_contract": "exact",
                }
            )
            mem.close()

            teacher_reply = json.dumps(
                {
                    "op_type": "invent",
                    "title": "Inline sample helper",
                    "mechanism": "direct arithmetic",
                    "target_file": "halo/kernels/sample.py",
                    "target_symbols": ["real_hot_symbol"],
                    "stage_gain_pct": 15.0,
                    "confidence": 0.85,
                    "experiment_cost": 1.0,
                    "verification_plan": "t0",
                }
            )
            judge_reply = json.dumps(
                {
                    "approve": True,
                    "adjusted_stage_gain_pct": 12.0,
                    "adjusted_confidence": 0.8,
                    "experiment_cost": 1.0,
                    "critique": "grounded in code",
                    "next_step": "synthesize",
                }
            )
            ns = _engine_mod.argparse.Namespace(
                target="gpu_inkling_sft",
                atom="atom_offline_1",
                query=None,
                backend="local",
                offline=True,
                use_alexandria=False,
                teacher_idx=0,
                teacher_profile=None,
                teacher_model=None,
                reasoning_effort=None,
                judge_model=None,
            )
            buf = io.StringIO()
            with (
                contextlib.redirect_stdout(buf),
                mock.patch.object(_engine_mod, "TARGET_CFG", cfg_path),
                mock.patch.object(_engine_mod, "ResearchMemory", side_effect=lambda: ResearchMemory(db_path)),
                mock.patch.object(
                    _lfb_mod,
                    "probe_local_model",
                    return_value={"ok": True, "base_url": "http://127.0.0.1:8100/v1", "models": ["q4"], "active_model": "q4", "error": ""},
                ),
                mock.patch.object(
                    _providers_mod,
                    "local_openai_chat",
                    side_effect=[
                        (teacher_reply, {"total_tokens": 500, "reasoning_content": "", "cost_usd": 0.0}, {}),
                        (judge_reply, {"total_tokens": 300, "reasoning_content": "", "cost_usd": 0.0}, {}),
                    ],
                ),
                mock.patch.object(ProviderHub, "tavily_search") as mock_tav,
                mock.patch.object(ProviderHub, "firecrawl_scrape") as mock_fc,
            ):
                _engine_mod.cmd_research(ns)
                mock_tav.assert_not_called()
                mock_fc.assert_not_called()

            out = json.loads(buf.getvalue())
            self.assertEqual(out["backend"], "local")
            self.assertTrue(out["offline"])
            self.assertEqual(out["status"], "approved")
            self.assertIsNone(out["provider_chain"]["tavily"])
            self.assertEqual(out["provider_chain"]["firecrawl"], [])
            self.assertEqual(out["provider_chain"]["teacher"]["actual_provider"], "local_splash")
            self.assertEqual(out["provider_chain"]["judge"]["actual_provider"], "local_splash")

            mem_chk = ResearchMemory(db_path)
            self.assertEqual(mem_chk.cost_accounting()["total_est_usd"], 0.0)
            self.assertEqual(mem_chk.cost_accounting()["local_tokens"], 800)
            self.assertEqual(mem_chk.partner_usage_export()["partner_tracks"], [])
            mem_chk.close()


class TestAuditGapHardening(unittest.TestCase):
    def test_unmeasured_estimate_ranks_below_measured_atom(self) -> None:
        from mapper import select_next_atom
        with tempfile.TemporaryDirectory() as td:
            mem = ResearchMemory(Path(td) / "mem.db")
            mem.upsert_atom_from_profile(
                {
                    "id": "a_unmeas",
                    "target": "cpu_inkling_prep",
                    "workload_key": "cpu16",
                    "lane": "tokenization",
                    "operation": "unmeasured_op",
                    "runtime_share": 55.0,
                    "measurement_source": "unmeasured_estimate:notes",
                    "priority_score": 90.0,
                }
            )
            mem.upsert_atom_from_profile(
                {
                    "id": "a_meas",
                    "target": "cpu_inkling_prep",
                    "workload_key": "cpu16",
                    "lane": "packing",
                    "operation": "measured_op",
                    "runtime_share": 5.0,
                    "measurement_source": "measured_profile:cpu16",
                    "priority_score": 10.0,
                }
            )
            picked = select_next_atom(mem, "cpu_inkling_prep")
            self.assertIsNotNone(picked)
            self.assertEqual(picked["id"], "a_meas")
            self.assertTrue(picked["is_measured"])
            self.assertGreater(picked["computed_selection_score"], 1.0)
            mem.close()

    def test_target_yaml_pins_muse_lock_and_all_six_cpu16_locks(self) -> None:
        cfg = json.loads((Path(__file__).resolve().parent.parent / "target.yaml").read_text(encoding="utf-8"))
        muse = cfg["targets"]["gpu_muse_glimmer_sft"]
        self.assertTrue(muse["champion_commit"].startswith("f6114858"))
        cpu16 = cfg["targets"]["cpu16_shared_engine"]
        locks = cpu16.get("shared_lock_refs") or {}
        self.assertEqual(len(locks), 6)
        self.assertEqual(cpu16.get("native_bpe_tree_sha"), "6dff3444ceef96b02405271a8fe57360829ac615")
        for branch in ("submit/opt-inkling", "submit/opt-nemotron", "submit/opt-mistral", "submit/opt-gemma", "submit/opt-gpt-oss", "submit/opt-hf"):
            self.assertIn(branch, locks)

    def test_openai_judge_caches_401_fallback_per_hub_instance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mem = ResearchMemory(root / "mem.db")
            hub = ProviderHub(mem, root / "traces")
            with (
                mock.patch.object(_providers_mod, "get_secret", return_value="sk-expired"),
                mock.patch.object(
                    _providers_mod,
                    "_http_json",
                    side_effect=_providers_mod.ProviderHTTPError(401, "https://api.openai.com/v1/chat/completions", "invalid"),
                ) as mock_http,
                mock.patch.object(
                    hub,
                    "openrouter_chat",
                    return_value=(99, '{"approve": true}', {"choices": []}),
                ) as mock_or,
            ):
                hub.openai_judge("sys", "usr1", model="gpt-6.2-sol")
                hub.openai_judge("sys", "usr2", model="gpt-6.2-sol")
                self.assertEqual(mock_http.call_count, 1)
                self.assertEqual(mock_or.call_count, 2)
            mem.close()

    def test_cmd_loop_honors_kill_switch_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            wt = root / "wt"
            shas = _init_temp_git_repo(repo)
            cfg_path = root / "target.yaml"
            cfg_path.write_text(
                json.dumps(
                    {
                        "halo_repo": str(repo),
                        "worktree_root": str(wt),
                        "artifacts_root": str(root / "artifacts"),
                        "immutable_baseline_commit": shas[0],
                        "targets": {
                            "gpu_inkling_sft": {
                                "row_id": "inkling2-mini-sft-lora-1gpu",
                                "model_family": "inkling2",
                                "baseline_commit": shas[0],
                                "champion_commit": shas[-1],
                            }
                        },
                        "pods": {},
                        "providers": {},
                    }
                ),
                encoding="utf-8",
            )
            ks = root / "STOP_NOW"
            ks.write_text("stop\n", encoding="utf-8")
            db_path = root / "mem.db"
            ResearchMemory(db_path).close()
            ns = _engine_mod.argparse.Namespace(
                target="gpu_inkling_sft",
                atom=None,
                backend="local",
                offline=True,
                pod="auto",
                tier="T1",
                max_iters=3,
                budget_minutes=10.0,
                max_pod_minutes=30.0,
                kill_switch=str(ks),
                teacher_profile="full",
                teacher_model=None,
                coder_profile="full",
                coder_model=None,
                judge_model=None,
                max_repairs=1,
                wait_lock_s=0,
                force_research=False,
                against_official_baseline=False,
                reprofile_on_win=False,
                t1_points=None,
                skip_remote=True,
                via_podq=False,
                submit=False,
                wait_podq=False,
                podq_poll_interval=60,
                podq_max_wait_s=60,
                podq_timeout_min=30,
                remote_bundle_dir="/tmp",
                min_e2e_gain_pct=0.3,
                force=False,
                allow_unprofiled=False,
            )
            buf = io.StringIO()
            with (
                contextlib.redirect_stdout(buf),
                mock.patch.object(_engine_mod, "TARGET_CFG", cfg_path),
                mock.patch.object(_engine_mod, "ResearchMemory", side_effect=lambda: ResearchMemory(db_path)),
                mock.patch.object(_engine_mod, "_run_loop_iteration") as mock_iter,
            ):
                _engine_mod.cmd_loop(ns)
                mock_iter.assert_not_called()
            out = json.loads(buf.getvalue())
            self.assertEqual(out["iterations_completed"], 0)
            self.assertTrue(out["stop_reason"].startswith("kill_switch:"))

    def test_local_openai_chat_retries_without_thinking_when_content_empty(self) -> None:
        class _FakeResp:
            def __init__(self, body: dict[str, Any]) -> None:
                self._raw = json.dumps(body).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *a: Any) -> bool:
                return False

        seen_payloads: list[dict[str, Any]] = []
        responses = [
            _FakeResp({
                "choices": [{"message": {"content": "", "reasoning_content": "long thought cut off..."}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 12288, "total_tokens": 12388},
            }),
            _FakeResp({
                "choices": [{"message": {"content": '{"op_type": "invent", "title": "fast"}'}}],
                "usage": {"prompt_tokens": 110, "completion_tokens": 40, "total_tokens": 150},
            }),
        ]

        def _fake_urlopen(req: Any, timeout: int = 240) -> _FakeResp:
            seen_payloads.append(json.loads(req.data.decode("utf-8")))
            return responses[len(seen_payloads) - 1]

        with mock.patch.object(_lfb_mod.urllib.request, "urlopen", side_effect=_fake_urlopen):
            content, usage, _ = _lfb_mod.local_openai_chat(
                "http://127.0.0.1:8100/v1",
                "unsloth/Qwen4-35B-A3B-GGUF:Q8_0",
                "sys",
                "usr",
                max_tokens=2048,
            )
        self.assertEqual(len(seen_payloads), 2)
        self.assertGreaterEqual(seen_payloads[0]["max_tokens"], 12288)
        self.assertEqual(seen_payloads[1].get("chat_template_kwargs"), {"enable_thinking": False})
        self.assertIn('"op_type": "invent"', content)
        self.assertEqual(usage["cost_usd"], 0.0)


if __name__ == "__main__":
    unittest.main()
