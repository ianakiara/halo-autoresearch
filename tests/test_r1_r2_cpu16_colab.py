#!/usr/bin/env python3
"""Hermetic unit & end-to-end tests for DAG R1 (CPU16 defaults + stack gate) and R2 (Colab executor)."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

AUTORESEARCH_DIR = Path(__file__).resolve().parent.parent
if str(AUTORESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(AUTORESEARCH_DIR))

import colab_executor as _colab_mod  # noqa: E402
import engine as _engine_mod  # noqa: E402
from experiments import GitExperimentManager  # noqa: E402
from memory import ResearchMemory, load_target_config  # noqa: E402


def _init_temp_git_repo(repo_dir: Path) -> list[str]:
    """Create a minimal hermetic git repo with two commits (official_base, champion)."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(repo_dir), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "Test Bot"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "commit.gpgsign", "false"], check=True)

    (repo_dir / "halo" / "data" / "pipeline" / "native_bpe").mkdir(parents=True, exist_ok=True)
    (repo_dir / "scripts" / "benchmarks" / "reference").mkdir(parents=True, exist_ok=True)
    (repo_dir / "halo" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "halo" / "data" / "pipeline" / "native_bpe" / "engine.py").write_text(
        "def compile_opts() -> list[str]:\n    return ['-O1']\n",
        encoding="utf-8",
    )
    (repo_dir / "scripts" / "benchmarks" / "reference" / "compare.py").write_text(
        "# immutable reference\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", str(repo_dir), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "-m", "Official base"], check=True)
    sha0 = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()

    (repo_dir / "halo" / "data" / "pipeline" / "native_bpe" / "engine.py").write_text(
        "def compile_opts() -> list[str]:\n    return ['-O1', '-pipe']\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", str(repo_dir), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "-m", "Champion baseline"], check=True)
    sha1 = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()
    return [sha0, sha1]


def _seed_cpu16_atom_and_hyp(
    mem: ResearchMemory,
    *,
    atom_id: str,
    hyp_id: str,
    title: str,
    status: str = "approved",
) -> None:
    mem.upsert_atom_from_profile(
        {
            "id": atom_id,
            "target": "cpu16_shared_engine",
            "workload_key": "cpu16_shared_40k",
            "lane": "tokenization",
            "operation": "native_c99_bpe_tokenize_batch",
            "runtime_share": 25.0,
            "measurement_source": "measured_t0:unit_test",
            "profile_commit": "00000000",
            "bound": "cpu_compute",
            "theoretical_headroom": "25% share in unit test",
            "target_files": ["halo/data/pipeline/native_bpe/engine.py"],
            "hot_symbols": ["compile_opts"],
            "affected_workloads": ["full_sample"],
            "point_coverage_fraction": 1.0,
            "correctness_contract": "exact",
            "priority_score": 30.0,
            "status": "open",
            "model_family": "cpu16_native_bpe",
            "architecture_traits": ["cpu_data_prep", "native_c99_bpe"],
            "test_commands": [],
        }
    )
    mem.add_hypothesis(
        {
            "id": hyp_id,
            "atom_id": atom_id,
            "op_type": "invent",
            "title": title,
            "mechanism": "fast path",
            "stage_gain_pct": 12.0,
            "confidence": 0.9,
            "experiment_cost": 1.0,
            "origin": "autoresearch_autonomous",
            "status": status,
        }
    )


class TestR1Cpu16DefaultsAndStackGate(unittest.TestCase):
    def test_target_yaml_cpu16_shared_engine_policy_keys(self) -> None:
        cfg = load_target_config(_engine_mod.TARGET_CFG)
        cpu16 = cfg["targets"]["cpu16_shared_engine"]
        self.assertIs(cpu16.get("default_reprofile_on_win"), True)
        self.assertIs(cpu16.get("default_combine_drop_one"), True)
        self.assertIs(cpu16.get("default_stack_gate_enabled"), True)
        self.assertEqual(cpu16.get("champion_ref_note"), "HALO-134 v2 w2 head (updated per row)")

        # Non-CPU16 targets must preserve False defaults for full backwards compatibility
        for other_name in ("gpu_inkling_sft", "gpu_mistral4_sft", "gpu_gemma4_sft", "cpu_inkling_prep"):
            other = cfg["targets"][other_name]
            self.assertFalse(bool(other.get("default_reprofile_on_win", False)), other_name)
            self.assertFalse(bool(other.get("default_combine_drop_one", False)), other_name)
            self.assertFalse(bool(other.get("default_stack_gate_enabled", False)), other_name)

    def test_resolve_target_loop_defaults_and_cli_overrides(self) -> None:
        cfg = load_target_config(_engine_mod.TARGET_CFG)
        cpu16 = cfg["targets"]["cpu16_shared_engine"]
        gpu = cfg["targets"]["gpu_inkling_sft"]

        # 1. cpu16_shared_engine defaults all three to True when omitted
        d_cpu16 = _engine_mod.resolve_target_loop_defaults(
            cpu16, argparse.Namespace(reprofile_on_win=None, drop_one=None, combine_on_win=None)
        )
        self.assertTrue(d_cpu16["reprofile_on_win"])
        self.assertTrue(d_cpu16["drop_one"])
        self.assertTrue(d_cpu16["combine_on_win"])
        self.assertTrue(d_cpu16["stack_gate_enabled"])

        # 2. Explicit --no-* overrides disable them cleanly
        d_cpu16_off = _engine_mod.resolve_target_loop_defaults(
            cpu16, argparse.Namespace(reprofile_on_win=False, drop_one=False, combine_on_win=False)
        )
        self.assertFalse(d_cpu16_off["reprofile_on_win"])
        self.assertFalse(d_cpu16_off["drop_one"])
        self.assertFalse(d_cpu16_off["combine_on_win"])
        self.assertFalse(d_cpu16_off["stack_gate_enabled"])

        # 3. Non-CPU16 targets keep default False when omitted, and honor explicit True
        d_gpu = _engine_mod.resolve_target_loop_defaults(gpu, argparse.Namespace())
        self.assertFalse(d_gpu["reprofile_on_win"])
        self.assertFalse(d_gpu["drop_one"])
        self.assertFalse(d_gpu["combine_on_win"])
        self.assertFalse(d_gpu["stack_gate_enabled"])

        d_gpu_on = _engine_mod.resolve_target_loop_defaults(
            gpu, argparse.Namespace(reprofile_on_win=True, drop_one=True, combine_on_win=True)
        )
        self.assertTrue(d_gpu_on["reprofile_on_win"])
        self.assertTrue(d_gpu_on["drop_one"])
        self.assertTrue(d_gpu_on["combine_on_win"])

        # 4. CLI help exposes all R1 & R2 flags
        engine_py = AUTORESEARCH_DIR / "engine.py"
        expected = {
            "execute": [
                "--reprofile-on-win",
                "--no-reprofile-on-win",
                "--via-colab",
                "--colab-session",
                "--colab-mode",
                "--colab-row",
                "--colab-base-remote",
            ],
            "combine": ["--drop-one", "--no-drop-one"],
            "loop": [
                "--reprofile-on-win",
                "--no-reprofile-on-win",
                "--combine-on-win",
                "--no-combine-on-win",
            ],
        }
        for subcmd, flags in expected.items():
            res = subprocess.run(
                [sys.executable, str(engine_py), subcmd, "--help"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"{subcmd} --help failed: {res.stderr}")
            for fl in flags:
                self.assertIn(fl, res.stdout, f"{fl} missing from `{subcmd} --help`")

    def test_cmd_combine_defaults_drop_one_on_cpu16_and_honors_no_drop_one(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            wt = root / "wt"
            shas = _init_temp_git_repo(repo)
            base_sha, champ_sha = shas[0], shas[1]
            mgr = GitExperimentManager(repo, wt)
            for slug, fname, code in (
                ("win_a", "halo/data/pipeline/native_bpe/mod_a.py", "def a() -> int:\n    return 1\n"),
                ("win_b", "halo/data/pipeline/native_bpe/mod_b.py", "def b() -> int:\n    return 2\n"),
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
                            "cpu16_shared_engine": {
                                "row_id": "nemotron-3.5-lightning-data-processing-cpu16",
                                "architecture_type": "cpu_c99_native_bpe_bfd_shared",
                                "category": "data-processing",
                                "nproc": 0,
                                "baseline_commit": base_sha,
                                "champion_commit": champ_sha,
                                "default_reprofile_on_win": True,
                                "default_combine_drop_one": True,
                                "default_stack_gate_enabled": True,
                            },
                            "gpu_inkling_sft": {
                                "row_id": "inkling2-mini-sft-lora-1gpu",
                                "nproc": 1,
                                "baseline_commit": base_sha,
                                "champion_commit": champ_sha,
                            },
                        },
                        "pods": {},
                    }
                ),
                encoding="utf-8",
            )

            base_ns = dict(
                branches="ar/win_a,ar/win_b",
                from_promoted=False,
                base_ref=None,
                via_podq=False,
                submit=False,
                tier="T1",
                pod=None,
                pod_spec="any",
                podq_timeout_min=45,
                remote_bundle_dir="/workspace/bundles/autoresearch",
            )
            with (
                contextlib.redirect_stdout(io.StringIO()),
                mock.patch.object(_engine_mod, "TARGET_CFG", cfg_path),
            ):
                # cpu16_shared_engine with drop_one=None -> defaults to True
                out_cpu16_def = _engine_mod.cmd_combine(
                    argparse.Namespace(target="cpu16_shared_engine", slug="cpu_def", drop_one=None, **base_ns)
                )
                # cpu16_shared_engine with explicit --no-drop-one -> False
                out_cpu16_no = _engine_mod.cmd_combine(
                    argparse.Namespace(target="cpu16_shared_engine", slug="cpu_no", drop_one=False, **base_ns)
                )
                # gpu_inkling_sft with drop_one=None -> defaults to False
                out_gpu_def = _engine_mod.cmd_combine(
                    argparse.Namespace(target="gpu_inkling_sft", slug="gpu_def", drop_one=None, **base_ns)
                )

            self.assertEqual(out_cpu16_def["status"], "COMBINE_OK")
            self.assertTrue(out_cpu16_def["drop_one_enabled"])
            self.assertEqual(len(out_cpu16_def["drop_one_ablations"]), 2)

            self.assertEqual(out_cpu16_no["status"], "COMBINE_OK")
            self.assertFalse(out_cpu16_no["drop_one_enabled"])
            self.assertEqual(out_cpu16_no["drop_one_ablations"], [])

            self.assertEqual(out_gpu_def["status"], "COMBINE_OK")
            self.assertFalse(out_gpu_def["drop_one_enabled"])
            self.assertEqual(out_gpu_def["drop_one_ablations"], [])

    def test_r1_end_to_end_hermetic_t0_loop_fires_reprofile_and_combine_drop_one(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            wt = root / "wt"
            shas = _init_temp_git_repo(repo)
            base_sha, champ_sha = shas[0], shas[1]
            mgr = GitExperimentManager(repo, wt)

            # Seed 1 already-promoted winning branch on top of champion
            with mgr.named_worktree(champ_sha, "prior_win_a", keep_branch=True, overwrite_branch=True) as (wtp, br_a):
                (wtp / "halo" / "data" / "pipeline" / "native_bpe" / "lever_a.py").write_text(
                    "def lever_a() -> int:\n    return 11\n", encoding="utf-8"
                )
                sha_a = mgr.commit_all(wtp, "Prior winning lever A")

            db_path = root / "mem.db"
            mem = ResearchMemory(db_path)
            _seed_cpu16_atom_and_hyp(
                mem,
                atom_id="cpu16_shared_bpe_tokenize",
                hyp_id="hyp_prior_a",
                title="Prior lever A",
                status="t0_promoted",
            )
            mem.record_experiment(
                {
                    "id": "exp_prior_win_a",
                    "hypothesis_id": "hyp_prior_a",
                    "atom_id": "cpu16_shared_bpe_tokenize",
                    "lane": "tokenization",
                    "tier": "T0",
                    "hypothesis": "Prior lever A",
                    "mechanism": "fast path A",
                    "evidence": f"colab t0 branch={br_a}",
                    "parent_commit": champ_sha,
                    "patch_commit": sha_a,
                    "git_state": "provisional",
                    "pod_alias": "colab:test-v5e1",
                    "correctness": "COLAB_T0_PARITY_PASS",
                    "passed_correctness": True,
                    "baseline_val": champ_sha[:8],
                    "result_val": "speedup=1.04x",
                    "delta_pct": 4.0,
                    "verdict": "T0_WIN_PROVISIONAL",
                    "lesson": "prior win",
                    "origin": "autoresearch_autonomous",
                    "promotion_scope": "provisional_only",
                }
            )
            _seed_cpu16_atom_and_hyp(
                mem,
                atom_id="cpu16_shared_cold_compile",
                hyp_id="hyp_new_b",
                title="New lever B",
                status="approved",
            )
            mem.close()

            cfg_path = root / "target.yaml"
            cfg_path.write_text(
                json.dumps(
                    {
                        "halo_repo": str(repo),
                        "worktree_root": str(wt),
                        "artifacts_root": str(root / "artifacts"),
                        "immutable_baseline_commit": base_sha,
                        "t1_min_gain_ratio": 1.005,
                        "readonly_paths": ["scripts/benchmarks/reference/"],
                        "forbidden_dep_files": ["pyproject.toml"],
                        "targets": {
                            "cpu16_shared_engine": {
                                "row_id": "nemotron-3.5-lightning-data-processing-cpu16",
                                "architecture_type": "cpu_c99_native_bpe_bfd_shared",
                                "category": "data-processing",
                                "nproc": 0,
                                "baseline_commit": base_sha,
                                "champion_commit": champ_sha,
                                "champion_ref_note": "HALO-134 v2 w2 head (updated per row)",
                                "default_reprofile_on_win": True,
                                "default_combine_drop_one": True,
                                "default_stack_gate_enabled": True,
                            }
                        },
                        "pods": {},
                        "providers": {},
                    }
                ),
                encoding="utf-8",
            )

            def _fake_synth(**kw: object) -> dict[str, object]:
                slug = str(kw["slug"])
                run_dir = Path(kw["run_dir"])  # type: ignore[arg-type]
                with mgr.named_worktree(champ_sha, slug, keep_branch=True, overwrite_branch=True) as (wtp, br_b):
                    (wtp / "halo" / "data" / "pipeline" / "native_bpe" / "lever_b.py").write_text(
                        "def lever_b() -> int:\n    return 22\n", encoding="utf-8"
                    )
                    sha_b = mgr.commit_all(wtp, "New winning lever B")
                patch_p = run_dir / "candidate.patch"
                patch_p.write_text("+def lever_b(): return 22\n", encoding="utf-8")
                return {
                    "ok": True,
                    "branch": br_b,
                    "patch_commit": sha_b,
                    "patch_file": str(patch_p),
                    "diff_lines": 2,
                    "repair_turns": 0,
                    "model": "mock-coder",
                    "verify_details": {},
                }

            def _fake_colab_eval(ccfg: _colab_mod.ColabEvalConfig) -> dict[str, object]:
                head_sha = mgr.resolve_sha(ccfg.head_ref)
                base_s = mgr.resolve_sha(ccfg.base_ref)
                ccfg.local_out_dir.mkdir(parents=True, exist_ok=True)
                rec_p = ccfg.local_out_dir / f"{ccfg.run_tag}_colab_receipt.json"
                rec_p.write_text("{}", encoding="utf-8")
                return {
                    "status": "OK",
                    "ok": True,
                    "rc": 0,
                    "session": ccfg.session,
                    "keep_vm": True,
                    "mode": "t0",
                    "row_id": ccfg.row_id,
                    "run_tag": ccfg.run_tag,
                    "base_sha": base_s,
                    "head_sha": head_sha,
                    "script_sha256": "1" * 64,
                    "bundle_sha256": "2" * 64,
                    "host": "colab-v5e1-hermetic",
                    "collected_before_return": True,
                    "colab_receipt_json": str(rec_p),
                    "receipts": {},
                    "payload": {
                        "ok": True,
                        "parity_ok": True,
                        "pytest_rc": 0,
                        "base_median_ms": 400.0,
                        "head_median_ms": 370.0,
                        "base_compile_ms": 300.0,
                        "head_compile_ms": 270.0,
                        "speedup": 1.0811,
                        "host": "colab-v5e1-hermetic",
                    },
                }

            loop_ns = argparse.Namespace(
                target="cpu16_shared_engine",
                atom="cpu16_shared_cold_compile",
                backend="local",
                offline=True,
                pod="auto",
                tier="T0",
                max_iters=1,
                budget_minutes=10.0,
                max_pod_minutes=0.0,
                kill_switch=str(root / "NO_STOP"),
                teacher_profile="full",
                teacher_model=None,
                coder_profile="full",
                coder_model=None,
                judge_model=None,
                max_repairs=1,
                wait_lock_s=0,
                force_research=False,
                against_official_baseline=False,
                reprofile_on_win=None,  # omitted -> must default True from target.yaml!
                combine_on_win=None,    # omitted -> must default True from target.yaml!
                drop_one=None,          # omitted -> must default True from target.yaml!
                t1_points=None,
                skip_remote=False,
                via_colab=True,
                colab_session="v5e1-hermetic",
                colab_mode="t0",
                colab_row=None,
                colab_base_remote="/content/halo_base_v2",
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

            with (
                contextlib.redirect_stdout(io.StringIO()),
                mock.patch.object(_engine_mod, "TARGET_CFG", cfg_path),
                mock.patch.object(_engine_mod, "ResearchMemory", side_effect=lambda: ResearchMemory(db_path)),
                mock.patch.object(_engine_mod, "synthesize_and_repair_patch", side_effect=_fake_synth),
                mock.patch.object(_engine_mod, "run_colab_eval", side_effect=_fake_colab_eval),
            ):
                summary = _engine_mod.cmd_loop(loop_ns)

            # 1. Resolved defaults are all True on cpu16_shared_engine
            self.assertEqual(summary["resolved_defaults"]["reprofile_on_win"], True)
            self.assertEqual(summary["resolved_defaults"]["drop_one"], True)
            self.assertEqual(summary["resolved_defaults"]["combine_on_win"], True)
            self.assertEqual(summary["iterations_completed"], 1)

            it0 = summary["iterations"][0]
            self.assertEqual(it0["verdict"], "T0_WIN_PROVISIONAL")
            self.assertEqual(it0["promotion_scope"], "provisional_only")

            # 2. Reprofile ACTUALLY fired and refreshed atoms in memory.db
            self.assertEqual(len(summary["reprofile_runs"]), 1)
            self.assertEqual(summary["reprofile_runs"][0]["status"], "OK")
            self.assertEqual(summary["reprofile_runs"][0]["mode"], "cpu16_stage_reprofile")
            mem_check = ResearchMemory(db_path)
            atom_row = mem_check.conn.execute(
                "SELECT profile_commit FROM atoms WHERE id='cpu16_shared_cold_compile'"
            ).fetchone()
            mem_check.close()
            self.assertEqual(atom_row["profile_commit"], it0["patch_commit"][:8])

            # 3. Combine --drop-one stack gate ACTUALLY fired with 2 winning branches & 2 drop-one ablations
            self.assertEqual(len(summary["stack_gate_runs"]), 1)
            sg = summary["stack_gate_runs"][0]
            self.assertTrue(sg["triggered"])
            self.assertEqual(sg["status"], "COMBINE_OK")
            self.assertTrue(sg["drop_one_enabled"])
            self.assertEqual(sg["drop_one_count"], 2)
            self.assertEqual(len(sg["applied_branches"]), 2)
            self.assertEqual(len(sg["drop_one_ablations"]), 2)
            for ab in sg["drop_one_ablations"]:
                self.assertTrue(ab["ok"])
                # Verify drop-one branch actually exists in the temporary git repo
                chk = subprocess.run(
                    ["git", "-C", str(repo), "rev-parse", "--verify", ab["combined_branch"]],
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(chk.returncode, 0, f"Missing drop-one branch {ab['combined_branch']}")

            # 4. Verify loop_summary.json & stack_gate_it01.json artifacts exist
            loop_dirs = list((root / "artifacts").glob("*_loop_cpu16_shared_engine"))
            self.assertEqual(len(loop_dirs), 1)
            self.assertTrue((loop_dirs[0] / "loop_summary.json").is_file())
            self.assertTrue((loop_dirs[0] / "stack_gate_it01.json").is_file())
            saved = json.loads((loop_dirs[0] / "loop_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(saved["stack_gate_runs"]), 1)
            self.assertEqual(len(saved["reprofile_runs"]), 1)


class TestR2ColabExecutor(unittest.TestCase):
    def test_resolve_colab_cli_supports_override_and_which(self) -> None:
        self.assertEqual(_colab_mod.resolve_colab_cli("/opt/bin/colab-workflow"), "/opt/bin/colab-workflow")
        with mock.patch.object(_colab_mod.shutil, "which", return_value="/usr/local/bin/colab-workflow"):
            self.assertEqual(_colab_mod.resolve_colab_cli(None), "/usr/local/bin/colab-workflow")
        with mock.patch.object(_colab_mod.shutil, "which", return_value=None):
            fallback = _colab_mod.resolve_colab_cli(None)
            self.assertTrue(fallback.endswith("/.local/bin/colab-workflow"))

    def test_run_colab_cmd_serial_lock_retry_forbids_env_and_keep_vm_guard(self) -> None:
        # 1. Serial-lock retry on rc==2 succeeds on 3rd attempt
        responses = [
            subprocess.CompletedProcess(["cw"], 2, stdout="", stderr="Error: serial lock held by another command"),
            subprocess.CompletedProcess(["cw"], 2, stdout="serial lock busy", stderr=""),
            subprocess.CompletedProcess(["cw"], 0, stdout="OK\n", stderr=""),
        ]
        with (
            mock.patch.object(_colab_mod.subprocess, "run", side_effect=responses) as mock_run,
            mock.patch.object(_colab_mod.time, "sleep") as mock_sleep,
        ):
            res = _colab_mod.run_colab_cmd(
                "native",
                "exec",
                "-s",
                "sess-1",
                colab_cli="/opt/fake/colab-workflow",
                max_retries=5,
                retry_sleep_s=0.5,
            )
        self.assertEqual(res.returncode, 0)
        self.assertEqual(mock_run.call_count, 3)
        self.assertEqual(mock_sleep.call_count, 2)

        # 2. ZERO --env flags allowed
        with self.assertRaises(ValueError):
            _colab_mod.run_colab_cmd("native", "exec", "--env", "FOO=1", colab_cli="/opt/fake/colab-workflow")
        with self.assertRaises(ValueError):
            _colab_mod.run_colab_cmd("native", "exec", "--env=FOO=1", colab_cli="/opt/fake/colab-workflow")

        # 3. Keep-VM guard blocks stop / delete / terminate / destroy by default
        for bad_sub in ("stop", "delete", "terminate", "destroy"):
            with self.assertRaises(ValueError):
                _colab_mod.run_colab_cmd("native", bad_sub, "-s", "sess-1", colab_cli="/opt/fake/colab-workflow")

    def test_render_remote_runner_and_gpu_screen_helper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            custom_py = root / "g4_screen.py"
            custom_py.write_text("print('{\"ok\": true}')\n", encoding="utf-8")

            gpu_cfg = _colab_mod.build_colab_gpu_screen_config(
                session="g4-screen-sess",
                halo_repo=root / "repo",
                base_ref="HEAD~1",
                head_ref="HEAD",
                run_tag="g4_probe_01",
                local_out_dir=root / "out",
                custom_script_path=custom_py,
                row_id="inkling2-mini-sft-lora-1gpu",
            )
            self.assertEqual(gpu_cfg.mode, "custom")
            self.assertTrue(gpu_cfg.keep_vm)
            self.assertEqual(gpu_cfg.cuda_visible_devices, "0")
            self.assertEqual(gpu_cfg.pinned_cpus, 0)
            self.assertTrue(gpu_cfg.extra_config["gpu_screen"])

            script = _colab_mod.render_remote_runner_script(gpu_cfg)
            # Must compile cleanly as valid Python
            compile(script, "remote_runner.py", "exec")
            # Must strip secrets and enforce isolated /tmp/ar_eval_<tag> cleanup in finally:
            self.assertIn("HF_TOKEN", script)
            self.assertIn("HUGGING_FACE_HUB_TOKEN", script)
            self.assertIn('startswith("GIT_")', script)
            self.assertIn("/tmp/ar_eval_", script)
            self.assertIn("shutil.rmtree(nv_dir, ignore_errors=True)", script)
            self.assertIn("SCRIPT_SHA256", script)

            sha_a = _colab_mod.record_script_sha256(script)
            self.assertEqual(len(sha_a), 64)
            self.assertEqual(sha_a, _colab_mod.record_script_sha256(script))

    def test_run_colab_eval_t0_and_ab_enforces_all_rules_and_collects_before_return(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            shas = _init_temp_git_repo(repo)
            base_sha, head_sha = shas[0], shas[1]

            all_invocations: list[list[str]] = []
            uploaded_cfgs: list[dict[str, object]] = []
            poll_counts: dict[str, int] = {}
            real_subprocess_run = subprocess.run

            def _fake_subprocess_run(cmd: list[str], **kw: object) -> subprocess.CompletedProcess[str]:
                if cmd and cmd[0] == "git":
                    return real_subprocess_run(cmd, **kw)  # type: ignore[arg-type]
                all_invocations.append(list(cmd))
                sub = cmd[2] if len(cmd) > 2 else ""
                if sub == "upload":
                    src = Path(cmd[5])
                    dst = cmd[6]
                    if dst.endswith(".json") and src.is_file():
                        uploaded_cfgs.append(json.loads(src.read_text(encoding="utf-8")))
                    return subprocess.CompletedProcess(cmd, 0, stdout="uploaded\n", stderr="")
                if sub == "exec":
                    script_p = Path(cmd[6])
                    body = script_p.read_text(encoding="utf-8")
                    if "LAUNCHED" in body:
                        return subprocess.CompletedProcess(cmd, 0, stdout="LAUNCHED tag=t pid=42\n", stderr="")
                    # Poller: return running on first poll, STATUS=0 on second poll
                    key = str(script_p)
                    poll_counts[key] = poll_counts.get(key, 0) + 1
                    if poll_counts[key] == 1:
                        return subprocess.CompletedProcess(cmd, 0, stdout="STATUS=running\nworking...\n", stderr="")
                    return subprocess.CompletedProcess(cmd, 0, stdout="STATUS=0\ndone\n", stderr="")
                if sub == "download":
                    remote_src = cmd[5]
                    local_dst = Path(cmd[6])
                    local_dst.parent.mkdir(parents=True, exist_ok=True)
                    if remote_src.endswith("t0_result.json"):
                        local_dst.write_text(
                            json.dumps(
                                {
                                    "ok": True,
                                    "parity_ok": True,
                                    "pytest_rc": 0,
                                    "speedup": 1.045,
                                    "base_median_ms": 400.0,
                                    "head_median_ms": 382.8,
                                    "host": "colab-v5e1-mock",
                                }
                            ),
                            encoding="utf-8",
                        )
                    elif remote_src.endswith("result.json"):
                        local_dst.write_text(
                            json.dumps(
                                {
                                    "row": "nemotron-3.5-lightning-data-processing-cpu16",
                                    "base_commit": base_sha,
                                    "head_commit": head_sha,
                                    "repeats": 5,
                                    "points_complete": True,
                                    "verdict": {"pass": True, "gain": 1.03},
                                    "points": [
                                        {
                                            "point": "full_sample",
                                            "speedup": 1.03,
                                            "within_noise": False,
                                            "checks": {"batch_digests": {"pass": True}},
                                        }
                                    ],
                                }
                            ),
                            encoding="utf-8",
                        )
                    elif remote_src.endswith("report.txt"):
                        local_dst.write_text("REPORT OK\n", encoding="utf-8")
                    elif remote_src.endswith(".zip"):
                        with zipfile.ZipFile(local_dst, "w") as zf:
                            zf.writestr("full_sample/base-0/launch.log", "base ok\n")
                            zf.writestr("full_sample/head-0/launch.log", "head ok\n")
                    elif remote_src.endswith("colab_receipt_meta.json"):
                        local_dst.write_text(json.dumps({"host": "colab-v5e1-mock"}), encoding="utf-8")
                    else:
                        local_dst.write_text("remote log line\n", encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0, stdout="downloaded\n", stderr="")
                raise AssertionError(f"Unexpected colab command: {cmd}")

            cfg_t0 = _colab_mod.ColabEvalConfig(
                session="kept-v5e1-session",
                halo_repo=repo,
                base_ref=base_sha,
                head_ref=head_sha,
                run_tag="job_t0_alpha",
                local_out_dir=root / "out_t0",
                mode="t0",
                colab_cli="/opt/fake/colab-workflow",
                poll_interval_s=0.0,
                timeout_s=30.0,
            )
            cfg_ab = _colab_mod.ColabEvalConfig(
                session="kept-v5e1-session",
                halo_repo=repo,
                base_ref=base_sha,
                head_ref=head_sha,
                run_tag="job_ab_beta",
                local_out_dir=root / "out_ab",
                mode="ab",
                repeats=5,
                colab_cli="/opt/fake/colab-workflow",
                poll_interval_s=0.0,
                timeout_s=30.0,
            )

            with mock.patch.object(_colab_mod.subprocess, "run", side_effect=_fake_subprocess_run):
                res_t0 = _colab_mod.run_colab_eval(cfg_t0)
                res_ab = _colab_mod.run_colab_eval(cfg_ab)

            # 1. ZERO --env flags in ANY invocation
            for inv in all_invocations:
                for arg in inv:
                    self.assertFalse(arg == "--env" or arg.startswith("--env="), f"Forbidden --env in {inv}")
                # Keep-VM policy: NEVER stop/delete/destroy/terminate
                for sub_tok in inv[1:4]:
                    self.assertNotIn(sub_tok.lower(), {"stop", "delete", "destroy", "terminate", "rm"})

            # 2. Fresh isolated work dirs per job
            self.assertEqual(res_t0["work_dir_remote"], "/tmp/ar_eval_job_t0_alpha")
            self.assertEqual(res_ab["work_dir_remote"], "/tmp/ar_eval_job_ab_beta")
            self.assertNotEqual(res_t0["work_dir_remote"], res_ab["work_dir_remote"])
            self.assertEqual(uploaded_cfgs[0]["work_dir_remote"], "/tmp/ar_eval_job_t0_alpha")
            self.assertEqual(uploaded_cfgs[1]["work_dir_remote"], "/tmp/ar_eval_job_ab_beta")

            # 3. Full download/collection completed BEFORE returning control, with script_sha256 recorded
            self.assertTrue(res_t0["ok"])
            self.assertTrue(res_t0["keep_vm"])
            self.assertTrue(res_t0["collected_before_return"])
            self.assertTrue(Path(res_t0["receipts"]["t0_result_json"]).is_file())
            self.assertEqual(
                res_t0["script_sha256"],
                _colab_mod.record_script_sha256(_colab_mod.render_remote_runner_script(cfg_t0)),
            )

            self.assertTrue(res_ab["ok"])
            self.assertTrue(res_ab["collected_before_return"])
            self.assertTrue(Path(res_ab["receipts"]["result_json"]).is_file())
            self.assertTrue(Path(res_ab["receipts"]["report_txt"]).is_file())
            self.assertTrue(Path(res_ab["receipts"]["receipts_zip"]).is_file())
            self.assertTrue(Path(res_ab["receipts"]["extracted_dir"]).is_dir())
            self.assertEqual(
                res_ab["script_sha256"],
                _colab_mod.record_script_sha256(_colab_mod.render_remote_runner_script(cfg_ab)),
            )

    def test_engine_execute_via_colab_logs_memory_db_and_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            wt = root / "wt"
            shas = _init_temp_git_repo(repo)
            base_sha, champ_sha = shas[0], shas[1]
            mgr = GitExperimentManager(repo, wt)
            with mgr.named_worktree(champ_sha, "colab_cand", keep_branch=True, overwrite_branch=True) as (wtp, cand_br):
                (wtp / "halo" / "data" / "pipeline" / "native_bpe" / "fast_path.py").write_text(
                    "def fast() -> int:\n    return 42\n", encoding="utf-8"
                )
                cand_sha = mgr.commit_all(wtp, "Colab candidate")

            db_path = root / "mem.db"
            mem = ResearchMemory(db_path)
            for idx in range(1, 6):
                _seed_cpu16_atom_and_hyp(
                    mem,
                    atom_id="cpu16_shared_bpe_tokenize",
                    hyp_id=f"hyp_colab_{idx}",
                    title=f"Colab candidate {idx}",
                    status="synthesized",
                )
            mem.close()

            cfg_path = root / "target.yaml"
            cfg_path.write_text(
                json.dumps(
                    {
                        "halo_repo": str(repo),
                        "worktree_root": str(wt),
                        "artifacts_root": str(root / "artifacts"),
                        "immutable_baseline_commit": base_sha,
                        "t1_min_gain_ratio": 1.005,
                        "targets": {
                            "cpu16_shared_engine": {
                                "row_id": "nemotron-3.5-lightning-data-processing-cpu16",
                                "architecture_type": "cpu_c99_native_bpe_bfd_shared",
                                "category": "data-processing",
                                "nproc": 0,
                                "baseline_commit": base_sha,
                                "champion_commit": champ_sha,
                                "default_reprofile_on_win": True,
                                "default_combine_drop_one": True,
                                "default_stack_gate_enabled": True,
                            }
                        },
                        "pods": {},
                    }
                ),
                encoding="utf-8",
            )

            seen_cfgs: list[_colab_mod.ColabEvalConfig] = []

            def _make_mock_eval(rc: int, parity_ok: bool, ok_flag: bool, speedup: float):
                def _fn(ccfg: _colab_mod.ColabEvalConfig) -> dict[str, object]:
                    seen_cfgs.append(ccfg)
                    ccfg.local_out_dir.mkdir(parents=True, exist_ok=True)
                    rec_p = ccfg.local_out_dir / f"{ccfg.run_tag}_colab_receipt.json"
                    rec_p.write_text("{}", encoding="utf-8")
                    return {
                        "status": "OK" if (rc == 0 and ok_flag and parity_ok) else "FAILED",
                        "ok": (rc == 0 and ok_flag and parity_ok),
                        "rc": rc,
                        "session": ccfg.session,
                        "keep_vm": True,
                        "mode": ccfg.mode,
                        "row_id": ccfg.row_id,
                        "run_tag": ccfg.run_tag,
                        "base_sha": champ_sha,
                        "head_sha": cand_sha,
                        "script_sha256": "a" * 64,
                        "bundle_sha256": "b" * 64,
                        "host": "colab-v5e1-test",
                        "colab_receipt_json": str(rec_p),
                        "receipts": {},
                        "payload": {
                            "ok": ok_flag,
                            "parity_ok": parity_ok,
                            "pytest_rc": 0,
                            "speedup": speedup,
                            "base_median_ms": 400.0,
                            "head_median_ms": round(400.0 / speedup, 2) if speedup > 0 else 400.0,
                            "head_compile_ms": 290.0,
                            "host": "colab-v5e1-test",
                        },
                    }

                return _fn

            def _run_exec(
                mock_fn,
                *,
                hyp_id: str = "hyp_colab_1",
                tier: str = "T0",
                colab_mode: str = "t0",
                reprofile_on_win: bool | None = None,
            ) -> dict[str, object]:
                ns = argparse.Namespace(
                    target="cpu16_shared_engine",
                    hypothesis=hyp_id,
                    branch=cand_br,
                    tier=tier,
                    pod="auto",
                    against_official_baseline=False,
                    t0_script=None,
                    wait_lock_s=0,
                    reprofile_on_win=reprofile_on_win,
                    t1_points=None,
                    via_colab=True,
                    colab_session="v5e1-kept",
                    colab_mode=colab_mode,
                    colab_row="nemotron-3.5-lightning-data-processing-cpu16",
                    colab_base_remote="/content/halo_base_v2",
                    via_podq=False,
                    submit=False,
                    wait_podq=False,
                )
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    mock.patch.object(_engine_mod, "TARGET_CFG", cfg_path),
                    mock.patch.object(_engine_mod, "ResearchMemory", side_effect=lambda: ResearchMemory(db_path)),
                    mock.patch.object(_engine_mod, "run_colab_eval", side_effect=mock_fn),
                ):
                    return _engine_mod.cmd_execute(ns)

            # Case 1: Fail-closed when remote rc != 0 (even if payload optimistically reports parity_ok=True!)
            out_bad_rc = _run_exec(_make_mock_eval(rc=1, parity_ok=True, ok_flag=True, speedup=1.15), hyp_id="hyp_colab_1")
            self.assertEqual(out_bad_rc["verdict"], "T0_FAILED")
            self.assertFalse(out_bad_rc["passed_correctness"])
            self.assertEqual(out_bad_rc["promotion_scope"], "none")
            self.assertIsNone(out_bad_rc["reprofile"])

            # Case 2: Fail-closed when parity_ok is False (even when rc == 0!)
            out_bad_parity = _run_exec(_make_mock_eval(rc=0, parity_ok=False, ok_flag=True, speedup=1.20), hyp_id="hyp_colab_2")
            self.assertEqual(out_bad_parity["verdict"], "T0_FAILED")
            self.assertFalse(out_bad_parity["passed_correctness"])
            self.assertEqual(out_bad_parity["promotion_scope"], "none")

            # Case 3: Genuine T0 win -> logs colab:<session>, host + script_sha256 in env_fingerprint, writes execute_result.json, triggers default reprofile
            out_win = _run_exec(_make_mock_eval(rc=0, parity_ok=True, ok_flag=True, speedup=1.06), hyp_id="hyp_colab_3")
            self.assertEqual(out_win["verdict"], "T0_WIN_PROVISIONAL")
            self.assertTrue(out_win["passed_correctness"])
            self.assertEqual(out_win["pod"], "colab:v5e1-kept")
            self.assertEqual(out_win["promotion_scope"], "provisional_only")
            self.assertEqual(out_win["env_fingerprint"]["script_sha256"], "a" * 64)
            self.assertEqual(out_win["env_fingerprint"]["host"], "colab-v5e1-test")
            self.assertEqual(out_win["reprofile"]["status"], "OK")

            # Case 4: Explicit --no-reprofile-on-win suppresses reprofile on win
            out_no_reprof = _run_exec(
                _make_mock_eval(rc=0, parity_ok=True, ok_flag=True, speedup=1.06),
                hyp_id="hyp_colab_4",
                reprofile_on_win=False,
            )
            self.assertEqual(out_no_reprof["verdict"], "T0_WIN_PROVISIONAL")
            self.assertIsNone(out_no_reprof["reprofile"])

            # Case 5: AB mode fail-closed when compare.py result.json has verdict.pass=False
            def _mock_ab_fail(ccfg: _colab_mod.ColabEvalConfig) -> dict[str, object]:
                ccfg.local_out_dir.mkdir(parents=True, exist_ok=True)
                ext = ccfg.local_out_dir / f"{ccfg.run_tag}_ab_extracted"
                (ext / "full_sample" / "base-0").mkdir(parents=True, exist_ok=True)
                (ext / "full_sample" / "head-0").mkdir(parents=True, exist_ok=True)
                (ext / "full_sample" / "base-0" / "launch.log").write_text("ok\n", encoding="utf-8")
                (ext / "full_sample" / "head-0" / "launch.log").write_text("ok\n", encoding="utf-8")
                rj = ccfg.local_out_dir / f"{ccfg.run_tag}_result.json"
                rj.write_text(
                    json.dumps(
                        {
                            "row": ccfg.row_id,
                            "base_commit": champ_sha,
                            "head_commit": cand_sha,
                            "repeats": 5,
                            "points_complete": True,
                            "verdict": {"pass": False, "failed": ["batch_digests"], "gain": 1.04},
                            "points": [
                                {
                                    "point": "full_sample",
                                    "speedup": 1.04,
                                    "within_noise": False,
                                    "checks": {"batch_digests": {"pass": False}},
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                return {
                    "status": "FAILED",
                    "ok": False,
                    "rc": 0,
                    "session": ccfg.session,
                    "keep_vm": True,
                    "mode": "ab",
                    "row_id": ccfg.row_id,
                    "run_tag": ccfg.run_tag,
                    "base_sha": champ_sha,
                    "head_sha": cand_sha,
                    "script_sha256": "a" * 64,
                    "bundle_sha256": "b" * 64,
                    "host": "colab-v5e1-test",
                    "colab_receipt_json": str(rj),
                    "receipts": {"result_json": str(rj), "extracted_dir": str(ext)},
                    "payload": json.loads(rj.read_text(encoding="utf-8")),
                }

            out_ab_fail = _run_exec(_mock_ab_fail, hyp_id="hyp_colab_5", tier="T1", colab_mode="ab")
            self.assertEqual(out_ab_fail["verdict"], "T1_FAILED")
            self.assertFalse(out_ab_fail["passed_correctness"])
            self.assertEqual(out_ab_fail["promotion_scope"], "none")

            # Verify ColabEvalConfig received configured base_repo_remote & keep_vm=True
            self.assertEqual(seen_cfgs[-1].base_repo_remote, "/content/halo_base_v2")
            self.assertTrue(seen_cfgs[-1].keep_vm)

            # Verify execute_result.json written under run dir
            exec_dirs = list((root / "artifacts").glob(f"{out_win['run_id']}"))
            self.assertEqual(len(exec_dirs), 1)
            self.assertTrue((exec_dirs[0] / "execute_result.json").is_file())

            # Verify memory.db logged all 5 experiments cleanly with pod_alias="colab:v5e1-kept"
            mem_r = ResearchMemory(db_path)
            rows = mem_r.conn.execute(
                "SELECT hypothesis_id, pod_alias, env_fingerprint, passed_correctness, verdict FROM experiments ORDER BY hypothesis_id ASC"
            ).fetchall()
            mem_r.close()
            self.assertEqual(len(rows), 5)
            for row in rows:
                self.assertEqual(row["pod_alias"], "colab:v5e1-kept")
                fp = json.loads(row["env_fingerprint"])
                self.assertEqual(fp["script_sha256"], "a" * 64)
                self.assertEqual(fp["host"], "colab-v5e1-test")
                self.assertTrue(fp["via_colab"])
            self.assertEqual(
                [r["verdict"] for r in rows],
                ["T0_FAILED", "T0_FAILED", "T0_WIN_PROVISIONAL", "T0_WIN_PROVISIONAL", "T1_FAILED"],
            )
            self.assertEqual([r["passed_correctness"] for r in rows], [0, 0, 1, 1, 0])


class TestR1R2HygieneInvariants(unittest.TestCase):
    def test_new_files_have_zero_hardcoded_home_paths_ips_or_secret_literals(self) -> None:
        files_to_check = [
            AUTORESEARCH_DIR / "colab_executor.py",
            AUTORESEARCH_DIR / "tests" / "test_r1_r2_cpu16_colab.py",
        ]
        user_home_re = re.compile(r"/[U]sers/[A-Za-z0-9._-]+")
        ipv4_re = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
        # Assemble secret-prefix detector dynamically so this test contains zero synthetic key literals
        secret_re = re.compile(
            r"\b(?:"
            + "|".join(
                [
                    "sk" + "-or-v1-[A-Za-z0-9]{10,}",
                    "sk" + "-proj-[A-Za-z0-9]{10,}",
                    "fc" + "-[A-Za-z0-9]{16,}",
                    "tvly" + "-[A-Za-z0-9]{10,}",
                    "hf" + "_[A-Za-z0-9]{16,}",
                ]
            )
            + r")\b"
        )
        for path in files_to_check:
            txt = path.read_text(encoding="utf-8")
            self.assertEqual(user_home_re.findall(txt), [], f"Hardcoded macOS user path in {path.name}")
            ips = [ip for ip in ipv4_re.findall(txt) if ip != "127.0.0.1" and not ip.startswith("192.0.2.")]
            self.assertEqual(ips, [], f"Operational IP found in {path.name}: {ips}")
            self.assertEqual(secret_re.findall(txt), [], f"Synthetic secret literal found in {path.name}")

    def test_extract_symbol_context_prioritizes_qualified_method_and_c_symbol(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            repo.mkdir()
            _init_temp_git_repo(repo)
            py_pad = "\n".join(f"        x{i} = {i}" for i in range(120))
            (repo / "big.py").write_text(
                f"class Earlier:\n    def forward(self):\n{py_pad}\n        return 1\n\n"
                "class TargetOp:\n    def forward(self, x):\n        return x * 2\n",
                encoding="utf-8",
            )
            c_pad = "\n".join(f"static int pad_{i}(void) {{ return {i}; }}" for i in range(120))
            (repo / "big.c").write_text(
                f"{c_pad}\nint hot_c_kernel(int n) {{\n    return n + 7;\n}}\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "-C", str(repo), "add", "big.py", "big.c"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "add big files"], check=True)
            sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

            mgr = GitExperimentManager(repo)
            py_ctx = mgr.extract_symbol_context(sha, "big.py", ["TargetOp.forward"], max_chars=500)
            self.assertIn("[TARGET:TargetOp.forward]", py_ctx)
            self.assertIn("return x * 2", py_ctx)

            c_ctx = mgr.extract_symbol_context(sha, "big.c", ["hot_c_kernel"], max_chars=500)
            self.assertIn("[C_TARGET:hot_c_kernel]", c_ctx)
            self.assertIn("return n + 7", c_ctx)


if __name__ == "__main__":
    unittest.main()
