#!/usr/bin/env python3
"""Reusable Colab VM executor for HALO AutoResearch (`execute --via-colab`).

Generalizes the two-stage detached Colab evaluation workflow into a clean, testable module
supporting CPU16 T0 / official compare.py A/B runs as well as custom GPU (e.g. G4) screen
scripts, while enforcing all operational invariants:

  1. Keep-VM policy (`keep_vm=True` default): NEVER stops/deletes/terminates a shared VM.
  2. Fresh isolated work dir per job (`/tmp/ar_eval_<run_tag>` and `/content/ar_eval_out/<run_tag>`)
     with guaranteed removal of `/tmp/ar_eval_<run_tag>` after receipts are copied out.
  3. Complete result & receipt collection (`t0_result.json` or `result.json` + `report.txt`
     + `<tag>_ab_receipts.zip`) BEFORE returning control so sequential jobs never overlap.
  4. ZERO `--env` flags passed to `colab-workflow` (all non-secret config is baked into the
     uploaded JSON config & remote runner script; `HF_TOKEN`/`HUGGING_FACE_HUB_TOKEN`/`GIT_*`
     are stripped inside the remote runner).
  5. Serial-lock retry (`returncode == 2` with `"serial lock"` in output) with configurable
     backoff and retry count.
  6. Exact `script_sha256` and `bundle_sha256` recorded in every receipt, with fail-closed
     verdict determination.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any
import zipfile

DEFAULT_ROW_ID = "nemotron-3.5-lightning-data-processing-cpu16"
DEFAULT_BASE_REPO_REMOTE = "/content/ar_base/repo"
DEFAULT_GPU_BASE_REPO_REMOTE = "/content/halo_base_v2"
DEFAULT_VENV_PYTHON = "/content/venv/bin/python"
DEFAULT_REF_ROOT = "/content/ar_base/ref"
DEFAULT_SAMPLE_PARQUET = (
    "/content/ar_base/ref/data/samples/"
    "HuggingFaceFW--fineweb-edu-87f09149ef47-100000.parquet"
)
DEFAULT_TOK_CACHE_ROOT = "/content/tok_cache"
DEFAULT_TOK_DIR = (
    "/content/tok_cache/hub/"
    "models--nvidia--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/"
    "snapshots/a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
)
DEFAULT_PYTEST_TARGET = "tests/cpu/data/test_native_bpe_and_fast_text_prep.py"

VALID_COLAB_MODES = ("t0", "ab", "custom")
_RUN_TAG_RE = re.compile(r"^[A-Za-z0-9._-]{1,96}$")
_LIFECYCLE_MUTATION_SUBCMDS = frozenset({"stop", "delete", "destroy", "terminate", "rm"})


def resolve_colab_cli(colab_cli: str | None = None) -> str:
    """Resolve the `colab-workflow` binary path without hardcoding any user home directory."""
    if colab_cli and str(colab_cli).strip():
        return str(Path(str(colab_cli).strip()).expanduser())
    found = shutil.which("colab-workflow")
    if found:
        return found
    return str(Path("~/.local/bin/colab-workflow").expanduser())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def record_script_sha256(script_text: str) -> str:
    """Return the canonical hex SHA-256 digest of a UTF-8 script body."""
    return sha256_bytes(script_text.encode("utf-8"))


def sanitize_run_tag(run_tag: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(run_tag or "").strip()).strip("._-")
    if not cleaned:
        raise ValueError(f"Invalid empty run_tag: {run_tag!r}")
    cleaned = cleaned[:96]
    if not _RUN_TAG_RE.fullmatch(cleaned):
        raise ValueError(f"Unsafe run_tag after sanitization: {run_tag!r}")
    return cleaned


@dataclass
class ColabEvalConfig:
    """Configuration for a single isolated evaluation job on a Colab VM."""

    session: str
    halo_repo: Path
    base_ref: str
    head_ref: str
    run_tag: str
    local_out_dir: Path
    mode: str = "t0"  # "t0", "ab", or "custom"
    row_id: str = DEFAULT_ROW_ID
    repeats: int = 5
    t0_repeats: int = 3
    keep_vm: bool = True
    colab_cli: str | None = None
    base_repo_remote: str = DEFAULT_BASE_REPO_REMOTE
    venv_python: str = DEFAULT_VENV_PYTHON
    ref_root: str = DEFAULT_REF_ROOT
    sample_parquet: str = DEFAULT_SAMPLE_PARQUET
    tok_dir: str = DEFAULT_TOK_DIR
    tok_cache_root: str = DEFAULT_TOK_CACHE_ROOT
    pytest_target: str = DEFAULT_PYTEST_TARGET
    immutable_anchor_sha: str | None = None
    custom_script_path: Path | None = None
    custom_args: list[str] = field(default_factory=list)
    cuda_visible_devices: str = ""
    pinned_cpus: int = 16
    check_readonly_ref: bool = True
    poll_interval_s: float | None = None
    timeout_s: float | None = None
    cmd_timeout_s: int = 90
    serial_lock_retries: int = 8
    serial_lock_sleep_s: float = 6.0
    extra_config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.session = str(self.session or "").strip()
        if not self.session:
            raise ValueError("ColabEvalConfig.session must be a non-empty session name")
        self.halo_repo = Path(self.halo_repo)
        self.local_out_dir = Path(self.local_out_dir)
        self.mode = str(self.mode or "t0").strip().lower()
        if self.mode not in VALID_COLAB_MODES:
            raise ValueError(f"Unsupported Colab eval mode {self.mode!r}; expected one of {VALID_COLAB_MODES}")
        self.run_tag = sanitize_run_tag(self.run_tag)
        if self.custom_script_path is not None:
            self.custom_script_path = Path(self.custom_script_path)
        self.repeats = max(1, int(self.repeats))
        self.t0_repeats = max(1, int(self.t0_repeats))
        self.pinned_cpus = max(0, int(self.pinned_cpus))
        if self.poll_interval_s is None:
            self.poll_interval_s = 12.0 if self.mode == "t0" else (15.0 if self.mode == "custom" else 45.0)
        if self.timeout_s is None:
            self.timeout_s = 300.0 if self.mode == "t0" else 900.0


def build_colab_gpu_screen_config(
    *,
    session: str,
    halo_repo: Path | str,
    base_ref: str,
    head_ref: str,
    run_tag: str,
    local_out_dir: Path | str,
    custom_script_path: Path | str,
    row_id: str = "",
    cuda_visible_devices: str = "0",
    base_repo_remote: str = DEFAULT_GPU_BASE_REPO_REMOTE,
    venv_python: str = DEFAULT_VENV_PYTHON,
    ref_root: str = DEFAULT_REF_ROOT,
    colab_cli: str | None = None,
    keep_vm: bool = True,
    immutable_anchor_sha: str | None = None,
    custom_args: list[str] | None = None,
    extra_config: dict[str, Any] | None = None,
    poll_interval_s: float = 15.0,
    timeout_s: float = 900.0,
) -> ColabEvalConfig:
    """Build a `ColabEvalConfig` for Colab G4 GPU screens using a custom Python script."""
    merged_extra = dict(extra_config or {})
    merged_extra.setdefault("gpu_screen", True)
    return ColabEvalConfig(
        session=session,
        halo_repo=Path(halo_repo),
        base_ref=base_ref,
        head_ref=head_ref,
        run_tag=run_tag,
        local_out_dir=Path(local_out_dir),
        mode="custom",
        row_id=row_id,
        keep_vm=keep_vm,
        colab_cli=colab_cli,
        base_repo_remote=base_repo_remote,
        venv_python=venv_python,
        ref_root=ref_root,
        immutable_anchor_sha=immutable_anchor_sha,
        custom_script_path=Path(custom_script_path),
        custom_args=list(custom_args or []),
        cuda_visible_devices=str(cuda_visible_devices),
        pinned_cpus=0,
        poll_interval_s=poll_interval_s,
        timeout_s=timeout_s,
        extra_config=merged_extra,
    )


def run_colab_cmd(
    *args: str,
    colab_cli: str | None = None,
    timeout: int = 90,
    max_retries: int = 8,
    retry_sleep_s: float = 6.0,
    allow_lifecycle_mutation: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run a `colab-workflow` CLI command with `--env` prohibition, keep-VM guard, and serial-lock retry."""
    for a in args:
        s = str(a)
        if s == "--env" or s.startswith("--env="):
            raise ValueError(
                "Passing `--env` to colab-workflow is forbidden; bake non-secret config into uploaded JSON/script."
            )
    if not allow_lifecycle_mutation:
        for token in args[:3]:
            if str(token).strip().lower() in _LIFECYCLE_MUTATION_SUBCMDS:
                raise ValueError(
                    f"Keep-VM policy forbids colab-workflow lifecycle mutation subcommand: {token!r}"
                )

    cli = resolve_colab_cli(colab_cli)
    cmd = [cli, *[str(a) for a in args]]
    attempts = max(1, int(max_retries))
    last_proc: subprocess.CompletedProcess[str] | None = None
    for attempt in range(attempts):
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)
        last_proc = proc
        combined = f"{proc.stdout or ''}\n{proc.stderr or ''}".lower()
        if proc.returncode == 2 and "serial lock" in combined and attempt + 1 < attempts:
            time.sleep(retry_sleep_s)
            continue
        return proc
    assert last_proc is not None
    return last_proc


def build_candidate_bundle(
    halo_repo: Path | str,
    base_ref: str,
    head_ref: str,
    bundle_path: Path | str,
    *,
    immutable_anchor_sha: str | None = None,
) -> dict[str, Any]:
    """Package `base_ref` and `head_ref` into a deterministic git bundle and return SHA-256 metadata."""
    repo = Path(halo_repo)
    bnd = Path(bundle_path)
    bnd.parent.mkdir(parents=True, exist_ok=True)

    base_sha = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", f"{base_ref}^{{commit}}"],
        text=True,
    ).strip()
    head_sha = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", f"{head_ref}^{{commit}}"],
        text=True,
    ).strip()

    nonce = f"{os.getpid()}_{int(time.time() * 1000)}"
    tmp_base_ref = f"refs/autoresearch/_colab_base_{nonce}"
    tmp_head_ref = f"refs/autoresearch/_colab_head_{nonce}"
    subprocess.run(["git", "-C", str(repo), "update-ref", tmp_base_ref, base_sha], check=True)
    subprocess.run(["git", "-C", str(repo), "update-ref", tmp_head_ref, head_sha], check=True)
    try:
        rev_args: list[str] = [tmp_base_ref, tmp_head_ref]
        if immutable_anchor_sha:
            anc_probe = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "--verify", f"{immutable_anchor_sha}^{{commit}}"],
                text=True,
                capture_output=True,
                check=False,
            )
            if anc_probe.returncode == 0:
                anc_full = anc_probe.stdout.strip()
                base_has_anc = (
                    subprocess.run(
                        ["git", "-C", str(repo), "merge-base", "--is-ancestor", anc_full, base_sha],
                        capture_output=True,
                        check=False,
                    ).returncode
                    == 0
                )
                head_has_anc = (
                    subprocess.run(
                        ["git", "-C", str(repo), "merge-base", "--is-ancestor", anc_full, head_sha],
                        capture_output=True,
                        check=False,
                    ).returncode
                    == 0
                )
                # Only exclude anchor when it is a strict ancestor of at least one bundled ref
                if base_has_anc and head_has_anc and (base_sha != anc_full or head_sha != anc_full):
                    rev_args = [f"^{anc_full}", tmp_base_ref, tmp_head_ref]

        subprocess.run(
            ["git", "-C", str(repo), "bundle", "create", str(bnd), *rev_args],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    finally:
        subprocess.run(["git", "-C", str(repo), "update-ref", "-d", tmp_base_ref], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        subprocess.run(["git", "-C", str(repo), "update-ref", "-d", tmp_head_ref], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    return {
        "bundle_path": str(bnd),
        "bundle_sha256": sha256_file(bnd),
        "bundle_bytes": bnd.stat().st_size,
        "base_sha": base_sha,
        "head_sha": head_sha,
    }


def _remote_paths_for_tag(run_tag: str) -> dict[str, str]:
    tag = sanitize_run_tag(run_tag)
    return {
        "bundle": f"/content/ar_cand_{tag}.bundle",
        "cfg": f"/content/ar_eval_cfg_{tag}.json",
        "runner": f"/content/ar_eval_runner_{tag}.py",
        "custom_script": f"/content/ar_eval_custom_{tag}.py",
        "log": f"/content/ar_eval_{tag}.log",
        "rc": f"/content/ar_eval_{tag}.rc",
        "pid": f"/content/ar_eval_{tag}.pid",
        "work_dir": f"/tmp/ar_eval_{tag}",
        "out_dir": f"/content/ar_eval_out/{tag}",
        "zip": f"/content/ar_eval_{tag}.zip",
    }


def build_remote_eval_config(
    cfg: ColabEvalConfig,
    *,
    base_sha: str,
    head_sha: str,
    bundle_sha256: str,
    runner_script_sha256: str,
    custom_script_sha256: str = "",
) -> dict[str, Any]:
    """Build the non-secret JSON configuration baked and uploaded to the Colab VM."""
    rpaths = _remote_paths_for_tag(cfg.run_tag)
    return {
        "base_sha": base_sha,
        "head_sha": head_sha,
        "run_tag": cfg.run_tag,
        "mode": cfg.mode,
        "row_id": cfg.row_id,
        "repeats": int(cfg.repeats),
        "t0_repeats": int(cfg.t0_repeats),
        "base_repo_remote": cfg.base_repo_remote,
        "venv_python": cfg.venv_python,
        "ref_root": cfg.ref_root,
        "sample_parquet": cfg.sample_parquet,
        "tok_dir": cfg.tok_dir,
        "tok_cache_root": cfg.tok_cache_root,
        "pytest_target": cfg.pytest_target,
        "bundle_remote": rpaths["bundle"],
        "bundle_sha256": bundle_sha256,
        "runner_script_sha256": runner_script_sha256,
        "custom_script_remote": rpaths["custom_script"] if cfg.mode == "custom" else "",
        "custom_script_sha256": custom_script_sha256,
        "custom_args": list(cfg.custom_args),
        "cuda_visible_devices": str(cfg.cuda_visible_devices),
        "pinned_cpus": int(cfg.pinned_cpus),
        "check_readonly_ref": bool(cfg.check_readonly_ref),
        "work_dir_remote": rpaths["work_dir"],
        "out_dir_remote": rpaths["out_dir"],
        "zip_remote": rpaths["zip"],
        "extra_config": dict(cfg.extra_config),
    }


_REMOTE_RUNNER_TEMPLATE = r'''#!/usr/bin/env python3
"""Isolated remote Colab evaluator rendered by halo-autoresearch colab_executor.py."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import time
import zipfile

# Strip any secret/git env vars unconditionally (ZERO secrets via --env or inherited env).
for _k in list(os.environ):
    if "HF_TOKEN" in _k or "HUGGING_FACE_HUB_TOKEN" in _k or _k.startswith("GIT_"):
        del os.environ[_k]

REMOTE_CFG_PATH = __REMOTE_CFG_PATH_JSON__
cfg = json.loads(Path(REMOTE_CFG_PATH).read_text(encoding="utf-8"))

BASE_SHA = str(cfg["base_sha"])
HEAD_SHA = str(cfg["head_sha"])
RUN_TAG = str(cfg["run_tag"])
MODE = str(cfg["mode"])
ROW_ID = str(cfg.get("row_id") or "")
REPEATS = int(cfg.get("repeats", 5))
T0_REPEATS = int(cfg.get("t0_repeats", 3))
BASE_REPO_REMOTE = str(cfg.get("base_repo_remote") or "/content/ar_base/repo")
PY = str(cfg.get("venv_python") or "/content/venv/bin/python")
REF_ROOT = str(cfg.get("ref_root") or "/content/ar_base/ref")
if not Path(REF_ROOT).is_dir():
    for _cand_ref in ("/content/ref_data", "/content/ar_base/ref"):
        if Path(_cand_ref).is_dir():
            REF_ROOT = _cand_ref
            break
SAMPLE_P = str(cfg.get("sample_parquet") or "")
if not SAMPLE_P or not Path(SAMPLE_P).is_file():
    for _cand_s in (
        f"{REF_ROOT.rstrip('/')}/data/samples/HuggingFaceFW--fineweb-edu-87f09149ef47-100000.parquet",
        f"{REF_ROOT.rstrip('/')}/samples/HuggingFaceFW--fineweb-edu-87f09149ef47-100000.parquet",
        "/content/ref_data/data/samples/HuggingFaceFW--fineweb-edu-87f09149ef47-100000.parquet",
        "/content/ar_base/ref/data/samples/HuggingFaceFW--fineweb-edu-87f09149ef47-100000.parquet",
    ):
        if Path(_cand_s).is_file():
            SAMPLE_P = _cand_s
            break
TOK_DIR = str(cfg.get("tok_dir") or "")
TOK_CACHE_ROOT = str(cfg.get("tok_cache_root") or "/content/tok_cache")
PYTEST_TARGET = str(cfg.get("pytest_target") or "")
BUNDLE_REMOTE = str(cfg["bundle_remote"])
EXPECTED_BUNDLE_SHA = str(cfg.get("bundle_sha256") or "")
CUSTOM_SCRIPT_REMOTE = str(cfg.get("custom_script_remote") or "")
EXPECTED_CUSTOM_SHA = str(cfg.get("custom_script_sha256") or "")
CUSTOM_ARGS = list(cfg.get("custom_args") or [])
CUDA_VISIBLE_DEVICES = str(cfg.get("cuda_visible_devices", ""))
PINNED_CPUS = int(cfg.get("pinned_cpus", 16))
CHECK_READONLY_REF = bool(cfg.get("check_readonly_ref", True))

SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
HOST_NAME = socket.gethostname()
HOST_PLATFORM = platform.platform()

out_dir = Path(str(cfg.get("out_dir_remote") or f"/content/ar_eval_out/{RUN_TAG}"))
nv_dir = Path(str(cfg.get("work_dir_remote") or f"/tmp/ar_eval_{RUN_TAG}"))
zip_p = Path(str(cfg.get("zip_remote") or f"/content/ar_eval_{RUN_TAG}.zip"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_meta(extra: dict) -> None:
    meta = {
        "run_tag": RUN_TAG,
        "mode": MODE,
        "row_id": ROW_ID,
        "base_sha": BASE_SHA,
        "head_sha": HEAD_SHA,
        "script_sha256": SCRIPT_SHA256,
        "bundle_sha256": EXPECTED_BUNDLE_SHA,
        "custom_script_sha256": EXPECTED_CUSTOM_SHA,
        "host": HOST_NAME,
        "platform": HOST_PLATFORM,
        "work_dir": str(nv_dir),
        "out_dir": str(out_dir),
    }
    meta.update(extra)
    (out_dir / "colab_receipt_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


for _d in (out_dir, nv_dir):
    if _d.exists():
        shutil.rmtree(_d)
    _d.mkdir(parents=True)

exit_code = 1
try:
    bundle_p = Path(BUNDLE_REMOTE)
    actual_bundle_sha = _sha256_file(bundle_p)
    if EXPECTED_BUNDLE_SHA and actual_bundle_sha != EXPECTED_BUNDLE_SHA:
        raise RuntimeError(f"BUNDLE_SHA256_MISMATCH: expected={EXPECTED_BUNDLE_SHA} actual={actual_bundle_sha}")

    w_dir = nv_dir / "repo"
    subprocess.run(["git", "clone", "-q", BASE_REPO_REMOTE, str(w_dir)], check=True)
    subprocess.run(
        ["git", "-C", str(w_dir), "fetch", "-q", BUNDLE_REMOTE, "refs/*:refs/remotes/ar_eval/*"],
        check=True,
    )
    subprocess.run(["git", "-C", str(w_dir), "checkout", "-q", "--detach", HEAD_SHA], check=True)
    got_head = subprocess.check_output(["git", "-C", str(w_dir), "rev-parse", "HEAD"], text=True).strip()
    if got_head != HEAD_SHA:
        raise RuntimeError(f"HEAD_SHA_MISMATCH: got={got_head} expected={HEAD_SHA}")
    if CHECK_READONLY_REF:
        subprocess.run(
            ["git", "-C", str(w_dir), "diff", "--quiet", BASE_SHA, HEAD_SHA, "--", "scripts/benchmarks/reference"],
            check=True,
        )

    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": CUDA_VISIBLE_DEVICES,
            "HF_HOME": TOK_CACHE_ROOT,
            "HF_HUB_CACHE": f"{TOK_CACHE_ROOT.rstrip('/')}/hub",
            "HF_HUB_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )

    if MODE == "t0":
        t0_summary = {
            "run_tag": RUN_TAG,
            "base_sha": BASE_SHA,
            "head_sha": HEAD_SHA,
            "mode": "t0",
            "row_id": ROW_ID,
            "host": HOST_NAME,
            "platform": HOST_PLATFORM,
            "script_sha256": SCRIPT_SHA256,
            "bundle_sha256": actual_bundle_sha,
        }
        pytest_rc = 0
        if PYTEST_TARGET:
            p_test = subprocess.run(
                [PY, "-B", "-m", "pytest", "-q", PYTEST_TARGET],
                cwd=w_dir,
                env=env,
                text=True,
                capture_output=True,
            )
            pytest_rc = int(p_test.returncode)
            t0_summary["pytest_rc"] = pytest_rc
            t0_summary["pytest_tail"] = (p_test.stdout + "\n" + p_test.stderr)[-1200:]
            if pytest_rc != 0:
                t0_summary["ok"] = False
                t0_summary["parity_ok"] = False
                (out_dir / "t0_result.json").write_text(json.dumps(t0_summary, indent=2) + "\n", encoding="utf-8")
                _write_meta({"rc": 1, "ok": False})
                print(json.dumps(t0_summary), flush=True)
                exit_code = 1
                sys.exit(exit_code)
        else:
            t0_summary["pytest_rc"] = 0

        bench_one = (
            "import hashlib, json, os, sys, tempfile, time\n"
            "from pathlib import Path\n"
            "pin_n = int(sys.argv[4])\n"
            "if pin_n > 0 and hasattr(os, 'sched_setaffinity'):\n"
            "    os.sched_setaffinity(0, set(range(pin_n)))\n"
            "repo, sample_p, tok_dir = sys.argv[1], sys.argv[2], sys.argv[3]\n"
            "sys.path.insert(0, repo)\n"
            "import halo.data.pipeline.native_bpe.engine as nbpe\n"
            "from halo.data.preprocessed.metadata import PreprocessingConfig\n"
            "from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, run_dataset_preparation\n"
            "from scripts.benchmarks.reference.preparation import digest_rows, read_artifact, TRAINED_COLUMNS\n"
            "t_comp = [0.0]\n"
            "orig_comp = nbpe._compile_native_lib\n"
            "def _wcomp(*a, **kw):\n"
            "    t0 = time.perf_counter()\n"
            "    r = orig_comp(*a, **kw)\n"
            "    t_comp[0] += (time.perf_counter() - t0) * 1000.0\n"
            "    return r\n"
            "nbpe._compile_native_lib = _wcomp\n"
            "with tempfile.TemporaryDirectory() as td:\n"
            "    out_p = str(Path(td) / 'out')\n"
            "    args = PrepareDatasetArguments(input=sample_p, output=out_p, overwrite=True)\n"
            "    p_cfg = PreprocessingConfig(\n"
            "        model_name_or_path=tok_dir, mode='text', text_field='text',\n"
            "        max_length=4096, pack_sequences=True, packing_strategy='bfd',\n"
            "        append_eos=True, num_proc=(pin_n if pin_n > 0 else 16),\n"
            "    )\n"
            "    t0 = time.perf_counter()\n"
            "    run_dataset_preparation(args, p_cfg)\n"
            "    train = read_artifact(out_p, p_cfg)\n"
            "    total_ms = (time.perf_counter() - t0) * 1000.0\n"
            "    dig = digest_rows(train, [c for c in TRAINED_COLUMNS if c in train.column_names])\n"
            "print(json.dumps({\n"
            "    'total_ms': round(total_ms, 2),\n"
            "    'compile_ms': round(t_comp[0], 2),\n"
            "    'rows': dig['rows'],\n"
            "    'tokens': dig['tokens'],\n"
            "    'batch_digests_sha': hashlib.sha256(json.dumps(dig['batch_digests']).encode()).hexdigest()[:16],\n"
            "}))\n"
        )

        base_w = nv_dir / "base_repo"
        subprocess.run(["git", "clone", "-q", str(w_dir), str(base_w)], check=True)
        subprocess.run(["git", "-C", str(base_w), "checkout", "-q", "--detach", BASE_SHA], check=True)

        base_runs, head_runs = [], []
        for rep in range(T0_REPEATS):
            order = [("base", base_w), ("head", w_dir)] if rep % 2 == 0 else [("head", w_dir), ("base", base_w)]
            for side, rpath in order:
                pr = subprocess.run(
                    [PY, "-B", "-c", bench_one, str(rpath), SAMPLE_P, TOK_DIR, str(PINNED_CPUS)],
                    env=env,
                    text=True,
                    capture_output=True,
                )
                if pr.returncode != 0:
                    t0_summary["ok"] = False
                    t0_summary["parity_ok"] = False
                    t0_summary["error"] = f"{side} launch failed rc={pr.returncode}: {(pr.stderr or pr.stdout)[-800:]}"
                    (out_dir / "t0_result.json").write_text(json.dumps(t0_summary, indent=2) + "\n", encoding="utf-8")
                    _write_meta({"rc": 1, "ok": False})
                    print(json.dumps(t0_summary), flush=True)
                    exit_code = 1
                    sys.exit(exit_code)
                rec = json.loads(pr.stdout.strip().splitlines()[-1])
                (base_runs if side == "base" else head_runs).append(rec)

        b_digs = {r["batch_digests_sha"] for r in base_runs}
        h_digs = {r["batch_digests_sha"] for r in head_runs}
        parity_ok = (
            len(b_digs) == 1
            and b_digs == h_digs
            and base_runs[0]["rows"] == head_runs[0]["rows"]
            and base_runs[0]["tokens"] == head_runs[0]["tokens"]
        )
        b_med = statistics.median([r["total_ms"] for r in base_runs])
        h_med = statistics.median([r["total_ms"] for r in head_runs])
        b_comp = statistics.median([r["compile_ms"] for r in base_runs])
        h_comp = statistics.median([r["compile_ms"] for r in head_runs])
        t0_summary.update(
            {
                "ok": bool(parity_ok),
                "parity_ok": bool(parity_ok),
                "base_median_ms": round(b_med, 2),
                "head_median_ms": round(h_med, 2),
                "speedup": round(b_med / h_med, 4) if h_med > 0 else 0.0,
                "base_compile_ms": round(b_comp, 2),
                "head_compile_ms": round(h_comp, 2),
                "base_runs": base_runs,
                "head_runs": head_runs,
            }
        )
        (out_dir / "t0_result.json").write_text(json.dumps(t0_summary, indent=2) + "\n", encoding="utf-8")
        _write_meta({"rc": 0 if parity_ok else 1, "ok": bool(parity_ok)})
        print(json.dumps(t0_summary, indent=2), flush=True)
        exit_code = 0 if parity_ok else 1

    elif MODE == "ab":
        ab_dir = nv_dir / "ab"
        ab_dir.mkdir(parents=True)
        cmd = [
            PY,
            "-B",
            "scripts/benchmarks/reference/compare.py",
            "run",
            ROW_ID,
            "--base",
            BASE_SHA,
            "--repeats",
            str(REPEATS),
            "--root",
            REF_ROOT,
            "--out",
            str(ab_dir),
        ]
        t0 = time.time()
        with (out_dir / "run.log").open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                cmd,
                cwd=w_dir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                lf.write(line)
                print(line, end="", flush=True)
            rc = int(proc.wait())
        elapsed = time.time() - t0
        rep = subprocess.run(
            [PY, "-B", "scripts/benchmarks/reference/compare.py", "report", str(ab_dir)],
            cwd=w_dir,
            env=env,
            text=True,
            capture_output=True,
        )
        (out_dir / "report.txt").write_text(rep.stdout + rep.stderr, encoding="utf-8")
        for p in ab_dir.rglob("*"):
            if p.is_file() and p.suffix in {".json", ".txt", ".log"}:
                dst = out_dir / p.relative_to(ab_dir)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
        for fname in ("lscpu_full.txt", "pip_versions.txt"):
            src = Path("/content/env_receipts") / fname
            if src.is_file():
                shutil.copy2(src, out_dir / fname)
        _write_meta({"rc": rc, "elapsed_s": round(elapsed, 2)})
        with zipfile.ZipFile(zip_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(out_dir.rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(out_dir).as_posix())
        print(
            f"AR_AB_DONE rc={rc} elapsed={elapsed:.1f}s script_sha256={SCRIPT_SHA256[:12]} zip={zip_p} bytes={zip_p.stat().st_size}",
            flush=True,
        )
        exit_code = rc

    elif MODE == "custom":
        cpath = Path(CUSTOM_SCRIPT_REMOTE)
        if not cpath.is_file():
            raise RuntimeError(f"MISSING_CUSTOM_SCRIPT:{CUSTOM_SCRIPT_REMOTE}")
        actual_csha = _sha256_file(cpath)
        if EXPECTED_CUSTOM_SHA and actual_csha != EXPECTED_CUSTOM_SHA:
            raise RuntimeError(f"CUSTOM_SCRIPT_SHA256_MISMATCH: expected={EXPECTED_CUSTOM_SHA} actual={actual_csha}")

        base_w = nv_dir / "base_repo"
        subprocess.run(["git", "clone", "-q", str(w_dir), str(base_w)], check=True)
        subprocess.run(["git", "-C", str(base_w), "checkout", "-q", "--detach", BASE_SHA], check=True)

        env.update(
            {
                "AR_RUN_TAG": RUN_TAG,
                "AR_ROW_ID": ROW_ID,
                "AR_BASE_SHA": BASE_SHA,
                "AR_HEAD_SHA": HEAD_SHA,
                "AR_WORK_REPO": str(w_dir),
                "AR_BASE_REPO": str(base_w),
                "AR_OUT_DIR": str(out_dir),
                "AR_CFG_JSON": REMOTE_CFG_PATH,
                "PYTHONPATH": str(w_dir),
            }
        )
        t0 = time.time()
        pr = subprocess.run(
            [PY, "-B", str(cpath), *CUSTOM_ARGS],
            cwd=w_dir,
            env=env,
            text=True,
            capture_output=True,
        )
        elapsed = time.time() - t0
        (out_dir / "report.txt").write_text(pr.stdout + ("\n--- STDERR ---\n" + pr.stderr if pr.stderr else ""), encoding="utf-8")

        parsed: dict = {}
        custom_json_p = out_dir / "custom_result.json"
        if custom_json_p.is_file():
            try:
                parsed = json.loads(custom_json_p.read_text(encoding="utf-8"))
            except Exception:
                parsed = {}
        else:
            for line in reversed((pr.stdout or "").splitlines()):
                s = line.strip()
                if s.startswith("{") and s.endswith("}"):
                    try:
                        parsed = json.loads(s)
                        break
                    except Exception:
                        continue

        ok_flag = (pr.returncode == 0) and (parsed.get("ok", True) is True) and (parsed.get("parity_ok", True) is True)
        res_doc = {
            **parsed,
            "run_tag": RUN_TAG,
            "mode": "custom",
            "row_id": ROW_ID,
            "base_sha": BASE_SHA,
            "head_sha": HEAD_SHA,
            "rc": int(pr.returncode),
            "ok": bool(ok_flag),
            "elapsed_s": round(elapsed, 2),
            "host": HOST_NAME,
            "platform": HOST_PLATFORM,
            "script_sha256": SCRIPT_SHA256,
            "custom_script_sha256": actual_csha,
            "bundle_sha256": actual_bundle_sha,
            "stdout_tail": (pr.stdout or "")[-1200:],
            "stderr_tail": (pr.stderr or "")[-1200:],
        }
        custom_json_p.write_text(json.dumps(res_doc, indent=2) + "\n", encoding="utf-8")
        _write_meta({"rc": int(pr.returncode), "ok": bool(ok_flag), "elapsed_s": round(elapsed, 2)})
        with zipfile.ZipFile(zip_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(out_dir.rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(out_dir).as_posix())
        print(json.dumps(res_doc, indent=2), flush=True)
        exit_code = 0 if ok_flag else (pr.returncode or 1)
    else:
        raise ValueError(f"Unsupported mode: {MODE}")
finally:
    shutil.rmtree(nv_dir, ignore_errors=True)

sys.exit(exit_code)
'''


def render_remote_runner_script(
    cfg: ColabEvalConfig,
    *,
    remote_cfg_path: str | None = None,
) -> str:
    """Render the self-contained remote Python runner script for `cfg`."""
    rpaths = _remote_paths_for_tag(cfg.run_tag)
    cfg_path = remote_cfg_path or rpaths["cfg"]
    return _REMOTE_RUNNER_TEMPLATE.replace("__REMOTE_CFG_PATH_JSON__", json.dumps(cfg_path))


def _render_detached_launcher(run_tag: str, runner_remote: str, log_remote: str, rc_remote: str, pid_remote: str) -> str:
    return (
        "import subprocess, sys\n"
        "from pathlib import Path\n"
        f"tag = {run_tag!r}\n"
        f"runner_p = {runner_remote!r}\n"
        f"log_p = Path({log_remote!r})\n"
        f"rc_p = Path({rc_remote!r})\n"
        f"pid_p = Path({pid_remote!r})\n"
        "for p in (rc_p, pid_p):\n"
        "    if p.exists():\n"
        "        p.unlink()\n"
        "cmd = f'{sys.executable} -u {runner_p} > {log_p} 2>&1; echo $? > {rc_p}'\n"
        "proc = subprocess.Popen(\n"
        "    ['/bin/bash', '-c', cmd],\n"
        "    stdin=subprocess.DEVNULL,\n"
        "    stdout=subprocess.DEVNULL,\n"
        "    stderr=subprocess.DEVNULL,\n"
        "    start_new_session=True,\n"
        "    close_fds=True,\n"
        ")\n"
        "pid_p.write_text(str(proc.pid), encoding='utf-8')\n"
        "print(f'LAUNCHED tag={tag} pid={proc.pid}')\n"
    )


def _render_detached_poller(run_tag: str, log_remote: str, rc_remote: str) -> str:
    return (
        "from pathlib import Path\n"
        f"tag = {run_tag!r}\n"
        f"rc_p = Path({rc_remote!r})\n"
        f"log_p = Path({log_remote!r})\n"
        "rc = rc_p.read_text(encoding='utf-8').strip() if rc_p.exists() else 'running'\n"
        "print(f'STATUS={rc}')\n"
        "if log_p.exists():\n"
        "    for ln in log_p.read_text(encoding='utf-8', errors='replace').splitlines()[-12:]:\n"
        "        print(ln)\n"
    )


def _safe_extract_zip(zip_path: Path, dst_dir: Path) -> list[str]:
    """Extract a receipt archive safely, rejecting any path traversal entries."""
    extracted: list[str] = []
    dst_root = dst_dir.resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            target = (dst_dir / info.filename).resolve()
            if dst_root not in target.parents and target != dst_root:
                raise ValueError(f"Unsafe zip member path: {info.filename!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)
            extracted.append(str(target))
    return extracted


def run_colab_eval(cfg: ColabEvalConfig) -> dict[str, Any]:
    """Execute one isolated Colab evaluation job end-to-end and collect all receipts before return.

    Enforces:
      - Keep-VM policy (`keep_vm=True` default: never stops/deletes the session VM).
      - Fresh isolated `/tmp/ar_eval_<run_tag>` and `/content/ar_eval_out/<run_tag>` per job.
      - ZERO `--env` flags to `colab-workflow`.
      - Complete receipt download BEFORE returning control.
      - Fail-closed verdict (`ok` is True ONLY when `rc == 0` AND receipt exists & passes).
    """
    if cfg.mode == "custom":
        if cfg.custom_script_path is None or not cfg.custom_script_path.is_file():
            raise FileNotFoundError(f"Custom Colab script not found: {cfg.custom_script_path}")

    cfg.local_out_dir.mkdir(parents=True, exist_ok=True)
    rpaths = _remote_paths_for_tag(cfg.run_tag)
    runner_script = render_remote_runner_script(cfg, remote_cfg_path=rpaths["cfg"])
    script_sha256 = record_script_sha256(runner_script)
    custom_script_sha256 = sha256_file(cfg.custom_script_path) if cfg.custom_script_path else ""

    def _base_receipt(
        *,
        status: str,
        ok: bool,
        rc: int,
        base_sha: str,
        head_sha: str,
        bundle_sha256: str,
        receipts: dict[str, str],
        payload: dict[str, Any],
        detail: str = "",
        host: str = "",
        collected_before_return: bool = False,
    ) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "status": status,
            "ok": bool(ok),
            "rc": int(rc),
            "session": cfg.session,
            "keep_vm": bool(cfg.keep_vm),
            "mode": cfg.mode,
            "row_id": cfg.row_id,
            "run_tag": cfg.run_tag,
            "base_sha": base_sha,
            "head_sha": head_sha,
            "script_sha256": script_sha256,
            "custom_script_sha256": custom_script_sha256,
            "bundle_sha256": bundle_sha256,
            "host": host or str(payload.get("host") or ""),
            "work_dir_remote": rpaths["work_dir"],
            "out_dir_remote": rpaths["out_dir"],
            "collected_before_return": bool(collected_before_return),
            "receipts": receipts,
            "payload": payload,
        }
        if detail:
            doc["detail"] = detail
        meta_path = cfg.local_out_dir / f"{cfg.run_tag}_colab_receipt.json"
        meta_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        doc["colab_receipt_json"] = str(meta_path)
        return doc

    with tempfile.TemporaryDirectory(prefix="ar_colab_stage_") as td:
        td_p = Path(td)
        bnd_p = td_p / "ar_cand.bundle"
        bundle_info = build_candidate_bundle(
            cfg.halo_repo,
            cfg.base_ref,
            cfg.head_ref,
            bnd_p,
            immutable_anchor_sha=cfg.immutable_anchor_sha,
        )
        base_sha = bundle_info["base_sha"]
        head_sha = bundle_info["head_sha"]
        bundle_sha256 = bundle_info["bundle_sha256"]

        remote_cfg = build_remote_eval_config(
            cfg,
            base_sha=base_sha,
            head_sha=head_sha,
            bundle_sha256=bundle_sha256,
            runner_script_sha256=script_sha256,
            custom_script_sha256=custom_script_sha256,
        )
        cfg_p = td_p / "ar_eval_cfg.json"
        cfg_p.write_text(json.dumps(remote_cfg, indent=2) + "\n", encoding="utf-8")
        runner_p = td_p / "ar_eval_runner.py"
        runner_p.write_text(runner_script, encoding="utf-8")
        launcher_p = td_p / "launch_detached.py"
        launcher_p.write_text(
            _render_detached_launcher(
                cfg.run_tag, rpaths["runner"], rpaths["log"], rpaths["rc"], rpaths["pid"]
            ),
            encoding="utf-8",
        )
        poller_p = td_p / "poll_detached.py"
        poller_p.write_text(
            _render_detached_poller(cfg.run_tag, rpaths["log"], rpaths["rc"]),
            encoding="utf-8",
        )

        uploads: list[tuple[Path, str]] = [
            (bnd_p, rpaths["bundle"]),
            (cfg_p, rpaths["cfg"]),
            (runner_p, rpaths["runner"]),
        ]
        if cfg.mode == "custom" and cfg.custom_script_path is not None:
            uploads.append((cfg.custom_script_path, rpaths["custom_script"]))

        for src, dst in uploads:
            up = run_colab_cmd(
                "native",
                "upload",
                "-s",
                cfg.session,
                str(src),
                dst,
                colab_cli=cfg.colab_cli,
                timeout=cfg.cmd_timeout_s,
                max_retries=cfg.serial_lock_retries,
                retry_sleep_s=cfg.serial_lock_sleep_s,
            )
            if up.returncode != 0:
                return _base_receipt(
                    status="UPLOAD_FAILED",
                    ok=False,
                    rc=up.returncode,
                    base_sha=base_sha,
                    head_sha=head_sha,
                    bundle_sha256=bundle_sha256,
                    receipts={},
                    payload={},
                    detail=f"upload {src.name} -> {dst} failed: {(up.stderr or up.stdout)[-400:]}",
                )

        launch = run_colab_cmd(
            "native",
            "exec",
            "-s",
            cfg.session,
            "-f",
            str(launcher_p),
            "--timeout",
            "30",
            colab_cli=cfg.colab_cli,
            timeout=cfg.cmd_timeout_s,
            max_retries=cfg.serial_lock_retries,
            retry_sleep_s=cfg.serial_lock_sleep_s,
        )
        if launch.returncode != 0:
            return _base_receipt(
                status="LAUNCH_FAILED",
                ok=False,
                rc=launch.returncode,
                base_sha=base_sha,
                head_sha=head_sha,
                bundle_sha256=bundle_sha256,
                receipts={},
                payload={},
                detail=f"detached launch failed: {(launch.stderr or launch.stdout)[-400:]}",
            )

        poll_s = 12.0 if cfg.poll_interval_s is None else float(cfg.poll_interval_s)
        deadline = time.monotonic() + (300.0 if cfg.timeout_s is None else float(cfg.timeout_s))
        final_rc: int | None = None
        last_out = ""
        while True:
            if poll_s > 0:
                time.sleep(min(poll_s, max(0.0, deadline - time.monotonic())))
            pr = run_colab_cmd(
                "native",
                "exec",
                "-s",
                cfg.session,
                "-f",
                str(poller_p),
                "--timeout",
                "30",
                colab_cli=cfg.colab_cli,
                timeout=cfg.cmd_timeout_s,
                max_retries=cfg.serial_lock_retries,
                retry_sleep_s=cfg.serial_lock_sleep_s,
            )
            if pr.returncode == 0:
                last_out = pr.stdout or ""
                first = (last_out.splitlines() or [""])[0].strip()
                if first.startswith("STATUS=") and first != "STATUS=running":
                    raw_rc = first.split("=", 1)[1].strip()
                    try:
                        final_rc = int(raw_rc)
                    except ValueError:
                        final_rc = 1
                    break
            if time.monotonic() >= deadline:
                break

        # Collect receipts completely BEFORE returning control.
        receipts: dict[str, str] = {}
        local_log = cfg.local_out_dir / f"{cfg.run_tag}_remote.log"
        dl_log = run_colab_cmd(
            "native",
            "download",
            "-s",
            cfg.session,
            rpaths["log"],
            str(local_log),
            colab_cli=cfg.colab_cli,
            timeout=cfg.cmd_timeout_s,
            max_retries=cfg.serial_lock_retries,
            retry_sleep_s=cfg.serial_lock_sleep_s,
        )
        if dl_log.returncode == 0 and local_log.is_file():
            receipts["remote_log"] = str(local_log)

        if final_rc is None:
            return _base_receipt(
                status="TIMEOUT",
                ok=False,
                rc=124,
                base_sha=base_sha,
                head_sha=head_sha,
                bundle_sha256=bundle_sha256,
                receipts=receipts,
                payload={},
                detail=f"Timed out waiting for Colab eval ({cfg.timeout_s}s): {last_out[-400:]}",
                collected_before_return=True,
            )

        local_meta_dl = cfg.local_out_dir / f"{cfg.run_tag}_remote_meta.json"
        dl_meta = run_colab_cmd(
            "native",
            "download",
            "-s",
            cfg.session,
            f"{rpaths['out_dir']}/colab_receipt_meta.json",
            str(local_meta_dl),
            colab_cli=cfg.colab_cli,
            timeout=cfg.cmd_timeout_s,
            max_retries=cfg.serial_lock_retries,
            retry_sleep_s=cfg.serial_lock_sleep_s,
        )
        remote_meta: dict[str, Any] = {}
        if dl_meta.returncode == 0 and local_meta_dl.is_file():
            receipts["remote_meta_json"] = str(local_meta_dl)
            try:
                remote_meta = json.loads(local_meta_dl.read_text(encoding="utf-8"))
            except Exception:
                remote_meta = {}

        remote_host = str(remote_meta.get("host") or "")
        payload: dict[str, Any] = {}

        if cfg.mode == "t0":
            local_res = cfg.local_out_dir / f"{cfg.run_tag}_t0_result.json"
            run_colab_cmd(
                "native",
                "download",
                "-s",
                cfg.session,
                f"{rpaths['out_dir']}/t0_result.json",
                str(local_res),
                colab_cli=cfg.colab_cli,
                timeout=cfg.cmd_timeout_s,
                max_retries=cfg.serial_lock_retries,
                retry_sleep_s=cfg.serial_lock_sleep_s,
            )
            if local_res.is_file():
                receipts["t0_result_json"] = str(local_res)
                try:
                    payload = json.loads(local_res.read_text(encoding="utf-8"))
                except Exception as exc:
                    return _base_receipt(
                        status="RECEIPT_PARSE_ERROR",
                        ok=False,
                        rc=final_rc or 1,
                        base_sha=base_sha,
                        head_sha=head_sha,
                        bundle_sha256=bundle_sha256,
                        receipts=receipts,
                        payload={},
                        host=remote_host,
                        detail=f"Failed parsing t0_result.json: {exc}",
                        collected_before_return=True,
                    )
                payload.setdefault("script_sha256", script_sha256)
                payload.setdefault("bundle_sha256", bundle_sha256)
                local_res.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            else:
                return _base_receipt(
                    status="RECEIPT_MISSING",
                    ok=False,
                    rc=final_rc or 1,
                    base_sha=base_sha,
                    head_sha=head_sha,
                    bundle_sha256=bundle_sha256,
                    receipts=receipts,
                    payload={},
                    host=remote_host,
                    detail=f"Missing t0_result.json after remote rc={final_rc}",
                    collected_before_return=True,
                )

            t0_ok = (
                final_rc == 0
                and payload.get("ok") is True
                and payload.get("parity_ok") is True
                and payload.get("pytest_rc", 0) == 0
            )
            return _base_receipt(
                status="OK" if t0_ok else "FAILED",
                ok=t0_ok,
                rc=final_rc,
                base_sha=base_sha,
                head_sha=head_sha,
                bundle_sha256=bundle_sha256,
                receipts=receipts,
                payload=payload,
                host=remote_host or str(payload.get("host") or ""),
                collected_before_return=True,
            )

        if cfg.mode == "ab":
            local_zip = cfg.local_out_dir / f"{cfg.run_tag}_ab_receipts.zip"
            local_rep = cfg.local_out_dir / f"{cfg.run_tag}_report.txt"
            local_json = cfg.local_out_dir / f"{cfg.run_tag}_result.json"
            for remote_src, local_dst, key in (
                (rpaths["zip"], local_zip, "receipts_zip"),
                (f"{rpaths['out_dir']}/report.txt", local_rep, "report_txt"),
                (f"{rpaths['out_dir']}/result.json", local_json, "result_json"),
            ):
                dl = run_colab_cmd(
                    "native",
                    "download",
                    "-s",
                    cfg.session,
                    remote_src,
                    str(local_dst),
                    colab_cli=cfg.colab_cli,
                    timeout=cfg.cmd_timeout_s,
                    max_retries=cfg.serial_lock_retries,
                    retry_sleep_s=cfg.serial_lock_sleep_s,
                )
                if dl.returncode == 0 and local_dst.is_file():
                    receipts[key] = str(local_dst)

            if local_zip.is_file():
                extracted_dir = cfg.local_out_dir / f"{cfg.run_tag}_ab_extracted"
                try:
                    _safe_extract_zip(local_zip, extracted_dir)
                    receipts["extracted_dir"] = str(extracted_dir)
                    if not local_json.is_file() and (extracted_dir / "result.json").is_file():
                        shutil.copy2(extracted_dir / "result.json", local_json)
                        receipts["result_json"] = str(local_json)
                except Exception:
                    pass

            if not local_json.is_file():
                return _base_receipt(
                    status="RECEIPT_MISSING",
                    ok=False,
                    rc=final_rc or 1,
                    base_sha=base_sha,
                    head_sha=head_sha,
                    bundle_sha256=bundle_sha256,
                    receipts=receipts,
                    payload={},
                    host=remote_host,
                    detail=f"Missing result.json after AB run rc={final_rc}",
                    collected_before_return=True,
                )
            try:
                payload = json.loads(local_json.read_text(encoding="utf-8"))
            except Exception as exc:
                return _base_receipt(
                    status="RECEIPT_PARSE_ERROR",
                    ok=False,
                    rc=final_rc or 1,
                    base_sha=base_sha,
                    head_sha=head_sha,
                    bundle_sha256=bundle_sha256,
                    receipts=receipts,
                    payload={},
                    host=remote_host,
                    detail=f"Failed parsing result.json: {exc}",
                    collected_before_return=True,
                )

            verdict_pass = isinstance(payload.get("verdict"), dict) and payload["verdict"].get("pass") is True
            ab_ok = (final_rc == 0) and verdict_pass
            return _base_receipt(
                status="OK" if ab_ok else "FAILED",
                ok=ab_ok,
                rc=final_rc,
                base_sha=base_sha,
                head_sha=head_sha,
                bundle_sha256=bundle_sha256,
                receipts=receipts,
                payload=payload,
                host=remote_host,
                collected_before_return=True,
            )

        # mode == "custom"
        local_custom = cfg.local_out_dir / f"{cfg.run_tag}_custom_result.json"
        local_rep = cfg.local_out_dir / f"{cfg.run_tag}_report.txt"
        local_zip = cfg.local_out_dir / f"{cfg.run_tag}_ab_receipts.zip"
        for remote_src, local_dst, key in (
            (f"{rpaths['out_dir']}/custom_result.json", local_custom, "custom_result_json"),
            (f"{rpaths['out_dir']}/report.txt", local_rep, "report_txt"),
            (rpaths["zip"], local_zip, "receipts_zip"),
        ):
            dl = run_colab_cmd(
                "native",
                "download",
                "-s",
                cfg.session,
                remote_src,
                str(local_dst),
                colab_cli=cfg.colab_cli,
                timeout=cfg.cmd_timeout_s,
                max_retries=cfg.serial_lock_retries,
                retry_sleep_s=cfg.serial_lock_sleep_s,
            )
            if dl.returncode == 0 and local_dst.is_file():
                receipts[key] = str(local_dst)

        if not local_custom.is_file():
            return _base_receipt(
                status="RECEIPT_MISSING",
                ok=False,
                rc=final_rc or 1,
                base_sha=base_sha,
                head_sha=head_sha,
                bundle_sha256=bundle_sha256,
                receipts=receipts,
                payload={},
                host=remote_host,
                detail=f"Missing custom_result.json after custom run rc={final_rc}",
                collected_before_return=True,
            )
        try:
            payload = json.loads(local_custom.read_text(encoding="utf-8"))
        except Exception as exc:
            return _base_receipt(
                status="RECEIPT_PARSE_ERROR",
                ok=False,
                rc=final_rc or 1,
                base_sha=base_sha,
                head_sha=head_sha,
                bundle_sha256=bundle_sha256,
                receipts=receipts,
                payload={},
                host=remote_host,
                detail=f"Failed parsing custom_result.json: {exc}",
                collected_before_return=True,
            )
        payload.setdefault("script_sha256", script_sha256)
        payload.setdefault("custom_script_sha256", custom_script_sha256)
        payload.setdefault("bundle_sha256", bundle_sha256)
        local_custom.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        custom_ok = (
            final_rc == 0
            and payload.get("ok") is True
            and (payload.get("parity_ok") is True if "parity_ok" in payload else True)
        )
        return _base_receipt(
            status="OK" if custom_ok else "FAILED",
            ok=custom_ok,
            rc=final_rc,
            base_sha=base_sha,
            head_sha=head_sha,
            bundle_sha256=bundle_sha256,
            receipts=receipts,
            payload=payload,
            host=remote_host or str(payload.get("host") or ""),
            collected_before_return=True,
        )
