"""Three-tier validation funnel (T0 / T1 / T2), genuine result-gated promotion,
atomic remote GPU & CPU locks, and strict Environment Parity Guard (v3.2).

Official loss/equivalence verdicts come directly from Halo's `compare.py` (`MIN_REPEATS = 3`).
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
import shlex
import statistics as st
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Any

_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_SSH_HOST_PORT_RE = re.compile(r"\b(host\s+)([^\s:,;]+)(\s+port\s+)(\d+)\b", re.IGNORECASE)
_SSH_PORT_RE = re.compile(r"\b(port\s+)(\d{2,5})\b", re.IGNORECASE)
_SSH_FLAG_PORT_RE = re.compile(r"(-[pP]\s+)(\d{2,5})\b")
_SSH_KEY_PATH_RE = re.compile(r"(?:[A-Za-z]:)?(?:/[^\s'\":,;]+)*/\.ssh/[^\s'\":,;]+|\bid_(?:ed25519|rsa|ecdsa|dsa)[^\s'\":,;]*")
_USER_AT_HOST_RE = re.compile(
    r"(?<![/\w.])([A-Za-z_][A-Za-z0-9._-]{0,31})@((?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,})(?![\w./-])"
)
_SSH_CMD_USER_HOST_RE = re.compile(
    r"(\b(?:ssh|scp)\b[^\n;]*?\s)([A-Za-z_][A-Za-z0-9._-]{0,31})@([A-Za-z0-9._-]+)"
)


def redact_network_details(text: str) -> str:
    """Strip IPv4 addresses, SSH host/port details, and SSH key paths so they never leak into DBs or reports."""
    if not text:
        return ""
    s = str(text)
    s = _SSH_HOST_PORT_RE.sub(r"\1<REDACTED_HOST>\3<REDACTED_PORT>", s)
    s = _IPV4_RE.sub("<REDACTED_IP>", s)
    s = _SSH_PORT_RE.sub(r"\1<REDACTED_PORT>", s)
    s = _SSH_FLAG_PORT_RE.sub(r"\1<REDACTED_PORT>", s)
    s = _SSH_KEY_PATH_RE.sub("<REDACTED_SSH_KEY>", s)
    s = _SSH_CMD_USER_HOST_RE.sub(r"\1\2@<REDACTED_HOST>", s)
    s = _USER_AT_HOST_RE.sub(
        lambda m: m.group(0) if m.group(2) in ("local", "example.com") else f"{m.group(1)}@<REDACTED_HOST>",
        s,
    )
    return s


def redact_obj(obj: Any) -> Any:
    """Recursively redact network IPs/ports/SSH key paths from strings inside dicts/lists."""
    if isinstance(obj, str):
        return redact_network_details(obj)
    if isinstance(obj, list):
        return [redact_obj(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(redact_obj(x) for x in obj)
    if isinstance(obj, dict):
        return {k: redact_obj(v) for k, v in obj.items()}
    return obj

# --- Reused from private/autoresearch/core/stats.py ---
T_CRIT = {
    1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45,
    7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 11: 2.20, 15: 2.13, 20: 2.09, 30: 2.04,
}


def t_crit(df: int) -> float:
    if df in T_CRIT:
        return T_CRIT[df]
    ks = [k for k in T_CRIT if k <= df]
    return T_CRIT[max(ks)] if ks else 12.71


def _t_stat(m: float, se: float) -> float:
    if se is None or se != se:
        return float("nan")
    if se > 0:
        return m / se
    return 0.0 if m == 0 else (float("inf") if m > 0 else float("-inf"))


def paired_stats(base_vals: list[float], cand_vals: list[float], lower_is_better: bool = True) -> dict[str, Any]:
    k = min(len(base_vals), len(cand_vals))
    if k < 1:
        return {"k": 0, "significant": False}
    diffs = [
        (base_vals[i] - cand_vals[i]) if lower_is_better else (cand_vals[i] - base_vals[i])
        for i in range(k)
    ]
    base_med = st.median(base_vals[:k])
    cand_med = st.median(cand_vals[:k])
    pct_gain = (
        ((base_med - cand_med) / base_med * 100.0)
        if (lower_is_better and base_med > 0)
        else (((cand_med - base_med) / base_med * 100.0) if base_med > 0 else 0.0)
    )
    speedup = (
        (base_med / cand_med)
        if (lower_is_better and cand_med > 0)
        else ((cand_med / base_med) if base_med > 0 else 1.0)
    )
    if k == 1:
        return {
            "k": 1,
            "base_median": round(base_med, 6),
            "cand_median": round(cand_med, 6),
            "speedup": round(speedup, 4),
            "delta_pct": round(pct_gain, 3),
            "significant": False,
            "wins": 1 if diffs[0] > 0 else 0,
        }
    m = st.mean(diffs)
    sd = st.stdev(diffs)
    se = sd / (k ** 0.5) if sd > 0 else 0.0
    t = _t_stat(m, se)
    tc = t_crit(k - 1)
    s_base = sorted(base_vals[:k])
    s_cand = sorted(cand_vals[:k])
    return {
        "k": k,
        "base_median": round(base_med, 6),
        "cand_median": round(cand_med, 6),
        "base_p95": round(s_base[min(k - 1, int(0.95 * (k - 1)))], 6),
        "cand_p95": round(s_cand[min(k - 1, int(0.95 * (k - 1)))], 6),
        "speedup": round(speedup, 4),
        "delta_pct": round(pct_gain, 3),
        "mean_diff": round(m, 6),
        "sd_diff": round(sd, 6),
        "t_stat": "inf" if t == float("inf") else ("-inf" if t == float("-inf") else round(t, 4)),
        "t_crit": tc,
        "significant": bool(t == t and abs(t) > tc and m > 0),
        "wins": sum(1 for x in diffs if x > 0),
    }


def _resolve_ssh_key(pod: dict[str, Any]) -> str:
    return str(Path(str(pod.get("ssh_key") or "")).expanduser())


def ssh_cmd(pod: dict[str, Any], remote_cmd: str, timeout: int = 180) -> subprocess.CompletedProcess[str]:
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=15",
        "-i", _resolve_ssh_key(pod),
        "-p", str(pod["port"]),
        f"{pod['user']}@{pod['host']}",
        remote_cmd,
    ]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def scp_to_pod(pod: dict[str, Any], local_path: Path, remote_path: str, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    cmd = [
        "scp",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=15",
        "-i", _resolve_ssh_key(pod),
        "-P", str(pod["port"]),
        str(local_path),
        f"{pod['user']}@{pod['host']}:{remote_path}",
    ]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def ensure_remote_worktree(pod: dict[str, Any], commit_sha: str) -> tuple[bool, str]:
    """Self-contained remote worktree sync on pod /tmp (fixes audit #13!)."""
    wt = f"{pod['remote_scratch']}/wt_{commit_sha[:8]}"
    bundle = pod.get("remote_bundle", "")
    fetch_clause = (
        f"if [ -f {shlex.quote(bundle)} ]; then git -C {shlex.quote(wt)} fetch --quiet {shlex.quote(bundle)} 'refs/heads/*:refs/remotes/bundle/*'; fi && "
        if bundle else ""
    )
    cmd = (
        f"mkdir -p {shlex.quote(pod['remote_scratch'])} && "
        f"if [ ! -d {shlex.quote(wt)}/.git ]; then "
        f"  git clone --quiet --no-checkout {shlex.quote(pod['remote_repo'])} {shlex.quote(wt)} && "
        f"  {fetch_clause}"
        f"  git -C {shlex.quote(wt)} checkout --quiet {shlex.quote(commit_sha)}; "
        f"else "
        f"  git -C {shlex.quote(wt)} checkout --quiet {shlex.quote(commit_sha)}; "
        f"fi && git -C {shlex.quote(wt)} rev-parse --short=12 HEAD"
    )
    res = ssh_cmd(pod, cmd, timeout=120)
    return res.returncode == 0, (
        res.stdout.strip() if res.returncode == 0 else redact_network_details(res.stderr.strip()[:400])
    )


def check_remote_env_and_gpu_safety(
    pod_alias: str,
    pod: dict[str, Any],
    expected_env: dict[str, Any],
) -> dict[str, Any]:
    req_exts = list((expected_env.get("extensions") or {}).keys())
    probe = f"""
python3 -c '
import json, subprocess
out = {{"hostname": subprocess.check_output(["hostname"], text=True).strip()}}
smi = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu,driver_version,compute_cap", "--format=csv,noheader,nounits"],
    text=True,
).strip().splitlines()[0]
parts = [p.strip() for p in smi.split(",")]
out["gpu_name"] = parts[0]
out["memory_total_mib"] = int(float(parts[1]))
out["memory_used_mib"] = int(float(parts[2]))
out["utilization_gpu_pct"] = int(float(parts[3]))
out["driver_version"] = parts[4]
out["compute_cap"] = parts[5]
apps = subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
    text=True,
).strip()
out["gpu_compute_apps"] = [a for a in apps.splitlines() if a.strip()]
ps = subprocess.check_output(["ps", "-ef"], text=True)
active_bench = [
    ln.strip() for ln in ps.splitlines()
    if any(k in ln for k in ("compare.py", "run_halo079", "recording.py", "torchrun"))
    and "grep" not in ln and "python3 -c" not in ln
]
out["active_benchmark_procs"] = active_bench
out["gpu_idle_safe"] = (
    len(out["gpu_compute_apps"]) == 0
    and len(active_bench) == 0
    and out["memory_used_mib"] < 500
    and out["utilization_gpu_pct"] < 5
)
print(json.dumps(out))
' && {pod["python"]} -c '
import hashlib, importlib.metadata, json, torch, triton
exts = {{}}
for pkg in {json.dumps(req_exts)}:
    try:
        m = __import__(pkg)
        ver = getattr(m, "__version__", None)
        if not ver:
            try:
                ver = importlib.metadata.version(pkg.replace("_", "-"))
            except Exception:
                ver = "installed"
        exts[pkg] = str(ver)
    except Exception as e:
        exts[pkg] = f"MISSING:{{e}}"
payload = {{
    "torch": torch.__version__,
    "cuda": str(torch.version.cuda),
    "triton": triton.__version__,
    "extensions": exts,
}}
payload["env_digest"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
print(json.dumps(payload))
'
"""
    res = ssh_cmd(pod, probe, timeout=180)
    if res.returncode != 0:
        return {
            "ok": False,
            "pod_alias": pod_alias,
            "error": redact_network_details(res.stderr.strip()[:400]),
            "gpu_idle_safe": False,
        }
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip().startswith("{")]
    info: dict[str, Any] = {"ok": True, "pod_alias": pod_alias}
    for ln in lines:
        info.update(json.loads(ln))

    mismatches: list[str] = []
    if info.get("compute_cap") != expected_env.get("compute_cap"):
        mismatches.append(f"compute_cap={info.get('compute_cap')} != {expected_env.get('compute_cap')}")
    for key in ("torch", "cuda", "triton"):
        exp_v = expected_env.get(key)
        if exp_v and info.get(key) != exp_v:
            mismatches.append(f"{key}={info.get(key)} != {exp_v}")
    got_exts = info.get("extensions") or {}
    for pkg, exp_v in (expected_env.get("extensions") or {}).items():
        got_v = str(got_exts.get(pkg, "MISSING"))
        if got_v.startswith("MISSING"):
            mismatches.append(f"ext:{pkg}={got_v}")
        elif exp_v != "any_present" and got_v != exp_v:
            mismatches.append(f"ext:{pkg}={got_v} != {exp_v}")

    info["expected_image"] = expected_env.get("image", "")
    info["parity_mismatches"] = mismatches
    info["env_parity_ok"] = len(mismatches) == 0
    return info


def scp_from_pod(pod: dict[str, Any], remote_path: str, local_path: Path, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "scp",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=15",
        "-i", _resolve_ssh_key(pod),
        "-P", str(pod["port"]),
        f"{pod['user']}@{pod['host']}:{remote_path}",
        str(local_path),
    ]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def select_available_pod(
    cfg: dict[str, Any],
    requested_pod: str | None = None,
    *,
    target_cfg: dict[str, Any] | None = None,
    target: str | None = None,
    wait_lock_s: int = 0,
    poll_interval_s: int = 20,
) -> tuple[str | None, dict[str, Any] | None, list[dict[str, Any]]]:
    """Pick requested pod or probe configured pods in priority order for a reachable, lock-free, idle GPU.

    Uses explicit `target_cfg.get("default_pod", "pod_b")` instead of hardcoding any single target.
    When `wait_lock_s > 0` and at least one pod is reachable-but-BUSY, waits in `poll_interval_s` increments
    up to `wait_lock_s` so unattended overnight loops cleanly wait for active benchmarks to finish.
    """
    pods = cfg.get("pods") or {}
    if requested_pod and requested_pod != "auto":
        order = [requested_pod]
    else:
        tcfg = target_cfg if target_cfg is not None else (cfg.get("targets") or {}).get(target or "gpu_inkling_sft", {})
        default_p = str(tcfg.get("default_pod") or "pod_b")
        order = ([default_p] if default_p in pods else []) + [k for k in pods if k != default_p]

    deadline = time.monotonic() + max(0, int(wait_lock_s))
    last_probes: list[dict[str, Any]] = []
    while True:
        probes: list[dict[str, Any]] = []
        saw_busy_reachable = False
        for alias in order:
            pod = pods.get(alias)
            if not pod:
                continue
            try:
                res = subprocess.run(
                    [
                        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6",
                        "-i", _resolve_ssh_key(pod), "-p", str(pod["port"]),
                        f"{pod['user']}@{pod['host']}",
                        (
                            "exec 8>/tmp/halo_gpu.lock; flock -n 8 || { echo LOCK_BUSY_HALO_GPU; exit 75; }; "
                            "exec 9>/tmp/halo_autoresearch_gpu0.lock; flock -n 9 || { echo LOCK_BUSY_AR_GPU; exit 75; }; "
                            "nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits"
                        ),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=12,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                probes.append({"pod": alias, "status": "UNREACHABLE_TIMEOUT"})
                continue
            if res.returncode != 0:
                is_busy = res.returncode == 75
                if is_busy:
                    saw_busy_reachable = True
                probes.append(
                    {
                        "pod": alias,
                        "status": "BUSY" if is_busy else "UNREACHABLE",
                        "detail": redact_network_details((res.stdout + res.stderr).strip())[:160],
                    }
                )
                continue
            try:
                mem_mib, util_pct = [int(float(x.strip())) for x in res.stdout.strip().splitlines()[0].split(",")]
            except Exception:
                probes.append(
                    {
                        "pod": alias,
                        "status": "PARSE_ERR",
                        "detail": redact_network_details(res.stdout.strip())[:120],
                    }
                )
                continue
            if mem_mib >= 500 or util_pct >= 5:
                saw_busy_reachable = True
                probes.append({"pod": alias, "status": "GPU_BUSY", "mem_mib": mem_mib, "util_pct": util_pct})
                continue
            probes.append({"pod": alias, "status": "IDLE_READY", "mem_mib": mem_mib, "util_pct": util_pct})
            return alias, pod, probes
        last_probes = probes
        if not saw_busy_reachable or time.monotonic() >= deadline:
            return None, None, last_probes
        sleep_s = min(poll_interval_s, max(1.0, deadline - time.monotonic()))
        time.sleep(sleep_s)


def run_remote_gpu_atomic(
    pod_alias: str,
    pod: dict[str, Any],
    inner_cmd: str,
    *,
    timeout_s: int = 240,
    lock_file: str = "/tmp/halo_autoresearch_gpu0.lock",
    wait_lock_s: int = 0,
) -> dict[str, Any]:
    """Atomic DUAL-LOCK (/tmp/halo_gpu.lock + AR lock) + 4-way GPU idle guard + orphan-killing timeout."""
    flock_flag = f"-w {int(wait_lock_s)}" if wait_lock_s > 0 else "-n"
    guard_script = f"""
exec 8>/tmp/halo_gpu.lock
if ! flock {flock_flag} 8; then
  echo "REMOTE_LOCK_BUSY:/tmp/halo_gpu.lock"
  exit 75
fi
exec 9>{lock_file}
if ! flock {flock_flag} 9; then
  echo "REMOTE_LOCK_BUSY:{lock_file}"
  exit 75
fi
python3 -c '
import subprocess, sys
smi = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True
).strip().splitlines()[0]
mem_mib, util_pct = [int(float(x.strip())) for x in smi.split(",")]
apps = [a for a in subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
).splitlines() if a.strip()]
ps = subprocess.check_output(["ps", "-ef"], text=True)
benches = [ln for ln in ps.splitlines() if any(k in ln for k in ("compare.py", "run_halo079", "recording.py", "torchrun")) and "grep" not in ln and "python3 -c" not in ln]
if apps or benches or mem_mib >= 500 or util_pct >= 5:
    print(f"REMOTE_GPU_NOT_IDLE mem_mib={{mem_mib}} util_pct={{util_pct}} apps={{len(apps)}} benches={{len(benches)}}")
    sys.exit(76)
'
rc=$?
if [ $rc -ne 0 ]; then
  exit $rc
fi
timeout --kill-after=10 {int(timeout_s)} bash -lc {shlex.quote(inner_cmd)}
"""
    try:
        res = ssh_cmd(pod, guard_script, timeout=int(timeout_s) + max(0, int(wait_lock_s)) + 60)
    except subprocess.TimeoutExpired as exc:
        return {
            "status": "TIMEOUT",
            "pod_alias": pod_alias,
            "reason": f"ssh_timeout_after_{int(timeout_s) + max(0, int(wait_lock_s)) + 60}s",
            "stdout": (exc.stdout or "") if isinstance(exc.stdout, str) else "",
            "stderr": (exc.stderr or "") if isinstance(exc.stderr, str) else "",
        }
    if res.returncode in (75, 76):
        return {
            "status": "DEFERRED_BUSY",
            "pod_alias": pod_alias,
            "reason": redact_network_details((res.stdout + res.stderr).strip())[:300],
        }
    return {
        "status": "OK" if res.returncode == 0 else "ERROR",
        "pod_alias": pod_alias,
        "returncode": res.returncode,
        "stdout": res.stdout,
        "stderr": redact_network_details(res.stderr),
    }


def run_remote_cpu_guarded(
    pod_alias: str,
    pod: dict[str, Any],
    inner_cmd: str,
    *,
    timeout_s: int = 120,
) -> dict[str, Any]:
    """Runs CPU benchmarks under remote cpu lock + GPU-idle check so CPU runs NEVER perturb 1024x1 GPU timings."""
    return run_remote_gpu_atomic(
        pod_alias, pod, inner_cmd, timeout_s=timeout_s, lock_file="/tmp/halo_autoresearch_cpu.lock"
    )


def audit_unexpected_backend_fallbacks(
    run_out_dir: Path,
    patterns: list[str] | None = None,
) -> dict[str, Any]:
    pats = patterns or ["falling back to its reference PyTorch"]
    base_logs = sorted(run_out_dir.glob("*/base-*/launch.log"))
    head_logs = sorted(run_out_dir.glob("*/head-*/launch.log"))
    hits: list[dict[str, str]] = []
    for lp in base_logs + head_logs:
        txt = lp.read_text(encoding="utf-8", errors="replace")
        for pat in pats:
            if pat in txt:
                hits.append({"log": str(lp), "pattern": pat})
    return {
        "base_logs_checked": len(base_logs),
        "head_logs_checked": len(head_logs),
        "unexpected_fallback_hits": hits,
        "backend_parity_ok": len(base_logs) > 0 and len(head_logs) > 0 and len(hits) == 0,
    }


def check_multi_gpu_eligibility(
    tcfg: dict[str, Any],
    pod_cfg: dict[str, Any],
    *,
    tier: str = "T1",
) -> tuple[bool, str]:
    """Honest multi-GPU gating for compare.py (T1/T2) while allowing single-GPU T0 kernel proxies.

    If `tcfg.get("nproc", 1) > pod_cfg.get("num_gpus", 1)`:
      - For T1/T2: returns `(False, "BLOCKED_REQUIRES_MULTI_GPU: row needs N GPUs, pod has M")`.
      - For T0: allows single-GPU kernel/layer parity + paired microbenchmarks when
        `t0_single_gpu_proxy_supported` is true (default True).
    """
    need_gpus = int(tcfg["nproc"]) if tcfg.get("nproc") is not None else 1
    have_gpus = int(pod_cfg["num_gpus"]) if pod_cfg.get("num_gpus") is not None else 1
    if tier.upper() == "T0" and bool(tcfg.get("t0_single_gpu_proxy_supported", True)):
        return (
            True,
            (
                f"T0_SINGLE_GPU_PROXY_ALLOWED: row needs {need_gpus} GPU(s) for compare.py, "
                f"single-GPU T0 kernel/layer parity + paired microbenchmarks supported on {have_gpus} GPU(s)"
            ),
        )
    if need_gpus > have_gpus:
        return (
            False,
            f"BLOCKED_REQUIRES_MULTI_GPU: row needs {need_gpus} GPUs, pod has {have_gpus}",
        )
    return True, f"ELIGIBLE: row needs {need_gpus} GPU(s), pod has {have_gpus} GPU(s)"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_podq_inputs(job_id: str, timeout_min: int, bundle_sha256: str) -> tuple[str, int, str]:
    safe_id = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(job_id or "")).strip("_")
    if not safe_id:
        raise ValueError("podq job_id must be non-empty")
    t_min = int(timeout_min)
    if t_min <= 0 or t_min >= 60:
        raise ValueError(f"podq timeout_min must satisfy 1 <= timeout_min < 60, got {t_min}")
    sha = str(bundle_sha256 or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise ValueError(f"podq requires a pinned 64-hex SHA-256 bundle digest, got {bundle_sha256!r}")
    return safe_id, t_min, sha


def generate_podq_ab_job(
    *,
    job_id: str,
    target_cfg: dict[str, Any],
    tier: str,
    base_sha: str,
    head_sha: str,
    remote_bundle_path: str,
    bundle_sha256: str,
    pod_spec: str = "any",
    timeout_min: int = 45,
    python_bin: str = "/opt/halo/venv/bin/python",
    remote_repo: str = "/workspace/halo-repo",
    anchor_bundle_path: str = "",
    anchor_bundle_sha256: str = "",
    scratch_root: str = "/tmp/halo_podq",
    shared_data_root: str = "/workspace/ref_data/ref_root/data",
    out_job_path: Path | None = None,
) -> dict[str, Any]:
    """Emit a compliant `/workspace/podq/queue/*.job` A/B compare script.

    Guarantees:
      - Zero inner locking commands (podq owns GPU scheduling).
      - Own isolated `W`, `REF_ROOT`, and `OUT_DIR` per job.
      - `# pod: <pod_spec>` and `# timeout_min: <t>` with `t < 60`.
      - Pinned SHA-256 bundle verification and pinned git commit SHA verification.
    """
    safe_id, t_min, sha = _validate_podq_inputs(job_id, timeout_min, bundle_sha256)
    if tier not in ("T1", "T2"):
        raise ValueError(f"generate_podq_ab_job requires tier T1 or T2, got {tier!r}")

    job_root = f"{scratch_root.rstrip('/')}/{safe_id}"
    w_dir = f"{job_root}/wt"
    ref_root = f"{job_root}/ref_root"
    out_dir = f"{job_root}/out"

    plan = build_official_compare_command(
        target_cfg,
        tier,
        base_sha,
        out_dir,
        python_bin=python_bin,
        ref_root=ref_root,
    )
    cmp_cmd = " ".join(shlex.quote(tok) for tok in plan["cmd"])

    anchor_block = ""
    if anchor_bundle_path:
        anchor_check = ""
        if anchor_bundle_sha256:
            a_sha = anchor_bundle_sha256.strip().lower()
            if not re.fullmatch(r"[0-9a-f]{64}", a_sha):
                raise ValueError(f"Invalid anchor_bundle_sha256: {anchor_bundle_sha256!r}")
            anchor_check = (
                f'ACTUAL_ANCHOR_SHA256="$(sha256sum "{anchor_bundle_path}" | awk \'{{print $1}}\')"\n'
                f'if [ "${{ACTUAL_ANCHOR_SHA256}}" != "{a_sha}" ]; then\n'
                f'  echo "ANCHOR_BUNDLE_SHA256_MISMATCH: expected={a_sha} actual=${{ACTUAL_ANCHOR_SHA256}}" >&2\n'
                f"  exit 90\n"
                f"fi\n"
            )
        anchor_block = (
            f'if [ -f {shlex.quote(anchor_bundle_path)} ]; then\n'
            f"{anchor_check}"
            f'  git -C "${{W}}" fetch --quiet {shlex.quote(anchor_bundle_path)} \'refs/heads/*:refs/remotes/anchor/*\'\n'
            f"fi\n"
        )

    script = "\n".join(
        [
            "#!/usr/bin/env bash",
            f"# pod: {pod_spec}",
            f"# timeout_min: {t_min}",
            f"# job_id: {safe_id}",
            f"# row_id: {target_cfg.get('row_id', '')}",
            f"# tier: {tier}",
            "set -euo pipefail",
            "",
            f'JOB_ROOT={shlex.quote(job_root)}',
            f'W={shlex.quote(w_dir)}',
            f'REF_ROOT={shlex.quote(ref_root)}',
            f'OUT_DIR={shlex.quote(out_dir)}',
            f'BUNDLE_PATH={shlex.quote(remote_bundle_path)}',
            f'EXPECTED_BUNDLE_SHA256={shlex.quote(sha)}',
            f'EXPECTED_HEAD_SHA={shlex.quote(head_sha)}',
            f'BASE_SHA={shlex.quote(base_sha)}',
            "",
            'ACTUAL_BUNDLE_SHA256="$(sha256sum "${BUNDLE_PATH}" | awk \'{print $1}\')"',
            'if [ "${ACTUAL_BUNDLE_SHA256}" != "${EXPECTED_BUNDLE_SHA256}" ]; then',
            '  echo "BUNDLE_SHA256_MISMATCH: expected=${EXPECTED_BUNDLE_SHA256} actual=${ACTUAL_BUNDLE_SHA256}" >&2',
            "  exit 91",
            "fi",
            "",
            'rm -rf "${JOB_ROOT}"',
            'mkdir -p "${REF_ROOT}" "${OUT_DIR}"',
            f'if [ -d {shlex.quote(shared_data_root)} ] && [ ! -e "${{REF_ROOT}}/data" ]; then',
            f'  ln -s {shlex.quote(shared_data_root)} "${{REF_ROOT}}/data"',
            "fi",
            "",
            f'git clone --quiet --no-checkout {shlex.quote(remote_repo)} "${{W}}"',
            anchor_block.rstrip(),
            'git -C "${W}" fetch --quiet "${BUNDLE_PATH}" "refs/*:refs/remotes/ar_bundle/*"',
            'git -C "${W}" checkout --quiet "${EXPECTED_HEAD_SHA}"',
            'ACTUAL_HEAD_SHA="$(git -C "${W}" rev-parse HEAD)"',
            'if [[ "${ACTUAL_HEAD_SHA}" != "${EXPECTED_HEAD_SHA}"* ]]; then',
            '  echo "HEAD_SHA_MISMATCH: expected=${EXPECTED_HEAD_SHA} actual=${ACTUAL_HEAD_SHA}" >&2',
            "  exit 92",
            "fi",
            "",
            'cd "${W}"',
            f"PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {cmp_cmd}",
            "",
        ]
    )

    if out_job_path is not None:
        out_job_path.parent.mkdir(parents=True, exist_ok=True)
        out_job_path.write_text(script, encoding="utf-8")
        out_job_path.chmod(0o755)

    return {
        "job_id": safe_id,
        "pod": pod_spec,
        "timeout_min": t_min,
        "tier": tier,
        "row_id": target_cfg.get("row_id", ""),
        "base_sha": base_sha,
        "head_sha": head_sha,
        "remote_bundle_path": remote_bundle_path,
        "bundle_sha256": sha,
        "W": w_dir,
        "REF_ROOT": ref_root,
        "OUT_DIR": out_dir,
        "compare_plan": plan,
        "job_path": str(out_job_path) if out_job_path is not None else "",
        "script": script,
    }


def generate_podq_t0_job(
    *,
    job_id: str,
    target_cfg: dict[str, Any],
    head_sha: str,
    remote_bundle_path: str,
    bundle_sha256: str,
    test_cmds: list[str] | None = None,
    remote_t0_script_path: str = "",
    t0_script_sha256: str = "",
    pod_spec: str = "any",
    timeout_min: int = 20,
    python_bin: str = "/opt/halo/venv/bin/python",
    remote_repo: str = "/workspace/halo-repo",
    anchor_bundle_path: str = "",
    anchor_bundle_sha256: str = "",
    scratch_root: str = "/tmp/halo_podq",
    out_job_path: Path | None = None,
) -> dict[str, Any]:
    """Emit a compliant `/workspace/podq/queue/*.job` single-GPU T0 test/microbench script."""
    safe_id, t_min, sha = _validate_podq_inputs(job_id, timeout_min, bundle_sha256)
    job_root = f"{scratch_root.rstrip('/')}/{safe_id}"
    w_dir = f"{job_root}/wt"
    ref_root = f"{job_root}/ref_root"
    out_dir = f"{job_root}/out"

    run_lines: list[str] = []
    for tc in (test_cmds or []):
        if tc.startswith("pytest"):
            run_lines.append(f"PYTHONPATH=. {shlex.quote(python_bin)} -m {tc}")
        elif tc.startswith("python "):
            run_lines.append(f"PYTHONPATH=. {shlex.quote(python_bin)} {tc[len('python '):]}")
        else:
            run_lines.append(f"PYTHONPATH=. {tc}")

    t0_pin_lines: list[str] = []
    if remote_t0_script_path:
        if t0_script_sha256:
            t0_sha = t0_script_sha256.strip().lower()
            if not re.fullmatch(r"[0-9a-f]{64}", t0_sha):
                raise ValueError(f"Invalid t0_script_sha256: {t0_script_sha256!r}")
            t0_pin_lines.extend(
                [
                    f'ACTUAL_T0_SHA256="$(sha256sum {shlex.quote(remote_t0_script_path)} | awk \'{{print $1}}\')"',
                    f'if [ "${{ACTUAL_T0_SHA256}}" != "{t0_sha}" ]; then',
                    f'  echo "T0_SCRIPT_SHA256_MISMATCH: expected={t0_sha} actual=${{ACTUAL_T0_SHA256}}" >&2',
                    "  exit 93",
                    "fi",
                ]
            )
        run_lines.append(
            f'PYTHONPATH=. HALO_WT="${{W}}" {shlex.quote(python_bin)} {shlex.quote(remote_t0_script_path)}'
        )
    if not run_lines:
        run_lines.append(f'PYTHONPATH=. {shlex.quote(python_bin)} -c \'import halo; print("HALO_IMPORT_OK")\'')

    anchor_lines: list[str] = []
    if anchor_bundle_path:
        anchor_lines.append(f'if [ -f {shlex.quote(anchor_bundle_path)} ]; then')
        if anchor_bundle_sha256:
            a_sha = anchor_bundle_sha256.strip().lower()
            if not re.fullmatch(r"[0-9a-f]{64}", a_sha):
                raise ValueError(f"Invalid anchor_bundle_sha256: {anchor_bundle_sha256!r}")
            anchor_lines.extend(
                [
                    f'  ACTUAL_ANCHOR_SHA256="$(sha256sum {shlex.quote(anchor_bundle_path)} | awk \'{{print $1}}\')"',
                    f'  if [ "${{ACTUAL_ANCHOR_SHA256}}" != "{a_sha}" ]; then',
                    f'    echo "ANCHOR_BUNDLE_SHA256_MISMATCH: expected={a_sha} actual=${{ACTUAL_ANCHOR_SHA256}}" >&2',
                    "    exit 90",
                    "  fi",
                ]
            )
        anchor_lines.append(
            f'  git -C "${{W}}" fetch --quiet {shlex.quote(anchor_bundle_path)} \'refs/heads/*:refs/remotes/anchor/*\''
        )
        anchor_lines.append("fi")

    script = "\n".join(
        [
            "#!/usr/bin/env bash",
            f"# pod: {pod_spec}",
            f"# timeout_min: {t_min}",
            f"# job_id: {safe_id}",
            f"# row_id: {target_cfg.get('row_id', '')}",
            "# tier: T0",
            "set -euo pipefail",
            "",
            f"JOB_ROOT={shlex.quote(job_root)}",
            f"W={shlex.quote(w_dir)}",
            f"REF_ROOT={shlex.quote(ref_root)}",
            f"OUT_DIR={shlex.quote(out_dir)}",
            f"BUNDLE_PATH={shlex.quote(remote_bundle_path)}",
            f"EXPECTED_BUNDLE_SHA256={shlex.quote(sha)}",
            f"EXPECTED_HEAD_SHA={shlex.quote(head_sha)}",
            "",
            'ACTUAL_BUNDLE_SHA256="$(sha256sum "${BUNDLE_PATH}" | awk \'{print $1}\')"',
            'if [ "${ACTUAL_BUNDLE_SHA256}" != "${EXPECTED_BUNDLE_SHA256}" ]; then',
            '  echo "BUNDLE_SHA256_MISMATCH: expected=${EXPECTED_BUNDLE_SHA256} actual=${ACTUAL_BUNDLE_SHA256}" >&2',
            "  exit 91",
            "fi",
            *t0_pin_lines,
            "",
            'rm -rf "${JOB_ROOT}"',
            'mkdir -p "${REF_ROOT}" "${OUT_DIR}"',
            f'git clone --quiet --no-checkout {shlex.quote(remote_repo)} "${{W}}"',
            *anchor_lines,
            'git -C "${W}" fetch --quiet "${BUNDLE_PATH}" "refs/*:refs/remotes/ar_bundle/*"',
            'git -C "${W}" checkout --quiet "${EXPECTED_HEAD_SHA}"',
            'ACTUAL_HEAD_SHA="$(git -C "${W}" rev-parse HEAD)"',
            'if [[ "${ACTUAL_HEAD_SHA}" != "${EXPECTED_HEAD_SHA}"* ]]; then',
            '  echo "HEAD_SHA_MISMATCH: expected=${EXPECTED_HEAD_SHA} actual=${ACTUAL_HEAD_SHA}" >&2',
            "  exit 92",
            "fi",
            "",
            'cd "${W}"',
            *run_lines,
            "",
        ]
    )

    if out_job_path is not None:
        out_job_path.parent.mkdir(parents=True, exist_ok=True)
        out_job_path.write_text(script, encoding="utf-8")
        out_job_path.chmod(0o755)

    return {
        "job_id": safe_id,
        "pod": pod_spec,
        "timeout_min": t_min,
        "tier": "T0",
        "row_id": target_cfg.get("row_id", ""),
        "head_sha": head_sha,
        "remote_bundle_path": remote_bundle_path,
        "bundle_sha256": sha,
        "W": w_dir,
        "REF_ROOT": ref_root,
        "OUT_DIR": out_dir,
        "job_path": str(out_job_path) if out_job_path is not None else "",
        "script": script,
    }


_PODQ_STATE_PRIORITY = ("HELD_BY_DIRECTOR", "RUNNING", "QUEUED", "DONE", "FAILED")
_PODQ_BUCKET_TO_STATE = {
    "held": "HELD_BY_DIRECTOR",
    "held_by_director": "HELD_BY_DIRECTOR",
    "running": "RUNNING",
    "queue": "QUEUED",
    "queued": "QUEUED",
    "done": "DONE",
    "failed": "FAILED",
}
_PODQ_PATH_RE = re.compile(r"(?:^|/)podq/(held|running|queue|done|failed)/(.+)$")
_PODQ_REL_RE = re.compile(r"^(held|running|queue|done|failed)/(.+)$")
_PODQ_TAG_RE = re.compile(r"^(HELD_BY_DIRECTOR|HELD|RUNNING|QUEUED|QUEUE|DONE|FAILED)\s*[:=]\s*(.+)$", re.IGNORECASE)


def parse_podq_probe_output(stdout: str) -> dict[str, Any]:
    """Pure-Python parser for `poll_podq_job` SSH probe output.

    Recognizes `/workspace/podq/{held,running,queue,done,failed}` paths (including nested
    subdirectories under `held/` such as `held/opt-inkling-wait/<job>`), explicit `STATE:path`
    lines, and JSON probe payloads. `HELD_BY_DIRECTOR` always takes highest precedence.
    """
    raw = (stdout or "").strip()
    if not raw:
        return {
            "state": "NOT_FOUND",
            "path": "",
            "pod": "",
            "detail": "job not found in /workspace/podq/{held,running,queue,done,failed}",
        }

    # Support JSON probe payloads cleanly if provided
    if raw.startswith("{") and raw.endswith("}"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and obj.get("state"):
                st_raw = str(obj.get("state") or "").strip().upper()
                st_norm = _PODQ_BUCKET_TO_STATE.get(st_raw.lower(), st_raw)
                return {
                    "state": st_norm,
                    "path": str(obj.get("path") or ""),
                    "pod": redact_network_details(str(obj.get("pod") or "")),
                    "detail": redact_network_details(str(obj.get("detail") or "")),
                }
        except json.JSONDecodeError:
            pass

    pod_val = ""
    extra_details: list[str] = []
    matches: dict[str, list[tuple[str, str]]] = {}

    for line in raw.splitlines():
        ln = line.strip()
        if not ln:
            continue
        if ln.upper().startswith("POD="):
            pod_val = ln.split("=", 1)[1].strip()
            continue
        if ln.upper().startswith("DETAIL="):
            extra_details.append(ln.split("=", 1)[1].strip())
            continue

        m_tag = _PODQ_TAG_RE.match(ln)
        if m_tag:
            state = _PODQ_BUCKET_TO_STATE[m_tag.group(1).lower()]
            path_val = m_tag.group(2).strip()
            m_inner = _PODQ_PATH_RE.search(path_val) or _PODQ_REL_RE.match(path_val)
            rel_tail = m_inner.group(2).strip() if m_inner else Path(path_val).name
            matches.setdefault(state, []).append((path_val, rel_tail))
            continue

        m_path = _PODQ_PATH_RE.search(ln)
        if m_path:
            state = _PODQ_BUCKET_TO_STATE[m_path.group(1).lower()]
            matches.setdefault(state, []).append((ln, m_path.group(2).strip()))
            continue

        m_rel = _PODQ_REL_RE.match(ln)
        if m_rel:
            state = _PODQ_BUCKET_TO_STATE[m_rel.group(1).lower()]
            matches.setdefault(state, []).append((ln, m_rel.group(2).strip()))
            continue

        extra_details.append(ln)

    for state in _PODQ_STATE_PRIORITY:
        if state in matches:
            matched_path, rel_tail = matches[state][0]
            if state == "HELD_BY_DIRECTOR":
                parts = [p for p in rel_tail.split("/") if p]
                held_subdir = "/".join(parts[:-1]) if len(parts) > 1 else ""
                base_detail = (
                    f"held_by_director (subdir={held_subdir}): director hold respected; do not override"
                    if held_subdir
                    else "held_by_director: director hold respected; do not override"
                )
            else:
                base_detail = f"found in {state.lower()}: {matched_path}"
            if extra_details:
                base_detail = f"{base_detail} | {'; '.join(extra_details[:3])}"
            return {
                "state": state,
                "path": matched_path,
                "pod": redact_network_details(pod_val),
                "detail": redact_network_details(base_detail)[:400],
            }

    return {
        "state": "NOT_FOUND",
        "path": "",
        "pod": redact_network_details(pod_val),
        "detail": redact_network_details("; ".join(extra_details) or "job not found")[:400],
    }


def poll_podq_job(
    pod: dict[str, Any],
    job_filename: str,
    *,
    ssh_timeout: int = 30,
) -> dict[str, Any]:
    """Read-only single-SSH probe of `/workspace/podq/{held,running,queue,done,failed}` (incl. `held/*/`).

    CRITICAL: Never modifies, moves, or overrides jobs in `held/`; always returns `HELD_BY_DIRECTOR`.
    """
    pod_label = redact_network_details(str(pod.get("alias") or pod.get("name") or pod.get("role") or "pod"))
    job_name = Path(str(job_filename or "").strip()).name
    if not job_name:
        return {"state": "NOT_FOUND", "path": "", "pod": pod_label, "detail": "empty_job_filename"}

    q_job = shlex.quote(job_name)
    probe_cmd = (
        "PODQ=/workspace/podq; "
        "for d in held running queue done failed; do "
        f'  if [ -d "$PODQ/$d" ]; then find "$PODQ/$d" -maxdepth 4 -name {q_job} 2>/dev/null || true; fi; '
        "done"
    )
    try:
        res = ssh_cmd(pod, probe_cmd, timeout=ssh_timeout)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {
            "state": "SSH_ERROR",
            "path": "",
            "pod": pod_label,
            "detail": redact_network_details(f"{type(exc).__name__}: {exc}")[:300],
        }

    if res.returncode != 0:
        err = (res.stderr or res.stdout or f"ssh_rc={res.returncode}").strip()
        return {
            "state": "SSH_ERROR",
            "path": "",
            "pod": pod_label,
            "detail": redact_network_details(err)[:300],
        }

    parsed = parse_podq_probe_output(res.stdout)
    if not parsed.get("pod"):
        parsed["pod"] = pod_label
    parsed["detail"] = redact_network_details(str(parsed.get("detail") or ""))
    return parsed


def fetch_podq_job_log_tail(
    pod: dict[str, Any],
    job_path_or_name: str,
    *,
    lines: int = 80,
    ssh_timeout: int = 30,
) -> str:
    """Fetch the redacted tail of a podq job's remote log file (read-only)."""
    raw = str(job_path_or_name or "").strip()
    if not raw:
        return ""
    job_name = Path(raw).name
    stem = job_name[:-4] if job_name.endswith(".job") else job_name
    candidates: list[str] = []
    if raw.startswith("/"):
        candidates.append(f"{raw}.log")
        if raw.endswith(".job"):
            candidates.append(f"{raw[:-4]}.log")
    candidates.extend(
        [
            f"/workspace/podq/logs/{job_name}.log",
            f"/workspace/podq/logs/{stem}.log",
            f"/workspace/podq/failed/{job_name}.log",
            f"/workspace/podq/failed/{stem}.log",
            f"/workspace/podq/done/{job_name}.log",
            f"/workspace/podq/done/{stem}.log",
        ]
    )
    n_lines = max(1, int(lines))
    quoted_cands = " ".join(shlex.quote(c) for c in dict.fromkeys(candidates))
    cmd = f"for f in {quoted_cands}; do if [ -f \"$f\" ]; then tail -n {n_lines} \"$f\"; exit 0; fi; done"
    try:
        res = ssh_cmd(pod, cmd, timeout=ssh_timeout)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return redact_network_details(f"log_fetch_error: {type(exc).__name__}: {exc}")[:300]
    if res.returncode != 0:
        return redact_network_details((res.stderr or "")[:300])
    return redact_network_details(res.stdout.strip())


def fetch_podq_receipt(
    pod: dict[str, Any],
    remote_out_dir: str,
    local_dir: Path,
    *,
    timeout: int = 120,
) -> dict[str, Any]:
    """Pull `result.json` + all `*/*/launch.log` from remote podq `OUT_DIR` into `local_dir`.

    Uses `scp_from_pod` for `result.json` and tar-over-ssh with safe in-memory extraction for
    `*/*/launch.log` so `evaluate_compare_result` can verify both `result.json` and
    `audit_unexpected_backend_fallbacks` locally.
    """
    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    rdir = str(remote_out_dir or "").rstrip("/")
    errors: list[str] = []

    local_result = local_dir / "result.json"
    result_ok = False
    try:
        dl = scp_from_pod(pod, f"{rdir}/result.json", local_result, timeout=min(int(timeout), 60))
        result_ok = dl.returncode == 0 and local_result.exists() and local_result.stat().st_size > 0
        if not result_ok:
            errors.append(
                f"scp_result_json_failed(rc={dl.returncode}): {redact_network_details((dl.stderr or dl.stdout).strip())[:240]}"
            )
    except (subprocess.TimeoutExpired, OSError) as exc:
        errors.append(f"scp_result_json_exception: {redact_network_details(f'{type(exc).__name__}: {exc}')[:240]}")

    extracted_logs: list[str] = []
    remote_tar_py = (
        "import glob, sys, tarfile; "
        "logs = sorted(glob.glob('*/*/launch.log')); "
        "tf = tarfile.open(fileobj=sys.stdout.buffer, mode='w'); "
        "[tf.add(p, arcname=p) for p in logs]; "
        "tf.close()"
    )
    remote_tar_cmd = f"cd {shlex.quote(rdir)} && python3 -c {shlex.quote(remote_tar_py)}"
    ssh_tar_cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=15",
        "-i", _resolve_ssh_key(pod),
        "-p", str(pod["port"]),
        f"{pod['user']}@{pod['host']}",
        remote_tar_cmd,
    ]
    try:
        tar_res = subprocess.run(ssh_tar_cmd, capture_output=True, timeout=int(timeout), check=False)
        if tar_res.returncode != 0:
            err_txt = (tar_res.stderr or b"").decode("utf-8", errors="replace").strip()
            errors.append(f"tar_launch_logs_failed(rc={tar_res.returncode}): {redact_network_details(err_txt)[:240]}")
        elif tar_res.stdout:
            root_resolved = local_dir.resolve()
            with tarfile.open(fileobj=io.BytesIO(tar_res.stdout), mode="r:*") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    rel = Path(member.name)
                    if rel.is_absolute() or ".." in rel.parts:
                        continue
                    dest = (local_dir / rel).resolve()
                    try:
                        dest.relative_to(root_resolved)
                    except ValueError:
                        continue
                    fh = tf.extractfile(member)
                    if fh is None:
                        continue
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(fh.read())
                    extracted_logs.append(str(dest))
    except (subprocess.TimeoutExpired, OSError, tarfile.TarError) as exc:
        errors.append(f"tar_launch_logs_exception: {redact_network_details(f'{type(exc).__name__}: {exc}')[:240]}")

    fb_audit = audit_unexpected_backend_fallbacks(local_dir)
    return {
        "ok": result_ok,
        "result_json": str(local_result) if result_ok else "",
        "local_dir": str(local_dir),
        "remote_out_dir": remote_out_dir,
        "launch_logs": extracted_logs,
        "launch_log_count": len(extracted_logs),
        "fallback_audit": fb_audit,
        "errors": [redact_network_details(e) for e in errors],
    }


def submit_podq_job(
    pod: dict[str, Any],
    local_job_path: Path,
    *,
    remote_queue_dir: str = "/workspace/podq/queue",
) -> tuple[bool, str]:
    """Atomically upload a `.job` file to remote `podq/queue` via `.tmp` + `mv`.

    Should ONLY be called when `--submit` is explicitly passed.
    """
    lpath = Path(local_job_path)
    if not lpath.is_file():
        return False, f"local_job_missing:{lpath}"
    qdir = str(remote_queue_dir or "/workspace/podq/queue").rstrip("/")
    job_name = lpath.name
    remote_tmp = f"{qdir}/.{job_name}.tmp"
    remote_final = f"{qdir}/{job_name}"

    try:
        mk = ssh_cmd(pod, f"mkdir -p {shlex.quote(qdir)}", timeout=30)
        if mk.returncode != 0:
            return False, f"mkdir_queue_failed: {redact_network_details((mk.stderr or mk.stdout).strip())[:240]}"
        up = scp_to_pod(pod, lpath, remote_tmp, timeout=60)
        if up.returncode != 0:
            return False, f"scp_job_failed: {redact_network_details((up.stderr or up.stdout).strip())[:240]}"
        mv = ssh_cmd(
            pod,
            f"chmod 755 {shlex.quote(remote_tmp)} && mv -f {shlex.quote(remote_tmp)} {shlex.quote(remote_final)}",
            timeout=30,
        )
        if mv.returncode != 0:
            ssh_cmd(pod, f"rm -f {shlex.quote(remote_tmp)}", timeout=15)
            return False, f"mv_job_failed: {redact_network_details((mv.stderr or mv.stdout).strip())[:240]}"
    except (subprocess.TimeoutExpired, OSError) as exc:
        return False, redact_network_details(f"submit_podq_exception: {type(exc).__name__}: {exc}")[:240]
    return True, remote_final


def build_official_compare_command(
    target_cfg: dict[str, Any],
    tier: str,
    baseline_sha: str,
    out_dir: str,
    *,
    python_bin: str,
    ref_root: str = "/tmp/halo_autoresearch_ref",
) -> dict[str, Any]:
    """Build valid Halo compare.py command honoring `MIN_REPEATS = 3` (compare.py:291!)."""
    min_rep = int(target_cfg.get("compare_min_repeats", 3))
    row_id = target_cfg["row_id"]
    if tier == "T1":
        repeats = max(min_rep, int(target_cfg.get("t1_repeats", min_rep)))
        points = target_cfg.get("t1_points") or []
        mode_note = "T1_DIAGNOSTIC_SUBSET (--points is diagnosis-only per compare.py; promotes to provisional only, never champion)"
    elif tier == "T2":
        repeats = max(min_rep, int(target_cfg.get("t2_repeats", min_rep)))
        points = []
        mode_note = "T2_OFFICIAL_FULL_MATRIX (eligible for champion promotion & submission result block)"
    else:
        raise ValueError(f"Unsupported compare.py tier: {tier}")

    if repeats < 3:
        raise ValueError(f"compare.py enforces MIN_REPEATS=3, refused repeats={repeats}")

    cmd = [
        python_bin, "-B", "scripts/benchmarks/reference/compare.py",
        "run", row_id,
        "--base", baseline_sha,
        "--repeats", str(repeats),
        "--root", ref_root,
        "--out", out_dir,
    ]
    if points:
        cmd.extend(["--points", ",".join(points)])
    return {"cmd": cmd, "repeats": repeats, "is_full_matrix": len(points) == 0, "note": mode_note}


def evaluate_compare_result(
    result_json_path: Path,
    out_dir: Path,
    *,
    current_champion_geomean: float,
    require_full_matrix: bool,
    official_baseline_sha: str = "",
    compare_base_sha: str = "",
    expected_head_sha: str = "",
    expected_row: str = "",
    min_repeats: int = 3,
    expected_points: list[str] | None = None,
    fallback_patterns: list[str] | None = None,
    min_gain_ratio: float = 1.005,
    require_outside_noise: bool = True,
    max_vram_regression_gib: float = 0.75,
    max_peak_vram_gib: float = 91.5,
    max_step1_grad_norm_rel_diff: float = 0.005,
    remote_fallback_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strict result-gated promotion evaluator with official-vs-provisional separation,
    SHA/row/repeats receipt binding, printed.update + step-1 grad norm checks, and VRAM guard.

    CRITICAL RULE: Comparing against a non-official baseline (e.g. --base 61102607 while #409
    is open) or a subset of points (T1) can ONLY yield `promotion_scope = "provisional_only"`,
    NEVER `"official_champion"`.
    """
    reasons: list[str] = []
    if not result_json_path.exists():
        return {"eligible_to_promote": False, "promotion_scope": "none", "reasons": ["missing_result_json"]}
    data = json.loads(result_json_path.read_text(encoding="utf-8"))

    # 0. Receipt provenance binding (prevent promoting from stale/unrelated receipts)
    actual_base = str(data.get("base_commit") or "")
    actual_head = str(data.get("head_commit") or "")
    actual_row = str(data.get("row") or "")
    actual_repeats = int(data.get("repeats") or 0)
    if compare_base_sha and (not actual_base or not actual_base.startswith(compare_base_sha[:12])):
        reasons.append(f"receipt_base_mismatch:got={actual_base[:12]}_expected={compare_base_sha[:12]}")
    if expected_head_sha and (not actual_head or not actual_head.startswith(expected_head_sha[:12])):
        reasons.append(f"receipt_head_mismatch:got={actual_head[:12]}_expected={expected_head_sha[:12]}")
    if expected_row and (not actual_row or actual_row != expected_row):
        reasons.append(f"receipt_row_mismatch:got={actual_row}_expected={expected_row}")
    if min_repeats and actual_repeats < min_repeats:
        reasons.append(f"receipt_repeats_too_low:got={actual_repeats}_min={min_repeats}")

    # 1. Backend parity check on base-*/launch.log AND head-*/launch.log
    fb = remote_fallback_audit if remote_fallback_audit is not None else audit_unexpected_backend_fallbacks(out_dir, fallback_patterns)
    if not fb.get("backend_parity_ok", False):
        reasons.append(f"backend_fallback_or_missing_logs:{fb}")

    # 2. Check Halo's top-level integrity flags and verdict block
    if data.get("kit_modified"):
        reasons.append("INTEGRITY_VOID:kit_modified=True")
    if data.get("head_changed_during_run"):
        reasons.append("INTEGRITY_VOID:head_changed_during_run=True")
    head_meta = data.get("head") or {}
    if isinstance(head_meta, dict) and head_meta.get("modified"):
        reasons.append("INTEGRITY_VOID:head_worktree_modified=True")

    verdict_blk = data.get("verdict") if isinstance(data.get("verdict"), dict) else {}
    if not verdict_blk or verdict_blk.get("pass") is not True:
        reasons.append(f"halo_verdict_not_true:pass={verdict_blk.get('pass')}_failed={verdict_blk.get('failed')}")

    # 3. Check every point's official verdict, printed.update (dropped grads!), step-1 grad norm & VRAM
    points = data.get("points", [])
    if not isinstance(points, list) or not points:
        reasons.append("empty_points_in_result_json")
    failed_checks: list[str] = []
    speedups: list[float] = []
    point_labels: list[str] = []
    points_outside_noise = 0
    vram_deltas_gib: dict[str, float] = {}
    grad_norm_rel_diffs: dict[str, float] = {}
    for pt in points:
        lbl = str(pt.get("point") or pt.get("label") or pt.get("key") or "unknown")
        fit_probs = pt.get("fit_problems") or []
        if fit_probs:
            failed_checks.append(f"{lbl}:fit_problems={fit_probs}")
        if pt.get("head_fits") is False and pt.get("base_fits") is True:
            failed_checks.append(f"{lbl}:head_oom_where_base_fit")
        checks = pt.get("checks") or {}
        for cname, cval in checks.items():
            if isinstance(cval, dict) and cval.get("pass") is not True:
                failed_checks.append(f"{lbl}:{cname}")
            elif isinstance(cval, bool) and not cval:
                failed_checks.append(f"{lbl}:{cname}")
        # Check printed.update (compare.py logs dropped parameter updates under printed, not checks)
        printed_upd = (pt.get("printed") or {}).get("update") if isinstance(pt.get("printed"), dict) else None
        if isinstance(printed_upd, dict):
            if printed_upd.get("pass") is not True:
                failed_checks.append(f"{lbl}:printed_update_failed={printed_upd.get('problems') or printed_upd.get('pass')}")
            stepped = printed_upd.get("stepped_parameters") or {}
            if (
                isinstance(stepped, dict)
                and "base" in stepped
                and "head" in stepped
                and stepped["head"] != stepped["base"]
            ):
                failed_checks.append(f"{lbl}:stepped_params_mismatch:head={stepped['head']}_base={stepped['base']}")
        # Step-1 grad norm sanity guard (fail closed on non-finite or zero-base/nonzero-head divergence)
        b_gn = pt.get("base_step1_grad_norm")
        h_gn = pt.get("head_step1_grad_norm")
        if b_gn is not None or h_gn is not None:
            if (
                not isinstance(b_gn, (int, float))
                or isinstance(b_gn, bool)
                or not isinstance(h_gn, (int, float))
                or isinstance(h_gn, bool)
                or not math.isfinite(float(b_gn))
                or not math.isfinite(float(h_gn))
            ):
                failed_checks.append(f"{lbl}:step1_grad_norm_nonfinite:base={b_gn}_head={h_gn}")
            elif abs(float(b_gn)) <= 1e-12:
                if abs(float(h_gn)) > 1e-6:
                    failed_checks.append(f"{lbl}:step1_grad_norm_drift_vs_zero_base:head={float(h_gn):.6g}")
            else:
                rel_gn = abs(float(h_gn) - float(b_gn)) / abs(float(b_gn))
                grad_norm_rel_diffs[lbl] = round(rel_gn, 6)
                if rel_gn > max_step1_grad_norm_rel_diff:
                    failed_checks.append(
                        f"{lbl}:step1_grad_norm_drift={rel_gn:.5f}>{max_step1_grad_norm_rel_diff:.5f}"
                    )
        # Peak VRAM regression guard (fail closed on non-finite metrics)
        b_gib = pt.get("base_peak_allocated_gib")
        h_gib = pt.get("head_peak_allocated_gib")
        if b_gib is not None or h_gib is not None:
            if (
                not isinstance(b_gib, (int, float))
                or isinstance(b_gib, bool)
                or not isinstance(h_gib, (int, float))
                or isinstance(h_gib, bool)
                or not math.isfinite(float(b_gib))
                or not math.isfinite(float(h_gib))
            ):
                failed_checks.append(f"{lbl}:vram_nonfinite:base={b_gib}_head={h_gib}")
            else:
                dgib = float(h_gib) - float(b_gib)
                vram_deltas_gib[lbl] = round(dgib, 4)
                if dgib > max_vram_regression_gib or float(h_gib) > max_peak_vram_gib:
                    failed_checks.append(f"{lbl}:vram_regression={dgib:+.3f}GiB(head={float(h_gib):.2f}GiB)")
        sp = pt.get("speedup") if pt.get("speedup") is not None else pt.get("gain")
        if not isinstance(sp, (int, float)) or isinstance(sp, bool) or not math.isfinite(float(sp)) or float(sp) <= 0.0:
            failed_checks.append(f"{lbl}:invalid_or_nonfinite_speedup={sp}")
        else:
            point_labels.append(lbl)
            speedups.append(float(sp))
            if pt.get("within_noise") is False or (pt.get("within_noise") is None and abs(float(sp) - 1.0) > 1e-6):
                points_outside_noise += 1
    if failed_checks:
        reasons.append(f"failed_official_checks:{failed_checks}")

    # 4. Full-matrix enforcement for official champion promotion
    is_full = bool(data.get("points_complete")) if "points_complete" in data else (
        (not expected_points) or (len(speedups) >= len(expected_points))
    )
    if require_full_matrix and not is_full:
        reasons.append(f"incomplete_matrix:got_{len(speedups)}_missing={data.get('points_missing')}")

    # 5. Require actual finite speedup improvement over comparison base + at least 1 point outside noise
    raw_gm = verdict_blk.get("gain")
    if raw_gm is None:
        raw_gm = data.get("gain") if data.get("gain") is not None else data.get("geomean")
    if isinstance(raw_gm, (int, float)) and not isinstance(raw_gm, bool):
        geomean = float(raw_gm)
    else:
        geomean = 0.0
    if not math.isfinite(geomean):
        reasons.append(f"nonfinite_geomean:{geomean}")
        geomean = 0.0
    elif geomean <= 0.0 and speedups:
        prod = 1.0
        for s in speedups:
            prod *= s
        geomean = prod ** (1.0 / len(speedups))
    if not math.isfinite(geomean):
        reasons.append(f"nonfinite_geomean:{geomean}")
        geomean = 0.0

    effective_base = actual_base or compare_base_sha or ""
    against_official_baseline = bool(official_baseline_sha and effective_base.startswith(official_baseline_sha[:8]))
    target_threshold = (current_champion_geomean * min_gain_ratio) if against_official_baseline else min_gain_ratio
    if geomean < target_threshold:
        reasons.append(
            f"no_speedup_gain:geomean={geomean:.4f} < required={target_threshold:.4f}"
        )
    if require_outside_noise and points_outside_noise < 1:
        reasons.append("no_point_outside_noise")

    eligible = len(reasons) == 0
    if not eligible:
        scope = "none"
    elif against_official_baseline and is_full and require_full_matrix:
        scope = "official_champion"
    else:
        scope = "provisional_only"

    return {
        "eligible_to_promote": eligible,
        "promotion_scope": scope,
        "against_official_baseline": against_official_baseline,
        "base_commit": effective_base,
        "head_commit": actual_head,
        "geomean": round(geomean, 4),
        "points_measured": len(speedups),
        "points_outside_noise": points_outside_noise,
        "point_speedups": dict(zip(point_labels, [round(s, 4) for s in speedups])),
        "vram_deltas_gib": vram_deltas_gib,
        "grad_norm_rel_diffs": grad_norm_rel_diffs,
        "failed_checks": failed_checks,
        "backend_parity_ok": bool(fb.get("backend_parity_ok", False)),
        "reasons": reasons,
    }


def sync_local_commits_to_pod(
    local_repo: Path,
    pod: dict[str, Any],
    *,
    anchor_sha: str,
    head_ref: str,
    remote_wt_name: str,
    local_bundle_path: Path,
) -> tuple[bool, str, str]:
    """Bundle local commits from anchor_sha..head_ref, upload, and checkout head_ref in a clean remote worktree.

    Works seamlessly even when `base_sha` is a previously promoted local provisional commit that
    does not yet exist inside `/workspace/halo-repo` on the pod!
    """
    scratch = pod["remote_scratch"]
    anchor_wt = f"{scratch}/wt_{anchor_sha[:8]}"
    cand_wt = f"{scratch}/{remote_wt_name}"
    ok_anc, anc_info = ensure_remote_worktree(pod, anchor_sha)
    if not ok_anc:
        return False, cand_wt, f"anchor_wt_sync_failed: {anc_info}"

    local_bundle_path.parent.mkdir(parents=True, exist_ok=True)
    anc_full = subprocess.check_output(
        ["git", "-C", str(local_repo), "rev-parse", f"{anchor_sha}^{{commit}}"], text=True
    ).strip()
    head_sha = subprocess.check_output(
        ["git", "-C", str(local_repo), "rev-parse", f"{head_ref}^{{commit}}"], text=True
    ).strip()
    if head_sha == anc_full:
        cmd = (
            f"rm -rf {shlex.quote(cand_wt)} && cp -a {shlex.quote(anchor_wt)} {shlex.quote(cand_wt)} && "
            f"cd {shlex.quote(cand_wt)} && git checkout -q {shlex.quote(anc_full)} && git rev-parse HEAD"
        )
        res = ssh_cmd(pod, cmd, timeout=120)
        if res.returncode != 0:
            return False, cand_wt, (res.stdout + res.stderr).strip()[:500]
        return True, cand_wt, res.stdout.strip().splitlines()[-1]

    tmp_ref = "refs/autoresearch/_bundle_export"
    subprocess.run(["git", "-C", str(local_repo), "update-ref", tmp_ref, head_sha], check=True)
    try:
        is_anc = (
            subprocess.run(
                ["git", "-C", str(local_repo), "merge-base", "--is-ancestor", anc_full, head_sha],
                capture_output=True,
                check=False,
            ).returncode
            == 0
        )
        rev_spec = [f"^{anc_full}", tmp_ref] if (is_anc and head_sha != anc_full) else [tmp_ref]
        bnd = subprocess.run(
            ["git", "-C", str(local_repo), "bundle", "create", str(local_bundle_path), *rev_spec],
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        subprocess.run(["git", "-C", str(local_repo), "update-ref", "-d", tmp_ref], check=False)
    if bnd.returncode != 0:
        return False, cand_wt, f"bundle_create_failed: {bnd.stderr.strip()}"
    remote_bundle = f"{scratch}/{remote_wt_name}.bundle"
    up = scp_to_pod(pod, local_bundle_path, remote_bundle)
    if up.returncode != 0:
        return False, cand_wt, f"scp_bundle_failed: {redact_network_details(up.stderr.strip())}"
    cmd = (
        f"rm -rf {shlex.quote(cand_wt)} && cp -a {shlex.quote(anchor_wt)} {shlex.quote(cand_wt)} && "
        f"cd {shlex.quote(cand_wt)} && git fetch {shlex.quote(remote_bundle)} {tmp_ref}:refs/heads/ar_cand && "
        f"git checkout -q refs/heads/ar_cand && git rev-parse HEAD"
    )
    res = ssh_cmd(pod, cmd, timeout=120)
    if res.returncode != 0:
        return False, cand_wt, redact_network_details((res.stdout + res.stderr).strip()[:500])
    remote_head = res.stdout.strip().splitlines()[-1]
    return remote_head == head_sha, cand_wt, remote_head


def sync_base_plus_patch_to_pod(
    local_repo: Path,
    pod: dict[str, Any],
    *,
    anchor_sha: str,
    base_ref: str,
    patch_path: Path,
    remote_wt_name: str,
    local_bundle_path: Path,
    commit_msg: str = "Autoresearch T0 verify patch",
) -> tuple[bool, str, str]:
    """Sync local stacked provisional base_ref onto pod, apply patch_path, and commit cleanly."""
    ok_b, cand_wt, info = sync_local_commits_to_pod(
        local_repo,
        pod,
        anchor_sha=anchor_sha,
        head_ref=base_ref,
        remote_wt_name=remote_wt_name,
        local_bundle_path=local_bundle_path,
    )
    if not ok_b:
        return False, cand_wt, info
    remote_patch = f"{pod['remote_scratch']}/{remote_wt_name}.patch"
    up = scp_to_pod(pod, patch_path, remote_patch)
    if up.returncode != 0:
        return False, cand_wt, f"scp_patch_failed: {redact_network_details(up.stderr.strip())}"
    cmd = (
        f"cd {shlex.quote(cand_wt)} && git apply {shlex.quote(remote_patch)} && "
        f"git add -A && git -c user.name=AutoResearch -c user.email=ar@local -c commit.gpgsign=false "
        f"commit -m {shlex.quote(commit_msg)} && git rev-parse HEAD"
    )
    res = ssh_cmd(pod, cmd, timeout=120)
    if res.returncode != 0:
        return False, cand_wt, redact_network_details((res.stdout + res.stderr).strip()[:500])
    return True, cand_wt, res.stdout.strip().splitlines()[-1]


def run_remote_t0_verification(
    pod_alias: str,
    pod: dict[str, Any],
    remote_wt: str,
    *,
    test_cmds: list[str] | None = None,
    t0_script_path: Path | None = None,
    timeout_s: int = 240,
    wait_lock_s: int = 0,
) -> dict[str, Any]:
    """Run Halo CPU+GPU unit tests and optional paired T0 microbench script on pod under dual flock."""
    py = pod["python"]
    parts: list[str] = [f"cd {shlex.quote(remote_wt)}"]
    for tc in (test_cmds or []):
        if tc.startswith("pytest"):
            parts.append(f"PYTHONPATH=. {shlex.quote(py)} -m {tc}")
        elif tc.startswith("python "):
            parts.append(f"PYTHONPATH=. {shlex.quote(py)} {tc[len('python '):]}")
        else:
            parts.append(f"PYTHONPATH=. {tc}")
    if t0_script_path and t0_script_path.exists():
        remote_t0 = f"{pod['remote_scratch']}/cand_t0_verify.py"
        up = scp_to_pod(pod, t0_script_path, remote_t0)
        if up.returncode != 0:
            return {"status": "ERROR", "reason": f"scp_t0_failed: {up.stderr.strip()}"}
        parts.append(f"PYTHONPATH=. HALO_WT={shlex.quote(remote_wt)} {shlex.quote(py)} {shlex.quote(remote_t0)}")
    if len(parts) == 1:
        parts.append(f"PYTHONPATH=. {shlex.quote(py)} -c 'import halo; print(\"HALO_IMPORT_OK\")'")
    inner = " && ".join(parts)
    return run_remote_gpu_atomic(pod_alias, pod, inner, timeout_s=timeout_s, wait_lock_s=wait_lock_s)


def run_remote_compare(
    pod_alias: str,
    pod: dict[str, Any],
    target_cfg: dict[str, Any],
    *,
    tier: str,
    base_sha: str,
    remote_wt: str,
    local_out_dir: Path,
    official_baseline_sha: str,
    current_champion_geomean: float,
    expected_head_sha: str = "",
    min_gain_ratio: float = 1.005,
    require_outside_noise: bool = True,
    max_vram_regression_gib: float = 0.75,
    max_step1_grad_norm_rel_diff: float = 0.005,
    ref_root: str = "/tmp/halo_autoresearch_v3/ref_root",
    timeout_s: int = 2700,
    wait_lock_s: int = 0,
) -> dict[str, Any]:
    """Execute REAL Halo compare.py on remote pod under dual flock, fetch result.json & fallback audit."""
    local_out_dir.mkdir(parents=True, exist_ok=True)
    run_tag = local_out_dir.parent.name if local_out_dir.name == "compare" else local_out_dir.name
    remote_out = f"{pod['remote_scratch']}/compare_{run_tag}"
    plan = build_official_compare_command(
        target_cfg, tier, base_sha, remote_out, python_bin=pod["python"], ref_root=ref_root
    )
    cmd_str = " ".join(shlex.quote(x) for x in plan["cmd"])
    # Isolate trees/ inside scratch ref_root while symlinking read-only prebuilt datasets from /workspace/ref_data/ref_root/data
    inner = (
        f"mkdir -p {shlex.quote(ref_root)} && "
        f"if [ ! -e {shlex.quote(ref_root + '/data')} ] && [ -d /workspace/ref_data/ref_root/data ]; then "
        f"  ln -s /workspace/ref_data/ref_root/data {shlex.quote(ref_root + '/data')}; "
        f"fi && "
        f"cd {shlex.quote(remote_wt)} && "
        f"rm -rf {shlex.quote(remote_out)} && "
        f"PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {cmd_str}"
    )
    run_res = run_remote_gpu_atomic(pod_alias, pod, inner, timeout_s=timeout_s, wait_lock_s=wait_lock_s)
    (local_out_dir / "compare_stdout.log").write_text(run_res.get("stdout", ""), encoding="utf-8")
    (local_out_dir / "compare_stderr.log").write_text(run_res.get("stderr", ""), encoding="utf-8")
    if run_res["status"] in ("DEFERRED_BUSY", "TIMEOUT"):
        return {"status": run_res["status"], "plan": plan, "run": {k: v for k, v in run_res.items() if k not in ("stdout", "stderr")}}

    # NOTE: Halo compare.py:407 returns exit code 1 whenever result["verdict"]["pass"] is False!
    # Always attempt to fetch result.json even on non-zero returncode so real failed-check verdicts are recorded.
    local_result = local_out_dir / "result.json"
    dl = scp_from_pod(pod, f"{remote_out}/result.json", local_result)
    if dl.returncode != 0:
        if run_res["status"] != "OK":
            return {"status": run_res["status"], "plan": plan, "run": {k: v for k, v in run_res.items() if k not in ("stdout", "stderr")}}
        return {"status": "ERROR", "reason": f"scp_result_json_failed: {dl.stderr.strip()}", "plan": plan}

    # Audit BOTH base-*/launch.log AND head-*/launch.log on the pod for unexpected PyTorch reference fallbacks
    pats = target_cfg.get("unexpected_fallback_patterns") or ["falling back to its reference PyTorch"]
    audit_cmd = (
        f"python3 -c 'import glob, json; pats={json.dumps(pats)}; "
        f"blogs=sorted(glob.glob({json.dumps(remote_out + '/*/base-*/launch.log')})); "
        f"hlogs=sorted(glob.glob({json.dumps(remote_out + '/*/head-*/launch.log')})); "
        f"all_logs=blogs+hlogs; "
        f"hits=[{{\"log\":p,\"pat\":pat}} for p in all_logs for pat in pats if pat in open(p,errors=\"replace\").read()]; "
        f"print(json.dumps({{\"base_logs_checked\":len(blogs),\"head_logs_checked\":len(hlogs),\"unexpected_fallback_hits\":hits,\"backend_parity_ok\":len(blogs)>0 and len(hlogs)>0 and len(hits)==0}}))'"
    )
    ares = ssh_cmd(pod, audit_cmd, timeout=30)
    try:
        fb_audit = json.loads(ares.stdout.strip().splitlines()[-1])
    except Exception:
        fb_audit = {"base_logs_checked": 0, "head_logs_checked": 0, "unexpected_fallback_hits": [], "backend_parity_ok": False}

    verdict = evaluate_compare_result(
        local_result,
        local_out_dir,
        current_champion_geomean=current_champion_geomean,
        require_full_matrix=(tier == "T2"),
        official_baseline_sha=official_baseline_sha,
        compare_base_sha=base_sha,
        expected_head_sha=expected_head_sha,
        expected_row=str(target_cfg.get("row_id") or ""),
        min_repeats=int(plan.get("repeats") or 3),
        expected_points=target_cfg.get("scored_points"),
        fallback_patterns=pats,
        min_gain_ratio=min_gain_ratio,
        require_outside_noise=require_outside_noise,
        max_vram_regression_gib=max_vram_regression_gib,
        max_step1_grad_norm_rel_diff=max_step1_grad_norm_rel_diff,
        remote_fallback_audit=fb_audit,
    )
    (local_out_dir / "evaluation_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    return {"status": "OK", "plan": plan, "result_json": str(local_result), "evaluation": verdict}


def _parse_profile_points(target_cfg: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Parse `tcfg.get('profile_config')` (dict or config path string) + `t1_points` into normalized point specs."""
    tcfg = target_cfg or {}
    raw_pcfg = tcfg.get("profile_config")
    pcfg = raw_pcfg if isinstance(raw_pcfg, dict) else {}
    row_id = str(tcfg.get("row_id") or "inkling2-mini-sft-lora-1gpu")
    data_root = str(pcfg.get("data_root") or f"/workspace/ref_data/ref_root/data/{row_id}")
    raw_points = pcfg.get("points") or tcfg.get("t1_points") or ["1024x1", "8192x1"]
    out: list[dict[str, Any]] = []
    for pt in raw_points:
        if isinstance(pt, dict):
            seq = int(pt.get("seq") or 1024)
            batch = int(pt.get("batch") or 1)
            lbl = str(pt.get("label") or f"{seq}x{batch}")
            data_path = str(pt.get("data") or f"{data_root}/s{seq}/halo")
            out.append({"label": lbl, "seq": seq, "batch": batch, "data": data_path})
        else:
            s = str(pt).strip()
            m = re.fullmatch(r"(\d+)\s*[xX]\s*(\d+)", s)
            if m:
                seq, batch = int(m.group(1)), int(m.group(2))
                out.append({"label": f"{seq}x{batch}", "seq": seq, "batch": batch, "data": f"{data_root}/s{seq}/halo"})
    if not out:
        out = [
            {"label": "1024x1", "seq": 1024, "batch": 1, "data": f"{data_root}/s1024/halo"},
            {"label": "8192x1", "seq": 8192, "batch": 1, "data": f"{data_root}/s8192/halo"},
        ]
    return out


def run_remote_reprofile(
    pod_alias: str,
    pod: dict[str, Any],
    remote_wt: str,
    label: str,
    local_out_dir: Path,
    *,
    target_cfg: dict[str, Any] | None = None,
    local_profiler_script: Path | None = None,
    warmup_steps: int = 8,
    timeout_s: int = 540,
    wait_lock_s: int = 0,
) -> dict[str, Any]:
    """Run target-configured GPU profile via canonical `profile_model_generic.py` & verify downloaded JSONs.

    Rejects CPU targets (`nproc == 0` / data-processing), launches via `torchrun` when `nproc > 1`,
    passes `--model-dir` when configured, and fails closed if any `scp_from_pod` transfer fails or
    produces a missing/empty local JSON file.
    """
    tcfg = target_cfg or {}
    nproc = int(tcfg["nproc"]) if tcfg.get("nproc") is not None else 1
    cat = str(tcfg.get("category") or "").strip().lower()
    if nproc == 0 or cat in ("data-processing", "tokenization"):
        return {
            "status": "UNSUPPORTED_CPU_TARGET",
            "reason": f"GPU profiler does not apply to CPU target (nproc={nproc}, category={cat or 'cpu'})",
        }

    local_out_dir.mkdir(parents=True, exist_ok=True)
    ar_root = Path(__file__).resolve().parent
    if local_profiler_script is None:
        local_profiler_script = ar_root / "profile_model_generic.py"
    if not local_profiler_script.exists():
        return {"status": "ERROR", "reason": f"missing_canonical_profiler:{local_profiler_script}"}

    scratch = pod["remote_scratch"]
    remote_prof = f"{scratch}/{local_profiler_script.name}"
    up = scp_to_pod(pod, local_profiler_script, remote_prof)
    if up.returncode != 0:
        return {"status": "ERROR", "reason": f"scp_profiler_failed: {redact_network_details(up.stderr.strip())}"}

    raw_pcfg = tcfg.get("profile_config")
    if isinstance(raw_pcfg, str):
        pcfg: dict[str, Any] = {}
        config_rel = raw_pcfg.strip()
    elif isinstance(raw_pcfg, dict):
        pcfg = raw_pcfg
        config_rel = str(pcfg.get("config_rel") or pcfg.get("config_path") or "").strip()
    else:
        pcfg = {}
        config_rel = ""

    script_rel = str(pcfg.get("script_rel") or pcfg.get("trainer_script") or tcfg.get("profile_script") or "").strip()
    model_family = str(pcfg.get("model_family") or tcfg.get("model_family") or "").strip()
    model_dir = str(pcfg.get("model_dir") or tcfg.get("model_dir") or "").strip()
    points = _parse_profile_points(tcfg)
    py = pod["python"]
    w_steps = max(1, int(warmup_steps))
    env_parts = ["PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"]
    for ek, ev in (tcfg.get("env") or {}).items():
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(ek)):
            env_parts.append(f"{ek}={shlex.quote(str(ev))}")
    env_prefix = " ".join(env_parts)

    launcher = (
        f"{shlex.quote(py)} -m torch.distributed.run --standalone --nproc_per_node={nproc} {shlex.quote(remote_prof)}"
        if nproc > 1
        else f"{shlex.quote(py)} {shlex.quote(remote_prof)}"
    )

    cmds: list[str] = []
    remote_paths: list[tuple[dict[str, Any], str, Path]] = []
    for pt in points:
        fname = f"profile_{label}_s{pt['seq']}_b{pt['batch']}.json"
        rpath = f"{scratch}/{fname}"
        lpath = local_out_dir / fname
        remote_paths.append((pt, rpath, lpath))
        parts = [
            f"{env_prefix} {launcher}",
            f"--wt {shlex.quote(remote_wt)}",
            f"--data {shlex.quote(pt['data'])}",
            f"--seq {int(pt['seq'])}",
            f"--batch {int(pt['batch'])}",
            f"--warmup-steps {w_steps}",
            f"--label {shlex.quote(label)}",
            f"--out-json {shlex.quote(rpath)}",
        ]
        if config_rel:
            parts.append(f"--config-rel {shlex.quote(config_rel)}")
        if script_rel:
            parts.append(f"--script-rel {shlex.quote(script_rel)}")
        if model_family:
            parts.append(f"--model-family {shlex.quote(model_family)}")
        if model_dir:
            parts.append(f"--model-dir {shlex.quote(model_dir)}")
        cmds.append(" ".join(parts))

    inner = " && ".join(cmds)
    res = run_remote_gpu_atomic(pod_alias, pod, inner, timeout_s=timeout_s, wait_lock_s=wait_lock_s)
    if res["status"] != "OK":
        return {"status": res["status"], "reason": redact_network_details((res.get("reason") or res.get("stderr", ""))[:300])}

    downloaded: dict[str, str] = {}
    ordered_paths: list[str] = []
    missing_transfers: list[str] = []
    for pt, rpath, lpath in remote_paths:
        dl = scp_from_pod(pod, rpath, lpath)
        if dl.returncode != 0 or not lpath.exists() or lpath.stat().st_size == 0:
            missing_transfers.append(
                f"{pt['label']}:rc={dl.returncode}:{redact_network_details(dl.stderr.strip()[:120])}"
            )
            continue
        downloaded[pt["label"]] = str(lpath)
        ordered_paths.append(str(lpath))

    if missing_transfers:
        return {
            "status": "ERROR",
            "reason": f"scp_profile_download_failed: {missing_transfers}",
            "profiler_script": local_profiler_script.name,
            "profiles": downloaded,
        }

    out: dict[str, Any] = {
        "status": "OK",
        "profiler_script": local_profiler_script.name,
        "warmup_steps": w_steps,
        "nproc": nproc,
        "config_rel": config_rel,
        "profiles": downloaded,
        "profile_paths": ordered_paths,
    }
    # Preserve backward-compatible `profile_1k` / `profile_8k` keys for dual-profile consumers
    if "1024x1" in downloaded:
        out["profile_1k"] = downloaded["1024x1"]
    elif ordered_paths:
        out["profile_1k"] = ordered_paths[0]
    if "8192x1" in downloaded:
        out["profile_8k"] = downloaded["8192x1"]
    elif ordered_paths:
        out["profile_8k"] = ordered_paths[-1]
    return out
