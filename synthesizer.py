"""Autonomous Patch Synthesizer with Bounded Self-Repair Loop (v3.3).

Turns an approved hypothesis into a clean, linted, syntax-verified, test-verified
Git patch on branch `ar/<slug>` inside an isolated worktree (`<repo>.wt/ar-<slug>`).
Uses exact verbatim search/replace edits (far higher first-shot apply rate than raw
line-numbered unified diffs) and automatically feeds apply/syntax/linter/test errors
back into up to `max_repairs` repair turns.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

from experiments import GitExperimentManager
from memory import ResearchMemory
from providers import ProviderHub

TARGET_CFG = Path(__file__).resolve().parent / "target.yaml"

_GPU_HW_FACT_KEYS = (
    "gpu",
    "sm_count",
    "max_smem_optin_bytes",
    "l2_cache_mib",
    "dram_copy_gbps",
    "l2_copy_gbps",
    "bf16_dense_tflops",
)


def extract_target_family_and_traits(
    target_cfg: dict[str, Any] | None,
    atom: dict[str, Any] | None = None,
    *,
    target_name: str = "",
) -> tuple[str, list[str]]:
    """Defensively resolve `(model_family, architecture_traits)` from target config and/or atom."""
    tcfg = target_cfg or {}
    am = atom or {}
    fam = str(tcfg.get("model_family") or am.get("model_family") or "").strip()
    if not fam:
        probe = f"{target_name} {tcfg.get('row_id', '')} {tcfg.get('model', '')} {am.get('target', '')}".lower()
        if "inkling" in probe:
            fam = "inkling2"
        elif "mistral4" in probe or "mistral-4" in probe or "mistral_4" in probe:
            fam = "mistral4"
    traits: list[str] = []
    raw_t = tcfg.get("architecture_traits")
    if isinstance(raw_t, list):
        traits.extend(str(x).strip() for x in raw_t if str(x).strip())
    raw_a = am.get("architecture_traits")
    if isinstance(raw_a, str) and raw_a.strip():
        try:
            parsed = json.loads(raw_a)
            if isinstance(parsed, list):
                traits.extend(str(x).strip() for x in parsed if str(x).strip())
        except json.JSONDecodeError:
            pass
    elif isinstance(raw_a, list):
        traits.extend(str(x).strip() for x in raw_a if str(x).strip())
    dedup_traits = list(dict.fromkeys(traits))
    return fam, dedup_traits


def build_target_hw_arch_facts(
    cfg: dict[str, Any],
    target_cfg: dict[str, Any] | None = None,
    *,
    target_name: str = "",
) -> dict[str, Any]:
    """Build target-isolated hardware + architecture facts with ZERO cross-model dimension leakage.

    Strips `inkling2_mini_dims` (and any non-hardware keys) from `measured_sm120_facts` whenever
    `model_family != "inkling2"`, and draws model architecture facts strictly from
    `target_cfg.get("architecture_facts")`.
    """
    tcfg = target_cfg or {}
    fam, traits = extract_target_family_and_traits(tcfg, target_name=target_name)
    is_cpu = str(target_name).startswith("cpu_") or str(tcfg.get("category") or "") == "data-processing"
    raw_hw = cfg.get("measured_sm120_facts") or {}

    if is_cpu:
        hw_facts: dict[str, Any] = {"hardware": tcfg.get("hardware", "CPU-only")}
    else:
        hw_facts = {k: raw_hw[k] for k in _GPU_HW_FACT_KEYS if k in raw_hw}
        if tcfg.get("hardware"):
            hw_facts.setdefault("hardware", tcfg["hardware"])

    arch_facts = tcfg.get("architecture_facts")
    if isinstance(arch_facts, dict) and arch_facts:
        resolved_arch_facts = dict(arch_facts)
    elif fam.lower() == "inkling2" and isinstance(raw_hw.get("inkling2_mini_dims"), dict):
        resolved_arch_facts = dict(raw_hw["inkling2_mini_dims"])
    else:
        resolved_arch_facts = {}

    out: dict[str, Any] = {
        "hardware_facts": hw_facts,
        "model": tcfg.get("model", ""),
        "model_family": fam,
        "architecture_type": tcfg.get("architecture_type", ""),
        "nproc": int(tcfg["nproc"]) if tcfg.get("nproc") is not None else 1,
        "architecture_traits": traits,
        "architecture_facts": resolved_arch_facts,
    }
    return out


def _code_fence_lang(rel_path: str) -> str:
    suf = Path(rel_path).suffix.lower()
    return {
        ".py": "python",
        ".c": "c",
        ".h": "c",
        ".cu": "cuda",
        ".cuh": "cuda",
        ".cpp": "cpp",
        ".cc": "cpp",
        ".hpp": "cpp",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".json": "json",
        ".sh": "bash",
    }.get(suf, "")


def _extract_json_obj(raw: str) -> dict[str, Any] | None:
    text = (raw or "").strip()
    if not text:
        return None
    # Prefer fenced ```json blocks first
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    # Fallback: outermost JSON object
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None


def _read_focused_file_source(wt_path: Path, rel_path: str, hot_symbols: list[str], max_chars: int = 48000) -> str:
    """Return full file when <= max_chars, else balanced symbol-centered windows so later symbols are never starved."""
    full_path = wt_path / rel_path
    if not full_path.exists():
        return ""
    src = full_path.read_text(encoding="utf-8", errors="replace")
    if len(src) <= max_chars:
        return src
    lines = src.splitlines(keepends=True)
    hit_lines: list[int] = []
    for i, ln in enumerate(lines):
        if any(sym and sym in ln for sym in hot_symbols):
            hit_lines.append(i)
    if not hit_lines:
        return src[:max_chars]
    # Keep tight per-symbol ranges ([-40, +110]) so distinct symbols across large files stay separate
    ranges: list[tuple[int, int]] = []
    for idx in hit_lines:
        s = max(0, idx - 40)
        e = min(len(lines), idx + 110)
        if ranges and s <= ranges[-1][1] + 10:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], e))
        else:
            ranges.append((s, e))
    chunks: list[str] = []
    budget = max_chars
    hdr_end = min(70, len(lines))
    hdr = "".join(lines[:hdr_end])
    chunks.append(f"# --- lines 1-{hdr_end} ---\n{hdr}")
    budget -= len(chunks[-1])
    clean_ranges = [(max(hdr_end, s), e) for s, e in ranges if e > hdr_end]
    for idx_r, (s, e) in enumerate(clean_ranges):
        rem = len(clean_ranges) - idx_r
        if s >= e or budget <= 400:
            continue
        per_range_cap = max(3000, budget // max(1, rem))
        body = "".join(lines[s:e])
        if len(body) > per_range_cap:
            body = body[:per_range_cap]
        chunks.append(f"\n# --- lines {s+1}-{e} ---\n{body}")
        budget -= len(chunks[-1])
    return "".join(chunks)


def _apply_search_replace_edits(wt_path: Path, edits: list[dict[str, Any]]) -> tuple[bool, list[str], list[str]]:
    """Apply exact verbatim search/replace edits. Fails closed if any block is missing or ambiguous."""
    if not isinstance(edits, list) or not edits:
        return False, [], ["EMPTY_EDITS: response must contain a non-empty `edits` list"]
    errors: list[str] = []
    touched: list[str] = []
    for i, ed in enumerate(edits):
        if not isinstance(ed, dict):
            errors.append(f"edit[{i}]: not an object")
            continue
        rel = str(ed.get("file", "")).strip()
        search = ed.get("search")
        replace = ed.get("replace")
        if not rel or not isinstance(search, str) or not isinstance(replace, str):
            errors.append(f"edit[{i}]: requires string fields `file`, `search`, `replace`")
            continue
        if search == replace:
            errors.append(f"edit[{i}] ({rel}): no-op edit (`search == replace`)")
            continue
        fpath = (wt_path / rel).resolve()
        try:
            fpath.relative_to(wt_path.resolve())
        except ValueError:
            errors.append(f"edit[{i}] ({rel}): path escapes worktree")
            continue
        if not fpath.exists():
            if search == "":
                fpath.parent.mkdir(parents=True, exist_ok=True)
                fpath.write_text(replace, encoding="utf-8")
                if rel not in touched:
                    touched.append(rel)
                continue
            errors.append(f"edit[{i}] ({rel}): target file does not exist")
            continue
        content = fpath.read_text(encoding="utf-8")
        cnt = content.count(search)
        if cnt == 0:
            preview = search.splitlines()[0][:100] if search else ""
            errors.append(
                f"edit[{i}] ({rel}): `search` block NOT FOUND verbatim (first line: {preview!r}). "
                "Copy exact whitespace/indentation from the provided source code."
            )
            continue
        if cnt > 1:
            errors.append(
                f"edit[{i}] ({rel}): `search` block matched {cnt} times (ambiguous). Include more surrounding lines."
            )
            continue
        fpath.write_text(content.replace(search, replace, 1), encoding="utf-8")
        if rel not in touched:
            touched.append(rel)
    return len(errors) == 0, touched, errors


def run_local_static_verification(
    wt_path: Path,
    changed_files: list[str],
) -> tuple[bool, list[str], dict[str, Any]]:
    """Honest local static verification on machines without CUDA/torch.

    Runs `python3 -m py_compile` + `ruff check` (if `ruff` is on PATH) on every changed `.py` file
    and `cc -fsyntax-only` (if `cc` is on PATH) on every changed `.c` file, recording exact structured
    status in `verify_details`. Fails closed on any syntax/lint error so self-repair fixes it immediately.
    """
    py_files = [rel for rel in changed_files if rel.endswith(".py") and (wt_path / rel).exists()]
    c_files = [rel for rel in changed_files if rel.endswith(".c") and (wt_path / rel).exists()]
    has_torch = importlib.util.find_spec("torch") is not None
    details: dict[str, Any] = {
        "py_compile": "pass" if py_files else "skipped_no_py_files",
        "ruff": "missing",
        "c_syntax": "skipped_no_c_files",
        "pytest_torch": "local_torch_available" if has_torch else "skipped_no_local_torch_pending_pod",
    }
    errs: list[str] = []

    if py_files:
        abs_py_files = [str(wt_path / rel) for rel in py_files]
        pc = subprocess.run(
            [sys.executable, "-m", "py_compile", *abs_py_files],
            cwd=str(wt_path),
            capture_output=True,
            text=True,
            check=False,
        )
        if pc.returncode != 0:
            details["py_compile"] = "fail"
            msg = (pc.stderr or pc.stdout or "py_compile failed").strip()
            errs.append(f"PY_COMPILE_ERROR:\n{msg[:1500]}")

        ruff_bin = shutil.which("ruff")
        if ruff_bin is None:
            details["ruff"] = "missing"
        else:
            rc = subprocess.run(
                [ruff_bin, "check", *py_files],
                cwd=str(wt_path),
                capture_output=True,
                text=True,
                check=False,
            )
            if rc.returncode == 0:
                details["ruff"] = "pass"
            else:
                details["ruff"] = "fail"
                msg = (rc.stdout or rc.stderr or "ruff check failed").strip()
                errs.append(f"RUFF_CHECK_ERROR:\n{msg[:1500]}")
    else:
        details["ruff"] = "skipped_no_py_files"

    if c_files:
        cc_bin = shutil.which("cc")
        if cc_bin is None:
            details["c_syntax"] = "missing"
        else:
            c_ok = True
            for rel in c_files:
                c_abs = wt_path / rel
                cc_res = subprocess.run(
                    [cc_bin, "-fsyntax-only", "-std=c99", f"-I{c_abs.parent}", str(c_abs)],
                    cwd=str(wt_path),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if cc_res.returncode != 0:
                    c_ok = False
                    msg = (cc_res.stderr or cc_res.stdout or f"cc -fsyntax-only failed on {rel}").strip()
                    errs.append(f"C_SYNTAX_ERROR ({rel}):\n{msg[:1500]}")
            details["c_syntax"] = "pass" if c_ok else "fail"

    return len(errs) == 0, errs, details


def synthesize_and_repair_patch(
    *,
    mgr: GitExperimentManager,
    hub: ProviderHub,
    mem: ResearchMemory,
    cfg: dict[str, Any],
    hypothesis: dict[str, Any],
    atom: dict[str, Any],
    base_ref: str,
    slug: str,
    run_dir: Path,
    coder_profile: str = "full",
    coder_model: str | None = None,
    coder_effort: str | None = None,
    max_repairs: int = 3,
    verify_fn: Callable[[Path, str, str], tuple[bool, str, dict[str, Any]]] | None = None,
    initial_feedback: str = "",
    task_class: str = "write-hard",
    timeout_min: int = 15,
) -> dict[str, Any]:
    """Synthesize a real Halo patch in an isolated worktree, auto-repairing apply/lint/test failures."""
    or_cfg = (cfg.get("providers") or {}).get("openrouter") or {}
    if coder_model:
        model = coder_model
        effort = coder_effort
    else:
        preset = or_cfg["presets"][coder_profile]
        model = preset["model"]
        effort = coder_effort if coder_effort is not None else preset.get("reasoning_effort")

    # Collect target files & hot symbols
    hyp_file = str(hypothesis.get("target_file") or "").strip()
    atom_files = json.loads(atom["target_files"]) if isinstance(atom.get("target_files"), str) else list(atom.get("target_files") or [])
    target_files = [f for f in ([hyp_file] + [x for x in atom_files if x != hyp_file]) if f]
    hyp_syms = json.loads(hypothesis["target_symbols"]) if isinstance(hypothesis.get("target_symbols"), str) else list(hypothesis.get("target_symbols") or [])
    atom_syms = json.loads(atom["hot_symbols"]) if isinstance(atom.get("hot_symbols"), str) else list(atom.get("hot_symbols") or [])
    hot_symbols = list(dict.fromkeys([*hyp_syms, *atom_syms]))

    target_name = str(atom.get("target") or "")
    tcfg = (cfg.get("targets") or {}).get(target_name, {})
    model_family, arch_traits = extract_target_family_and_traits(tcfg, atom, target_name=target_name)
    relevant = mem.relevant_lessons(
        atom["lane"],
        atom["operation"],
        model_family=model_family,
        architecture_traits=arch_traits,
        target=target_name,
        limit=8,
    )
    lessons = [f"- [{r['lesson_type']}] {r['summary']}" for r in relevant]
    hw_arch_facts = json.dumps(build_target_hw_arch_facts(cfg, tcfg, target_name=target_name), indent=2)

    system_prompt = (
        "You are an expert GPU/Triton/PyTorch systems engineer writing a minimal, surgical, production-ready "
        "optimization patch for Halo.\n"
        "NON-NEGOTIABLE RULES:\n"
        "1. NEVER modify files under `scripts/benchmarks/reference/` or any dependency file (`pyproject.toml`, `uv.lock`, etc.).\n"
        "2. NEVER include internal ticket IDs (like HALO-123) in comments, code, or commit messages.\n"
        "3. Preserve exact numerical correctness and training semantics (all existing branches/fallbacks must remain valid).\n"
        "4. Emit strictly valid JSON with keys:\n"
        "   - `commit_message` (short imperative string, <= 72 chars, no ticket IDs)\n"
        "   - `summary` (1-2 sentence explanation)\n"
        "   - `edits` (non-empty list of `{ \"file\": \"rel/path.py\", \"search\": \"EXACT verbatim block\", \"replace\": \"replacement block\" }`)\n"
        "   - `t0_verify_script` (optional self-contained Python snippet testing parity vs reference & paired speedup; empty string if not needed)\n"
        "5. Every `search` block MUST appear verbatim and uniquely in the provided source code.\n"
        "6. Keep internal reasoning concise so the complete JSON response fits well within the token budget."
    )

    provider_calls: list[int] = []
    attempt_history: list[dict[str, Any]] = []
    keep_branch = False

    safe_branch = f"ar/{re.sub(r'[^a-zA-Z0-9._-]+', '-', slug).strip('-')}"
    # Use named_worktree; ALWAYS delete orphan candidate branch in `finally` unless synthesis succeeds cleanly!
    try:
        with mgr.named_worktree(base_ref, slug, keep_branch=True, overwrite_branch=True) as (wt_path, branch):
            safe_branch = branch
            code_blocks: list[str] = []
            existing_files: list[str] = []
            for tf in target_files:
                src = _read_focused_file_source(wt_path, tf, hot_symbols, max_chars=48000)
                if src:
                    existing_files.append(tf)
                    lang = _code_fence_lang(tf)
                    code_blocks.append(f"=== FILE: {tf} ===\n```{lang}\n{src}\n```")

            if not existing_files:
                return {"ok": False, "error": f"No target files found at {base_ref}: {target_files}", "repair_turns": 0}

            base_prompt = (
                f"HYPOTHESIS ({hypothesis['id']}): {hypothesis['title']}\n"
                f"MECHANISM:\n{hypothesis['mechanism']}\n\n"
                f"ATOM: {atom['id']} | target={target_name} | family={model_family or 'unknown'} | lane={atom['lane']} | share={atom['runtime_share']}% | bound={atom['bound']}\n"
                f"CORRECTNESS CONTRACT: {atom['correctness_contract']}\n"
                f"MEASURED HARDWARE & TARGET ARCHITECTURE FACTS:\n{hw_arch_facts}\n\n"
                f"RELEVANT LESSONS (FILTERED FOR {model_family or target_name}):\n" + ("\n".join(lessons) if lessons else "(none)") + "\n\n"
                f"EDITABLE FILES: {existing_files}\n\n"
                + "\n\n".join(code_blocks)
            )

            last_feedback = initial_feedback.strip()
            for attempt in range(max_repairs + 1):
                # Always start each attempt from clean base_ref state inside worktree
                mgr._git("checkout", "--", ".", cwd=wt_path, check=False)
                mgr._git("clean", "-fd", cwd=wt_path, check=False)

                user_prompt = base_prompt
                if last_feedback:
                    fb_header = (
                        "=== INITIAL FAILURE FEEDBACK — REPAIR REQUIRED ==="
                        if attempt == 0
                        else f"=== PREVIOUS ATTEMPT #{attempt - 1} FAILED — REPAIR REQUIRED ==="
                    )
                    user_prompt += (
                        f"\n\n{fb_header}\n"
                        f"{last_feedback}\n"
                        "Return a COMPLETE corrected JSON object with valid `edits`."
                    )

                action = "synthesize_patch" if attempt == 0 else f"repair_patch_{attempt}"
                cur_effort = effort
                if attempt > 0 and ("EMPTY_CONTENT_LENGTH_CAP" in last_feedback or "PROVIDER_CALL_ERROR" in last_feedback) and cur_effort == "xhigh":
                    cur_effort = "high"
                try:
                    req_max_toks = 65536 if cur_effort == "xhigh" else (49152 if cur_effort == "high" else 24576)
                    if hasattr(hub, "llm_chat"):
                        cid, content, _prov_lbl, raw_resp = hub.llm_chat(
                            model,
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                            reasoning_effort=cur_effort,
                            atom_id=atom["id"],
                            action=action,
                            max_tokens=req_max_toks,
                            cwd=wt_path,
                            task_class=task_class,
                            timeout_min=timeout_min,
                            cfg=cfg,
                        )
                    else:
                        cid, content, raw_resp = hub.openrouter_chat(
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                            model=model,
                            reasoning_effort=cur_effort,
                            atom_id=atom["id"],
                            action=action,
                            max_tokens=req_max_toks,
                        )
                except Exception as exc:
                    last_feedback = (
                        f"PROVIDER_CALL_ERROR ({type(exc).__name__}: {str(exc)[:240]}): "
                        "Be concise in reasoning and emit ONLY the required JSON object immediately."
                    )
                    attempt_history.append({"attempt": attempt, "call_id": None, "ok": False, "error": last_feedback})
                    continue
                provider_calls.append(cid)

                if not content.strip():
                    fr = (
                        ((raw_resp.get("choices") or [{}])[0]).get("finish_reason", "")
                        if isinstance(raw_resp, dict)
                        else ""
                    )
                    last_feedback = (
                        f"EMPTY_CONTENT_LENGTH_CAP (finish_reason={fr}): reasoning exhausted token budget before emitting JSON. "
                        "Be concise in reasoning and emit ONLY the required JSON object immediately."
                    )
                    attempt_history.append({"attempt": attempt, "call_id": cid, "ok": False, "error": last_feedback})
                    continue

                obj = _extract_json_obj(content)
                if obj is None:
                    last_feedback = f"JSON_PARSE_ERROR: could not extract valid JSON object. Response preview: {content[:400]!r}"
                    attempt_history.append({"attempt": attempt, "call_id": cid, "ok": False, "error": last_feedback})
                    continue

                commit_msg = str(obj.get("commit_message") or f"Optimize {atom['operation']}").strip()[:72]
                edits = obj.get("edits")
                t0_script = str(obj.get("t0_verify_script") or "").strip()

                ok_apply, touched, apply_errs = _apply_search_replace_edits(wt_path, edits)
                if not ok_apply:
                    last_feedback = "EDIT_APPLY_ERRORS:\n" + "\n".join(apply_errs)
                    attempt_history.append({"attempt": attempt, "call_id": cid, "ok": False, "error": last_feedback})
                    continue

                ok_static, static_errs, local_verify_details = run_local_static_verification(wt_path, touched)
                if not ok_static:
                    last_feedback = "LOCAL_STATIC_VERIFICATION_FAILED:\n" + "\n".join(static_errs)
                    attempt_history.append(
                        {"attempt": attempt, "call_id": cid, "ok": False, "error": last_feedback, "verify": local_verify_details}
                    )
                    continue

                diff_info = mgr.inspect_worktree_diff(wt_path, commit_message=commit_msg)
                if diff_info["diff_lines"] == 0:
                    last_feedback = "EMPTY_DIFF: edits produced zero git diff."
                    attempt_history.append({"attempt": attempt, "call_id": cid, "ok": False, "error": last_feedback, "verify": local_verify_details})
                    continue
                if not diff_info["linter_ok"]:
                    last_feedback = "LINTER_VIOLATIONS:\n" + "\n".join(diff_info["violations"])
                    attempt_history.append({"attempt": attempt, "call_id": cid, "ok": False, "error": last_feedback, "verify": local_verify_details})
                    continue

                verify_details: dict[str, Any] = dict(local_verify_details)
                if verify_fn is not None:
                    ok_ver, ver_err, remote_details = verify_fn(wt_path, diff_info["diff_text"], t0_script)
                    if isinstance(remote_details, dict):
                        verify_details.update(remote_details)
                    if not ok_ver:
                        last_feedback = f"VERIFICATION_FAILED:\n{ver_err[:2000]}"
                        attempt_history.append(
                            {"attempt": attempt, "call_id": cid, "ok": False, "error": last_feedback, "verify": verify_details}
                        )
                        continue

                # SUCCESS! Export patch, commit on kept branch ar/<slug>
                patch_path = run_dir / "candidate.patch"
                patch_path.write_text(diff_info["diff_text"], encoding="utf-8")
                if t0_script:
                    (run_dir / "t0_verify.py").write_text(t0_script + "\n", encoding="utf-8")
                patch_commit = mgr.commit_all(wt_path, commit_msg)
                keep_branch = True
                attempt_history.append(
                    {"attempt": attempt, "call_id": cid, "ok": True, "patch_commit": patch_commit, "verify": verify_details}
                )
                return {
                    "ok": True,
                    "branch": branch,
                    "patch_commit": patch_commit,
                    "patch_file": str(patch_path),
                    "commit_message": commit_msg,
                    "summary": str(obj.get("summary") or ""),
                    "changed_files": diff_info["changed_files"],
                    "diff_lines": diff_info["diff_lines"],
                    "linter_ok": True,
                    "repair_turns": attempt,
                    "model": f"{model}@{effort}" if effort else model,
                    "provider_call_ids": provider_calls,
                    "verify_details": verify_details,
                    "t0_verify_script": t0_script,
                    "attempts": attempt_history,
                }
    finally:
        if not keep_branch:
            mgr._git("branch", "-D", safe_branch, check=False)

    return {
        "ok": False,
        "error": last_feedback or "synthesis_exhausted",
        "repair_turns": max_repairs,
        "model": f"{model}@{effort}" if effort else model,
        "provider_call_ids": provider_calls,
        "attempts": attempt_history,
    }


def _extract_python_code(raw: str) -> str:
    text = (raw or "").strip()
    if not text:
        return ""
    obj = _extract_json_obj(text)
    if isinstance(obj, dict):
        for key in ("script", "t0_bench_script", "code", "t0_verify_script"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    py_blocks = re.findall(r"```(?:python|py)\s*\n(.*?)\n```", text, flags=re.S | re.I)
    if py_blocks:
        return max(py_blocks, key=len).strip()
    any_blocks = re.findall(r"```\s*\n(.*?)\n```", text, flags=re.S)
    if any_blocks:
        return max(any_blocks, key=len).strip()
    return text


def validate_t0_bench_script(
    script_text: str,
    expected_symbols: list[str] | None = None,
    target_files: list[str] | None = None,
) -> tuple[bool, list[str]]:
    """Deterministic AST + `py_compile` + `ruff --select F,E9` validator for T0 parity/microbench scripts.

    Verifies that the script:
      1. Parses and compiles cleanly with zero ruff F/E9 errors;
      2. Imports from `halo.` (or references at least one expected module/symbol from `target_files`/`expected_symbols`);
      3. Includes numerical parity assertions (`assert_close`, `allclose`, `max_abs_diff`, `isfinite`, or `torch.equal`);
      4. Includes interleaved/paired timing (`median`, `perf_counter`, or `cuda.Event`);
      5. Outputs structured JSON (`json.dumps`/`json.dump` with `"parity_ok"` and `"speedup"`).
    """
    src = (script_text or "").strip()
    if not src:
        return False, ["EMPTY_SCRIPT: T0 microbench script is empty"]

    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return False, [f"SYNTAX_ERROR: {exc.msg} (line {exc.lineno})"]

    errors: list[str] = []

    # 1. py_compile + ruff --select F,E9
    with tempfile.TemporaryDirectory() as td:
        tmp_py = Path(td) / "t0_bench.py"
        tmp_py.write_text(src + "\n", encoding="utf-8")
        pc = subprocess.run(
            [sys.executable, "-m", "py_compile", str(tmp_py)],
            capture_output=True,
            text=True,
            check=False,
        )
        if pc.returncode != 0:
            errors.append(f"PY_COMPILE_ERROR: {(pc.stderr or pc.stdout or 'py_compile failed').strip()[:800]}")

        ruff_bin = shutil.which("ruff")
        if ruff_bin is not None:
            rc = subprocess.run(
                [ruff_bin, "check", "--no-cache", "--select", "F,E9", str(tmp_py)],
                capture_output=True,
                text=True,
                check=False,
            )
            if rc.returncode != 0:
                errors.append(f"RUFF_F_E9_ERROR: {(rc.stdout or rc.stderr or 'ruff failed').strip()[:800]}")

    # Walk AST once to verify structural requirements deterministically (comments cannot spoof AST!)
    imported_modules: set[str] = set()
    imported_names: set[str] = set()
    name_ids: set[str] = set()
    attr_names: set[str] = set()
    string_constants: set[str] = set()
    json_aliases: set[str] = set()
    json_direct_funcs: set[str] = set()
    torch_aliases: set[str] = {"torch"}
    has_torch_equal = False
    has_cuda_event = False
    has_json_dump = False
    has_importlib_halo = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
                imported_names.add(alias.name)
                if alias.asname:
                    imported_names.add(alias.asname)
                if alias.name == "json":
                    json_aliases.add(alias.asname or "json")
                if alias.name == "torch":
                    torch_aliases.add(alias.asname or "torch")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod:
                imported_modules.add(mod)
            for alias in node.names:
                imported_names.add(alias.name)
                if alias.asname:
                    imported_names.add(alias.asname)
                if mod:
                    imported_modules.add(f"{mod}.{alias.name}")
                if mod == "json" and alias.name in ("dumps", "dump"):
                    json_direct_funcs.add(alias.asname or alias.name)
                if (mod == "torch.cuda" or mod.endswith(".cuda")) and alias.name == "Event":
                    has_cuda_event = True
        elif isinstance(node, ast.Name):
            name_ids.add(node.id)
        elif isinstance(node, ast.Attribute):
            attr_names.add(node.attr)
            if node.attr == "equal" and isinstance(node.value, ast.Name) and node.value.id in torch_aliases:
                has_torch_equal = True
            if node.attr == "Event":
                val = node.value
                if (isinstance(val, ast.Attribute) and val.attr == "cuda") or (
                    isinstance(val, ast.Name) and val.id == "cuda"
                ):
                    has_cuda_event = True
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            string_constants.add(node.value)
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr in ("dumps", "dump"):
                if isinstance(fn.value, ast.Name) and fn.value.id in json_aliases:
                    has_json_dump = True
            elif isinstance(fn, ast.Name) and fn.id in json_direct_funcs:
                has_json_dump = True
            elif (
                (isinstance(fn, ast.Attribute) and fn.attr == "import_module")
                or (isinstance(fn, ast.Name) and fn.id == "import_module")
            ):
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    mod_arg = node.args[0].value
                    if mod_arg == "halo" or mod_arg.startswith("halo."):
                        has_importlib_halo = True
                        imported_modules.add(mod_arg)

    # 2. Imports from `halo.` or references expected module/symbol
    has_halo_import = has_importlib_halo or any(m == "halo" or m.startswith("halo.") for m in imported_modules)
    expected_mods: set[str] = set()
    for tf in (target_files or []):
        t_clean = str(tf or "").strip().lstrip("./")
        if t_clean.endswith(".py"):
            mod_str = t_clean[:-3].replace("/", ".")
            if mod_str.endswith(".__init__"):
                mod_str = mod_str[: -len(".__init__")]
            if mod_str:
                expected_mods.add(mod_str)
    expected_sym_leaves = {
        str(s).strip().split(".")[-1]
        for s in (expected_symbols or [])
        if str(s).strip()
    }
    has_expected_ref = bool(expected_mods & imported_modules) or bool(
        expected_sym_leaves & (imported_names | name_ids | attr_names)
    )
    if not has_expected_ref and expected_mods:
        has_expected_ref = any(em in sc for em in expected_mods for sc in string_constants)
    if not (has_halo_import or has_expected_ref):
        errors.append(
            "MISSING_HALO_IMPORT: script must import from `halo.` (or reference an expected target module/symbol)"
        )

    # 3. Numerical parity assertions
    parity_tokens = {"assert_close", "allclose", "max_abs_diff", "isfinite"}
    has_parity = (
        bool(parity_tokens & (name_ids | attr_names | imported_names))
        or has_torch_equal
        or ("max_abs_diff" in string_constants)
    )
    if not has_parity:
        errors.append(
            "MISSING_PARITY_CHECK: script must include numerical parity checks "
            "(assert_close, allclose, max_abs_diff, isfinite, or torch.equal)"
        )

    # 4. Interleaved/paired timing
    timing_tokens = {"median", "perf_counter"}
    has_timing = bool(timing_tokens & (name_ids | attr_names | imported_names)) or has_cuda_event
    if not has_timing:
        errors.append(
            "MISSING_PAIRED_TIMING: script must include interleaved/paired timing via median, perf_counter, or cuda.Event"
        )

    # 5. Structured JSON output containing "parity_ok" and "speedup"
    if not has_json_dump:
        errors.append("MISSING_JSON_OUTPUT: script must output structured JSON via json.dumps or json.dump")
    if "parity_ok" not in string_constants:
        errors.append("MISSING_JSON_KEY: structured JSON output must include key 'parity_ok'")
    if "speedup" not in string_constants:
        errors.append("MISSING_JSON_KEY: structured JSON output must include key 'speedup'")

    return len(errors) == 0, errors


def synthesize_t0_bench_script(
    providers: ProviderHub,
    atom: dict[str, Any],
    hyp: dict[str, Any],
    patch_diff: str,
    target_cfg: dict[str, Any] | None,
    out_path: str | Path,
    *,
    model: str = "google/gemini-4-hydrogen",
    reasoning_effort: str | None = "high",
    max_repairs: int = 1,
    cfg: dict[str, Any] | None = None,
    cwd: str | Path | None = None,
    task_class: str = "write-std",
    timeout_min: int = 15,
) -> dict[str, Any]:
    """Generate and validate a self-contained paired T0 parity + microbench script via any configured LLM backend.

    Supports `local:*`, `fleet:*`, and OpenRouter model specs via `providers.llm_chat(...)`.
    Validates through `validate_t0_bench_script` and performs up to `max_repairs` (default 1)
    automatic repair turn(s) if validation fails.
    """
    out_file = Path(out_path)
    hyp_file = str(hyp.get("target_file") or "").strip()
    atom_files = (
        json.loads(atom["target_files"])
        if isinstance(atom.get("target_files"), str)
        else list(atom.get("target_files") or [])
    )
    target_files = [f for f in ([hyp_file] + [x for x in atom_files if x != hyp_file]) if f]
    hyp_syms = (
        json.loads(hyp["target_symbols"])
        if isinstance(hyp.get("target_symbols"), str)
        else list(hyp.get("target_symbols") or [])
    )
    atom_syms = (
        json.loads(atom["hot_symbols"])
        if isinstance(atom.get("hot_symbols"), str)
        else list(atom.get("hot_symbols") or [])
    )
    expected_symbols = list(dict.fromkeys([*hyp_syms, *atom_syms]))

    target_name = str(atom.get("target") or "")
    fam, traits = extract_target_family_and_traits(target_cfg, atom, target_name=target_name)
    arch_facts = (target_cfg or {}).get("architecture_facts") or {}

    system_prompt = (
        "You are an expert GPU/Triton/PyTorch systems engineer writing a self-contained, single-GPU (or CPU) "
        "T0 numerical parity + interleaved paired A/B microbenchmark script for Halo.\n"
        "STRICT REQUIREMENTS:\n"
        "1. Output ONLY clean Python code inside a single ```python ... ``` fenced block (no unused imports, zero syntax/ruff F,E9 errors).\n"
        "2. Import the real target module/symbols from `halo.*` (respecting `HALO_WT` / `PYTHONPATH=.`).\n"
        "3. Include real numerical parity verification against a clean reference implementation using "
        "`torch.testing.assert_close` / `torch.allclose` / `max_abs_diff` / `torch.isfinite` (and check gradients if differentiable).\n"
        "4. Include interleaved A/B paired timing using `torch.cuda.Event(enable_timing=True)` (GPU) or `time.perf_counter()` (CPU) and `statistics.median`.\n"
        "5. Print a single structured JSON payload via `json.dumps(...)` containing keys `\"parity_ok\"` (bool), `\"speedup\"` (float), "
        "`\"max_abs_diff\"` (float), `\"base_median_ms\"`, and `\"cand_median_ms\"`, and exit non-zero if `not parity_ok`.\n"
        "6. NEVER include internal ticket IDs (like HALO-123)."
    )

    base_user_prompt = (
        f"TARGET: {target_name} | family={fam or 'unknown'} | traits={traits}\n"
        f"ARCHITECTURE FACTS:\n{json.dumps(arch_facts, indent=2)}\n\n"
        f"HYPOTHESIS ({hyp.get('id', '')}): {hyp.get('title', '')}\n"
        f"MECHANISM: {hyp.get('mechanism', '')}\n"
        f"CORRECTNESS CONTRACT: {atom.get('correctness_contract', '')}\n"
        f"TARGET FILES: {target_files}\n"
        f"EXPECTED SYMBOLS: {expected_symbols}\n\n"
        f"PATCH DIFF:\n```diff\n{(patch_diff or '')[:16000]}\n```"
    )

    call_ids: list[int] = []
    last_errors: list[str] = []
    last_code = ""
    attempts_allowed = max(0, int(max_repairs)) + 1

    for attempt in range(attempts_allowed):
        user_prompt = base_user_prompt
        if attempt > 0 and last_errors:
            user_prompt += (
                f"\n\n=== PREVIOUS DRAFT FAILED VALIDATION (REPAIR TURN {attempt}) ===\n"
                "Fix ALL validation errors below and return a COMPLETE corrected ```python ... ``` script:\n"
                + "\n".join(f"- {e}" for e in last_errors)
            )
            if last_code:
                user_prompt += f"\n\nPREVIOUS DRAFT:\n```python\n{last_code[:12000]}\n```"

        action = "synthesize_t0_bench" if attempt == 0 else f"repair_t0_bench_{attempt}"
        try:
            if hasattr(providers, "llm_chat"):
                cid, content, _prov_lbl, _ = providers.llm_chat(
                    model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    reasoning_effort=reasoning_effort,
                    atom_id=str(atom.get("id") or ""),
                    action=action,
                    max_tokens=24576,
                    cwd=cwd,
                    task_class=task_class,
                    timeout_min=timeout_min,
                    cfg=cfg,
                )
            else:
                cid, content, _ = providers.openrouter_chat(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    model=model,
                    reasoning_effort=reasoning_effort,
                    atom_id=str(atom.get("id") or ""),
                    action=action,
                    max_tokens=24576,
                )
            call_ids.append(cid)
        except Exception as exc:
            last_errors = [f"PROVIDER_CALL_ERROR: {type(exc).__name__}: {str(exc)[:240]}"]
            continue

        code = _extract_python_code(content)
        last_code = code
        ok, errs = validate_t0_bench_script(
            code,
            expected_symbols=expected_symbols,
            target_files=target_files,
        )
        if ok:
            out_file.parent.mkdir(parents=True, exist_ok=True)
            final_text = code.rstrip() + "\n"
            out_file.write_text(final_text, encoding="utf-8")
            digest = hashlib.sha256(final_text.encode("utf-8")).hexdigest()
            return {
                "ok": True,
                "path": str(out_file),
                "sha256": digest,
                "repair_turns": attempt,
                "errors": [],
                "provider_call_ids": call_ids,
                "model": f"{model}@{reasoning_effort}" if reasoning_effort else model,
            }
        last_errors = errs

    return {
        "ok": False,
        "path": "",
        "sha256": "",
        "repair_turns": max(0, int(max_repairs)),
        "errors": last_errors or ["t0_bench_synthesis_failed"],
        "provider_call_ids": call_ids,
        "model": f"{model}@{reasoning_effort}" if reasoning_effort else model,
    }
