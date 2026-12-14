"""Git 3-state manager (baseline / provisional / champion), symbol-aware AST source
extractor, `git grep` symbol verifier, hardened static patch linter, and branch-safe
named worktrees in <repo>.wt/ar-<slug> (v3.2).
"""
from __future__ import annotations

import ast
import contextlib
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Iterator

from memory import load_target_config

ROOT = Path(__file__).resolve().parent
TARGET_CFG = ROOT / "target.yaml"

ARCH_FLAG_RE = re.compile(r"-(march=native|mtune=native|mcpu=native|mavx\d*\w*|Ofast|ffast-math)\b")
INTERNAL_TICKET_RE = re.compile(r"\b(HALO|AC)-\d{2,4}\b", re.IGNORECASE)
UPPER_MUTABLE_RE = re.compile(
    r"^(_?[A-Z][A-Z0-9_]*)\s*(?::[^=]+)?=\s*(?:\{\}|\[\]|(?:[A-Za-z_][A-Za-z0-9_]*\.)?(?:(?:defaultdict|WeakKeyDictionary|WeakValueDictionary|WeakSet)\s*\(|(?:set|dict|list|OrderedDict|Counter|deque)\s*\(\s*\)))",
    re.MULTILINE,
)
_ALWAYS_MUTABLE_CALLS = frozenset({"defaultdict", "WeakKeyDictionary", "WeakValueDictionary", "WeakSet"})
_EMPTY_MUTABLE_CALLS = frozenset({"set", "dict", "list", "OrderedDict", "Counter", "deque"}) | _ALWAYS_MUTABLE_CALLS


def check_python_ast_conventions(wt_path: Path, changed_files: list[str]) -> list[str]:
    """Exact AST parity with Halo's tests/cpu/conventions/test_mutable_module_state_names.py."""
    violations: list[str] = []
    for rel in changed_files:
        if not (rel.startswith("halo/") and rel.endswith(".py")):
            continue
        fp = wt_path / rel
        if not fp.exists():
            continue
        try:
            tree = ast.parse(fp.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets, value = [node.target], node.value
            else:
                continue
            is_mut = False
            if isinstance(value, ast.Dict) and not value.keys:
                is_mut = True
            elif isinstance(value, ast.List) and not value.elts:
                is_mut = True
            elif isinstance(value, ast.Call):
                fn = value.func
                name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else None
                if name in _ALWAYS_MUTABLE_CALLS or (name in _EMPTY_MUTABLE_CALLS and not value.args and not value.keywords):
                    is_mut = True
            if not is_mut:
                continue
            for tgt in targets:
                if isinstance(tgt, ast.Name):
                    stem = tgt.id.lstrip("_")
                    if stem and stem[0].isalpha() and stem == stem.upper():
                        violations.append(
                            f"CONVENTION_VOID: `{rel}:{node.lineno}` binds UPPER_SNAKE `{tgt.id}` to mutable state"
                        )
    return violations
SM100_ONLY_RE = re.compile(
    r"\b(tcgen05|compute_100a|sm_100a|mma\.sync\.aligned\.m16n8k64\.row\.col\.kind::mxf4nvf4)\b"
)
# Strictly real SIMD/CPU-feature checks (NEVER accepts os.cpu_count() or platform.machine()!)
CPU_GUARD_CALL_RE = re.compile(
    r"(__builtin_cpu_supports\s*\(|cpuinfo\.(?:get_cpu_info|get_cpu_info_json)\s*\("
    r"|\bget_cpu_info\s*\(|\bhas_avx\d*\w*\s*\(|\bcpu_supports_avx\d*\w*\s*\("
    r"|['\"]avx\d*\w*['\"]\s+in\s+|__get_cpuid(?:_count)?\s*\(|\bgetauxval\s*\()"
)
SM_GUARD_EXPR_RE = re.compile(
    r"(torch\.cuda\.get_device_capability\s*\(|get_device_capability\s*\(|major\s*==\s*10|compute_cap\s*==\s*['\"]10\.0['\"])"
)


_C_PREPROC_RE = re.compile(r"#\s*(?:include|define|ifdef|ifndef|elif|else|endif|pragma|if)\b")


def _strip_comments(code: str) -> str:
    """String-literal-aware comment stripper for Python and C/C++ diff hunks.

    Preserves `#`, `//`, and `/*` inside single-, double-, and triple-quoted strings
    (so string literals like `"a # b"; CFLAGS=["-Ofast"]` can NEVER hide trailing flags),
    and preserves C preprocessor directives (`#define`, `#pragma`, etc.).
    """
    out: list[str] = []
    n = len(code)
    i = 0
    in_quote: str | None = None
    line_start = True

    while i < n:
        ch = code[i]
        if in_quote is not None:
            if ch == "\\" and i + 1 < n:
                out.append(code[i : i + 2])
                i += 2
                continue
            if code.startswith(in_quote, i):
                out.append(in_quote)
                i += len(in_quote)
                in_quote = None
                continue
            out.append(ch)
            if ch == "\n":
                if len(in_quote) == 1:
                    in_quote = None
                line_start = True
            i += 1
            continue

        # Not inside a string literal
        if code.startswith('"""', i) or code.startswith("'''", i):
            in_quote = code[i : i + 3]
            out.append(in_quote)
            i += 3
            line_start = False
            continue
        if ch in ('"', "'"):
            in_quote = ch
            out.append(ch)
            i += 1
            line_start = False
            continue
        if code.startswith("/*", i):
            end = code.find("*/", i + 2)
            if end == -1:
                out.append("\n" * code[i:].count("\n"))
                break
            out.append("\n" * code[i : end + 2].count("\n"))
            i = end + 2
            continue
        if code.startswith("//", i):
            nl = code.find("\n", i + 2)
            if nl == -1:
                break
            out.append("\n")
            i = nl + 1
            line_start = True
            continue
        if ch == "#":
            if line_start and _C_PREPROC_RE.match(code, i):
                out.append(ch)
                i += 1
                line_start = False
                continue
            nl = code.find("\n", i + 1)
            if nl == -1:
                break
            out.append("\n")
            i = nl + 1
            line_start = True
            continue

        out.append(ch)
        if ch == "\n":
            line_start = True
        elif ch not in (" ", "\t"):
            line_start = False
        i += 1

    return "".join(out)


def get_engine_commit(repo_dir: Path = ROOT) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "--short=12", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0 and res.stdout.strip():
        dirty = subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        return res.stdout.strip() + ("-dirty" if dirty else "")
    return "untracked"


def _extract_changed_files_from_diff(diff_text: str) -> list[str]:
    files: list[str] = []
    for ln in diff_text.splitlines():
        if ln.startswith("+++ b/"):
            p = ln[6:].strip()
            if p and p != "/dev/null" and p not in files:
                files.append(p)
        elif ln.startswith("diff --git a/"):
            parts = ln.split(" b/", 1)
            if len(parts) == 2:
                p = parts[1].strip()
                if p and p not in files:
                    files.append(p)
    return files


def lint_diff(
    diff_text: str,
    changed_files: list[str],
    commit_message: str = "",
    *,
    cfg: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    policy = cfg if cfg is not None else (load_target_config(TARGET_CFG) if TARGET_CFG.exists() else {})
    readonly_prefixes = tuple(policy.get("readonly_paths", ["scripts/benchmarks/reference/"]))
    forbidden_dep_names = set(
        policy.get(
            "forbidden_dep_files",
            ["pyproject.toml", "requirements.txt", "requirements-dev.txt", "setup.py", "setup.cfg", "uv.lock", "poetry.lock", "Dockerfile"],
        )
    )
    violations: list[str] = []

    for path in changed_files:
        for ro in readonly_prefixes:
            if path.startswith(ro):
                violations.append(f"INTEGRITY_VOID: touched read-only benchmark harness file `{path}`")
        if Path(path).name in forbidden_dep_names:
            violations.append(f"DEP_VOID: touched unauthorized dependency/image file `{path}`")

    # Strip comments independently per diff hunk so an unclosed `/*` in hunk 1
    # (whose closing `*/` lives untouched in context) cannot swallow flags in hunk 2.
    hunk_chunks: list[list[str]] = [[]]
    for ln in diff_text.splitlines():
        if ln.startswith("@@ ") or ln.startswith("diff --git "):
            if hunk_chunks[-1]:
                hunk_chunks.append([])
            continue
        if ln.startswith("+") and not ln.startswith("+++"):
            hunk_chunks[-1].append(ln[1:])
    added_raw = "\n".join(ln for chunk in hunk_chunks for ln in chunk)
    added_code = "\n".join(_strip_comments("\n".join(chunk)) for chunk in hunk_chunks if chunk)

    has_cpu_guard = bool(CPU_GUARD_CALL_RE.search(added_code))
    seen_arch_flags: set[str] = set()
    for m_arch in ARCH_FLAG_RE.finditer(added_code):
        flag = m_arch.group(0)
        if flag in seen_arch_flags:
            continue
        seen_arch_flags.add(flag)
        if flag in ("-Ofast", "-ffast-math"):
            violations.append(f"NUMERICS_VOID: added unsafe fast-math compiler flag `{flag}`")
        elif not has_cpu_guard:
            violations.append(
                f"PORTABILITY_VOID: added unguarded CPU arch flag `{flag}` without real SIMD feature check (__builtin_cpu_supports/cpuid/cpuinfo/getauxval)"
            )

    has_sm_guard = bool(SM_GUARD_EXPR_RE.search(added_code))
    seen_sm100: set[str] = set()
    for m_sm100 in SM100_ONLY_RE.finditer(added_code):
        tok = m_sm100.group(0)
        if tok in seen_sm100:
            continue
        seen_sm100.add(tok)
        if not has_sm_guard:
            violations.append(
                f"PORTABILITY_VOID: added SM100-only construct `{tok}` without SM capability guard (breaks SM120)"
            )

    if commit_message:
        mt = INTERNAL_TICKET_RE.search(commit_message)
        if mt:
            violations.append(f"COMPLIANCE_VOID: commit message contains internal ticket ID `{mt.group(0)}`")
    mt_diff = INTERNAL_TICKET_RE.search(added_raw)
    if mt_diff:
        violations.append(f"COMPLIANCE_VOID: diff contains internal ticket ID `{mt_diff.group(0)}`")

    m_mut = UPPER_MUTABLE_RE.search(added_code)
    if m_mut:
        violations.append(
            f"CONVENTION_VOID: module-level UPPER_SNAKE mutable binding `{m_mut.group(1)}` violates tests/cpu/conventions/test_mutable_module_state_names.py"
        )

    return len(violations) == 0, violations


def lint_patch(
    diff_text: str,
    changed_files: list[str] | None = None,
    commit_message: str = "",
    *,
    cfg: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """Lint a unified diff patch; auto-extracts changed files from diff headers if omitted."""
    files = list(changed_files) if changed_files is not None else _extract_changed_files_from_diff(diff_text)
    return lint_diff(diff_text, files, commit_message=commit_message, cfg=cfg)


class GitExperimentManager:
    """Manages named branch worktrees in <repo>.wt/ar-<slug>, symbol extraction, and per-target 3-ref Git state."""

    def __init__(self, repo_path: str | Path, worktree_root: str | Path | None = None) -> None:
        self.repo = Path(repo_path)
        if worktree_root is not None:
            self.wt_root = Path(worktree_root)
        else:
            cfg = load_target_config(TARGET_CFG) if TARGET_CFG.exists() else {}
            self.wt_root = Path(cfg.get("worktree_root") or (self.repo.parent / f"{self.repo.name}.wt"))

    def lint_patch(
        self,
        diff_text: str,
        changed_files: list[str] | None = None,
        commit_message: str = "",
        *,
        cfg: dict[str, Any] | None = None,
    ) -> tuple[bool, list[str]]:
        """Hardened static patch linter (blocks -Ofast, fake SIMD guards, readonly/dep edits, internal tickets)."""
        return lint_patch(diff_text, changed_files=changed_files, commit_message=commit_message, cfg=cfg)

    def _git(self, *args: str, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd or self.repo),
            capture_output=True,
            text=True,
            check=check,
        )

    def resolve_sha(self, ref: str) -> str:
        return self._git("rev-parse", f"{ref}^{{commit}}").stdout.strip()

    def read_file_at_ref(self, ref: str, rel_path: str) -> str:
        res = self._git("show", f"{ref}:{rel_path}", check=False)
        return res.stdout if res.returncode == 0 else ""

    def file_exists_at_ref(self, ref: str, rel_path: str) -> bool:
        return self._git("cat-file", "-e", f"{ref}:{rel_path}", check=False).returncode == 0

    def symbol_exists_at_ref(self, ref: str, symbol: str, rel_path: str | None = None) -> bool:
        """Verify symbol actually exists in the repo at `ref` via `git grep -w` (blocks hallucinated symbols!)."""
        sym = symbol.strip()
        if not sym or not re.match(r"^[A-Za-z_][A-Za-z0-9_.]*$", sym):
            return False
        leaf = sym.split(".")[-1]
        args = ["grep", "-q", "-w", leaf, ref]
        if rel_path:
            args.extend(["--", rel_path])
        return self._git(*args, check=False).returncode == 0

    def verify_symbols_exist(self, ref: str, rel_path: str | None, symbols: list[str]) -> tuple[bool, list[str]]:
        """Verify every symbol in `symbols` exists in `rel_path` at `ref` via `git grep -w`."""
        missing = [str(s) for s in symbols if not self.symbol_exists_at_ref(ref, str(s), rel_path)]
        return len(missing) == 0, missing

    def extract_symbol_context(
        self,
        ref: str,
        rel_path: str,
        hot_symbols: list[str],
        *,
        max_chars: int = 9000,
    ) -> str:
        """AST-aware symbol & caller extractor (prioritizes qualified Class.method targets + C functions)."""
        src = self.read_file_at_ref(ref, rel_path)
        if not src:
            return ""
        lines = src.splitlines()
        if not hot_symbols or len(src) <= max_chars:
            if not rel_path.endswith(".py") or not hot_symbols:
                return src[:max_chars]

        if not rel_path.endswith(".py"):
            if rel_path.endswith((".c", ".h")) and hot_symbols:
                # Extract C function windows matching hot_symbols so large .c files (e.g. hbpe_parquet.c) don't truncate targets
                wanted_c = [s.split(".")[-1] for s in hot_symbols if s]
                chunks_c: list[str] = []
                used_c: set[int] = set()
                budget_c = max_chars
                for sym in wanted_c:
                    pat = re.compile(rf"\b{re.escape(sym)}\s*\(")
                    for idx, ln_txt in enumerate(lines):
                        if pat.search(ln_txt) and not ln_txt.lstrip().startswith(("//", "*")):
                            st = max(1, idx - 2)
                            en = min(len(lines), idx + 85)
                            if any(k in used_c for k in range(st, en + 1)):
                                continue
                            blk = f"### {rel_path}:{st}-{en} [C_TARGET:{sym}]\n" + "\n".join(
                                f"{k:4d}: {lines[k - 1]}" for k in range(st, en + 1)
                            )
                            if len(blk) > budget_c:
                                if budget_c < 400:
                                    break
                                blk = blk[:budget_c] + "\n# ... (truncated to symbol budget)"
                            chunks_c.append(blk)
                            used_c.update(range(st, en + 1))
                            budget_c -= len(blk) + 2
                            break
                if chunks_c:
                    return "\n\n".join(chunks_c)
            return src[:max_chars]

        try:
            tree = ast.parse(src)
        except SyntaxError:
            return src[:max_chars]

        parent_class: dict[int, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for child in node.body:
                    parent_class[id(child)] = node.name

        qualified_wanted = {s.strip() for s in hot_symbols if s and "." in s}
        unqualified_wanted = {s.strip() for s in hot_symbols if s and "." not in s}
        all_leaves = {s.split(".")[-1] for s in hot_symbols if s}

        # Collect every top-level or nested def/class/assign matching wanted OR calling a wanted symbol
        # Tuple: (priority_rank, start_line, end_line, label)
        # priority_rank: 0=exact qualified Class.method, 1=unqualified TARGET/CONST, 2=CALLER
        ranges: list[tuple[int, int, int, str]] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = node.name
                cls = parent_class.get(id(node))
                qname = f"{cls}.{name}" if cls else name
                seg_text = "\n".join(lines[node.lineno - 1 : node.end_lineno])
                if qname in qualified_wanted:
                    ranges.append((0, node.lineno, node.end_lineno or node.lineno, f"TARGET:{qname}"))
                elif name in unqualified_wanted:
                    ranges.append((1, node.lineno, node.end_lineno or node.lineno, f"TARGET:{name}"))
                elif any(re.search(rf"\b{re.escape(w)}\b", seg_text) for w in all_leaves):
                    # Avoid wrapping an entire huge class ahead of a qualified method inside it
                    if isinstance(node, ast.ClassDef) and any(q.startswith(f"{name}.") for q in qualified_wanted):
                        continue
                    ranges.append((2, node.lineno, node.end_lineno or node.lineno, f"CALLER:{qname}"))
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id in unqualified_wanted:
                        ranges.append((1, node.lineno, node.end_lineno or node.lineno, f"CONST:{tgt.id}"))

        if not ranges:
            # Fallback: return module symbol outline + tail if none matched directly
            return f"# (No AST match for {sorted(all_leaves)}; showing first {max_chars} chars)\n" + src[:max_chars]

        # Prioritize exact qualified TARGET (0), then TARGET/CONST (1), then CALLER (2)
        ranges.sort(key=lambda r: (r[0], r[1]))
        chunks: list[str] = []
        used_lines: set[int] = set()
        budget = max_chars
        for _prio, start, end, label in ranges:
            if any(ln in used_lines for ln in range(start, end + 1)):
                continue
            numbered = [f"{ln:4d}: {lines[ln - 1]}" for ln in range(start, end + 1)]
            block = f"### {rel_path}:{start}-{end} [{label}]\n" + "\n".join(numbered)
            if len(block) > budget:
                if budget < 400:
                    break
                block = block[:budget] + "\n# ... (truncated to symbol budget)"
            chunks.append(block)
            used_lines.update(range(start, end + 1))
            budget -= len(block) + 2
        return "\n\n".join(chunks)

    def _state_ref_paths(self, state: str, *, target: str | None = None) -> list[str]:
        """Return Git ref path(s) for `state`.

        For `target is None` or `"gpu_inkling_sft"`, maintains BOTH backward-compatible
        `refs/autoresearch/<state>` AND mirrored `refs/autoresearch/gpu_inkling_sft/<state>`.
        For any other target, maintains strictly isolated `refs/autoresearch/<target>/<state>`.
        """
        if target is None or target == "gpu_inkling_sft":
            return [f"refs/autoresearch/{state}", f"refs/autoresearch/gpu_inkling_sft/{state}"]
        safe_t = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(target)).strip("_")
        if not safe_t:
            raise ValueError(f"Invalid target ref name: {target!r}")
        return [f"refs/autoresearch/{safe_t}/{state}"]

    def ensure_state_refs(
        self,
        baseline_sha: str,
        champion_sha: str,
        *,
        target: str | None = None,
    ) -> dict[str, str]:
        refs: dict[str, str] = {}
        for name, default_sha in (
            ("baseline", baseline_sha),
            ("champion", champion_sha),
            ("provisional", champion_sha),
        ):
            ref_paths = self._state_ref_paths(name, target=target)
            existing_sha: str | None = None
            for rp in ref_paths:
                cur = self._git("rev-parse", "--verify", rp, check=False)
                if cur.returncode == 0 and cur.stdout.strip():
                    existing_sha = cur.stdout.strip()
                    break
            sha_val = existing_sha or self.resolve_sha(default_sha)
            for rp in ref_paths:
                cur = self._git("rev-parse", "--verify", rp, check=False)
                if cur.returncode != 0 or cur.stdout.strip() != sha_val:
                    self._git("update-ref", rp, sha_val)
            refs[name] = sha_val
        return refs

    def promote_ref(self, state: str, commit_sha: str, *, target: str | None = None) -> str:
        if state not in ("provisional", "champion"):
            raise ValueError(f"Cannot promote immutable or invalid ref: {state}")
        resolved = self.resolve_sha(commit_sha)
        for rp in self._state_ref_paths(state, target=target):
            self._git("update-ref", rp, resolved)
        return resolved

    @contextlib.contextmanager
    def named_worktree(
        self,
        base_ref: str,
        slug: str,
        *,
        keep_branch: bool = True,
        overwrite_branch: bool = False,
    ) -> Iterator[tuple[Path, str]]:
        """Create named branch `ar/<slug>` in `<repo>.wt/ar-<slug>`.

        Refuses to delete an existing branch with the same slug unless `overwrite_branch=True`!
        Keeps the candidate branch alive by default so `patch_commit` remains reachable for T1/T2!
        """
        self.wt_root.mkdir(parents=True, exist_ok=True)
        safe_slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", slug).strip("-")
        branch = f"ar/{safe_slug}"
        wt_path = self.wt_root / f"ar-{safe_slug}"

        branch_exists = self._git("rev-parse", "--verify", f"refs/heads/{branch}", check=False).returncode == 0
        if branch_exists and not overwrite_branch:
            raise FileExistsError(
                f"Candidate branch `{branch}` already exists — refusing to silently delete it (pass overwrite_branch=True or use a fresh slug)."
            )
        if wt_path.exists():
            if not overwrite_branch:
                raise FileExistsError(f"Worktree `{wt_path}` already exists.")
            self._git("worktree", "remove", "--force", str(wt_path), check=False)
            shutil.rmtree(wt_path, ignore_errors=True)
        if overwrite_branch:
            self._git("worktree", "prune", check=False)
        if branch_exists and overwrite_branch:
            self._git("branch", "-D", branch, check=False)

        self._git("worktree", "add", "-b", branch, str(wt_path), base_ref)
        try:
            yield wt_path, branch
        finally:
            self._git("worktree", "remove", "--force", str(wt_path), check=False)
            shutil.rmtree(wt_path, ignore_errors=True)
            if not keep_branch:
                self._git("branch", "-D", branch, check=False)

    def apply_patch(self, wt_path: Path, patch_file: Path) -> tuple[bool, str]:
        res = self._git("apply", "--check", str(patch_file), cwd=wt_path, check=False)
        if res.returncode != 0:
            return False, res.stderr.strip()
        res2 = self._git("apply", str(patch_file), cwd=wt_path, check=False)
        return res2.returncode == 0, res2.stderr.strip()

    def commit_all(self, wt_path: Path, message: str) -> str:
        self._git("add", "-A", cwd=wt_path)
        self._git("-c", "commit.gpgsign=false", "commit", "-m", message, cwd=wt_path)
        return self._git("rev-parse", "HEAD", cwd=wt_path).stdout.strip()

    def inspect_worktree_diff(
        self,
        wt_path: Path,
        commit_message: str = "",
        *,
        base_ref: str | None = None,
        policy_cfg: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        # Mark untracked newly-added files intent-to-add so both `--name-only` and `git diff`
        # inspect added files as well as modified files before committing.
        self._git("add", "-N", "-A", cwd=wt_path)
        diff_args = [base_ref] if base_ref else []
        files = [
            f.strip()
            for f in self._git("diff", "--name-only", *diff_args, cwd=wt_path).stdout.splitlines()
            if f.strip()
        ]
        diff_text = self._git("diff", *diff_args, cwd=wt_path).stdout
        ok, violations = lint_patch(diff_text, changed_files=files, commit_message=commit_message, cfg=policy_cfg)
        ast_violations = check_python_ast_conventions(wt_path, files)
        if ast_violations:
            for av in ast_violations:
                if av not in violations:
                    violations.append(av)
            ok = False
        return {
            "changed_files": files,
            "diff_lines": len(diff_text.splitlines()),
            "linter_ok": ok,
            "violations": violations,
            "diff_text": diff_text,
        }

    def combine_branches(
        self,
        base_ref: str,
        candidate_branches: list[str],
        combined_slug: str,
        *,
        overwrite_branch: bool = True,
        policy_cfg: dict[str, Any] | None = None,
        verify_worktree_fn: Callable[[Path, list[str]], tuple[bool, list[str], dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """GEPA Combine operation: cherry-pick compatible candidate branches onto `ar/combine_<slug>`.

        Starts from `base_ref`, resolves each candidate branch's commit range vs
        `merge-base(base_ref, branch)`, and cherry-picks cleanly. If any candidate hits a
        merge conflict, ONLY that candidate's cherry-pick is aborted (and rolled back if
        multi-commit), exact conflicting files are recorded in `skipped_conflicts`, and
        stacking continues with the remaining compatible branches. Runs `inspect_worktree_diff`
        (full `lint_patch` + AST convention check) on the combined diff vs `base_ref`.
        """
        base_commit = self.resolve_sha(base_ref)
        candidates = [str(b).strip() for b in (candidate_branches or []) if str(b).strip()]
        slug = f"combine_{combined_slug}"
        safe_branch = f"ar/{re.sub(r'[^a-zA-Z0-9._-]+', '-', slug).strip('-')}"

        applied_branches: list[str] = []
        skipped_conflicts: list[dict[str, Any]] = []
        keep_branch = False

        try:
            with self.named_worktree(
                base_commit,
                slug,
                keep_branch=True,
                overwrite_branch=overwrite_branch,
            ) as (wt_path, branch):
                safe_branch = branch
                for cand_ref in candidates:
                    rev = self._git("rev-parse", f"{cand_ref}^{{commit}}", check=False)
                    if rev.returncode != 0 or not rev.stdout.strip():
                        skipped_conflicts.append(
                            {
                                "branch": cand_ref,
                                "commit": "",
                                "conflicting_files": [],
                                "reason": f"unresolved_ref: {(rev.stderr or '').strip()[:200]}",
                            }
                        )
                        continue
                    cand_sha = rev.stdout.strip()
                    mb = self._git("merge-base", base_commit, cand_sha, check=False)
                    if mb.returncode != 0 or not mb.stdout.strip():
                        skipped_conflicts.append(
                            {
                                "branch": cand_ref,
                                "commit": cand_sha,
                                "conflicting_files": [],
                                "reason": f"no_merge_base: {(mb.stderr or '').strip()[:200]}",
                            }
                        )
                        continue
                    mb_sha = mb.stdout.strip()
                    rev_list = self._git("rev-list", "--reverse", f"{mb_sha}..{cand_sha}", check=False)
                    commits = [c.strip() for c in rev_list.stdout.splitlines() if c.strip()]
                    if not commits:
                        continue

                    pre_head = self._git("rev-parse", "HEAD", cwd=wt_path).stdout.strip()
                    branch_ok = True
                    for c_sha in commits:
                        cp = self._git(
                            "-c", "commit.gpgsign=false",
                            "-c", "user.name=AutoResearch",
                            "-c", "user.email=ar@local",
                            "cherry-pick",
                            c_sha,
                            cwd=wt_path,
                            check=False,
                        )
                        if cp.returncode == 0:
                            continue

                        # Collect exact conflicting files BEFORE aborting cherry-pick
                        conf_u = self._git("diff", "--name-only", "--diff-filter=U", cwd=wt_path, check=False)
                        conf_files = {f.strip() for f in conf_u.stdout.splitlines() if f.strip()}
                        st_out = self._git("status", "--porcelain", cwd=wt_path, check=False).stdout
                        for sln in st_out.splitlines():
                            if len(sln) >= 4 and sln[:2] in ("UU", "AA", "DD", "AU", "UA", "DU", "UD"):
                                conf_files.add(sln[3:].strip())

                        combined_err = f"{cp.stdout}\n{cp.stderr}"
                        if not conf_files and (
                            "cherry-pick is now empty" in combined_err.lower()
                            or "nothing to commit" in combined_err.lower()
                        ):
                            self._git("cherry-pick", "--skip", cwd=wt_path, check=False)
                            continue

                        self._git("cherry-pick", "--abort", cwd=wt_path, check=False)
                        cur_head = self._git("rev-parse", "HEAD", cwd=wt_path, check=False).stdout.strip()
                        if cur_head and cur_head != pre_head:
                            self._git("reset", "--hard", pre_head, cwd=wt_path, check=False)
                        self._git("clean", "-fd", cwd=wt_path, check=False)
                        skipped_conflicts.append(
                            {
                                "branch": cand_ref,
                                "commit": c_sha,
                                "conflicting_files": sorted(conf_files),
                                "reason": (cp.stderr or cp.stdout or "cherry_pick_conflict").strip()[:300],
                            }
                        )
                        branch_ok = False
                        break

                    if branch_ok:
                        applied_branches.append(cand_ref)

                combined_commit = self._git("rev-parse", "HEAD", cwd=wt_path).stdout.strip()
                combined_msgs = self._git(
                    "log", "--format=%B", f"{base_commit}..HEAD", cwd=wt_path, check=False
                ).stdout.strip()
                diff_info = self.inspect_worktree_diff(
                    wt_path,
                    commit_message=combined_msgs,
                    base_ref=base_commit,
                    policy_cfg=policy_cfg,
                )

                static_ok = True
                static_errs: list[str] = []
                static_details: dict[str, Any] = {}
                if verify_worktree_fn is not None and diff_info["changed_files"]:
                    static_ok, static_errs, static_details = verify_worktree_fn(wt_path, diff_info["changed_files"])

                ok = bool(applied_branches) and bool(diff_info["linter_ok"]) and diff_info["diff_lines"] > 0 and static_ok
                keep_branch = ok

                return {
                    "ok": ok,
                    "combined_branch": branch,
                    "combined_commit": combined_commit,
                    "base_commit": base_commit,
                    "applied_branches": applied_branches,
                    "skipped_conflicts": skipped_conflicts,
                    "changed_files": diff_info["changed_files"],
                    "diff_lines": diff_info["diff_lines"],
                    "linter_ok": diff_info["linter_ok"],
                    "violations": diff_info["violations"],
                    "diff_text": diff_info["diff_text"],
                    "static_verify_ok": static_ok,
                    "static_verify_errors": static_errs,
                    "static_verify_details": static_details,
                }
        finally:
            if not keep_branch:
                self._git("branch", "-D", safe_branch, check=False)

    def combine_drop_one_ablations(
        self,
        base_ref: str,
        applied_branches: list[str],
        combined_slug: str,
        *,
        overwrite_branch: bool = True,
        policy_cfg: dict[str, Any] | None = None,
        verify_worktree_fn: Callable[[Path, list[str]], tuple[bool, list[str], dict[str, Any]]] | None = None,
    ) -> list[dict[str, Any]]:
        """Build leave-one-out `(N-1)` ablation branches `ar/combine_<slug>_drop_<idx>` for `len >= 2`."""
        if len(applied_branches) < 2:
            return []
        ablations: list[dict[str, Any]] = []
        for idx, dropped in enumerate(applied_branches):
            subset = [b for j, b in enumerate(applied_branches) if j != idx]
            drop_res = self.combine_branches(
                base_ref,
                subset,
                f"{combined_slug}_drop_{idx}",
                overwrite_branch=overwrite_branch,
                policy_cfg=policy_cfg,
                verify_worktree_fn=verify_worktree_fn,
            )
            ablations.append(
                {
                    "drop_index": idx,
                    "dropped_branch": dropped,
                    "kept_branches": subset,
                    **drop_res,
                }
            )
        return ablations
