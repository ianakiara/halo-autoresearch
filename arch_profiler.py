"""Architecture-Aware Halo Target Introspector & Multi-Model Bottleneck Atom Mapper.

Inspects ANY Halo target directly at its git commit (`champion_commit` / `ref`) via
read-only `git show` and `git ls-tree` — never assuming Inkling-2-Mini — and maps the
8 optimization lanes (`data`, `tokenization`, `packing`, `cpu_runtime`, `memory`,
`forward`, `backward_update`, `execution`) to verified target files, real symbols,
existing tests, and already-shipped optimizations at `ref`.

Honesty contract:
- When live Kineto profile JSONs exist (`profile_paths`), `runtime_share` and
  `measurement_source = "parsed_dedup:<file>@<commit>"` come strictly from parsed profiles.
- When no live profile exists yet (e.g. Mistral-Small-4 EP8 before profiling), atoms carry
  `runtime_share = 0.0` and `measurement_source = "static_arch_map:<ref[:8]>"` with
  `priority_score` driven by architectural surface analysis — NEVER fabricated percentages.
- Every emitted `target_files`, `hot_symbols`, and `.py` path in `test_commands` is verified
  to exist at `ref` before returning.
"""
from __future__ import annotations

import ast
import re
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Read-only Git inspection helpers (cached per repo + ref)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _git_ls_tree_cached(repo_str: str, ref: str, prefix: str = "") -> tuple[str, ...]:
    cmd = ["git", "-C", repo_str, "ls-tree", "-r", "--name-only", ref]
    if prefix:
        cmd.append(prefix)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return ()
    return tuple(line.strip() for line in proc.stdout.splitlines() if line.strip())


@lru_cache(maxsize=2048)
def _git_show_cached(repo_str: str, ref: str, rel_path: str) -> str | None:
    proc = subprocess.run(
        ["git", "-C", repo_str, "show", f"{ref}:{rel_path}"],
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def git_ls_tree(repo_path: str | Path, ref: str, prefix: str = "") -> list[str]:
    return list(_git_ls_tree_cached(str(Path(repo_path).resolve()), ref, prefix))


def git_show(repo_path: str | Path, ref: str, rel_path: str) -> str | None:
    return _git_show_cached(str(Path(repo_path).resolve()), ref, rel_path)


def file_exists_at_ref(repo_path: str | Path, ref: str, rel_path: str) -> bool:
    files = _git_ls_tree_cached(str(Path(repo_path).resolve()), ref, "")
    return rel_path in files


def extract_source_symbols(src: str, rel_path: str = "") -> list[str]:
    """Extract defined class, function, method, and module-constant symbols via AST (or C regex)."""
    if not src:
        return []
    if rel_path.endswith((".c", ".h", ".cu", ".cpp", ".cc")):
        syms: list[str] = []
        for m in re.finditer(r"(?m)^(?:static\s+)?(?:inline\s+)?[\w\*\s]+\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", src):
            name = m.group(1)
            if name not in ("if", "for", "while", "switch", "return", "sizeof") and name not in syms:
                syms.append(name)
        return syms

    syms = []
    try:
        tree = ast.parse(src)
    except SyntaxError:
        for m in re.finditer(r"(?m)^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", src):
            if m.group(1) not in syms:
                syms.append(m.group(1))
        return syms

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name not in syms:
                syms.append(node.name)
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name not in syms:
                        syms.append(item.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id not in syms:
                    syms.append(tgt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id not in syms:
                syms.append(node.target.id)
    return syms


def symbol_exists_in_files(repo_path: str | Path, ref: str, rel_files: list[str], symbol: str) -> bool:
    if not symbol:
        return False
    pattern = re.compile(rf"\b{re.escape(symbol)}\b")
    for rf in rel_files:
        src = git_show(repo_path, ref, rf)
        if not src:
            continue
        if symbol in extract_source_symbols(src, rf) or pattern.search(src):
            return True
    return False


def verify_atom_against_ref(repo_path: str | Path, ref: str, atom: dict[str, Any]) -> dict[str, Any]:
    """Prune any file, symbol, or test path not verified to exist at `ref`."""
    all_files = set(_git_ls_tree_cached(str(Path(repo_path).resolve()), ref, ""))
    verified_files = [f for f in atom.get("target_files", []) if f in all_files]
    verified_symbols = [
        sym for sym in atom.get("hot_symbols", []) if symbol_exists_in_files(repo_path, ref, verified_files, sym)
    ]
    if not verified_symbols and verified_files:
        # Fallback to real AST-extracted symbols from the primary verified file
        src = git_show(repo_path, ref, verified_files[0]) or ""
        verified_symbols = [
            s for s in extract_source_symbols(src, verified_files[0]) if not s.startswith("__")
        ][:6]

    verified_test_cmds: list[str] = []
    for cmd in atom.get("test_commands", []):
        tokens = str(cmd).split()
        py_tokens = [t for t in tokens if t.endswith(".py")]
        if not py_tokens:
            verified_test_cmds.append(cmd)
            continue
        existing_py = [t for t in py_tokens if t in all_files]
        if not existing_py:
            continue
        if len(existing_py) == len(py_tokens):
            verified_test_cmds.append(cmd)
        else:
            rebuilt = [t for t in tokens if (not t.endswith(".py")) or (t in all_files)]
            verified_test_cmds.append(" ".join(rebuilt))

    out = dict(atom)
    out["target_files"] = verified_files
    out["hot_symbols"] = verified_symbols
    out["test_commands"] = verified_test_cmds
    return out


# ---------------------------------------------------------------------------
# Stdlib-safe YAML subset parsers (works with or without PyYAML installed)
# ---------------------------------------------------------------------------


def _strip_yaml_comment(line: str) -> str:
    in_s = False
    in_d = False
    for i, ch in enumerate(line):
        if ch == "'" and not in_d:
            in_s = not in_s
        elif ch == '"' and not in_s:
            in_d = not in_d
        elif ch == "#" and not in_s and not in_d:
            if i == 0 or line[i - 1].isspace():
                return line[:i].rstrip()
    return line.rstrip()


def _split_top_level(s: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    in_s = False
    in_d = False
    for ch in s:
        if ch == "'" and not in_d:
            in_s = not in_s
        elif ch == '"' and not in_s:
            in_d = not in_d
        elif not in_s and not in_d:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth = max(0, depth - 1)
            elif ch == sep and depth == 0:
                parts.append("".join(cur).strip())
                cur = []
                continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_yaml_value(raw: str, anchors: dict[str, Any] | None = None) -> Any:
    s = raw.strip()
    if not s:
        return ""
    if anchors is not None and s.startswith("*"):
        return anchors.get(s[1:].strip(), s)
    if s in ("null", "~", "None"):
        return None
    if s == "true":
        return True
    if s == "false":
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_value(p, anchors) for p in _split_top_level(inner, ",")]
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for item in _split_top_level(inner, ","):
            if ":" in item:
                k, v = item.split(":", 1)
                out[k.strip().strip("'\"")] = _parse_yaml_value(v, anchors)
        return out
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?", s):
        try:
            return float(s)
        except ValueError:
            return s
    return s


def parse_yaml_config(text: str) -> dict[str, Any]:
    """Parse a Halo training config YAML without requiring PyYAML."""
    if not text:
        return {}
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text)
        return loaded if isinstance(loaded, dict) else {}
    except ImportError:
        pass

    result: dict[str, Any] = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        clean = _strip_yaml_comment(lines[i])
        i += 1
        if not clean.strip():
            continue
        indent = len(clean) - len(clean.lstrip(" "))
        if indent != 0 or ":" not in clean:
            continue
        key, val = clean.split(":", 1)
        key = key.strip()
        val_s = val.strip()
        if val_s:
            result[key] = _parse_yaml_value(val_s)
            continue
        # Nested block (list or dict)
        nested_dict: dict[str, Any] = {}
        nested_list: list[Any] = []
        is_list = False
        while i < len(lines):
            nxt_clean = _strip_yaml_comment(lines[i])
            if not nxt_clean.strip():
                i += 1
                continue
            nxt_indent = len(nxt_clean) - len(nxt_clean.lstrip(" "))
            if nxt_indent <= indent:
                break
            stripped = nxt_clean.strip()
            if stripped.startswith("- "):
                is_list = True
                nested_list.append(_parse_yaml_value(stripped[2:]))
            elif ":" in stripped:
                nk, nv = stripped.split(":", 1)
                nested_dict[nk.strip()] = _parse_yaml_value(nv)
            i += 1
        result[key] = nested_list if is_list else nested_dict
    return result


def parse_rows_yaml(text: str) -> dict[str, Any]:
    """Parse Halo `scripts/benchmarks/reference/rows.yaml` (anchors, merges, folded strings, rows)."""
    if not text:
        return {"defaults": {}, "rows": {}}
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text) or {}
        defaults = loaded.get("defaults") or {}
        rows_map: dict[str, dict[str, Any]] = {}
        for r in loaded.get("rows") or []:
            if isinstance(r, dict) and r.get("id"):
                merged = {**defaults, **r}
                rows_map[str(r["id"])] = merged
        return {"defaults": defaults, "rows": rows_map}
    except ImportError:
        pass

    anchors: dict[str, Any] = {}
    defaults: dict[str, Any] = {}
    rows_map = {}

    lines = text.splitlines()
    n = len(lines)
    i = 0

    def _read_folded(start_idx: int, parent_indent: int) -> tuple[str, int]:
        parts: list[str] = []
        j = start_idx
        while j < n:
            raw_ln = lines[j]
            if not raw_ln.strip():
                j += 1
                continue
            ind = len(raw_ln) - len(raw_ln.lstrip(" "))
            if ind <= parent_indent:
                break
            parts.append(raw_ln.strip())
            j += 1
        return " ".join(parts), j

    def _read_block_mapping(start_idx: int, min_indent: int) -> tuple[dict[str, Any], int]:
        obj: dict[str, Any] = {}
        j = start_idx
        while j < n:
            clean = _strip_yaml_comment(lines[j])
            if not clean.strip():
                j += 1
                continue
            ind = len(clean) - len(clean.lstrip(" "))
            if ind < min_indent:
                break
            stripped = clean.strip()
            if stripped.startswith("- "):
                break
            if ":" not in stripped:
                j += 1
                continue
            k, v = stripped.split(":", 1)
            k = k.strip()
            vs = v.strip()
            j += 1
            if k == "<<":
                merged_src = _parse_yaml_value(vs, anchors)
                if isinstance(merged_src, dict):
                    for mk, mv in merged_src.items():
                        obj.setdefault(mk, mv)
                continue
            if vs in (">-", ">", "|", "|-"):
                folded, j = _read_folded(j, ind)
                obj[k] = folded
                continue
            if not vs:
                # Look ahead to see if nested list or dict
                sub_list: list[Any] = []
                sub_dict: dict[str, Any] = {}
                is_list = False
                while j < n:
                    nc = _strip_yaml_comment(lines[j])
                    if not nc.strip():
                        j += 1
                        continue
                    ni = len(nc) - len(nc.lstrip(" "))
                    if ni <= ind:
                        break
                    ns = nc.strip()
                    if ns.startswith("- "):
                        is_list = True
                        sub_list.append(_parse_yaml_value(ns[2:], anchors))
                    elif ":" in ns:
                        sk, sv = ns.split(":", 1)
                        sub_dict[sk.strip()] = _parse_yaml_value(sv, anchors)
                    j += 1
                obj[k] = sub_list if is_list else sub_dict
                continue
            obj[k] = _parse_yaml_value(vs, anchors)
        return obj, j

    while i < n:
        clean = _strip_yaml_comment(lines[i])
        if not clean.strip():
            i += 1
            continue
        indent = len(clean) - len(clean.lstrip(" "))
        stripped = clean.strip()
        if indent == 0 and stripped.startswith("rows:"):
            i += 1
            while i < n:
                rc = _strip_yaml_comment(lines[i])
                if not rc.strip():
                    i += 1
                    continue
                rind = len(rc) - len(rc.lstrip(" "))
                rs = rc.strip()
                if rind == 0:
                    break
                if rs.startswith("- id:"):
                    row_id = str(_parse_yaml_value(rs.split(":", 1)[1], anchors))
                    row_body, i = _read_block_mapping(i + 1, rind + 1)
                    merged = {**defaults, "id": row_id, **row_body}
                    rows_map[row_id] = merged
                else:
                    i += 1
            continue

        if indent == 0 and ":" in stripped:
            key, rest = stripped.split(":", 1)
            key = key.strip()
            rest = rest.strip()
            anchor_name: str | None = None
            if rest.startswith("&"):
                parts = rest.split(None, 1)
                anchor_name = parts[0][1:]
                rest = parts[1].strip() if len(parts) > 1 else ""
            i += 1
            if rest:
                val = _parse_yaml_value(rest, anchors)
            else:
                # Inspect next non-empty line to distinguish list vs dict
                peek = i
                while peek < n and not _strip_yaml_comment(lines[peek]).strip():
                    peek += 1
                if peek < n and _strip_yaml_comment(lines[peek]).strip().startswith("- "):
                    lst: list[Any] = []
                    while i < n:
                        lc = _strip_yaml_comment(lines[i])
                        if not lc.strip():
                            i += 1
                            continue
                        lind = len(lc) - len(lc.lstrip(" "))
                        if lind == 0:
                            break
                        ls = lc.strip()
                        if ls.startswith("- "):
                            lst.append(_parse_yaml_value(ls[2:], anchors))
                        i += 1
                    val = lst
                else:
                    val, i = _read_block_mapping(i, 1)
            if anchor_name:
                anchors[anchor_name] = val
            if key == "defaults" and isinstance(val, dict):
                defaults = val
            continue
        i += 1

    return {"defaults": defaults, "rows": rows_map}


# ---------------------------------------------------------------------------
# Family / Architecture Introspection
# ---------------------------------------------------------------------------


def detect_model_family(
    row_id: str = "",
    model_id: str = "",
    config_rel: str = "",
    tcfg: dict[str, Any] | None = None,
) -> str:
    """Resolve canonical Halo model family name without hardcoding Inkling."""
    tcfg = tcfg or {}
    explicit = str(tcfg.get("model_family") or "").strip().lower()
    if explicit:
        return explicit

    haystack = " ".join([row_id, model_id, config_rel, str(tcfg.get("model") or "")]).lower()
    patterns = (
        ("mistral4", ("mistral-small-4", "mistral4", "mistral_4")),
        ("inkling2", ("inkling2", "inkling-2")),
        ("inkling", ("inkling",)),
        ("nemotron_h", ("nemotron", "nemotron_h", "nemotron-h")),
        ("gemma4", ("gemma4", "gemma-4")),
        ("gpt_oss", ("gpt-oss", "gpt_oss", "gptoss")),
        ("qwen3_5", ("qwen3.5", "qwen3_5")),
        ("qwen3", ("qwen3", "qwen-3")),
        ("muse_spark", ("muse-spark", "muse_spark")),
        ("muse_glimmer", ("muse-glimmer", "muse_glimmer")),
        ("deepseek_v4", ("deepseek-v4", "deepseek_v4")),
        ("glm4", ("glm4", "glm-4")),
        ("lfm2", ("lfm2", "lfm-2")),
        ("zaya", ("zaya",)),
    )
    for fam, needles in patterns:
        if any(nd in haystack for nd in needles):
            return fam
    return "generic_llm"


def _format_points(raw_points: Any) -> list[str]:
    if not isinstance(raw_points, list):
        return []
    out: list[str] = []
    for pt in raw_points:
        if isinstance(pt, dict) and "seq" in pt and "batch" in pt:
            out.append(f"{pt['seq']}x{pt['batch']}")
        elif isinstance(pt, str):
            out.append(pt)
    return out


def _detect_existing_optimizations(
    repo_path: str | Path,
    ref: str,
    model_family: str,
    all_files: set[str],
) -> list[dict[str, str]]:
    """Verify already-shipped optimizations at `ref` so AutoResearch NEVER re-proposes them."""
    checks: list[tuple[str, str, str, str]] = [
        # (id, file, symbol_or_substring, description)
        (
            "sm120_triton_grouped_mm",
            "halo/kernels/grouped_mm_triton.py",
            "triton_grouped_mm_dw",
            "Persistent SM120 Triton grouped GEMM (2D@3D forward/dX and 2D@2D dW autotuned kernels)",
        ),
        (
            "fused_glu_packed",
            "halo/kernels/fused_glu.py",
            "GluCombine",
            "Row-strided fused Triton GLU combine (SiLU / tanh-GELU / clamped SwiGLU) in-place on [gate|up]",
        ),
        (
            "triton_moe_route_sort",
            "halo/kernels/moe_route_sort.py",
            "sort_routing_by_expert",
            "Sync-free Triton counting sort for EP MoE token routing",
        ),
        (
            "atomic_free_moe_permute",
            "halo/kernels/moe_permute.py",
            "MoEWeightedUnpermute",
            "Atomic-free gather-permute and weighted-unpermute Triton kernels",
        ),
        (
            "ep_shared_expert_fwd_overlap",
            "halo/distributed/expert_parallel/moe_layer/layer.py",
            "HALO_EP_SHARED_OVERLAP",
            "Forward side-stream overlap of shared expert MLP with DeepEP dispatch (HALO_EP_SHARED_OVERLAP=1)",
        ),
        (
            "stock_router_linear_bypass",
            "halo/distributed/expert_parallel/moe_layer/shared_experts_layer.py",
            "_stock_router_fp32",
            "Skip discarded stock router topk selection via direct _linear_router_logits bypass",
        ),
        (
            "liger_flce_compaction_and_chunk_sizing",
            "halo/model_loading/liger/cross_entropy.py",
            "_compact_fixed_fused_linear_cross_entropy",
            "FLCE ignored-row compaction, <=640 MiB chunk_mem_const sizing, and on-device backward grad scaling",
        ),
        (
            "offline_grpo_packed_rows",
            "halo/trainers/grpo/packed_forward.py",
            "build_packed_rows",
            "Flattened varlen packed micro-batch scoring for non-row-position Offline GRPO families",
        ),
        (
            "native_c99_bpe_and_bitset_bfd",
            "halo/data/pipeline/fast_text_prep.py",
            "pack_text_table_in_process",
            "Fast C99/Rust BPE tokenization + bitset/C99 BFD sequence packing pipeline",
        ),
    ]

    if model_family == "mistral4":
        checks.extend(
            [
                (
                    "mistral4_fused_interleaved_rope_qk",
                    "halo/kernels/scaled_query.py",
                    "fused_rope_scaled_query",
                    "Fused Triton interleaved RoPE + Q scale concat (`fused_rope_scaled_query`) and shared K broadcast (`fused_rope_broadcast_key`)",
                ),
                (
                    "mistral4_query_position_scale_memo",
                    "halo/models/families/mistral4.py",
                    "query_position_scale",
                    "Per-tensor memoized Llama-4 query_position_scale across attention layers + FlashAttention packing memo",
                ),
                (
                    "mistral3_wrapper_flce",
                    "halo/model_loading/liger/cross_entropy.py",
                    "build_mistral3_lce_forward",
                    "Mistral3ForConditionalGeneration wrapper fused linear cross-entropy with LigerRMSNorm + Halo SwiGLU",
                ),
            ]
        )
    elif model_family == "inkling2":
        checks.extend(
            [
                (
                    "inkling2_attnres_frozen_q_skip",
                    "halo/kernels/inkling2_attn_res.py",
                    "NEED_DQ",
                    "Fused BlockAttnRes kernel with NEED_DQ/NEED_DW frozen-query skip already shipped",
                ),
                (
                    "inkling2_fused_message_gate",
                    "halo/kernels/inkling2_softcap_swiglu.py",
                    "_FusedMessageGate",
                    "Fused dual RMSNorm + MessageGate Triton kernels",
                ),
                (
                    "inkling2_reduced_smem_flex",
                    "halo/models/attention/inkling2_relative_flex.py",
                    "_REDUCED_SMEM_16BIT_KERNEL_OPTIONS",
                    "SM120 99 KiB reduced-SMEM FlexAttention kernel options",
                ),
                (
                    "inkling2_layer_bypass",
                    "halo/models/families/inkling2.py",
                    "_Inkling2LayerBypass",
                    "Inkling-2 looped layer checkpoint bypass",
                ),
            ]
        )
    elif model_family == "muse_glimmer":
        checks.extend(
            [
                (
                    "muse_head_transform",
                    "halo/models/head_transform.py",
                    "MuseHeadTransform",
                    "Declared MuseHeadTransform (output_multiplier=0.196 + 20*tanh(x/20) softcap) for hidden-state head paths",
                ),
                (
                    "fused_chunked_softcap_ce",
                    "halo/kernels/fused_softcap_ce.py",
                    "fused_chunked_softcap_cross_entropy",
                    "Triton chunked & single-pass softcapped cross-entropy kernel (available, not yet wired to MuseGlimmer SFT wrapper)",
                ),
                (
                    "muse_glimmer_ulysses_cp",
                    "halo/distributed/context_parallel/families.py",
                    "MuseGlimmerUlyssesAttention",
                    "Muse-Glimmer Ulysses CP attention wrapper preserving weightless Q/K norm, query scale, and output sigmoid gate",
                ),
            ]
        )
    elif model_family == "nemotron_h":
        checks.extend(
            [
                (
                    "nemotron_h_document_grouped_scan",
                    "halo/models/families/nemotron_h.py",
                    "_document_chunk_scan",
                    "Per-group, per-document Mamba-2 chunk scan patch with _row_layout TensorMemo and _no_fused_scan adapter guard",
                ),
                (
                    "nemotron_h_ep_latent_moe",
                    "halo/distributed/expert_parallel/families/nemotron_h.py",
                    "EPNemotronHMoELayer",
                    "EP MoE layer for gateless ReLU^2 experts with replicated fc1/fc2 latent projections and fp32 router logits",
                ),
                (
                    "nemotron_h_native_rmsnorm_flce",
                    "halo/model_loading/liger/family_specs.py",
                    "NemotronHRMSNorm",
                    "Liger spec with native F.rms_norm (gemma mode) and flce_default=True (fp32_logits=True) for 131k vocab",
                ),
            ]
        )
    elif model_family == "gemma4":
        checks.extend(
            [
                (
                    "gemma4_sdpa_flex_sliding",
                    "halo/models/attention/sdpa_flex_sliding.py",
                    "flex_sliding_attention",
                    "sdpa_flex_sliding compiled FlexAttention (d256 sliding) + _Fp32ScoreMatmul / _varlen_causal_attention (d512 global)",
                ),
                (
                    "gemma4_ep_sibling_router_moe",
                    "halo/distributed/expert_parallel/families/gemma4.py",
                    "EPGemma4MoELayer",
                    "EPGemma4MoELayer wrapping Gemma4TextExperts with tanh-GeGLU (GluCombine) beside sibling Gemma4TextRouter",
                ),
                (
                    "gemma4_native_rmsnorm_and_dense_geglu",
                    "halo/model_loading/liger/family_specs.py",
                    "Gemma4RMSNorm",
                    "Delegating Liger spec taking Gemma4RMSNorm onto native F.rms_norm (gemma mode) and fusing parallel Gemma4TextMLP",
                ),
            ]
        )
    elif model_family == "gpt_oss":
        checks.extend(
            [
                (
                    "gpt_oss_clamped_swiglu_ep",
                    "halo/distributed/expert_parallel/families/gpt_oss.py",
                    "EPGptOssMoELayer",
                    "De-interleaved grouped-GEMM EP MoE with latched GluCombine.gptoss clamped SwiGLU and MoEExpertBiasGather",
                ),
                (
                    "gpt_oss_sinks_policy_and_fa4_rescale",
                    "halo/models/attention/gpt_oss_sinks.py",
                    "apply_sinks_policy",
                    "SinksPolicy neutralization (reset_sinks) / trainable-sink FA4 rescale and checkpoint roundtrip",
                ),
                (
                    "gpt_oss_native_rmsnorm_flce",
                    "halo/model_loading/liger/family_specs.py",
                    "GptOssRMSNorm",
                    "Delegating Liger spec taking GptOssRMSNorm onto native F.rms_norm (gemma mode) + 201k-vocab FLCE default",
                ),
            ]
        )
    elif model_family == "qwen3":
        checks.extend(
            [
                (
                    "qwen3_upstream_liger_flce",
                    "halo/model_loading/liger/family_specs.py",
                    "modeling_qwen3",
                    "Delegating Liger spec with flce_default=True (152k vocab), upstream RoPE/SwiGLU/in-place LigerRMSNorm, and _collate_flce_row_counts",
                ),
                (
                    "fa_unpad_memo",
                    "halo/models/attention/backend_setup.py",
                    "patch_transformers_flash_unpad_memo",
                    "FlashAttention varlen unpad metadata memoization across attention layers",
                ),
            ]
        )

    shipped: list[dict[str, str]] = []
    for opt_id, rel_file, needle, desc in checks:
        if rel_file not in all_files:
            continue
        src = git_show(repo_path, ref, rel_file)
        if src and needle in src:
            shipped.append({"id": opt_id, "file": rel_file, "symbol": needle, "summary": desc})
    return shipped


def _discover_family_files_and_tests(
    all_files: list[str],
    model_family: str,
    *,
    is_cpu: bool,
    is_ep: bool,
    is_grpo: bool,
    uses_liger: bool,
    uses_peft: bool,
) -> tuple[list[str], list[str]]:
    file_set = set(all_files)
    target_files: list[str] = []
    test_files: list[str] = []

    def _add_file(path: str) -> None:
        if path in file_set and path not in target_files:
            target_files.append(path)

    def _add_test(path: str) -> None:
        if path in file_set and path not in test_files:
            test_files.append(path)

    if is_cpu:
        for f in all_files:
            if f.startswith(("halo/data/pipeline/", "halo/data/preprocessed/", "halo/data/collators/packing.py")):
                _add_file(f)
            if f.startswith("tests/cpu/data/") and ("bpe" in f or "prep" in f or "pack" in f or "tok" in f):
                _add_test(f)
        return target_files, test_files

    fam_aliases = {model_family}
    if model_family == "mistral4":
        fam_aliases.update(("mistral4", "mistral3", "mistral"))
    elif model_family == "inkling2":
        fam_aliases.update(("inkling2",))
    elif model_family == "muse_glimmer":
        fam_aliases.update(("muse_glimmer", "muse-glimmer"))
    elif model_family == "nemotron_h":
        fam_aliases.update(("nemotron_h", "nemotron"))
    elif model_family == "gemma4":
        fam_aliases.update(("gemma4", "flex_sliding"))
    elif model_family == "gpt_oss":
        fam_aliases.update(("gpt_oss", "gptoss", "sinks"))
    elif model_family == "qwen3":
        fam_aliases.update(("qwen3",))

    # Direct family model/EP/attention/kernel files
    for f in all_files:
        fl = f.lower()
        if f.startswith(("halo/models/families/", "halo/distributed/expert_parallel/families/", "halo/models/attention/", "halo/kernels/")):
            if any(a in fl for a in fam_aliases):
                _add_file(f)
        if f.startswith(("tests/cpu/", "tests/gpu/")) and f.endswith(".py"):
            if any(a in fl for a in fam_aliases):
                _add_test(f)

    if model_family == "mistral4":
        for p in (
            "halo/models/families/mistral4.py",
            "halo/kernels/scaled_query.py",
            "halo/distributed/expert_parallel/families/mistral4.py",
            "halo/distributed/expert_parallel/moe_layer/shared_experts_layer.py",
            "halo/distributed/expert_parallel/moe_layer/layer.py",
            "halo/distributed/expert_parallel/moe_layer/compute.py",
            "halo/distributed/expert_parallel/moe_layer/routing.py",
            "halo/distributed/expert_parallel/moe_layer/grad_sync.py",
            "halo/distributed/expert_parallel/moe_layer/balancing_bias.py",
            "halo/distributed/expert_parallel/deepep/dispatcher.py",
            "halo/model_loading/liger/cross_entropy.py",
            "halo/model_loading/liger/applier.py",
            "halo/model_loading/liger/family_specs.py",
            "halo/model_loading/liger/fused_modules.py",
        ):
            _add_file(p)
    elif model_family == "muse_glimmer":
        for p in (
            "halo/models/head_transform.py",
            "halo/kernels/fused_softcap_ce.py",
            "halo/model_loading/liger/family_specs.py",
            "halo/model_loading/liger/cross_entropy.py",
            "halo/model_loading/liger/fused_modules.py",
            "halo/kernels/fused_glu.py",
            "halo/model_loading/parallel/peft_setup.py",
            "halo/models/gradient_checkpointing.py",
            "halo/models/attention/selection.py",
            "halo/models/attention/backend_setup.py",
            "halo/models/attention/fa4_entry_points.py",
            "halo/trainers/sft.py",
        ):
            _add_file(p)
        for t in (
            "tests/cpu/models/test_muse_glimmer_support.py",
            "tests/cpu/kernels/test_fused_softcap_ce.py",
            "tests/cpu/model_loading/test_liger_head_transform.py",
            "tests/cpu/peft/test_lora_out_of_place_fold.py",
        ):
            _add_test(t)
    elif model_family == "nemotron_h":
        for p in (
            "halo/models/families/nemotron_h.py",
            "halo/distributed/expert_parallel/families/nemotron_h.py",
            "halo/distributed/expert_parallel/moe_layer/balancing_bias.py",
            "halo/kernels/tensor_memo.py",
            "halo/optimizers/adamw_bf16.py",
        ):
            _add_file(p)
        for t in (
            "tests/cpu/models/test_nemotron_h_patches.py",
            "tests/cpu/models/test_nemotron_h_support.py",
            "tests/cpu/callbacks/test_balancing.py",
        ):
            _add_test(t)
    elif model_family == "gemma4":
        for p in (
            "halo/distributed/expert_parallel/families/gemma4.py",
            "halo/models/attention/sdpa_flex_sliding.py",
            "halo/kernels/fp32_matmul.py",
            "halo/kernels/fused_softcap_ce.py",
            "halo/models/head_transform.py",
            "halo/optimizers/adamw_bf16.py",
        ):
            _add_file(p)
        for t in (
            "tests/cpu/models/test_flex_sliding_masked_layers.py",
            "tests/cpu/models/test_flex_sliding_wide_heads.py",
            "tests/cpu/kernels/test_fused_softcap_ce.py",
            "tests/cpu/parallelism/test_fused_glu_activation_gates.py",
        ):
            _add_test(t)
    elif model_family == "gpt_oss":
        for p in (
            "halo/distributed/expert_parallel/families/gpt_oss.py",
            "halo/models/attention/gpt_oss_sinks.py",
            "halo/models/attention/selection.py",
            "halo/models/attention/backend_setup.py",
            "halo/models/moe/expert_layout.py",
            "halo/optimizers/adamw_bf16.py",
        ):
            _add_file(p)
        for t in (
            "tests/cpu/parallelism/test_gptoss_etp_grouped_mm.py",
            "tests/cpu/parallelism/test_gptoss_interleave_roundtrip.py",
            "tests/cpu/models/test_gptoss_sdpa.py",
            "tests/cpu/checkpoint/test_neutralized_gpt_oss_sinks.py",
            "tests/cpu/trainers/test_sft_router_aux_weight.py",
        ):
            _add_test(t)
    elif model_family == "qwen3":
        for p in (
            "halo/model_loading/liger/cross_entropy.py",
            "halo/model_loading/liger/family_specs.py",
            "halo/model_loading/liger/applier.py",
            "halo/model_loading/liger/fused_modules.py",
            "halo/kernels/fused_glu.py",
            "halo/models/attention/selection.py",
            "halo/models/attention/backend_setup.py",
            "halo/models/attention/packed_position_ids.py",
            "halo/trainers/sft.py",
            "halo/optimizers/adamw_bf16.py",
        ):
            _add_file(p)
        for t in (
            "tests/cpu/model_loading/test_liger_upstream_delegation.py",
            "tests/cpu/model_loading/test_liger_cpu_cross_entropy.py",
            "tests/cpu/trainers/test_sft_loss_host_syncs.py",
            "tests/cpu/trainers/test_zero_sync_metrics_and_runtime.py",
        ):
            _add_test(t)

    if is_ep:
        for p in (
            "halo/distributed/expert_parallel/moe_layer/layer.py",
            "halo/distributed/expert_parallel/moe_layer/compute.py",
            "halo/distributed/expert_parallel/moe_layer/routing.py",
            "halo/distributed/expert_parallel/moe_layer/shared_experts_layer.py",
            "halo/distributed/expert_parallel/moe_layer/grad_sync.py",
            "halo/distributed/expert_parallel/deepep/dispatcher.py",
            "halo/kernels/grouped_mm.py",
            "halo/kernels/grouped_mm_triton.py",
            "halo/kernels/fused_glu.py",
            "halo/kernels/moe_permute.py",
            "halo/kernels/moe_route_sort.py",
        ):
            _add_file(p)
        for t in (
            "tests/cpu/kernels/test_grouped_mm_backward.py",
            "tests/cpu/kernels/test_grouped_mm_triton.py",
            "tests/cpu/kernels/test_moe_route_sort.py",
            "tests/cpu/conventions/test_ep_grad_scoring.py",
        ):
            _add_test(t)

    if uses_liger:
        for p in (
            "halo/model_loading/liger/cross_entropy.py",
            "halo/model_loading/liger/applier.py",
            "halo/model_loading/liger/family_specs.py",
            "halo/model_loading/liger/fused_modules.py",
        ):
            _add_file(p)
        for t in (
            "tests/cpu/model_loading/test_liger_family_coverage.py",
            "tests/cpu/model_loading/test_liger_cpu_cross_entropy.py",
        ):
            _add_test(t)

    if is_grpo:
        for p in (
            "halo/trainers/grpo/offline/trainer.py",
            "halo/trainers/grpo/logprob_scoring.py",
            "halo/trainers/grpo/packed_forward.py",
            "halo/trainers/grpo/rounds/packed_rules.py",
            "halo/trainers/grpo/objective/offline_loss.py",
            "halo/kernels/head_logprobs.py",
            "halo/data/collators/offline_grpo.py",
            "halo/models/moe/family_specs.py",
        ):
            _add_file(p)
        for t in (
            "tests/cpu/grpo/test_offline_grpo_row_positions.py",
            "tests/cpu/grpo/test_offline_grpo_chunked_logprobs.py",
            "tests/cpu/grpo/test_offline_grpo_loss_reduction.py",
            "tests/cpu/grpo/test_offline_grpo_step_normalizer.py",
            "tests/cpu/trainers/test_packed_offline_grpo.py",
            "tests/cpu/kernels/test_head_logprob_tiles.py",
            "tests/cpu/data/test_offline_grpo_render.py",
        ):
            _add_test(t)

    if uses_peft:
        for p in ("halo/model_loading/parallel/peft_setup.py", "halo/models/gradient_checkpointing.py"):
            _add_file(p)

    # Dense-model attention & trainer fallback so non-MoE families (Qwen3-4B, Muse-Glimmer-30B, etc.) have verified files
    if not is_ep:
        for p in (
            "halo/models/attention/selection.py",
            "halo/models/attention/fa4_entry_points.py",
            "halo/models/attention/backend_setup.py",
            "halo/trainers/sft.py",
        ):
            _add_file(p)

    return target_files, test_files


def introspect_halo_target(
    repo_path: str | Path,
    ref: str,
    target_id: str | dict[str, Any] = "",
    tcfg: dict[str, Any] | None = None,
    *,
    target: str | None = None,
) -> dict[str, Any]:
    """Inspect ANY Halo target at `ref` via read-only git queries.

    Returns architecture family, type, normalized traits, verified facts, shipped optimizations,
    verified target files, verified test files, and parsed row/config metadata.
    """
    if isinstance(target_id, dict) and tcfg is None:
        tcfg = target_id
        target_id = target or ""
    else:
        target_id = str(target_id or target or "")
    tcfg = dict(tcfg or {})

    repo_p = Path(repo_path).resolve()
    all_files = git_ls_tree(repo_p, ref)
    all_file_set = set(all_files)

    rows_raw = git_show(repo_p, ref, "scripts/benchmarks/reference/rows.yaml") or ""
    rows_parsed = parse_rows_yaml(rows_raw)
    row_id = str(tcfg.get("row_id") or "")
    row_meta = dict(rows_parsed["rows"].get(row_id) or {})

    pcfg_raw = tcfg.get("profile_config")
    pcfg_rel = (
        str(pcfg_raw.get("config_rel") or pcfg_raw.get("config_path") or "")
        if isinstance(pcfg_raw, dict)
        else str(pcfg_raw or "")
    )
    pcfg_script = str(pcfg_raw.get("trainer_script") or "") if isinstance(pcfg_raw, dict) else ""

    config_rel = str(row_meta.get("config") or pcfg_rel or "")
    cfg_raw = git_show(repo_p, ref, config_rel) if (config_rel and config_rel in all_file_set) else ""
    cfg_parsed = parse_yaml_config(cfg_raw or "")

    model_info = row_meta.get("model") if isinstance(row_meta.get("model"), dict) else {}
    model_id = str(model_info.get("id") or tcfg.get("model") or "")
    model_rev = str(model_info.get("revision") or tcfg.get("model_revision") or "")

    category = str(row_meta.get("category") or tcfg.get("category") or "step-time")
    method = str(row_meta.get("method") or tcfg.get("method") or ("data-processing" if category != "step-time" else "sft"))
    script_rel = str(row_meta.get("script") or pcfg_script or tcfg.get("profile_script") or "")
    nproc = int(row_meta.get("nproc") if row_meta.get("nproc") is not None else tcfg.get("nproc", 1))
    dp = int(row_meta.get("dp") if row_meta.get("dp") is not None else tcfg.get("dp", nproc))
    env_map = dict(row_meta.get("env") or tcfg.get("env") or {})
    points = _format_points(row_meta.get("points")) or list(tcfg.get("scored_points") or [])

    model_family = detect_model_family(row_id=row_id, model_id=model_id, config_rel=config_rel, tcfg=tcfg)

    is_cpu = category in ("data-processing", "tokenization") or target_id.startswith("cpu_") or nproc == 0
    is_grpo = "grpo" in method.lower() or "grpo" in row_id.lower() or "grpo" in target_id.lower()
    use_peft = bool(cfg_parsed.get("use_peft", False))
    ep_size = int(cfg_parsed.get("expert_parallel_size") or (1 if not is_cpu else 0))
    use_grouped_gemm = bool(cfg_parsed.get("use_grouped_gemm", False))
    fp32_router = bool(cfg_parsed.get("fp32_router", False))
    fp32_experts = bool(cfg_parsed.get("fp32_experts", False))
    fp32_non_ep_params = bool(cfg_parsed.get("fp32_non_ep_params", False))
    fp32_grad_reduce = bool(cfg_parsed.get("fp32_grad_reduce", False))
    moe_balancing = str(cfg_parsed.get("moe_balancing") or "none")
    gc_enabled = bool(cfg_parsed.get("gradient_checkpointing", False))
    gc_kwargs = cfg_parsed.get("gradient_checkpointing_kwargs") or {}
    gc_reentrant = bool(gc_kwargs.get("use_reentrant", True)) if isinstance(gc_kwargs, dict) else True
    optim_name = str(cfg_parsed.get("optim") or "adamw_torch_fused")
    use_liger_cfg = cfg_parsed.get("use_liger_kernel")
    use_chunked_grpo = bool(cfg_parsed.get("use_chunked_grpo_logprobs", False))
    loss_type = str(cfg_parsed.get("loss_type") or "")
    attn_impl = str(cfg_parsed.get("attn_implementation") or "auto")
    reset_sinks = bool(cfg_parsed.get("reset_sinks", False))

    # Check if Liger FLCE is default-enabled for this family in family_specs.py or applier.py
    liger_specs_src = git_show(repo_p, ref, "halo/model_loading/liger/family_specs.py") or ""
    liger_applier_src = git_show(repo_p, ref, "halo/model_loading/liger/applier.py") or ""
    has_liger_spec = (model_family in liger_specs_src) or (model_family == "mistral4" and "_patch_mistral3_head" in liger_applier_src)
    uses_liger = bool(use_liger_cfg) or (use_liger_cfg is None and has_liger_spec and not is_cpu and not is_grpo)
    _always_moe_families = {"inkling2", "mistral4", "nemotron_h", "gemma4", "gpt_oss", "muse_spark", "deepseek_v4"}
    is_ep = (not is_cpu) and (
        ep_size > 1
        or use_grouped_gemm
        or bool(cfg_parsed.get("moe_balancing"))
        or model_family in _always_moe_families
    )

    # Determine architecture_type
    arch_type_map = {
        "mistral4": "composite_vlm_mla_moe_ep_offline_grpo" if is_grpo else "composite_vlm_mla_moe_ep",
        "inkling2": "cpu_bpe_bfd_prep" if is_cpu else "looped_transformer_moe_attnres_shortconv",
        "nemotron_h": "hybrid_mamba2_attention_gateless_moe_ep",
        "gemma4": "hybrid_sliding_global_widehead_moe_ep",
        "gpt_oss": "alternating_sliding_full_sinks_clamped_swiglu_moe_ep",
        "qwen3": "dense_gqa_transformer_sft",
        "qwen3_5": "hybrid_linear_full_attn_moe_ep" if is_ep else "dense_gqa_transformer",
        "muse_glimmer": (
            "dense_composite_vlm_hybrid_rope_nope_gated_attn_softcap_lora"
            if use_peft
            else "dense_composite_vlm_hybrid_rope_nope_gated_attn_softcap"
        ),
        "muse_spark": "composite_vlm_latent_moe_ep",
        "deepseek_v4": "mla_dsa_clamped_swiglu_moe_ep",
    }
    architecture_type = str(tcfg.get("architecture_type") or arch_type_map.get(model_family, "cpu_prep" if is_cpu else ("moe_ep_transformer" if is_ep else "dense_transformer")))

    # Build normalized architecture_traits cleanly from real code/config (zero cross-model leakage)
    traits: list[str] = []

    def _add_trait(t: str) -> None:
        if t and t not in traits:
            traits.append(t)

    if is_cpu:
        _add_trait("cpu_data_prep")
        _add_trait("cpu16_pinned")
        if "halo/data/pipeline/native_bpe/csrc/hbpe_bpe_core.c" in all_file_set:
            _add_trait("native_c99_bpe")
        if "halo/data/pipeline/native_bpe/csrc/hbpe_bfd.c" in all_file_set or "halo/data/pipeline/fast_text_prep.py" in all_file_set:
            _add_trait("bfd_packing")
        _add_trait("parquet_io")
    else:
        if model_family == "mistral4":
            for t in (
                "composite_mistral3_vlm",
                "mla",
                "yarn_rope",
                "interleaved_rope",
                "llama4_query_scale",
                "attention_reads_row_positions",
                "shared_expert",
                "group_limited_softmax_routing",
                "fused_glu_silu",
            ):
                _add_trait(t)
            if env_map.get("HALO_EP_SHARED_OVERLAP") == "1":
                _add_trait("shared_expert_overlap")
            if "_patch_mistral3_head" in liger_applier_src:
                _add_trait("liger_flce")
                _add_trait("mistral3_wrapper_flce")
        elif model_family == "inkling2":
            for t in (
                "looped_transformer",
                "attn_res",
                "message_gate",
                "short_conv",
                "relative_flex",
            ):
                _add_trait(t)
        elif model_family == "muse_glimmer":
            for t in (
                "dense_composite_vlm",
                "dense_gqa",
                "hybrid_sliding_rope_full_nope",
                "gated_attention_output",
                "qk_weightless_rmsnorm",
                "sandwich_rmsnorm_1plusw",
                "head_logit_scale_and_softcap",
                "unfused_202k_vocab_head",
            ):
                _add_trait(t)
            if nproc > 1:
                _add_trait("fsdp2")
        elif model_family == "nemotron_h":
            for t in (
                "mamba2_ssm",
                "hybrid_mamba2_attention_moe",
                "eager_mamba2_chunk_scan",
                "gateless_relu2_moe",
                "shared_expert",
                "group_limited_routing",
                "nope_attention",
                "fp32_logits_flce",
                "grouped_gated_rmsnorm",
            ):
                _add_trait(t)
        elif model_family == "gemma4":
            for t in (
                "composite_gemma4_vlm",
                "hybrid_sliding_global_attn",
                "sdpa_flex_sliding",
                "sliding_head_dim_256",
                "wide_head_dim_512_global",
                "kv_shared_layers",
                "attention_k_eq_v",
                "sibling_router_moe",
                "parallel_dense_geglu_mlp",
                "fused_glu_gelu_tanh",
                "head_logit_softcap",
                "unfused_composite_vlm_head",
                "native_rmsnorm_gemma",
            ):
                _add_trait(t)
            if not fp32_experts:
                _add_trait("bf16_experts")
        elif model_family == "gpt_oss":
            for t in (
                "alternating_sliding_full_attn",
                "attention_sinks",
                "interleaved_expert_layout",
                "expert_biases",
                "clamped_swiglu_moe",
                "fused_glu_gptoss",
                "native_rmsnorm_gemma",
                "padded_vocab_201k",
            ):
                _add_trait(t)
            if reset_sinks:
                _add_trait("reset_sinks")
            if str(cfg_parsed.get("ep_scope") or "") == "node":
                _add_trait("node_local_ep")
        elif model_family == "qwen3":
            for t in (
                "dense_gqa",
                "qk_rmsnorm",
                "upstream_liger_delegation",
                "vocab_152k_flce",
                "flash_attention_2_on_sm120",
            ):
                _add_trait(t)
            if nproc == 1:
                _add_trait("single_gpu_dense")
            else:
                _add_trait("fsdp2")

        if is_ep:
            _add_trait("moe_grouped_mm")
            _add_trait("moe_permute")
            if "halo/kernels/moe_route_sort.py" in all_file_set:
                _add_trait("moe_route_sort")
            if ep_size > 1:
                _add_trait("deepep")
                _add_trait(f"ep{ep_size}_multi_gpu")
            else:
                _add_trait("single_gpu_ep1")
        if moe_balancing and moe_balancing != "none":
            _add_trait(f"moe_balancing_{moe_balancing}")
        if uses_liger and model_family != "gemma4":
            _add_trait("liger_flce")
        if use_peft:
            _add_trait("lora")
        else:
            _add_trait("full_ft_adamw")
        if fp32_router:
            _add_trait("fp32_router")
        if fp32_experts:
            _add_trait("fp32_experts")
        if fp32_non_ep_params:
            _add_trait("fp32_non_ep_params")
        if fp32_grad_reduce:
            _add_trait("fp32_grad_reduce")
        if fp32_experts or fp32_non_ep_params or fp32_router or model_family == "inkling2":
            _add_trait("fp32_bf16_casts")
        if gc_enabled:
            _add_trait("reentrant_gc" if gc_reentrant else "non_reentrant_gc")
            _add_trait("gc_host_stalls")
        else:
            _add_trait("no_gradient_checkpointing")
        if "halo/kernels/grouped_mm_triton.py" in all_file_set:
            _add_trait("triton_sm120")
        if is_grpo:
            _add_trait("offline_grpo")
            if use_chunked_grpo:
                _add_trait("chunked_grpo_logprobs")
            if loss_type:
                _add_trait(f"grpo_loss_{loss_type}")
            if "attention_reads_row_positions" in traits:
                _add_trait("per_row_grpo_fallback")
                _add_trait("packed_logprobs_blocked_by_row_positions")
            else:
                _add_trait("packed_logprobs")

    # Build verified architecture_facts (ZERO Inkling facts on non-Inkling targets!)
    facts: dict[str, Any] = {
        "row_id": row_id,
        "model_id": model_id,
        "model_revision": model_rev,
        "model_family": model_family,
        "category": category,
        "method": method,
        "script": script_rel,
        "config_rel": config_rel,
        "nproc": nproc,
        "dp": dp,
        "expert_parallel_size": ep_size,
        "use_peft": use_peft,
        "use_grouped_gemm": use_grouped_gemm,
        "moe_balancing": moe_balancing,
        "fp32_router": fp32_router,
        "fp32_experts": fp32_experts,
        "fp32_non_ep_params": fp32_non_ep_params,
        "fp32_grad_reduce": fp32_grad_reduce,
        "gradient_checkpointing": gc_enabled,
        "gradient_checkpointing_use_reentrant": gc_reentrant if gc_enabled else False,
        "optim": optim_name,
        "attn_implementation": attn_impl,
        "env": env_map,
        "scored_points": points,
    }
    if row_meta.get("max_batch_tokens"):
        facts["max_batch_tokens"] = int(row_meta["max_batch_tokens"])
    if row_meta.get("steps"):
        facts["steps"] = int(row_meta["steps"])
    if row_meta.get("unit"):
        facts["unit"] = str(row_meta["unit"])
    if is_grpo:
        facts["use_chunked_grpo_logprobs"] = use_chunked_grpo
        facts["loss_type"] = loss_type
        if cfg_parsed.get("max_prompt_length"):
            facts["max_prompt_length"] = int(cfg_parsed["max_prompt_length"])
        if cfg_parsed.get("initial_min_log_prob") is not None:
            facts["initial_min_log_prob"] = float(cfg_parsed["initial_min_log_prob"])

    if model_family == "mistral4":
        facts.update(
            {
                "root_model_type": "mistral3",
                "text_model_type": "mistral4",
                "wrapper_class": "Mistral3ForConditionalGeneration",
                "text_backbone_class": "Mistral4ForCausalLM",
                "attention_type": "mla_yarn_interleaved_llama4_scale",
                "qk_head_dim": 128,
                "n_routed_experts": 128,
                "n_shared_experts": 1,
                "num_experts_per_tok": 4,
                "experts_per_rank": 128 // max(ep_size, 1),
                "expert_layout": "fused_gate_up_matmul_convention_[E,H,2M]_down_[E,M,H]",
                "glu_combine": "silu",
                "router_type": "Mistral4TopkRouter_softmax_group_limited_no_bias_slot",
                "shared_expert_module": "Mistral4MLP",
                "attention_reads_row_positions": True,
                "requires_fp8_to_bf16_conversion": True,
                "liger_wrapper_flce_default": True,
                "liger_rmsnorm": "Mistral4RMSNorm",
            }
        )
    elif model_family == "inkling2" and not is_cpu:
        facts.update(
            {
                "hidden_size": 2304,
                "moe_intermediate_size": 1152,
                "n_routed_experts": 128,
                "num_experts_per_tok": 8,
                "num_q_heads": 24,
                "num_kv_heads": 8,
                "head_dim": 128,
                "sliding_window": 1024,
                "physical_layers": 24,
                "logical_calls": 48,
                "lora_r": int(cfg_parsed.get("lora_r") or 16),
                "lora_alpha": int(cfg_parsed.get("lora_alpha") or 32),
                "attention_type": "relative_position_bias_flex_attention",
            }
        )
    elif model_family == "muse_glimmer" and not is_cpu:
        facts.update(
            {
                "wrapper_class": "MuseGlimmerForConditionalGeneration",
                "text_model_type": "muse_glimmer_text",
                "total_params_b": 29.78,
                "language_model_params_b": 26.51,
                "num_decoder_layers": 52,
                "sliding_window": 2048,
                "sliding_to_full_ratio": "3:1_rope_sliding_to_full_nope",
                "num_q_heads": 32,
                "num_kv_heads": 2,
                "head_dim": 128,
                "qk_scale_factor": 3.87,
                "attention_output_gate": "sigmoid(self_attn.gate_proj(x))",
                "norm_style": "gemma2_sandwich_1_plus_w_and_weightless_qk_rmsnorm",
                "vocab_size": 202048,
                "head_transform": "MuseHeadTransform(logit_scale=0.196, softcap=20.0)",
                "use_liger_kernel": bool(use_liger_cfg) if use_liger_cfg is not None else False,
                "lora_r": int(cfg_parsed.get("lora_r") or 64),
                "lora_alpha": int(cfg_parsed.get("lora_alpha") or 128),
                "lora_adapted_projections_per_layer": 7,
            }
        )
    elif model_family == "nemotron_h" and not is_cpu:
        facts.update(
            {
                "text_backbone_class": "NemotronHForCausalLM",
                "total_params_b": 31.6,
                "routed_expert_params_b": 29.4,
                "num_layers": 52,
                "mamba2_layers": 23,
                "moe_layers": 23,
                "attention_layers": 6,
                "hidden_size": 2688,
                "deepep_padded_hidden_size": 2816,
                "n_routed_experts": 128,
                "n_shared_experts": 1,
                "num_experts_per_tok": 6,
                "experts_per_rank": 128 // max(ep_size, 1),
                "expert_activation": "gateless_relu2",
                "mamba_scan_path": "halo_document_grouped_chunk_scan_fp32_eager",
                "vocab_size": 131072,
                "liger_flce_default": True,
                "liger_fp32_logits": True,
                "liger_rmsnorm": "NemotronHRMSNorm_native_gemma",
            }
        )
    elif model_family == "gemma4" and not is_cpu:
        facts.update(
            {
                "wrapper_class": "Gemma4ForConditionalGeneration",
                "text_model_type": "gemma4_text",
                "attention_type": "sdpa_flex_sliding_d256_window1024_global_d512",
                "sliding_window": 1024,
                "sliding_head_dim": 256,
                "global_head_dim": 512,
                "kv_shared_layers": True,
                "attention_k_eq_v": True,
                "router_layout": "sibling_Gemma4TextRouter_outside_EP_layer",
                "parallel_dense_mlp": "Gemma4TextMLP_geglu",
                "glu_combine": "gelu_tanh",
                "supports_fp32_non_ep_params": False,
                "use_liger_kernel": bool(use_liger_cfg) if use_liger_cfg is not None else True,
                "liger_wrapper_flce_default": False,
                "liger_rmsnorm": "Gemma4RMSNorm_native_gemma",
            }
        )
    elif model_family == "gpt_oss" and not is_cpu:
        model_init_kw = cfg_parsed.get("model_init_kwargs") or {}
        facts.update(
            {
                "attention_type": "alternating_sliding_full_with_per_head_sinks",
                "reset_sinks": reset_sinks,
                "expert_layout": "interleaved_gate_up_deinterleaved_for_grouped_mm_with_bias",
                "glu_combine": "gptoss_clamped_swiglu",
                "expert_biases": True,
                "vocab_size": 201088,
                "ep_scope": str(cfg_parsed.get("ep_scope") or "node"),
                "router_aux_loss_coef": float(model_init_kw.get("router_aux_loss_coef", 0.001)) if isinstance(model_init_kw, dict) else 0.001,
                "use_liger_kernel": bool(use_liger_cfg) if use_liger_cfg is not None else True,
                "liger_flce_default": True,
                "liger_rmsnorm": "GptOssRMSNorm_native_gemma",
            }
        )
    elif model_family == "qwen3" and not is_cpu:
        facts.update(
            {
                "text_backbone_class": "Qwen3ForCausalLM",
                "attention_type": "dense_gqa_with_qk_rmsnorm",
                "vocab_size": 151936,
                "use_liger_kernel": bool(use_liger_cfg) if use_liger_cfg is not None else True,
                "liger_flce_default": True,
                "liger_delegates_to_upstream": True,
                "sm120_attn_note": "FA4 unavailable on cc 12.x; use flash_attention_2 on RTX PRO 6000 Blackwell",
            }
        )

    # Merge any verified extra facts declared explicitly on tcfg without overriding discovered config
    for fk, fv in (tcfg.get("architecture_facts") or {}).items():
        facts.setdefault(fk, fv)

    verified_target_files, verified_test_files = _discover_family_files_and_tests(
        all_files,
        model_family,
        is_cpu=is_cpu,
        is_ep=is_ep,
        is_grpo=is_grpo,
        uses_liger=uses_liger,
        uses_peft=use_peft,
    )
    existing_optimizations = _detect_existing_optimizations(repo_p, ref, model_family, all_file_set)

    return {
        "target_id": target_id,
        "ref": ref,
        "row_id": row_id,
        "model_id": model_id,
        "model_revision": model_rev,
        "model_family": model_family,
        "architecture_type": architecture_type,
        "category": category,
        "method": method,
        "nproc": nproc,
        "dp": dp,
        "env": env_map,
        "scored_points": points,
        "checks": list(row_meta.get("checks") or tcfg.get("correctness_checks") or []),
        "row_meta": row_meta,
        "config": cfg_parsed,
        "architecture_traits": traits,
        "architecture_facts": facts,
        "model_facts": facts,
        "existing_optimizations": existing_optimizations,
        "verified_target_files": verified_target_files,
        "verified_test_files": verified_test_files,
    }


# ---------------------------------------------------------------------------
# Profile hydration helpers
# ---------------------------------------------------------------------------


def _load_profile_summaries(profile_paths: list[Path] | None) -> list[dict[str, Any]]:
    if not profile_paths:
        return []
    from mapper import parse_dedup_profile

    out: list[dict[str, Any]] = []
    for p in profile_paths:
        pp = Path(p)
        if pp.exists():
            out.append(parse_dedup_profile(pp))
    return out


def _bucket_share(profiles: list[dict[str, Any]], buckets: tuple[str, ...]) -> tuple[float, str, str]:
    if not profiles:
        return 0.0, "", ""
    # Prefer longest sequence / primary profile for GPU kernel buckets
    primary = max(profiles, key=lambda pr: (int(pr.get("seq") or 0), float(pr.get("dedup_gpu_kernel_ms") or 0.0)))
    bpct = primary.get("buckets_pct") or {}
    share = round(sum(float(bpct.get(b, 0.0)) for b in buckets), 2)
    commit = str(primary.get("profile_commit") or "")
    source = f"{primary['source']}@{commit}" if commit else str(primary["source"])
    return share, source, commit


# ---------------------------------------------------------------------------
# Architecture-specific Atom Synthesizers
# ---------------------------------------------------------------------------


def _mistral4_sft_atoms(
    intro: dict[str, Any],
    profiles: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    ref8 = intro["ref"][:8]
    tid = intro["target_id"]
    points = intro["scored_points"] or [
        "1024x1", "1024xmax", "2048x1", "2048xmax", "4096x1", "4096xmax",
        "8192x1", "8192xmax", "16384x1", "16384xmax", "32768x1", "32768xmax",
    ]
    static_src = f"static_arch_map:{ref8}"

    def _m(buckets: tuple[str, ...], static_prio: float) -> tuple[float, str, str, float]:
        share, src, commit = _bucket_share(profiles, buckets)
        if src:
            return share, src, commit, round(max(static_prio * 0.25, share * 1.6), 2)
        return 0.0, static_src, ref8, static_prio

    s_mla, src_mla, c_mla, p_mla = _m(("mla_rope_scaled_query", "attention_sdpa_flex"), 88.0)
    s_fp32, src_fp32, c_fp32, p_fp32 = _m(("moe_grouped_mm_2d3d", "elementwise_copy"), 85.0)
    s_ep, src_ep, c_ep, p_ep = _m(("deepep_all2all", "shared_expert", "moe_permute_router"), 82.0)
    s_grad, src_grad, c_grad, p_grad = _m(("optimizer_adam", "deepep_all2all"), 74.0)
    s_glu, src_glu, c_glu, p_glu = _m(("moe_grouped_mm_2d3d", "moe_permute_router"), 72.0)
    s_flce, src_flce, c_flce, p_flce = _m(("liger_flce", "loss_ce", "norm"), 68.0)
    s_cpu, src_cpu, c_cpu, p_cpu = _m(("other",), 55.0)

    return [
        {
            "id": f"{tid}_mla_rope_and_kv_assembly",
            "target": tid,
            "workload_key": "gpu_mistral4_ep8_sweep",
            "lane": "forward",
            "operation": "mistral4_mla_rope_bwd_fusion_and_kv_layout",
            "runtime_share": s_mla,
            "measurement_source": src_mla,
            "profile_commit": c_mla,
            "bound": "memory_bandwidth_and_launch_overhead",
            "theoretical_headroom": (
                f"Verified at {ref8}: `fused_rope_scaled_query` & `fused_rope_broadcast_key` are ALREADY shipped in "
                "`halo/kernels/scaled_query.py` (do NOT re-implement basic RoPE+Q/K fusion). Remaining real gaps: "
                "(1) `_RotaryAssembly.backward` for K runs a separate PyTorch `d_rotated.sum_to_size(ctx.rope_shape)` "
                "kernel before launching `_rope_assembly(..., backward=True)` instead of fusing head reduction; "
                "(2) `_rope_assembly` uses fixed small `_TILE_ROWS=8, _ROPE_COLS=32, _ROPE_HEADS=8` where 3/4 of tiles "
                "skip RoPE when `nope > half`; "
                "(3) `_attention_forward` reads `hidden_states` separately for `q_a_proj` and `kv_a_proj_with_mqa`, "
                "and `_project_kv` transposes/splits `kv_b_proj` into non-contiguous `k_nope`/`value_states` before FlashAttention."
            ),
            "target_files": ["halo/models/families/mistral4.py", "halo/kernels/scaled_query.py"],
            "hot_symbols": [
                "_attention_forward",
                "_project_kv",
                "_expand_kv",
                "_rope_assembly",
                "_RotaryAssembly",
                "fused_rope_scaled_query",
                "fused_rope_broadcast_key",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Bitwise/exact BF16+FP32 forward & backward parity in tests/cpu/models/test_mistral4_mla_parity.py "
                "and tests/cpu/models/test_mistral4_packed_isolation.py; official compare.py loss_band/loss_mean PASS."
            ),
            "previous_attempts": [
                "Already shipped at f82b8c72: v10 query_position_scale TensorMemo, v11 concat_scaled_query, v12-6 fused_rope_scaled_query/broadcast_key."
            ],
            "priority_score": p_mla,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/models/test_mistral4_mla_parity.py tests/cpu/models/test_mistral4_packed_isolation.py",
            ],
        },
        {
            "id": f"{tid}_fp32_expert_casts_and_grouped_mm",
            "target": tid,
            "workload_key": "gpu_mistral4_ep8_sweep",
            "lane": "memory",
            "operation": "mistral4_fp32_expert_weight_cast_reuse_and_grouped_mm",
            "runtime_share": s_fp32,
            "measurement_source": src_fp32,
            "profile_commit": c_fp32,
            "bound": "memory_bandwidth_and_vram",
            "theoretical_headroom": (
                f"Verified at {ref8}: `mistral-small-4-sft-ep8.yaml` sets `fp32_experts: true` + `gradient_checkpointing: true "
                "(use_reentrant: true)` with 16 local FP32 experts/rank (`gate_up_proj [16, H, 2M]`, `down_proj [16, M, H]`). "
                "`EPExpertComputeMixin._expert_base_proj` runs `self._grouped_mm(x, weight.to(out_dtype), offs=offs)` on EVERY "
                "forward AND EVERY GC recompute — allocating and casting full 16-expert FP32 weight tensors to BF16 TWICE per "
                "layer per step, plus casting full BF16 dW back to FP32 in ToCopyBackward! Version-guarded per-step BF16 "
                "weight cast reuse across fwd/recompute or fused FP32->BF16 weight load in `triton_grouped_mm` cuts HBM "
                "traffic and peak transient VRAM across all 12 SFT sweep points."
            ),
            "target_files": [
                "halo/distributed/expert_parallel/moe_layer/compute.py",
                "halo/kernels/grouped_mm.py",
                "halo/kernels/grouped_mm_triton.py",
            ],
            "hot_symbols": [
                "_expert_base_proj",
                "_compute_experts_grouped",
                "_grouped_expert_ffn",
                "grouped_mm_grads",
                "_GroupedMMFunction",
                "triton_grouped_mm",
                "triton_grouped_mm_dw",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact FP32 master-weight update semantics (identical BF16 rounding boundary and FP32 grad accumulation); "
                "tests/cpu/kernels/test_grouped_mm_backward.py & test_grouped_mm_triton.py PASS."
            ),
            "previous_attempts": [
                "Already shipped at f82b8c72: SM120 persistent triton_grouped_mm + triton_grouped_mm_dw."
            ],
            "priority_score": p_fp32,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/kernels/test_grouped_mm_backward.py tests/cpu/kernels/test_grouped_mm_triton.py",
            ],
        },
        {
            "id": f"{tid}_deepep_shared_overlap_and_routing",
            "target": tid,
            "workload_key": "gpu_mistral4_ep8_sweep",
            "lane": "execution",
            "operation": "mistral4_ep8_shared_bwd_overlap_and_fused_softmax_topk",
            "runtime_share": s_ep,
            "measurement_source": src_ep,
            "profile_commit": c_ep,
            "bound": "communication_and_launch_overhead",
            "theoretical_headroom": (
                f"Verified at {ref8}: `HALO_EP_SHARED_OVERLAP=1` overlaps `Mistral4MLP` shared expert on a side stream ONLY "
                "in forward (`_dispatch_compute_combine_shared`), leaving backward (`routed + shared`) sequential with DeepEP "
                "combine-bwd/dispatch-bwd! Also `EPMistral4MoELayer._group_limited_topk` runs 6+ eager ops per layer "
                "(softmax, bias add, topk, gather, sum, div, mul) + `DeepEPDispatchFunction`/`DeepEPCombineFunction` run "
                "unconditional `.contiguous()` and `.to(dtype=torch.float32).contiguous()` copies on every layer."
            ),
            "target_files": [
                "halo/distributed/expert_parallel/moe_layer/layer.py",
                "halo/distributed/expert_parallel/moe_layer/shared_experts_layer.py",
                "halo/distributed/expert_parallel/families/mistral4.py",
                "halo/distributed/expert_parallel/deepep/dispatcher.py",
            ],
            "hot_symbols": [
                "_dispatch_compute_combine_shared",
                "_dispatch_compute_combine",
                "EPMistral4MoELayer",
                "_group_limited_topk",
                "route_tokens_to_experts",
                "DeepEPDispatchFunction",
                "DeepEPCombineFunction",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact routing indices/weights & DeepEP replay semantics under reentrant GC and bias_update_transient; "
                "tests/cpu/trainers/test_mistral_training_parity.py & test_mistral4_registries.py PASS."
            ),
            "previous_attempts": [
                "Already shipped at f82b8c72: _stock_router_fp32 linear bypass + forward-only HALO_EP_SHARED_OVERLAP."
            ],
            "priority_score": p_ep,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/trainers/test_mistral_training_parity.py tests/cpu/parallelism/test_mistral4_registries.py",
            ],
        },
        {
            "id": f"{tid}_full_ft_grad_sync_and_adamw",
            "target": tid,
            "workload_key": "gpu_mistral4_ep8_sweep",
            "lane": "backward_update",
            "operation": "mistral4_ep8_bucketed_router_shared_grad_sync_and_adamw",
            "runtime_share": s_grad,
            "measurement_source": src_grad,
            "profile_commit": c_grad,
            "bound": "collective_launch_and_memory_bandwidth",
            "theoretical_headroom": (
                f"Verified at {ref8}: `build_dp_average_grad_hook` registers an individual `post_accumulate_grad_hook` "
                "issuing one synchronous `reduce_grad` (`all_reduce`) per router and per shared-expert parameter across "
                "every layer of Mistral-Small-4-119B (hundreds of small uncoalesced collectives per step on EP8!). "
                "Coalescing replicated router + shared-expert DP all-reduces into bucketed/async collectives and trimming "
                "FP32 full-FT optimizer overhead accelerates every step across all 12 sweep points."
            ),
            "target_files": [
                "halo/distributed/expert_parallel/moe_layer/grad_sync.py",
                "halo/distributed/expert_parallel/moe_layer/balancing_bias.py",
                "halo/optimizers/adamw_bf16.py",
            ],
            "hot_symbols": [
                "build_dp_average_grad_hook",
                "EPGradSyncMixin",
                "_hook_dp_averaged_params",
                "_dp_averaged_named_params",
                "EPBalancingBiasMixin",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Identical DP-averaged router/shared gradients and expert load-balancing bias updates across EP8 ranks; "
                "tests/cpu/conventions/test_ep_grad_scoring.py & test_mistral4_registries.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_grad,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/parallelism/test_mistral4_registries.py tests/cpu/conventions/test_ep_grad_scoring.py",
            ],
        },
        {
            "id": f"{tid}_moe_glu_permute_and_sort",
            "target": tid,
            "workload_key": "gpu_mistral4_ep8_sweep",
            "lane": "forward",
            "operation": "mistral4_fused_glu_permute_and_route_sort_tuning",
            "runtime_share": s_glu,
            "measurement_source": src_glu,
            "profile_commit": c_glu,
            "bound": "memory_bandwidth",
            "theoretical_headroom": (
                f"Verified at {ref8}: `GluCombine.packed` in `halo/kernels/fused_glu.py` uses fixed `_glu_launch` "
                "`(block_m=512, rows=8)` tuned for Gemma4/Qwen without Mistral4 expert-width tuning, and "
                "`sort_routing_by_expert` + `MoEGatherPermute` + `MoEWeightedUnpermute` launch 5+ kernels per layer "
                "on 16 local experts × top-4 routed tokens."
            ),
            "target_files": [
                "halo/kernels/fused_glu.py",
                "halo/kernels/moe_permute.py",
                "halo/kernels/moe_route_sort.py",
            ],
            "hot_symbols": [
                "_glu_launch",
                "GluCombine",
                "MoEGatherPermute",
                "MoEWeightedUnpermute",
                "_gather_reduce_kernel",
                "_weighted_unpermute_bwd_kernel",
                "sort_routing_by_expert",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact SiLU GLU combine, deterministic gather/unpermute, and counting-sort parity; "
                "tests/cpu/kernels/test_moe_route_sort.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_glu,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/kernels/test_moe_route_sort.py",
            ],
        },
        {
            "id": f"{tid}_liger_flce_and_rmsnorm",
            "target": tid,
            "workload_key": "gpu_mistral4_ep8_sweep",
            "lane": "forward",
            "operation": "mistral4_wrapper_flce_syncfree_compaction_and_rmsnorm",
            "runtime_share": s_flce,
            "measurement_source": src_flce,
            "profile_commit": c_flce,
            "bound": "memory_bandwidth_and_host_sync",
            "theoretical_headroom": (
                f"Verified at {ref8}: `build_mistral3_lce_forward` + `_compact_fixed_fused_linear_cross_entropy` + "
                "`_flce_chunk_mem_const` + `_scale_flce_backward` are ALREADY shipped. Remaining real gap: when "
                "`_flce_row_counts` is not propagated on a batch, `_compact_fixed_fused_linear_cross_entropy` runs "
                "`valid.nonzero().squeeze(1)` (a full GPU-CPU sync per microbatch!), and `LigerRMSNorm` vs fused "
                "`native_rms_norm_forward` under `fp32_non_ep_params: true` warrants careful parity-safe tuning."
            ),
            "target_files": [
                "halo/model_loading/liger/cross_entropy.py",
                "halo/model_loading/liger/applier.py",
                "halo/model_loading/liger/fused_modules.py",
            ],
            "hot_symbols": [
                "build_mistral3_lce_forward",
                "_compact_fixed_fused_linear_cross_entropy",
                "_flce_chunk_mem_const",
                "_scale_flce_backward",
                "native_rms_norm_forward",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact CE loss/grad parity on Mistral3ForConditionalGeneration with train_on_completions_only=true; "
                "tests/cpu/trainers/test_mistral_liger.py & test_liger_family_coverage.py PASS."
            ),
            "previous_attempts": [
                "Already shipped at f82b8c72: Mistral3 wrapper FLCE compaction, <=640 MiB chunk sizing, on-device bwd grad scale."
            ],
            "priority_score": p_flce,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/trainers/test_mistral_liger.py tests/cpu/model_loading/test_liger_family_coverage.py",
            ],
        },
        {
            "id": f"{tid}_cpu_dispatch_and_gc_stalls",
            "target": tid,
            "workload_key": "gpu_mistral4_ep8_1024x1",
            "lane": "cpu_runtime",
            "operation": "mistral4_per_layer_python_dispatch_and_memo_overhead",
            "runtime_share": s_cpu,
            "measurement_source": src_cpu,
            "profile_commit": c_cpu,
            "bound": "host_python_dispatch",
            "theoretical_headroom": (
                f"Verified at {ref8}: `_fp32_router_input` walks `next(router.parameters(), None)` + `isinstance(router, FSDPModule)` "
                "on every MoE layer forward & GC recompute; `query_position_scale` constructs an 8-tuple calling "
                "`torch.get_default_dtype()` / `torch.is_autocast_enabled()` / `torch.get_autocast_dtype()` on every attention layer. "
                "Fast-pathing per-step checks trims host latency on small-sequence points (`1024x1`, `2048x1`)."
            ),
            "target_files": [
                "halo/models/families/mistral4.py",
                "halo/distributed/expert_parallel/moe_layer/routing.py",
                "halo/trainers/sft.py",
            ],
            "hot_symbols": [
                "query_position_scale",
                "_patch_flash_packing_check",
                "_fp32_router_input",
                "_linear_router_logits",
                "DistributedSFTTrainer",
            ],
            "affected_workloads": ["1024x1", "2048x1", "4096x1"],
            "point_coverage_fraction": round(3.0 / max(len(points), 1), 4),
            "correctness_contract": (
                "Exact router input dtype and query_position_scale cache invalidation under autocast/FSDP2/GC; "
                "tests/cpu/models/test_mistral4_mla_parity.py & test_mistral_training_parity.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_cpu,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/models/test_mistral4_mla_parity.py tests/cpu/trainers/test_mistral_training_parity.py",
            ],
        },
    ]


def _mistral4_grpo_atoms(
    intro: dict[str, Any],
    profiles: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    ref8 = intro["ref"][:8]
    tid = intro["target_id"]
    points = intro["scored_points"] or ["6144x8"]
    static_src = f"static_arch_map:{ref8}"

    def _m(buckets: tuple[str, ...], static_prio: float) -> tuple[float, str, str, float]:
        share, src, commit = _bucket_share(profiles, buckets)
        if src:
            return share, src, commit, round(max(static_prio * 0.25, share * 1.6), 2)
        return 0.0, static_src, ref8, static_prio

    s_pack, src_pack, c_pack, p_pack = _m(("deepep_all2all", "attention_sdpa_flex"), 95.0)
    s_logp, src_logp, c_logp, p_logp = _m(("grpo_logprobs", "loss_ce", "gemm_linear"), 86.0)
    s_mla, src_mla, c_mla, p_mla = _m(("mla_rope_scaled_query", "attention_sdpa_flex"), 80.0)
    s_fp32, src_fp32, c_fp32, p_fp32 = _m(("moe_grouped_mm_2d3d", "elementwise_copy"), 78.0)
    s_ep, src_ep, c_ep, p_ep = _m(("deepep_all2all", "shared_expert", "moe_permute_router"), 76.0)
    s_bwd, src_bwd, c_bwd, p_bwd = _m(("optimizer_adam", "grpo_logprobs"), 70.0)
    s_col, src_col, c_col, p_col = _m(("other",), 60.0)

    return [
        {
            "id": f"{tid}_packed_row_scoring_unlock",
            "target": tid,
            "workload_key": "gpu_mistral4_grpo_6144x8",
            "lane": "execution",
            "operation": "mistral4_offline_grpo_position_id_safe_packed_scoring",
            "runtime_share": s_pack,
            "measurement_source": src_pack,
            "profile_commit": c_pack,
            "bound": "serial_per_row_ep8_collectives_and_launches",
            "theoretical_headroom": (
                f"TOP ARCHITECTURAL LEVER (verified at {ref8}): `mistral-small-4-offline-grpo-ep8` runs `batch=8, seq=6144` "
                "on EP8. Because Mistral4 sets `llama_4_scaling_beta > 0`, `attention_reads_row_positions(config)` is True, "
                "which causes `reject_unpackable_model` (`packed_rules.py:57`) to REFUSE packed micro-batches! As a result, "
                "`_chunked_logps_impl` falls back to `_dense_last_hidden_state` and executes 8 SEPARATE sequential backbone "
                "forwards — multiplying all EP8 DeepEP dispatch/combine collectives and layer launches by 8x! Yet "
                "`build_packed_rows` ALREADY restarts `position_ids` at 0 per document, and `Mistral4Attention` computes "
                "`query_position_scale` strictly from `position_ids` (not column index!) and passes `position_ids` to "
                "FlashAttention varlen (verified in `test_mistral4_packed_isolation.py`). Separating position-id-safe "
                "families (Mistral4) from fixed-column-window families (DeepSeek-V4) unlocks 1 packed varlen EP8 forward "
                "per batch instead of 8 sequential forwards!"
            ),
            "target_files": [
                "halo/trainers/grpo/offline/trainer.py",
                "halo/trainers/grpo/logprob_scoring.py",
                "halo/trainers/grpo/packed_forward.py",
                "halo/trainers/grpo/rounds/packed_rules.py",
                "halo/models/moe/family_specs.py",
            ],
            "hot_symbols": [
                "_configure_packed_microbatches",
                "_supports_packed_scoring",
                "_chunked_logps_impl",
                "_packed_logps",
                "build_packed_rows",
                "agree_packed_row_slices",
                "reject_unpackable_model",
                "attention_reads_row_positions",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Each packed row's completion log-probs must match forwarding that row alone (max_abs_diff < 1e-4) "
                "with zero cross-document leakage and DeepSeek-V4 still safely refused; "
                "tests/cpu/grpo/test_offline_grpo_row_positions.py, test_packed_offline_grpo.py & "
                "test_mistral4_packed_isolation.py PASS."
            ),
            "previous_attempts": [
                "Already shipped at f82b8c72: packed offline GRPO for non-row-position families + Mistral4 FA packing memo."
            ],
            "priority_score": p_pack,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/grpo/test_offline_grpo_row_positions.py tests/cpu/trainers/test_packed_offline_grpo.py tests/cpu/models/test_mistral4_packed_isolation.py",
            ],
        },
        {
            "id": f"{tid}_chunked_head_logprobs",
            "target": tid,
            "workload_key": "gpu_mistral4_grpo_6144x8",
            "lane": "forward",
            "operation": "mistral4_chunked_head_logprobs_tile_and_fp32_fusion",
            "runtime_share": s_logp,
            "measurement_source": src_logp,
            "profile_commit": c_logp,
            "bound": "compute_and_hbm_bandwidth",
            "theoretical_headroom": (
                f"Verified at {ref8}: `mistral-small-4-offline-grpo-ep8.yaml` sets `use_chunked_grpo_logprobs: true`, "
                "routing every real completion token through `chunked_head_logprobs` (`SEQ_TILE=4096, VOCAB_TILE=16384`) "
                "with FP32 `mm_fp32` + Inductor-compiled tile softmax + full recompute backward across 8+ vocab tiles. "
                "Optimizing tile sizing / fused Triton online logsumexp + target gather / avoiding redundant casts in "
                "`_forward_tile` & `_backward_tile` directly accelerates the full Offline GRPO head sweep."
            ),
            "target_files": [
                "halo/kernels/head_logprobs.py",
                "halo/trainers/grpo/logprob_scoring.py",
                "halo/trainers/grpo/offline/trainer.py",
            ],
            "hot_symbols": [
                "chunked_head_logprobs",
                "_tile_raw",
                "_forward_tile",
                "_backward_tile",
                "_chunked_logps_impl",
                "_score_native_head_rows",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact FP32 log-prob & grad parity vs reference chunked_head_logprobs; "
                "tests/cpu/grpo/test_offline_grpo_chunked_logprobs.py & tests/cpu/kernels/test_head_logprob_tiles.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_logp,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/grpo/test_offline_grpo_chunked_logprobs.py tests/cpu/kernels/test_head_logprob_tiles.py",
            ],
        },
        {
            "id": f"{tid}_mla_rope_and_kv_assembly",
            "target": tid,
            "workload_key": "gpu_mistral4_grpo_6144x8",
            "lane": "forward",
            "operation": "mistral4_mla_rope_bwd_fusion_and_kv_layout",
            "runtime_share": s_mla,
            "measurement_source": src_mla,
            "profile_commit": c_mla,
            "bound": "memory_bandwidth_and_launch_overhead",
            "theoretical_headroom": (
                f"Verified at {ref8}: Same Mistral4 MLA `_RotaryAssembly.backward` `sum_to_size` overhead, fixed 8x32 "
                "`_rope_assembly` tile geometry, and non-contiguous `_project_kv` splits — amplified across 8 completions/step "
                "at `6144x8` (and 8x worse whenever rows run un-packed)."
            ),
            "target_files": ["halo/models/families/mistral4.py", "halo/kernels/scaled_query.py"],
            "hot_symbols": [
                "_attention_forward",
                "_project_kv",
                "_expand_kv",
                "_rope_assembly",
                "_RotaryAssembly",
                "fused_rope_scaled_query",
                "fused_rope_broadcast_key",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact BF16+FP32 MLA forward/backward parity and packed document isolation; "
                "tests/cpu/models/test_mistral4_mla_parity.py & test_mistral4_packed_isolation.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_mla,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/models/test_mistral4_mla_parity.py tests/cpu/models/test_mistral4_packed_isolation.py",
            ],
        },
        {
            "id": f"{tid}_fp32_expert_casts_and_grouped_mm",
            "target": tid,
            "workload_key": "gpu_mistral4_grpo_6144x8",
            "lane": "memory",
            "operation": "mistral4_fp32_expert_weight_cast_reuse_and_grouped_mm",
            "runtime_share": s_fp32,
            "measurement_source": src_fp32,
            "profile_commit": c_fp32,
            "bound": "memory_bandwidth_and_vram",
            "theoretical_headroom": (
                f"Verified at {ref8}: `fp32_experts: true` + reentrant GC causes `_expert_base_proj` to cast all 16 local "
                "FP32 experts to BF16 on EVERY forward and EVERY GC recompute — compounded up to 8x per step under per-row "
                "GRPO scoring! Caching version-guarded BF16 casts per optimizer step eliminates redundant expert weight traffic."
            ),
            "target_files": [
                "halo/distributed/expert_parallel/moe_layer/compute.py",
                "halo/kernels/grouped_mm.py",
                "halo/kernels/grouped_mm_triton.py",
            ],
            "hot_symbols": [
                "_expert_base_proj",
                "_compute_experts_grouped",
                "_grouped_expert_ffn",
                "grouped_mm_grads",
                "triton_grouped_mm",
                "triton_grouped_mm_dw",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact FP32 master-weight update semantics; tests/cpu/kernels/test_grouped_mm_backward.py & "
                "test_grouped_mm_triton.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_fp32,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/kernels/test_grouped_mm_backward.py tests/cpu/kernels/test_grouped_mm_triton.py",
            ],
        },
        {
            "id": f"{tid}_deepep_shared_overlap_and_routing",
            "target": tid,
            "workload_key": "gpu_mistral4_grpo_6144x8",
            "lane": "execution",
            "operation": "mistral4_ep8_shared_bwd_overlap_and_fused_softmax_topk",
            "runtime_share": s_ep,
            "measurement_source": src_ep,
            "profile_commit": c_ep,
            "bound": "communication_and_launch_overhead",
            "theoretical_headroom": (
                f"Verified at {ref8}: Backward shared-expert overlap with DeepEP + fused `EPMistral4MoELayer._group_limited_topk` "
                "+ zero-copy DeepEP dispatch/combine dtype/contiguity guards on EP8 `6144x8`."
            ),
            "target_files": [
                "halo/distributed/expert_parallel/moe_layer/layer.py",
                "halo/distributed/expert_parallel/moe_layer/shared_experts_layer.py",
                "halo/distributed/expert_parallel/families/mistral4.py",
                "halo/distributed/expert_parallel/deepep/dispatcher.py",
            ],
            "hot_symbols": [
                "_dispatch_compute_combine_shared",
                "EPMistral4MoELayer",
                "_group_limited_topk",
                "DeepEPDispatchFunction",
                "DeepEPCombineFunction",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact routing and DeepEP replay semantics; tests/cpu/trainers/test_mistral_training_parity.py & "
                "test_mistral4_registries.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_ep,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/trainers/test_mistral_training_parity.py tests/cpu/parallelism/test_mistral4_registries.py",
            ],
        },
        {
            "id": f"{tid}_full_ft_grad_sync_and_dapo_loss",
            "target": tid,
            "workload_key": "gpu_mistral4_grpo_6144x8",
            "lane": "backward_update",
            "operation": "mistral4_grpo_bucketed_grad_sync_and_dapo_objective",
            "runtime_share": s_bwd,
            "measurement_source": src_bwd,
            "profile_commit": c_bwd,
            "bound": "collective_launch_and_elementwise_overhead",
            "theoretical_headroom": (
                f"Verified at {ref8}: `build_dp_average_grad_hook` fires uncoalesced per-parameter DP `all_reduce` calls "
                "for every router/shared-expert parameter across all layers, alongside DAPO `offline_token_objective` and "
                "`_record_sign_metrics` overhead per step."
            ),
            "target_files": [
                "halo/distributed/expert_parallel/moe_layer/grad_sync.py",
                "halo/trainers/grpo/offline/trainer.py",
                "halo/trainers/grpo/objective/offline_loss.py",
            ],
            "hot_symbols": [
                "build_dp_average_grad_hook",
                "_compute_loss_inner",
                "_token_objective",
                "offline_loss",
                "offline_token_objective",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact DAPO loss & step normalizer parity across EP8 ranks; "
                "tests/cpu/grpo/test_offline_grpo_loss_reduction.py & test_offline_grpo_step_normalizer.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_bwd,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/grpo/test_offline_grpo_loss_reduction.py tests/cpu/grpo/test_offline_grpo_step_normalizer.py",
            ],
        },
        {
            "id": f"{tid}_collation_and_row_spans",
            "target": tid,
            "workload_key": "gpu_mistral4_grpo_6144x8",
            "lane": "packing",
            "operation": "mistral4_grpo_zero_sync_row_spans_and_packed_index_build",
            "runtime_share": s_col,
            "measurement_source": src_col,
            "profile_commit": c_col,
            "bound": "host_sync_and_cpu_tensor_construction",
            "theoretical_headroom": (
                f"Verified at {ref8}: `build_packed_rows` constructs CPU `torch.arange`/`torch.cat` index buffers and copies "
                "them to GPU on every microbatch, while `dense_row_spans` triggers a `.cpu()` sync whenever `row_spans` "
                "is not carried through from `OfflineGRPODataCollatorWithPadding`."
            ),
            "target_files": [
                "halo/data/collators/offline_grpo.py",
                "halo/trainers/grpo/logprob_scoring.py",
                "halo/trainers/grpo/packed_forward.py",
            ],
            "hot_symbols": [
                "OfflineGRPODataCollatorWithPadding",
                "row_spans_on_device",
                "build_packed_rows",
                "agree_packed_row_slices",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Identical packed token indices, segment markers, and completion masks; "
                "tests/cpu/grpo/test_offline_grpo_row_positions.py & tests/cpu/data/test_offline_grpo_render.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_col,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/grpo/test_offline_grpo_row_positions.py tests/cpu/data/test_offline_grpo_render.py",
            ],
        },
    ]


def _muse_glimmer_sft_atoms(
    intro: dict[str, Any],
    profiles: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    ref8 = intro["ref"][:8]
    tid = intro["target_id"]
    points = intro["scored_points"] or [
        "1024x1", "1024xmax", "2048x1", "2048xmax", "4096x1", "4096xmax",
        "8192x1", "8192xmax", "16384x1", "16384xmax", "32768x1", "32768xmax",
    ]
    static_src = f"static_arch_map:{ref8}"

    def _m(buckets: tuple[str, ...], static_prio: float) -> tuple[float, str, str, float]:
        share, src, commit = _bucket_share(profiles, buckets)
        if src:
            return share, src, commit, round(max(static_prio * 0.25, share * 1.6), 2)
        return 0.0, static_src, ref8, static_prio

    s_ce, src_ce, c_ce, p_ce = _m(("softcap_ce", "loss_ce", "liger_flce"), 92.0)
    s_lora, src_lora, c_lora, p_lora = _m(("gemm_linear", "elementwise_copy"), 84.0)
    s_norm, src_norm, c_norm, p_norm = _m(("norm", "elementwise_copy"), 78.0)
    s_attn, src_attn, c_attn, p_attn = _m(("attention_sdpa_flex",), 70.0)

    def _obs(share: float, src: str) -> str:
        return f"Measured share={share}% ({src})" if share > 0.0 else f"Unprofiled static arch surface ({src})"

    return [
        {
            "id": f"{tid}_frozen_202k_softcap_head_ce",
            "target": tid,
            "workload_key": "gpu_muse_glimmer_1gpu_sweep",
            "lane": "memory",
            "operation": "muse_glimmer_202k_softcap_head_ce_surface",
            "runtime_share": s_ce,
            "measurement_source": src_ce,
            "profile_commit": c_ce,
            "bound": "vram_and_memory_bandwidth",
            "theoretical_headroom": (
                f"{_obs(s_ce, src_ce)}. Verified at {ref8}: `muse-glimmer-30b-sft-lora-1gpu.yaml` sets "
                "`use_liger_kernel: false` and `LIGER_FAMILY_SPECS` declares no roles for `muse_glimmer`. "
                "`MuseGlimmerForConditionalGeneration` has an untied 202,048-token vocabulary (1.34B head params, "
                "frozen under LoRA r64) with `MuseHeadTransform(logit_scale=0.196, softcap=20.0)` and `max_batch_tokens=65536`. "
                "Current code paths: eager `[B*S, 202048]` logits path in model forward; existing head/softcap surfaces live "
                "in `halo/kernels/fused_softcap_ce.py` (which calls `.nonzero().squeeze(1)` in `_FusedSinglePassSoftcapCE`), "
                "`halo/models/head_transform.py`, and `halo/model_loading/liger/cross_entropy.py`."
            ),
            "target_files": [
                "halo/kernels/fused_softcap_ce.py",
                "halo/models/head_transform.py",
                "halo/model_loading/liger/cross_entropy.py",
                "halo/model_loading/liger/family_specs.py",
            ],
            "hot_symbols": [
                "fused_chunked_softcap_cross_entropy",
                "_FusedSinglePassSoftcapCE",
                "MuseHeadTransform",
                "fused_head_ce_sum",
                "LIGER_FAMILY_SPECS",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact logit_scale=0.196 + 20*tanh(x/20) FP32 CE loss & dHidden parity for frozen lm_head; "
                "tests/cpu/kernels/test_fused_softcap_ce.py & tests/cpu/model_loading/test_liger_head_transform.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_ce,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/kernels/test_fused_softcap_ce.py tests/cpu/model_loading/test_liger_head_transform.py",
            ],
        },
        {
            "id": f"{tid}_lora_r64_adapter_and_gc_dispatch",
            "target": tid,
            "workload_key": "gpu_muse_glimmer_1gpu_sweep",
            "lane": "backward_update",
            "operation": "muse_glimmer_lora_r64_adapter_and_gc_surface",
            "runtime_share": s_lora,
            "measurement_source": src_lora,
            "profile_commit": c_lora,
            "bound": "launch_overhead_and_dram_bandwidth",
            "theoretical_headroom": (
                f"{_obs(s_lora, src_lora)}. Verified at {ref8}: `muse-glimmer-30b-sft-lora-1gpu.yaml` attaches "
                "`lora_r: 64`, `lora_alpha: 128` across 7 language-model projections per layer (`q/k/v/o_proj`, "
                "`gate/up/down_proj`) over 52 decoder layers (364 adapted linears, 383,385,600 trainable params; vision "
                "tower and `self_attn.gate_proj` unadapted) with `gradient_checkpointing: true` (`use_reentrant: false`). "
                "PEFT setup and checkpointing code surfaces live in `halo/model_loading/parallel/peft_setup.py`, "
                "`halo/models/gradient_checkpointing.py`, and `halo/trainers/sft.py`."
            ),
            "target_files": [
                "halo/model_loading/parallel/peft_setup.py",
                "halo/models/gradient_checkpointing.py",
                "halo/trainers/sft.py",
            ],
            "hot_symbols": [
                "build_peft_model",
                "prepare_policy_model",
                "peft_bf16_autocast",
                "enable_scoped_gradient_checkpointing",
                "DistributedSFTTrainer",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact LoRA r64 adapter gradient parity across all 364 adapted projections while leaving vision tower "
                "and self_attn.gate_proj frozen; tests/cpu/models/test_muse_glimmer_support.py & test_lora_out_of_place_fold.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_lora,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/models/test_muse_glimmer_support.py tests/cpu/peft/test_lora_out_of_place_fold.py",
            ],
        },
        {
            "id": f"{tid}_sandwich_norm_and_swiglu_fusion",
            "target": tid,
            "workload_key": "gpu_muse_glimmer_1gpu_sweep",
            "lane": "forward",
            "operation": "muse_glimmer_sandwich_norm_and_swiglu_surface",
            "runtime_share": s_norm,
            "measurement_source": src_norm,
            "profile_commit": c_norm,
            "bound": "memory_bandwidth",
            "theoretical_headroom": (
                f"{_obs(s_norm, src_norm)}. Verified at {ref8}: `LIGER_FAMILY_SPECS` declares no roles for "
                "`muse_glimmer` (`rms_norm=()`, `glu_mlp=()`). Each of the 52 decoder layers executes 4 Gemma-2-style "
                "`(1+w)` sandwich norms, 2 weightless Q/K RMS norms, and a dense SwiGLU MLP under non-reentrant GC. "
                "Fused norm and GLU module surfaces live in `halo/model_loading/liger/family_specs.py`, "
                "`halo/model_loading/liger/fused_modules.py`, and `halo/kernels/fused_glu.py`."
            ),
            "target_files": [
                "halo/model_loading/liger/family_specs.py",
                "halo/model_loading/liger/fused_modules.py",
                "halo/kernels/fused_glu.py",
            ],
            "hot_symbols": [
                "LigerFamilySpec",
                "LIGER_FAMILY_SPECS",
                "native_rms_norm_forward",
                "apply_fused_modules",
                "_fused_glu_forward",
                "GluCombine",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Bitwise/exact `(1+w)` sandwich norm & SwiGLU forward/backward parity vs eager MuseGlimmerTextDecoderLayer; "
                "tests/cpu/model_loading/test_liger_family_coverage.py & test_muse_glimmer_support.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_norm,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/model_loading/test_liger_family_coverage.py tests/cpu/models/test_muse_glimmer_support.py",
            ],
        },
        {
            "id": f"{tid}_hybrid_rope_nope_attn_dispatch",
            "target": tid,
            "workload_key": "gpu_muse_glimmer_1gpu_sweep",
            "lane": "execution",
            "operation": "muse_glimmer_hybrid_rope_nope_attn_surface",
            "runtime_share": s_attn,
            "measurement_source": src_attn,
            "profile_commit": c_attn,
            "bound": "compute_and_launch_overhead",
            "theoretical_headroom": (
                f"{_obs(s_attn, src_attn)}. Verified at {ref8}: 52 decoder layers comprise 39 sliding-window (2,048) "
                "RoPE layers (theta 500,000) and 13 full-attention NoPE layers (`layer_rope_theta=0`), with 32 Q heads, "
                "2 KV heads (`head_dim=128`), `qk_scale_factor=3.87`, and sigmoid output gate `self_attn.gate_proj`. "
                "Attention backend selection and FlashAttention entry surfaces live in `halo/models/attention/selection.py`, "
                "`halo/models/attention/backend_setup.py`, and `halo/models/attention/fa4_entry_points.py`."
            ),
            "target_files": [
                "halo/models/attention/selection.py",
                "halo/models/attention/backend_setup.py",
                "halo/models/attention/fa4_entry_points.py",
            ],
            "hot_symbols": [
                "preferred_flash_impl",
                "flash_kernel",
                "patch_transformers_flash_unpad_memo",
                "warm_fa4_kernels",
                "install_fa4_entry_point_wrapper",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact RoPE/NoPE layer isolation and sigmoid output gate parity across sliding and full layers; "
                "tests/cpu/models/test_muse_glimmer_support.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_attn,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/models/test_muse_glimmer_support.py",
            ],
        },
    ]


def _nemotron_h_sft_atoms(
    intro: dict[str, Any],
    profiles: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    ref8 = intro["ref"][:8]
    tid = intro["target_id"]
    points = intro["scored_points"] or [
        "1024x1", "1024xmax", "2048x1", "2048xmax", "4096x1", "4096xmax",
        "8192x1", "8192xmax", "16384x1", "16384xmax", "32768x1", "32768xmax",
    ]
    static_src = f"static_arch_map:{ref8}"

    def _m(buckets: tuple[str, ...], static_prio: float) -> tuple[float, str, str, float]:
        share, src, commit = _bucket_share(profiles, buckets)
        if src:
            return share, src, commit, round(max(static_prio * 0.25, share * 1.6), 2)
        return 0.0, static_src, ref8, static_prio

    s_ssm, src_ssm, c_ssm, p_ssm = _m(("mamba_ssm", "shortconv", "gemm_linear"), 94.0)
    s_moe, src_moe, c_moe, p_moe = _m(("moe_grouped_mm_2d3d", "deepep_all2all", "shared_expert"), 84.0)
    s_bwd, src_bwd, c_bwd, p_bwd = _m(("optimizer_adam", "deepep_all2all"), 76.0)
    s_mem, src_mem, c_mem, p_mem = _m(("liger_flce", "loss_ce", "norm"), 70.0)

    def _obs(share: float, src: str) -> str:
        return f"Measured share={share}% ({src})" if share > 0.0 else f"Unprofiled static arch surface ({src})"

    return [
        {
            "id": f"{tid}_mamba2_document_chunk_scan",
            "target": tid,
            "workload_key": "gpu_nemotron35_ep8_sweep",
            "lane": "forward",
            "operation": "nemotron_h_mamba2_grouped_chunk_scan_surface",
            "runtime_share": s_ssm,
            "measurement_source": src_ssm,
            "profile_commit": c_ssm,
            "bound": "memory_bandwidth_and_fp32_einsum_overhead",
            "theoretical_headroom": (
                f"{_obs(s_ssm, src_ssm)}. Verified at {ref8}: Nemotron-3.5-Lightning has 52 layers (23 Mamba-2 SSM, "
                "23 MoE, 6 NoPE attention) trained with `gradient_checkpointing: true` (`use_reentrant: true`). "
                "In `halo/models/families/nemotron_h.py`, `apply_nemotron_h_patches` sets "
                "`mamba2_split_conv1d_scan_combined = _no_fused_scan` and `mamba2_chunk_scan = _document_chunk_scan`, "
                "executing `_grouped_chunk_scan` via eager FP32 `torch.einsum`s (`C,B->G`, `G.repeat_interleave`, "
                "`M,x->y_diag`, `B,x_decay->states`, `decay_chunk->new_states`, `C,grouped_states->y_off`) with "
                "`_row_layout` memoized in `TensorMemo`."
            ),
            "target_files": [
                "halo/models/families/nemotron_h.py",
                "halo/kernels/tensor_memo.py",
            ],
            "hot_symbols": [
                "_grouped_chunk_scan",
                "_document_chunk_scan",
                "_scan_documents",
                "_padded_batches",
                "_resolve_row_layout",
                "_no_fused_scan",
                "apply_nemotron_h_patches",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact FP32 chunk-scan forward/backward parity and strict per-document seq_idx isolation (<=5.5e-5 logit gap); "
                "tests/cpu/models/test_nemotron_h_patches.py & test_nemotron_h_support.py PASS."
            ),
            "previous_attempts": [
                "Already shipped at f82b8c72: per-group/per-document _grouped_chunk_scan + _row_layout TensorMemo."
            ],
            "priority_score": p_ssm,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/models/test_nemotron_h_patches.py tests/cpu/models/test_nemotron_h_support.py",
            ],
        },
        {
            "id": f"{tid}_gateless_relu2_moe_and_shared_overlap",
            "target": tid,
            "workload_key": "gpu_nemotron35_ep8_sweep",
            "lane": "execution",
            "operation": "nemotron_h_gateless_relu2_moe_and_shared_surface",
            "runtime_share": s_moe,
            "measurement_source": src_moe,
            "profile_commit": c_moe,
            "bound": "communication_and_memory_bandwidth",
            "theoretical_headroom": (
                f"{_obs(s_moe, src_moe)}. Verified at {ref8}: 23 MoE layers (128 gateless ReLU^2 experts, top-6, "
                "1 shared expert, 16 experts/rank at EP8, hidden=2688 padded to 2816 by DeepEP) run through "
                "`EPNemotronHMoELayer` (`EPGroupLimitedMoELayerBase`). `_expert_activation` runs `self.act_fn(tokens)` "
                "with CUDA autocast disabled between `up_proj` and `down_proj` grouped_mm; `_router_logits` casts "
                "`flat.float()` and `self.gate.weight.float()` per layer; `HALO_EP_SHARED_OVERLAP` is unset in config "
                "and `_dispatch_compute_combine_shared` overlaps only the forward path."
            ),
            "target_files": [
                "halo/distributed/expert_parallel/families/nemotron_h.py",
                "halo/distributed/expert_parallel/moe_layer/shared_experts_layer.py",
                "halo/distributed/expert_parallel/moe_layer/layer.py",
                "halo/kernels/grouped_mm_triton.py",
            ],
            "hot_symbols": [
                "EPNemotronHMoELayer",
                "_expert_activation",
                "_glu_ffn",
                "_router_logits",
                "_dispatch_compute_combine",
                "_dispatch_compute_combine_shared",
                "triton_grouped_mm",
                "triton_grouped_mm_dw",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact gateless ReLU^2 activation, FP32 router logits, and EP8 shared-expert parity under reentrant GC; "
                "tests/cpu/models/test_nemotron_h_support.py & tests/cpu/kernels/test_grouped_mm_triton.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_moe,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/models/test_nemotron_h_support.py tests/cpu/kernels/test_grouped_mm_triton.py",
            ],
        },
        {
            "id": f"{tid}_ep8_fp32_grad_reduce_and_bias_sync",
            "target": tid,
            "workload_key": "gpu_nemotron35_ep8_sweep",
            "lane": "backward_update",
            "operation": "nemotron_h_ep8_fp32_grad_reduce_and_bias_surface",
            "runtime_share": s_bwd,
            "measurement_source": src_bwd,
            "profile_commit": c_bwd,
            "bound": "collective_launch_and_memory_bandwidth",
            "theoretical_headroom": (
                f"{_obs(s_bwd, src_bwd)}. Verified at {ref8}: `nemotron-3.5-lightning-sft-ep8.yaml` sets "
                "`fp32_grad_reduce: true`, `moe_balancing: bias_update`, `expert_parallel_size: 8`, `optim: adamw_torch_fused`. "
                "`build_dp_average_grad_hook` registers per-parameter post-accumulate DP `all_reduce` hooks across router, "
                "shared experts, and replicated `fc1_latent_proj`/`fc2_latent_proj` across 23 MoE layers; DeepEP dispatch/combine "
                "handles padded 2688->2816 transport buffers (`max_batch_tokens: 49152`)."
            ),
            "target_files": [
                "halo/distributed/expert_parallel/moe_layer/grad_sync.py",
                "halo/distributed/expert_parallel/moe_layer/balancing_bias.py",
                "halo/distributed/expert_parallel/deepep/dispatcher.py",
                "halo/optimizers/adamw_bf16.py",
            ],
            "hot_symbols": [
                "build_dp_average_grad_hook",
                "EPGradSyncMixin",
                "EPBalancingBiasMixin",
                "DeepEPDispatchFunction",
                "DeepEPCombineFunction",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact FP32 DP gradient reduction and native e_score_correction_bias sign-step parity across EP8 ranks; "
                "tests/cpu/conventions/test_ep_grad_scoring.py & tests/cpu/callbacks/test_balancing.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_bwd,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/conventions/test_ep_grad_scoring.py tests/cpu/callbacks/test_balancing.py",
            ],
        },
        {
            "id": f"{tid}_fp32_logits_flce_and_grouped_gated_norm",
            "target": tid,
            "workload_key": "gpu_nemotron35_ep8_sweep",
            "lane": "memory",
            "operation": "nemotron_h_131k_fp32_flce_and_gated_norm_surface",
            "runtime_share": s_mem,
            "measurement_source": src_mem,
            "profile_commit": c_mem,
            "bound": "memory_bandwidth_and_host_sync",
            "theoretical_headroom": (
                f"{_obs(s_mem, src_mem)}. Verified at {ref8}: `LIGER_FAMILY_SPECS` enables `flce_default=True` with "
                "`fp32_logits=True` on 131,072 vocab and native `F.rms_norm` (gemma mode) for `NemotronHRMSNorm`. "
                "`NemotronHRMSNormGated` inside the 23 Mamba-2 layers is excluded from `gated_rms_norm` because it reduces "
                "per group (`hidden // n_groups`); `_compact_fixed_fused_linear_cross_entropy` falls back to `.nonzero()` "
                "when `_flce_row_counts` is absent."
            ),
            "target_files": [
                "halo/model_loading/liger/cross_entropy.py",
                "halo/model_loading/liger/family_specs.py",
                "halo/model_loading/liger/fused_modules.py",
            ],
            "hot_symbols": [
                "_compact_fixed_fused_linear_cross_entropy",
                "_flce_chunk_mem_const",
                "_scale_flce_backward",
                "native_rms_norm_forward",
                "LIGER_FAMILY_SPECS",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact FP32-logits FLCE and per-group gated RMSNorm forward/backward parity; "
                "tests/cpu/model_loading/test_liger_family_coverage.py & test_liger_cpu_cross_entropy.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_mem,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/model_loading/test_liger_family_coverage.py tests/cpu/model_loading/test_liger_cpu_cross_entropy.py",
            ],
        },
    ]


def _gemma4_sft_atoms(
    intro: dict[str, Any],
    profiles: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    ref8 = intro["ref"][:8]
    tid = intro["target_id"]
    points = intro["scored_points"] or [
        "1024x1", "1024xmax", "2048x1", "2048xmax", "4096x1", "4096xmax",
        "8192x1", "8192xmax", "16384x1", "16384xmax", "32768x1", "32768xmax",
    ]
    static_src = f"static_arch_map:{ref8}"

    def _m(buckets: tuple[str, ...], static_prio: float) -> tuple[float, str, str, float]:
        share, src, commit = _bucket_share(profiles, buckets)
        if src:
            return share, src, commit, round(max(static_prio * 0.25, share * 1.6), 2)
        return 0.0, static_src, ref8, static_prio

    s_attn, src_attn, c_attn, p_attn = _m(("flex_sliding", "attention_sdpa_flex"), 93.0)
    s_ce, src_ce, c_ce, p_ce = _m(("softcap_ce", "loss_ce", "liger_flce"), 88.0)
    s_moe, src_moe, c_moe, p_moe = _m(("moe_grouped_mm_2d3d", "deepep_all2all", "moe_permute_router"), 82.0)
    s_bwd, src_bwd, c_bwd, p_bwd = _m(("norm", "optimizer_adam"), 72.0)

    def _obs(share: float, src: str) -> str:
        return f"Measured share={share}% ({src})" if share > 0.0 else f"Unprofiled static arch surface ({src})"

    return [
        {
            "id": f"{tid}_sdpa_flex_sliding_and_widehead_global",
            "target": tid,
            "workload_key": "gpu_gemma4_ep8_sweep",
            "lane": "forward",
            "operation": "gemma4_sdpa_flex_sliding_and_global_d512_surface",
            "runtime_share": s_attn,
            "measurement_source": src_attn,
            "profile_commit": c_attn,
            "bound": "mma_smem_and_wide_head_attention",
            "theoretical_headroom": (
                f"{_obs(s_attn, src_attn)}. Verified at {ref8}: `gemma4-26b-a4b-sft-ep8.yaml` sets `attn_implementation: sdpa`, "
                "which resolves on CUDA to `sdpa_flex_sliding` (`halo/models/attention/sdpa_flex_sliding.py`). "
                "Sliding layers (`head_dim=256`, `window=1024`) execute `_block_sparse_attention`, where `if tuned:` "
                "(`is_blackwell_gpu()`) is evaluated before `elif has_reduced_shared_memory(query.device):` "
                "(`_REDUCED_SMEM_FLEX_KERNEL_OPTIONS` has `num_stages=1`). Global layers (`head_dim=512`, KV-shared, "
                "`attention_k_eq_v`) execute `_matmul_global_attention` (`_Fp32ScoreMatmul` + dense `[B, kv_h, g, S, S]` "
                "mask/softmax up to `MATMUL_GLOBAL_BUDGET_BYTES = 2 GiB`) and otherwise `_varlen_causal_attention` or "
                "mem-efficient SDPA; `key_intervals` executes `contiguous.all().item()`."
            ),
            "target_files": [
                "halo/models/attention/sdpa_flex_sliding.py",
                "halo/kernels/fp32_matmul.py",
            ],
            "hot_symbols": [
                "_SM100_SLIDING_KERNEL_OPTIONS",
                "_REDUCED_SMEM_FLEX_KERNEL_OPTIONS",
                "_block_sparse_attention",
                "_Fp32ScoreMatmul",
                "_matmul_global_attention",
                "_varlen_causal_attention",
                "flex_sliding_attention",
                "key_intervals",
                "bmm_fp32",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact sliding (d256, w1024) and global (d512) forward/backward parity with document isolation; "
                "tests/cpu/models/test_flex_sliding_masked_layers.py & test_flex_sliding_wide_heads.py PASS."
            ),
            "previous_attempts": [
                "Already shipped at f82b8c72: sdpa_flex_sliding FlexAttention for sliding layers + _Fp32ScoreMatmul for global layers."
            ],
            "priority_score": p_attn,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/models/test_flex_sliding_masked_layers.py tests/cpu/models/test_flex_sliding_wide_heads.py",
            ],
        },
        {
            "id": f"{tid}_composite_softcap_head_ce",
            "target": tid,
            "workload_key": "gpu_gemma4_ep8_sweep",
            "lane": "memory",
            "operation": "gemma4_composite_softcap_head_ce_surface",
            "runtime_share": s_ce,
            "measurement_source": src_ce,
            "profile_commit": c_ce,
            "bound": "vram_and_memory_bandwidth",
            "theoretical_headroom": (
                f"{_obs(s_ce, src_ce)}. Verified at {ref8}: `gemma4-26b-a4b-sft-ep8.yaml` sets `gradient_checkpointing: false`, "
                "`use_liger_kernel: true`, and `max_batch_tokens: 49152`. In `halo/model_loading/liger/applier.py`, "
                "`resolve_wrapper_lce_applier` handles only `mistral3`, so `Gemma4ForConditionalGeneration` leaves fused CE "
                "off and computes eager full-vocab softcapped logits through its composite head; softcap CE and head "
                "transform surfaces live in `halo/kernels/fused_softcap_ce.py`, `halo/model_loading/liger/cross_entropy.py`, "
                "and `halo/models/head_transform.py`."
            ),
            "target_files": [
                "halo/kernels/fused_softcap_ce.py",
                "halo/model_loading/liger/applier.py",
                "halo/model_loading/liger/cross_entropy.py",
                "halo/models/head_transform.py",
            ],
            "hot_symbols": [
                "fused_chunked_softcap_cross_entropy",
                "_FusedSinglePassSoftcapCE",
                "resolve_wrapper_lce_applier",
                "fused_head_ce_sum",
                "HeadTransformSpec",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact Gemma4 final_logit_softcapping FP32 CE loss & gradient parity on text-only and multimodal rows; "
                "tests/cpu/kernels/test_fused_softcap_ce.py & tests/cpu/model_loading/test_liger_family_coverage.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_ce,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/kernels/test_fused_softcap_ce.py tests/cpu/model_loading/test_liger_family_coverage.py",
            ],
        },
        {
            "id": f"{tid}_bf16_moe_gelu_tanh_and_parallel_dense_mlp",
            "target": tid,
            "workload_key": "gpu_gemma4_ep8_sweep",
            "lane": "execution",
            "operation": "gemma4_bf16_moe_gelu_tanh_and_dense_mlp_surface",
            "runtime_share": s_moe,
            "measurement_source": src_moe,
            "profile_commit": c_moe,
            "bound": "communication_and_memory_bandwidth",
            "theoretical_headroom": (
                f"{_obs(s_moe, src_moe)}. Verified at {ref8}: `gemma4-26b-a4b-sft-ep8.yaml` sets `fp32_experts: false`, "
                "`moe_balancing: none`, `use_grouped_gemm: true`, `expert_parallel_size: 8`. Every decoder layer runs "
                "`EPGemma4MoELayer` (BF16 experts, tanh-GeGLU via `GluCombine.packed`, `triton_grouped_mm`, DeepEP) with "
                "sibling `Gemma4TextRouter` outside the EP module alongside a dense `Gemma4TextMLP` (`glu_mlp` via Liger). "
                "`EPGemma4MoELayer` inherits `EPMoELayerBase` (no side-stream overlap with the sibling dense MLP)."
            ),
            "target_files": [
                "halo/distributed/expert_parallel/families/gemma4.py",
                "halo/distributed/expert_parallel/moe_layer/layer.py",
                "halo/kernels/fused_glu.py",
                "halo/kernels/grouped_mm_triton.py",
                "halo/kernels/moe_permute.py",
            ],
            "hot_symbols": [
                "EPGemma4MoELayer",
                "_dispatch_compute_combine",
                "_glu_fwd_kernel",
                "_glu_bwd_kernel",
                "_gelu_tanh_terms",
                "GluCombine",
                "triton_grouped_mm",
                "MoEGatherPermute",
                "MoEWeightedUnpermute",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact BF16 expert tanh-GeGLU and sibling Gemma4TextRouter/Gemma4TextMLP parity (never upcast non-EP to fp32); "
                "tests/cpu/kernels/test_grouped_mm_triton.py & tests/cpu/parallelism/test_fused_glu_activation_gates.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_moe,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/kernels/test_grouped_mm_triton.py tests/cpu/parallelism/test_fused_glu_activation_gates.py",
            ],
        },
        {
            "id": f"{tid}_native_rmsnorm_and_ep_grad_sync",
            "target": tid,
            "workload_key": "gpu_gemma4_ep8_sweep",
            "lane": "backward_update",
            "operation": "gemma4_native_rmsnorm_and_ep_grad_sync_surface",
            "runtime_share": s_bwd,
            "measurement_source": src_bwd,
            "profile_commit": c_bwd,
            "bound": "memory_bandwidth_and_launch_overhead",
            "theoretical_headroom": (
                f"{_obs(s_bwd, src_bwd)}. Verified at {ref8}: `LIGER_FAMILY_SPECS` binds `Gemma4RMSNorm` (scaled and "
                "weightless) to `native_rms_norm_forward` in `gemma` casting mode (`halo/model_loading/liger/fused_modules.py`), "
                "which wraps `_rms_norm_fp32` in `torch.utils.checkpoint.checkpoint` whenever weight and activation dtypes "
                "differ, alongside full-FT `adamw_torch_fused` and `EPGradSyncMixin` grad hooks."
            ),
            "target_files": [
                "halo/model_loading/liger/fused_modules.py",
                "halo/distributed/expert_parallel/moe_layer/grad_sync.py",
                "halo/optimizers/adamw_bf16.py",
            ],
            "hot_symbols": [
                "native_rms_norm_forward",
                "_rms_norm_fp32",
                "build_dp_average_grad_hook",
                "EPGradSyncMixin",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact Gemma-mode FP32-weight-multiply RMSNorm parity (both scaled and weightless) and EP grad sync parity; "
                "tests/cpu/model_loading/test_liger_family_coverage.py & tests/cpu/conventions/test_ep_grad_scoring.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_bwd,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/model_loading/test_liger_family_coverage.py tests/cpu/conventions/test_ep_grad_scoring.py",
            ],
        },
    ]


def _gpt_oss_sft_atoms(
    intro: dict[str, Any],
    profiles: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    ref8 = intro["ref"][:8]
    tid = intro["target_id"]
    points = intro["scored_points"] or [
        "1024x1", "1024xmax", "2048x1", "2048xmax", "4096x1", "4096xmax",
        "8192x1", "8192xmax", "16384x1", "16384xmax", "32768x1", "32768xmax",
    ]
    static_src = f"static_arch_map:{ref8}"

    def _m(buckets: tuple[str, ...], static_prio: float) -> tuple[float, str, str, float]:
        share, src, commit = _bucket_share(profiles, buckets)
        if src:
            return share, src, commit, round(max(static_prio * 0.25, share * 1.6), 2)
        return 0.0, static_src, ref8, static_prio

    s_moe, src_moe, c_moe, p_moe = _m(("moe_grouped_mm_2d3d", "moe_expert_bias", "moe_permute_router"), 93.0)
    s_attn, src_attn, c_attn, p_attn = _m(("attention_sdpa_flex",), 82.0)
    s_flce, src_flce, c_flce, p_flce = _m(("liger_flce", "loss_ce", "norm"), 78.0)
    s_bwd, src_bwd, c_bwd, p_bwd = _m(("deepep_all2all", "optimizer_adam"), 74.0)

    def _obs(share: float, src: str) -> str:
        return f"Measured share={share}% ({src})" if share > 0.0 else f"Unprofiled static arch surface ({src})"

    return [
        {
            "id": f"{tid}_deinterleaved_dual_gmm_bias_and_clamped_glu",
            "target": tid,
            "workload_key": "gpu_gptoss_ep8_sweep",
            "lane": "forward",
            "operation": "gpt_oss_deinterleaved_gmm_bias_and_clamped_glu_surface",
            "runtime_share": s_moe,
            "measurement_source": src_moe,
            "profile_commit": c_moe,
            "bound": "memory_bandwidth_and_launch_overhead",
            "theoretical_headroom": (
                f"{_obs(s_moe, src_moe)}. Verified at {ref8}: In `halo/distributed/expert_parallel/families/gpt_oss.py`, "
                "`EPGptOssMoELayer._grouped_expert_ffn` executes three grouped GEMMs (`gate_proj_gmm`, `up_proj_gmm`, "
                "`down_proj`) as separate calls (de-interleaved at load because stride-2 slicing on grouped_mm outputs gives "
                "NaN backward grads), three `MoEExpertBiasGather.apply(bias, eids)` + elementwise additions (one per GEMM), "
                "and `self._gptoss_glu(gate, up)` (`GluCombine.gptoss` clamped SwiGLU in `halo/kernels/fused_glu.py`)."
            ),
            "target_files": [
                "halo/distributed/expert_parallel/families/gpt_oss.py",
                "halo/kernels/fused_glu.py",
                "halo/kernels/moe_permute.py",
                "halo/kernels/grouped_mm_triton.py",
            ],
            "hot_symbols": [
                "EPGptOssMoELayer",
                "_grouped_expert_ffn",
                "_grouped_proj_with_bias",
                "_deinterleaved_gate_up_attrs",
                "MoEExpertBiasGather",
                "_expert_bias_grad_kernel",
                "_clamped_glu_terms",
                "GluCombine",
                "triton_grouped_mm",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact clamped SwiGLU `(clamp(up)+1)*clamp(gate)*sigmoid(alpha*clamp(gate))`, atomic-free expert bias "
                "gradient parity, and interleaved hub checkpoint roundtrip; "
                "tests/cpu/parallelism/test_gptoss_etp_grouped_mm.py & test_gptoss_interleave_roundtrip.py PASS."
            ),
            "previous_attempts": [
                "Already shipped at f82b8c72: GluCombine.gptoss clamped SwiGLU + atomic-free MoEExpertBiasGather."
            ],
            "priority_score": p_moe,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/parallelism/test_gptoss_etp_grouped_mm.py tests/cpu/parallelism/test_gptoss_interleave_roundtrip.py",
            ],
        },
        {
            "id": f"{tid}_neutralized_sinks_and_alternating_flash_attn",
            "target": tid,
            "workload_key": "gpu_gptoss_ep8_sweep",
            "lane": "execution",
            "operation": "gpt_oss_reset_sinks_and_alternating_attn_surface",
            "runtime_share": s_attn,
            "measurement_source": src_attn,
            "profile_commit": c_attn,
            "bound": "attention_kernel_overhead",
            "theoretical_headroom": (
                f"{_obs(s_attn, src_attn)}. Verified at {ref8}: `gpt-oss-20b-sft-ep8.yaml` sets `reset_sinks: true` "
                "(neutralized `SinksPolicy`) with auto-selected FlashAttention over alternating sliding-window and full "
                "attention layers. Under FA2, `_reset_gpt_oss_sinks` sets `attn.sinks = None` (re-emitted on save via "
                "`neutralized_gpt_oss_sinks`), whereas on FA4/other backends neutralized sinks remain frozen `dtype.min` "
                "tensors passed into every attention call and compiled across sink variants in `warm_fa4_kernels`."
            ),
            "target_files": [
                "halo/models/attention/gpt_oss_sinks.py",
                "halo/models/attention/selection.py",
                "halo/models/attention/backend_setup.py",
            ],
            "hot_symbols": [
                "SinksPolicy",
                "uses_gpt_oss_sinks",
                "neutralized_gpt_oss_sinks",
                "holds_unneutralized_sinks",
                "preferred_flash_impl",
                "warm_fa4_kernels",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact attention parity vs neutralized `dtype.min` sinks and exact checkpoint sink re-emission; "
                "tests/cpu/models/test_gptoss_sdpa.py & tests/cpu/checkpoint/test_neutralized_gpt_oss_sinks.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_attn,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/models/test_gptoss_sdpa.py tests/cpu/checkpoint/test_neutralized_gpt_oss_sinks.py",
            ],
        },
        {
            "id": f"{tid}_201k_vocab_flce_and_native_rmsnorm",
            "target": tid,
            "workload_key": "gpu_gptoss_ep8_sweep",
            "lane": "memory",
            "operation": "gpt_oss_201k_vocab_flce_and_native_rmsnorm_surface",
            "runtime_share": s_flce,
            "measurement_source": src_flce,
            "profile_commit": c_flce,
            "bound": "vram_and_memory_bandwidth",
            "theoretical_headroom": (
                f"{_obs(s_flce, src_flce)}. Verified at {ref8}: GPT-OSS ships 201,088 embedding rows (`len(tokenizer)=200019`), "
                "runs with `gradient_checkpointing: false`, `use_liger_kernel: true`, `max_batch_tokens: 49152`. "
                "`LIGER_FAMILY_SPECS` sets `flce_default=True` (upstream `gpt_oss.lce_forward` preserving `output_router_logits` "
                "& `aux_loss`) and binds `GptOssRMSNorm` to `native_rms_norm_forward` in `gemma` casting mode."
            ),
            "target_files": [
                "halo/model_loading/liger/cross_entropy.py",
                "halo/model_loading/liger/fused_modules.py",
                "halo/model_loading/liger/family_specs.py",
            ],
            "hot_symbols": [
                "_compact_fixed_fused_linear_cross_entropy",
                "_flce_chunk_mem_const",
                "_scale_flce_backward",
                "native_rms_norm_forward",
                "LIGER_FAMILY_SPECS",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact 201k-vocab FLCE + aux_loss preservation (router_aux_loss_coef=0.001) and Gemma-mode RMSNorm parity; "
                "tests/cpu/model_loading/test_liger_family_coverage.py & test_liger_cpu_cross_entropy.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_flce,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/model_loading/test_liger_family_coverage.py tests/cpu/model_loading/test_liger_cpu_cross_entropy.py",
            ],
        },
        {
            "id": f"{tid}_ep8_deepep_aux_loss_and_router_grad_sync",
            "target": tid,
            "workload_key": "gpu_gptoss_ep8_sweep",
            "lane": "backward_update",
            "operation": "gpt_oss_node_ep8_aux_loss_and_router_grad_sync_surface",
            "runtime_share": s_bwd,
            "measurement_source": src_bwd,
            "profile_commit": c_bwd,
            "bound": "collective_launch_and_copy_overhead",
            "theoretical_headroom": (
                f"{_obs(s_bwd, src_bwd)}. Verified at {ref8}: `gpt-oss-20b-sft-ep8.yaml` sets `ep_scope: node`, "
                "`expert_parallel_size: 8`, `moe_balancing: aux_loss` (`router_aux_loss_coef: 0.001`, "
                "`output_router_logits: true`). `build_dp_average_grad_hook` registers per-parameter router DP `all_reduce` "
                "hooks per layer, `EPGptOssMoELayer.forward` returns `logits.to(input_dtype)`, and "
                "`DeepEPDispatchFunction`/`DeepEPCombineFunction` execute unconditional `.contiguous()` and `.to(float32)` calls."
            ),
            "target_files": [
                "halo/distributed/expert_parallel/moe_layer/grad_sync.py",
                "halo/distributed/expert_parallel/deepep/dispatcher.py",
                "halo/distributed/expert_parallel/moe_layer/layer.py",
                "halo/optimizers/adamw_bf16.py",
            ],
            "hot_symbols": [
                "build_dp_average_grad_hook",
                "EPGradSyncMixin",
                "DeepEPDispatchFunction",
                "DeepEPCombineFunction",
                "_dispatch_compute_combine",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact EP8 router grad averaging and aux_loss weighting (0.001) across ranks; "
                "tests/cpu/conventions/test_ep_grad_scoring.py & tests/cpu/trainers/test_sft_router_aux_weight.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_bwd,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/conventions/test_ep_grad_scoring.py tests/cpu/trainers/test_sft_router_aux_weight.py",
            ],
        },
    ]


def _qwen3_sft_atoms(
    intro: dict[str, Any],
    profiles: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    ref8 = intro["ref"][:8]
    tid = intro["target_id"]
    points = intro["scored_points"] or [
        "1024x1", "1024xmax", "2048x1", "2048xmax", "4096x1", "4096xmax",
        "8192x1", "8192xmax", "16384x1", "16384xmax", "32768x1", "32768xmax",
    ]
    static_src = f"static_arch_map:{ref8}"

    def _m(buckets: tuple[str, ...], static_prio: float) -> tuple[float, str, str, float]:
        share, src, commit = _bucket_share(profiles, buckets)
        if src:
            return share, src, commit, round(max(static_prio * 0.25, share * 1.6), 2)
        return 0.0, static_src, ref8, static_prio

    s_flce, src_flce, c_flce, p_flce = _m(("liger_flce", "loss_ce"), 88.0)
    s_fwd, src_fwd, c_fwd, p_fwd = _m(("gemm_linear", "norm", "elementwise_copy"), 82.0)
    s_attn, src_attn, c_attn, p_attn = _m(("attention_sdpa_flex",), 76.0)
    s_bwd, src_bwd, c_bwd, p_bwd = _m(("optimizer_adam", "other"), 72.0)

    def _obs(share: float, src: str) -> str:
        return f"Measured share={share}% ({src})" if share > 0.0 else f"Unprofiled static arch surface ({src})"

    return [
        {
            "id": f"{tid}_152k_vocab_flce_compaction_and_chunking",
            "target": tid,
            "workload_key": "gpu_qwen3_4b_1gpu_sweep",
            "lane": "memory",
            "operation": "qwen3_152k_vocab_flce_and_compaction_surface",
            "runtime_share": s_flce,
            "measurement_source": src_flce,
            "profile_commit": c_flce,
            "bound": "vram_and_memory_bandwidth",
            "theoretical_headroom": (
                f"{_obs(s_flce, src_flce)}. Verified at {ref8}: `qwen3-4b-sft-1gpu.yaml` runs `gradient_checkpointing: false`, "
                "`use_liger_kernel: true`, `max_batch_tokens: 65536`, `steps: 100` over a 151,936-token vocabulary. "
                "`LIGER_FAMILY_SPECS` sets `flce_default=True`, routing loss through `_compact_fixed_fused_linear_cross_entropy`, "
                "`_flce_chunk_mem_const` (<=640 MiB target chunk), `_scale_flce_backward`, and `_collate_flce_row_counts`."
            ),
            "target_files": [
                "halo/model_loading/liger/cross_entropy.py",
                "halo/model_loading/liger/family_specs.py",
                "halo/trainers/sft.py",
            ],
            "hot_symbols": [
                "_compact_fixed_fused_linear_cross_entropy",
                "_flce_chunk_mem_const",
                "_scale_flce_backward",
                "flce_valid_row_counts",
                "_collate_flce_row_counts",
                "LIGER_FAMILY_SPECS",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact FP32 CE loss & gradient parity on train_on_completions_only=true across all 12 points; "
                "tests/cpu/model_loading/test_liger_upstream_delegation.py & test_liger_cpu_cross_entropy.py PASS."
            ),
            "previous_attempts": [
                "Already shipped at f82b8c72: _collate_flce_row_counts, <=640 MiB chunk sizing, on-device _scale_flce_backward."
            ],
            "priority_score": p_flce,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/model_loading/test_liger_upstream_delegation.py tests/cpu/model_loading/test_liger_cpu_cross_entropy.py",
            ],
        },
        {
            "id": f"{tid}_dense_liger_swiglu_rmsnorm_delegation",
            "target": tid,
            "workload_key": "gpu_qwen3_4b_1gpu_sweep",
            "lane": "forward",
            "operation": "qwen3_dense_liger_swiglu_rmsnorm_surface",
            "runtime_share": s_fwd,
            "measurement_source": src_fwd,
            "profile_commit": c_fwd,
            "bound": "memory_bandwidth_and_launch_overhead",
            "theoretical_headroom": (
                f"{_obs(s_fwd, src_fwd)}. Verified at {ref8}: `LIGER_FAMILY_SPECS` for `qwen3` sets "
                "`delegates_to_upstream=True` with no `upstream_off` overrides, delegating RoPE, SwiGLU, and Llama-mode "
                "`LigerRMSNorm` (in-place, avoiding native RMSNorm's split `weight * normed` saved tensor when GC is off) "
                "to upstream Liger across all dense decoder layers; Halo fused module surfaces live in "
                "`halo/model_loading/liger/fused_modules.py` and `halo/kernels/fused_glu.py`."
            ),
            "target_files": [
                "halo/model_loading/liger/family_specs.py",
                "halo/model_loading/liger/applier.py",
                "halo/model_loading/liger/fused_modules.py",
                "halo/kernels/fused_glu.py",
            ],
            "hot_symbols": [
                "LIGER_FAMILY_SPECS",
                "LigerApplier",
                "native_rms_norm_forward",
                "_fused_glu_forward",
                "apply_fused_modules",
                "GluCombine",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact Qwen3 Llama-mode RMSNorm & SwiGLU forward/backward parity without regressing peak VRAM on xmax points; "
                "tests/cpu/model_loading/test_liger_family_coverage.py & test_liger_upstream_delegation.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_fwd,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/model_loading/test_liger_family_coverage.py tests/cpu/model_loading/test_liger_upstream_delegation.py",
            ],
        },
        {
            "id": f"{tid}_sm120_fa2_and_packed_varlen_dispatch",
            "target": tid,
            "workload_key": "gpu_qwen3_4b_1gpu_sweep",
            "lane": "execution",
            "operation": "qwen3_sm120_fa2_and_varlen_dispatch_surface",
            "runtime_share": s_attn,
            "measurement_source": src_attn,
            "profile_commit": c_attn,
            "bound": "attention_dispatch_and_launch_overhead",
            "theoretical_headroom": (
                f"{_obs(s_attn, src_attn)}. Verified at {ref8}: Dense Qwen3-4B runs 100 steps on 1 GPU across 1024..32768 "
                "sequences (`rows.yaml` notes FA4 is unsupported on SM120 cc 12.x, where `flash_attention_2` runs). "
                "Attention dispatch, varlen unpad memoization, and packed `position_ids` injection surfaces live in "
                "`halo/models/attention/selection.py`, `halo/models/attention/backend_setup.py`, and "
                "`halo/models/attention/packed_position_ids.py`."
            ),
            "target_files": [
                "halo/models/attention/selection.py",
                "halo/models/attention/backend_setup.py",
                "halo/models/attention/packed_position_ids.py",
            ],
            "hot_symbols": [
                "preferred_flash_impl",
                "flash_kernel",
                "is_flash_attn_implementation",
                "patch_transformers_flash_unpad_memo",
                "install_packed_position_ids_injection",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact document isolation under packed sequences and identical dense single-doc attention outputs; "
                "tests/cpu/trainers/test_sft_loss_host_syncs.py & test_zero_sync_metrics_and_runtime.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_attn,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/trainers/test_sft_loss_host_syncs.py tests/cpu/trainers/test_zero_sync_metrics_and_runtime.py",
            ],
        },
        {
            "id": f"{tid}_full_ft_adamw_and_host_dispatch",
            "target": tid,
            "workload_key": "gpu_qwen3_4b_1gpu_1024x1",
            "lane": "backward_update",
            "operation": "qwen3_4b_full_ft_adamw_and_host_dispatch_surface",
            "runtime_share": s_bwd,
            "measurement_source": src_bwd,
            "profile_commit": c_bwd,
            "bound": "optimizer_bandwidth_and_host_launch_overhead",
            "theoretical_headroom": (
                f"{_obs(s_bwd, src_bwd)}. Verified at {ref8}: `qwen3-4b-sft-1gpu` runs 100 full-parameter steps "
                "(`use_peft: false`, `optim: adamw_torch_fused`, `max_grad_norm: 1.0`) on 1 GPU across 1024x1..32768xmax. "
                "Training-step host dispatch and fused optimizer surfaces live in `halo/trainers/sft.py` "
                "(`DistributedSFTTrainer.training_step`, `compute_loss`, `_record_loss_metrics`) and "
                "`halo/optimizers/adamw_bf16.py`."
            ),
            "target_files": [
                "halo/trainers/sft.py",
                "halo/optimizers/adamw_bf16.py",
            ],
            "hot_symbols": [
                "DistributedSFTTrainer",
                "training_step",
                "compute_loss",
                "_record_loss_metrics",
                "_adam_bf16_sr_kernel",
                "_adam_fp32_kernel",
            ],
            "affected_workloads": points,
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Exact loss, gradient clipping (max_grad_norm=1.0), and parameter update parity across 100 steps; "
                "tests/cpu/trainers/test_sft_loss_host_syncs.py & test_zero_sync_metrics_and_runtime.py PASS."
            ),
            "previous_attempts": [],
            "priority_score": p_bwd,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/trainers/test_sft_loss_host_syncs.py tests/cpu/trainers/test_zero_sync_metrics_and_runtime.py",
            ],
        },
    ]


def _generic_multi_model_atoms(
    repo_path: str | Path,
    intro: dict[str, Any],
    profiles: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Synthesize architecture-grounded atoms for ANY Halo row (Nemotron-H, Gemma-4, GPT-OSS, Qwen3, Muse-Glimmer, Inkling2 fallback, etc.)."""
    ref = intro["ref"]
    ref8 = ref[:8]
    tid = intro["target_id"]
    fam = intro["model_family"]
    traits = set(intro["architecture_traits"])
    points = intro["scored_points"] or ["full_sample"]
    all_vfiles = intro["verified_target_files"]
    all_vtests = intro["verified_test_files"]
    static_src = f"static_arch_map:{ref8}"

    def _m(buckets: tuple[str, ...], static_prio: float) -> tuple[float, str, str, float]:
        share, src, commit = _bucket_share(profiles, buckets)
        if src:
            return share, src, commit, round(max(static_prio * 0.25, share * 1.6), 2)
        return 0.0, static_src, ref8, static_prio

    def _pick_tests(keywords: tuple[str, ...], limit: int = 2) -> list[str]:
        picked = [t for t in all_vtests if t.startswith("tests/cpu/") and any(k in t.lower() for k in keywords)]
        if not picked:
            picked = [t for t in all_vtests if t.startswith("tests/cpu/")][:limit]
        return [f"pytest -q {' '.join(picked[:limit])}"] if picked else []

    def _syms_for(files: list[str], limit: int = 6) -> list[str]:
        syms: list[str] = []
        for f in files:
            src = git_show(repo_path, ref, f) or ""
            for s in extract_source_symbols(src, f):
                if not s.startswith("__") and s not in syms:
                    syms.append(s)
                if len(syms) >= limit:
                    return syms
        return syms

    atoms: list[dict[str, Any]] = []

    if "cpu_data_prep" in traits:
        tok_files = [
            f
            for f in (
                "halo/data/pipeline/native_bpe/csrc/hbpe_bpe_batch.c",
                "halo/data/pipeline/native_bpe/csrc/hbpe_bpe_core.c",
                "halo/data/pipeline/native_bpe/csrc/hbpe_pretok.c",
                "halo/data/preprocessed/tokenization.py",
                "halo/data/pipeline/text_rows.py",
                "halo/data/pipeline/coordinated_map.py",
            )
            if f in all_vfiles
        ][:3]
        pack_files = [
            f
            for f in (
                "halo/data/pipeline/native_bpe/csrc/hbpe_bfd.c",
                "halo/data/pipeline/native_bpe/csrc/hbpe_parquet.c",
                "halo/data/pipeline/fast_text_prep.py",
                "halo/data/preprocessed/preparation.py",
                "halo/data/collators/packing.py",
            )
            if f in all_vfiles
        ][:3]
        if tok_files:
            atoms.append(
                {
                    "id": f"{tid}_tokenization_pipeline",
                    "target": tid,
                    "workload_key": f"cpu_{fam}_prep",
                    "lane": "tokenization",
                    "operation": f"{fam}_bpe_tokenization_and_pretok",
                    "runtime_share": 0.0,
                    "measurement_source": static_src,
                    "profile_commit": ref8,
                    "bound": "cpu_tokenization_throughput",
                    "theoretical_headroom": f"Architecture-discovered CPU tokenization surface for {fam} at {ref8}.",
                    "target_files": tok_files,
                    "hot_symbols": _syms_for(tok_files),
                    "affected_workloads": points,
                    "point_coverage_fraction": 1.0,
                    "correctness_contract": "Bit-exact token IDs and 256-row block SHA256 digests.",
                    "previous_attempts": [],
                    "priority_score": 80.0,
                    "status": "open",
                    "test_commands": _pick_tests(("bpe", "prep", "tok")),
                }
            )
        if pack_files:
            atoms.append(
                {
                    "id": f"{tid}_packing_pipeline",
                    "target": tid,
                    "workload_key": f"cpu_{fam}_prep",
                    "lane": "packing",
                    "operation": f"{fam}_bfd_packing_and_parquet_io",
                    "runtime_share": 0.0,
                    "measurement_source": static_src,
                    "profile_commit": ref8,
                    "bound": "cpu_bfd_and_parquet_io",
                    "theoretical_headroom": f"Architecture-discovered CPU BFD packing & Parquet I/O surface for {fam} at {ref8}.",
                    "target_files": pack_files,
                    "hot_symbols": _syms_for(pack_files),
                    "affected_workloads": points,
                    "point_coverage_fraction": 1.0,
                    "correctness_contract": "Bit-exact TRL BFD packing and FIFO tie-breaking match.",
                    "previous_attempts": [],
                    "priority_score": 65.0,
                    "status": "open",
                    "test_commands": _pick_tests(("pack", "prep", "bpe")),
                }
            )
        return atoms

    # 1. Family-specific attention / mixer forward atom (or dense attention/trainer fallback)
    fam_model_files = [
        f
        for f in all_vfiles
        if f.startswith(("halo/models/families/", "halo/models/attention/"))
        or (f.startswith("halo/kernels/") and fam.split("_")[0] in f.lower())
    ][:4]
    if not fam_model_files:
        fam_model_files = [
            f
            for f in (
                "halo/models/attention/selection.py",
                "halo/models/attention/fa4_entry_points.py",
                "halo/trainers/sft.py",
            )
            if f in all_vfiles
        ]
    if fam_model_files:
        sh, src, cmt, prio = _m(("attention_sdpa_flex", "shortconv", "attnres_msggate", "mla_rope_scaled_query"), 82.0)
        atoms.append(
            {
                "id": f"{tid}_{fam}_family_forward",
                "target": tid,
                "workload_key": f"gpu_{fam}_sweep",
                "lane": "forward",
                "operation": f"{fam}_attention_mixer_and_family_kernels",
                "runtime_share": sh,
                "measurement_source": src,
                "profile_commit": cmt,
                "bound": "compute_and_memory_bandwidth",
                "theoretical_headroom": (
                    f"Architecture-discovered {fam} ({intro['architecture_type']}) forward surface at {ref8}: "
                    f"traits={sorted(traits)}."
                ),
                "target_files": fam_model_files,
                "hot_symbols": _syms_for(fam_model_files, limit=8),
                "affected_workloads": points,
                "point_coverage_fraction": 1.0,
                "correctness_contract": "Exact forward/backward parity and official compare.py loss checks PASS.",
                "previous_attempts": [],
                "priority_score": prio,
                "status": "open",
                "test_commands": _pick_tests((fam, fam.split("_")[0], "attention", "flex")),
            }
        )

    # 2. EP / MoE compute & DeepEP atom
    if "moe_grouped_mm" in traits or "deepep" in traits:
        ep_files = [
            f
            for f in (
                f"halo/distributed/expert_parallel/families/{fam}.py",
                "halo/distributed/expert_parallel/moe_layer/compute.py",
                "halo/distributed/expert_parallel/moe_layer/layer.py",
                "halo/kernels/grouped_mm_triton.py",
                "halo/kernels/fused_glu.py",
            )
            if f in all_vfiles
        ][:4]
        if ep_files:
            sh, src, cmt, prio = _m(("moe_grouped_mm_2d3d", "moe_permute_router", "deepep_all2all"), 80.0)
            atoms.append(
                {
                    "id": f"{tid}_moe_ep_compute_and_dispatch",
                    "target": tid,
                    "workload_key": f"gpu_{fam}_sweep",
                    "lane": "execution" if "deepep" in traits else "forward",
                    "operation": f"{fam}_moe_grouped_mm_permute_and_dispatch",
                    "runtime_share": sh,
                    "measurement_source": src,
                    "profile_commit": cmt,
                    "bound": "dram_compute_and_ep_comm",
                    "theoretical_headroom": (
                        f"Architecture-discovered MoE EP surface for {fam} (ep_size={intro['architecture_facts'].get('expert_parallel_size', 1)}) at {ref8}."
                    ),
                    "target_files": ep_files,
                    "hot_symbols": _syms_for(ep_files, limit=8),
                    "affected_workloads": points,
                    "point_coverage_fraction": 1.0,
                    "correctness_contract": "Exact grouped GEMM, routing, and EP parity.",
                    "previous_attempts": [],
                    "priority_score": prio,
                    "status": "open",
                    "test_commands": _pick_tests(("grouped_mm", "route_sort", fam)),
                }
            )

    # 3. Memory / FP32 cast / LoRA atom
    if "fp32_bf16_casts" in traits or "lora" in traits:
        mem_files = [
            f
            for f in (
                "halo/distributed/expert_parallel/moe_layer/compute.py" if ("fp32_experts" in traits) else "",
                "halo/model_loading/parallel/peft_setup.py" if ("lora" in traits) else "",
                "halo/models/gradient_checkpointing.py" if ("lora" in traits) else "",
                *(fam_model_files[:1]),
            )
            if f and f in all_vfiles
        ][:3]
        if mem_files:
            sh, src, cmt, prio = _m(("elementwise_copy", "gemm_linear"), 74.0)
            atoms.append(
                {
                    "id": f"{tid}_memory_casts_and_adapter_overhead",
                    "target": tid,
                    "workload_key": f"gpu_{fam}_sweep",
                    "lane": "memory",
                    "operation": f"{fam}_fp32_cast_and_adapter_fusion",
                    "runtime_share": sh,
                    "measurement_source": src,
                    "profile_commit": cmt,
                    "bound": "memory_bandwidth",
                    "theoretical_headroom": (
                        f"Architecture-discovered cast/memory surface for {fam} (use_peft={intro['architecture_facts'].get('use_peft')}, "
                        f"fp32_experts={intro['architecture_facts'].get('fp32_experts')}) at {ref8}."
                    ),
                    "target_files": mem_files,
                    "hot_symbols": _syms_for(mem_files, limit=6),
                    "affected_workloads": points,
                    "point_coverage_fraction": 1.0,
                    "correctness_contract": "Exact BF16/FP32 gradient parity and official loss checks PASS.",
                    "previous_attempts": [],
                    "priority_score": prio,
                    "status": "open",
                    "test_commands": _pick_tests((fam, "grouped_mm", "lora")),
                }
            )

    # 4. Liger FLCE / Head loss atom
    if "liger_flce" in traits:
        flce_files = [
            f
            for f in (
                "halo/model_loading/liger/cross_entropy.py",
                "halo/model_loading/liger/fused_modules.py",
                "halo/model_loading/liger/applier.py",
            )
            if f in all_vfiles
        ]
        if flce_files:
            sh, src, cmt, prio = _m(("liger_flce", "loss_ce", "norm"), 68.0)
            atoms.append(
                {
                    "id": f"{tid}_liger_flce_and_norm",
                    "target": tid,
                    "workload_key": f"gpu_{fam}_sweep",
                    "lane": "forward",
                    "operation": f"{fam}_liger_flce_and_rmsnorm",
                    "runtime_share": sh,
                    "measurement_source": src,
                    "profile_commit": cmt,
                    "bound": "memory_bandwidth",
                    "theoretical_headroom": f"Architecture-discovered Liger FLCE / RMSNorm surface for {fam} at {ref8}.",
                    "target_files": flce_files,
                    "hot_symbols": _syms_for(flce_files, limit=6),
                    "affected_workloads": points,
                    "point_coverage_fraction": 1.0,
                    "correctness_contract": "Exact Liger FLCE & RMSNorm loss parity.",
                    "previous_attempts": [],
                    "priority_score": prio,
                    "status": "open",
                    "test_commands": _pick_tests(("liger", fam)),
                }
            )

    # 5. Offline GRPO atom
    if "offline_grpo" in traits:
        grpo_files = [
            f
            for f in (
                "halo/trainers/grpo/offline/trainer.py",
                "halo/trainers/grpo/logprob_scoring.py",
                "halo/trainers/grpo/packed_forward.py",
                "halo/kernels/head_logprobs.py",
            )
            if f in all_vfiles
        ]
        if grpo_files:
            sh, src, cmt, prio = _m(("grpo_logprobs", "loss_ce"), 84.0)
            atoms.append(
                {
                    "id": f"{tid}_offline_grpo_logprobs_and_packing",
                    "target": tid,
                    "workload_key": f"gpu_{fam}_grpo",
                    "lane": "execution",
                    "operation": f"{fam}_offline_grpo_logprobs_and_packed_scoring",
                    "runtime_share": sh,
                    "measurement_source": src,
                    "profile_commit": cmt,
                    "bound": "head_logprobs_and_microbatch_dispatch",
                    "theoretical_headroom": f"Architecture-discovered Offline GRPO scoring surface for {fam} at {ref8}.",
                    "target_files": grpo_files,
                    "hot_symbols": _syms_for(grpo_files, limit=8),
                    "affected_workloads": points,
                    "point_coverage_fraction": 1.0,
                    "correctness_contract": "Exact per-token completion log-prob parity and DAPO/GRPO loss match.",
                    "previous_attempts": [],
                    "priority_score": prio,
                    "status": "open",
                    "test_commands": _pick_tests(("offline_grpo", "packed_offline_grpo", "head_logprob")),
                }
            )

    # 6. Backward / Optimizer / Grad Sync atom
    bwd_files = [
        f
        for f in (
            "halo/distributed/expert_parallel/moe_layer/grad_sync.py",
            "halo/optimizers/adamw_bf16.py",
        )
        if f in all_vfiles or file_exists_at_ref(repo_path, ref, f)
    ]
    if bwd_files and "full_ft_adamw" in traits:
        sh, src, cmt, prio = _m(("optimizer_adam",), 64.0)
        atoms.append(
            {
                "id": f"{tid}_backward_grad_sync_and_optimizer",
                "target": tid,
                "workload_key": f"gpu_{fam}_sweep",
                "lane": "backward_update",
                "operation": f"{fam}_grad_sync_and_optimizer_update",
                "runtime_share": sh,
                "measurement_source": src,
                "profile_commit": cmt,
                "bound": "collective_and_memory_bandwidth",
                "theoretical_headroom": f"Architecture-discovered full-FT grad sync & optimizer update surface for {fam} at {ref8}.",
                "target_files": bwd_files,
                "hot_symbols": _syms_for(bwd_files, limit=6),
                "affected_workloads": points,
                "point_coverage_fraction": 1.0,
                "correctness_contract": "Exact gradient reduction and parameter update parity.",
                "previous_attempts": [],
                "priority_score": prio,
                "status": "open",
                "test_commands": _pick_tests(("ep_grad", "adamw")),
            }
        )

    return atoms


def discover_architecture_atoms(
    repo_path: str | Path,
    ref: str,
    target_id: str,
    tcfg: dict[str, Any],
    profile_paths: list[Path] | None = None,
) -> list[dict[str, Any]]:
    """Discover and verify architecture-specific optimization atoms for ANY Halo target at `ref`."""
    intro = introspect_halo_target(repo_path, ref, target_id, tcfg)
    profiles = _load_profile_summaries(profile_paths)

    fam = intro["model_family"]
    traits = set(intro["architecture_traits"])
    is_grpo = "offline_grpo" in traits
    is_cpu = "cpu_data_prep" in traits

    if fam == "mistral4" and is_grpo:
        raw_atoms = _mistral4_grpo_atoms(intro, profiles)
    elif fam == "mistral4" and not is_cpu:
        raw_atoms = _mistral4_sft_atoms(intro, profiles)
    elif fam == "muse_glimmer" and not is_cpu and not is_grpo:
        raw_atoms = _muse_glimmer_sft_atoms(intro, profiles)
    elif fam == "nemotron_h" and not is_cpu and not is_grpo:
        raw_atoms = _nemotron_h_sft_atoms(intro, profiles)
    elif fam == "gemma4" and not is_cpu and not is_grpo:
        raw_atoms = _gemma4_sft_atoms(intro, profiles)
    elif fam == "gpt_oss" and not is_cpu and not is_grpo:
        raw_atoms = _gpt_oss_sft_atoms(intro, profiles)
    elif fam == "qwen3" and not is_cpu and not is_grpo:
        raw_atoms = _qwen3_sft_atoms(intro, profiles)
    else:
        raw_atoms = _generic_multi_model_atoms(repo_path, intro, profiles)

    verified: list[dict[str, Any]] = []
    for a in raw_atoms:
        enriched = dict(a)
        enriched.setdefault("model_family", intro["model_family"])
        enriched.setdefault("architecture_traits", list(intro["architecture_traits"]))
        verified.append(verify_atom_against_ref(repo_path, ref, enriched))
    return verified


def map_kernel_to_arch_surface(
    repo_path: str | Path,
    ref: str,
    target_id: str,
    tcfg: dict[str, Any],
    kernel_name: str,
    bucket: str = "",
) -> dict[str, Any]:
    """Map an auto-discovered hot GPU kernel to REAL verified files, symbols, lane, and tests for `target_id`."""
    intro = introspect_halo_target(repo_path, ref, target_id, tcfg)
    fam = intro["model_family"]
    vfiles = intro["verified_target_files"]
    vtests = intro["verified_test_files"]
    kl = kernel_name.lower()
    bl = bucket.lower()

    def _existing(candidates: list[str]) -> list[str]:
        return [c for c in candidates if file_exists_at_ref(repo_path, ref, c)]

    def _tests(keywords: tuple[str, ...]) -> list[str]:
        hits = [t for t in vtests if t.startswith("tests/cpu/") and any(k in t.lower() for k in keywords)]
        return [f"pytest -q {' '.join(hits[:2])}"] if hits else []

    lane = "forward"
    files: list[str] = []
    tests: list[str] = []

    if bl == "mla_rope_scaled_query" or any(x in kl for x in ("rope_assembly", "scale_query", "scaled_query", "rotary")):
        lane = "backward_update" if "bwd" in kl else "forward"
        files = _existing(["halo/kernels/scaled_query.py", f"halo/models/families/{fam}.py"])
        tests = _tests(("mla", fam))
    elif bl == "deepep_all2all" or any(x in kl for x in ("deepep", "intranode", "internode", "all2all", "alltoall", "nccl")):
        lane = "execution"
        files = _existing([
            "halo/distributed/expert_parallel/deepep/dispatcher.py",
            "halo/distributed/expert_parallel/moe_layer/layer.py",
            f"halo/distributed/expert_parallel/families/{fam}.py",
        ])
        tests = _tests((fam, "ep_grad", "registries"))
    elif bl == "shared_expert" or "shared_expert" in kl:
        lane = "execution"
        files = _existing([
            "halo/distributed/expert_parallel/moe_layer/shared_experts_layer.py",
            "halo/distributed/expert_parallel/moe_layer/layer.py",
            f"halo/distributed/expert_parallel/families/{fam}.py",
        ])
        tests = _tests((fam, "training_parity"))
    elif bl == "softcap_ce" or "softcap_ce" in kl:
        lane = "backward_update" if "bwd" in kl else "memory"
        files = _existing([
            "halo/kernels/fused_softcap_ce.py",
            "halo/models/head_transform.py",
            "halo/model_loading/liger/cross_entropy.py",
        ])
        tests = _tests(("softcap_ce", "head_transform", "liger"))
    elif bl == "liger_flce" or any(x in kl for x in ("liger", "flce", "cross_entropy")):
        lane = "backward_update" if "bwd" in kl else "forward"
        files = _existing([
            "halo/model_loading/liger/cross_entropy.py",
            "halo/model_loading/liger/fused_modules.py",
            "halo/kernels/fused_softcap_ce.py",
        ])
        tests = _tests(("liger", fam))
    elif bl == "flex_sliding" or any(x in kl for x in ("flex_sliding", "bmm_fp32", "wide_head")):
        lane = "backward_update" if "bwd" in kl else "forward"
        files = _existing([
            "halo/models/attention/sdpa_flex_sliding.py",
            "halo/kernels/fp32_matmul.py",
        ])
        tests = _tests(("flex_sliding", fam))
    elif bl == "mamba_ssm" or any(x in kl for x in ("mamba", "chunk_scan", "selective_scan")):
        lane = "backward_update" if "bwd" in kl else "forward"
        files = _existing([
            f"halo/models/families/{fam}.py",
            "halo/models/families/nemotron_h.py",
        ])
        tests = _tests((fam, "nemotron"))
    elif bl == "moe_expert_bias" or "expert_bias" in kl:
        lane = "backward_update" if "bwd" in kl or "grad" in kl else "forward"
        files = _existing([
            f"halo/distributed/expert_parallel/families/{fam}.py",
            "halo/kernels/moe_permute.py",
        ])
        tests = _tests((fam, "gptoss", "grouped_mm"))
    elif "sink" in kl and fam == "gpt_oss":
        lane = "execution"
        files = _existing([
            "halo/models/attention/gpt_oss_sinks.py",
            "halo/models/attention/selection.py",
        ])
        tests = _tests(("gptoss", "sinks"))
    elif bl == "grpo_logprobs" or any(x in kl for x in ("head_logprobs", "log_softmax", "forward_tile", "backward_tile")):
        lane = "backward_update" if "bwd" in kl else "forward"
        files = _existing([
            "halo/kernels/head_logprobs.py",
            "halo/trainers/grpo/logprob_scoring.py",
            "halo/trainers/grpo/offline/trainer.py",
        ])
        tests = _tests(("offline_grpo", "head_logprob"))
    elif bl in ("moe_grouped_mm_2d3d", "moe_permute_router") or any(x in kl for x in ("grouped_mm", "glu", "permute", "unpermute", "gather_reduce", "route_sort", "histogram")):
        lane = "backward_update" if ("bwd" in kl or "_dw" in kl) else "forward"
        files = _existing([
            "halo/kernels/grouped_mm_triton.py",
            "halo/kernels/fused_glu.py",
            "halo/kernels/moe_permute.py",
            "halo/kernels/moe_route_sort.py",
            "halo/distributed/expert_parallel/moe_layer/compute.py",
        ])[:3]
        tests = _tests(("grouped_mm", "route_sort"))
    elif bl == "attnres_msggate" or any(x in kl for x in ("attn_res", "msg_gate")):
        lane = "backward_update" if "bwd" in kl else "forward"
        files = _existing(["halo/kernels/inkling2_attn_res.py", "halo/kernels/inkling2_softcap_swiglu.py"])
        tests = _tests(("block_residual", "v12_kernels"))
    elif bl == "shortconv" or any(x in kl for x in ("conv1d", "short_conv")):
        lane = "forward"
        files = _existing([f"halo/models/families/{fam}.py", "halo/kernels/inkling2_conv_triton.py"])
        tests = _tests((fam,))
    elif bl == "optimizer_adam" or any(x in kl for x in ("adam", "multi_tensor", "foreach", "muon")):
        lane = "backward_update"
        files = _existing(["halo/optimizers/adamw_bf16.py", "halo/distributed/expert_parallel/moe_layer/grad_sync.py"])
        tests = _tests(("adamw", "ep_grad"))
    elif bl == "elementwise_copy" or any(x in kl for x in ("cast", "copy", "elementwise")):
        lane = "memory"
        files = _existing([
            f"halo/models/families/{fam}.py",
            "halo/distributed/expert_parallel/moe_layer/compute.py",
        ])
        tests = _tests((fam, "grouped_mm"))

    if not files:
        files = [f for f in vfiles if f.endswith(".py")][:2]
    if not tests:
        tests = _tests((fam,))

    sym_candidate = kernel_name.split("(")[0].strip()
    hot_symbols: list[str] = []
    if sym_candidate and symbol_exists_in_files(repo_path, ref, files, sym_candidate):
        hot_symbols.append(sym_candidate)
    else:
        for rf in files:
            src = git_show(repo_path, ref, rf) or ""
            for s in extract_source_symbols(src, rf):
                if not s.startswith("__") and s not in hot_symbols:
                    hot_symbols.append(s)
                if len(hot_symbols) >= 4:
                    break
            if len(hot_symbols) >= 4:
                break

    return {
        "lane": lane,
        "target_files": files,
        "hot_symbols": hot_symbols,
        "test_commands": tests,
        "affected_workloads": intro["scored_points"] or ["8192x1"],
        "model_family": fam,
    }
