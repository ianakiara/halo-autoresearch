"""Local Splash OpenAI-compatible & /local_fleet subscription backends for HALO AutoResearch.

Zero external dependencies (stdlib only: urllib.request, subprocess, json, tempfile, pathlib).
Enforces all owner & competition honesty rules:
  - Strictly loopback URLs by default (`http://127.0.0.1:8000/v1`, `http://127.0.0.1:8100/v1`);
    zero raw LAN IPs or secrets in tracked files.
  - Strictly honors owner rule 2026-11-29: `codex:sol-max` first via `/local_fleet`.
  - Strictly enforces owner guardrail 2026-10-25: NEVER passes `--write` to `agy:*` lanes
    (all `fleet_exec_prompt` calls are read-only prompt-response dispatches).
  - Transparent $0 direct API cost metadata; never conflated with competition partner tracks.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DEFAULT_TARGET_CFG = ROOT / "target.yaml"
DEFAULT_FLEET_SCRIPT = ROOT / "fleet.mjs"
VALID_BACKENDS = ("openrouter", "local", "fleet", "hybrid")

DEFAULT_LOCAL_MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "inkling-mini": {
        "base_url": "http://127.0.0.1:8000/v1",
        "model": "thinkingmachines/Inkling-2-Mini",
        "context_length": 262144,
        "role": "local_mac_fast_teacher_draft",
    },
    "qwen4-m2": {
        "base_url": "http://127.0.0.1:8100/v1",
        "model": "unsloth/Qwen4-35B-A3B-GGUF:Q8_0",
        "context_length": 262144,
        "role": "local_m2_ultra_tunnel_teacher_coder_judge",
    },
}

_MAX_FLEET_PROMPT_BYTES = 185_000


def _load_cfg_safe(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    if isinstance(cfg, dict):
        return cfg
    if not DEFAULT_TARGET_CFG.exists():
        return {}
    try:
        return json.loads(DEFAULT_TARGET_CFG.read_text(encoding="utf-8"))
    except Exception:
        return {}


def resolve_fleet_script(
    fleet_script: str | Path | None = None,
    *,
    cfg: dict[str, Any] | None = None,
) -> Path:
    """Resolve `fleet.mjs` path from explicit arg -> `AR_FLEET_SCRIPT` env -> `target.yaml` -> default."""
    if fleet_script is not None and str(fleet_script).strip():
        return Path(os.path.expanduser(str(fleet_script).strip()))
    env_override = os.environ.get("AR_FLEET_SCRIPT", "").strip()
    if env_override:
        return Path(os.path.expanduser(env_override))
    loaded = _load_cfg_safe(cfg)
    cfg_script = str(((loaded.get("local_fleet") or {}).get("script")) or "").strip()
    if cfg_script:
        return Path(os.path.expanduser(cfg_script))
    return DEFAULT_FLEET_SCRIPT


def get_local_model_presets(cfg: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Build merged local Splash presets from built-in defaults, `target.yaml`, and `AR_LOCAL_*` env overrides.

    Supported env overrides:
      - `AR_LOCAL_<ALIAS>_URL` or `AR_LOCAL_<ALIAS>_BASE_URL` (e.g. `AR_LOCAL_QWEN4_M2_URL`)
      - `AR_LOCAL_<ALIAS>_MODEL` (e.g. `AR_LOCAL_INKLING_MINI_MODEL`)
      - `AR_LOCAL_<ALIAS>_CONTEXT_LENGTH`
    """
    presets: dict[str, dict[str, Any]] = {
        k: dict(v) for k, v in DEFAULT_LOCAL_MODEL_PRESETS.items()
    }
    loaded = _load_cfg_safe(cfg)
    raw_presets = ((loaded.get("local_models") or {}).get("presets")) or {}
    if isinstance(raw_presets, dict):
        for alias, entry in raw_presets.items():
            if not isinstance(entry, dict):
                continue
            key = str(alias).strip()
            if not key:
                continue
            merged = dict(presets.get(key) or {})
            merged.update({k: v for k, v in entry.items() if v is not None})
            presets[key] = merged

    # Apply AR_LOCAL_<ALIAS>_* env overrides for known and custom aliases
    suffix_map = (
        ("_BASE_URL", "base_url"),
        ("_URL", "base_url"),
        ("_MODEL", "model"),
        ("_CONTEXT_LENGTH", "context_length"),
    )
    # Build uppercase-underscore lookup to match existing hyphenated aliases
    upper_to_alias = {a.upper().replace("-", "_"): a for a in presets}
    for env_k, env_v in os.environ.items():
        if not env_k.startswith("AR_LOCAL_") or not env_v.strip():
            continue
        rest = env_k[len("AR_LOCAL_") :]
        for suf, field in suffix_map:
            if rest.endswith(suf):
                alias_tok = rest[: -len(suf)]
                if not alias_tok:
                    continue
                alias = upper_to_alias.get(alias_tok) or alias_tok.lower().replace("_", "-")
                slot = dict(presets.get(alias) or {})
                if field == "context_length":
                    try:
                        slot[field] = int(env_v.strip())
                    except ValueError:
                        continue
                else:
                    slot[field] = env_v.strip()
                presets[alias] = slot
                upper_to_alias[alias_tok] = alias
                break

    return presets


LOCAL_MODEL_PRESETS: dict[str, dict[str, Any]] = get_local_model_presets()


def _normalize_v1_base_url(base_url: str) -> str:
    url = str(base_url or "").strip().rstrip("/")
    if not url:
        raise ValueError("Empty local base_url")
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


def probe_local_model(base_url: str, timeout: float = 3.0) -> dict[str, Any]:
    """Query `GET {base_url}/models` on an OpenAI-compatible local Splash server.

    Never raises on connection errors or timeouts; returns a structured health dict.
    """
    t0 = time.monotonic()
    try:
        v1_base = _normalize_v1_base_url(base_url)
    except ValueError as exc:
        return {
            "ok": False,
            "base_url": str(base_url or ""),
            "models": [],
            "active_model": "",
            "context_length": None,
            "latency_ms": 0.0,
            "error": str(exc),
        }

    models_url = f"{v1_base}/models"
    req = urllib.request.Request(
        models_url,
        headers={"Accept": "application/json", "User-Agent": "halo-autoresearch-local/1.0"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        payload = json.loads(raw_body) if raw_body else {}
        data = payload.get("data") if isinstance(payload, dict) else []
        if not isinstance(data, list):
            data = []
        models = [str(item["id"]) for item in data if isinstance(item, dict) and item.get("id")]

        # Prefer root resident model (entry without `parent`), else first listed model
        active_entry: dict[str, Any] | None = None
        for item in data:
            if isinstance(item, dict) and item.get("id") and not item.get("parent"):
                active_entry = item
                break
        if active_entry is None and data and isinstance(data[0], dict):
            active_entry = data[0]

        active_model = str((active_entry or {}).get("id") or (models[0] if models else ""))
        ctx_len = (active_entry or {}).get("context_length") or (active_entry or {}).get("max_model_len")
        return {
            "ok": bool(models),
            "base_url": v1_base,
            "models": models,
            "active_model": active_model,
            "context_length": int(ctx_len) if isinstance(ctx_len, int) else None,
            "latency_ms": round(elapsed_ms, 1),
            "error": "" if models else "empty_models_list",
        }
    except Exception as exc:
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        return {
            "ok": False,
            "base_url": v1_base,
            "models": [],
            "active_model": "",
            "context_length": None,
            "latency_ms": round(elapsed_ms, 1),
            "error": f"{type(exc).__name__}: {str(exc)[:240]}",
        }


def parse_local_spec(
    spec: str,
    *,
    cfg: dict[str, Any] | None = None,
    probe_timeout: float = 3.0,
) -> tuple[str, str, str]:
    """Parse a `local:...` spec into `(alias, base_url, model_id)`.

    Accepted forms:
      - `local:inkling-mini`
      - `local:qwen4-m2`
      - `local:qwen4-m2|custom-model-id`
      - `local:http://127.0.0.1:8000/v1|thinkingmachines/Inkling-2-Mini`
      - `local:http://127.0.0.1:8000/v1` (probes `/v1/models` for active model)
      - `local:auto` (probes default alias first, falls back to fallback alias)
    """
    raw = str(spec or "").strip()
    if raw.startswith("local:"):
        raw = raw[len("local:") :].strip()
    if not raw:
        raise ValueError("Empty local model spec")

    presets = get_local_model_presets(cfg)
    if raw == "auto":
        loaded = _load_cfg_safe(cfg)
        lm = loaded.get("local_models") or {}
        primary = str(lm.get("default_alias") or "qwen4-m2")
        fallback = str(lm.get("fallback_alias") or "inkling-mini")
        for cand in (primary, fallback, *presets.keys()):
            if cand in presets and presets[cand].get("base_url"):
                pinfo = probe_local_model(presets[cand]["base_url"], timeout=probe_timeout)
                if pinfo["ok"]:
                    mdl = str(presets[cand].get("model") or pinfo["active_model"])
                    return cand, _normalize_v1_base_url(presets[cand]["base_url"]), mdl
        # None reachable; still resolve deterministic primary preset
        entry = presets.get(primary) or next(iter(presets.values()))
        return primary, _normalize_v1_base_url(entry["base_url"]), str(entry.get("model") or "")

    explicit_model = ""
    target_part = raw
    if "|" in raw:
        target_part, explicit_model = [p.strip() for p in raw.split("|", 1)]

    if target_part.startswith("http://") or target_part.startswith("https://"):
        base_url = _normalize_v1_base_url(target_part)
        model_id = explicit_model
        if not model_id:
            pinfo = probe_local_model(base_url, timeout=probe_timeout)
            model_id = pinfo.get("active_model") or ""
        if not model_id:
            raise ValueError(f"LOCAL_MODEL_UNRESOLVED: specify `local:{base_url}|<model>` or ensure server is reachable")
        return "custom", base_url, model_id

    if target_part in presets:
        entry = presets[target_part]
        base_url = _normalize_v1_base_url(str(entry["base_url"]))
        model_id = explicit_model or str(entry.get("model") or "")
        if not model_id:
            pinfo = probe_local_model(base_url, timeout=probe_timeout)
            model_id = pinfo.get("active_model") or ""
        return target_part, base_url, model_id

    raise ValueError(
        f"Unknown local model alias `{target_part}`. Known presets: {sorted(presets.keys())}, "
        "or pass `local:http://127.0.0.1:<port>/v1|<model>`"
    )


def _strip_inline_think_block(text: str) -> tuple[str, str]:
    """If a local reasoning model embeds `<think>...</think>` inside `content`, separate it cleanly."""
    if not text or "<think>" not in text:
        return text, ""
    m = re.match(r"^\s*<think>(.*?)</think>\s*(.*)$", text, flags=re.S)
    if m and m.group(2).strip():
        return m.group(2).strip(), m.group(1).strip()
    return text, ""


def local_openai_chat(
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    max_tokens: int = 12288,
    temperature: float = 0.2,
    timeout: int = 240,
    reasoning_effort: str | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Call `POST {base_url}/chat/completions` on an OpenAI-compatible local Splash server.

    Cleanly handles both `content` and `reasoning_content` / `reasoning` fields.
    If a local thinking model exhausts `max_tokens` inside `reasoning_content` and emits empty
    `content`, automatically retries once with `chat_template_kwargs={"enable_thinking": False}`
    so structured JSON callers still receive a complete answer.
    Returns `(content, usage_dict, raw_resp)`.
    """
    v1_base = _normalize_v1_base_url(base_url)
    url = f"{v1_base}/chat/completions"
    eff_max_tokens = max(int(max_tokens), 12288)

    def _post(payload_obj: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload_obj).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "User-Agent": "halo-autoresearch-local/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_body = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw_body) if raw_body else {}
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"LOCAL_OPENAI_HTTP_{exc.code} from {url}: {err_body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LOCAL_OPENAI_UNREACHABLE ({url}): {exc.reason}") from exc

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": eff_max_tokens,
        "temperature": float(temperature),
    }
    if reasoning_effort:
        payload["reasoning_effort"] = str(reasoning_effort)

    raw_resp = _post(payload)
    choice0 = (raw_resp.get("choices") or [{}])[0]
    msg = choice0.get("message") or {}
    raw_content = msg.get("content") or ""
    reasoning_txt = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    content, inline_think = _strip_inline_think_block(str(raw_content))
    if inline_think and not reasoning_txt:
        reasoning_txt = inline_think

    # Retry once without extended thinking if thinking consumed the full completion budget.
    if not content.strip() and reasoning_txt.strip():
        retry_payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt + " Output ONLY the requested final answer directly without long chain-of-thought."},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max(int(max_tokens), 4096),
            "temperature": float(temperature),
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            retry_resp = _post(retry_payload)
            r_msg = ((retry_resp.get("choices") or [{}])[0]).get("message") or {}
            r_content, r_think = _strip_inline_think_block(str(r_msg.get("content") or ""))
            if r_content.strip():
                raw_resp = retry_resp
                content = r_content
                if r_think:
                    reasoning_txt = (reasoning_txt + "\n\n" + r_think).strip()
        except RuntimeError:
            pass

    raw_usage = raw_resp.get("usage") or {}
    prompt_toks = int(raw_usage.get("prompt_tokens") or 0)
    completion_toks = int(raw_usage.get("completion_tokens") or 0)
    total_toks = int(
        raw_usage.get("total_tokens")
        or (prompt_toks + completion_toks)
        or (len(content) // 4)
    )
    usage_dict: dict[str, Any] = {
        "prompt_tokens": prompt_toks,
        "completion_tokens": completion_toks,
        "total_tokens": total_toks,
        "reasoning_content": reasoning_txt,
        "cost_usd": 0.0,
    }
    return content, usage_dict, raw_resp


def fleet_quota_cached(
    *,
    fleet_script: str | Path | None = None,
    cfg: dict[str, Any] | None = None,
    timeout: int = 15,
) -> dict[str, Any]:
    """Read cached `/local_fleet` quota (`fleet.mjs quota --cached --json`) cleanly without failing if unavailable."""
    script_path = resolve_fleet_script(fleet_script, cfg=cfg)
    if not script_path.exists():
        return {
            "ok": False,
            "available": False,
            "script": str(script_path),
            "pools": {},
            "error": f"fleet_script_missing: {script_path}",
        }
    try:
        proc = subprocess.run(
            ["node", str(script_path), "quota", "--cached", "--json"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except Exception as exc:
        return {
            "ok": False,
            "available": False,
            "script": str(script_path),
            "pools": {},
            "error": f"{type(exc).__name__}: {str(exc)[:240]}",
        }
    if proc.returncode != 0:
        return {
            "ok": False,
            "available": False,
            "script": str(script_path),
            "pools": {},
            "error": (proc.stderr or proc.stdout or f"exit_{proc.returncode}").strip()[:300],
        }
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return {
            "ok": False,
            "available": False,
            "script": str(script_path),
            "pools": {},
            "error": f"invalid_quota_json: {exc}",
        }
    pools_raw = data.get("pools") if isinstance(data, dict) else {}
    summary: dict[str, dict[str, Any]] = {}
    if isinstance(pools_raw, dict):
        for pname, pval in pools_raw.items():
            if not isinstance(pval, dict):
                continue
            wins = []
            for w in pval.get("windows") or []:
                if isinstance(w, dict):
                    wins.append(
                        {
                            "name": w.get("name"),
                            "used": w.get("used"),
                            "remaining": w.get("remaining"),
                        }
                    )
            summary[pname] = {
                "state": pval.get("state", "unknown"),
                "why": pval.get("why", ""),
                "windows": wins,
            }
    return {
        "ok": True,
        "available": True,
        "script": str(script_path),
        "at": data.get("at") if isinstance(data, dict) else None,
        "phase": data.get("phase") if isinstance(data, dict) else None,
        "pools": summary,
        "error": "",
    }


def _parse_pick_order_from_text(text: str) -> list[str]:
    """Fallback parser for human-readable `fleet.mjs pick <class>` output."""
    lanes: list[str] = []
    for line in (text or "").splitlines():
        m = re.match(r"^\s*(?:→|\*)?\s*\d+\.\s+([a-z0-9-]+:[a-z0-9._-]+)\b", line.strip())
        if m and m.group(1) not in lanes:
            lanes.append(m.group(1))
    return lanes


def fleet_pick_lane(
    task_class: str,
    *,
    fleet_script: str | Path | None = None,
    cfg: dict[str, Any] | None = None,
    allow_self: bool = False,
    timeout: int = 15,
) -> dict[str, Any]:
    """Run `node fleet.mjs pick <task_class> --json` and return the top executable lane.

    Honors owner rule 2026-11-29 (`codex:sol-max` first) as emitted by `fleet.mjs pick`.
    Excludes `self:*` lanes by default because `fleet.mjs exec` cannot execute `self:*`.
    """
    script_path = resolve_fleet_script(fleet_script, cfg=cfg)
    if not script_path.exists():
        return {
            "ok": False,
            "task_class": task_class,
            "lane": "",
            "order": [],
            "all_order": [],
            "skipped": [],
            "error": f"fleet_script_missing: {script_path}",
        }
    try:
        proc = subprocess.run(
            ["node", str(script_path), "pick", str(task_class), "--json"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except Exception as exc:
        return {
            "ok": False,
            "task_class": task_class,
            "lane": "",
            "order": [],
            "all_order": [],
            "skipped": [],
            "error": f"{type(exc).__name__}: {str(exc)[:240]}",
        }
    if proc.returncode != 0:
        return {
            "ok": False,
            "task_class": task_class,
            "lane": "",
            "order": [],
            "all_order": [],
            "skipped": [],
            "error": (proc.stderr or proc.stdout or f"exit_{proc.returncode}").strip()[:300],
        }

    stdout_txt = (proc.stdout or "").strip()
    all_order: list[str] = []
    skipped: list[str] = []
    lean = ""
    phase_lbl = ""
    try:
        data = json.loads(stdout_txt)
        if isinstance(data, dict):
            all_order = [str(x).strip() for x in (data.get("order") or []) if str(x).strip()]
            skipped = [str(x) for x in (data.get("skipped") or [])]
            lean = str(data.get("lean") or "")
            phase_lbl = str(data.get("phase") or "")
    except json.JSONDecodeError:
        all_order = _parse_pick_order_from_text(stdout_txt)

    exec_order = [
        ln for ln in all_order if allow_self or not ln.startswith("self:")
    ]
    top_lane = exec_order[0] if exec_order else ""
    return {
        "ok": bool(top_lane),
        "task_class": task_class,
        "lane": top_lane,
        "order": exec_order,
        "all_order": all_order,
        "skipped": skipped,
        "lean": lean,
        "phase": phase_lbl,
        "error": "" if top_lane else "no_executable_lane_available",
    }


def _extract_fleet_report_from_disk(stdout_txt: str, stderr_txt: str, tmp_dir: Path) -> tuple[str, bool]:
    """Handle `fleet-report.md` if emitted in `tmp_dir` or referenced in stdout/stderr."""
    local_report = tmp_dir / "fleet-report.md"
    if local_report.is_file():
        txt = local_report.read_text(encoding="utf-8", errors="replace").strip()
        if txt and (not stdout_txt or len(stdout_txt) < 400):
            return txt, True

    # Look for an explicit readable `fleet-report.md` path referenced in stdout or stderr
    for blob in (stdout_txt, stderr_txt):
        for m in re.finditer(r"(/[^\s\"'<>]+/fleet-report\.md)", blob or ""):
            cand = Path(m.group(1))
            if cand.is_file():
                try:
                    txt = cand.read_text(encoding="utf-8", errors="replace").strip()
                except OSError:
                    continue
                if txt and (not stdout_txt or ("fleet-report.md" in stdout_txt and len(stdout_txt) < 600)):
                    return txt, True

    return stdout_txt, False


def _parse_fleet_stderr_meta(stderr_txt: str) -> dict[str, Any]:
    tokens: int | None = None
    trace_id = ""
    span_id = ""
    for line in (stderr_txt or "").splitlines():
        m_tok = re.search(r"·\s*(\d+)\s+tokens\b", line)
        if m_tok:
            tokens = int(m_tok.group(1))
        m_tr = re.search(r"\[fleet\]\s+trace\s+([0-9a-f]{32})\s+span\s+([0-9a-f]{16})", line)
        if m_tr:
            trace_id, span_id = m_tr.group(1), m_tr.group(2)
    return {"reported_tokens": tokens, "trace_id": trace_id, "span_id": span_id}


def fleet_exec_prompt(
    lane: str,
    system_prompt: str,
    user_prompt: str,
    *,
    cwd: str | Path | None = None,
    task_class: str = "deep",
    timeout_min: int = 15,
    fleet_script: str | Path | None = None,
    cfg: dict[str, Any] | None = None,
    write: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Dispatch a strictly read-only prompt to a `/local_fleet` subscription lane via `fleet.mjs exec`.

    Owner guardrail (2026-10-25): NEVER passes `--write` to `agy:*` lanes (and in fact runs
    every AutoResearch prompt-response call strictly read-only without `--write`).
    Returns `(content, meta_dict)`.
    """
    resolved_lane = str(lane or "").strip()
    if resolved_lane.startswith("fleet:"):
        resolved_lane = resolved_lane[len("fleet:") :].strip()
    if not resolved_lane:
        raise ValueError("Empty fleet lane")

    if resolved_lane == "auto" or resolved_lane.startswith("auto:"):
        pick_cls = resolved_lane.split(":", 1)[1].strip() if ":" in resolved_lane else task_class
        picked = fleet_pick_lane(pick_cls or task_class, fleet_script=fleet_script, cfg=cfg)
        if not picked["ok"] or not picked["lane"]:
            raise RuntimeError(f"FLEET_PICK_FAILED (class={pick_cls or task_class}): {picked.get('error')}")
        resolved_lane = picked["lane"]

    if resolved_lane.startswith("self:"):
        raise ValueError(
            f"FLEET_SELF_LANE_UNSUPPORTED: `{resolved_lane}` cannot run via fleet.mjs exec; "
            "use codex:*, agy:*, or api:*"
        )

    # Hard owner guardrail: NEVER allow --write on agy:* lanes (and keep AutoResearch calls read-only)
    if write and resolved_lane.startswith("agy:"):
        raise ValueError(
            "AGY_WRITE_FORBIDDEN: owner decision 2026-10-25 strictly prohibits `--write` on `agy:*` lanes"
        )
    if write:
        raise ValueError(
            "FLEET_EXEC_READ_ONLY: AutoResearch fleet_exec_prompt is strictly read-only (edits apply in local worktree)"
        )

    script_path = resolve_fleet_script(fleet_script, cfg=cfg)
    if not script_path.exists():
        raise FileNotFoundError(f"FLEET_SCRIPT_NOT_FOUND: {script_path}")

    resolved_cwd = Path(cwd).resolve() if cwd is not None else ROOT
    if not resolved_cwd.exists():
        resolved_cwd = ROOT

    combined = (
        f"SYSTEM INSTRUCTIONS:\n{(system_prompt or '').strip()}\n\n"
        f"USER TASK:\n{(user_prompt or '').strip()}\n"
    )
    encoded = combined.encode("utf-8")
    if len(encoded) > _MAX_FLEET_PROMPT_BYTES:
        # Keep system instructions + tail/head of user prompt cleanly under fleet.mjs 200 KB cap
        combined = encoded[:_MAX_FLEET_PROMPT_BYTES].decode("utf-8", errors="ignore") + "\n\n[TRUNCATED_TO_FLEET_200KB_CAP]\n"

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="ar_fleet_") as tmp_str:
        tmp_dir = Path(tmp_str)
        prompt_file = tmp_dir / "prompt.md"
        prompt_file.write_text(combined, encoding="utf-8")

        cmd = [
            "node",
            str(script_path),
            "exec",
            resolved_lane,
            "--prompt-file",
            str(prompt_file),
            "--cwd",
            str(resolved_cwd),
            "--class",
            str(task_class),
            "--timeout-min",
            str(int(timeout_min)),
        ]
        # Defensive invariant: `--write` MUST NEVER be present in command args
        assert "--write" not in cmd

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=max(60, int(timeout_min) * 60 + 60),
            check=False,
        )
        elapsed_s = time.monotonic() - t0
        raw_stdout = (proc.stdout or "").strip()
        raw_stderr = (proc.stderr or "").strip()
        content, report_file_used = _extract_fleet_report_from_disk(raw_stdout, raw_stderr, tmp_dir)

    parsed = _parse_fleet_stderr_meta(raw_stderr)
    est_tokens = parsed["reported_tokens"] if parsed["reported_tokens"] is not None else (len(content) // 4)
    meta: dict[str, Any] = {
        "lane": resolved_lane,
        "task_class": task_class,
        "returncode": int(proc.returncode),
        "elapsed_s": round(elapsed_s, 2),
        "total_tokens": int(est_tokens),
        "reported_tokens": parsed["reported_tokens"],
        "trace_id": parsed["trace_id"],
        "span_id": parsed["span_id"],
        "report_file_used": report_file_used,
        "read_only": True,
        "cost_usd": 0.0,
        "stderr_tail": raw_stderr[-1000:],
    }
    if proc.returncode != 0 and not content:
        raise RuntimeError(
            f"FLEET_EXEC_FAILED (lane={resolved_lane}, rc={proc.returncode}): {raw_stderr[-500:]}"
        )
    return content, meta


def _choose_local_alias(
    cfg: dict[str, Any],
    *,
    probe_local: bool = True,
    probe_timeout: float = 2.5,
) -> tuple[str, dict[str, Any]]:
    """Prefer `qwen4-m2` (`127.0.0.1:8100`), falling back to `inkling-mini` (`127.0.0.1:8000`) if M2 tunnel is down."""
    presets = get_local_model_presets(cfg)
    lm = cfg.get("local_models") or {}
    primary = str(lm.get("default_alias") or "qwen4-m2")
    fallback = str(lm.get("fallback_alias") or "inkling-mini")
    if not probe_local:
        return primary, {"probed": False, "selected": primary, "fallback": fallback}

    probes: dict[str, Any] = {}
    for alias in (primary, fallback):
        if alias in presets and presets[alias].get("base_url"):
            p = probe_local_model(presets[alias]["base_url"], timeout=probe_timeout)
            probes[alias] = p
            if p["ok"]:
                return alias, {"probed": True, "selected": alias, "probes": probes}
    return primary, {"probed": True, "selected": primary, "reachable": False, "probes": probes}


def _choose_fleet_lanes(
    cfg: dict[str, Any],
    *,
    probe_fleet: bool = True,
    fleet_script: str | Path | None = None,
) -> dict[str, Any]:
    """Select `/local_fleet` subscription lanes honoring owner rule 2026-11-29 (`codex:sol-max` first)."""
    fr = cfg.get("local_fleet") or {}
    default_teacher = str(fr.get("default_teacher_lane") or "codex:sol-max")
    default_coder = str(fr.get("default_coder_lane") or "codex:sol-max")
    fallback_judge = str(fr.get("fallback_judge_lane") or "agy:neon-high")
    fallback_teacher = str(fr.get("fallback_teacher_lane") or "agy:hydrogen-xhigh")

    if not probe_fleet:
        return {
            "teacher": default_teacher,
            "judge": fallback_judge if default_teacher.startswith("codex:") else default_teacher,
            "hybrid_judge": default_teacher,
            "coder": default_coder,
            "t0_bench": default_coder,
            "probed": False,
        }

    deep_pick = fleet_pick_lane("deep", fleet_script=fleet_script, cfg=cfg)
    review_pick = fleet_pick_lane("review", fleet_script=fleet_script, cfg=cfg)
    write_pick = fleet_pick_lane("write-hard", fleet_script=fleet_script, cfg=cfg)

    teacher = deep_pick["lane"] if deep_pick["ok"] else default_teacher
    coder = write_pick["lane"] if write_pick["ok"] else default_coder

    # For hybrid (local teacher + fleet judge): spend-first Codex (`codex:sol-max`) first, fallback `agy:neon-high`
    hybrid_judge = review_pick["lane"] if review_pick["ok"] else default_teacher
    if not hybrid_judge:
        hybrid_judge = fallback_judge

    # For pure fleet mode: cross-harness judge when teacher is on codex:* and an agy:* review lane is available
    review_order = review_pick.get("order") or []
    teacher_harness = teacher.split(":", 1)[0] if ":" in teacher else ""
    cross_judge = next((ln for ln in review_order if not ln.startswith(f"{teacher_harness}:")), "")
    fleet_judge = cross_judge or hybrid_judge or fallback_judge

    return {
        "teacher": teacher or fallback_teacher,
        "judge": fleet_judge,
        "hybrid_judge": hybrid_judge,
        "coder": coder or fallback_judge,
        "t0_bench": coder or fallback_teacher,
        "probed": True,
        "picks": {"deep": deep_pick, "review": review_pick, "write-hard": write_pick},
    }


def resolve_backend_plan(
    backend_mode: str,
    *,
    teacher_spec: str | None = None,
    judge_spec: str | None = None,
    coder_spec: str | None = None,
    t0_bench_spec: str | None = None,
    cfg: dict[str, Any] | None = None,
    probe_local: bool = True,
    probe_fleet: bool = True,
    fleet_script: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve concrete teacher, judge, coder, and t0_bench specs for any of the 4 backend modes:

      - `openrouter`: existing OpenRouter Hydrogen/DeepSeek + OpenAI judge (100% preserved)
      - `local`: `local:qwen4-m2` (or `local:inkling-mini` fallback if M2 tunnel down), $0 API spend
      - `fleet`: `/local_fleet` subscriptions (`codex:sol-max` first, `agy:neon-high` / `agy:hydrogen-xhigh`), $0 OpenRouter spend
      - `hybrid`: local Splash (`local:qwen4-m2` / `local:inkling-mini`) for teacher/draft/t0-bench +
                  `/local_fleet` (`fleet:codex:sol-max` or `fleet:agy:neon-high` fallback) for judge & hard patch synthesis
    """
    mode = str(backend_mode or "openrouter").strip().lower()
    if mode not in VALID_BACKENDS:
        raise ValueError(f"Unknown backend_mode `{backend_mode}`. Choose from: {', '.join(VALID_BACKENDS)}")

    loaded = _load_cfg_safe(cfg)
    or_cfg = (loaded.get("providers") or {}).get("openrouter") or {}
    oai_cfg = (loaded.get("providers") or {}).get("openai") or {}
    presets = or_cfg.get("presets") or {}
    full_preset = presets.get("full") or {"model": "google/gemini-4-hydrogen", "reasoning_effort": "high"}
    default_teachers = or_cfg.get("default_teacher_models") or [
        {"model": "google/gemini-4-hydrogen", "reasoning_effort": "xhigh"}
    ]
    first_teacher = default_teachers[0] if isinstance(default_teachers[0], dict) else {"model": str(default_teachers[0])}

    if mode == "openrouter":
        t_model = teacher_spec or str(first_teacher.get("model") or "google/gemini-4-hydrogen")
        t_effort = None if teacher_spec else first_teacher.get("reasoning_effort")
        j_model = judge_spec or str(oai_cfg.get("default_judge_model") or "gpt-6.1-terra")
        j_effort = oai_cfg.get("default_judge_reasoning_effort", "high")
        c_model = coder_spec or str(full_preset.get("model") or "google/gemini-4-hydrogen")
        c_effort = None if coder_spec else full_preset.get("reasoning_effort")
        t0_model = t0_bench_spec or c_model
        return {
            "backend": mode,
            "teacher": t_model,
            "teacher_effort": t_effort,
            "judge": j_model,
            "judge_effort": j_effort,
            "coder": c_model,
            "coder_effort": c_effort,
            "t0_bench": t0_model,
            "t0_bench_effort": c_effort,
            "direct_api_cost_mode": "paid_api",
            "offline_capable": False,
        }

    if mode == "local":
        alias, local_meta = _choose_local_alias(loaded, probe_local=probe_local)
        default_spec = f"local:{alias}"
        return {
            "backend": mode,
            "teacher": teacher_spec or default_spec,
            "teacher_effort": None,
            "judge": judge_spec or default_spec,
            "judge_effort": None,
            "coder": coder_spec or default_spec,
            "coder_effort": None,
            "t0_bench": t0_bench_spec or default_spec,
            "t0_bench_effort": None,
            "direct_api_cost_mode": "zero_local",
            "offline_capable": True,
            "local_selection": local_meta,
        }

    if mode == "fleet":
        lanes = _choose_fleet_lanes(loaded, probe_fleet=probe_fleet, fleet_script=fleet_script)
        return {
            "backend": mode,
            "teacher": teacher_spec or f"fleet:{lanes['teacher']}",
            "teacher_effort": None,
            "judge": judge_spec or f"fleet:{lanes['judge']}",
            "judge_effort": None,
            "coder": coder_spec or f"fleet:{lanes['coder']}",
            "coder_effort": None,
            "t0_bench": t0_bench_spec or f"fleet:{lanes['t0_bench']}",
            "t0_bench_effort": None,
            "direct_api_cost_mode": "zero_openrouter_subscription_fleet",
            "offline_capable": False,
            "fleet_selection": lanes,
        }

    # mode == "hybrid"
    alias, local_meta = _choose_local_alias(loaded, probe_local=probe_local)
    lanes = _choose_fleet_lanes(loaded, probe_fleet=probe_fleet, fleet_script=fleet_script)
    local_spec = f"local:{alias}"
    return {
        "backend": mode,
        "teacher": teacher_spec or local_spec,
        "teacher_effort": None,
        "judge": judge_spec or f"fleet:{lanes['hybrid_judge']}",
        "judge_effort": None,
        "coder": coder_spec or f"fleet:{lanes['coder']}",
        "coder_effort": None,
        "t0_bench": t0_bench_spec or local_spec,
        "t0_bench_effort": None,
        "direct_api_cost_mode": "zero_api_hybrid_local_plus_fleet",
        "offline_capable": False,
        "local_selection": local_meta,
        "fleet_selection": lanes,
    }
