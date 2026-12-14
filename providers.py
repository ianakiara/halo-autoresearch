"""Four-provider research, invention, and independent judging interface (v4.1).

Fixes audit #5, #6, #10, #17 and v4.1 honesty/resilience:
  - Narrow OpenAI direct-auth fallback strictly to HTTP 401 or missing key (never HTTP 404!).
  - Explicitly labels fallback provider as `openai_via_openrouter` and logs exact real error.
  - Reads provider API keys from the process environment without logging secrets.
  - Tags Tavily calls honestly as `partner_track="tavily_search"` (never conflated with Nebius Token Factory).
  - Tracks Firecrawl `/v2` health separately from retired `/v1` HTTP 410 errors; keeps optional Alexandria
    discovery cleanly error-handled (`status="unavailable"`) without crashing or advertising unused lanes.
  - Supports Tavily (web discovery/extract), Firecrawl (`/v2` scrape/search, optional Alexandria),
    OpenRouter (multi-teacher), and OpenAI (independent judge).
"""
from __future__ import annotations

import ipaddress
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from local_fleet_backend import (
    fleet_exec_prompt,
    local_openai_chat,
    parse_local_spec,
)
from memory import ResearchMemory


def get_secret(env_var: str) -> str:
    """Read a provider API key from the process environment."""
    value = os.environ.get(env_var, "").strip()
    if not value:
        raise RuntimeError(f"API_KEY_MISSING: set {env_var} in the environment")
    return value


class ProviderHTTPError(RuntimeError):
    def __init__(self, status_code: int, url: str, body: str) -> None:
        super().__init__(f"HTTP {status_code} from {url}: {body}")
        self.status_code = status_code
        self.url = url
        self.body = body


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    headers: dict[str, str] | None = None,
    method: str = "POST",
    timeout: int = 60,
) -> dict[str, Any]:
    hdrs = {"Accept": "application/json", "User-Agent": "halo-autoresearch-v4.1/1.0"}
    if headers:
        hdrs.update(headers)
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:400]
        raise ProviderHTTPError(e.code, url, err_body) from e


_PUBLIC_QUERY_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("local_filesystem_path", re.compile(r"(?:[/]Users/|/home/|/content/|/private/var/|~/\.ssh)", re.IGNORECASE)),
    ("raw_ipv4_address", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b")),
    ("internal_hostname", re.compile(r"\b(?:localhost|training[1-9]\b|podq\b|[a-z0-9-]+\.(?:local|internal)\b)", re.IGNORECASE)),
    ("secret_or_token", re.compile(r"(?:\bsk-[A-Za-z0-9_-]{8,}|\btvly-[A-Za-z0-9_-]{8,}|\bfc-[A-Za-z0-9_-]{8,}|\bAIza[A-Za-z0-9_-]{16,}|\bghp_[A-Za-z0-9]{16,}|\bhf_[A-Za-z0-9]{16,}|Bearer\s+[A-Za-z0-9._-]{12,}|-----BEGIN\s+[A-Z ]*PRIVATE KEY-----|id_ed25519)", re.IGNORECASE)),
    ("internal_ticket_or_sealed", re.compile(r"(?:\bHALO-\d+\b|\bAC-\d+\b|\bsealed[_ -]?(?:labels?|eval|item|test)\b|\bowner[_ -]?label\b)", re.IGNORECASE)),
    ("repo_code_snippet", re.compile(r"(?:^|\s)(?:def\s+\w+\(|class\s+\w+[:(]|#include\s+[<\"']|static\s+inline\s+|diff\s+--git\s+)")),
)

_SENSITIVE_URL_QUERY_KEYS: frozenset[str] = frozenset({
    "api_key", "apikey", "token", "access_token", "auth", "key", "secret", "password", "sig", "signature",
})


def assert_public_web_query(query: str) -> str:
    """Enforce public-terms-only web queries before any external Firecrawl/Tavily call.

    Blocks local paths, private/pod IPs & hostnames, secrets/tokens, internal ticket/sealed markers,
    and raw repository source code snippets.
    """
    q = str(query or "").strip()
    if not q:
        raise ValueError("PUBLIC_WEB_GUARD_VIOLATION: empty web query")
    if "\n" in q or "\r" in q:
        raise ValueError("PUBLIC_WEB_GUARD_VIOLATION: multiline_query_blocked")
    for label, pat in _PUBLIC_QUERY_FORBIDDEN_PATTERNS:
        if pat.search(q):
            raise ValueError(f"PUBLIC_WEB_GUARD_VIOLATION: forbidden {label} in web query")
    return q


def assert_public_web_url(url: str) -> str:
    """Enforce public http(s) URLs without private IPs, internal hostnames, or secret query params."""
    u = str(url or "").strip()
    parsed = urllib.parse.urlparse(u)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"PUBLIC_WEB_GUARD_VIOLATION: non-http(s) URL blocked: {u[:80]}")
    host = (parsed.hostname or "").strip().lower()
    if not host or host in ("localhost",) or host.endswith((".local", ".internal", ".lan")):
        raise ValueError(f"PUBLIC_WEB_GUARD_VIOLATION: internal hostname blocked: {host}")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ValueError(f"PUBLIC_WEB_GUARD_VIOLATION: non-public IP blocked: {host}")
        # Block direct IP literals altogether for scraping/extracting public technical docs
        raise ValueError(f"PUBLIC_WEB_GUARD_VIOLATION: raw IP host blocked: {host}")
    except ValueError as exc:
        if str(exc).startswith("PUBLIC_WEB_GUARD_VIOLATION:"):
            raise
    for k, _ in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True):
        if k.lower() in _SENSITIVE_URL_QUERY_KEYS:
            raise ValueError(f"PUBLIC_WEB_GUARD_VIOLATION: sensitive query param blocked: {k}")
    for label, pat in _PUBLIC_QUERY_FORBIDDEN_PATTERNS:
        if label in ("secret_or_token", "local_filesystem_path", "internal_ticket_or_sealed") and pat.search(u):
            raise ValueError(f"PUBLIC_WEB_GUARD_VIOLATION: forbidden {label} in URL")
    return u


def canonicalize_web_url(url: str) -> str:
    """Normalize a public URL for cross-provider (Firecrawl + Tavily) deduplication."""
    parsed = urllib.parse.urlparse(str(url or "").strip())
    scheme = (parsed.scheme or "https").lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port
    default_port = (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    netloc = host if (port is None or default_port) else f"{host}:{port}"
    path = parsed.path.rstrip("/") or "/"
    q_pairs = [
        (k, v)
        for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=False)
        if not k.lower().startswith("utm_") and k.lower() not in ("ref", "fbclid", "gclid")
    ]
    query = urllib.parse.urlencode(sorted(q_pairs))
    return urllib.parse.urlunparse((scheme, netloc, path, "", query, ""))


def check_api_keys() -> dict[str, dict[str, Any]]:
    """Inspect presence/length of external API secrets in memory without opening memory.db or logging values."""
    status: dict[str, dict[str, Any]] = {}
    for name, svc in (
        ("tavily", "TAVILY_API_KEY"),
        ("firecrawl", "FIRECRAWL_API_KEY"),
        ("openrouter", "OPENROUTER_API_KEY"),
        ("openai", "OPENAI_API_KEY"),
    ):
        try:
            k = get_secret(svc)
            status[name] = {"present": True, "length": len(k)}
        except RuntimeError:
            status[name] = {"present": False, "length": 0}
    return status


class ProviderHub:
    def __init__(self, mem: ResearchMemory, artifact_dir: str | Path) -> None:
        self.mem = mem
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

    def check_keys(self) -> dict[str, dict[str, Any]]:
        return check_api_keys()

    # --- 1. Tavily (broad web discovery & extraction; partner_track="tavily_search") ---
    def tavily_search(
        self,
        query: str,
        *,
        atom_id: str = "",
        max_results: int = 6,
        search_depth: str = "advanced",
    ) -> tuple[int, dict[str, Any]]:
        query = assert_public_web_query(query)
        key = get_secret("TAVILY_API_KEY")
        resp = _http_json(
            "https://api.tavily.com/search",
            {
                "api_key": key,
                "query": query,
                "search_depth": search_depth,
                "max_results": max_results,
                "include_answer": True,
            },
        )
        results = resp.get("results", [])
        top_titles = "; ".join(f"{r.get('title', '')[:60]} ({r.get('url', '')})" for r in results[:3])
        summary = (resp.get("answer") or top_titles)[:1200]
        call_id = self.mem.log_provider_call(
            provider="tavily",
            partner_track="tavily_search",
            action=f"search:{search_depth}",
            atom_id=atom_id,
            query_or_target=query,
            evidence_summary=summary,
            chars_or_tokens=sum(len(r.get("content", "")) for r in results),
        )
        trace_path = self.artifact_dir / f"call_{call_id:04d}_tavily.json"
        trace_path.write_text(json.dumps(resp, indent=2), encoding="utf-8")
        return call_id, resp

    def tavily_extract(
        self,
        urls: list[str] | str,
        *,
        atom_id: str = "",
    ) -> tuple[int, dict[str, Any]]:
        raw_list = [urls] if isinstance(urls, str) else [str(u) for u in urls if u]
        url_list = [assert_public_web_url(u) for u in raw_list]
        key = get_secret("TAVILY_API_KEY")
        resp = _http_json(
            "https://api.tavily.com/extract",
            {"api_key": key, "urls": url_list},
        )
        results = resp.get("results", [])
        summary = "; ".join(f"{r.get('url', '')} ({len(str(r.get('raw_content', '')))} chars)" for r in results[:3])
        call_id = self.mem.log_provider_call(
            provider="tavily",
            partner_track="tavily_search",
            action="extract",
            atom_id=atom_id,
            query_or_target=",".join(url_list)[:400],
            evidence_summary=summary[:1200],
            chars_or_tokens=sum(len(str(r.get("raw_content", ""))) for r in results),
        )
        trace_path = self.artifact_dir / f"call_{call_id:04d}_tavily_extract.json"
        trace_path.write_text(json.dumps(resp, indent=2), encoding="utf-8")
        return call_id, resp

    # --- 2. Firecrawl (/v2 scrape & search; optional Alexandria gracefully degraded on HTTP errors) ---
    def firecrawl_v2_health(self) -> dict[str, Any]:
        """Track Firecrawl `/v2` endpoint health separately from retired `/v1` HTTP 410 and optional Alexandria rows."""
        rows = self.mem.conn.execute(
            "SELECT provider, action, status, evidence_summary FROM provider_calls "
            "WHERE provider IN ('firecrawl', 'firecrawl_alexandria')"
        ).fetchall()
        v2_ok = 0
        v2_err = 0
        retired_v1_410 = 0
        alexandria_ok = 0
        alexandria_unavailable = 0
        for r in rows:
            prov = str(r["provider"] or "")
            act = str(r["action"] or "")
            st = str(r["status"] or "")
            ev = str(r["evidence_summary"] or "")
            if prov == "firecrawl_alexandria":
                if st == "ok":
                    alexandria_ok += 1
                else:
                    alexandria_unavailable += 1
                continue
            if st == "retired_v1_410" or ("HTTP 410" in ev and "/v1/" in ev):
                retired_v1_410 += 1
            elif st == "ok" and act in ("scrape", "search", "v2_scrape", "v2_search"):
                v2_ok += 1
            else:
                v2_err += 1
        return {
            "v2_ok": v2_ok,
            "v2_errors": v2_err,
            "retired_v1_410": retired_v1_410,
            "alexandria_ok": alexandria_ok,
            "alexandria_unavailable": alexandria_unavailable,
        }

    def firecrawl_scrape(
        self,
        url: str,
        *,
        atom_id: str = "",
        formats: list[str] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        url = assert_public_web_url(url)
        key = get_secret("FIRECRAWL_API_KEY")
        endpoint = "https://api.firecrawl.dev/v2/scrape"
        try:
            resp = _http_json(
                endpoint,
                {"url": url, "formats": formats or ["markdown"], "onlyMainContent": True},
                headers={"Authorization": f"Bearer {key}"},
            )
        except ProviderHTTPError as exc:
            status = "retired_v1_410" if (exc.status_code == 410 and "/v1/" in exc.url) else "error"
            self.mem.log_provider_call(
                provider="firecrawl",
                partner_track="firecrawl",
                action="v2_scrape",
                atom_id=atom_id,
                query_or_target=url,
                evidence_summary=f"Firecrawl /v2 scrape failed: {exc}"[:1000],
                chars_or_tokens=0,
                status=status,
            )
            raise
        md = (resp.get("data") or {}).get("markdown", "")
        title = ((resp.get("data") or {}).get("metadata") or {}).get("title", url)
        summary = f"[v2] {title}: {md[:700].replace(chr(10), ' ')}"
        call_id = self.mem.log_provider_call(
            provider="firecrawl",
            partner_track="firecrawl",
            action="v2_scrape",
            atom_id=atom_id,
            query_or_target=url,
            evidence_summary=summary,
            chars_or_tokens=len(md),
        )
        trace_path = self.artifact_dir / f"call_{call_id:04d}_firecrawl.md"
        trace_path.write_text(md, encoding="utf-8")
        return call_id, resp

    def firecrawl_search(
        self,
        query: str,
        *,
        atom_id: str = "",
        limit: int = 5,
        include_alexandria: bool = True,
    ) -> tuple[int, dict[str, Any]]:
        query = assert_public_web_query(query)
        key = get_secret("FIRECRAWL_API_KEY")
        endpoint = "https://api.firecrawl.dev/v2/search"
        payload: dict[str, Any] = {"query": query, "limit": limit}
        if include_alexandria:
            payload["sources"] = ["web", "alexandria"]
        try:
            resp = _http_json(
                endpoint,
                payload,
                headers={"Authorization": f"Bearer {key}"},
            )
        except ProviderHTTPError as exc:
            status = "retired_v1_410" if (exc.status_code == 410 and "/v1/" in exc.url) else "error"
            self.mem.log_provider_call(
                provider="firecrawl",
                partner_track="firecrawl",
                action="v2_search",
                atom_id=atom_id,
                query_or_target=query,
                evidence_summary=f"Firecrawl /v2 search failed: {exc}"[:1000],
                chars_or_tokens=0,
                status=status,
            )
            raise
        raw_data = resp.get("data")
        items = raw_data.get("web", []) if isinstance(raw_data, dict) else (raw_data or [])
        summary = "[v2] " + "; ".join(f"{x.get('title', '')[:60]} ({x.get('url', '')})" for x in items[:3])
        call_id = self.mem.log_provider_call(
            provider="firecrawl",
            partner_track="firecrawl",
            action="v2_search",
            atom_id=atom_id,
            query_or_target=query,
            evidence_summary=summary,
            chars_or_tokens=sum(len(str(x.get("description", ""))) for x in items),
        )
        trace_path = self.artifact_dir / f"call_{call_id:04d}_firecrawl_search.json"
        trace_path.write_text(json.dumps(resp, indent=2), encoding="utf-8")
        return call_id, resp

    def firecrawl_alexandria_discover(
        self,
        query: str,
        *,
        atom_id: str = "",
        limit: int = 5,
    ) -> tuple[int, dict[str, Any]]:
        """Discover Firecrawl Alexandria structured providers via the documented endpoint:
        POST https://api.firecrawl.dev/v2/search with sources=["web", "alexandria"] (free discovery).
        """
        query = assert_public_web_query(query)
        key = get_secret("FIRECRAWL_API_KEY")
        endpoint = "https://api.firecrawl.dev/v2/search"
        try:
            resp = _http_json(
                endpoint,
                {"query": query, "sources": ["web", "alexandria"], "limit": limit},
                headers={"Authorization": f"Bearer {key}"},
            )
        except ProviderHTTPError as exc:
            err_str = str(exc)
            terms_req = "THIRD_PARTY_DATA_TERMS_REQUIRED" in err_str
            status = "terms_required" if terms_req else "unavailable"
            call_id = self.mem.log_provider_call(
                provider="firecrawl_alexandria",
                partner_track="firecrawl",
                action="alexandria_discover",
                atom_id=atom_id,
                query_or_target=query,
                evidence_summary=f"Alexandria {status}: {err_str}"[:1000],
                chars_or_tokens=0,
                status=status,
            )
            return call_id, {
                "available": False,
                "terms_required": terms_req,
                "error": err_str,
                "alexandria": [],
                "providers": [],
                "web": [],
            }

        data = resp.get("data") if isinstance(resp, dict) else {}
        if not isinstance(data, dict):
            data = {}
        alex_tools = data.get("tools") or data.get("alexandria") or resp.get("alexandria") or []
        if not isinstance(alex_tools, list):
            alex_tools = [alex_tools]
        additional_results = data.get("additionalResults") or []
        if not isinstance(additional_results, list):
            additional_results = [additional_results]
        web_items = data.get("web") or []
        if not isinstance(web_items, list):
            web_items = []
        result: dict[str, Any] = dict(resp) if isinstance(resp, dict) else {"data": resp}
        result["available"] = True
        result["terms_required"] = "THIRD_PARTY_DATA_TERMS_REQUIRED" in json.dumps(result)
        result["tools"] = alex_tools
        result["additionalResults"] = additional_results
        result["alexandria"] = alex_tools
        result["providers"] = alex_tools
        result["web"] = web_items
        alex_json = json.dumps({"tools": alex_tools, "additionalResults": additional_results})
        summary = (
            f"[v2/search+alexandria] tools={len(alex_tools)}, additionalResults={len(additional_results)}, "
            f"web={len(web_items)}: {alex_json[:800]}"
        )
        call_id = self.mem.log_provider_call(
            provider="firecrawl_alexandria",
            partner_track="firecrawl",
            action="alexandria_discover",
            atom_id=atom_id,
            query_or_target=query,
            evidence_summary=summary[:1000],
            chars_or_tokens=len(alex_json),
            status="ok",
        )
        trace_path = self.artifact_dir / f"call_{call_id:04d}_firecrawl_alexandria.json"
        trace_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return call_id, result

    def firecrawl_alexandria_execute(
        self,
        provider: str,
        capability: str,
        options: dict[str, Any] | None = None,
        *,
        atom_id: str = "",
    ) -> tuple[int, dict[str, Any]]:
        """Execute a discovered Firecrawl Alexandria tool via POST /v2/scrape.

        Enforces public-terms-only guard on string options and NEVER accepts org-admin terms.
        """
        opts = dict(options or {})
        for v in opts.values():
            if isinstance(v, str) and v.strip():
                assert_public_web_query(v)
        key = get_secret("FIRECRAWL_API_KEY")
        endpoint = "https://api.firecrawl.dev/v2/scrape"
        target_label = f"{provider}/{capability}"
        try:
            resp = _http_json(
                endpoint,
                {"alexandria": {"provider": provider, "capability": capability, "options": opts}},
                headers={"Authorization": f"Bearer {key}"},
            )
        except ProviderHTTPError as exc:
            err_str = str(exc)
            terms_req = "THIRD_PARTY_DATA_TERMS_REQUIRED" in err_str
            status = "terms_required" if terms_req else "error"
            call_id = self.mem.log_provider_call(
                provider="firecrawl_alexandria",
                partner_track="firecrawl",
                action="alexandria_execute",
                atom_id=atom_id,
                query_or_target=target_label,
                evidence_summary=f"Alexandria execute {status}: {err_str}"[:1000],
                chars_or_tokens=0,
                status=status,
            )
            return call_id, {"available": False, "terms_required": terms_req, "error": err_str}

        body_str = json.dumps(resp)
        terms_req = "THIRD_PARTY_DATA_TERMS_REQUIRED" in body_str
        inner_items = ((resp.get("data") or {}).get("alexandria") or []) if isinstance(resp, dict) else []
        inner_err = any(isinstance(x, dict) and x.get("error") for x in inner_items)
        status = "terms_required" if terms_req else ("error" if inner_err else "ok")
        call_id = self.mem.log_provider_call(
            provider="firecrawl_alexandria",
            partner_track="firecrawl",
            action="alexandria_execute",
            atom_id=atom_id,
            query_or_target=target_label,
            evidence_summary=body_str[:1000],
            chars_or_tokens=len(body_str) if status == "ok" else 0,
            status=status,
        )
        trace_path = self.artifact_dir / f"call_{call_id:04d}_firecrawl_alexandria_exec.json"
        trace_path.write_text(json.dumps(resp, indent=2), encoding="utf-8")
        return call_id, {"available": status == "ok", "terms_required": terms_req, "inner_error": inner_err, "data": resp}

    # --- 3. OpenRouter (specialist teachers: Hydrogen xhigh, DeepSeek v4.1 Flash) ---
    def openrouter_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        model: str = "google/gemini-4-hydrogen",
        reasoning_effort: str | None = None,
        atom_id: str = "",
        action: str = "invent",
        provider_label: str = "openrouter",
        max_tokens: int = 8192,
        temperature: float = 0.2,
    ) -> tuple[int, str, dict[str, Any]]:
        key = get_secret("OPENROUTER_API_KEY")
        eff_max_tokens = max(max_tokens, 65536 if reasoning_effort == "xhigh" else (49152 if reasoning_effort == "high" else (24576 if reasoning_effort else 8192)))
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": eff_max_tokens,
        }
        if reasoning_effort:
            payload["reasoning"] = {"effort": reasoning_effort}
        else:
            payload["temperature"] = temperature
        resp = _http_json(
            "https://openrouter.ai/api/v1/chat/completions",
            payload,
            headers={
                "Authorization": f"Bearer {key}",
                "HTTP-Referer": "https://github.com/whitecircle/halo",
                "X-Title": "HALO AutoResearch v4.1",
            },
            timeout=240 if reasoning_effort == "xhigh" else 150,
        )
        msg = ((resp.get("choices") or [{}])[0]).get("message") or {}
        content = msg.get("content") or ""
        reasoning_txt = msg.get("reasoning") or ""
        usage = resp.get("usage") or {}
        total_toks = int(usage.get("total_tokens") or (len(content) // 4))
        model_tag = f"{model}@{reasoning_effort}" if reasoning_effort else model
        call_id = self.mem.log_provider_call(
            provider=provider_label,
            partner_track="openrouter",
            action=action,
            model=model_tag,
            atom_id=atom_id,
            query_or_target=user_prompt[:300],
            evidence_summary=(content or reasoning_txt)[:1200],
            chars_or_tokens=total_toks,
        )
        trace_path = self.artifact_dir / f"call_{call_id:04d}_{provider_label}.txt"
        trace_path.write_text(
            content if not reasoning_txt else f"=== REASONING ===\n{reasoning_txt}\n\n=== CONTENT ===\n{content}",
            encoding="utf-8",
        )
        return call_id, content, resp

    # --- 4. OpenAI independent judge (Terra/Sol direct OpenAI API; narrow fallback ONLY on HTTP 401 or missing key) ---
    def openai_judge(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        model: str = "gpt-6.1-terra",
        reasoning_effort: str | None = "high",
        atom_id: str = "",
        action: str = "judge_rank",
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> tuple[int, str, str, dict[str, Any]]:
        """Returns (call_id, content, actual_provider_label, raw_resp)."""
        direct_model = model.split("/", 1)[1] if model.startswith("openai/") else model
        is_reasoning = any(k in direct_model.lower() for k in ("terra", "sol", "astra", "luna", "gpt-5", "gpt-6", "o1", "o3", "o4"))
        eff_max_tokens = max(max_tokens, 8192 if (is_reasoning and reasoning_effort) else max_tokens)
        skip_direct = bool(
            getattr(self, "_direct_openai_unavailable", False)
            or os.environ.get("AR_SKIP_DIRECT_OPENAI", "").strip().lower() in ("1", "true", "yes")
        )
        if skip_direct:
            or_model = model if "/" in model else f"openai/{direct_model}"
            cid, content, resp = self.openrouter_chat(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=or_model,
                reasoning_effort=reasoning_effort if is_reasoning else None,
                atom_id=atom_id,
                action=f"{action}_openrouter",
                provider_label="openai_via_openrouter",
                max_tokens=eff_max_tokens,
                temperature=temperature,
            )
            return cid, content, "openai_via_openrouter", resp
        try:
            key = get_secret("OPENAI_API_KEY")
            payload: dict[str, Any] = {
                "model": direct_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if is_reasoning:
                payload["max_completion_tokens"] = eff_max_tokens
                if reasoning_effort:
                    payload["reasoning_effort"] = reasoning_effort
            else:
                payload["max_tokens"] = eff_max_tokens
                payload["temperature"] = temperature
            resp = _http_json(
                "https://api.openai.com/v1/chat/completions",
                payload,
                headers={"Authorization": f"Bearer {key}"},
                timeout=120,
            )
            msg = ((resp.get("choices") or [{}])[0]).get("message") or {}
            content = msg.get("content") or ""
            usage = resp.get("usage") or {}
            total_toks = int(usage.get("total_tokens") or (len(content) // 4))
            model_tag = f"{direct_model}@{reasoning_effort}" if reasoning_effort else direct_model
            call_id = self.mem.log_provider_call(
                provider="openai",
                partner_track="independent_judge",
                action=action,
                model=model_tag,
                atom_id=atom_id,
                query_or_target=user_prompt[:300],
                evidence_summary=content[:1200],
                chars_or_tokens=total_toks,
            )
            trace_path = self.artifact_dir / f"call_{call_id:04d}_openai.txt"
            trace_path.write_text(content, encoding="utf-8")
            return call_id, content, "openai_direct", resp
        except (ProviderHTTPError, RuntimeError) as exc:
            is_auth_401 = isinstance(exc, ProviderHTTPError) and exc.status_code == 401
            is_missing_key = isinstance(exc, RuntimeError) and str(exc).startswith("API_KEY_MISSING:")
            if not (is_auth_401 or is_missing_key):
                raise
            reason = "HTTP 401 unauthorized" if is_auth_401 else str(exc)
            self._direct_openai_unavailable = True
            self.mem.log_provider_call(
                provider="openai",
                partner_track="independent_judge",
                action=f"{action}_fallback_trigger",
                model=direct_model,
                atom_id=atom_id,
                query_or_target=user_prompt[:200],
                evidence_summary=f"Direct OpenAI unavailable ({reason}); routing {direct_model} via OpenRouter.",
                status="fallback_to_openrouter",
            )
            or_model = model if "/" in model else f"openai/{direct_model}"
            cid, content, resp = self.openrouter_chat(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=or_model,
                reasoning_effort=reasoning_effort if is_reasoning else None,
                atom_id=atom_id,
                action=f"{action}_fallback",
                provider_label="openai_via_openrouter",
                max_tokens=eff_max_tokens,
                temperature=temperature,
            )
            return cid, content, "openai_via_openrouter", resp

    # --- 5. Local OpenAI-compatible Splash models ($0 API cost, NEVER in competition partner_tracks) ---
    def local_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        spec: str = "local:qwen4-m2",
        reasoning_effort: str | None = None,
        atom_id: str = "",
        action: str = "invent",
        max_tokens: int = 8192,
        temperature: float = 0.2,
        timeout: int = 240,
        cfg: dict[str, Any] | None = None,
    ) -> tuple[int, str, dict[str, Any]]:
        alias, base_url, model = parse_local_spec(spec, cfg=cfg)
        # Local Splash models think by default (262k ctx); ensure real judge/invent calls (>=1024) have >=8192 token headroom.
        raw_mt = int(max_tokens) if max_tokens else 8192
        eff_max_tokens = min(max(raw_mt, 8192), 32768) if raw_mt >= 1024 else raw_mt
        content, usage, raw_resp = local_openai_chat(
            base_url,
            model,
            system_prompt,
            user_prompt,
            max_tokens=eff_max_tokens,
            temperature=temperature,
            timeout=timeout,
            reasoning_effort=reasoning_effort,
        )
        reasoning_txt = str(usage.get("reasoning_content") or "")
        total_toks = int(usage.get("total_tokens") or (len(content) // 4))
        model_tag = f"{alias}:{model}" if alias != "custom" else model
        call_id = self.mem.log_provider_call(
            provider="local_splash",
            partner_track="local_self_hosted",
            action=action,
            model=model_tag,
            atom_id=atom_id,
            query_or_target=user_prompt[:300],
            evidence_summary=(content or reasoning_txt)[:1200],
            chars_or_tokens=total_toks,
        )
        trace_path = self.artifact_dir / f"call_{call_id:04d}_local_splash.txt"
        trace_path.write_text(
            content if not reasoning_txt else f"=== REASONING ===\n{reasoning_txt}\n\n=== CONTENT ===\n{content}",
            encoding="utf-8",
        )
        return call_id, content, raw_resp

    # --- 6. /local_fleet subscription lanes ($0 OpenRouter cost, strictly read-only, NEVER in partner_tracks) ---
    def fleet_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        lane: str = "codex:sol-max",
        cwd: str | Path | None = None,
        task_class: str = "deep",
        timeout_min: int = 15,
        atom_id: str = "",
        action: str = "invent",
        fleet_script: str | Path | None = None,
        cfg: dict[str, Any] | None = None,
    ) -> tuple[int, str, dict[str, Any]]:
        content, meta = fleet_exec_prompt(
            lane,
            system_prompt,
            user_prompt,
            cwd=cwd,
            task_class=task_class,
            timeout_min=timeout_min,
            fleet_script=fleet_script,
            cfg=cfg,
        )
        total_toks = int(meta.get("total_tokens") or (len(content) // 4))
        resolved_lane = str(meta.get("lane") or lane)
        call_id = self.mem.log_provider_call(
            provider="local_fleet",
            partner_track="subscription_fleet",
            action=action,
            model=resolved_lane,
            atom_id=atom_id,
            query_or_target=user_prompt[:300],
            evidence_summary=content[:1200],
            chars_or_tokens=total_toks,
        )
        trace_path = self.artifact_dir / f"call_{call_id:04d}_local_fleet.txt"
        trace_path.write_text(content, encoding="utf-8")
        return call_id, content, meta

    # --- 7. Unified LLM dispatcher (`local:*` -> Splash, `fleet:*` -> /local_fleet, else OpenRouter/OpenAI) ---
    def llm_chat(
        self,
        spec: str,
        system_prompt: str,
        user_prompt: str,
        *,
        reasoning_effort: str | None = None,
        atom_id: str = "",
        action: str = "invent",
        max_tokens: int = 8192,
        temperature: float = 0.2,
        is_judge: bool = False,
        cwd: str | Path | None = None,
        task_class: str | None = None,
        timeout_min: int = 15,
        timeout: int = 240,
        fleet_script: str | Path | None = None,
        cfg: dict[str, Any] | None = None,
    ) -> tuple[int, str, str, dict[str, Any]]:
        """Unified LLM dispatch across local Splash, /local_fleet subscriptions, and OpenRouter/OpenAI.

        Returns `(call_id, content, provider_label, raw_resp_or_meta)`.
        """
        clean_spec = str(spec or "").strip()
        if clean_spec.startswith("local:"):
            cid, content, raw = self.local_chat(
                system_prompt,
                user_prompt,
                spec=clean_spec,
                reasoning_effort=reasoning_effort,
                atom_id=atom_id,
                action=action,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=timeout,
                cfg=cfg,
            )
            return cid, content, "local_splash", raw

        if clean_spec.startswith("fleet:"):
            lane = clean_spec[len("fleet:") :].strip()
            eff_class = task_class or ("review" if is_judge else "deep")
            cid, content, meta = self.fleet_chat(
                system_prompt,
                user_prompt,
                lane=lane,
                cwd=cwd,
                task_class=eff_class,
                timeout_min=timeout_min,
                atom_id=atom_id,
                action=action,
                fleet_script=fleet_script,
                cfg=cfg,
            )
            resolved_lane = str(meta.get("lane") or lane)
            return cid, content, f"local_fleet:{resolved_lane}", meta

        if is_judge:
            return self.openai_judge(
                system_prompt,
                user_prompt,
                model=clean_spec,
                reasoning_effort=reasoning_effort,
                atom_id=atom_id,
                action=action,
                max_tokens=max_tokens,
                temperature=temperature,
            )

        cid, content, raw = self.openrouter_chat(
            system_prompt,
            user_prompt,
            model=clean_spec,
            reasoning_effort=reasoning_effort,
            atom_id=atom_id,
            action=action,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return cid, content, "openrouter", raw
