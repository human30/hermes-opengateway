"""OpenGateway web search for Hermes' ``web_search`` tool.

OpenGateway has no search endpoint of its own. A model on ``POST /v1/responses`` runs the
search with the server-side web search tool and returns the results as JSON. Every search
is billed, so Hermes uses this provider only when the config names it.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx

if __package__:
    from .client import (
        allowlist_hint,
        auth_headers,
        extract_error_message,
        get_cached_models,
        load_section,
        load_top_config,
        model_list,
        post_when_free,
        resolve_endpoint,
    )
else:
    from client import (
        allowlist_hint,
        auth_headers,
        extract_error_message,
        get_cached_models,
        load_section,
        load_top_config,
        model_list,
        post_when_free,
        resolve_endpoint,
    )

try:
    from agent.web_search_provider import WebSearchProvider

    _HAS_WEB_SEARCH = True
except ImportError:
    WebSearchProvider = object  # type: ignore[assignment,misc]
    _HAS_WEB_SEARCH = False

logger = logging.getLogger(__name__)

DEFAULT_SEARCH_MODEL = "deepseek/deepseek-v4.1-flash-eco"
# Searches when the default model can't, at $0.010 a search instead of $0.007 (the models' own
# pages, 2026-12-29). A model or a fallback list from the config is never added to.
DEFAULT_STAND_IN = "openai/gpt-6-luna"
DEFAULT_SEARCH_TIMEOUT_S = 90.0
MAX_RESULTS = 20
# The Responses reference names the first type. The UltraFast page, the only one that is about
# searching with DeepSeek models, names the second, so those models are asked with it first.
_TOOL_TYPES = ("web_search_preview", "web_search")
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

_PROMPT = """\
Search the web for the query below. Then reply with only one JSON object, without prose, \
code fences or citation links, in this shape:

{{"results": [{{"title": "string", "url": "string", "description": "1-2 sentence summary"}}]}}

Return at most {limit} results, the most relevant first, with the absolute https:// address \
of each page you found. Reply {{"results": []}} when nothing fits.

Query: {query}"""


def _fail(error: str) -> dict[str, Any]:
    return {"success": False, "error": error}


def _output_text(payload: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Join the reply's text and collect its annotations."""
    texts: list[str] = []
    annotations: list[dict[str, Any]] = []
    for item in payload.get("output") or []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for part in item.get("content") or []:
            if isinstance(part, dict) and part.get("type") == "output_text":
                texts.append(str(part.get("text") or ""))
                annotations.extend(a for a in part.get("annotations") or [] if isinstance(a, dict))
    return "\n".join(texts), annotations


def _json_rows(text: str) -> list[Any] | None:
    """The ``results`` list in the reply, or ``None`` when the reply is not the asked-for JSON."""
    found = _JSON_OBJECT_RE.search(text)
    if not found:
        return None
    try:
        data = json.loads(found.group(0))
    except ValueError:
        return None
    rows = data.get("results") if isinstance(data, dict) else None
    return rows if isinstance(rows, list) else None


def _to_results(rows: list[Any], limit: int) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        url = str(row.get("url") or "").strip() if isinstance(row, dict) else ""
        if not url.startswith(("http://", "https://")) or url in seen:
            continue
        seen.add(url)
        results.append(
            {
                "title": str(row.get("title") or "").strip(),
                "url": url,
                "description": str(row.get("description") or "").strip(),
                "position": len(results) + 1,
            }
        )
        if len(results) == limit:
            break
    return results


def _stand_ins(cfg: dict[str, Any], model: str) -> list[str]:
    """The models that may search instead of ``model``: the user's own list, or the default one."""
    if cfg.get("fallbacks") is not None:
        return model_list(cfg["fallbacks"], exclude=model)
    if model != DEFAULT_SEARCH_MODEL:
        return []
    known = get_cached_models()
    allowed = not known or any(item.get("id") == DEFAULT_STAND_IN for item in known)
    return [DEFAULT_STAND_IN] if allowed else []


def _tool_refused(response: httpx.Response) -> bool:
    return response.status_code in (400, 422) and "web_search" in extract_error_message(response)[1]


def _blocked(response: httpx.Response, model: str) -> bool:
    """Whether ``model`` was refused before it started, for a reason that another may not have.

    Asking the next model then costs nothing extra. A mistyped model ID has to stay an error.
    """
    if response.status_code >= 500 and response.status_code != 529:
        return False  # It may have started, and been billed.
    code = extract_error_message(response)[0]
    if code == "model_not_found":
        return model == DEFAULT_SEARCH_MODEL
    if code in ("model_access_denied", "unsupported_endpoint", "concurrency_limit_exceeded", "overloaded"):
        return True
    return _tool_refused(response)


class OpenGatewayWebSearchProvider(WebSearchProvider):
    """Web search through a model that OpenGateway lets search the web."""

    @property
    def name(self) -> str:
        return "opengateway"

    @property
    def display_name(self) -> str:
        return "OpenGateway Web Search"

    def is_available(self) -> bool:
        """True when a key is set and the config names OpenGateway for web search.

        Hermes picks any available provider when none is configured. The key alone must not
        be enough, or a paid search would replace the free one without anyone choosing it.
        """
        web = load_top_config("web")
        chosen = str(web.get("search_backend") or web.get("backend") or "").strip().lower()
        return chosen == self.name and bool(resolve_endpoint()[1])

    def supports_search(self) -> bool:
        return True

    def supports_extract(self) -> bool:
        return False

    def get_setup_schema(self) -> dict[str, Any]:
        return {
            "name": self.display_name,
            "badge": "paid",
            "tag": "A model searches the web on OpenGateway; each search is billed; uses OPENGATEWAY_API_KEY",
            "env_vars": [
                {
                    "key": "OPENGATEWAY_API_KEY",
                    "prompt": "OpenGateway API key",
                    "url": "https://opengateway.ai/",
                }
            ],
        }

    def search(self, query: str, limit: int = 5) -> dict[str, Any]:
        text = (query or "").strip()
        if not text:
            return _fail("The search query must not be blank")
        base_url, key = resolve_endpoint()
        if not key:
            return _fail("No OpenGateway key: run `hermes opengateway login` or set OPENGATEWAY_API_KEY")
        try:
            wanted = max(1, min(int(limit), MAX_RESULTS))
        except (TypeError, ValueError):
            wanted = 5
        cfg = load_section("web")
        model = str(cfg.get("model") or "").strip() or DEFAULT_SEARCH_MODEL
        try:
            timeout = float(cfg.get("timeout") or DEFAULT_SEARCH_TIMEOUT_S)
        except (TypeError, ValueError):
            timeout = DEFAULT_SEARCH_TIMEOUT_S
        body: dict[str, Any] = {
            "input": _PROMPT.format(limit=wanted, query=text),
            # Without this the model may answer from memory and make up addresses.
            "tool_choice": "required",
        }
        line = [model, *_stand_ins(cfg, model)]

        def ask(asked: str, others: list[str]) -> httpx.Response:
            body["model"] = asked
            # Once a model was tried, OpenGateway itself goes on to the next one.
            body.pop("extra", None)
            if others:
                body["extra"] = {"fallbacks": others}
            for tool_type in _TOOL_TYPES[::-1] if asked.startswith("deepseek/") else _TOOL_TYPES:
                body["tools"] = [{"type": tool_type}]
                response = post_when_free(
                    f"{base_url}/responses",
                    headers=auth_headers(key),
                    json=body,
                    timeout=httpx.Timeout(timeout, connect=15.0),
                )
                # A refused request runs no search, so asking again costs nothing.
                if not _tool_refused(response):
                    break
            return response

        try:
            response = ask(model, line[1:])
            while response.status_code != 200 and line[1:] and _blocked(response, model):
                line = line[1:]
                logger.warning("OpenGateway web search: %s was refused, asking %s", model, line[0])
                model = line[0]
                response = ask(model, line[1:])
            if response.status_code != 200:
                code, message = extract_error_message(response)
                return _fail(
                    f"OpenGateway web search HTTP {response.status_code}: {allowlist_hint(model, code, message)}"
                )
            payload = response.json()
        except Exception as exc:
            return _fail(f"OpenGateway web search failed: {exc}")

        if not isinstance(payload, dict) or payload.get("error"):
            error = payload.get("error") if isinstance(payload, dict) else None
            detail = error.get("message") if isinstance(error, dict) else error
            return _fail(f"OpenGateway web search failed: {detail or 'unexpected reply'}")
        reply, annotations = _output_text(payload)
        rows = _json_rows(reply)
        if rows is None:
            rows = [a for a in annotations if a.get("type") == "url_citation"]
            if not rows:
                return _fail(f"{model} did not return search results; set web.opengateway.model to another model")
        return {"success": True, "data": {"web": _to_results(rows, wanted)}}
