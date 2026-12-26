"""Prompt-cache tuning for OpenGateway: prices for every model, keep-alives for DeepSeek only.

DeepSeek bills a cached token at a fiftieth of a new one. Hermes already keeps idle chats warm,
compares what that costs with what it saves, and stops by itself. On OpenGateway that never ran
(checked against Hermes 1.1.1). Four small adapters fix it:

- Prices: Hermes takes ``modalities.input`` for a price, fails on the list in it and loses the
  whole catalog. Without prices it never warms a cache and shows no cost.
- Keep-alives: with prices known, Hermes would warm every model that has a cache price. On a dear
  model that is wasted money whenever nobody comes back to the chat, so only DeepSeek is warmed.
- Fallbacks: a keep-alive repeats the whole request, ``fallback_models`` included. Without them it
  can't be answered, and billed, by another model while DeepSeek is down.
- Idle compaction: Hermes summarises a large idle chat once its keep-alives are over. On DeepSeek
  that costs more than re-reading the chat, and loses detail. Other models get no keep-alives.

The cache lifetime is left to Hermes, which assumes 30 minutes. OpenGateway documents five, but
on 2026-12-25 Eco and UltraFast still had every probed prefix after 58 minutes without a read.

There is no public entry point for these, so the adapters wrap Hermes functions. Each one calls
the original, is left out when Hermes no longer has that function, does nothing while
``cache_tuning`` is off, and is removed when the plugin unloads.
"""

from __future__ import annotations

import logging
import sqlite3
import sys
import threading
import time
from contextlib import closing
from typing import Any, Callable
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

GATEWAY_HOST = "apis.opengateway.ai"
_WARMER = "agent.prompt_cache_lifecycle.warmer"
_MARK = "_opengateway_cache_tuning"
_lock = threading.Lock()
_installed: list[tuple[Any, str, Callable[..., Any], Callable[..., Any]]] = []

# Measured on Eco and UltraFast, 2026-12-25: levels in one group read each other's cache.
EFFORT_GROUPS = (("none",), ("minimal", "low"), ("medium", "high", "xhigh", "default"), ("max",))


def enabled() -> bool:
    """``plugins.entries.opengateway.settings.cache_tuning``, on unless it is set to false."""
    try:
        from hermes_cli.config import load_config_readonly

        node: Any = load_config_readonly()
        for part in ("plugins", "entries", "opengateway", "settings"):
            node = node.get(part) if isinstance(node, dict) else None
        return not isinstance(node, dict) or node.get("cache_tuning") is not False
    except Exception:
        return False


def _is_gateway(base_url: Any) -> bool:
    return (urlparse(str(base_url or "")).hostname or "").lower() == GATEWAY_HOST


def _on_gateway(agent: Any) -> bool:
    return getattr(agent, "provider", "") == "opengateway" or _is_gateway(getattr(agent, "base_url", ""))


def _is_deepseek(model: Any) -> bool:
    return str(model or "").startswith("deepseek/")


def _limited() -> bool:
    """Whether keep-alives are held to DeepSeek. Prices start them, so a Hermes that has keep-alives
    but not the function that ``_deepseek_only`` wraps gets no prices either."""
    warmer = sys.modules.get(_WARMER)
    if warmer is None:
        return True
    install()
    return getattr(getattr(warmer, "learned_window", None), _MARK, False)


def _prices(original: Callable[..., Any]) -> Callable[..., Any]:
    def extract(payload: Any) -> Any:
        try:
            return original(payload)
        except TypeError:
            pricing = payload.get("pricing") if isinstance(payload, dict) else None
            if not enabled() or not _limited():
                raise
            return original(pricing) if isinstance(pricing, dict) else {}

    return extract


def _deepseek_only(original: Callable[..., Any]) -> Callable[..., Any]:
    """Hermes asks this before it arms any keep-alive: idle, during a tool, or during a long reply."""

    def window(agent: Any, *args: Any, **kwargs: Any) -> Any:
        if _on_gateway(agent) and not _is_deepseek(getattr(agent, "model", "")) and enabled():
            return None, "only DeepSeek is kept warm on OpenGateway"
        return original(agent, *args, **kwargs)

    return window


def _no_fallbacks(original: Callable[..., Any]) -> Callable[..., Any]:
    def replay(api_kwargs: Any, model: Any, *args: Any, **kwargs: Any) -> Any:
        request = original(api_kwargs, model, *args, **kwargs)
        body = request.get("extra_body")
        extra = body.get("extra") if isinstance(body, dict) else None
        if isinstance(extra, dict) and "fallbacks" in extra and _is_deepseek(model) and enabled():
            kept = {key: value for key, value in extra.items() if key != "fallbacks"}
            body = {key: value for key, value in body.items() if key != "extra"}
            request = {**request, "extra_body": {**body, "extra": kept} if kept else body}
        return request

    return replay


def _idle_compaction(original: Callable[..., Any]) -> Callable[..., Any]:
    def reason(agent: Any, *args: Any, **kwargs: Any) -> str:
        why = original(agent, *args, **kwargs)
        if why == "due" and _on_gateway(agent) and enabled():
            return "cached_reads_cheaper" if _is_deepseek(getattr(agent, "model", "")) else "not_kept_warm"
        return why

    return reason


_ADAPTERS = (
    (_WARMER, "learned_window", _deepseek_only),
    (_WARMER, "bounded_chat_replay", _no_fallbacks),
    (_WARMER, "_compaction_reason", _idle_compaction),
    ("agent.model_metadata", "_extract_pricing", _prices),
)


def install() -> int:
    """Wrap what is loaded and not wrapped yet; returns how many adapters are in place.

    Never imports Hermes' agent modules, which would slow down every ``hermes`` command.
    """
    active = 0
    with _lock:
        for module_name, name, wrap in _ADAPTERS:
            module = sys.modules.get(module_name)
            current = getattr(module, name, None)
            if not callable(current):
                continue
            if not getattr(current, _MARK, False):
                wrapped = wrap(current)
                setattr(wrapped, _MARK, True)
                setattr(module, name, wrapped)
                _installed.append((module, name, current, wrapped))
            active += 1
    return active


def uninstall() -> None:
    """Put Hermes' own functions back, except where something else has wrapped ours since."""
    with _lock:
        while _installed:
            module, name, original, wrapped = _installed.pop()
            if getattr(module, name, None) is wrapped:
                setattr(module, name, original)


def on_turn(**_: Any) -> None:
    """``pre_llm_call``: by now Hermes has loaded the modules that a cold start had not."""
    try:
        if len(_installed) < len(_ADAPTERS):
            install()
    except Exception as exc:
        logger.debug("OpenGateway cache tuning was not installed: %s", type(exc).__name__)


# -- report ----------------------------------------------------------------------------------

_USAGE_SQL = """
SELECT model, billing_base_url, task, SUM(api_call_count), SUM(input_tokens), SUM(cache_read_tokens),
       SUM(output_tokens)
FROM session_model_usage WHERE last_seen >= ? AND billing_base_url LIKE '%opengateway%'
GROUP BY model, billing_base_url, task
"""


def usage(days: int = 30, database: str | None = None) -> dict[str, dict[str, int]]:
    """Tokens per model that this Hermes profile sent through OpenGateway, from its own records."""
    if database is None:
        from hermes_constants import get_hermes_home

        database = str(get_hermes_home() / "state.db")
    totals: dict[str, dict[str, int]] = {}
    with closing(sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=5)) as db:
        for model, url, task, calls, new, cached, output in db.execute(_USAGE_SQL, (time.time() - days * 86400,)):
            if not _is_gateway(url):
                continue
            row = totals.setdefault(str(model), dict.fromkeys(("calls", "new", "cached", "output", "warm"), 0))
            row["calls"] += calls or 0
            row["new"] += new or 0
            row["cached"] += cached or 0
            row["output"] += output or 0
            row["warm"] += (calls or 0) if task == "cache_warm" else 0
    return totals


def _rate(pricing: Any, field: str) -> float | None:
    try:
        return float(pricing[field])
    except (KeyError, TypeError, ValueError):
        return None


def report_lines(catalog: list[dict[str, Any]], days: int = 30, database: str | None = None) -> list[str]:
    """The hit rate per model and what it is worth at today's prices."""
    state = "on" if enabled() else "off (plugins.entries.opengateway.settings.cache_tuning)"
    lines = [f"OpenGateway prompt cache, last {days} days. Tuning: {state}"]
    pricing = {str(item.get("id")): item.get("pricing") for item in catalog}
    totals = usage(days, database)
    for model, row in sorted(totals.items(), key=lambda item: -item[1]["cached"] - item[1]["new"]):
        prompt = row["new"] + row["cached"]
        if not prompt:
            continue
        line = f"  {model}: {row['cached'] / prompt:.1%} of {prompt:,} input tokens cached, {row['calls']} calls"
        if row["warm"]:
            line += f" ({row['warm']} keep-alives)"
        rates = [_rate(pricing.get(model), field) for field in ("prompt", "input_cache_read", "completion")]
        if None not in rates:
            new, cached, output = rates
            paid = row["new"] * new + row["cached"] * cached + row["output"] * output
            line += f"; ${paid:.4f} at today's price, ${paid + row['cached'] * (new - cached):.4f} without the cache"
        lines.append(line)
    if len(lines) == 1:
        lines.append("  No OpenGateway chat in this period.")
    groups = " | ".join(", ".join(group) for group in EFFORT_GROUPS)
    lines.append(f"  DeepSeek keeps one cache per group of thinking levels: {groups}.")
    lines.append("  Changing the group in the middle of a chat bills the whole chat as new input once.")
    return lines
