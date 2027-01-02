"""CLI subcommand (``hermes opengateway``) and slash command (``/opengateway``)."""

from __future__ import annotations

import getpass
import sys
from collections import Counter
from typing import Any

import httpx

if __package__:
    from . import prompt_cache
    from .client import (
        DEFAULT_TIMEOUT,
        auth_headers,
        catalog_items,
        extract_error_message,
        fetch_models,
        normalize_base_url,
        resolve_endpoint_with_source,
        save_api_key,
    )
    from .providers import OpenGatewayVideoGenProvider
else:
    import prompt_cache
    from client import (
        DEFAULT_TIMEOUT,
        auth_headers,
        catalog_items,
        extract_error_message,
        fetch_models,
        normalize_base_url,
        resolve_endpoint_with_source,
        save_api_key,
    )
    from providers import OpenGatewayVideoGenProvider

# Not an endpoint: a chat model is served on Chat Completions, on Responses, or on both.
_CHAT = "chat"
_CHAT_ENDPOINTS = frozenset({"chat_completions", "responses"})
_ENDPOINT_LABELS = (
    (_CHAT, "LLM chat"),
    ("audio_speech", "TTS"),
    ("audio_transcriptions", "STT"),
    ("images_generations", "Image gen"),
    ("images_edits", "Image edit"),
    ("videos", "Video"),
    ("decisions", "Decisions"),
    ("embeddings", "Embeddings"),
)


_LLM_MISSING = (
    "LLM provider 'opengateway' is not loaded: it needs Hermes 1.1.0 or later with this plugin enabled. "
    "TTS, STT, image, video and the tools work without it."
)


def _llm_provider_loaded() -> bool:
    """Whether Hermes loaded the companion ``llm_provider`` (Hermes before 1.1.0 ignores it)."""
    try:
        from providers import get_provider_profile

        return get_provider_profile("opengateway") is not None
    except Exception:
        return False


def _price_lines() -> list[str]:
    """The chat models whose price changes, with today's price and the next change."""
    if not _llm_provider_loaded():
        return [_LLM_MISSING]
    from providers import get_provider_profile

    lines = get_provider_profile("opengateway").price_lines()
    if lines is None:
        return ["The prices could not be read. `hermes opengateway status` checks the key and the connection."]
    if not lines:
        return ["No chat model is discounted now or due to change its price."]
    return ["OpenGateway prices that change (USD per 1M input/output tokens):", *(f"  {line}" for line in lines)]


def _cache_lines(days: int = 30) -> list[str]:
    """How much of the input came from the prompt cache; without the catalog, no amounts."""
    try:
        catalog = fetch_models(scope="key")
    except Exception:
        catalog = []
    try:
        return prompt_cache.report_lines(catalog, days)
    except Exception as exc:
        return [f"The usage records of Hermes could not be read: {type(exc).__name__}"]


def _fetch_credits(base_url: str, key: str) -> dict[str, Any]:
    resp = httpx.get(f"{base_url}/credits", headers=auth_headers(key), timeout=DEFAULT_TIMEOUT)
    if resp.status_code != 200:
        code, msg = extract_error_message(resp)
        suffix = f" ({code})" if code else ""
        raise RuntimeError(f"HTTP {resp.status_code}{suffix}: {msg}")
    data = resp.json()
    if not isinstance(data, dict):
        raise RuntimeError("Unexpected /credits response shape")
    return data


def _outputs_text(item: dict[str, Any]) -> bool:
    """False only when the catalog lists a model's outputs and text is not one of them."""
    modalities = item.get("modalities")
    outputs = modalities.get("output") if isinstance(modalities, dict) else None
    return not (isinstance(outputs, list) and outputs) or "text" in outputs


def _count_active_endpoints(models: list[dict[str, Any]]) -> Counter[str]:
    """Models per endpoint, and under ``_CHAT`` those Hermes can chat with, each counted once."""
    counts: Counter[str] = Counter()
    for item in models:
        if str(item.get("status") or "").lower() == "retired":
            continue
        endpoints = item.get("endpoints")
        served = {str(ep) for ep in endpoints} if isinstance(endpoints, list) else set()
        counts.update(served)
        if served & _CHAT_ENDPOINTS and _outputs_text(item):
            counts[_CHAT] += 1
    return counts


def _format_limit_lines(credits: dict[str, Any]) -> list[str]:
    """Describe the key's spending limits and the credits that only pay for some models."""
    lines: list[str] = []
    key = credits.get("key") if isinstance(credits.get("key"), dict) else {}
    limits = key.get("spending_limit") if isinstance(key.get("spending_limit"), dict) else {}
    effect = {
        "hard": "requests stop at the limit",
        "soft": "requests continue past the limit",
        "none": "not enforced",
    }.get(str(limits.get("enforcement") or ""), "")
    for name in ("daily", "weekly", "monthly"):
        window = limits.get(name)
        if not isinstance(window, dict):
            continue
        parts = [f"{window.get('spent')} of {window.get('limit')} USD spent"]
        if window.get("resets_at"):
            parts.append(f"resets {window['resets_at']}")
        if effect:
            parts.append(effect)
        lines.append(f"  Limit:    {name}, " + ", ".join(parts))
    for credit in credits.get("model_credits") or []:
        if not isinstance(credit, dict):
            continue
        models = ", ".join(str(m) for m in credit.get("models") or []) or "some models"
        expires = f", expires {credit['expires_at']}" if credit.get("expires_at") else ""
        lines.append(f"  Credit:   {credit.get('remaining')} USD for {models}{expires}")
    return lines


def _format_status_lines(
    *,
    base_url: str,
    key_source: str,
    credits: dict[str, Any] | None = None,
    models: list[dict[str, Any]] | None = None,
    error: str = "",
) -> list[str]:
    lines = ["OpenGateway status:"]
    lines.append(f"  Base URL: {base_url}")
    if not key_source:
        lines.append("  API key:  not set")
        lines.append("  Setup:    hermes opengateway login  (or `hermes plugins config opengateway`)")
        return lines
    lines.append(f"  API key:  configured (source: {key_source})")
    if error:
        lines.append(f"  Probe:    failed ({error})")
        return lines
    if isinstance(credits, dict):
        bal = credits.get("balance")
        avail = credits.get("available_balance")
        cur = credits.get("currency") or "USD"
        kstatus = (credits.get("key") or {}).get("status") or "unknown"
        lines.append(f"  Balance:  {bal} {cur} (available: {avail}, key status: {kstatus})")
        lines.extend(_format_limit_lines(credits))
    if models is not None:
        counts = _count_active_endpoints(models)
        parts = [f"{label}: {counts.get(ep, 0)}" for ep, label in _ENDPOINT_LABELS]
        lines.append(f"  Models:   {len(models)} total allowed")
        lines.append("  Caps:     " + ", ".join(parts))
    return lines


def _cmd_login(args: Any) -> int:
    raw_key = ""
    if getattr(args, "api_key_stdin", False):
        raw_key = sys.stdin.read().strip()
    elif getattr(args, "api_key", None):
        raw_key = str(args.api_key).strip()
    else:
        try:
            raw_key = getpass.getpass("OpenGateway API key: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nCancelled.")
            return 1

    if not raw_key:
        print("No API key provided.", file=sys.stderr)
        return 1

    cur_base, _, _ = resolve_endpoint_with_source()
    raw_base = getattr(args, "base_url", None)
    target_base = normalize_base_url(raw_base) if raw_base else cur_base

    credits: dict[str, Any] | None = None
    models: list[dict[str, Any]] | None = None
    if not getattr(args, "no_verify", False):
        try:
            credits = _fetch_credits(target_base, raw_key)
        except Exception as exc:
            print(f"Verification failed against {target_base}/credits: {exc}", file=sys.stderr)
            return 1
        try:
            resp = httpx.get(
                f"{target_base}/models",
                headers=auth_headers(raw_key),
                timeout=DEFAULT_TIMEOUT,
            )
            if resp.status_code != 200:
                code, msg = extract_error_message(resp)
                raise RuntimeError(f"HTTP {resp.status_code}{f' ({code})' if code else ''}: {msg}")
            models = catalog_items(resp.json())
        except Exception as exc:
            # /credits accepted the key, so it is saved all the same.
            print(
                f"Warning: the key works, but its models could not be read from {target_base}/models: {exc}",
                file=sys.stderr,
            )

    try:
        save_api_key(raw_key, base_url=raw_base if raw_base else None)
    except Exception as exc:
        print(f"Failed to save API key: {exc}", file=sys.stderr)
        return 1

    print("Saved OPENGATEWAY_API_KEY to the active profile .env.")
    for line in _format_status_lines(
        base_url=target_base,
        key_source="OPENGATEWAY_API_KEY",
        credits=credits,
        models=models,
    ):
        print(line)
    if _llm_provider_loaded():
        print("LLM provider 'opengateway' is registered automatically (e.g. `/model opengateway:<model>`).")
    else:
        print(_LLM_MISSING)
    return 0


def _cmd_status(args: Any) -> int:
    base_url, key, key_source = resolve_endpoint_with_source()
    if not key:
        for line in _format_status_lines(base_url=base_url, key_source=""):
            print(line)
        return 1
    credits: dict[str, Any] | None = None
    models: list[dict[str, Any]] | None = None
    err = ""
    try:
        credits = _fetch_credits(base_url, key)
        models = fetch_models(scope="key", force=True)
    except Exception as exc:
        err = str(exc)
    for line in _format_status_lines(
        base_url=base_url,
        key_source=key_source,
        credits=credits,
        models=models,
        error=err,
    ):
        print(line)
    return 0 if not err else 1


def _cmd_video(args: Any) -> int:
    try:
        path = OpenGatewayVideoGenProvider().fetch_job(str(getattr(args, "job_id", "") or ""))
    except Exception as exc:
        print(f"Could not fetch the video: {exc}", file=sys.stderr)
        return 1
    print(path)
    return 0


def _cmd_models(args: Any) -> int:
    scope = "public" if getattr(args, "public", False) else "key"
    endpoint = str(getattr(args, "endpoint", None) or "").strip()
    try:
        catalog = fetch_models(scope=scope)
    except Exception as exc:
        print(f"Failed to fetch OpenGateway models: {exc}", file=sys.stderr)
        return 1
    rows = []
    for item in catalog:
        status = str(item.get("status") or "").lower()
        if status == "retired":
            continue
        eps = item.get("endpoints") or []
        if endpoint and endpoint not in eps:
            continue
        rows.append((str(item.get("id") or ""), ",".join(str(e) for e in eps)))
    rows.sort()
    print(f"OpenGateway models (scope={scope}{f', endpoint={endpoint}' if endpoint else ''}): {len(rows)}")
    for mid, eps in rows:
        print(f"  {mid:<44} {eps}")
    return 0


def _cmd_prices(args: Any) -> int:
    print("\n".join(_price_lines()))
    return 0


def _cmd_cache(args: Any) -> int:
    print("\n".join(_cache_lines(max(1, int(getattr(args, "days", None) or 30)))))
    return 0


def setup_cli(parser: Any) -> None:
    sub = parser.add_subparsers(dest="og_action")

    for alias in ("login", "setup"):
        p_login = sub.add_parser(alias, help="Save and verify OPENGATEWAY_API_KEY (enables LLM + media + tools)")
        p_login.add_argument("--api-key", help="API key value (prefer interactive prompt or --api-key-stdin)")
        p_login.add_argument("--api-key-stdin", action="store_true", help="Read API key from stdin")
        p_login.add_argument("--base-url", help="Optional custom OpenGateway API base URL")
        p_login.add_argument("--no-verify", action="store_true", help="Save without calling /v1/credits")
        p_login.set_defaults(func=_cmd_login)

    p_status = sub.add_parser("status", help="Show OpenGateway key status, balance, and model counts")
    p_status.set_defaults(func=_cmd_status)

    p_models = sub.add_parser("models", help="List available OpenGateway models")
    p_models.add_argument("--endpoint", help="Filter by endpoint (e.g. chat_completions, audio_speech, images_generations, videos)")
    p_models.add_argument("--public", action="store_true", help="Browse the full public catalog instead of key-allowed models")
    p_models.set_defaults(func=_cmd_models)

    p_prices = sub.add_parser("prices", help="Show current discounts, prices and their next change")
    p_prices.set_defaults(func=_cmd_prices)

    p_cache = sub.add_parser("cache", help="Show how much input came from the prompt cache, and what that saved")
    p_cache.add_argument("--days", type=int, default=30, help="How many days back to count (default: 30)")
    p_cache.set_defaults(func=_cmd_cache)

    p_video = sub.add_parser("video", help="Download the video of a job that was already submitted")
    p_video.add_argument("job_id", help="Job id from the video_generate error message")
    p_video.set_defaults(func=_cmd_video)

    parser.set_defaults(func=handle_cli)


def handle_cli(args: Any) -> int:
    action = getattr(args, "og_action", None)
    if action in ("login", "setup"):
        return _cmd_login(args)
    if action == "models":
        return _cmd_models(args)
    if action == "prices":
        return _cmd_prices(args)
    if action == "cache":
        return _cmd_cache(args)
    if action == "video":
        return _cmd_video(args)
    return _cmd_status(args)


def handle_slash_command(raw_args: str = "") -> str:
    """Read-only ``/opengateway`` command: status, prices or cache (refuses secrets passed in chat)."""
    text = (raw_args or "").strip()
    if text.lower() == "prices":
        return "\n".join(_price_lines())
    if text.lower() == "cache":
        return "\n".join(_cache_lines())
    if text and text.lower() not in ("status", "help"):
        return (
            "Do not paste API keys into chat messages (chat transcripts are saved).\n"
            "Set your OpenGateway key safely with one of:\n"
            "  - `hermes opengateway login`\n"
            "  - `hermes plugins config opengateway`\n"
            "  - Desktop Plugins -> OpenGateway settings\n"
            "  - `OPENGATEWAY_API_KEY=...` in your profile `.env`"
        )
    base_url, key, key_source = resolve_endpoint_with_source()
    if not key:
        return "\n".join(_format_status_lines(base_url=base_url, key_source=""))
    credits: dict[str, Any] | None = None
    models: list[dict[str, Any]] | None = None
    err = ""
    try:
        credits = _fetch_credits(base_url, key)
        models = fetch_models(scope="key")
    except Exception as exc:
        err = str(exc)
    return "\n".join(
        _format_status_lines(
            base_url=base_url,
            key_source=key_source,
            credits=credits,
            models=models,
            error=err,
        )
    )
