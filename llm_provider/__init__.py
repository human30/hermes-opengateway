"""OpenGateway companion LLM model-provider profile for Hermes Agent.

Loaded automatically by Hermes provider discovery while the parent
``opengateway`` plugin is enabled (``provides_model_providers: [llm_provider]``).
Uses only public Hermes APIs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, NamedTuple
from urllib.parse import urlparse

from providers import register_provider
from providers.base import LazyHeaders, ProviderProfile

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://apis.opengateway.ai/v1"
CATALOG_LOOKUP_TTL_S = 300.0
CATALOG_LOOKUP_TIMEOUT_S = 5.0
BALANCE_TTL_S = 45.0
BALANCE_TIMEOUT_S = 8.0
PRICES_TTL_S = 45.0

# Models that OpenGateway serves on /v1/responses only (catalog of 2026-12-25). Hermes
# asks for a model's wire without network access, so a saved model must be known from
# its ID; the account's live catalog overrules this set for every model it lists.
_RESPONSES_ONLY = frozenset({
    "openai/gpt-5.6",
    "openai/gpt-5.6-sol",
    "openai/gpt-5.6-terra",
    "openai/gpt-6-astra",
    "openai/gpt-6-sol",
    "openai/gpt-6.1-sol",
    "openai/gpt-6.1-terra",
    "openai/gpt-6.2-astra",
    "openai/gpt-6.2-sol",
    "openai/gpt-6.3-astra",
})


class _Catalog(NamedTuple):
    """What one reading of an account's catalog says about its models. Never changed, only replaced."""

    seen: frozenset[str] = frozenset()
    responses_only: frozenset[str] = frozenset()
    endpoints: dict[str, frozenset[str]] = {}
    context_windows: dict[str, int] = {}
    efforts: dict[str, tuple[str, ...]] = {}

    def serves_only_responses(self, model: str) -> bool:
        return model in (self.responses_only if model in self.seen else _RESPONSES_ONLY)


_NO_CATALOG = _Catalog()
# Each account's last catalog and when a model missing from it may be looked up again, by a hash
# of its key and address. Accounts can differ in models, endpoints and limits, so none sees another's.
_catalogs: dict[str, _Catalog] = {}
_next_lookups: dict[str, float] = {}
# When and what each account's balance was last read as, by a hash of its key and address.
_balances: dict[str, tuple[float, str | None]] = {}
# When each account's catalog was last read and the prices in it, by the same kind of hash.
_prices: dict[str, tuple[float, dict[str, list[dict[str, Any]]] | None]] = {}
_prices_lock = threading.Lock()

# A router ID that picks one of two tiers per request. OpenGateway serves it but leaves it
# out of /v1/models: https://opengateway.ai/docs/gateway/ultrafast
AUTOROUTE_MODEL = "deepseek/deepseek-v4.1-flash-autoroute"
AUTOROUTE_TIERS = ("deepseek/deepseek-v4.1-flash-eco", "deepseek/deepseek-v4.1-flash-ultrafast")

# OpenGateway tries at most three models per request, the requested one included.
MAX_FALLBACK_MODELS = 2

# The ``reasoning_effort`` labels in OpenGateway's documentation, weakest first.
EFFORT_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# Families without a thinking level. Sending one could turn a working chat into an error.
_NO_EFFORT_PREFIXES = (
    "openai/gpt-3.5",
    "openai/gpt-4",
    "openai/o1-mini",
    "openai/o1-preview",
    "sionic-ai/",
)


def _get_env_prefer_dotenv(name: str) -> str:
    """Read a secret from Hermes' active profile, or ``""`` when that profile has none.

    ``os.environ`` holds the launch profile's keys in a multi-profile gateway, so it is
    read directly only when Hermes' secret scope does not exist. When Hermes returns
    nothing or refuses, the answer is "no key", never another profile's key.
    """
    if not name:
        return ""
    try:
        from agent.secret_scope import get_secret
    except ImportError as exc:
        if getattr(exc, "name", None) in ("agent", "agent.secret_scope") and isinstance(
            exc, ModuleNotFoundError
        ):
            return str(os.environ.get(name) or "").strip()
        logger.warning("OpenGateway: Hermes' secret scope failed to import: %s", exc)
        return ""
    try:
        val = get_secret(name)
        if not val:
            try:
                from hermes_cli.config import get_env_value_prefer_dotenv
            except ImportError:
                return ""
            val = get_env_value_prefer_dotenv(name)
    except Exception as exc:
        logger.debug("OpenGateway: Hermes refused to read %s: %s", name, type(exc).__name__)
        return ""
    return str(val or "").strip()


def _load_hermes_config() -> dict[str, Any]:
    try:
        from hermes_cli.config import load_config

        cfg = load_config()
        return cfg if isinstance(cfg, dict) else {}
    except ImportError:
        return {}
    except Exception:
        return {}


def _find_custom_entry(name: str) -> dict[str, Any]:
    want = (name or "").strip().lower()
    cfg = _load_hermes_config()
    providers = cfg.get("providers")
    if isinstance(providers, dict):
        for key, entry in providers.items():
            if str(key).strip().lower() == want and isinstance(entry, dict):
                return entry
    custom = cfg.get("custom_providers")
    if isinstance(custom, list):
        for entry in custom:
            if not isinstance(entry, dict):
                continue
            pkey = str(entry.get("provider_key") or "").strip().lower()
            ename = str(entry.get("name") or "").strip().lower()
            if pkey == want or ename == want:
                return entry
    return {}


def _normalize_base_url(raw: str) -> str:
    url = (raw or "").strip().rstrip("/")
    if not url:
        return DEFAULT_BASE_URL
    parsed = urlparse(url)
    if parsed.scheme in ("http", "https") and parsed.path in ("", "/"):
        return f"{url}/v1"
    return url


def _is_responses_only(item: dict[str, Any]) -> bool:
    endpoints = item.get("endpoints")
    return (
        isinstance(endpoints, list)
        and "responses" in endpoints
        and "chat_completions" not in endpoints
    )


def _catalog_items(payload: Any) -> list[dict[str, Any]] | None:
    """The models in a ``/v1/models`` reply, or None when it is not a catalog.

    A catalog is a list of models or an object with that list as ``data``, and it can be empty.
    ``catalog_items`` in the plugin's ``client.py`` accepts the same replies. Hermes loads this
    provider on its own, so it can't share that function.
    """
    raw = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(raw, list):
        return None
    items = [
        item
        for item in raw
        if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip()
    ]
    return items if items or not raw else None


def _read_catalog(items: list[dict[str, Any]]) -> _Catalog:
    """What the catalog says about each model's API, context window and thinking levels."""
    seen: set[str] = set()
    responses_only: set[str] = set()
    endpoints: dict[str, frozenset[str]] = {}
    context_windows: dict[str, int] = {}
    efforts: dict[str, tuple[str, ...]] = {}
    for item in items:
        model_id = item["id"]
        seen.add(model_id)
        if _is_responses_only(item):
            responses_only.add(model_id)
        served = item.get("endpoints")
        if isinstance(served, list):
            endpoints[model_id] = frozenset(str(e) for e in served)
        window = item.get("context_window")
        if type(window) is int and window > 0:
            context_windows[model_id] = window
        reasoning = item.get("reasoning")
        levels = reasoning.get("supported_efforts") if isinstance(reasoning, dict) else None
        if isinstance(levels, list) and levels:
            efforts[model_id] = tuple(str(e).strip().lower() for e in levels)
    if all(tier in seen for tier in AUTOROUTE_TIERS):
        seen.add(AUTOROUTE_MODEL)
        windows = [context_windows[tier] for tier in AUTOROUTE_TIERS if tier in context_windows]
        if windows:
            context_windows[AUTOROUTE_MODEL] = min(windows)
    return _Catalog(frozenset(seen), frozenset(responses_only), endpoints, context_windows, efforts)


def _llm_ids(items: list[Any]) -> list[str]:
    """IDs Hermes can chat with, plus the autoroute ID when both of its tiers are among them."""
    ids = [str(item["id"]) for item in items if _is_llm(item)]
    if AUTOROUTE_MODEL not in ids and all(tier in ids for tier in AUTOROUTE_TIERS):
        ids.insert(ids.index(AUTOROUTE_TIERS[1]) + 1, AUTOROUTE_MODEL)
    return ids


def _plugin_settings() -> dict[str, Any]:
    """``plugins.entries.opengateway.settings`` from Hermes config, or ``{}``."""
    node: Any = _load_hermes_config()
    for part in ("plugins", "entries", "opengateway", "settings"):
        node = node.get(part) if isinstance(node, dict) else None
    return node if isinstance(node, dict) else {}


def _fallback_models(model: str, catalog: _Catalog) -> list[str]:
    """The configured ``fallback_models`` that can stand in for ``model``, at most two."""
    raw = _plugin_settings().get("fallback_models")
    names = raw.split(",") if isinstance(raw, str) else raw if isinstance(raw, list) else []
    wire = "responses" if catalog.serves_only_responses(model) else "chat_completions"
    picked: list[str] = []
    for name in (str(n).strip() for n in names):
        if not name or name == model or name in picked:
            continue
        served = catalog.endpoints.get(name)
        if served is None:
            if wire != "responses" and catalog.serves_only_responses(name):
                continue
        elif wire not in served:
            continue
        picked.append(name)
    return picked[:MAX_FALLBACK_MODELS]


def _wire_effort(model: str, reasoning_config: Any, catalog: _Catalog) -> str:
    """The ``reasoning_effort`` for the thinking level the user chose, or ``""`` to send none."""
    if not isinstance(reasoning_config, dict) or model.startswith(_NO_EFFORT_PREFIXES):
        return ""
    off = reasoning_config.get("enabled") is False
    effort = "none" if off else str(reasoning_config.get("effort") or "").strip().lower()
    if effort not in EFFORT_LEVELS:
        return ""
    levels = catalog.efforts.get(model)
    if not levels or effort in levels:
        return effort
    if effort == "none":
        return ""
    # Take the nearest weaker level. Without one send none: a stronger level than the user chose
    # is never asked for.
    weaker = EFFORT_LEVELS[1 : EFFORT_LEVELS.index(effort)]
    return next((level for level in reversed(weaker) if level in levels), "")


def _money(value: Any) -> str:
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return "unknown"
    return f"-${-amount:,.2f}" if amount < 0 else f"${amount:,.2f}"


def _spendable(data: Any) -> str | None:
    """The amount a ``/v1/credits`` reply says can be spent, such as ``$12.34``, or None when it says none."""
    if not isinstance(data, dict) or str(data.get("currency") or "USD").upper() != "USD":
        return None
    raw = data.get("available_balance")
    if isinstance(raw, bool):
        return None
    try:
        amount = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return _money(amount) if math.isfinite(amount) else None


def _parse_time(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _per_million(value: Any) -> str | None:
    """A price in USD per token as the price of a million, such as ``$0.18``, or None when it isn't one.

    Two decimals, as Hermes writes prices. A smaller price keeps three digits, so that it
    does not read as nothing.
    """
    try:
        amount = Decimal(str(value)) * 1_000_000
    except ArithmeticError:
        return None
    if not amount.is_finite() or amount < 0 or (amount and not -6 <= amount.adjusted() <= 5):
        return None
    whole, _, cents = f"{amount:.{max(2, 2 - amount.adjusted())}f}".partition(".")
    return f"${whole}.{cents.rstrip('0'):0<2}"


def _price_phase(
    pricing: Any, start: datetime | None = None, regular: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """What a catalog ``pricing`` block charges, from ``start`` until its own end, or None without prices.

    ``pricing`` in the answer has the fields that Hermes' model list draws. ``regular`` is the
    same for the list price, which only a discounted price names.
    """
    if not isinstance(pricing, dict):
        return None
    rates = {
        name: _per_million(pricing.get(field))
        for name, field in (("input", "prompt"), ("output", "completion"), ("cache", "input_cache_read"))
    }
    if not rates["input"] or not rates["output"]:
        return None
    price: dict[str, Any] = {**rates, "free": rates["input"] == rates["output"] == "$0.00"}
    try:
        percent = float(pricing.get("discount_percent"))
    except (TypeError, ValueError, OverflowError):
        percent = 0.0
    if 0 < percent <= 100:
        percent = round(percent, 1)
        price["discount_percent"] = int(percent) if percent.is_integer() else percent
        if regular:
            price.update(was_input=regular["pricing"]["input"], was_output=regular["pricing"]["output"])
    return {"from": start, "until": _parse_time(pricing.get("until")), "pricing": price}


def _price_phases(pricing: Any) -> list[dict[str, Any]]:
    """A model's price now and, when the catalog announces a change, the price after it.

    ``GET /v1/models`` carries these fields, but OpenGateway does not document them, so
    anything missing or odd means that the model has no such price.
    """
    regular = _price_phase(pricing.get("list")) if isinstance(pricing, dict) else None
    now = _price_phase(pricing, None, regular)
    if not now:
        return []
    upcoming = pricing.get("next") if isinstance(pricing.get("next"), dict) else {}
    change = _parse_time(upcoming.get("at"))
    now["until"] = now["until"] or change
    following = _price_phase(upcoming, change or now["until"], regular) if now["until"] else None
    return [now, following] if following else [now]


def _chat_prices(item: dict[str, Any]) -> list[dict[str, Any]]:
    """The prices of a chat model, or none when they say 0 and it also makes images, audio or video.

    The catalog says 0 where something other than tokens is billed, so that is not a free model.
    """
    phases = _price_phases(item.get("pricing"))
    modalities = item.get("modalities")
    outputs = modalities.get("output") if isinstance(modalities, dict) else None
    if isinstance(outputs, list) and any(output not in ("text", "decision") for output in outputs):
        if any(phase["pricing"]["free"] for phase in phases):
            return []
    return phases


def _catalog_prices(items: list[Any]) -> dict[str, list[dict[str, Any]]] | None:
    """The prices of a catalog's chat models. The model list never fails over a price."""
    try:
        prices = {str(item["id"]): _chat_prices(item) for item in items if _is_llm(item)}
    except Exception as exc:
        logger.debug("OpenGateway: the catalog's prices could not be read: %s", type(exc).__name__)
        return None
    return {model: phases for model, phases in prices.items() if phases}


def _price_text(price: dict[str, Any]) -> str:
    """A price as a line of text has it, such as ``-70% $0.18/$0.72``."""
    percent = price.get("discount_percent")
    return f"{f'-{percent}% ' if percent else ''}{price['input']}/{price['output']}"


def _balance_window(data: dict[str, Any]) -> dict[str, Any] | None:
    """The balance as a share of ``full_balance_usd``, or None when that is not set.

    Hermes' model picker draws only percentages, and a prepaid balance has none of its own.
    So the user says what counts as full; nothing is guessed.
    """
    amounts = []
    for raw in (_plugin_settings().get("full_balance_usd"), data.get("available_balance")):
        try:
            amounts.append(float(raw) if not isinstance(raw, bool) else math.nan)
        except (TypeError, ValueError, OverflowError):
            return None
    full, available = amounts
    if not math.isfinite(full) or full <= 0 or not math.isfinite(available):
        return None
    if str(data.get("currency") or "USD").upper() != "USD":
        return None
    return {
        "label": f"Balance {_money(available)} of {_money(full)}",
        "used_percent": min(100.0, max(0.0, 100.0 * (1.0 - available / full))),
        "reset_at": None,
    }


def _usage_parts(data: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """Turn a ``/v1/credits`` reply into gauges and text lines for the model picker and ``/usage``."""
    lines = [f"Balance: {_money(data.get('available_balance'))} available"]
    for credit in data.get("model_credits") or []:
        if not isinstance(credit, dict):
            continue
        models = ", ".join(str(m) for m in credit.get("models") or []) or "some models"
        expires = _parse_time(credit.get("expires_at"))
        until = f", expires {expires:%Y-%m-%d}" if expires else ""
        lines.append(f"Credit for {models}: {_money(credit.get('remaining'))} left{until}")
    key = data.get("key") if isinstance(data.get("key"), dict) else {}
    if key.get("status") and key["status"] != "active":
        reason = str(key.get("suspension_reason") or "").replace("_", " ")
        lines.append(f"API key: {key['status']}{f' ({reason})' if reason else ''}")
    balance = _balance_window(data)
    windows: list[dict[str, Any]] = [balance] if balance else []
    limits = key.get("spending_limit") if isinstance(key.get("spending_limit"), dict) else {}
    if limits.get("enforcement") != "none":
        for name in ("daily", "weekly", "monthly"):
            window = limits.get(name)
            if not isinstance(window, dict):
                continue
            try:
                limit, spent = float(window["limit"]), float(window["spent"])
            except (KeyError, TypeError, ValueError):
                continue
            if not (math.isfinite(limit) and math.isfinite(spent)):
                continue
            windows.append(
                {
                    # The picker shows only the label and the percentage, so the amounts go here.
                    "label": f"{name.capitalize()} key limit {_money(max(0.0, limit - spent))} of {_money(limit)}",
                    "used_percent": min(100.0, 100.0 * spent / limit) if limit > 0 else 100.0,
                    "reset_at": _parse_time(window.get("resets_at")),
                }
            )
    return windows, lines


def _account(url: str, key: str) -> str:
    """Names an account's reading without holding its key."""
    return hashlib.sha256(f"{url}\n{key}".encode()).hexdigest()


def _milliseconds(when: datetime | None) -> int | None:
    return None if when is None else round(when.timestamp() * 1000)


def _local_time(when: datetime) -> str:
    local = when.astimezone()
    return f"{local:%b} {local.day} {local:%H:%M %Z}".rstrip()


def _is_llm(item: Any) -> bool:
    """True for a catalog model Hermes can chat with, over Chat Completions or Responses."""
    if not isinstance(item, dict) or not item.get("id"):
        return False
    if str(item.get("status") or "").lower() == "retired":
        return False
    endpoints = item.get("endpoints")
    if isinstance(endpoints, list) and endpoints:
        if "chat_completions" not in endpoints and not _is_responses_only(item):
            return False
    modalities = item.get("modalities")
    if isinstance(modalities, dict):
        outputs = modalities.get("output")
        if isinstance(outputs, list) and outputs and "text" not in outputs:
            return False
    return True


def _user_agent() -> str:
    try:
        from hermes_cli.version_info import hermes_user_agent

        return hermes_user_agent("HermesAgent")
    except Exception:
        return "hermes-cli"


class OpenGatewayProfile(ProviderProfile):
    """OpenAI-compatible multi-model OpenGateway LLM profile."""

    def api_mode_for_model(self, model: str, *, api_key: str | None = None) -> str | None:
        """Send Responses-only models over ``/v1/responses``; None keeps Hermes' own choice.

        Hermes passes ``api_key`` only when it resolves a model, where a lookup is allowed.
        That covers models released after the list above was written.
        """
        model_id = (model or "").strip()
        if not model_id:
            return None
        catalog = self._catalog(api_key=api_key)
        if api_key and not catalog.serves_only_responses(model_id):
            catalog = self._look_up(model_id, api_key=api_key)
        return "codex_responses" if catalog.serves_only_responses(model_id) else None

    def _endpoint(self, api_key: Any = None, base_url: Any = None) -> tuple[str, str]:
        """The address and key of a call: the caller's, or this profile's where it names none."""
        token = api_key.strip() if isinstance(api_key, str) else ""
        if not token:
            resolved = self.resolve_api_key_secret()
            token = resolved[0] if resolved else ""
        return self._effective_base_url(base_url if isinstance(base_url, str) else None), token

    def _catalog(self, *, api_key: Any = None, base_url: Any = None) -> _Catalog:
        """What is known of the account's catalog, without network access."""
        return _catalogs.get(_account(*self._endpoint(api_key, base_url)), _NO_CATALOG)

    def _look_up(self, model_id: str, *, api_key: str, base_url: str | None = None) -> _Catalog:
        """The account's catalog, fetched when it lacks ``model_id``, once per five minutes."""
        url, token = self._endpoint(api_key, base_url)
        account = _account(url, token)
        now = time.monotonic()
        known = _catalogs.get(account, _NO_CATALOG)
        if model_id and model_id not in known.seen and now >= _next_lookups.get(account, -math.inf):
            _next_lookups[account] = now + CATALOG_LOOKUP_TTL_S
            self.fetch_models(api_key=token, base_url=url, timeout=CATALOG_LOOKUP_TIMEOUT_S)
        return _catalogs.get(account, _NO_CATALOG)

    def live_context_length(self, model: str, *, api_key: str = "", base_url: str = "") -> int | None:
        """The context window in OpenGateway's catalog; None leaves Hermes' own estimate."""
        model_id = (model or "").strip()
        return self._look_up(model_id, api_key=api_key, base_url=base_url).context_windows.get(model_id)

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
        """Thinking levels the catalog lists for ``model``; None when it lists none."""
        return self._catalog().efforts.get((model or "").strip())

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, model: str | None = None, **context: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Send the thinking level the user chose; without a choice the model's default stays."""
        catalog = self._catalog(api_key=context.get("api_key"), base_url=context.get("base_url"))
        effort = _wire_effort((model or "").strip(), reasoning_config, catalog)
        return {}, {"reasoning_effort": effort} if effort else {}

    def build_extra_body(
        self, *, session_id: str | None = None, model: str | None = None, **context: Any
    ) -> dict[str, Any]:
        """Name the configured fallback models, which OpenGateway tries when ``model`` fails."""
        catalog = self._catalog(api_key=context.get("api_key"), base_url=context.get("base_url"))
        fallbacks = _fallback_models((model or "").strip(), catalog)
        return {"extra": {"fallbacks": fallbacks}} if fallbacks else {}

    def get_usage_cost(self, model: str, usage: Any) -> Any | None:
        """The amount OpenGateway debited for the call (``usage.cost``), when the reply names it."""
        raw = getattr(usage, "raw_usage", None)
        cost = raw.get("cost") if isinstance(raw, dict) else None
        if type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0:
            return None
        from agent.usage_pricing import CostResult

        return CostResult(
            amount_usd=Decimal(str(cost)),
            status="actual",
            source="provider_cost_api",
            label=f"${cost:.4f}",
        )

    def fetch_account_usage(self, *, base_url: str | None = None, api_key: str | None = None) -> Any | None:
        """Balance, model credits and key limits for ``/usage`` from ``/v1/credits`` (free)."""
        token = api_key.strip() if isinstance(api_key, str) else ""
        if not token:
            resolved = self.resolve_api_key_secret()
            token = resolved[0] if resolved else ""
        if not token:
            return None
        from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow

        windows: list[dict[str, Any]] = []
        lines: list[str] = []
        problem = None
        try:
            data = self._get_json(f"{self._effective_base_url(base_url)}/credits", token, timeout=10.0)
            windows, lines = _usage_parts(data if isinstance(data, dict) else {})
        except urllib.error.HTTPError as exc:
            if exc.code not in (401, 403):
                raise
            problem = f"OpenGateway refused the API key (HTTP {exc.code})"
        return AccountUsageSnapshot(
            provider=self.name,
            source="credits",
            fetched_at=datetime.now(timezone.utc),
            title="OpenGateway account",
            windows=tuple(AccountUsageWindow(**window) for window in windows),
            details=tuple(lines),
            unavailable_reason=problem,
        )

    def balance_text(self) -> str | None:
        """What this profile's key can spend, such as ``$12.34``, or None when that can't be read now.

        For the Desktop half, of which several windows can ask at once: an answer is reused for
        45 seconds. A failed read is None, never an older amount.
        """
        resolved = self.resolve_api_key_secret()
        if not resolved:
            return None
        url = f"{self._effective_base_url()}/credits"
        account = _account(url, resolved[0])
        read_at, text = _balances.get(account, (-math.inf, None))
        if time.monotonic() - read_at < BALANCE_TTL_S:
            return text
        try:
            text = _spendable(self._get_json(url, resolved[0], timeout=BALANCE_TIMEOUT_S))
        except Exception as exc:
            logger.debug("OpenGateway: the balance could not be read: %s", type(exc).__name__)
            text = None
        _balances[account] = (time.monotonic(), text)
        return text

    def _price_table(self) -> tuple[float, dict[str, list[dict[str, Any]]]] | None:
        """The prices in this profile's catalog and their age in seconds, or None without a reading.

        A reading is reused for 45 seconds, also one that Hermes caused by listing the models.
        Several windows can ask at once, so they wait for one another's reading.
        """
        resolved = self.resolve_api_key_secret()
        if not resolved:
            return None
        account = _account(f"{self._effective_base_url()}/models", resolved[0])
        with _prices_lock:
            read_at, table = _prices.get(account, (-math.inf, None))
            if time.monotonic() - read_at >= PRICES_TTL_S:
                asked_at = time.monotonic()
                if self.fetch_models(api_key=resolved[0]) is None:
                    _prices[account] = (asked_at, None)
                read_at, table = _prices[account]
        return None if table is None else (max(0.0, time.monotonic() - read_at), table)

    def model_prices(self) -> dict[str, Any] | None:
        """What the Desktop half shows as the models' prices, or None when they can't be read now.

        Each model has one or two prices in the form that Hermes draws, with the time that each
        holds in milliseconds since 1970 and None for an open end. So a price can change on time
        without another reading.
        """
        reading = self._price_table()
        if not reading:
            return None
        age, table = reading
        return {
            "age_ms": round(age * 1000),
            "prices": {
                model: [
                    {**phase, "from": _milliseconds(phase["from"]), "until": _milliseconds(phase["until"])}
                    for phase in phases
                ]
                for model, phases in table.items()
            },
        }

    def price_lines(self) -> list[str] | None:
        """The discounted and soon changing prices as text, or None when they can't be read."""
        reading = self._price_table()
        if not reading:
            return None
        now = datetime.now(timezone.utc)
        rows = []
        for model, phases in reading[1].items():
            phases = [phase for phase in phases if not phase["until"] or now < phase["until"]]
            if not phases or not (phases[0]["pricing"].get("discount_percent") or phases[0]["until"]):
                continue
            price = phases[0]["pricing"]
            text = _price_text(price)
            if price.get("was_input"):
                text += f", list {price['was_input']}/{price['was_output']}"
            if phases[0]["until"]:
                text += f", until {_local_time(phases[0]['until'])}"
            if len(phases) > 1:
                text += f", then {_price_text(phases[1]['pricing'])}"
            rows.append((model, text))
        width = max((len(model) for model, _ in rows), default=0)
        return [f"{model:<{width}}  {text}" for model, text in rows]

    def resolve_api_key_secret(self) -> tuple[str, str] | None:
        direct = _get_env_prefer_dotenv("OPENGATEWAY_API_KEY")
        if direct:
            return direct, "OPENGATEWAY_API_KEY"

        entry = _find_custom_entry("opengateway")
        if entry:
            inline_key = str(entry.get("api_key") or entry.get("apiKey") or "").strip()
            if inline_key:
                return inline_key, "providers.opengateway.api_key"
            key_env = str(
                entry.get("key_env") or entry.get("api_key_env") or ""
            ).strip()
            if key_env:
                val = _get_env_prefer_dotenv(key_env)
                if val:
                    return val, key_env
        return None

    def _effective_base_url(self, caller_base: str | None = None) -> str:
        if caller_base and caller_base.strip():
            return _normalize_base_url(caller_base)
        entry = _find_custom_entry("opengateway")
        cfg_base = str(
            entry.get("base_url") or entry.get("baseUrl") or entry.get("url") or entry.get("api") or ""
        ).strip()
        if cfg_base:
            return _normalize_base_url(cfg_base)
        s_base = str(_plugin_settings().get("base_url") or "").strip()
        if s_base:
            return _normalize_base_url(s_base)
        env_base = _get_env_prefer_dotenv("OPENGATEWAY_BASE_URL")
        if env_base:
            return _normalize_base_url(env_base)
        return _normalize_base_url(self.base_url or DEFAULT_BASE_URL)

    def _get_json(self, url: str, token: str, *, timeout: float) -> Any:
        req = urllib.request.Request(url)
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        req.add_header("Accept", "application/json")
        req.add_header("User-Agent", _user_agent())
        for k, v in self.default_headers.items():
            req.add_header(k, v)
        try:
            from hermes_cli.urllib_security import open_credentialed_url
        except ImportError:
            open_credentialed_url = urllib.request.urlopen
        with open_credentialed_url(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def fetch_models(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 8.0,
    ) -> list[str] | None:
        if not self.supports_model_listing:
            return None
        base, token = self._endpoint(api_key, base_url)
        url = f"{base}/models"
        asked_at = time.monotonic()
        try:
            items = _catalog_items(self._get_json(url, token, timeout=timeout))
            if items is None:
                logger.debug("fetch_models(opengateway): the reply is not a model catalog")
                return None
            _catalogs[_account(base, token)] = _read_catalog(items)
            _prices[_account(url, token)] = (asked_at, _catalog_prices(items))
            return _llm_ids(items)
        except Exception as exc:
            logger.debug("fetch_models(opengateway): %s", exc)
            return None


opengateway = OpenGatewayProfile(
    name="opengateway",
    aliases=("og",),
    display_name="OpenGateway",
    description="OpenGateway — 100+ models from OpenAI, Anthropic, Google, DeepSeek, MiniMax, and Sionic AI",
    signup_url="https://opengateway.ai/",
    env_vars=("OPENGATEWAY_API_KEY", "OPENGATEWAY_BASE_URL"),
    base_url=DEFAULT_BASE_URL,
    auth_type="api_key",
    api_mode="chat_completions",
    supports_vision=True,
    relay_aware_catalog=True,
    default_headers=LazyHeaders({"User-Agent": _user_agent}),
    default_aux_model="deepseek/deepseek-v4.1-flash-eco",
    # Hermes lists these first and starts its model picker on the first one.
    fallback_models=(
        "deepseek/deepseek-v4.1-flash-eco",
        "deepseek/deepseek-v4.1-flash-ultrafast",
        "openai/gpt-5.4-mini",
        "anthropic/claude-sonnet-4-6",
        "google/gemini-3.8-flash",
    ),
)

register_provider(opengateway)
