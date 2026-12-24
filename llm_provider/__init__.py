"""OpenGateway companion LLM model-provider profile for Hermes Agent.

Loaded automatically by Hermes provider discovery while the parent
``opengateway`` plugin is enabled (``provides_model_providers: [llm_provider]``).
Uses only public Hermes APIs.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from typing import Any
from urllib.parse import urlparse

from providers import register_provider
from providers.base import LazyHeaders, ProviderProfile

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://apis.opengateway.ai/v1"


def _get_env_prefer_dotenv(name: str) -> str:
    if not name:
        return ""
    try:
        from agent.secret_scope import get_secret

        val = get_secret(name)
        if val:
            return str(val).strip()
    except ImportError:
        pass
    except Exception:
        pass
    try:
        from hermes_cli.config import get_env_value_prefer_dotenv

        val = get_env_value_prefer_dotenv(name)
        if val:
            return str(val).strip()
    except ImportError:
        pass
    except Exception:
        pass
    return str(os.environ.get(name) or "").strip()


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


def _is_chat_model(item: Any) -> bool:
    if not isinstance(item, dict) or not item.get("id"):
        return False
    if str(item.get("status") or "").lower() == "retired":
        return False
    endpoints = item.get("endpoints")
    if isinstance(endpoints, list) and endpoints and "chat_completions" not in endpoints:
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
        cfg = _load_hermes_config()
        plugin_settings = (
            ((cfg.get("plugins") or {}).get("entries") or {}).get("opengateway") or {}
        ).get("settings")
        if isinstance(plugin_settings, dict):
            s_base = str(plugin_settings.get("base_url") or "").strip()
            if s_base:
                return _normalize_base_url(s_base)
        env_base = _get_env_prefer_dotenv("OPENGATEWAY_BASE_URL")
        if env_base:
            return _normalize_base_url(env_base)
        return _normalize_base_url(self.base_url or DEFAULT_BASE_URL)

    def fetch_models(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 8.0,
    ) -> list[str] | None:
        if not self.supports_model_listing:
            return None
        token = (api_key or "").strip()
        if not token:
            resolved = self.resolve_api_key_secret()
            if resolved:
                token = resolved[0]

        effective_base = self._effective_base_url(base_url)
        url = f"{effective_base.rstrip('/')}/models"

        req = urllib.request.Request(url)
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        req.add_header("Accept", "application/json")
        req.add_header("User-Agent", _user_agent())
        for k, v in self.default_headers.items():
            req.add_header(k, v)

        try:
            from hermes_cli.urllib_security import open_credentialed_url

            ctx = open_credentialed_url(req, timeout=timeout)
        except ImportError:
            ctx = urllib.request.urlopen(req, timeout=timeout)

        try:
            with ctx as resp:
                data = json.loads(resp.read().decode("utf-8"))
            items = data if isinstance(data, list) else data.get("data", [])
            if not isinstance(items, list):
                return None
            return [str(item["id"]) for item in items if _is_chat_model(item)]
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
    fallback_models=(
        "deepseek/deepseek-v4.1-flash-ultrafast",
        "deepseek/deepseek-v4.1-flash-eco",
        "openai/gpt-5.4-mini",
        "anthropic/claude-sonnet-4-6",
        "google/gemini-3.8-flash",
    ),
)

register_provider(opengateway)
