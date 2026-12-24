"""Shared auth, config, catalog cache, HTTP and media helpers for OpenGateway.

No network I/O runs at import time. All credentials are read through public
Hermes APIs (``agent.secret_scope.get_secret`` and ``hermes_cli.config``) so
multi-profile gateways keep profile credentials isolated and zero private core
imports are needed.
"""

from __future__ import annotations

import base64
import hashlib
import mimetypes
import os
import threading
import time
from typing import Any
from urllib.parse import urlparse

import httpx

DEFAULT_BASE_URL = "https://apis.opengateway.ai/v1"
CATALOG_TTL_S = 300.0
DEFAULT_TIMEOUT = httpx.Timeout(120.0, connect=15.0)
CATALOG_TIMEOUT = httpx.Timeout(15.0, connect=10.0)
MAX_SINGLE_MEDIA_BYTES = 20 * 1024 * 1024
MAX_TOTAL_MEDIA_BYTES = 32 * 1024 * 1024

_catalog_lock = threading.Lock()
_catalog_cache: dict[tuple[str, str, str], tuple[float, list[dict[str, Any]]]] = {}


def get_secret_value(name: str) -> str:
    """Read a secret from Hermes' active profile scope, preferring ``.env`` over parent env."""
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


def _load_config() -> dict[str, Any]:
    try:
        from hermes_cli.config import load_config

        cfg = load_config()
        return cfg if isinstance(cfg, dict) else {}
    except ImportError:
        return {}
    except Exception:
        return {}


def load_top_config(section: str) -> dict[str, Any]:
    """Return a top-level mapping section from Hermes config, or ``{}``."""
    data = _load_config().get(section)
    return data if isinstance(data, dict) else {}


def load_section(section: str) -> dict[str, Any]:
    """Return ``<section>.opengateway`` from Hermes config, or ``{}``."""
    data = load_top_config(section).get("opengateway")
    return data if isinstance(data, dict) else {}


def _load_plugin_settings() -> dict[str, Any]:
    plugins = load_top_config("plugins")
    entries = plugins.get("entries")
    if isinstance(entries, dict):
        og = entries.get("opengateway")
        if isinstance(og, dict):
            settings = og.get("settings")
            if isinstance(settings, dict):
                return settings
    return {}


def _normalize_entry_dict(entry: dict[str, Any]) -> dict[str, Any]:
    base_url = str(
        entry.get("base_url")
        or entry.get("baseUrl")
        or entry.get("url")
        or entry.get("api")
        or ""
    ).strip()
    api_key = str(entry.get("api_key") or entry.get("apiKey") or "").strip()
    key_env = str(entry.get("key_env") or entry.get("api_key_env") or "").strip()
    return {"base_url": base_url, "api_key": api_key, "key_env": key_env}


def _get_custom_provider(name: str) -> dict[str, Any]:
    """Look up a custom provider block from public ``hermes_cli.config.load_config()``."""
    want = (name or "").strip().lower()
    if not want:
        return {}
    cfg = _load_config()
    providers = cfg.get("providers")
    if isinstance(providers, dict):
        for key, entry in providers.items():
            if str(key).strip().lower() == want and isinstance(entry, dict):
                return _normalize_entry_dict(entry)
    custom = cfg.get("custom_providers")
    if isinstance(custom, list):
        for entry in custom:
            if not isinstance(entry, dict):
                continue
            pkey = str(entry.get("provider_key") or "").strip().lower()
            ename = str(entry.get("name") or "").strip().lower()
            if pkey == want or ename == want:
                return _normalize_entry_dict(entry)
    return {}


def normalize_base_url(raw: str) -> str:
    """Strip trailing slashes and append ``/v1`` when a bare OpenGateway host is given."""
    url = (raw or "").strip().rstrip("/")
    if not url:
        return DEFAULT_BASE_URL
    parsed = urlparse(url)
    if parsed.scheme in ("http", "https") and parsed.path in ("", "/"):
        return f"{url}/v1"
    return url


def resolve_endpoint_with_source() -> tuple[str, str, str]:
    """Resolve ``(base_url, api_key, key_source)`` for OpenGateway.

    Priority for ``api_key``:
    1. ``providers.opengateway.api_key``
    2. Secret named by ``providers.opengateway.key_env`` / ``api_key_env``
    3. ``OPENGATEWAY_API_KEY``

    Priority for ``base_url``:
    1. ``providers.opengateway.base_url``
    2. ``plugins.entries.opengateway.settings.base_url``
    3. ``OPENGATEWAY_BASE_URL``
    4. :data:`DEFAULT_BASE_URL`
    """
    entry = _get_custom_provider("opengateway")
    inline_key = str(entry.get("api_key") or "").strip()
    key_env = str(entry.get("key_env") or "").strip()

    key = ""
    key_source = ""
    if inline_key:
        key = inline_key
        key_source = "providers.opengateway.api_key"
    elif key_env:
        val = get_secret_value(key_env)
        if val:
            key = val
            key_source = key_env
    if not key:
        val = get_secret_value("OPENGATEWAY_API_KEY")
        if val:
            key = val
            key_source = "OPENGATEWAY_API_KEY"

    settings = _load_plugin_settings()
    raw_base = (
        str(entry.get("base_url") or "").strip()
        or str(settings.get("base_url") or "").strip()
        or get_secret_value("OPENGATEWAY_BASE_URL")
        or DEFAULT_BASE_URL
    )
    return normalize_base_url(raw_base), key, key_source


def resolve_endpoint() -> tuple[str, str]:
    """Resolve ``(base_url, api_key)`` for OpenGateway."""
    base_url, key, _ = resolve_endpoint_with_source()
    return base_url, key


def save_api_key(api_key: str, *, base_url: str | None = None) -> None:
    """Persist ``OPENGATEWAY_API_KEY`` (and optional ``OPENGATEWAY_BASE_URL``) to ``.env``."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise ValueError("API key must not be blank")
    from hermes_cli.config import save_env_value

    save_env_value("OPENGATEWAY_API_KEY", clean_key)
    if base_url is not None and base_url.strip():
        save_env_value("OPENGATEWAY_BASE_URL", normalize_base_url(base_url))
    clear_catalog_cache()


def auth_headers(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def allowlist_hint(model: str, code: str, message: str) -> str:
    """Append an actionable console hint when OpenGateway rejects a model allowlist."""
    if code == "model_access_denied":
        return (
            f"Model '{model}' is not enabled for this OpenGateway API key ({message}). "
            "Add it to the key's model allowlist in https://opengateway.ai console."
        )
    return message


def extract_error_message(response: httpx.Response) -> tuple[str, str]:
    """Parse ``(code, message)`` from an OpenAI/OpenGateway error response safely."""
    try:
        response.read()
    except Exception:
        pass
    code = ""
    message = ""
    try:
        payload = response.json()
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict):
                code = str(err.get("code") or err.get("type") or "").strip()
                message = str(err.get("message") or "").strip()
            elif err:
                message = str(err).strip()
    except Exception:
        pass
    if not message:
        message = (response.text or "").strip()[:300] or f"HTTP {response.status_code}"
    return code, message


def clear_catalog_cache() -> None:
    """Clear the in-memory ``/v1/models`` cache (useful for tests and after key changes)."""
    with _catalog_lock:
        _catalog_cache.clear()


def _key_fingerprint(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def _catalog_cache_key(base_url: str, key: str, scope: str) -> tuple[tuple[str, str, str], bool]:
    use_auth = scope == "key" and bool(key)
    cache_id = _key_fingerprint(key) if use_auth else "public"
    effective_scope = scope if not (scope == "key" and not key) else "public"
    return (base_url, effective_scope, cache_id), use_auth


def get_cached_models(scope: str = "key") -> list[dict[str, Any]] | None:
    """Return cached ``/v1/models`` entries without performing network I/O, or ``None``."""
    if scope not in ("key", "public"):
        return None
    base_url, key = resolve_endpoint()
    cache_key, _ = _catalog_cache_key(base_url, key, scope)
    now = time.monotonic()
    with _catalog_lock:
        cached = _catalog_cache.get(cache_key)
        if cached and (now - cached[0]) < CATALOG_TTL_S:
            return list(cached[1])
    return None


def fetch_models(
    scope: str = "key",
    *,
    force: bool = False,
    timeout: httpx.Timeout = CATALOG_TIMEOUT,
) -> list[dict[str, Any]]:
    """Fetch ``GET /v1/models`` with a 300s thread-safe cache.

    ``scope="key"`` sends Bearer auth when a key is configured (so OpenGateway
    returns that key's allowlisted models) and keys the cache by a SHA-256
    fingerprint of the API key. ``scope="public"`` fetches the full public
    catalog without auth.
    """
    if scope not in ("key", "public"):
        raise ValueError(f"Unsupported scope: {scope!r} (expected 'key' or 'public')")
    base_url, key = resolve_endpoint()
    cache_key, use_auth = _catalog_cache_key(base_url, key, scope)
    now = time.monotonic()

    if not force:
        with _catalog_lock:
            cached = _catalog_cache.get(cache_key)
            if cached and (now - cached[0]) < CATALOG_TTL_S:
                return list(cached[1])

    headers = auth_headers(key) if use_auth else {}
    response = httpx.get(f"{base_url}/models", headers=headers, timeout=timeout)
    if response.status_code != 200:
        code, msg = extract_error_message(response)
        suffix = f" ({code})" if code else ""
        raise RuntimeError(f"OpenGateway /models HTTP {response.status_code}{suffix}: {msg}")
    payload = response.json()
    raw_items = payload.get("data", []) if isinstance(payload, dict) else []
    models = [item for item in raw_items if isinstance(item, dict) and item.get("id")]

    with _catalog_lock:
        _catalog_cache[cache_key] = (now, list(models))
    return models


def _format_price_hint(pricing: Any) -> str:
    if not isinstance(pricing, dict):
        return ""
    vps = pricing.get("video_per_second")
    if isinstance(vps, dict) and vps:
        vals: list[float] = []
        for raw in vps.values():
            try:
                vals.append(float(raw))
            except (TypeError, ValueError):
                continue
        if vals:
            lo, hi = min(vals), max(vals)
            return f"${lo:g}/s" if lo == hi else f"${lo:g}–${hi:g}/s"
    prompt = pricing.get("prompt")
    completion = pricing.get("completion")
    if str(prompt) == "0" and str(completion) == "0":
        return "free"
    return ""


def _humanize_model_id(model_id: str) -> str:
    return model_id.rsplit("/", 1)[-1]


def models_for_endpoint(
    endpoint: str,
    fallback: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return active key-accessible models supporting ``endpoint``, falling back cleanly."""
    try:
        catalog = fetch_models(scope="key")
    except Exception:
        return [dict(item) for item in fallback]

    matched: list[dict[str, Any]] = []
    for item in catalog:
        if str(item.get("status") or "").lower() != "active":
            continue
        endpoints = item.get("endpoints") or []
        if endpoint not in endpoints:
            continue
        entry: dict[str, Any] = {
            "id": str(item["id"]),
            "display": _humanize_model_id(str(item["id"])),
        }
        price = _format_price_hint(item.get("pricing"))
        if price:
            entry["price"] = price
        modalities = item.get("modalities")
        if isinstance(modalities, dict):
            inputs = modalities.get("input")
            if isinstance(inputs, list) and inputs:
                entry["modalities"] = [str(m) for m in inputs]
        matched.append(entry)

    return matched if matched else [dict(item) for item in fallback]


def _guess_extension(mime: str, default: str = ".bin") -> str:
    ext = mimetypes.guess_extension((mime or "").split(";", 1)[0].strip().lower())
    if ext == ".jpe":
        return ".jpg"
    return ext or default


def _guess_mime(filename: str, default: str = "application/octet-stream") -> str:
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or default


def is_safe_remote_url(url: str) -> bool:
    """Validate a remote URL via Hermes' public ``tools.url_safety.is_safe_url``."""
    try:
        from tools.url_safety import is_safe_url

        return bool(is_safe_url(url))
    except ImportError:
        try:
            from utils.url_safety import is_safe_url

            return bool(is_safe_url(url))
        except ImportError:
            parsed = urlparse(url)
            return parsed.scheme in ("http", "https") and bool(parsed.hostname)


def _create_safe_http_client() -> httpx.Client:
    try:
        from tools.url_safety import create_ssrf_safe_client

        return create_ssrf_safe_client(timeout=60.0, follow_redirects=True)
    except ImportError:
        try:
            from utils.url_safety import create_ssrf_safe_client

            return create_ssrf_safe_client(timeout=60.0, follow_redirects=True)
        except ImportError:
            return httpx.Client(timeout=60.0, follow_redirects=False)


def _read_url_bytes(url: str, *, max_bytes: int) -> tuple[bytes, str, str]:
    safe_label = redact_url(url)
    if not is_safe_remote_url(url):
        raise ValueError(f"Media URL failed SSRF safety check: {safe_label}")

    with _create_safe_http_client() as client:
        with client.stream("GET", url) as resp:
            if resp.status_code >= 400:
                raise ValueError(f"Failed to fetch media URL ({resp.status_code}): {safe_label}")
            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_bytes():
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(
                        f"Media from {safe_label} exceeds maximum allowed size of {max_bytes} bytes"
                    )
                chunks.append(chunk)
            raw = b"".join(chunks)
            content_type = resp.headers.get("content-type", "").split(";", 1)[0].strip()

    path_name = urlparse(url).path.rsplit("/", 1)[-1]
    mime = content_type or _guess_mime(path_name, "application/octet-stream")
    fname = path_name or f"media{_guess_extension(mime)}"
    return raw, fname, mime


def _guard_local_read(path: str) -> None:
    try:
        from agent.file_safety import raise_if_read_blocked

        raise_if_read_blocked(path)
    except ImportError:
        return


def load_media_bytes(
    ref: str,
    *,
    max_bytes: int = MAX_SINGLE_MEDIA_BYTES,
) -> tuple[bytes, str, str]:
    """Load ``(raw_bytes, filename, mime_type)`` from a data URL, HTTP(S) URL, or local file."""
    value = (ref or "").strip()
    if not value:
        raise ValueError("Media reference must not be blank")
    lower = value.lower()

    if lower.startswith("data:"):
        header, sep, payload = value.partition(",")
        if not sep:
            raise ValueError("Invalid data URL: missing comma separator")
        meta = header[5:]
        is_b64 = ";base64" in meta.lower()
        mime = meta.split(";", 1)[0].strip() or "application/octet-stream"
        if is_b64:
            raw = base64.b64decode(payload)
        else:
            raw = payload.encode("utf-8")
        if len(raw) > max_bytes:
            raise ValueError(f"Media exceeds maximum allowed size of {max_bytes} bytes")
        return raw, f"media{_guess_extension(mime)}", mime

    if lower.startswith(("http://", "https://")):
        return _read_url_bytes(value, max_bytes=max_bytes)

    _guard_local_read(value)
    if not os.path.isfile(value):
        raise FileNotFoundError(f"Media file not found: {value}")
    size = os.path.getsize(value)
    if size > max_bytes:
        raise ValueError(f"Media file '{value}' ({size} bytes) exceeds limit of {max_bytes} bytes")
    with open(value, "rb") as fh:
        raw = fh.read()
    if len(raw) > max_bytes:
        raise ValueError(f"Media file '{value}' exceeds limit of {max_bytes} bytes")
    fname = os.path.basename(value) or "media.bin"
    mime = _guess_mime(fname, "application/octet-stream")
    return raw, fname, mime


def load_media_data_url(
    ref: str,
    *,
    max_bytes: int = MAX_SINGLE_MEDIA_BYTES,
) -> tuple[str, int]:
    """Return ``(data_url, raw_byte_len)`` for a media reference."""
    raw, _, mime = load_media_bytes(ref, max_bytes=max_bytes)
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{encoded}", len(raw)


def redact_url(url: str) -> str:
    """Drop query strings and userinfo when showing remote URLs in logs/errors."""
    parsed = urlparse(url)
    if not parsed.scheme:
        return url
    host = parsed.netloc.rpartition("@")[2]
    return f"{parsed.scheme}://{host}{parsed.path}"
