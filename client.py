"""Shared auth, config, catalog cache, HTTP and media helpers for OpenGateway.

No network I/O runs at import time. All credentials are read through public
Hermes APIs (``agent.secret_scope.get_secret`` and ``hermes_cli.config``) so
multi-profile gateways keep profile credentials isolated and zero private core
imports are needed. A profile without a key has no key: ``os.environ`` is read
directly only when Hermes itself is not importable.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import mimetypes
import os
import threading
import time
from typing import Any
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://apis.opengateway.ai/v1"
CATALOG_TTL_S = 300.0
DEFAULT_TIMEOUT = httpx.Timeout(120.0, connect=15.0)
CATALOG_TIMEOUT = httpx.Timeout(15.0, connect=10.0)
# Hermes asks providers for their models while it builds a tool schema, so that
# path must not wait long, nor wait again on every build while the API is down.
PICKER_CATALOG_TIMEOUT = httpx.Timeout(4.0, connect=3.0)
CATALOG_FAILURE_TTL_S = 60.0
TRANSIENT_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529})
OVERLOADED_STATUS = 529
OVERLOAD_ATTEMPTS = 3
OVERLOAD_WAIT_CAP_S = 10.0
MAX_SINGLE_MEDIA_BYTES = 20 * 1024 * 1024
MAX_TOTAL_MEDIA_BYTES = 32 * 1024 * 1024
# The catalog prices tokens and seconds of video. It says 0 for a model that is billed by
# another unit, so these are from the models' own pages on opengateway.ai/models (2026-12-26).
UNIT_PRICES = {
    "sionic-ai/flux-3-image-klein": "$0.01/image",
    "sionic-ai/sensenova-u1.6": "$0.03/image",
    "sionic-ai/qwen3-tts-1.7b": "$10/1M chars",
    "sionic-ai/qwen3-asr-1.7b": "$0.002/min",
}
# What is billed by the token. Only there does a token price of 0 mean that a model is free.
_TOKEN_ENDPOINTS = frozenset({"chat_completions", "messages", "responses", "decisions", "embeddings"})
_TOKEN_OUTPUTS = frozenset({"text", "decision", "embedding"})

_catalog_lock = threading.Lock()
_catalog_cache: dict[tuple[str, str, str], tuple[float, list[dict[str, Any]]]] = {}
_catalog_failures: dict[tuple[str, str, str], float] = {}


def get_secret_value(name: str) -> str:
    """Read a secret from Hermes' active profile, or ``""`` when that profile has none.

    Hermes decides whether ``os.environ`` may answer. In a gateway that serves
    several profiles it holds the launch profile's keys, so when Hermes returns
    nothing or refuses (``UnscopedSecretError``) this must not read it anyway.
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
            val = _get_profile_dotenv_value(name)
    except Exception as exc:
        logger.debug("OpenGateway: Hermes refused to read %s: %s", name, type(exc).__name__)
        return ""
    return str(val or "").strip()


def _get_profile_dotenv_value(name: str) -> str | None:
    """Read ``name`` from the active profile's ``.env`` (scope-aware in Hermes)."""
    try:
        from hermes_cli.config import get_env_value_prefer_dotenv
    except ImportError:
        return None
    return get_env_value_prefer_dotenv(name)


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


def retry_delay_s(response: httpx.Response | None, default: float, *, cap: float = 30.0) -> float:
    """Seconds to wait before the next try, honoring a numeric ``Retry-After`` up to ``cap``."""
    if response is not None:
        try:
            return min(cap, max(default, float(response.headers.get("Retry-After") or "")))
        except (TypeError, ValueError):
            pass
    return default


def _is_overloaded(response: httpx.Response) -> bool:
    """True when OpenGateway turned a request away before starting it because it is too busy."""
    if response.status_code == OVERLOADED_STATUS:
        return True
    return (
        response.status_code == 429
        and extract_error_message(response)[0] == "concurrency_limit_exceeded"
    )


def post_when_free(url: str, **request: Any) -> httpx.Response:
    """``httpx.post`` that waits and tries again while OpenGateway is too busy to start.

    Only the two answers that mean "not started" are retried: a full concurrency limit
    and an overloaded model. A spent budget is also a 429 and is returned at once.
    """
    for attempt in range(1, OVERLOAD_ATTEMPTS + 1):
        response = httpx.post(url, **request)
        if attempt == OVERLOAD_ATTEMPTS or not _is_overloaded(response):
            break
        time.sleep(retry_delay_s(response, float(attempt), cap=OVERLOAD_WAIT_CAP_S))
    return response


def model_list(value: Any, *, exclude: str = "", limit: int = 2) -> list[str]:
    """Model IDs from a config value that is a list or a comma-separated string."""
    names = value.split(",") if isinstance(value, str) else value if isinstance(value, list) else []
    picked: list[str] = []
    for name in (str(n).strip() for n in names):
        if name and name != exclude and name not in picked:
            picked.append(name)
    return picked[:limit]


def clear_catalog_cache() -> None:
    """Clear the in-memory ``/v1/models`` cache (useful for tests and after key changes)."""
    with _catalog_lock:
        _catalog_cache.clear()
        _catalog_failures.clear()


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
    catalog without auth. A reply that is not a catalog raises and leaves the cache as it was.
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
    models = catalog_items(response.json())

    with _catalog_lock:
        _catalog_cache[cache_key] = (now, list(models))
        _catalog_failures.pop(cache_key, None)
    return models


def catalog_items(payload: Any) -> list[dict[str, Any]]:
    """The models in a ``/v1/models`` reply; raises ``RuntimeError`` when it is not a catalog.

    A catalog is a list of models or an object with that list as ``data``, and it can be empty.
    ``_catalog_items`` in ``llm_provider`` accepts the same replies.
    """
    raw = payload.get("data") if isinstance(payload, dict) else payload
    if isinstance(raw, list):
        items = [
            item
            for item in raw
            if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip()
        ]
        if items or not raw:
            return items
    raise RuntimeError("OpenGateway /models returned an unexpected response shape")


def _fetch_models_for_picker() -> list[dict[str, Any]] | None:
    """Return the key's catalog for a model picker without stalling, or ``None``.

    After a failure the API is left alone for :data:`CATALOG_FAILURE_TTL_S`; until
    it answers again the last catalog seen is reused, however old.
    """
    base_url, key = resolve_endpoint()
    cache_key, _ = _catalog_cache_key(base_url, key, "key")
    with _catalog_lock:
        failed_at = _catalog_failures.get(cache_key)
        stale = _catalog_cache.get(cache_key)
    if failed_at is None or (time.monotonic() - failed_at) >= CATALOG_FAILURE_TTL_S:
        try:
            return fetch_models(scope="key", timeout=PICKER_CATALOG_TIMEOUT)
        except Exception as exc:
            logger.debug("OpenGateway catalog unavailable: %s", exc)
            with _catalog_lock:
                _catalog_failures[cache_key] = time.monotonic()
    return list(stale[1]) if stale else None


def _is_number(value: Any, number: float) -> bool:
    try:
        return float(value) == number
    except (TypeError, ValueError):
        return False


def _zero_per_token(pricing: dict[str, Any]) -> bool:
    return _is_number(pricing.get("prompt"), 0) and _is_number(pricing.get("completion"), 0)


def unit_price(item: dict[str, Any]) -> str | None:
    """What a model costs whose token prices of 0 say nothing, or None when its prices do say it.

    ``""`` means that the price is not known. Such a model is not free.
    """
    pricing = item.get("pricing")
    if not isinstance(pricing, dict) or pricing.get("video_per_second") or not _zero_per_token(pricing):
        return None
    if _is_number(pricing.get("discount_percent"), 100):
        return None
    endpoints, modalities = item.get("endpoints"), item.get("modalities")
    outputs = modalities.get("output") if isinstance(modalities, dict) else None
    by_token = isinstance(endpoints, list) and endpoints and all(str(e) in _TOKEN_ENDPOINTS for e in endpoints)
    if by_token and all(str(o) in _TOKEN_OUTPUTS for o in (outputs if isinstance(outputs, list) else ())):
        return None
    return UNIT_PRICES.get(str(item.get("id")), "")


def _format_price_hint(item: dict[str, Any]) -> str:
    pricing = item.get("pricing")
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
        return ""
    price = unit_price(item)
    if price is None:
        return "free" if _zero_per_token(pricing) else ""
    return price


def _humanize_model_id(model_id: str) -> str:
    return model_id.rsplit("/", 1)[-1]


def models_for_endpoint(
    endpoint: str,
    fallback: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return active key-accessible models supporting ``endpoint``, falling back cleanly."""
    catalog = _fetch_models_for_picker()
    if catalog is None:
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
        price = _format_price_hint(item)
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


def _is_credential_name(name: str) -> bool:
    try:
        from agent.file_safety import is_credential_name
    except ImportError:
        return False
    return bool(is_credential_name(name))


def sniff_image_mime(raw: bytes) -> str:
    """Return the image MIME type that ``raw`` starts with, or ``""`` when it is not an image."""
    for magic, mime in (
        (b"\x89PNG\r\n\x1a\n", "image/png"),
        (b"\xff\xd8\xff", "image/jpeg"),
        (b"GIF87a", "image/gif"),
        (b"GIF89a", "image/gif"),
        (b"II*\x00", "image/tiff"),
        (b"MM\x00*", "image/tiff"),
    ):
        if raw.startswith(magic):
            return mime
    if raw[:2] == b"BM" and raw[6:10] == b"\x00" * 4:
        return "image/bmp"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw[4:8] == b"ftyp":
        brand = raw[8:12]
        if brand in (b"avif", b"avis"):
            return "image/avif"
        if brand in (b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1"):
            return "image/heic"
    return ""


def _looks_like_text(raw: bytes) -> bool:
    """True for plain-text files (private keys, ``.env``, source), which no audio format is."""
    head = raw[:4096]
    if not head or b"\x00" in head:
        return False
    try:
        head.decode("utf-8")
    except UnicodeDecodeError as exc:
        # A multi-byte character cut by the 4096-byte window is still text.
        return len(raw) > len(head) and exc.start >= len(head) - 3
    return True


def load_audio_bytes(ref: str, *, max_bytes: int) -> tuple[bytes, str, str]:
    """Like :func:`load_media_bytes`, but refuse credential files and plain text.

    Audio comes in more containers than are worth listing, so this rejects what is
    clearly not audio instead of accepting only known signatures.
    """
    raw, fname, mime = load_media_bytes(ref, max_bytes=max_bytes)
    if _is_credential_name(fname) or _looks_like_text(raw):
        raise ValueError(f"Not an audio file, so it was not uploaded: {fname}")
    return raw, fname, mime


def load_image_bytes(
    ref: str,
    *,
    max_bytes: int = MAX_SINGLE_MEDIA_BYTES,
) -> tuple[bytes, str, str]:
    """Like :func:`load_media_bytes`, but refuse anything whose bytes are not an image."""
    raw, fname, _ = load_media_bytes(ref, max_bytes=max_bytes)
    mime = sniff_image_mime(raw)
    if not mime:
        label = "data URL" if ref.strip().lower().startswith("data:") else redact_url(ref.strip())
        raise ValueError(f"Not a supported image file, so it was not uploaded: {label}")
    return raw, fname, mime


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

    value = os.path.expanduser(value)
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


def load_image_data_url(
    ref: str,
    *,
    max_bytes: int = MAX_SINGLE_MEDIA_BYTES,
) -> tuple[str, int]:
    """Return ``(data_url, raw_byte_len)`` for an image reference."""
    raw, _, mime = load_image_bytes(ref, max_bytes=max_bytes)
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{encoded}", len(raw)


def redact_url(url: str) -> str:
    """Drop query strings and userinfo when showing remote URLs in logs/errors."""
    parsed = urlparse(url)
    if not parsed.scheme:
        return url
    host = parsed.netloc.rpartition("@")[2]
    return f"{parsed.scheme}://{host}{parsed.path}"
