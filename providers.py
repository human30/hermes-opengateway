"""OpenGateway media providers for Hermes Agent.

Registers four native provider implementations under ``name = "opengateway"``:
- TTS (``POST /v1/audio/speech``)
- STT (``POST /v1/audio/transcriptions``)
- Image generation & editing (``POST /v1/images/generations`` / ``edits``)
- Video generation (``POST /v1/videos`` → poll → ``/content``)
"""

from __future__ import annotations

import logging
import math
import os
import re
import time
from typing import Any, Iterator, Optional
from urllib.parse import quote, urljoin

import httpx

if __package__:
    from .client import (
        DEFAULT_TIMEOUT,
        TRANSIENT_STATUSES,
        UNIT_PRICES,
        allowlist_hint,
        auth_headers,
        extract_error_message,
        get_cached_models,
        get_secret_value,
        is_safe_remote_url,
        load_audio_bytes,
        load_image_bytes,
        load_section,
        load_top_config,
        model_list,
        models_for_endpoint,
        post_when_free,
        redact_url,
        resolve_endpoint,
        retry_delay_s,
    )
else:
    from client import (
        DEFAULT_TIMEOUT,
        TRANSIENT_STATUSES,
        UNIT_PRICES,
        allowlist_hint,
        auth_headers,
        extract_error_message,
        get_cached_models,
        get_secret_value,
        is_safe_remote_url,
        load_audio_bytes,
        load_image_bytes,
        load_section,
        load_top_config,
        model_list,
        models_for_endpoint,
        post_when_free,
        redact_url,
        resolve_endpoint,
        retry_delay_s,
    )

logger = logging.getLogger(__name__)

PROVIDER_NAME = "opengateway"
PROVIDER_DISPLAY = "OpenGateway"
SIGNUP_URL = "https://opengateway.ai/"

# --- Optional Hermes ABC imports (guard for version compatibility) ---
try:
    from agent.tts_provider import TTSProvider

    _HAS_TTS = True
except ImportError:
    TTSProvider = object  # type: ignore[assignment,misc]
    _HAS_TTS = False

try:
    from agent.transcription_provider import TranscriptionProvider

    _HAS_TRANSCRIPTION = True
except ImportError:
    TranscriptionProvider = object  # type: ignore[assignment,misc]
    _HAS_TRANSCRIPTION = False

try:
    from agent.image_gen_provider import (
        DEFAULT_ASPECT_RATIO as IMAGE_DEFAULT_ASPECT_RATIO,
        ImageGenProvider,
        error_response as image_error_response,
        normalize_reference_images,
        resolve_aspect_ratio,
        save_b64_image,
        save_url_image,
        success_response as image_success_response,
    )

    _HAS_IMAGE_GEN = True
except ImportError:
    ImageGenProvider = object  # type: ignore[assignment,misc]
    IMAGE_DEFAULT_ASPECT_RATIO = "landscape"
    _HAS_IMAGE_GEN = False

try:
    from agent.video_gen_provider import (
        VideoGenProvider,
        error_response as video_error_response,
        save_bytes_video,
        save_url_video,
        success_response as video_success_response,
    )

    _HAS_VIDEO_GEN = True
except ImportError:
    VideoGenProvider = object  # type: ignore[assignment,misc]
    _HAS_VIDEO_GEN = False


# --- Constants & Fallback Catalogs ---
DEFAULT_TTS_MODEL = "sionic-ai/qwen3-tts-1.7b"
DEFAULT_TTS_VOICE = "ryan"
DEFAULT_TTS_LANGUAGE = "Auto"
TTS_VOICES = (
    "aiden",
    "dylan",
    "eric",
    "ono_anna",
    "ryan",
    "serena",
    "sohee",
    "uncle_fu",
    "vivian",
)
TTS_FORMATS = {"mp3": "mp3", "wav": "wav", "ogg": "opus", "opus": "opus", "flac": "flac"}

DEFAULT_STT_MODEL = "sionic-ai/qwen3-asr-1.7b"

DEFAULT_IMAGE_MODEL = "sionic-ai/flux-3-image-klein"
_IMAGE_ASPECT_SIZES = {
    "landscape": "1536x1024",
    "square": "1024x1024",
    "portrait": "1024x1536",
}
_IMAGE_SIZE_RE = re.compile(r"^\d{2,5}x\d{2,5}$")
_MAX_IMAGE_REFS = 16
_IMAGE_OPTIONS = ("quality", "output_format", "background", "output_compression", "moderation")
_FALLBACK_IMAGE_MODELS: list[dict[str, Any]] = [
    {
        "id": "sionic-ai/flux-3-image-klein",
        "display": "flux-3-image-klein",
        "price": UNIT_PRICES["sionic-ai/flux-3-image-klein"],
    },
    {
        "id": "sionic-ai/sensenova-u1.6",
        "display": "sensenova-u1.6",
        "price": UNIT_PRICES["sionic-ai/sensenova-u1.6"],
    },
    {"id": "openai/gpt-image-2.6-flare", "display": "gpt-image-2.6-flare"},
    {"id": "openai/gpt-image-2.6-sunburst", "display": "gpt-image-2.6-sunburst"},
    {"id": "openai/gpt-image-2.5-flare", "display": "gpt-image-2.5-flare"},
    {"id": "openai/gpt-image-2.5-sunburst", "display": "gpt-image-2.5-sunburst"},
    {"id": "openai/gpt-image-2", "display": "gpt-image-2"},
    {"id": "google/gemini-3.1-flash-image", "display": "gemini-3.1-flash-image"},
    {"id": "google/gemini-3-pro-image", "display": "gemini-3-pro-image"},
    {"id": "google/gemini-2.5-flash-image", "display": "gemini-2.5-flash-image"},
    {"id": "minimax/MiniMax-H3-Image", "display": "MiniMax-H3-Image"},
]

DEFAULT_VIDEO_MODEL = "minimax/MiniMax-H3"
_FALLBACK_VIDEO_MODELS: list[dict[str, Any]] = [
    {
        "id": DEFAULT_VIDEO_MODEL,
        "display": "MiniMax H3",
        "price": "$0.038–$0.13/s",
        "modalities": ["text", "image"],
    }
]
_VIDEO_ASPECT_RATIOS = ("16:9", "9:16", "1:1", "4:3", "3:4", "21:9")
# MiniMax H3 renders and is priced at these three only.
_VIDEO_RESOLUTIONS = ("480p", "768p", "2K")
# Exact integer ratio dimensions matching OpenGateway's supported aspect ratios.
_VIDEO_SIZE_TABLE: dict[tuple[str, str], str] = {
    ("16:9", "480p"): "832x468",
    ("16:9", "768p"): "1344x756",
    ("16:9", "2K"): "2560x1440",
    ("9:16", "480p"): "468x832",
    ("9:16", "768p"): "756x1344",
    ("9:16", "2K"): "1440x2560",
    ("1:1", "480p"): "480x480",
    ("1:1", "768p"): "768x768",
    ("1:1", "2K"): "1440x1440",
    ("4:3", "480p"): "640x480",
    ("4:3", "768p"): "1024x768",
    ("4:3", "2K"): "1920x1440",
    ("3:4", "480p"): "480x640",
    ("3:4", "768p"): "768x1024",
    ("3:4", "2K"): "1440x1920",
    ("21:9", "480p"): "1120x480",
    ("21:9", "768p"): "1792x768",
    ("21:9", "2K"): "3360x1440",
}
_RESOLUTION_HEIGHT = {"480p": 480, "540p": 540, "720p": 720, "768p": 768, "1080p": 1080, "2K": 1440}
_VIDEO_TERMINAL_OK = frozenset({"completed", "succeeded"})
_VIDEO_TERMINAL_ERR = frozenset({"failed", "cancelled", "canceled", "expired"})
_VIDEO_POLL_INITIAL_S = 5.0
_VIDEO_POLL_MAX_S = 10.0
_VIDEO_POLL_DEADLINE_S = 600.0
_VIDEO_POLL_TIMEOUT = httpx.Timeout(30.0, connect=10.0)
_VIDEO_DOWNLOAD_ATTEMPTS = 4
_VIDEO_DOWNLOAD_BACKOFF_S = 2.0
_VIDEO_HTTP_TIMEOUT = httpx.Timeout(180.0, connect=15.0)
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


def _setup_schema(tag: str) -> dict[str, Any]:
    return {
        "name": PROVIDER_DISPLAY,
        "badge": "paid",
        "tag": tag,
        "env_vars": [
            {
                "key": "OPENGATEWAY_API_KEY",
                "prompt": "OpenGateway API key",
                "url": SIGNUP_URL,
            }
        ],
    }


def _resolve_video_resolution(value: Optional[str]) -> str:
    raw = str(value or "768p").strip()
    low = raw.lower()
    if low == "2k":
        return "2K"
    if low in _VIDEO_RESOLUTIONS:
        return low
    target = _RESOLUTION_HEIGHT.get(raw) or _RESOLUTION_HEIGHT.get(low)
    if target is None:
        return "768p"
    return min(_VIDEO_RESOLUTIONS, key=lambda r: abs(_RESOLUTION_HEIGHT[r] - target))


def _resolve_video_size(aspect_ratio: Optional[str], resolution: Optional[str]) -> tuple[str, str, str]:
    ar = str(aspect_ratio or "16:9").strip()
    if ar not in _VIDEO_ASPECT_RATIOS:
        ar = "16:9"
    res = _resolve_video_resolution(resolution)
    return ar, res, _VIDEO_SIZE_TABLE[(ar, res)]


# ---------------------------------------------------------------------------
# TTS Provider (drop-in replacement for opengateway-tts)
# ---------------------------------------------------------------------------
class OpenGatewayTTSProvider(TTSProvider):
    """OpenGateway TTS backend sending ``language`` instead of ``lang_code``."""

    streams_pcm = True
    stream_sample_rate = 24000
    voice_compatible = True

    @property
    def name(self) -> str:
        return PROVIDER_NAME

    @property
    def display_name(self) -> str:
        return PROVIDER_DISPLAY

    def is_available(self) -> bool:
        return bool(resolve_endpoint()[1])

    def get_setup_schema(self) -> dict[str, Any]:
        return _setup_schema("Qwen3 TTS 1.7B with explicit language selection; uses OPENGATEWAY_API_KEY")

    def list_voices(self) -> list[dict[str, Any]]:
        return [{"id": v, "display": v} for v in TTS_VOICES]

    def default_voice(self) -> Optional[str]:
        return DEFAULT_TTS_VOICE

    def list_models(self) -> list[dict[str, Any]]:
        return models_for_endpoint(
            "audio_speech",
            [{"id": DEFAULT_TTS_MODEL, "display": "Qwen3 TTS 1.7B", "price": UNIT_PRICES[DEFAULT_TTS_MODEL]}],
        )

    def default_model(self) -> Optional[str]:
        return DEFAULT_TTS_MODEL

    def _build_request(
        self,
        text: str,
        voice: Optional[str],
        model: Optional[str],
        speed: Optional[float],
        response_format: str,
    ) -> dict[str, Any]:
        base_url, key = resolve_endpoint()
        if not key:
            raise RuntimeError(
                "No OpenGateway key: run `hermes opengateway login` or set OPENGATEWAY_API_KEY"
            )
        cfg = load_section("tts")
        chosen_model = str(model or cfg.get("model") or DEFAULT_TTS_MODEL).strip()
        chosen_voice = str(voice or cfg.get("voice") or DEFAULT_TTS_VOICE).strip()
        chosen_lang = str(cfg.get("language") or DEFAULT_TTS_LANGUAGE).strip()
        body: dict[str, Any] = {
            "model": chosen_model,
            "voice": chosen_voice,
            "language": chosen_lang,
            "input": text,
            "response_format": response_format,
        }
        if speed is not None:
            try:
                spd = float(speed)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid TTS speed value: {speed!r}") from exc
            if not math.isfinite(spd) or spd <= 0:
                raise ValueError(f"TTS speed must be a finite positive number (got {speed!r})")
            if spd != 1.0:
                body["speed"] = spd
        return {
            "method": "POST",
            "url": f"{base_url}/audio/speech",
            "json": body,
            "headers": auth_headers(key),
            "timeout": DEFAULT_TIMEOUT,
        }

    @staticmethod
    def _check_response(response: httpx.Response, model: str) -> None:
        if response.status_code != 200:
            code, msg = extract_error_message(response)
            raise RuntimeError(
                f"OpenGateway TTS HTTP {response.status_code}: {allowlist_hint(model, code, msg)}"
            )

    def synthesize(
        self,
        text: str,
        output_path: str,
        *,
        voice: Optional[str] = None,
        model: Optional[str] = None,
        speed: Optional[float] = None,
        format: str = "mp3",
        **extra: Any,
    ) -> str:
        ext = output_path.rsplit(".", 1)[-1].lower() if "." in output_path else format.lower()
        fmt = TTS_FORMATS.get(ext, TTS_FORMATS.get(format.lower(), "mp3"))
        req = self._build_request(text, voice, model, speed, fmt)
        response = httpx.request(**req)
        self._check_response(response, str(req["json"]["model"]))
        if not response.content:
            raise RuntimeError("OpenGateway TTS returned no audio")
        parent = os.path.dirname(output_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(output_path, "wb") as fh:
            fh.write(response.content)
        return output_path

    def stream(
        self,
        text: str,
        *,
        voice: Optional[str] = None,
        model: Optional[str] = None,
        format: str = "pcm",
        speed: Optional[float] = None,
        **extra: Any,
    ) -> Iterator[bytes]:
        req = self._build_request(text, voice, model, speed, format)
        with httpx.stream(**req) as response:
            self._check_response(response, str(req["json"]["model"]))
            yield from response.iter_bytes()


# ---------------------------------------------------------------------------
# STT Provider (POST /v1/audio/transcriptions)
# ---------------------------------------------------------------------------
class OpenGatewayTranscriptionProvider(TranscriptionProvider):
    """OpenGateway speech-to-text provider using ``sionic-ai/qwen3-asr-1.7b``."""

    @property
    def name(self) -> str:
        return PROVIDER_NAME

    @property
    def display_name(self) -> str:
        return PROVIDER_DISPLAY

    def is_available(self) -> bool:
        return bool(resolve_endpoint()[1])

    def get_setup_schema(self) -> dict[str, Any]:
        return _setup_schema("Qwen3 ASR 1.7B speech-to-text; uses OPENGATEWAY_API_KEY")

    def list_models(self) -> list[dict[str, Any]]:
        return models_for_endpoint(
            "audio_transcriptions",
            [{"id": DEFAULT_STT_MODEL, "display": "Qwen3 ASR 1.7B", "price": UNIT_PRICES[DEFAULT_STT_MODEL]}],
        )

    def default_model(self) -> Optional[str]:
        return DEFAULT_STT_MODEL

    def transcribe(
        self,
        file_path: str,
        *,
        model: Optional[str] = None,
        language: Optional[str] = None,
        **extra: Any,
    ) -> dict[str, Any]:
        base_url, key = resolve_endpoint()
        if not key:
            return {
                "success": False,
                "transcript": "",
                "provider": PROVIDER_NAME,
                "error": "No OpenGateway key: run `hermes opengateway login` or set OPENGATEWAY_API_KEY",
            }
        try:
            cfg = load_section("stt")
            top_stt = load_top_config("stt")
            chosen_model = str(model or cfg.get("model") or DEFAULT_STT_MODEL).strip()
            chosen_lang = str(
                language if language is not None else (cfg.get("language") or top_stt.get("language") or "")
            ).strip()
            chosen_prompt = str(extra.get("prompt") or cfg.get("prompt") or "").strip()

            data: dict[str, str] = {"model": chosen_model}
            if chosen_lang:
                data["language"] = chosen_lang
            if chosen_prompt:
                data["prompt"] = chosen_prompt

            raw, fname, mime = load_audio_bytes(file_path, max_bytes=100 * 1024 * 1024)
            response = post_when_free(
                f"{base_url}/audio/transcriptions",
                headers=auth_headers(key),
                data=data,
                files={"file": (fname, raw, mime)},
                timeout=DEFAULT_TIMEOUT,
            )
            if response.status_code != 200:
                code, msg = extract_error_message(response)
                return {
                    "success": False,
                    "transcript": "",
                    "provider": PROVIDER_NAME,
                    "error": f"OpenGateway STT HTTP {response.status_code}: {allowlist_hint(chosen_model, code, msg)}",
                }
            payload = response.json()
            transcript = payload.get("text") if isinstance(payload, dict) else None
            # Silence is an empty text. Anything but a text is a failure, not silence.
            if not isinstance(transcript, str):
                return {
                    "success": False,
                    "transcript": "",
                    "provider": PROVIDER_NAME,
                    "error": "OpenGateway STT returned an unexpected response shape: no 'text' string",
                }
            return {
                "success": True,
                "transcript": transcript,
                "provider": PROVIDER_NAME,
            }
        except Exception as exc:
            return {
                "success": False,
                "transcript": "",
                "provider": PROVIDER_NAME,
                "error": f"OpenGateway STT failed: {exc}",
            }


# ---------------------------------------------------------------------------
# Image Generation & Editing Provider
# ---------------------------------------------------------------------------
class OpenGatewayImageGenProvider(ImageGenProvider):
    """OpenGateway image generation and editing across all active gateway models."""

    @property
    def name(self) -> str:
        return PROVIDER_NAME

    @property
    def display_name(self) -> str:
        return PROVIDER_DISPLAY

    def is_available(self) -> bool:
        return bool(resolve_endpoint()[1])

    def get_setup_schema(self) -> dict[str, Any]:
        return _setup_schema(
            "Flux, SenseNova, GPT Image, Gemini Image, MiniMax Image (generation & editing); uses OPENGATEWAY_API_KEY"
        )

    def capabilities(self) -> dict[str, Any]:
        return {"modalities": ["text", "image"], "max_reference_images": _MAX_IMAGE_REFS}

    def list_models(self) -> list[dict[str, Any]]:
        return models_for_endpoint("images_generations", _FALLBACK_IMAGE_MODELS)

    def default_model(self) -> Optional[str]:
        """The configured model, for a call that names none.

        ``image_gen.model`` is where Hermes stores the model picked in ``hermes tools``, so it
        wins over ``image_gen.opengateway.model``.
        """
        env_model = get_secret_value("OPENGATEWAY_IMAGE_MODEL")
        if env_model:
            return env_model
        top_model = str(load_top_config("image_gen").get("model") or "").strip()
        if top_model:
            return top_model
        cfg_model = str(load_section("image_gen").get("model") or "").strip()
        if cfg_model:
            return cfg_model
        # Never block on cold network I/O during default_model() resolution.
        cached = get_cached_models(scope="key")
        if cached:
            active_img = [
                str(item["id"])
                for item in cached
                if str(item.get("status") or "").lower() == "active"
                and "images_generations" in (item.get("endpoints") or [])
            ]
            if DEFAULT_IMAGE_MODEL in active_img:
                return DEFAULT_IMAGE_MODEL
            if active_img:
                return active_img[0]
        return DEFAULT_IMAGE_MODEL

    def _resolve_model(self, requested: Optional[str]) -> str:
        """The model the call names, before any configured default."""
        explicit = str(requested or "").strip()
        if explicit:
            return explicit
        return self.default_model() or DEFAULT_IMAGE_MODEL

    def generate(
        self,
        prompt: str,
        aspect_ratio: str = IMAGE_DEFAULT_ASPECT_RATIO,
        *,
        image_url: Optional[str] = None,
        reference_image_urls: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        aspect = resolve_aspect_ratio(aspect_ratio)
        clean_prompt = (prompt or "").strip()
        model = self._resolve_model(kwargs.get("model"))
        if not clean_prompt:
            return image_error_response(
                error="prompt must not be blank",
                error_type="invalid_request",
                provider=PROVIDER_NAME,
                model=model,
                prompt=clean_prompt,
                aspect_ratio=aspect,
            )

        base_url, key = resolve_endpoint()
        if not key:
            return image_error_response(
                error="No OpenGateway key: run `hermes opengateway login` or set OPENGATEWAY_API_KEY",
                error_type="missing_api_key",
                provider=PROVIDER_NAME,
                model=model,
                prompt=clean_prompt,
                aspect_ratio=aspect,
            )

        raw_size = str(kwargs.get("size") or "").strip()
        size = raw_size if _IMAGE_SIZE_RE.match(raw_size) else _IMAGE_ASPECT_SIZES.get(aspect, "1536x1024")
        cfg = load_section("image_gen")
        options: dict[str, Any] = {}
        for name in _IMAGE_OPTIONS:
            value = cfg.get(name) if kwargs.get(name) in (None, "") else kwargs[name]
            value = value.strip() if isinstance(value, str) else value
            if value not in (None, ""):
                options[name] = value

        sources: list[str] = []
        if isinstance(image_url, str) and image_url.strip():
            sources.append(image_url.strip())
        extra_refs = normalize_reference_images(reference_image_urls)
        if extra_refs:
            sources.extend(extra_refs)
        sources = sources[:_MAX_IMAGE_REFS]
        modality = "image" if sources else "text"

        try:
            if sources:
                data: dict[str, str] = {"model": model, "prompt": clean_prompt, "size": size}
                # The edits endpoint has no moderation setting.
                data.update({k: str(v) for k, v in options.items() if k != "moderation"})
                files: list[tuple[str, tuple[str, bytes, str]]] = []
                for ref in sources:
                    raw, fname, mime = load_image_bytes(ref)
                    files.append(("image", (fname, raw, mime)))
                response = post_when_free(
                    f"{base_url}/images/edits",
                    headers=auth_headers(key),
                    data=data,
                    files=files,
                    timeout=DEFAULT_TIMEOUT,
                )
            else:
                body: dict[str, Any] = {"model": model, "prompt": clean_prompt, "size": size, **options}
                fallbacks = model_list(cfg.get("fallbacks"), exclude=model)
                if fallbacks:
                    body["extra"] = {"fallbacks": fallbacks}
                response = post_when_free(
                    f"{base_url}/images/generations",
                    headers=auth_headers(key),
                    json=body,
                    timeout=DEFAULT_TIMEOUT,
                )

            if response.status_code != 200:
                code, msg = extract_error_message(response)
                return image_error_response(
                    error=f"OpenGateway image HTTP {response.status_code}: {allowlist_hint(model, code, msg)}",
                    error_type=code or f"http_{response.status_code}",
                    provider=PROVIDER_NAME,
                    model=model,
                    prompt=clean_prompt,
                    aspect_ratio=aspect,
                )

            payload = response.json()
            items = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(items, list) or not items or not isinstance(items[0], dict):
                return image_error_response(
                    error="OpenGateway image response contained no image data",
                    error_type="empty_response",
                    provider=PROVIDER_NAME,
                    model=model,
                    prompt=clean_prompt,
                    aspect_ratio=aspect,
                )

            first = items[0]
            out_ext = str(payload.get("output_format") or options.get("output_format") or "png").strip().lower() or "png"
            if first.get("b64_json"):
                saved_path = save_b64_image(str(first["b64_json"]), prefix="opengateway", extension=out_ext)
            elif first.get("url"):
                saved_path = save_url_image(str(first["url"]), prefix="opengateway")
            else:
                return image_error_response(
                    error="OpenGateway image response lacked both b64_json and url",
                    error_type="empty_response",
                    provider=PROVIDER_NAME,
                    model=model,
                    prompt=clean_prompt,
                    aspect_ratio=aspect,
                )

            extra_meta: dict[str, Any] = {"size": str(payload.get("size") or size)}
            if first.get("revised_prompt"):
                extra_meta["revised_prompt"] = str(first["revised_prompt"])
            if isinstance(payload.get("usage"), dict):
                extra_meta["usage"] = payload["usage"]
            return image_success_response(
                image=str(saved_path),
                model=model,
                prompt=clean_prompt,
                aspect_ratio=aspect,
                provider=PROVIDER_NAME,
                modality=modality,
                extra=extra_meta,
            )
        except Exception as exc:
            return image_error_response(
                error=f"OpenGateway image generation failed: {exc}",
                error_type="provider_error",
                provider=PROVIDER_NAME,
                model=model,
                prompt=clean_prompt,
                aspect_ratio=aspect,
            )


# ---------------------------------------------------------------------------
# Video Generation Provider (POST /v1/videos → poll → /content)
# ---------------------------------------------------------------------------
class VideoJobError(RuntimeError):
    """A video job that OpenGateway accepted but that produced no local file.

    ``recoverable`` means the video may exist or still be rendering, so submitting
    the prompt again could pay for it twice.
    """

    def __init__(self, message: str, error_type: str, job_id: str, *, recoverable: bool = True):
        if recoverable and job_id:
            message = (
                f"{message}. The job was accepted and may be billed, so do not submit it again; "
                f"fetch the video later with `hermes opengateway video {job_id}`."
            )
        super().__init__(message)
        self.error_type = error_type
        self.job_id = job_id


def _job_status(job: dict[str, Any]) -> str:
    return str(job.get("status") or "").strip().lower()


class OpenGatewayVideoGenProvider(VideoGenProvider):
    """OpenGateway asynchronous video generation provider (``minimax/MiniMax-H3``)."""

    _poll_initial_s = _VIDEO_POLL_INITIAL_S
    _poll_max_s = _VIDEO_POLL_MAX_S
    _poll_deadline_s = _VIDEO_POLL_DEADLINE_S
    _download_backoff_s = _VIDEO_DOWNLOAD_BACKOFF_S

    @property
    def name(self) -> str:
        return PROVIDER_NAME

    @property
    def display_name(self) -> str:
        return PROVIDER_DISPLAY

    def is_available(self) -> bool:
        return bool(resolve_endpoint()[1])

    def get_setup_schema(self) -> dict[str, Any]:
        return _setup_schema("MiniMax H3 text/image-to-video (4–15s); uses OPENGATEWAY_API_KEY")

    def capabilities(self) -> dict[str, Any]:
        return {
            "modalities": ["text", "image"],
            "aspect_ratios": list(_VIDEO_ASPECT_RATIOS),
            "resolutions": list(_VIDEO_RESOLUTIONS),
            "min_duration": 4,
            "max_duration": 15,
            "supports_audio": False,
            "supports_negative_prompt": False,
            "supports_seed": False,
            "supports_upscale": False,
            "accepts_local_image_paths": True,
        }

    def list_models(self) -> list[dict[str, Any]]:
        return models_for_endpoint("videos", _FALLBACK_VIDEO_MODELS)

    def default_model(self) -> Optional[str]:
        env_model = get_secret_value("OPENGATEWAY_VIDEO_MODEL")
        if env_model:
            return env_model
        cfg = load_section("video_gen")
        cfg_model = str(cfg.get("model") or "").strip()
        if cfg_model:
            return cfg_model
        return DEFAULT_VIDEO_MODEL

    def generate(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        image_url: Optional[str] = None,
        reference_image_urls: Optional[list[str]] = None,
        duration: Optional[int] = None,
        aspect_ratio: str = "16:9",
        resolution: str = "768p",
        negative_prompt: Optional[str] = None,
        audio: Optional[bool] = None,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        clean_prompt = (prompt or "").strip()
        chosen_model = str(model or self.default_model() or DEFAULT_VIDEO_MODEL).strip()
        ar, res, size = _resolve_video_size(aspect_ratio, resolution)
        if not clean_prompt:
            return video_error_response(
                error="prompt must be a non-empty string",
                error_type="invalid_request",
                provider=PROVIDER_NAME,
                model=chosen_model,
                prompt=clean_prompt,
                aspect_ratio=ar,
            )

        base_url, key = resolve_endpoint()
        if not key:
            return video_error_response(
                error="No OpenGateway key: run `hermes opengateway login` or set OPENGATEWAY_API_KEY",
                error_type="missing_api_key",
                provider=PROVIDER_NAME,
                model=chosen_model,
                prompt=clean_prompt,
                aspect_ratio=ar,
            )

        try:
            seconds = max(4, min(15, int(duration if duration is not None else 6)))
        except (TypeError, ValueError):
            seconds = 6

        ref_image = (image_url or "").strip()
        if not ref_image and reference_image_urls:
            for item in reference_image_urls:
                if isinstance(item, str) and item.strip():
                    ref_image = item.strip()
                    break
        modality = "image" if ref_image else "text"

        try:
            headers = auth_headers(key)
            if ref_image:
                raw_img, fname, mime = load_image_bytes(ref_image)
                submit_resp = self._submit(
                    f"{base_url}/videos",
                    headers=headers,
                    data={
                        "model": chosen_model,
                        "prompt": clean_prompt,
                        "seconds": str(seconds),
                        "size": size,
                    },
                    files={"input_reference": (fname, raw_img, mime)},
                )
            else:
                submit_resp = self._submit(
                    f"{base_url}/videos",
                    headers=headers,
                    json={
                        "model": chosen_model,
                        "prompt": clean_prompt,
                        "seconds": seconds,
                        "size": size,
                    },
                )

            if submit_resp.status_code not in (200, 201, 202):
                code, msg = extract_error_message(submit_resp)
                err_type = (
                    "model_access_denied"
                    if code == "model_access_denied"
                    else (code or f"http_{submit_resp.status_code}")
                )
                return video_error_response(
                    error=f"OpenGateway video HTTP {submit_resp.status_code}: {allowlist_hint(chosen_model, code, msg)}",
                    error_type=err_type,
                    provider=PROVIDER_NAME,
                    model=chosen_model,
                    prompt=clean_prompt,
                    aspect_ratio=ar,
                )

            job = submit_resp.json()
            if not isinstance(job, dict):
                raise RuntimeError("OpenGateway /videos returned non-object JSON")
            video_id = str(job.get("id") or "").strip()
            if not video_id and not (job.get("url") or job.get("video_url")):
                raise RuntimeError("OpenGateway /videos response did not include a job id")
            if video_id:
                job = self._wait_for_job(base_url, headers, job, video_id)
            saved_path = self._save_job_video(base_url, headers, job, video_id)

            extra_meta: dict[str, Any] = {"id": video_id, "resolution": res, "size": size}
            asked = str(resolution or "").strip()
            if asked and asked.lower() != res.lower():
                extra_meta["requested_resolution"] = asked
            return video_success_response(
                video=str(saved_path),
                model=chosen_model,
                prompt=clean_prompt,
                modality=modality,
                aspect_ratio=ar,
                duration=seconds,
                provider=PROVIDER_NAME,
                extra=extra_meta,
            )
        except VideoJobError as exc:
            failed = video_error_response(
                error=str(exc),
                error_type=exc.error_type,
                provider=PROVIDER_NAME,
                model=chosen_model,
                prompt=clean_prompt,
                aspect_ratio=ar,
            )
            if exc.job_id:
                failed["job_id"] = exc.job_id
            return failed
        except Exception as exc:
            return video_error_response(
                error=f"OpenGateway video generation failed: {exc}",
                error_type="provider_error",
                provider=PROVIDER_NAME,
                model=chosen_model,
                prompt=clean_prompt,
                aspect_ratio=ar,
            )

    @staticmethod
    def _submit(url: str, **request: Any) -> httpx.Response:
        """POST a new job once; it is never retried, because each accepted POST is a paid video."""
        try:
            return httpx.post(url, timeout=_VIDEO_HTTP_TIMEOUT, **request)
        except (httpx.ReadError, httpx.ReadTimeout, httpx.WriteError, httpx.RemoteProtocolError) as exc:
            raise VideoJobError(
                f"OpenGateway did not answer the video request ({type(exc).__name__}). The job may have "
                "been accepted, so check https://opengateway.ai before submitting it again.",
                "submit_unconfirmed",
                "",
            ) from exc

    def fetch_job(self, job_id: str) -> str:
        """Wait for an already submitted job and return the local path of its video."""
        video_id = str(job_id or "").strip()
        if not video_id:
            raise ValueError("job id must not be blank")
        base_url, key = resolve_endpoint()
        if not key:
            raise RuntimeError(
                "No OpenGateway key: run `hermes opengateway login` or set OPENGATEWAY_API_KEY"
            )
        headers = auth_headers(key)
        job = self._wait_for_job(base_url, headers, {}, video_id, poll_now=True)
        return self._save_job_video(base_url, headers, job, video_id)

    def _wait_for_job(
        self,
        base_url: str,
        headers: dict[str, str],
        job: dict[str, Any],
        video_id: str,
        *,
        poll_now: bool = False,
    ) -> dict[str, Any]:
        """Poll until the job finishes, riding out transient errors until the deadline."""
        deadline = time.monotonic() + self._poll_deadline_s
        interval = self._poll_initial_s
        delay = 0.0 if poll_now else interval
        trouble = ""
        while True:
            status = _job_status(job)
            if status in _VIDEO_TERMINAL_OK:
                return job
            if status in _VIDEO_TERMINAL_ERR:
                err_obj = job.get("error")
                detail = err_obj.get("message") if isinstance(err_obj, dict) else None
                raise VideoJobError(
                    f"OpenGateway video job '{video_id}' {status}: {detail or err_obj or status}",
                    status,
                    video_id,
                    recoverable=False,
                )
            if time.monotonic() >= deadline:
                raise VideoJobError(
                    f"OpenGateway video job '{video_id}' did not finish within "
                    f"{int(self._poll_deadline_s)}s (last status: {status or 'unknown'}"
                    f"{f', last problem: {trouble}' if trouble else ''})",
                    "timeout",
                    video_id,
                )
            time.sleep(delay)
            interval = min(self._poll_max_s, interval * 1.25)
            delay = interval
            try:
                response = httpx.get(
                    f"{base_url}/videos/{quote(video_id, safe='')}",
                    headers=headers,
                    timeout=_VIDEO_POLL_TIMEOUT,
                )
                payload = response.json() if response.status_code == 200 else None
            except (httpx.TransportError, ValueError) as exc:
                trouble = type(exc).__name__
                continue
            if response.status_code == 200:
                if isinstance(payload, dict):
                    job, trouble = payload, ""
                continue
            code, msg = extract_error_message(response)
            if response.status_code in TRANSIENT_STATUSES:
                trouble = f"HTTP {response.status_code}"
                delay = retry_delay_s(response, interval)
                continue
            raise VideoJobError(
                f"OpenGateway video job '{video_id}' status check failed "
                f"(HTTP {response.status_code}: {msg.rstrip('.')})",
                code or f"http_{response.status_code}",
                video_id,
            )

    def _save_job_video(
        self, base_url: str, headers: dict[str, str], job: dict[str, Any], video_id: str
    ) -> str:
        """Download a finished job's video into Hermes' cache, retrying transient failures."""
        trouble = "no content was downloadable"
        for attempt in range(_VIDEO_DOWNLOAD_ATTEMPTS):
            response = None
            try:
                response, saved = self._download_once(base_url, headers, job, video_id)
                if saved is not None:
                    return str(saved)
            except (httpx.HTTPError, OSError) as exc:
                trouble = f"download failed: {type(exc).__name__}"
            except ValueError as exc:
                trouble = f"download failed: {exc}"
                break
            else:
                if response is not None and response.status_code != 200:
                    trouble = f"download failed: HTTP {response.status_code}"
                if response is None or response.status_code not in TRANSIENT_STATUSES:
                    break
            if attempt < _VIDEO_DOWNLOAD_ATTEMPTS - 1:
                time.sleep(retry_delay_s(response, self._download_backoff_s * 2**attempt))
        raise VideoJobError(
            f"OpenGateway video job '{video_id}' completed but {trouble}", "download_failed", video_id
        )

    def _download_once(
        self, base_url: str, headers: dict[str, str], job: dict[str, Any], video_id: str
    ) -> tuple[Optional[httpx.Response], Any]:
        """Try ``/content``, then a URL in the job. Returns ``(content response, saved path or None)``."""
        response = None
        if video_id:
            content_url = f"{base_url}/videos/{quote(video_id, safe='')}/content"
            # follow_redirects=False so Bearer auth is never forwarded to a redirected
            # third-party object-storage URL.
            response = httpx.get(
                content_url, headers=headers, follow_redirects=False, timeout=_VIDEO_HTTP_TIMEOUT
            )
            if response.status_code in _REDIRECT_STATUSES:
                location = str(response.headers.get("location") or "").strip()
                if not location:
                    raise VideoJobError(
                        f"OpenGateway video content redirect missing Location for '{video_id}'",
                        "empty_response",
                        video_id,
                    )
                return response, self._save_remote(urljoin(content_url, location), video_id)
            if response.status_code == 200 and response.content:
                return response, save_bytes_video(
                    response.content, prefix="opengateway", extension="mp4"
                )
        direct_url = str(job.get("url") or job.get("video_url") or "").strip()
        if direct_url:
            return response, self._save_remote(direct_url, video_id)
        return response, None

    @staticmethod
    def _save_remote(url: str, video_id: str) -> Any:
        if not is_safe_remote_url(url):
            raise VideoJobError(
                f"OpenGateway video URL failed SSRF safety check: {redact_url(url)}",
                "unsafe_url",
                video_id,
            )
        return save_url_video(url, prefix="opengateway")
