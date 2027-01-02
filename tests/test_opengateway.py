"""Unit tests for the unified OpenGateway Hermes plugin (no network required)."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import pytest

PLUGIN_DIR = Path(__file__).resolve().parent.parent


def _load_plugin_modules(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    with_hermes_stubs: bool = True,
):
    """Load client, providers, tools, cli, and __init__ freshly with optional Hermes stubs."""
    for mod_name in list(sys.modules):
        if mod_name in ("og_pkg", "client", "providers", "tools", "web_search", "cli") or mod_name.startswith(
            "og_pkg."
        ):
            sys.modules.pop(mod_name, None)

    if with_hermes_stubs:
        saved_dir = tmp_path / "saved"
        saved_dir.mkdir(exist_ok=True)
        counter = {"n": 0}

        def _save_bytes(raw: bytes, prefix: str = "media", extension: str = "bin") -> Path:
            counter["n"] += 1
            path = saved_dir / f"{prefix}_{counter['n']}.{extension}"
            path.write_bytes(raw)
            return path

        agent_mod = types.ModuleType("agent")
        secret_mod = types.ModuleType("agent.secret_scope")
        secret_mod.get_secret = lambda name: os.environ.get(name)

        file_safety_mod = types.ModuleType("agent.file_safety")
        file_safety_mod.raise_if_read_blocked = lambda path: None
        file_safety_mod.get_write_denied_error = lambda path, verb="write": None
        file_safety_mod.is_write_denied = lambda path: False

        tts_mod = types.ModuleType("agent.tts_provider")

        class TTSProvider:
            streams_pcm = False
            stream_sample_rate = None

        tts_mod.TTSProvider = TTSProvider

        stt_mod = types.ModuleType("agent.transcription_provider")

        class TranscriptionProvider:
            pass

        stt_mod.TranscriptionProvider = TranscriptionProvider

        img_mod = types.ModuleType("agent.image_gen_provider")

        class ImageGenProvider:
            pass

        img_mod.ImageGenProvider = ImageGenProvider
        img_mod.DEFAULT_ASPECT_RATIO = "landscape"
        img_mod.resolve_aspect_ratio = (
            lambda v: v if v in ("landscape", "square", "portrait") else "landscape"
        )
        img_mod.normalize_reference_images = lambda v: (
            [v.strip()]
            if isinstance(v, str) and v.strip()
            else (
                [str(x).strip() for x in v if str(x).strip()]
                if isinstance(v, list)
                else None
            )
        )
        img_mod.save_b64_image = lambda b64, prefix="image", extension="png": _save_bytes(
            base64.b64decode(b64), prefix=prefix, extension=extension
        )
        img_mod.save_url_image = lambda url, prefix="image", timeout=60.0, max_bytes=26214400: (
            _save_bytes(b"URL_IMG", prefix=prefix, extension="png")
        )
        img_mod.success_response = lambda **kw: {"success": True, **kw}
        img_mod.error_response = lambda **kw: {"success": False, **kw}

        vid_mod = types.ModuleType("agent.video_gen_provider")

        class VideoGenProvider:
            pass

        vid_mod.VideoGenProvider = VideoGenProvider
        vid_mod.save_bytes_video = lambda raw, prefix="video", extension="mp4": _save_bytes(
            raw, prefix=prefix, extension=extension
        )
        vid_mod.save_url_video = lambda url, prefix="video", timeout=180.0, max_bytes=209715200: (
            _save_bytes(f"URL_VID:{url}".encode("utf-8"), prefix=prefix, extension="mp4")
        )
        vid_mod.success_response = lambda **kw: {"success": True, **kw}
        vid_mod.error_response = lambda **kw: {"success": False, **kw}

        web_mod = types.ModuleType("agent.web_search_provider")

        class WebSearchProvider:
            pass

        web_mod.WebSearchProvider = WebSearchProvider

        for name, mod in (
            ("agent", agent_mod),
            ("agent.secret_scope", secret_mod),
            ("agent.file_safety", file_safety_mod),
            ("agent.tts_provider", tts_mod),
            ("agent.transcription_provider", stt_mod),
            ("agent.image_gen_provider", img_mod),
            ("agent.video_gen_provider", vid_mod),
            ("agent.web_search_provider", web_mod),
        ):
            monkeypatch.setitem(sys.modules, name, mod)

    pkg = types.ModuleType("og_pkg")
    pkg.__path__ = [str(PLUGIN_DIR)]
    pkg.__package__ = "og_pkg"
    sys.modules["og_pkg"] = pkg

    loaded = {}
    for sub in ("client", "providers", "tools", "web_search", "cli", "__init__"):
        fq = "og_pkg" if sub == "__init__" else f"og_pkg.{sub}"
        spec = importlib.util.spec_from_file_location(fq, PLUGIN_DIR / f"{sub}.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = "og_pkg"
        sys.modules[fq] = mod
        spec.loader.exec_module(mod)
        loaded[sub] = mod
    loaded["client"].clear_catalog_cache()
    return loaded


def _load_llm_provider(monkeypatch: pytest.MonkeyPatch):
    """Load llm_provider/__init__.py with lightweight Hermes providers stubs."""
    registered = []
    providers_mod = types.ModuleType("providers")
    providers_mod.register_provider = lambda p: registered.append(p)

    base_mod = types.ModuleType("providers.base")

    class LazyHeaders(dict):
        def items(self):
            return [(k, v() if callable(v) else v) for k, v in super().items()]

    class ProviderProfile:
        def __init__(self, **kw):
            self.supports_model_listing = True
            self.default_headers = {}
            self.base_url = ""
            for k, v in kw.items():
                setattr(self, k, v)

    base_mod.LazyHeaders = LazyHeaders
    base_mod.ProviderProfile = ProviderProfile

    monkeypatch.setitem(sys.modules, "providers", providers_mod)
    monkeypatch.setitem(sys.modules, "providers.base", base_mod)
    sys.modules.pop("og_llm_provider", None)

    spec = importlib.util.spec_from_file_location(
        "og_llm_provider", PLUGIN_DIR / "llm_provider" / "__init__.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["og_llm_provider"] = mod
    spec.loader.exec_module(mod)
    return mod, registered


class _FakeResponse:
    def __init__(
        self,
        status_code: int = 200,
        *,
        json_data: Any = None,
        content: bytes = b"",
        headers: dict[str, str] | None = None,
    ):
        self.status_code = status_code
        self._json_data = json_data
        self.content = (
            content
            if content
            else (json.dumps(json_data).encode("utf-8") if json_data is not None else b"")
        )
        self.headers = headers or {}
        self.text = self.content.decode("utf-8", errors="replace")

    def read(self) -> bytes:
        return self.content

    def json(self) -> Any:
        if self._json_data is not None:
            return self._json_data
        return json.loads(self.text)

    def iter_bytes(self):
        if self.content:
            yield self.content

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeContext:
    def __init__(self):
        self.tts = []
        self.stt = []
        self.image_gen = []
        self.video_gen = []
        self.web_search = []
        self.tools = {}
        self.cli_commands = {}
        self.commands = {}
        self.hooks = {}
        self.unload = []

    def register_hook(self, name, callback):
        self.hooks.setdefault(name, []).append(callback)

    def on_unload(self, callback):
        self.unload.append(callback)

    def register_tts_provider(self, p):
        self.tts.append(p)

    def register_transcription_provider(self, p):
        self.stt.append(p)

    def register_image_gen_provider(self, p):
        self.image_gen.append(p)

    def register_video_gen_provider(self, p):
        self.video_gen.append(p)

    def register_web_search_provider(self, p):
        self.web_search.append(p)

    def register_tool(self, *, name, toolset, schema, handler, check_fn, requires_env, is_async):
        self.tools[name] = {
            "toolset": toolset,
            "schema": schema,
            "handler": handler,
            "check_fn": check_fn,
            "requires_env": requires_env,
            "is_async": is_async,
        }

    def register_cli_command(self, name, help, setup_fn, handler_fn=None, description=""):
        self.cli_commands[name] = {
            "help": help,
            "setup_fn": setup_fn,
            "handler_fn": handler_fn,
            "description": description,
        }

    def register_command(self, name, handler, description="", args_hint="", **kw):
        self.commands[name] = {"handler": handler, "description": description, "args_hint": args_hint}


def test_register_probe_safe_no_io(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    def _boom(*args, **kwargs):
        raise AssertionError("network I/O must not happen on import or register()")

    monkeypatch.setattr(httpx, "get", _boom)
    monkeypatch.setattr(httpx, "post", _boom)
    monkeypatch.setattr(httpx, "request", _boom)
    monkeypatch.setattr(httpx, "stream", _boom)

    mods = _load_plugin_modules(monkeypatch, tmp_path, with_hermes_stubs=True)
    ctx = _FakeContext()
    mods["__init__"].register(ctx)

    assert len(ctx.tts) == 1 and ctx.tts[0].name == "opengateway"
    assert len(ctx.stt) == 1 and ctx.stt[0].name == "opengateway"
    assert len(ctx.image_gen) == 1 and ctx.image_gen[0].name == "opengateway"
    assert len(ctx.video_gen) == 1 and ctx.video_gen[0].name == "opengateway"
    assert len(ctx.web_search) == 1 and ctx.web_search[0].name == "opengateway"
    for p in (ctx.tts[0], ctx.stt[0], ctx.image_gen[0], ctx.video_gen[0], ctx.web_search[0]):
        schema = p.get_setup_schema()
        assert schema["env_vars"][0]["key"] == "OPENGATEWAY_API_KEY"
    assert set(ctx.tools.keys()) == {
        "opengateway_decide",
        "opengateway_embed",
        "opengateway_credits",
        "opengateway_models",
        "opengateway_generation_cost",
    }
    assert "opengateway" in ctx.cli_commands
    assert "opengateway" in ctx.commands
    for tool in ctx.tools.values():
        assert tool["toolset"] == "opengateway"
        assert tool["requires_env"] == []
        assert tool["is_async"] is False


def _fake_warmer(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """A Hermes module that the prompt-cache tuning wraps."""
    warmer = types.ModuleType("agent.prompt_cache_lifecycle.warmer")
    warmer.learned_window = lambda agent, *args: ("window", None)
    monkeypatch.setitem(sys.modules, warmer.__name__, warmer)
    return warmer


def test_the_hook_tunes_the_cache_and_unloading_removes_it(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    ctx = _FakeContext()
    mods["__init__"].register(ctx)
    assert list(ctx.hooks) == ["pre_llm_call"]
    assert len(ctx.hooks["pre_llm_call"]) == len(ctx.unload) == 1

    # Hermes loads the module after the plugin, so the first turn has to wrap it.
    warmer = _fake_warmer(monkeypatch)
    original = warmer.learned_window
    try:
        ctx.hooks["pre_llm_call"][0](session_id="s", model="a/b")
        wrapped = warmer.learned_window
        assert wrapped is not original
        assert wrapped(types.SimpleNamespace(provider="other", base_url="", model="a/b")) == ("window", None)
        ctx.hooks["pre_llm_call"][0]()
        assert warmer.learned_window is wrapped
    finally:
        ctx.unload[0]()
    assert warmer.learned_window is original


@pytest.mark.parametrize("missing", ["register_hook", "on_unload"])
def test_without_hooks_the_rest_registers_and_hermes_stays_untouched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, missing: str
):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    warmer = _fake_warmer(monkeypatch)
    original = warmer.learned_window
    ctx = _FakeContext()
    setattr(ctx, missing, None)
    mods["__init__"].register(ctx)
    assert warmer.learned_window is original
    assert ctx.hooks == {} and ctx.unload == []
    assert len(ctx.tools) == 5 and "opengateway" in ctx.cli_commands and "opengateway" in ctx.commands


def test_endpoint_resolution_priority_and_base_normalization(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    c = mods["client"]

    # Ensure no private runtime_provider import exists in client.py
    assert "runtime_provider" not in (PLUGIN_DIR / "client.py").read_text(encoding="utf-8")

    monkeypatch.setenv("OPENGATEWAY_API_KEY", "env-key")
    monkeypatch.setenv("OPENGATEWAY_BASE_URL", "https://apis.opengateway.ai")
    base, key, src = c.resolve_endpoint_with_source()
    assert base == "https://apis.opengateway.ai/v1"
    assert key == "env-key"
    assert src == "OPENGATEWAY_API_KEY"

    # Plugin config_schema base_url overrides OPENGATEWAY_BASE_URL
    monkeypatch.setattr(
        c,
        "_load_config",
        lambda: {"plugins": {"entries": {"opengateway": {"settings": {"base_url": "https://cfg.example.com"}}}}},
    )
    assert c.resolve_endpoint()[0] == "https://cfg.example.com/v1"

    # providers.opengateway key_env and base_url override plugin settings & OPENGATEWAY_API_KEY
    monkeypatch.setenv("CUSTOM_OG_KEY", "custom-env-key")
    monkeypatch.setattr(
        c,
        "_load_config",
        lambda: {
            "providers": {
                "OpenGateway": {
                    "base_url": "https://gw.example.com/",
                    "key_env": "CUSTOM_OG_KEY",
                }
            }
        },
    )
    base, key, src = c.resolve_endpoint_with_source()
    assert base == "https://gw.example.com/v1"
    assert key == "custom-env-key"
    assert src == "CUSTOM_OG_KEY"

    # Explicit api_key beats key_env
    monkeypatch.setattr(
        c,
        "_load_config",
        lambda: {
            "custom_providers": [
                {
                    "name": "opengateway",
                    "api": "https://gw2.example.com/v1/",
                    "api_key_env": "CUSTOM_OG_KEY",
                    "apiKey": "direct-key",
                }
            ]
        },
    )
    base, key, src = c.resolve_endpoint_with_source()
    assert base == "https://gw2.example.com/v1"
    assert key == "direct-key"
    assert src == "providers.opengateway.api_key"
    assert c.redact_url("https://user:pass@example.com/v/file.mp4?token=secret") == "https://example.com/v/file.mp4"


def test_catalog_cache_isolated_per_key_and_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    c = mods["client"]
    calls = []

    def _fake_get(url, headers=None, timeout=None):
        calls.append(headers.get("Authorization") if headers else None)
        if headers and headers.get("Authorization") == "Bearer key-a":
            return _FakeResponse(
                200,
                json_data={"data": [{"id": "m/a", "status": "active", "endpoints": ["audio_speech"]}]},
            )
        return _FakeResponse(
            200,
            json_data={"data": [{"id": "m/b", "status": "active", "endpoints": ["audio_speech"]}]},
        )

    monkeypatch.setattr(httpx, "get", _fake_get)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "key-a")
    assert c.get_cached_models("key") is None
    assert [m["id"] for m in c.fetch_models("key")] == ["m/a"]
    assert [m["id"] for m in c.get_cached_models("key")] == ["m/a"]
    assert [m["id"] for m in c.fetch_models("key")] == ["m/a"]
    assert len(calls) == 1

    monkeypatch.setenv("OPENGATEWAY_API_KEY", "key-b")
    assert [m["id"] for m in c.fetch_models("key")] == ["m/b"]
    assert len(calls) == 2

    monkeypatch.setattr(httpx, "get", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("offline")))
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "key-c")
    fb = [{"id": "fallback/model", "display": "Fallback"}]
    assert c.models_for_endpoint("audio_speech", fb) == fb


def test_tts_precedence_speed_validation_and_stream(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    monkeypatch.setattr(
        mods["providers"],
        "load_section",
        lambda sec: {"voice": "sohee", "language": "Korean", "model": "cfg/tts"} if sec == "tts" else {},
    )

    seen = []

    def _fake_request(**kwargs):
        seen.append(kwargs)
        return _FakeResponse(200, content=b"ID3MP3DATA")

    monkeypatch.setattr(httpx, "request", _fake_request)
    monkeypatch.setattr(httpx, "stream", lambda **kwargs: _FakeResponse(200, content=b"\x01\x02\x03\x04"))

    tts = mods["providers"].OpenGatewayTTSProvider()
    out = tmp_path / "hello.ogg"
    tts.synthesize("안녕하세요", str(out), voice="ryan", model="arg/tts", speed=1.2)
    assert out.read_bytes() == b"ID3MP3DATA"
    body = seen[0]["json"]
    assert body["language"] == "Korean"
    assert "lang_code" not in body
    # Explicit args must beat config defaults
    assert body["voice"] == "ryan"
    assert body["model"] == "arg/tts"
    assert body["response_format"] == "opus"
    assert body["speed"] == 1.2

    with pytest.raises(ValueError):
        tts.synthesize("bad speed", str(out), speed=float("nan"))
    with pytest.raises(ValueError):
        tts.synthesize("neg speed", str(out), speed=-1.0)

    assert b"".join(tts.stream("안녕")) == b"\x01\x02\x03\x04"


def test_stt_transcribe_success_and_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")

    captured = {}

    def _fake_post(url, headers=None, data=None, files=None, timeout=None):
        captured["url"] = url
        captured["data"] = data
        return _FakeResponse(200, json_data={"text": "테스트 음성"})

    monkeypatch.setattr(httpx, "post", _fake_post)
    stt = mods["providers"].OpenGatewayTranscriptionProvider()
    res = stt.transcribe(str(audio), language="ko", prompt="의료 용어")
    assert res == {"success": True, "transcript": "테스트 음성", "provider": "opengateway"}
    assert captured["data"]["model"] == "sionic-ai/qwen3-asr-1.7b"
    assert captured["data"]["language"] == "ko"
    assert captured["data"]["prompt"] == "의료 용어"

    monkeypatch.setattr(
        httpx,
        "post",
        lambda *a, **kw: _FakeResponse(
            401, json_data={"error": {"code": "model_access_denied", "message": "denied"}}
        ),
    )
    err = stt.transcribe(str(audio))
    assert err["success"] is False
    assert "allowlist" in err["error"]


def test_image_default_model_no_network_and_gen_edit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    monkeypatch.setattr(
        httpx,
        "get",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("default_model must not call network")),
    )

    img = mods["providers"].OpenGatewayImageGenProvider()
    assert img.default_model() == "sionic-ai/flux-3-image-klein"

    png_bytes = b"\x89PNG\r\n\x1a\nfake"
    b64 = base64.b64encode(png_bytes).decode("ascii")
    calls = []

    def _fake_post(url, headers=None, json=None, data=None, files=None, timeout=None):
        calls.append({"url": url, "json": json, "data": data, "files": files})
        return _FakeResponse(
            200,
            json_data={
                "output_format": "png",
                "size": "1024x1024",
                "data": [{"b64_json": b64, "revised_prompt": "rp"}],
            },
        )

    monkeypatch.setattr(httpx, "post", _fake_post)
    res = img.generate("red circle", aspect_ratio="square")
    assert res["success"] is True and res["modality"] == "text"
    assert Path(res["image"]).read_bytes() == png_bytes

    src = tmp_path / "src.png"
    src.write_bytes(png_bytes)
    ref = tmp_path / "ref.png"
    ref.write_bytes(png_bytes)
    res_edit = img.generate("make it blue", image_url=str(src), reference_image_urls=[str(ref)])
    assert res_edit["success"] is True and res_edit["modality"] == "image"
    assert calls[1]["url"].endswith("/images/edits")
    assert len(calls[1]["files"]) == 2


def test_video_gen_poll_redirect_strip_auth_and_denied(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    monkeypatch.setattr("time.sleep", lambda s: None)

    vid = mods["providers"].OpenGatewayVideoGenProvider()
    vid._poll_initial_s = 0.0
    vid._poll_max_s = 0.0

    monkeypatch.setattr(
        httpx, "post", lambda *a, **kw: _FakeResponse(202, json_data={"id": "vid_123", "status": "queued"})
    )

    seen_content = {}

    def _fake_get(url, headers=None, follow_redirects=False, timeout=None):
        if url.endswith("/videos/vid_123/content"):
            seen_content["follow_redirects"] = follow_redirects
            return _FakeResponse(
                302,
                headers={"location": "https://cdn.example.com/out.mp4"},
            )
        return _FakeResponse(200, json_data={"id": "vid_123", "status": "completed"})

    monkeypatch.setattr(httpx, "get", _fake_get)
    monkeypatch.setattr(mods["providers"], "is_safe_remote_url", lambda url: True)
    res = vid.generate("ocean waves", duration=99, aspect_ratio="16:9", resolution="720p")
    assert res["success"] is True
    assert res["duration"] == 15
    assert seen_content["follow_redirects"] is False
    assert Path(res["video"]).read_bytes() == b"URL_VID:https://cdn.example.com/out.mp4"

    # 401 model_access_denied hint
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *a, **kw: _FakeResponse(
            401, json_data={"error": {"code": "model_access_denied", "message": "not allowed"}}
        ),
    )
    denied = vid.generate("animate", duration=2)
    assert denied["success"] is False
    assert denied["error_type"] == "model_access_denied"
    assert "allowlist" in denied["error"]


def test_decide_validation_allowlist_and_omni(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    handle_decide = mods["tools"].handle_decide

    bad_type = json.loads(
        handle_decide({"state": "x", "questions": {"q": {"type": "bogus", "instructions": "q"}}})
    )
    assert bad_type["success"] is False and bad_type["code"] == "invalid_request"

    bad_audio = json.loads(
        handle_decide(
            {"state": "x", "audio": ["a"], "questions": {"q": {"type": "noul", "instructions": "q"}}}
        )
    )
    assert bad_audio["success"] is False

    captured = []

    def _fake_post(url, headers=None, json=None, timeout=None):
        captured.append(json)
        return _FakeResponse(
            200,
            json_data={
                "model": json["model"],
                "answers": {"ok": {"type": "noul", "noul": 0.9}},
                "usage": {"input_tokens": 10, "output_tokens": 0, "total_tokens": 10},
            },
        )

    monkeypatch.setattr(httpx, "post", _fake_post)
    img = tmp_path / "pic.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nimg")
    out_omni = json.loads(
        handle_decide(
            {
                "state": {"msg": "check pic"},
                "questions": {"ok": {"type": "noul", "instructions": "Visible?"}},
                "images": [str(img)],
            }
        )
    )
    assert out_omni["success"] is True
    assert captured[0]["model"] == "sionic-ai/jev-omni"

    monkeypatch.setattr(
        httpx,
        "post",
        lambda *a, **kw: _FakeResponse(
            401, json_data={"error": {"code": "model_access_denied", "message": "nope"}}
        ),
    )
    denied = json.loads(
        handle_decide({"state": "x", "questions": {"ok": {"type": "noul", "instructions": "q"}}})
    )
    assert denied["success"] is False and "allowlist" in denied["error"]


def test_embed_ranking_partial_error_and_write_guard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    handle_embed = mods["tools"].handle_embed

    partial = json.loads(handle_embed({"query": "only query"}))
    assert partial["success"] is False and partial["code"] == "invalid_request"

    def _fake_post(url, headers=None, json=None, timeout=None):
        if json.get("extra", {}).get("input_type") == "query":
            return _FakeResponse(
                200,
                json_data={"data": [{"index": 0, "embedding": [1.0, 0.0]}], "usage": {"prompt_tokens": 2, "total_tokens": 2}},
            )
        return _FakeResponse(
            200,
            json_data={
                "data": [
                    {"index": 0, "embedding": [0.0, 1.0]},
                    {"index": 1, "embedding": [0.9, 0.1]},
                ],
                "usage": {"prompt_tokens": 5, "total_tokens": 5},
            },
        )

    monkeypatch.setattr(httpx, "post", _fake_post)
    out_file = tmp_path / "ranks.json"
    ranked = json.loads(handle_embed({"query": "korean", "documents": ["no", "yes"], "output_path": str(out_file)}))
    assert ranked["success"] is True and ranked["rankings"][0]["index"] == 1
    assert json.loads(out_file.read_text(encoding="utf-8"))["document_embeddings"]

    # Write-safety guard refuses denied output_path
    sys.modules["agent.file_safety"].get_write_denied_error = lambda path, verb="write": "denied path"
    blocked = json.loads(handle_embed({"query": "korean", "documents": ["no", "yes"], "output_path": str(tmp_path / "blocked.json")}))
    assert blocked["success"] is False and "denied path" in blocked["error"]


def test_llm_provider_secret_resolution_and_chat_filter(monkeypatch: pytest.MonkeyPatch):
    mod, registered = _load_llm_provider(monkeypatch)
    assert len(registered) == 1
    prof = registered[0]
    assert prof.name == "opengateway"
    assert prof.auth_type == "api_key"

    monkeypatch.delenv("OPENGATEWAY_API_KEY", raising=False)
    monkeypatch.setattr(
        mod,
        "_load_hermes_config",
        lambda: {"providers": {"opengateway": {"key_env": "MY_OG_KEY"}}},
    )
    monkeypatch.setenv("MY_OG_KEY", "legacy-secret")
    assert prof.resolve_api_key_secret() == ("legacy-secret", "MY_OG_KEY")

    monkeypatch.setenv("OPENGATEWAY_API_KEY", "direct-og-secret")
    assert prof.resolve_api_key_secret() == ("direct-og-secret", "OPENGATEWAY_API_KEY")

    sample_catalog = {
        "data": [
            {"id": "deepseek/chat-fast", "status": "active", "endpoints": ["chat_completions"], "modalities": {"output": ["text"]}},
            {"id": "deepseek/retired-chat", "status": "retired", "endpoints": ["chat_completions"], "modalities": {"output": ["text"]}},
            {"id": "sionic-ai/qwen3-tts-1.7b", "status": "active", "endpoints": ["audio_speech"], "modalities": {"output": ["audio"]}},
            {"id": "sionic-ai/comsat-embed", "status": "active", "endpoints": ["embeddings"], "modalities": {"output": ["embedding"]}},
            {"id": "sionic-ai/decider-4b", "status": "active", "endpoints": ["decisions"], "modalities": {"output": ["decision"]}},
        ]
    }

    class _UrlResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(sample_catalog).encode("utf-8")

    urlsec_mod = types.ModuleType("hermes_cli.urllib_security")
    urlsec_mod.open_credentialed_url = lambda req, timeout=8.0: _UrlResp()
    monkeypatch.setitem(sys.modules, "hermes_cli.urllib_security", urlsec_mod)
    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda req, timeout=8.0: _UrlResp())
    models = prof.fetch_models(api_key="direct-og-secret")
    assert models == ["deepseek/chat-fast"]


def test_cli_login_status_and_slash_secret_guard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    saved = {}
    monkeypatch.setattr(
        mods["cli"],
        "save_api_key",
        lambda key, base_url=None: saved.update({"key": key, "base_url": base_url}),
    )

    def _fake_get(url, headers=None, timeout=None):
        if url.endswith("/credits"):
            return _FakeResponse(
                200,
                json_data={"balance": 50.0, "available_balance": 50.0, "currency": "USD", "key": {"status": "active"}},
            )
        if url.endswith("/models"):
            return _FakeResponse(
                200,
                json_data={"data": [{"id": "deepseek/m1", "status": "active", "endpoints": ["chat_completions"]}]},
            )
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(httpx, "get", _fake_get)
    monkeypatch.setattr(sys, "stdin", io.StringIO("og-super-secret-value\n"))
    ns = types.SimpleNamespace(og_action="login", api_key=None, api_key_stdin=True, base_url=None, no_verify=False)
    rc = mods["cli"].handle_cli(ns)
    assert rc == 0
    assert saved["key"] == "og-super-secret-value"
    out = capsys.readouterr().out
    assert "og-super-secret-value" not in out
    assert "Balance:" in out

    # Slash command refuses keys pasted into chat
    warn = mods["cli"].handle_slash_command("og-super-secret-value")
    assert "Do not paste API keys into chat" in warn
    assert "og-super-secret-value" not in warn


def test_credits_models_and_generation_cost(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    monkeypatch.setattr("time.sleep", lambda s: None)

    gen_calls = {"n": 0}

    def _fake_get(url, headers=None, params=None, timeout=None):
        if url.endswith("/credits"):
            return _FakeResponse(200, json_data={"object": "credits", "balance": 12.5, "available_balance": 12.5})
        if url.endswith("/models"):
            return _FakeResponse(
                200,
                json_data={
                    "data": [
                        {"id": "a/live-img", "status": "active", "endpoints": ["images_generations"], "modalities": {"input": ["text"], "output": ["image"]}},
                        {"id": "a/old-img", "status": "retired", "endpoints": ["images_generations"], "modalities": {"input": ["text"], "output": ["image"]}},
                    ]
                },
            )
        if url.endswith("/generation"):
            gen_calls["n"] += 1
            if gen_calls["n"] == 1:
                return _FakeResponse(
                    404,
                    json_data={"error": {"code": "generation_pending", "message": "pending"}},
                    headers={"Retry-After": "1"},
                )
            return _FakeResponse(200, json_data={"data": {"id": params["id"], "total_cost": 0.002}})
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(httpx, "get", _fake_get)
    assert json.loads(mods["tools"].handle_credits({}))["balance"] == 12.5
    assert json.loads(mods["tools"].handle_models({"endpoint": "images_generations"}))["count"] == 1
    assert json.loads(mods["tools"].handle_models({"endpoint": "images_generations", "include_retired": True}))["count"] == 2
    gen = json.loads(mods["tools"].handle_generation_cost({"generation_id": "chatcmpl_1"}))
    assert gen["success"] is True and gen["data"]["total_cost"] == 0.002 and gen_calls["n"] == 2
