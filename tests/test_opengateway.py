"""Unit tests for the unified OpenGateway Hermes plugin (no network required)."""

from __future__ import annotations

import base64
import importlib
import importlib.util
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import pytest

PLUGIN_DIR = Path(__file__).resolve().parent.parent


def _load_plugin_modules(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, with_hermes_stubs: bool = True):
    """Load client, providers, tools, and __init__ freshly with optional Hermes ABC stubs."""
    # Remove any prior loaded modules from this plugin
    for mod_name in list(sys.modules):
        if mod_name in ("og_pkg", "client", "providers", "tools") or mod_name.startswith("og_pkg."):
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
        img_mod.resolve_aspect_ratio = lambda v: v if v in ("landscape", "square", "portrait") else "landscape"
        img_mod.normalize_reference_images = lambda v: (
            [v.strip()] if isinstance(v, str) and v.strip()
            else ([str(x).strip() for x in v if str(x).strip()] if isinstance(v, list) else None)
        )
        img_mod.save_b64_image = lambda b64, prefix="image", extension="png": _save_bytes(
            base64.b64decode(b64), prefix=prefix, extension=extension
        )
        img_mod.save_url_image = lambda url, prefix="image", timeout=60.0, max_bytes=26214400: _save_bytes(
            b"URL_IMG", prefix=prefix, extension="png"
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
        vid_mod.save_url_video = lambda url, prefix="video", timeout=180.0, max_bytes=209715200: _save_bytes(
            b"URL_VID", prefix=prefix, extension="mp4"
        )
        vid_mod.success_response = lambda **kw: {"success": True, **kw}
        vid_mod.error_response = lambda **kw: {"success": False, **kw}

        for name, mod in (
            ("agent", agent_mod),
            ("agent.secret_scope", secret_mod),
            ("agent.tts_provider", tts_mod),
            ("agent.transcription_provider", stt_mod),
            ("agent.image_gen_provider", img_mod),
            ("agent.video_gen_provider", vid_mod),
        ):
            monkeypatch.setitem(sys.modules, name, mod)

    # Create synthetic package pointing at PLUGIN_DIR so relative imports work cleanly.
    pkg = types.ModuleType("og_pkg")
    pkg.__path__ = [str(PLUGIN_DIR)]
    pkg.__package__ = "og_pkg"
    sys.modules["og_pkg"] = pkg

    loaded = {}
    for sub in ("client", "providers", "tools", "__init__"):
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
        self.content = content if content else (
            json.dumps(json_data).encode("utf-8") if json_data is not None else b""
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
        self.tools = {}

    def register_tts_provider(self, p):
        self.tts.append(p)

    def register_transcription_provider(self, p):
        self.stt.append(p)

    def register_image_gen_provider(self, p):
        self.image_gen.append(p)

    def register_video_gen_provider(self, p):
        self.video_gen.append(p)

    def register_tool(self, *, name, toolset, schema, handler, check_fn, requires_env, is_async):
        self.tools[name] = {
            "toolset": toolset,
            "schema": schema,
            "handler": handler,
            "check_fn": check_fn,
            "requires_env": requires_env,
            "is_async": is_async,
        }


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
    assert set(ctx.tools.keys()) == {
        "opengateway_decide",
        "opengateway_embed",
        "opengateway_credits",
        "opengateway_models",
        "opengateway_generation_cost",
    }
    for tool in ctx.tools.values():
        assert tool["toolset"] == "opengateway"
        assert tool["requires_env"] == []
        assert tool["is_async"] is False


def test_endpoint_resolution_priority_and_base_normalization(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    c = mods["client"]

    monkeypatch.setenv("OPENGATEWAY_API_KEY", "env-key")
    monkeypatch.setenv("OPENGATEWAY_BASE_URL", "https://apis.opengateway.ai")
    base, key = c.resolve_endpoint()
    assert base == "https://apis.opengateway.ai/v1"
    assert key == "env-key"

    # Custom provider key_env overrides OPENGATEWAY_API_KEY
    monkeypatch.setenv("CUSTOM_OG_KEY", "custom-env-key")
    monkeypatch.setattr(
        c,
        "_get_custom_provider",
        lambda name: {"base_url": "https://gw.example.com/", "key_env": "CUSTOM_OG_KEY"},
    )
    base, key = c.resolve_endpoint()
    assert base == "https://gw.example.com/v1"
    assert key == "custom-env-key"

    # Explicit api_key beats key_env
    monkeypatch.setattr(
        c,
        "_get_custom_provider",
        lambda name: {
            "base_url": "https://gw.example.com/v1/",
            "key_env": "CUSTOM_OG_KEY",
            "api_key": "direct-key",
        },
    )
    base, key = c.resolve_endpoint()
    assert base == "https://gw.example.com/v1"
    assert key == "direct-key"


def test_catalog_cache_isolated_per_key_and_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    c = mods["client"]
    calls = []

    def _fake_get(url, headers=None, timeout=None):
        calls.append(headers.get("Authorization") if headers else None)
        if headers and headers.get("Authorization") == "Bearer key-a":
            return _FakeResponse(200, json_data={"data": [{"id": "m/a", "status": "active", "endpoints": ["audio_speech"]}]})
        return _FakeResponse(200, json_data={"data": [{"id": "m/b", "status": "active", "endpoints": ["audio_speech"]}]})

    monkeypatch.setattr(httpx, "get", _fake_get)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "key-a")
    assert [m["id"] for m in c.fetch_models("key")] == ["m/a"]
    assert [m["id"] for m in c.fetch_models("key")] == ["m/a"]
    assert len(calls) == 1

    monkeypatch.setenv("OPENGATEWAY_API_KEY", "key-b")
    assert [m["id"] for m in c.fetch_models("key")] == ["m/b"]
    assert len(calls) == 2

    # Fallback when request errors
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("offline")))
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "key-c")
    fb = [{"id": "fallback/model", "display": "Fallback"}]
    assert c.models_for_endpoint("audio_speech", fb) == fb


def test_tts_synthesize_and_stream(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    monkeypatch.setattr(
        mods["providers"],
        "load_section",
        lambda sec: {"voice": "sohee", "language": "Korean"} if sec == "tts" else {},
    )

    seen = []

    def _fake_request(**kwargs):
        seen.append(kwargs)
        return _FakeResponse(200, content=b"ID3MP3DATA")

    monkeypatch.setattr(httpx, "request", _fake_request)
    monkeypatch.setattr(httpx, "stream", lambda **kwargs: _FakeResponse(200, content=b"\x01\x02\x03\x04"))

    tts = mods["providers"].OpenGatewayTTSProvider()
    assert tts.is_available() is True
    out = tmp_path / "hello.ogg"
    written = tts.synthesize("안녕하세요", str(out), speed=1.2)
    assert written == str(out)
    assert out.read_bytes() == b"ID3MP3DATA"
    body = seen[0]["json"]
    assert body["language"] == "Korean"
    assert "lang_code" not in body
    assert body["voice"] == "sohee"
    assert body["response_format"] == "opus"
    assert body["speed"] == 1.2

    chunks = list(tts.stream("안녕"))
    assert b"".join(chunks) == b"\x01\x02\x03\x04"


def test_stt_transcribe_success_and_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")

    captured = {}

    def _fake_post(url, headers=None, data=None, files=None, timeout=None):
        captured["url"] = url
        captured["data"] = data
        captured["files"] = files
        return _FakeResponse(200, json_data={"text": "테스트 음성"})

    monkeypatch.setattr(httpx, "post", _fake_post)
    stt = mods["providers"].OpenGatewayTranscriptionProvider()
    res = stt.transcribe(str(audio), language="ko", prompt="의료 용어")
    assert res == {"success": True, "transcript": "테스트 음성", "provider": "opengateway"}
    assert captured["url"].endswith("/audio/transcriptions")
    assert captured["data"]["model"] == "sionic-ai/qwen3-asr-1.7b"
    assert captured["data"]["language"] == "ko"
    assert captured["data"]["prompt"] == "의료 용어"

    monkeypatch.setattr(
        httpx,
        "post",
        lambda *a, **kw: _FakeResponse(401, json_data={"error": {"code": "model_access_denied", "message": "denied"}}),
    )
    err = stt.transcribe(str(audio))
    assert err["success"] is False
    assert "allowlist" in err["error"]


def test_image_gen_and_edit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _FakeResponse(500, json_data={}))

    png_bytes = b"\x89PNG\r\n\x1a\nfake"
    b64 = base64.b64encode(png_bytes).decode("ascii")
    calls = []

    def _fake_post(url, headers=None, json=None, data=None, files=None, timeout=None):
        calls.append({"url": url, "json": json, "data": data, "files": files})
        return _FakeResponse(
            200,
            json_data={"output_format": "png", "size": "1024x1024", "data": [{"b64_json": b64, "revised_prompt": "rp"}]},
        )

    monkeypatch.setattr(httpx, "post", _fake_post)
    img = mods["providers"].OpenGatewayImageGenProvider()
    res = img.generate("red circle", aspect_ratio="square")
    assert res["success"] is True
    assert res["modality"] == "text"
    assert Path(res["image"]).read_bytes() == png_bytes
    assert calls[0]["url"].endswith("/images/generations")
    assert calls[0]["json"]["size"] == "1024x1024"

    # Edit mode with local image_url + reference image
    src = tmp_path / "src.png"
    src.write_bytes(png_bytes)
    ref = tmp_path / "ref.png"
    ref.write_bytes(png_bytes)
    res_edit = img.generate("make it blue", image_url=str(src), reference_image_urls=[str(ref)])
    assert res_edit["success"] is True
    assert res_edit["modality"] == "image"
    assert calls[1]["url"].endswith("/images/edits")
    assert len(calls[1]["files"]) == 2


def test_video_gen_poll_download_and_access_denied(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    monkeypatch.setattr("time.sleep", lambda s: None)

    vid = mods["providers"].OpenGatewayVideoGenProvider()
    vid._poll_initial_s = 0.0
    vid._poll_max_s = 0.0

    post_calls = []

    def _fake_post(url, headers=None, json=None, data=None, files=None, timeout=None):
        post_calls.append({"url": url, "json": json, "data": data, "files": files})
        return _FakeResponse(202, json_data={"id": "vid_123", "status": "queued"})

    poll_state = {"n": 0}

    def _fake_get(url, headers=None, follow_redirects=False, timeout=None):
        if url.endswith("/videos/vid_123/content"):
            return _FakeResponse(200, content=b"FTYPMP4DATA")
        poll_state["n"] += 1
        if poll_state["n"] == 1:
            return _FakeResponse(200, json_data={"id": "vid_123", "status": "processing"})
        return _FakeResponse(200, json_data={"id": "vid_123", "status": "completed"})

    monkeypatch.setattr(httpx, "post", _fake_post)
    monkeypatch.setattr(httpx, "get", _fake_get)

    res = vid.generate("ocean waves", duration=99, aspect_ratio="16:9", resolution="720p")
    assert res["success"] is True
    assert res["duration"] == 15  # clamped from 99 -> 15
    assert Path(res["video"]).read_bytes() == b"FTYPMP4DATA"
    assert post_calls[0]["json"]["size"] == "1344x756"

    # Multipart image-to-video + 401 model_access_denied hint
    frame = tmp_path / "start.png"
    frame.write_bytes(b"\x89PNG\r\n\x1a\n")
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *a, **kw: _FakeResponse(
            401, json_data={"error": {"code": "model_access_denied", "message": "not allowed"}}
        ),
    )
    denied = vid.generate("animate", image_url=str(frame), duration=2)
    assert denied["success"] is False
    assert denied["error_type"] == "model_access_denied"
    assert "allowlist" in denied["error"]


def test_decide_tool_text_and_omni_and_size_guard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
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
    handle_decide = mods["tools"].handle_decide

    out = json.loads(handle_decide({"state": {"msg": "hi"}, "questions": {"ok": {"type": "noul", "instructions": "Greeting?"}}}))
    assert out["success"] is True
    assert captured[0]["model"] == "sionic-ai/decider-4b"

    img = tmp_path / "pic.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nimg")
    out_omni = json.loads(
        handle_decide(
            {
                "state": {"msg": "check pic"},
                "questions": {"ok": {"type": "noul", "instructions": "Visible?"}},
                "images": [str(img)],
                "fallbacks": ["sionic-ai/decider-4b"],
            }
        )
    )
    assert out_omni["success"] is True
    assert captured[1]["model"] == "sionic-ai/jev-omni"
    assert captured[1]["images"][0].startswith("data:image/png;base64,")
    assert captured[1]["extra"]["fallbacks"] == ["sionic-ai/decider-4b"]

    # Combined media size guard (2 images x 17 MiB > 32 MiB)
    big_b64 = base64.b64encode(b"x" * (17 * 1024 * 1024)).decode("ascii")
    big_url = f"data:image/png;base64,{big_b64}"
    too_big = json.loads(
        handle_decide(
            {
                "state": "x",
                "questions": {"ok": {"type": "noul", "instructions": "q"}},
                "images": [big_url, big_url],
            }
        )
    )
    assert too_big["success"] is False
    assert too_big["code"] == "media_too_large"


def test_embed_direct_ranking_and_output_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")

    def _fake_post(url, headers=None, json=None, timeout=None):
        inp = json["input"]
        if json.get("extra", {}).get("input_type") == "query":
            return _FakeResponse(200, json_data={"data": [{"index": 0, "embedding": [1.0, 0.0]}], "usage": {"prompt_tokens": 2, "total_tokens": 2}})
        if isinstance(inp, list):
            # doc 0 orthogonal, doc 1 identical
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
        return _FakeResponse(200, json_data={"data": [{"index": 0, "embedding": [0.5, 0.5]}], "usage": {"prompt_tokens": 1, "total_tokens": 1}})

    monkeypatch.setattr(httpx, "post", _fake_post)
    handle_embed = mods["tools"].handle_embed

    direct = json.loads(handle_embed({"input": "hello"}))
    assert direct["success"] is True
    assert direct["embeddings"][0]["embedding"] == [0.5, 0.5]

    out_file = tmp_path / "ranks.json"
    ranked = json.loads(
        handle_embed({"query": "korean", "documents": ["unrelated", "korean doc"], "output_path": str(out_file)})
    )
    assert ranked["success"] is True
    assert ranked["rankings"][0]["index"] == 1
    assert ranked["rankings"][0]["score"] > ranked["rankings"][1]["score"]
    assert "document_embeddings" not in ranked
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(saved["document_embeddings"]) == 2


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
                        {"id": "a/embed", "status": "active", "endpoints": ["embeddings"], "modalities": {"input": ["text"], "output": ["embedding"]}},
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

    credits = json.loads(mods["tools"].handle_credits({}))
    assert credits["success"] is True and credits["balance"] == 12.5

    imgs_only = json.loads(mods["tools"].handle_models({"endpoint": "images_generations"}))
    assert imgs_only["count"] == 1 and imgs_only["models"][0]["id"] == "a/live-img"

    with_retired = json.loads(mods["tools"].handle_models({"endpoint": "images_generations", "include_retired": True}))
    assert with_retired["count"] == 2

    gen = json.loads(mods["tools"].handle_generation_cost({"generation_id": "chatcmpl_1"}))
    assert gen["success"] is True
    assert gen["data"]["total_cost"] == 0.002
    assert gen_calls["n"] == 2
