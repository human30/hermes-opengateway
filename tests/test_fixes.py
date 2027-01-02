"""Regression tests for 0.3.1: profile isolation, paid video recovery, and context size."""

from __future__ import annotations

import base64
import json
import math
import sys
import types
from pathlib import Path

import httpx
import pytest
from test_opengateway import _FakeResponse, _load_llm_provider, _load_plugin_modules

PNG = b"\x89PNG\r\n\x1a\nfake"
PRIVATE_KEY = b"-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXk=\n-----END OPENSSH PRIVATE KEY-----\n"


# --- Profile isolation -------------------------------------------------------------------


def _stub_secret_scope(monkeypatch: pytest.MonkeyPatch, get_secret, dotenv=None) -> None:
    """Install Hermes' secret readers; ``dotenv`` stands for the active profile's ``.env``."""
    agent = types.ModuleType("agent")
    scope = types.ModuleType("agent.secret_scope")
    scope.get_secret = get_secret
    hermes_cli = types.ModuleType("hermes_cli")
    config = types.ModuleType("hermes_cli.config")
    config.get_env_value_prefer_dotenv = (dotenv or {}).get
    config.load_config = lambda: {}
    for name, module in (
        ("agent", agent),
        ("agent.secret_scope", scope),
        ("hermes_cli", hermes_cli),
        ("hermes_cli.config", config),
    ):
        monkeypatch.setitem(sys.modules, name, module)


def _refuse(name):
    raise RuntimeError(f"UnscopedSecretError: {name}")


@pytest.mark.parametrize("get_secret", [lambda name: None, _refuse], ids=["miss", "refused"])
def test_profile_without_key_never_uses_the_launch_profiles_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, get_secret
):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    llm, _ = _load_llm_provider(monkeypatch)
    _stub_secret_scope(monkeypatch, get_secret)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "launch-profile-key")
    monkeypatch.setenv("OPENGATEWAY_BASE_URL", "https://launch-profile.example.com")
    monkeypatch.setenv("OPENGATEWAY_VIDEO_MODEL", "launch-profile/model")

    client = mods["client"]
    assert client.resolve_endpoint_with_source() == (client.DEFAULT_BASE_URL, "", "")
    assert mods["providers"].OpenGatewayVideoGenProvider().default_model() == "minimax/MiniMax-H3"
    assert mods["tools"].check_opengateway_available() is False
    assert llm.opengateway.resolve_api_key_secret() is None
    assert llm.opengateway._effective_base_url() == llm.DEFAULT_BASE_URL


def test_profile_dotenv_key_is_still_found(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    llm, _ = _load_llm_provider(monkeypatch)
    _stub_secret_scope(monkeypatch, lambda name: None, {"OPENGATEWAY_API_KEY": "own-key"})
    assert mods["client"].resolve_endpoint()[1] == "own-key"
    assert llm.opengateway.resolve_api_key_secret() == ("own-key", "OPENGATEWAY_API_KEY")


def test_environment_key_works_without_hermes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path, with_hermes_stubs=False)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "env-key")
    assert mods["client"].resolve_endpoint()[1] == "env-key"


# --- Paid video jobs ---------------------------------------------------------------------


class _VideoAPI:
    """A scripted ``/videos`` API: each list holds the answers still to give."""

    def __init__(self, polls, contents=()):
        self.polls = list(polls)
        self.contents = list(contents)
        self.submits = 0

    def post(self, url, **kwargs):
        self.submits += 1
        return _FakeResponse(202, json_data={"id": "vid_1", "status": "queued"})

    def get(self, url, **kwargs):
        script = self.contents if url.endswith("/content") else self.polls
        answer = script.pop(0) if len(script) > 1 else script[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


DONE = _FakeResponse(200, json_data={"id": "vid_1", "status": "completed"})
RUNNING = _FakeResponse(200, json_data={"id": "vid_1", "status": "in_progress"})
MP4 = _FakeResponse(200, content=b"MP4")


def _bad_gateway(**kwargs):
    return _FakeResponse(502, json_data={"error": {"message": "bad gateway"}}, **kwargs)


@pytest.fixture
def video(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", sleeps.append)
    provider = mods["providers"].OpenGatewayVideoGenProvider()

    def connect(api: _VideoAPI) -> _VideoAPI:
        monkeypatch.setattr(httpx, "post", api.post)
        monkeypatch.setattr(httpx, "get", api.get)
        return api

    return types.SimpleNamespace(mods=mods, provider=provider, connect=connect, sleeps=sleeps)


def test_video_survives_transient_poll_and_download_errors(video):
    api = video.connect(
        _VideoAPI(
            polls=[
                _bad_gateway(),
                httpx.ReadTimeout("slow"),
                _FakeResponse(200, content=b"<html>proxy page</html>"),
                RUNNING,
                _FakeResponse(429, json_data={"error": "slow down"}, headers={"Retry-After": "25"}),
                DONE,
            ],
            contents=[_bad_gateway(), httpx.ConnectError("reset"), MP4],
        )
    )
    result = video.provider.generate("waves")
    assert result["success"] is True
    assert Path(result["video"]).read_bytes() == b"MP4"
    assert api.submits == 1
    assert 25.0 in video.sleeps


@pytest.mark.parametrize(
    ("polls", "contents", "error_type"),
    [
        ([_FakeResponse(401, json_data={"error": {"code": "bad_key", "message": "no"}})], (), "bad_key"),
        ([DONE], [_bad_gateway()], "download_failed"),
        ([DONE], [_FakeResponse(404, json_data={"error": {"message": "gone"}})], "download_failed"),
    ],
    ids=["poll-refused", "download-keeps-failing", "content-missing"],
)
def test_lost_video_names_its_job(video, polls, contents, error_type):
    api = video.connect(_VideoAPI(polls, contents))
    result = video.provider.generate("waves")
    assert result["success"] is False
    assert result["error_type"] == error_type
    assert result["job_id"] == "vid_1"
    assert "hermes opengateway video vid_1" in result["error"]
    assert "do not submit it again" in result["error"]
    assert api.submits == 1


def test_video_timeout_names_its_job_and_last_problem(video):
    video.connect(_VideoAPI([_bad_gateway()]))
    video.provider._poll_deadline_s = 0.01
    result = video.provider.generate("waves")
    assert result["error_type"] == "timeout"
    assert "vid_1" in result["error"] and "do not submit it again" in result["error"]


def test_failed_job_may_be_submitted_again(video):
    video.connect(
        _VideoAPI([_FakeResponse(200, json_data={"status": "failed", "error": {"message": "moderated"}})])
    )
    result = video.provider.generate("waves")
    assert result["error_type"] == "failed"
    assert "moderated" in result["error"]
    assert "do not submit" not in result["error"]


def test_unanswered_submit_is_not_retried(video, monkeypatch: pytest.MonkeyPatch):
    calls = []

    def _post(url, **kwargs):
        calls.append(url)
        raise httpx.ReadTimeout("no answer")

    monkeypatch.setattr(httpx, "post", _post)
    result = video.provider.generate("waves")
    assert result["error_type"] == "submit_unconfirmed"
    assert "job_id" not in result
    assert len(calls) == 1


def test_cli_fetches_a_submitted_video(video, capsys):
    api = video.connect(_VideoAPI([RUNNING, DONE], [MP4]))
    cli = video.mods["cli"]
    assert cli.handle_cli(types.SimpleNamespace(og_action="video", job_id="vid_1")) == 0
    assert Path(capsys.readouterr().out.strip()).read_bytes() == b"MP4"
    assert api.submits == 0

    video.connect(_VideoAPI([_FakeResponse(404, json_data={"error": {"message": "unknown job"}})]))
    assert cli.handle_cli(types.SimpleNamespace(og_action="video", job_id="nope")) == 1
    assert "unknown job" in capsys.readouterr().err


def test_video_offers_only_resolutions_the_model_renders(video):
    assert video.provider.capabilities()["resolutions"] == ["480p", "768p", "2K"]
    resolve = video.mods["providers"]._resolve_video_resolution
    assert [resolve(r) for r in ("480p", "540p", "720p", "768p", "1080p", "2K", "2k", None, "odd")] == [
        "480p", "480p", "768p", "768p", "768p", "2K", "2K", "768p", "768p",
    ]
    video.connect(_VideoAPI([DONE], [MP4]))
    extra = video.provider.generate("waves", resolution="1080p")["extra"]
    assert (extra["requested_resolution"], extra["resolution"]) == ("1080p", "768p")
    assert "requested_resolution" not in video.provider.generate("waves", resolution="2K")["extra"]


# --- Uploads -----------------------------------------------------------------------------


@pytest.fixture
def upload(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    monkeypatch.setenv("HOME", str(tmp_path))
    posts = []

    def _post(url, **kwargs):
        posts.append(kwargs)
        body = {"text": "hi", "data": [{"b64_json": base64.b64encode(PNG).decode()}], "answers": {}}
        return _FakeResponse(200, json_data=body)

    monkeypatch.setattr(httpx, "post", _post)
    return types.SimpleNamespace(mods=mods, posts=posts, home=tmp_path)


def test_private_key_is_not_uploaded_as_media(upload):
    (upload.home / ".ssh").mkdir()
    key = upload.home / ".ssh" / "id_ed25519"
    key.write_bytes(PRIVATE_KEY)
    disguised = upload.home / "photo.png"
    disguised.write_bytes(PRIVATE_KEY)

    providers, tools = upload.mods["providers"], upload.mods["tools"]
    for path in (key, disguised):
        image = providers.OpenGatewayImageGenProvider().generate("edit", image_url=str(path))
        clip = providers.OpenGatewayVideoGenProvider().generate("move", image_url=str(path))
        speech = providers.OpenGatewayTranscriptionProvider().transcribe(str(path))
        decision = json.loads(
            tools.handle_decide(
                {"state": "x", "images": [str(path)], "questions": {"q": {"type": "noul", "instructions": "?"}}}
            )
        )
        for result in (image, clip, speech, decision):
            assert result["success"] is False and "not uploaded" in result["error"]
    assert upload.posts == []


def test_home_relative_paths_and_real_image_type(upload):
    (upload.home / "pic.dat").write_bytes(b"\xff\xd8\xff\xe0jpeg")
    (upload.home / "clip.ogg").write_bytes(b"OggS\x00\x02audio")
    providers = upload.mods["providers"]
    assert providers.OpenGatewayImageGenProvider().generate("edit", image_url="~/pic.dat")["success"] is True
    assert upload.posts[0]["files"][0][1][2] == "image/jpeg"
    assert providers.OpenGatewayTranscriptionProvider().transcribe("~/clip.ogg")["success"] is True


@pytest.mark.parametrize(
    ("head", "mime"),
    [
        (PNG, "image/png"),
        (b"GIF89a..", "image/gif"),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 ", "image/webp"),
        (b"\x00\x00\x00\x1cftypavif", "image/avif"),
        (b"BM\x10\x00\x00\x00\x00\x00\x00\x00", "image/bmp"),
        (b"BMW_API_KEY=secret", ""),
        (b"RIFF\x00\x00\x00\x00WAVEfmt ", ""),
        (b"<svg></svg>", ""),
        (b"", ""),
    ],
)
def test_image_sniffing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, head: bytes, mime: str):
    assert _load_plugin_modules(monkeypatch, tmp_path)["client"].sniff_image_mime(head) == mime


def test_text_detection_handles_a_cut_character(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    looks_like_text = _load_plugin_modules(monkeypatch, tmp_path)["client"]._looks_like_text
    assert looks_like_text(b"a" * 4095 + "가나다".encode())
    assert not looks_like_text(b"\xff\xfb\x90d" * 2000)
    assert not looks_like_text(b"")


# --- Tool output size and limits ---------------------------------------------------------


def _embedding_api(sizes: list[int]):
    def _post(url, headers=None, json=None, timeout=None):
        texts = json["input"] if isinstance(json["input"], list) else [json["input"]]
        sizes.append(len(texts))
        angles = [float(t.rsplit(" ", 1)[-1]) / 200 for t in texts]
        vectors = [[math.cos(a), math.sin(a)] + [0.000123456789] * 4094 for a in angles]
        return _FakeResponse(
            200,
            json_data={
                "data": [{"index": i, "embedding": v} for i, v in enumerate(vectors)],
                "usage": {"prompt_tokens": len(texts), "total_tokens": len(texts)},
            },
        )

    return _post


@pytest.mark.parametrize("request_args", [{"input": "a 1"}, {"query": "q 1", "documents": ["d 2"]}])
@pytest.mark.parametrize("destination", ["denied", "directory"])
def test_invalid_embedding_destination_costs_no_requests(monkeypatch, tmp_path, request_args, destination):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    calls = []
    monkeypatch.setattr(httpx, "post", _embedding_api(calls))
    path = tmp_path
    if destination == "denied":
        path = tmp_path / "vectors.json"
        monkeypatch.setattr(sys.modules["agent.file_safety"], "get_write_denied_error",
                            lambda target, verb: "denied output" if target == str(path) else None)
    result = json.loads(mods["tools"].handle_embed({**request_args, "output_path": str(path)}))
    assert result["success"] is False
    assert calls == []


def test_embedding_destination_rechecked_after_request(monkeypatch, tmp_path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    calls = []
    monkeypatch.setattr(httpx, "post", _embedding_api(calls))
    path = tmp_path / "vectors.json"
    monkeypatch.setattr(sys.modules["agent.file_safety"], "get_write_denied_error",
                        lambda target, verb: "no longer writable" if calls else None)
    result = json.loads(mods["tools"].handle_embed({"input": "a 1", "output_path": str(path)}))
    assert calls == [1]
    assert result["success"] is False and "no longer writable" in result["error"]
    assert not path.exists()


def test_embeddings_stay_out_of_the_conversation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    monkeypatch.setattr(httpx, "post", _embedding_api([]))
    embed = mods["tools"].handle_embed

    small = embed({"input": "hello 1"})
    assert len(small) < 1000
    assert "output_path" in json.loads(small)["note"]
    many = json.loads(embed({"input": [f"t {i}" for i in range(100)]}))
    assert many["count"] == 100 and len(many["embeddings"]) == 32
    full = json.loads(embed({"input": "hello 1", "include_vectors": True}))
    assert len(full["embeddings"][0]["embedding"]) == 4096
    out = tmp_path / "vectors.json"
    embed({"input": ["a 1", "b 2"], "output_path": str(out)})
    assert len(json.loads(out.read_text())["data"][1]["embedding"]) == 4096


def test_ranking_more_documents_than_one_request_takes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    sizes: list[int] = []
    monkeypatch.setattr(httpx, "post", _embedding_api(sizes))
    out = tmp_path / "ranks.json"
    result = json.loads(
        mods["tools"].handle_embed(
            {"query": "q 299", "documents": [f"doc {i}" for i in range(300)], "output_path": str(out)}
        )
    )
    assert sizes == [1, 128, 128, 44]
    assert result["rankings"][0]["index"] == 299
    assert len(result["rankings"]) == 128 and "of 300 documents" in result["note"]
    assert result["usage"]["prompt_tokens"] == 301
    assert len(json.loads(out.read_text())["rankings"]) == 300


def test_model_list_is_compact_until_narrowed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    catalog = [
        {"id": f"v/m{i}", "status": "active", "endpoints": ["chat_completions"], "pricing": {"prompt": "1"}}
        for i in range(21)
    ]
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _FakeResponse(200, json_data={"data": catalog}))
    models = mods["tools"].handle_models
    wide = json.loads(models({}))
    assert wide["count"] == 21 and set(wide["models"][0]) == {"id", "status", "endpoints"}
    assert json.loads(models({"details": True}))["models"][0]["pricing"] == {"prompt": "1"}
    assert json.loads(models({"search": "m20"}))["models"][0]["pricing"] == {"prompt": "1"}


def _media(model: str, endpoint: str, output: str, **pricing) -> dict:
    """A catalog entry as GET /v1/models had it on 2026-12-26: 0 per token, whatever the model costs."""
    zero = {"prompt": "0", "completion": "0"}
    return {
        "id": model,
        "status": "active",
        "endpoints": [endpoint],
        "modalities": {"input": ["text"], "output": [output]},
        "pricing": {**zero, "list": zero, "source": "LIST", "team_discount_stackable": True, **pricing},
    }


FLUX = _media("sionic-ai/flux-3-image-klein", "images_generations", "image")
SENSENOVA = _media("sionic-ai/sensenova-u1.6", "images_generations", "image")
TTS = _media("sionic-ai/qwen3-tts-1.7b", "audio_speech", "audio")
STT = _media("sionic-ai/qwen3-asr-1.7b", "audio_transcriptions", "text")
H3 = _media("minimax/MiniMax-H3", "videos", "video", video_per_second={"2K": "0.13", "480P": "0.038"})
UNPRICED = _media("new/paint", "images_generations", "image")
GIVEN_AWAY = _media("new/gift", "images_generations", "image", discount_percent="100")
PER_TOKEN = _media("openai/gpt-image-2", "images_generations", "image", prompt="0.000005")


@pytest.mark.parametrize("online", [True, False], ids=["catalog", "built-in list"])
def test_a_model_billed_per_unit_shows_its_price_and_not_free(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, online: bool
):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    catalog = {"data": [FLUX, SENSENOVA, TTS, STT, H3]}
    answer = _FakeResponse(200, json_data=catalog) if online else _FakeResponse(503, json_data={})
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: answer)
    p = mods["providers"]
    shown = {
        model["id"]: model.get("price")
        for provider in (
            p.OpenGatewayImageGenProvider(),
            p.OpenGatewayTTSProvider(),
            p.OpenGatewayTranscriptionProvider(),
            p.OpenGatewayVideoGenProvider(),
        )
        for model in provider.list_models()
    }
    assert "free" not in shown.values()
    assert {model: price for model, price in shown.items() if price} == {
        FLUX["id"]: "$0.01/image",
        SENSENOVA["id"]: "$0.03/image",
        TTS["id"]: "$10/1M chars",
        STT["id"]: "$0.002/min",
        H3["id"]: "$0.038–$0.13/s",
    }


def test_free_is_said_only_where_the_catalog_shows_it(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    catalog = [UNPRICED, GIVEN_AWAY, PER_TOKEN]
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _FakeResponse(200, json_data={"data": catalog}))
    models = mods["providers"].OpenGatewayImageGenProvider().list_models()
    assert {m["id"]: m.get("price") for m in models} == {"new/paint": None, "new/gift": "free", PER_TOKEN["id"]: None}


@pytest.mark.parametrize(
    ("change", "price"),
    [
        ({}, None),  # Tokens are all that a chat model is billed by, so 0 is its price.
        ({"endpoints": ["embeddings"], "modalities": {"output": ["embedding"]}}, None),
        ({"modalities": None}, None),
        ({"pricing": None}, None),
        ({"pricing": {}}, None),
        ({"pricing": {"prompt": 0, "completion": 0.0}, "endpoints": ["music"]}, ""),
        ({"modalities": {"output": ["text", "image"]}}, ""),
        ({"endpoints": ["chat_completions", "images_generations"]}, ""),
        ({"endpoints": None}, ""),
    ],
)
def test_a_token_price_of_zero_counts_only_where_tokens_are_billed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, change: dict, price: str | None
):
    client = _load_plugin_modules(monkeypatch, tmp_path)["client"]
    assert client.unit_price({**_media("a/b", "chat_completions", "text"), **change}) == price


def test_the_models_tool_does_not_tell_the_agent_that_a_paid_model_costs_zero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    chat = _media("a/free", "chat_completions", "text")
    catalog = [FLUX, UNPRICED, H3, GIVEN_AWAY, PER_TOKEN, chat]
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _FakeResponse(200, json_data={"data": catalog}))
    pricing = {m["id"]: m["pricing"] for m in json.loads(mods["tools"].handle_models({}))["models"]}
    assert pricing.pop(FLUX["id"]) == {"per_unit": "$0.01/image"}
    assert pricing.pop("new/paint") == {"per_unit": "not in the catalog, see https://opengateway.ai/models/new/paint"}
    assert pricing == {m["id"]: m["pricing"] for m in (H3, GIVEN_AWAY, PER_TOKEN, chat)}


def test_generation_cost_retries_a_charge_not_recorded_yet(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    monkeypatch.setattr("time.sleep", lambda s: None)
    missing = _FakeResponse(404, json_data={"error": {"code": "generation_not_found", "message": "none"}})
    answers = [missing, missing, _FakeResponse(200, json_data={"data": {"total_cost": 0.1}})]
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: answers.pop(0))
    assert json.loads(mods["tools"].handle_generation_cost({"generation_id": "g"}))["success"] is True


def test_picker_does_not_wait_again_while_the_api_is_down(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "og-key")
    client = mods["client"]
    timeouts = []

    def _hang(url, headers=None, timeout=None):
        timeouts.append(timeout)
        raise httpx.ReadTimeout("hung")

    monkeypatch.setattr(httpx, "get", _hang)
    provider = mods["providers"].OpenGatewayVideoGenProvider()
    for _ in range(3):
        assert provider.list_models()[0]["id"] == "minimax/MiniMax-H3"
    assert len(timeouts) == 1 and timeouts[0].read <= 5

    # A deliberate lookup still asks, and its success clears the failure.
    live = {"data": [{"id": "new/video", "status": "active", "endpoints": ["videos"]}]}
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _FakeResponse(200, json_data=live))
    client.fetch_models("key")
    assert [m["id"] for m in provider.list_models()] == ["new/video"]

    # An expired catalog is better than the built-in list while the API is down.
    monkeypatch.setattr(client, "CATALOG_TTL_S", 0.0)
    monkeypatch.setattr(httpx, "get", _hang)
    assert [m["id"] for m in provider.list_models()] == ["new/video"]


# --- LLM provider ------------------------------------------------------------------------


def _serve_catalog(monkeypatch: pytest.MonkeyPatch, mod, items) -> list[float]:
    timeouts: list[float] = []

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"data": items}).encode()

    def _open(req, timeout=None):
        timeouts.append(timeout)
        return _Resp()

    urlsec = types.ModuleType("hermes_cli.urllib_security")
    urlsec.open_credentialed_url = _open
    monkeypatch.setitem(sys.modules, "hermes_cli", types.ModuleType("hermes_cli"))
    monkeypatch.setitem(sys.modules, "hermes_cli.urllib_security", urlsec)
    return timeouts


def test_responses_only_models_are_listed_and_routed(monkeypatch: pytest.MonkeyPatch):
    mod, _ = _load_llm_provider(monkeypatch)
    timeouts = _serve_catalog(
        monkeypatch,
        mod,
        [
            {"id": "openai/gpt-9", "status": "active", "endpoints": ["responses"]},
            {"id": "openai/gpt-5.6", "status": "active", "endpoints": ["responses", "chat_completions"]},
            {"id": "a/both", "status": "active", "endpoints": ["chat_completions", "responses"]},
            {"id": "a/image", "status": "active", "endpoints": ["images_generations"]},
        ],
    )
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "k")
    wire = mod.opengateway.api_mode_for_model
    # Known without any lookup, so a saved model works on a cold start.
    assert wire("openai/gpt-6.3-astra") == "codex_responses"
    assert wire("openai/gpt-9") is None
    assert timeouts == []
    # A newer model is found when Hermes resolves it with a key, with one lookup for all.
    assert wire("openai/gpt-9", api_key="k") == "codex_responses"
    assert wire("unknown/model", api_key="k") is None
    assert wire("a/both", api_key="k") is None
    assert len(timeouts) == 1
    # The live catalog corrects the built-in list.
    assert wire("openai/gpt-5.6") is None
    assert mod.opengateway.fetch_models(api_key="k") == ["openai/gpt-9", "openai/gpt-5.6", "a/both"]


@pytest.mark.parametrize("loaded", [True, False])
def test_login_says_whether_the_llm_provider_loaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys, loaded: bool
):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    hermes_providers = types.ModuleType("providers")
    hermes_providers.get_provider_profile = lambda name: object() if loaded else None
    monkeypatch.setitem(sys.modules, "providers", hermes_providers)
    monkeypatch.setattr(mods["cli"], "save_api_key", lambda key, base_url=None: None)
    args = types.SimpleNamespace(og_action="login", api_key="k", no_verify=True)
    assert mods["cli"].handle_cli(args) == 0
    out = capsys.readouterr().out
    assert ("is registered automatically" in out) is loaded
    assert ("needs Hermes 1.1.0" in out) is not loaded
