"""Tests that replies are checked and that one account's catalog never answers for another's."""

from __future__ import annotations

import io
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from test_opengateway import _FakeResponse, _load_llm_provider, _load_plugin_modules

MODEL = "a/model"
URL_1 = "https://one.example.com/v1"
URL_2 = "https://two.example.com/v1"


def _entry(model_id: str = MODEL, *endpoints: str, window: int | None = None, efforts: Any = None, **fields: Any):
    return {
        "id": model_id,
        "status": "active",
        "endpoints": list(endpoints) or ["chat_completions"],
        "context_window": window,
        "reasoning": {"supported_efforts": efforts},
        **fields,
    }


# --- Chat: one catalog per account and address -------------------------------------------


@pytest.fixture
def accounts(monkeypatch: pytest.MonkeyPatch):
    """The LLM provider with a catalog per (address, key); ``state.key`` and ``state.url`` are the profile's."""
    mod, _ = _load_llm_provider(monkeypatch)
    state = SimpleNamespace(mod=mod, profile=mod.opengateway, catalogs={}, asked=[], key="k1", url=URL_1, fallbacks=[])

    def _open(req, timeout=None):
        account = (req.full_url.removesuffix("/models"), req.get_header("Authorization").removeprefix("Bearer "))
        state.asked.append(account)
        reply = state.catalogs[account]
        if isinstance(reply, Exception):
            raise reply
        return io.BytesIO(json.dumps(reply).encode())

    urlsec = types.ModuleType("hermes_cli.urllib_security")
    urlsec.open_credentialed_url = _open
    monkeypatch.setitem(sys.modules, "hermes_cli", types.ModuleType("hermes_cli"))
    monkeypatch.setitem(sys.modules, "hermes_cli.urllib_security", urlsec)
    monkeypatch.setattr(mod, "_get_env_prefer_dotenv", lambda name: state.key if name.endswith("API_KEY") else "")
    monkeypatch.setattr(
        mod,
        "_load_hermes_config",
        lambda: {
            "plugins": {
                "entries": {"opengateway": {"settings": {"base_url": state.url, "fallback_models": state.fallbacks}}}
            }
        },
    )
    return state


def _effort(state, effort: str, **context: Any) -> str | None:
    _, top_level = state.profile.build_api_kwargs_extras(
        reasoning_config={"enabled": True, "effort": effort}, model=MODEL, **context
    )
    return top_level.get("reasoning_effort")


@pytest.mark.parametrize("other", [(URL_1, "k2"), (URL_2, "k1")], ids=["two accounts", "two addresses"])
def test_catalog_facts_stay_with_their_account_and_address(accounts, other):
    url, key = other
    accounts.fallbacks = ["a/spare"]
    accounts.catalogs = {
        (URL_1, "k1"): {"data": [_entry(window=1000, efforts=["low"]), _entry("a/spare")]},
        other: {"data": [_entry(MODEL, "responses", window=2000, efforts=["high"]), _entry("a/spare", "responses")]},
    }
    # The second lookup follows at once: the first account's pause between lookups is not the other's.
    window = accounts.profile.live_context_length
    assert window(MODEL, api_key="k1", base_url=URL_1) == 1000
    assert window(MODEL, api_key=key, base_url=url) == 2000
    assert window(MODEL, api_key="k1", base_url=f"{URL_1}/") == 1000
    assert accounts.asked == [(URL_1, "k1"), other]

    def facts():
        return (
            accounts.profile.supported_reasoning_efforts(MODEL),
            accounts.profile.api_mode_for_model(MODEL),
            accounts.mod._fallback_models("a/chat", accounts.profile._catalog()),
            _effort(accounts, "high"),
        )

    assert facts() == (("low",), None, ["a/spare"], "low")
    # The address and key that a call names come before the profile's.
    assert _effort(accounts, "high", api_key=key, base_url=url) == "high"
    accounts.url, accounts.key = other
    assert facts() == (("high",), "codex_responses", [], "high")
    assert len(accounts.asked) == 2


def test_an_unread_account_knows_only_the_built_in_list(accounts):
    accounts.catalogs[(URL_1, "k1")] = [_entry("openai/gpt-5.6", window=5), _entry(window=5, efforts=["low"])]
    accounts.profile.fetch_models()
    assert accounts.profile.api_mode_for_model("openai/gpt-5.6") is None
    accounts.key = "k2"
    assert accounts.profile.api_mode_for_model("openai/gpt-5.6") == "codex_responses"
    assert accounts.profile.supported_reasoning_efforts(MODEL) is None
    assert _effort(accounts, "high") == "high"
    assert "k1" not in "".join(accounts.mod._catalogs)


def test_each_account_waits_out_its_own_pause_between_lookups(accounts):
    accounts.catalogs = {(URL_1, "k1"): TimeoutError("slow"), (URL_1, "k2"): [_entry(window=7)]}
    window = accounts.profile.live_context_length
    assert window(MODEL, api_key="k1") is None
    assert window(MODEL, api_key="k1") is None
    assert window(MODEL, api_key="k2") == 7
    assert accounts.asked == [(URL_1, "k1"), (URL_1, "k2")]


def test_a_new_reading_replaces_the_old_one(accounts):
    account = (URL_1, "k1")
    accounts.catalogs[account] = [_entry(window=1000, efforts=["low"]), _entry("a/gone", "responses", window=9)]
    accounts.profile.fetch_models()
    accounts.catalogs[account] = [_entry()]
    accounts.profile.fetch_models()
    catalog = accounts.profile._catalog()
    assert catalog.seen == {MODEL}
    assert (catalog.context_windows, catalog.efforts, catalog.responses_only) == ({}, {}, frozenset())


# --- Both catalog readers ----------------------------------------------------------------

NOT_CATALOGS = [{}, {"data": None}, {"data": {"id": MODEL}}, {"error": "x"}, None, "x", 1, ["x"], [{}], {"data": [{"id": 1}]}]


@pytest.mark.parametrize("wrap", [lambda items: items, lambda items: {"data": items}], ids=["list", "data"])
def test_both_readers_accept_a_list_and_an_envelope(accounts, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, wrap):
    client = _load_plugin_modules(monkeypatch, tmp_path)["client"]
    for items, ids in (([_entry(), "junk", {"id": ""}], [MODEL]), ([], [])):
        accounts.catalogs[(URL_1, "k1")] = wrap(items)
        assert accounts.profile.fetch_models() == ids
        monkeypatch.setattr(httpx, "get", lambda *a, _reply=wrap(items), **kw: _FakeResponse(json_data=_reply))
        assert [m["id"] for m in client.fetch_models("key", force=True)] == ids
        assert [m["id"] for m in client.get_cached_models("key")] == ids


@pytest.mark.parametrize("reply", NOT_CATALOGS, ids=json.dumps)
def test_a_reply_that_is_no_catalog_replaces_nothing(accounts, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reply):
    accounts.catalogs[(URL_1, "k1")] = [_entry(window=1000)]
    accounts.profile.fetch_models()
    accounts.catalogs[(URL_1, "k1")] = reply
    assert accounts.profile.fetch_models() is None
    assert accounts.profile.live_context_length(MODEL, api_key="k1") == 1000

    client = _load_plugin_modules(monkeypatch, tmp_path)["client"]
    answer = _FakeResponse(content=json.dumps(reply).encode())
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: answer)
    with pytest.raises(RuntimeError, match="unexpected response shape"):
        client.fetch_models("key")
    assert client.get_cached_models("key") is None
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _FakeResponse(json_data=[_entry()]))
    client.fetch_models("key")
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: answer)
    with pytest.raises(RuntimeError, match="unexpected response shape"):
        client.fetch_models("key", force=True)
    assert [m["id"] for m in client.get_cached_models("key")] == [MODEL]


# --- Images: which model -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("env", "picked", "configured", "named", "used"),
    [
        ("", "a/picked", "a/configured", None, "a/picked"),
        ("", " ", "a/configured", None, "a/configured"),
        ("", "a/picked", "", None, "a/picked"),
        ("a/env", "a/picked", "a/configured", None, "a/env"),
        ("a/env", "a/picked", "a/configured", " a/named ", "a/named"),
        ("", "a/picked", "a/configured", " ", "a/picked"),
        ("", "", "", None, "sionic-ai/flux-3-image-klein"),
    ],
)
def test_the_picked_image_model_wins_over_the_configured_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, env, picked, configured, named, used
):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "k")
    monkeypatch.setenv("OPENGATEWAY_IMAGE_MODEL", env)
    config = {"image_gen": {"model": picked, "opengateway": {"model": configured}}}
    monkeypatch.setattr(mods["client"], "_load_config", lambda: config)
    sent = []

    def _post(url, **request):
        sent.append(request["json"]["model"])
        return _FakeResponse(json_data={"data": [{"b64_json": "UE5H"}]})

    monkeypatch.setattr(httpx, "post", _post)
    provider = mods["providers"].OpenGatewayImageGenProvider()
    assert provider.generate("a cat", **({} if named is None else {"model": named}))["success"] is True
    assert sent == [used]


# --- Speech to text ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "heard"),
    [
        ({"text": "hi"}, "hi"),
        ({"text": ""}, ""),
        ({}, None),
        ({"text": None}, None),
        ({"text": ["hi"]}, None),
        ({"error": "x"}, None),
        (["hi"], None),
        ("hi", None),
        (None, None),
    ],
    ids=json.dumps,
)
def test_only_a_text_counts_as_a_transcript(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reply, heard):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "k")
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: _FakeResponse(content=json.dumps(reply).encode()))
    result = mods["providers"].OpenGatewayTranscriptionProvider().transcribe(str(audio))
    if heard is None:
        assert (result["success"], result["transcript"]) == (False, "")
        assert "unexpected response shape" in result["error"]
    else:
        assert result == {"success": True, "transcript": heard, "provider": "opengateway"}


# --- Embeddings --------------------------------------------------------------------------


def _vectors(*rows: tuple[Any, Any]) -> dict[str, Any]:
    return {"data": [{"index": index, "embedding": vector} for index, vector in rows]}


@pytest.fixture
def embed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """``opengateway_embed`` answered by ``replies``, one per request."""
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "k")

    def call(args: dict[str, Any], *replies: Any) -> dict[str, Any]:
        queue = list(replies)
        # json.dumps writes NaN and Infinity, which the reader takes, as it would from a server.
        monkeypatch.setattr(
            httpx, "post", lambda *a, **kw: _FakeResponse(content=json.dumps(queue.pop(0)).encode())
        )
        return json.loads(mods["tools"].handle_embed(args))

    return call


def test_vectors_are_put_in_input_order(embed):
    result = embed({"input": ["a", "b"], "include_vectors": True}, _vectors((1, [0, 1]), (0, [1.5, 0])))
    assert [item["embedding"] for item in result["embeddings"]] == [[1.5, 0.0], [0.0, 1.0]]


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        (_vectors((0, [1.0]), (0, [1.0])), "index"),
        (_vectors((1, [1.0]), (2, [1.0])), "index"),
        (_vectors((-1, [1.0]), (0, [1.0])), "index"),
        (_vectors((None, [1.0]), (1, [1.0])), "index"),
        (_vectors((False, [1.0]), (1, [1.0])), "index"),
        ({"data": [{"index": 0, "embedding": [1.0]}, "x"]}, "index"),
        (_vectors((0, [1.0])), "1 vectors for 2 inputs"),
        (_vectors((0, [1.0]), (1, [1.0, 2.0])), "different dimensions"),
        (_vectors((0, []), (1, [])), "no vector"),
        (_vectors((0, None), (1, [1.0])), "no vector"),
        (_vectors((0, [float("nan")]), (1, [1.0])), "invalid numbers"),
        (_vectors((0, [float("inf")]), (1, [1.0])), "invalid numbers"),
        (_vectors((0, [10**400]), (1, [1.0])), "invalid numbers"),
        (_vectors((0, ["1"]), (1, [1.0])), "invalid numbers"),
        (_vectors((0, [True]), (1, [1.0])), "invalid numbers"),
        ({"data": None}, "unexpected response shape"),
        ([], "unexpected response shape"),
    ],
)
def test_a_reply_without_one_sound_vector_per_input_fails(embed, tmp_path: Path, reply, error):
    saved = tmp_path / "out.json"
    result = embed({"input": ["a", "b"], "output_path": str(saved)}, reply)
    assert result["success"] is False and error in result["error"]
    assert not saved.exists()


def test_dimensions_must_match_across_requests(embed):
    first = _vectors(*((i, [1.0, 0.0]) for i in range(128)))
    result = embed({"input": ["x"] * 129}, first, _vectors((0, [1.0])))
    assert result["success"] is False and "different dimensions" in result["error"]


def test_documents_are_ranked_only_in_the_querys_dimensions(embed, tmp_path: Path):
    saved = tmp_path / "out.json"
    args = {"query": "q", "documents": ["a", "b"], "output_path": str(saved)}
    documents = _vectors((0, [1.0, 0.0]), (1, [0.0, 1.0]))
    result = embed(args, _vectors((0, [1.0, 0.0, 0.0])), documents)
    assert result["success"] is False and "3 dimensions but the documents have 2" in result["error"]
    assert not saved.exists()
    assert embed(args, _vectors((0, [0.0, 1.0])), documents)["rankings"][0]["index"] == 1


# --- Command line ------------------------------------------------------------------------


def test_chat_models_are_counted_once_on_either_endpoint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    cli = _load_plugin_modules(monkeypatch, tmp_path)["cli"]
    models = [
        _entry("a/chat"),
        _entry("a/responses", "responses"),
        _entry("a/both", "chat_completions", "responses"),
        _entry("a/paints", "chat_completions", "images_generations", modalities={"output": ["image"]}),
        _entry("a/retired", "responses", status="retired"),
        _entry("a/embeds", "embeddings"),
    ]
    lines = cli._format_status_lines(base_url=URL_1, key_source="x", models=models)
    assert "LLM chat: 3, " in lines[-1]
    assert "Image gen: 1, " in lines[-1]
    only = cli._format_status_lines(base_url=URL_1, key_source="x", models=[_entry("a/responses", "responses")])
    assert "LLM chat: 1, " in only[-1]


@pytest.mark.parametrize(
    ("models", "warning"),
    [
        (_FakeResponse(503, json_data={"error": {"code": "down", "message": "try later"}}), "HTTP 503 (down): try later"),
        (_FakeResponse(json_data={"oops": 1}), "unexpected response shape"),
        (httpx.ConnectError("no route"), "no route"),
        (_FakeResponse(json_data=[_entry()]), ""),
    ],
    ids=["refused", "malformed", "offline", "works"],
)
def test_login_warns_when_only_the_models_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys, models, warning
):
    cli = _load_plugin_modules(monkeypatch, tmp_path)["cli"]
    saved = []
    monkeypatch.setattr(cli, "save_api_key", lambda key, base_url=None: saved.append(key))

    def _get(url, **kwargs):
        if url.endswith("/credits"):
            return _FakeResponse(json_data={"balance": 1, "available_balance": 1})
        if isinstance(models, Exception):
            raise models
        return models

    monkeypatch.setattr(httpx, "get", _get)
    args = SimpleNamespace(og_action="login", api_key="secret-key", base_url=None, no_verify=False)
    assert cli.handle_cli(args) == 0
    assert saved == ["secret-key"]
    out, err = capsys.readouterr()
    assert "Balance:" in out and "secret-key" not in out + err
    assert ("LLM chat: 1" in out) is not bool(warning)
    assert err.startswith("Warning: ") and warning in err if warning else err == ""
