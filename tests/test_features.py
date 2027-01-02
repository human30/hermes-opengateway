"""Tests for 0.4.0: fallback models, thinking levels, cost, limits, web search and retries."""

from __future__ import annotations

import asyncio
import io
import json
import sys
import time
import types
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from test_opengateway import _FakeResponse, _load_llm_provider, _load_plugin_modules

ECO = "deepseek/deepseek-v4.1-flash-eco"
LUNA = "openai/gpt-6-luna"
ULTRAFAST = "deepseek/deepseek-v4.1-flash-ultrafast"
AUTOROUTE = "deepseek/deepseek-v4.1-flash-autoroute"

CREDITS = {
    "object": "credits",
    "currency": "USD",
    "balance": 12.34,
    "credit_limit": 0.0,
    "available_balance": 12.34,
    "model_credits": [
        {"models": ["deepseek/*"], "remaining": 5.0, "expires_at": "2026-12-31T00:00:00Z"}
    ],
    "key": {
        "status": "active",
        "suspension_reason": None,
        "spending_limit": {
            "enforcement": "hard",
            "daily": None,
            "weekly": None,
            "monthly": {
                "limit": 50.0,
                "spent": 10.0,
                "remaining": 40.0,
                "resets_at": "2027-01-01T00:00:00Z",
            },
            "as_of": "2026-12-25T04:10:00Z",
        },
    },
}


def _model(model_id: str, *endpoints: str, **fields: Any) -> dict[str, Any]:
    return {
        "id": model_id,
        "status": "active",
        "endpoints": list(endpoints) or ["chat_completions"],
        **fields,
    }


@pytest.fixture
def llm(monkeypatch: pytest.MonkeyPatch):
    """The LLM provider with a key, a config the test can fill, and a fake server."""
    mod, _ = _load_llm_provider(monkeypatch)
    state = SimpleNamespace(mod=mod, profile=mod.opengateway, settings={}, replies={}, requests=[])

    class _Reply(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _open(req, timeout=None):
        state.requests.append(req.full_url)
        reply = state.replies[req.full_url.rsplit("/", 1)[-1]]
        if isinstance(reply, Exception):
            raise reply
        return _Reply(json.dumps(reply).encode())

    hermes_cli = types.ModuleType("hermes_cli")
    urlsec = types.ModuleType("hermes_cli.urllib_security")
    urlsec.open_credentialed_url = _open
    monkeypatch.setitem(sys.modules, "hermes_cli", hermes_cli)
    monkeypatch.setitem(sys.modules, "hermes_cli.urllib_security", urlsec)
    monkeypatch.setattr(
        mod,
        "_load_hermes_config",
        lambda: {"plugins": {"entries": {"opengateway": {"settings": state.settings}}}},
    )
    monkeypatch.setattr(mod, "_get_env_prefer_dotenv", lambda name: "k" if name.endswith("API_KEY") else "")
    return state


# --- Chat: catalog facts -----------------------------------------------------------------


def test_context_window_comes_from_the_catalog(llm):
    llm.replies["models"] = {
        "data": [
            _model("moonshotai/kimi-k3-ultrafast", context_window=262144),
            _model("x-ai/grok-4-1-fast", context_window=None),
        ]
    }
    window = llm.profile.live_context_length
    assert window("moonshotai/kimi-k3-ultrafast", api_key="k") == 262144
    assert window("x-ai/grok-4-1-fast", api_key="k") is None
    assert window("a/unknown", api_key="k") is None
    assert len(llm.requests) == 1


def test_autoroute_is_offered_only_when_the_key_can_use_both_tiers(llm):
    llm.replies["models"] = {"data": [_model(ULTRAFAST, context_window=900), _model("a/b")]}
    assert llm.profile.fetch_models(api_key="k") == [ULTRAFAST, "a/b"]

    llm.replies["models"]["data"].append(_model(ECO, context_window=800))
    assert llm.profile.fetch_models(api_key="k") == [ULTRAFAST, AUTOROUTE, "a/b", ECO]
    assert llm.profile.live_context_length(AUTOROUTE, api_key="k") == 800


def test_eco_is_the_model_that_hermes_offers_first(llm):
    # Hermes starts its picker on the first of these when no model is chosen yet.
    assert llm.profile.fallback_models[0] == ECO
    assert llm.profile.default_aux_model == ECO


# --- Chat: request fields ----------------------------------------------------------------


@pytest.mark.parametrize(
    "configured", [["a/x", "a/main", "a/x", "a/y", "a/z"], "a/x, a/main, a/y,, a/z"], ids=["list", "text"]
)
def test_fallback_models_are_sent_in_order_and_capped(llm, configured):
    llm.settings["fallback_models"] = configured
    assert llm.profile.build_extra_body(model="a/main", session_id="s") == {
        "extra": {"fallbacks": ["a/x", "a/y"]}
    }


def test_no_fallback_field_without_configured_models(llm):
    assert llm.profile.build_extra_body(model="a/main") == {}
    llm.settings["fallback_models"] = ["a/main"]
    assert llm.profile.build_extra_body(model="a/main") == {}


def test_fallbacks_that_do_not_serve_the_same_endpoint_are_left_out(llm):
    llm.settings["fallback_models"] = ["openai/gpt-6.3-astra", "a/image", "a/chat"]
    # Known from the built-in list before the catalog is fetched, from the catalog after.
    assert llm.profile.build_extra_body(model="a/main") == {"extra": {"fallbacks": ["a/image", "a/chat"]}}
    llm.replies["models"] = {
        "data": [_model("a/image", "images_generations"), _model("a/chat"), _model("a/only", "responses")]
    }
    llm.profile.fetch_models(api_key="k")
    assert llm.profile.build_extra_body(model="a/main") == {"extra": {"fallbacks": ["a/chat"]}}
    assert llm.profile.build_extra_body(model="a/only") == {"extra": {"fallbacks": ["openai/gpt-6.3-astra"]}}


@pytest.mark.parametrize(
    "model, reasoning, sent",
    [
        (ULTRAFAST, None, None),
        (ULTRAFAST, {"enabled": True, "effort": "high"}, "high"),
        (ULTRAFAST, {"enabled": False}, "none"),
        (ULTRAFAST, {"enabled": True}, None),
        (ULTRAFAST, {"enabled": True, "effort": "turbo"}, None),
        ("openai/gpt-4o", {"enabled": True, "effort": "high"}, None),
        ("moonshotai/kimi-k3-ultrafast", {"enabled": True, "effort": "xhigh"}, "high"),
        ("moonshotai/kimi-k3-ultrafast", {"enabled": True, "effort": "medium"}, "low"),
        # Nothing weaker to take: a stronger level than the user chose is never sent.
        ("moonshotai/kimi-k3-ultrafast", {"enabled": True, "effort": "minimal"}, None),
        ("moonshotai/kimi-k3-ultrafast", {"enabled": False}, None),
    ],
)
def test_the_chosen_thinking_level_reaches_the_request(llm, model, reasoning, sent):
    llm.replies["models"] = {
        "data": [
            _model(ULTRAFAST, reasoning={"default_effort": "high", "supported_efforts": None}),
            _model("moonshotai/kimi-k3-ultrafast", reasoning={"supported_efforts": ["max", "high", "low"]}),
        ]
    }
    llm.profile.fetch_models(api_key="k")
    body, top_level = llm.profile.build_api_kwargs_extras(
        reasoning_config=reasoning, model=model, base_url=llm.mod.DEFAULT_BASE_URL
    )
    assert body == {}
    assert top_level == ({"reasoning_effort": sent} if sent else {})
    assert llm.profile.supported_reasoning_efforts("moonshotai/kimi-k3-ultrafast") == ("max", "high", "low")
    assert llm.profile.supported_reasoning_efforts(ULTRAFAST) is None


# --- Chat: cost and account limits -------------------------------------------------------


def _stub_usage_types(monkeypatch: pytest.MonkeyPatch) -> None:
    agent = types.ModuleType("agent")
    pricing = types.ModuleType("agent.usage_pricing")
    account = types.ModuleType("agent.account_usage")
    pricing.CostResult = account.AccountUsageWindow = account.AccountUsageSnapshot = SimpleNamespace
    for name, module in (
        ("agent", agent),
        ("agent.usage_pricing", pricing),
        ("agent.account_usage", account),
    ):
        monkeypatch.setitem(sys.modules, name, module)


def test_cost_is_the_amount_opengateway_debited(llm, monkeypatch: pytest.MonkeyPatch):
    _stub_usage_types(monkeypatch)
    price = llm.profile.get_usage_cost
    cost = price(ULTRAFAST, SimpleNamespace(raw_usage={"prompt_tokens": 9, "cost": 0.000123}))
    assert (cost.amount_usd, cost.status) == (Decimal("0.000123"), "actual")
    for raw in (None, {}, {"cost": None}, {"cost": True}, {"cost": -1}, {"cost": float("nan")}, {"cost": "1"}):
        assert price(ULTRAFAST, SimpleNamespace(raw_usage=raw)) is None


def test_usage_shows_balance_credits_and_key_limits(llm, monkeypatch: pytest.MonkeyPatch):
    _stub_usage_types(monkeypatch)
    llm.replies["credits"] = CREDITS
    usage = llm.profile.fetch_account_usage(base_url="https://og.example.com")
    assert llm.requests == ["https://og.example.com/v1/credits"]
    assert [(w.label, w.used_percent, w.reset_at) for w in usage.windows] == [
        ("Monthly key limit $40.00 of $50.00", 20.0, datetime(2027, 1, 1, tzinfo=timezone.utc))
    ]
    assert usage.details == (
        "Balance: $12.34 available",
        "Credit for deepseek/*: $5.00 left, expires 2026-12-31",
    )
    assert usage.unavailable_reason is None


def test_usage_reports_a_suspended_key_and_ignores_limits_that_are_not_enforced(
    llm, monkeypatch: pytest.MonkeyPatch
):
    _stub_usage_types(monkeypatch)
    data = json.loads(json.dumps(CREDITS))
    data["available_balance"] = -0.5
    data["model_credits"] = []
    data["key"].update(status="suspended", suspension_reason="insufficient_balance")
    data["key"]["spending_limit"]["enforcement"] = "none"
    llm.replies["credits"] = data
    usage = llm.profile.fetch_account_usage(api_key="k")
    assert usage.windows == ()
    assert usage.details == ("Balance: -$0.50 available", "API key: suspended (insufficient balance)")


@pytest.mark.parametrize(
    ("full", "available", "expected"),
    [
        (50, 12.5, ("Balance $12.50 of $50.00", 75.0)),
        ("50", 12.5, ("Balance $12.50 of $50.00", 75.0)),
        (10, 12.5, ("Balance $12.50 of $10.00", 0.0)),  # More than full after a larger top-up.
        (50, 0, ("Balance $0.00 of $50.00", 100.0)),
        (50, -0.5, ("Balance -$0.50 of $50.00", 100.0)),
        (0, 12.5, None),
        (-5, 12.5, None),
        (True, 12.5, None),
        ("much", 12.5, None),
        (float("nan"), 12.5, None),
        (None, 12.5, None),
        (50, None, None),
    ],
)
def test_balance_is_a_gauge_only_against_the_amount_the_user_set(
    llm, monkeypatch: pytest.MonkeyPatch, full, available, expected
):
    _stub_usage_types(monkeypatch)
    llm.settings["full_balance_usd"] = full
    llm.replies["credits"] = {"currency": "USD", "available_balance": available}
    usage = llm.profile.fetch_account_usage(api_key="k")
    assert [(w.label, w.used_percent) for w in usage.windows] == ([expected] if expected else [])


def test_balance_gauge_stands_beside_key_limits_and_needs_dollars(llm, monkeypatch: pytest.MonkeyPatch):
    _stub_usage_types(monkeypatch)
    llm.settings["full_balance_usd"] = 24.68
    llm.replies["credits"] = CREDITS
    usage = llm.profile.fetch_account_usage(api_key="k")
    assert [(w.label, w.used_percent) for w in usage.windows] == [
        ("Balance $12.34 of $24.68", 50.0),
        ("Monthly key limit $40.00 of $50.00", 20.0),
    ]
    llm.replies["credits"] = {**CREDITS, "currency": "KRW"}
    assert len(llm.profile.fetch_account_usage(api_key="k").windows) == 1


def test_usage_says_when_the_key_is_refused(llm, monkeypatch: pytest.MonkeyPatch):
    _stub_usage_types(monkeypatch)

    def _http_error(status):
        return urllib.error.HTTPError("https://og/v1/credits", status, "no", {}, io.BytesIO(b"{}"))

    llm.replies["credits"] = _http_error(401)
    assert "HTTP 401" in llm.profile.fetch_account_usage(api_key="k").unavailable_reason
    llm.replies["credits"] = _http_error(503)
    with pytest.raises(urllib.error.HTTPError):
        llm.profile.fetch_account_usage(api_key="k")


def test_status_lists_limits_and_model_credits(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    cli = _load_plugin_modules(monkeypatch, tmp_path)["cli"]
    lines = cli._format_status_lines(base_url="https://og/v1", key_source="OPENGATEWAY_API_KEY", credits=CREDITS)
    assert (
        "  Limit:    monthly, 10.0 of 50.0 USD spent, resets 2027-01-01T00:00:00Z, requests stop at the limit"
        in lines
    )
    assert "  Credit:   5.0 USD for deepseek/*, expires 2026-12-31T00:00:00Z" in lines


# --- Web search --------------------------------------------------------------------------


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """The web search provider with a scripted server and an editable ``web`` config."""
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "k")
    config: dict[str, Any] = {"web": {"search_backend": "opengateway"}}
    monkeypatch.setattr(mods["client"], "_load_config", lambda: config)
    state = SimpleNamespace(config=config, replies=[], bodies=[], naps=[])

    def _post(url, **request):
        assert url.endswith("/v1/responses")
        state.bodies.append(json.loads(json.dumps(request["json"])))
        return state.replies.pop(0)

    monkeypatch.setattr(httpx, "post", _post)
    monkeypatch.setattr(mods["client"].time, "sleep", state.naps.append)
    state.provider = mods["web_search"].OpenGatewayWebSearchProvider()
    return state


def _reply(text: str, annotations: list[dict[str, Any]] | None = None) -> _FakeResponse:
    part = {"type": "output_text", "text": text, "annotations": annotations or []}
    return _FakeResponse(
        json_data={"output": [{"type": "web_search_call"}, {"type": "message", "content": [part]}]}
    )


def test_web_search_returns_hermes_rows(web):
    rows = [
        {"title": "A", "url": "https://a.example", "description": "first"},
        {"title": "again", "url": "https://a.example"},
        {"title": "bad", "url": "javascript:alert(1)"},
        "junk",
        {"title": "B", "url": "https://b.example", "description": None},
        {"title": "C", "url": "https://c.example"},
    ]
    web.config["web"]["opengateway"] = {"model": "openai/gpt-9", "fallbacks": ["a/x"]}
    web.replies = [_reply("Here you go:\n" + json.dumps({"results": rows}))]
    assert web.provider.search("cats", limit=2) == {
        "success": True,
        "data": {
            "web": [
                {"title": "A", "url": "https://a.example", "description": "first", "position": 1},
                {"title": "B", "url": "https://b.example", "description": "", "position": 2},
            ]
        },
    }
    body = web.bodies[0]
    assert body["model"] == "openai/gpt-9"
    assert body["tool_choice"] == "required"
    assert body["extra"] == {"fallbacks": ["a/x"]}
    assert "Query: cats" in body["input"]


def test_web_search_uses_citations_when_the_reply_is_prose(web):
    cited = [{"type": "url_citation", "url": "https://a.example", "title": "A"}]
    web.replies = [_reply("Cats are great.", cited), _reply("Cats are great.")]
    assert [r["url"] for r in web.provider.search("cats")["data"]["web"]] == ["https://a.example"]
    assert web.provider.search("cats")["success"] is False


def test_web_search_no_results_is_not_an_error(web):
    web.replies = [_reply('{"results": []}')]
    assert web.provider.search("cats") == {"success": True, "data": {"web": []}}


def test_web_search_tries_the_other_tool_name_only_when_the_first_is_refused(web):
    refused = _FakeResponse(400, json_data={"error": {"message": "Unknown tool type web_search"}})
    web.replies = [refused, _reply('{"results": []}')]
    assert web.provider.search("cats")["success"] is True
    assert [b["tools"] for b in web.bodies] == [[{"type": "web_search"}], [{"type": "web_search_preview"}]]

    web.bodies.clear()
    web.replies = [_FakeResponse(400, json_data={"error": {"message": "input too long"}})]
    assert "input too long" in web.provider.search("cats")["error"]
    assert len(web.bodies) == 1


def test_web_search_asks_eco_unless_the_config_names_another_model(web):
    web.replies = [_reply('{"results": []}') for _ in range(2)]
    assert web.provider.search("cats")["success"] is True
    web.config["web"]["opengateway"] = {"model": "openai/gpt-5.4-mini"}
    assert web.provider.search("cats")["success"] is True
    # Each model gets the tool name that OpenGateway's pages use for it.
    assert [(b["model"], b["tools"][0]["type"]) for b in web.bodies] == [
        (ECO, "web_search"),
        ("openai/gpt-5.4-mini", "web_search_preview"),
    ]


def test_web_search_moves_on_when_the_default_model_cannot_search(web):
    def refused(status: int = 400, code: str = "", message: str = "no web_search tool here") -> _FakeResponse:
        return _FakeResponse(status, json_data={"error": {"code": code, "message": message}})

    def asked() -> list[tuple[str, list[str]]]:
        found = [(b["model"], b.get("extra", {}).get("fallbacks", [])) for b in web.bodies]
        web.bodies.clear()
        return found

    found = _reply('{"results": []}')
    web.replies = [refused(), refused(), found]
    assert web.provider.search("cats")["success"] is True
    assert web.bodies[-1]["tools"] == [{"type": "web_search_preview"}]
    assert asked() == [(ECO, [LUNA]), (ECO, [LUNA]), (LUNA, [])]

    web.replies = [refused(401, "model_access_denied", "not allowed"), found]
    assert web.provider.search("cats")["success"] is True
    assert asked() == [(ECO, [LUNA]), (LUNA, [])]

    # The request itself was refused, or it may have been billed: nobody else is asked.
    for reply in (refused(400, "content_filter", "blocked"), refused(500, "overloaded", "web_search broke")):
        web.replies = [reply]
        assert web.provider.search("cats")["success"] is False
        assert asked() == [(ECO, [LUNA])]


def test_web_search_keeps_to_the_users_own_choice(web, monkeypatch: pytest.MonkeyPatch):
    def lines(**config: Any) -> list[str]:
        web.config["web"]["opengateway"] = config
        web.bodies.clear()
        web.replies = [_reply('{"results": []}')]
        assert web.provider.search("cats")["success"] is True
        (body,) = web.bodies
        return [body["model"], *body.get("extra", {}).get("fallbacks", [])]

    assert lines() == lines(model=ECO) == [ECO, LUNA]
    assert lines(fallbacks=[]) == [ECO]
    assert lines(fallbacks=["a/x"]) == [ECO, "a/x"]
    assert lines(model="a/x") == ["a/x"]

    web.config["web"]["opengateway"] = {"model": "a/x", "fallbacks": ["a/y"]}
    missing = _FakeResponse(400, json_data={"error": {"code": "model_not_found", "message": "no such model"}})
    web.replies = [missing]
    assert "no such model" in web.provider.search("cats")["error"]

    # A key that may not use the stand-in is not asked with it.
    monkeypatch.setitem(web.provider.search.__globals__, "get_cached_models", lambda: [{"id": ECO}])
    assert lines() == [ECO]


def test_web_search_is_never_picked_unless_configured(web, monkeypatch: pytest.MonkeyPatch):
    assert web.provider.is_available() is True
    web.config["web"] = {}
    assert web.provider.is_available() is False
    web.config["web"] = {"backend": "exa"}
    assert web.provider.is_available() is False
    web.config["web"] = {"backend": "opengateway"}
    assert web.provider.is_available() is True
    monkeypatch.delenv("OPENGATEWAY_API_KEY")
    assert web.provider.is_available() is False


# --- Retries and image options -----------------------------------------------------------


BUSY = {"error": {"code": "concurrency_limit_exceeded", "message": "too many"}}


def test_a_busy_gateway_is_retried_but_a_spent_budget_is_not(web):
    web.replies = [
        _FakeResponse(429, json_data=BUSY, headers={"Retry-After": "2"}),
        _FakeResponse(529, json_data={"error": {"code": "overloaded"}}, headers={"Retry-After": "600"}),
        _reply('{"results": []}'),
    ]
    assert web.provider.search("cats")["success"] is True
    assert web.naps == [2.0, 10.0]

    web.naps.clear()
    web.replies = [_FakeResponse(429, json_data={"error": {"code": "budget_exceeded", "message": "spent"}})]
    assert "spent" in web.provider.search("cats")["error"]
    assert web.naps == []

    web.replies = [_FakeResponse(429, json_data=BUSY) for _ in range(6)]  # Three for each model.
    assert "too many" in web.provider.search("cats")["error"]
    assert web.replies == []


def test_image_options_and_fallbacks_come_from_the_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "k")
    options = {
        "model": "openai/gpt-image-2",
        "background": "transparent",
        "output_format": "webp",
        "output_compression": 0,
        "moderation": "low",
        "fallbacks": ["openai/gpt-image-2", "a/x", "a/y", "a/z"],
    }
    monkeypatch.setattr(mods["client"], "_load_config", lambda: {"image_gen": {"opengateway": options}})
    sent: list[dict[str, Any]] = []

    def _post(url, **request):
        sent.append(request)
        return _FakeResponse(json_data={"data": [{"b64_json": "UE5H"}]})

    monkeypatch.setattr(httpx, "post", _post)
    provider = mods["providers"].OpenGatewayImageGenProvider()

    made = provider.generate("a cat", "square")
    assert made["image"].endswith(".webp")
    assert sent[0]["json"] == {
        "model": "openai/gpt-image-2",
        "prompt": "a cat",
        "size": "1024x1024",
        "background": "transparent",
        "output_format": "webp",
        "output_compression": 0,
        "moderation": "low",
        "extra": {"fallbacks": ["a/x", "a/y"]},
    }

    source = tmp_path / "in.png"
    source.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    assert provider.generate("a hat", "square", image_url=str(source))["success"] is True
    assert sent[1]["data"] == {
        "model": "openai/gpt-image-2",
        "prompt": "a hat",
        "size": "1024x1024",
        "background": "transparent",
        "output_format": "webp",
        "output_compression": "0",
    }


# --- The balance in Hermes Desktop's model list ------------------------------------------


@pytest.mark.parametrize(
    ("reply", "text"),
    [
        (CREDITS, "$12.34"),
        ({"available_balance": 1234.5}, "$1,234.50"),
        ({"available_balance": 0}, "$0.00"),
        ({"available_balance": -0.5}, "-$0.50"),
        ({"available_balance": 5, "currency": "KRW"}, None),
        ({"available_balance": None}, None),
        ({"available_balance": True}, None),
        ({"available_balance": "NaN"}, None),
        ({}, None),
        ([], None),
        (urllib.error.HTTPError("u", 401, "no", {}, None), None),
        (TimeoutError("slow"), None),
    ],
)
def test_the_balance_is_an_amount_or_nothing(llm, reply, text):
    llm.replies["credits"] = reply
    assert llm.profile.balance_text() == text


def test_a_balance_is_reused_for_a_short_time_and_a_failed_read_clears_it(llm, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(llm.mod.time, "monotonic", lambda: now[0])
    llm.replies["credits"] = CREDITS
    assert [llm.profile.balance_text() for _ in range(3)] == ["$12.34"] * 3
    assert len(llm.requests) == 1

    now[0] += llm.mod.BALANCE_TTL_S
    llm.replies["credits"] = TimeoutError("slow")
    assert llm.profile.balance_text() is None
    assert llm.profile.balance_text() is None
    assert len(llm.requests) == 2


def test_each_key_has_its_own_balance_and_no_key_asks_nothing(llm, monkeypatch, caplog):
    key = ["first-key"]
    monkeypatch.setattr(
        llm.mod, "_get_env_prefer_dotenv", lambda name: key[0] if name.endswith("API_KEY") else ""
    )
    llm.replies["credits"] = CREDITS
    assert llm.profile.balance_text() == "$12.34"

    key[0] = "second-key"
    llm.replies["credits"] = {"available_balance": 3}
    assert llm.profile.balance_text() == "$3.00"
    key[0] = "first-key"
    assert llm.profile.balance_text() == "$12.34"

    key[0] = ""
    assert llm.profile.balance_text() is None
    assert len(llm.requests) == 2
    assert not any("key" in str(entry) for entry in llm.mod._balances)
    assert "first-key" not in caplog.text


# --- Discounts and changing prices -------------------------------------------------------

SANTA = "deepseek/deepseek-v4.1-flash-santa"
NOW = 1_798_225_000  # 2026-12-25 18:56:40 UTC, in seconds.


def _at(text: str) -> int:
    return round(datetime.fromisoformat(text).timestamp() * 1000)


# Taken from GET /v1/models on 2026-12-25.
PRICING = {
    ULTRAFAST: {
        "prompt": "0.00000018",
        "completion": "0.00000072",
        "input_cache_read": "0.0000000036",
        "list": {"prompt": "0.0000006", "completion": "0.0000024", "input_cache_read": "0.000000012"},
        "discount_percent": "70",
        "source": "SCHEDULE_FIXED",
        "team_discount_stackable": True,
        "until": "2026-12-28T01:00:00Z",
        "next": {
            "at": "2026-12-28T01:00:00Z",
            "until": "2026-12-28T04:00:00Z",
            "prompt": "0.00000036",
            "completion": "0.00000144",
            "input_cache_read": "0.0000000072",
            "discount_percent": "40",
            "source": "SCHEDULE_FIXED",
            "team_discount_stackable": True,
        },
    },
    SANTA: {
        "prompt": "0.000000003",
        "completion": "0.000000012",
        "list": {"prompt": "0.0000003", "completion": "0.0000012"},
        "discount_percent": "99",
        "source": "MODEL_PERCENT",
        "until": "2026-12-27T15:00:00Z",
        "next": {
            "at": "2026-12-27T15:00:00Z",
            "prompt": "0.0000003",
            "completion": "0.0000012",
            "source": "LIST",
        },
    },
    ECO: {
        "prompt": "0.00000003",
        "completion": "0.00000012",
        "list": {"prompt": "0.0000003", "completion": "0.0000012"},
        "discount_percent": "90",
        "source": "SCHEDULE_PERCENT",
    },
    "openai/gpt-5.4-mini": {
        "prompt": "0.00000075",
        "completion": "0.0000045",
        "list": {"prompt": "0.00000075", "completion": "0.0000045"},
        "source": "LIST",
    },
}


def _catalog(pricing: dict[str, Any]) -> dict[str, Any]:
    return {"data": [_model(model, pricing=price) for model, price in pricing.items()]}


def _phase(price: str, percent: Any = None, was: str = "", cache: str | None = None, at: Any = None, until: Any = None):
    """One entry of what the Desktop half is sent, from ``input/output`` texts."""
    pricing: dict[str, Any] = dict(zip(("input", "output"), price.split("/")), cache=cache, free=False)
    if percent:
        pricing["discount_percent"] = percent
    if was:
        pricing.update(zip(("was_input", "was_output"), was.split("/")))
    return {"from": at, "until": until, "pricing": pricing}


def test_the_desktop_gets_every_chat_models_price_with_its_times(llm):
    llm.replies["models"] = _catalog({**PRICING, "a/free": {"prompt": "0", "completion": "0"}})
    llm.replies["models"]["data"] += [
        _model("sionic-ai/decider-4b", "decisions", pricing=PRICING[ECO]),
        {**_model("a/gone", pricing=PRICING[ECO]), "status": "retired"},
    ]
    reply = llm.profile.model_prices()
    assert reply["age_ms"] < 1000
    change, back, end = map(_at, ("2026-12-28T01:00:00Z", "2026-12-28T04:00:00Z", "2026-12-27T15:00:00Z"))
    assert reply["prices"].pop("a/free")[0]["pricing"]["free"] is True
    assert reply["prices"] == {
        ULTRAFAST: [
            _phase("$0.18/$0.72", 70, "$0.60/$2.40", "$0.0036", until=change),
            _phase("$0.36/$1.44", 40, "$0.60/$2.40", "$0.0072", at=change, until=back),
        ],
        SANTA: [_phase("$0.003/$0.012", 99, "$0.30/$1.20", until=end), _phase("$0.30/$1.20", at=end)],
        ECO: [_phase("$0.03/$0.12", 90, "$0.30/$1.20")],
        "openai/gpt-5.4-mini": [_phase("$0.75/$4.50")],
    }


@pytest.mark.parametrize(
    ("per_token", "text"),
    [
        ("0.000001188", "$1.19"),
        ("0.000003", "$3.00"),
        ("0.0000012", "$1.20"),
        ("0.000000105", "$0.105"),
        ("0.0000000036", "$0.0036"),
        ("0.00000099999", "$1.00"),
        (0.0000006, "$0.60"),
        ("0.00015", "$150.00"),
        ("0", "$0.00"),
        ("-0.000001", None),
        ("NaN", None),
        ("Infinity", None),
        ("1e-999999", None),
        ("1e999999", None),
        ("free", None),
        ("", None),
        (None, None),
        (True, None),
        ({}, None),
    ],
)
def test_a_price_is_read_per_million_tokens(llm, per_token, text):
    assert llm.mod._per_million(per_token) == text


@pytest.mark.parametrize(
    ("change", "phases"),
    [
        ({"prompt": None}, None),
        ({"completion": "?"}, None),
        ({"input_cache_read": "?"}, [_phase("$0.03/$0.12", 90, "$0.30/$1.20")]),
        ({"discount_percent": None}, [_phase("$0.03/$0.12")]),
        ({"discount_percent": "0"}, [_phase("$0.03/$0.12")]),
        ({"discount_percent": "-20"}, [_phase("$0.03/$0.12")]),
        ({"discount_percent": "250"}, [_phase("$0.03/$0.12")]),
        ({"discount_percent": 10**400}, [_phase("$0.03/$0.12")]),
        ({"discount_percent": "NaN"}, [_phase("$0.03/$0.12")]),
        ({"discount_percent": 33.333}, [_phase("$0.03/$0.12", 33.3, "$0.30/$1.20")]),
        ({"until": "soon", "next": "later"}, [_phase("$0.03/$0.12", 90, "$0.30/$1.20")]),
        (
            {"next": {"at": "2026-12-28T01:00:00Z"}},
            [_phase("$0.03/$0.12", 90, "$0.30/$1.20", until=_at("2026-12-28T01:00:00Z"))],
        ),
        ({"list": None}, [_phase("$0.03/$0.12", 90)]),
    ],
)
def test_an_odd_price_field_is_left_out_and_the_model_stays(llm, change, phases):
    llm.replies["models"] = _catalog({ECO: {**PRICING[ECO], **change}, "a/b": "free", "a/c": None, "a/d": []})
    assert llm.profile.model_prices()["prices"] == ({ECO: phases} if phases else {})
    assert llm.profile.fetch_models(api_key="k") == [ECO, "a/b", "a/c", "a/d"]


def test_a_chat_model_that_makes_images_is_not_free_at_zero_per_token(llm):
    free = {"prompt": "0", "completion": "0"}
    llm.replies["models"] = {
        "data": [
            _model("a/chat", pricing=free, modalities={"output": ["text"]}),
            _model("a/paint", pricing=free, modalities={"output": ["text", "image"]}),
            _model("a/paid", pricing=PRICING[ECO], modalities={"output": ["text", "image"]}),
        ]
    }
    prices = llm.profile.model_prices()["prices"]
    assert {model: phases[0]["pricing"]["free"] for model, phases in prices.items()} == {"a/chat": True, "a/paid": False}


def test_a_price_that_breaks_the_reader_does_not_break_the_model_list(llm, monkeypatch):
    monkeypatch.setattr(llm.mod, "_price_phases", lambda pricing: 1 / 0)
    llm.replies["models"] = _catalog(PRICING)
    assert ECO in llm.profile.fetch_models(api_key="k")
    assert llm.profile.model_prices() is None


def test_prices_share_one_read_with_the_model_list_and_a_failed_read_clears_them(llm, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(llm.mod.time, "monotonic", lambda: now[0])
    llm.replies["models"] = _catalog(PRICING)
    llm.profile.fetch_models(api_key="k")
    now[0] += llm.mod.PRICES_TTL_S - 1
    assert llm.profile.model_prices()["age_ms"] == 44_000
    assert len(llm.requests) == 1

    now[0] += 1
    assert llm.profile.model_prices()["age_ms"] == 0
    assert len(llm.requests) == 2

    now[0] += llm.mod.PRICES_TTL_S
    llm.replies["models"] = TimeoutError("slow")
    assert llm.profile.model_prices() is None
    assert llm.profile.model_prices() is None
    assert llm.profile.price_lines() is None
    assert len(llm.requests) == 3


def test_windows_that_ask_together_cause_one_read(llm, monkeypatch):
    llm.replies["models"] = _catalog(PRICING)
    read = llm.profile.fetch_models

    def _slow(**kwargs):
        time.sleep(0.05)
        return read(**kwargs)

    monkeypatch.setattr(llm.profile, "fetch_models", _slow)
    with ThreadPoolExecutor(4) as pool:
        replies = [job.result()["prices"] for job in [pool.submit(llm.profile.model_prices) for _ in range(4)]]
    assert len(llm.requests) == 1
    assert all(ECO in reply for reply in replies)


def test_each_key_has_its_own_prices_and_no_key_asks_nothing(llm, monkeypatch):
    key = ["first-key"]
    monkeypatch.setattr(
        llm.mod, "_get_env_prefer_dotenv", lambda name: key[0] if name.endswith("API_KEY") else ""
    )
    llm.replies["models"] = _catalog(PRICING)
    assert ECO in llm.profile.model_prices()["prices"]
    key[0] = "second-key"
    llm.replies["models"] = _catalog({})
    assert llm.profile.model_prices()["prices"] == {}
    key[0] = ""
    assert llm.profile.model_prices() is None
    assert len(llm.requests) == 2
    assert not any("key" in str(entry) for entry in llm.mod._prices)


@pytest.fixture
def seoul():
    if not hasattr(time, "tzset"):
        pytest.skip("this system cannot change its time zone")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TZ", "Asia/Seoul")
        time.tzset()
        yield
    time.tzset()


def test_the_prices_command_names_the_next_change(llm, seoul, monkeypatch, tmp_path, capsys):
    clock = [NOW]

    class _Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromtimestamp(clock[0], tz)

    monkeypatch.setattr(llm.mod, "datetime", _Clock)
    mods = _load_plugin_modules(monkeypatch, tmp_path)
    providers = types.ModuleType("providers")
    providers.get_provider_profile = lambda name: llm.profile
    monkeypatch.setitem(sys.modules, "providers", providers)
    llm.replies["models"] = _catalog(PRICING)

    assert mods["cli"].handle_cli(SimpleNamespace(og_action="prices")) == 0
    shown = capsys.readouterr().out.splitlines()
    assert shown[0].startswith("OpenGateway prices that change")
    assert [line.split() for line in shown[1:]] == [
        f"{ULTRAFAST} -70% $0.18/$0.72, list $0.60/$2.40, until Dec 28 10:00 KST, then -40% $0.36/$1.44".split(),
        f"{SANTA} -99% $0.003/$0.012, list $0.30/$1.20, until Dec 28 00:00 KST, then $0.30/$1.20".split(),
        f"{ECO} -90% $0.03/$0.12, list $0.30/$1.20".split(),
    ]
    assert mods["cli"].handle_slash_command(" Prices ") == "\n".join(shown)

    # Each change is applied on time, also to a list that was read before it.
    clock[0] = _at("2026-12-28T01:00:00Z") / 1000
    later = mods["cli"].handle_slash_command("prices").splitlines()
    assert [line.split() for line in later[1:]] == [
        f"{ULTRAFAST} -40% $0.36/$1.44, list $0.60/$2.40, until Dec 28 13:00 KST".split(),
        f"{ECO} -90% $0.03/$0.12, list $0.30/$1.20".split(),
    ]

    llm.mod._prices.clear()
    llm.replies["models"] = _catalog({})
    assert "No chat model" in mods["cli"].handle_slash_command("prices")
    llm.mod._prices.clear()
    llm.replies["models"] = TimeoutError("slow")
    assert "could not be read" in mods["cli"].handle_slash_command("prices")
    providers.get_provider_profile = lambda name: None
    assert "needs Hermes 1.1.0" in mods["cli"].handle_slash_command("prices")


def _load_route(monkeypatch, profile):
    """``dashboard/plugin_api.py`` with a stand-in for FastAPI, which CI does not install."""
    routes = {}

    class _Router:
        def get(self, path):
            return lambda handler: routes.setdefault(path, handler)

    fastapi = types.ModuleType("fastapi")
    fastapi.APIRouter = _Router
    providers = types.ModuleType("providers")
    providers.get_provider_profile = lambda name: profile if name == "opengateway" else None
    monkeypatch.setitem(sys.modules, "fastapi", fastapi)
    monkeypatch.setitem(sys.modules, "providers", providers)
    source = Path(__file__).resolve().parents[1] / "dashboard" / "plugin_api.py"
    exec(compile(source.read_text(), str(source), "exec"), {"__name__": "opengateway_plugin_api"})
    return routes


def test_the_desktop_routes_answer_with_amounts_only(monkeypatch, caplog):
    caplog.set_level("DEBUG")
    prices = {"age_ms": 5, "prices": {ECO: [_phase("$0.03/$0.12", 90)]}}
    routes = _load_route(monkeypatch, SimpleNamespace(balance_text=lambda: "$12.34", model_prices=lambda: prices))
    assert asyncio.run(routes["/balance"]()) == {"balance": "$12.34"}
    assert asyncio.run(routes["/prices"]()) == prices

    def _broken():
        raise RuntimeError("Bearer secret-key")

    for profile in (
        SimpleNamespace(balance_text=_broken, model_prices=_broken),
        SimpleNamespace(balance_text=lambda: None, model_prices=lambda: None),
        None,
    ):
        routes = _load_route(monkeypatch, profile)
        assert asyncio.run(routes["/balance"]()) == {"balance": None}
        assert asyncio.run(routes["/prices"]()) == {"prices": None}
    assert "secret-key" not in caplog.text


def test_every_part_has_the_same_name_and_version():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "dashboard" / "manifest.json").read_text())
    desktop = (root / "desktop" / "plugin.js").read_text()
    plugin = (root / "plugin.yaml").read_text().splitlines()
    assert "name: opengateway" in plugin
    assert manifest["name"] == "opengateway"
    assert "id: 'opengateway'" in desktop
    assert f"version: {manifest['version']}" in plugin
    assert f"version: '{manifest['version']}'" in desktop
    assert f"version: {manifest['version']}" in (root / "llm_provider" / "plugin.yaml").read_text().splitlines()
    for part in (manifest["api"], manifest["entry"]):
        assert (root / "dashboard" / part).is_file()
