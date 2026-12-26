"""Tests for the prompt-cache tuning: each adapter, its off switch, its removal, and the report."""

from __future__ import annotations

import sqlite3
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prompt_cache  # noqa: E402

URL = "https://apis.opengateway.ai/v1"
ECO = "deepseek/deepseek-v4.1-flash-eco"
PRICES = {"prompt": "0.00000003", "completion": "0.00000012", "input_cache_read": "0.0000000006"}
GLM = "z-ai/glm-5.3-flash-ultrafast"
ENTRY = {"id": ECO, "modalities": {"input": ["text", "image"], "output": ["text"]}, "pricing": PRICES}


def _hermes_prices(payload):
    """Fails on a list like Hermes 1.1.1 does."""
    for mapping in (payload, *(v for v in payload.values() if isinstance(v, dict))):
        found = {k: mapping[k] for k in ("input", "prompt") if k in mapping and mapping[k] not in {None, ""}}
        if found:
            return found
    return {}


@pytest.fixture
def hermes(monkeypatch):
    """Stand-ins for the wrapped Hermes modules, with the setting in ``state.on``."""
    metadata = types.ModuleType("agent.model_metadata")
    metadata._extract_pricing = _hermes_prices
    warmer = types.ModuleType("agent.prompt_cache_lifecycle.warmer")
    warmer._compaction_reason = lambda agent, *args: agent.why
    warmer.learned_window = lambda agent, window, marked: (window, None)
    warmer.bounded_chat_replay = lambda api_kwargs, model: {**api_kwargs, "max_tokens": 1}
    for module in (metadata, warmer):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    state = SimpleNamespace(on=True, metadata=metadata, warmer=warmer)
    monkeypatch.setattr(prompt_cache, "enabled", lambda: state.on)
    yield state
    prompt_cache.uninstall()


def _agent(model=ECO, url=URL, why="due", provider="custom:x"):
    return SimpleNamespace(model=model, base_url=url, why=why, provider=provider)


def _kept_warm(hermes, agent):
    """Whether Hermes may arm keep-alives for the agent's model."""
    window, _ = hermes.warmer.learned_window(agent, (1.0, 1800.0), False)
    return window is not None


def test_prices_are_read_past_the_modalities(hermes):
    with pytest.raises(TypeError):
        hermes.metadata._extract_pricing(ENTRY)
    assert prompt_cache.install() == 4
    assert hermes.metadata._extract_pricing(ENTRY) == {"prompt": PRICES["prompt"]}
    assert hermes.metadata._extract_pricing({**ENTRY, "pricing": None}) == {}
    assert hermes.metadata._extract_pricing({"prompt": "1"}) == {"prompt": "1"}


def test_prices_are_read_for_every_model(hermes):
    prompt_cache.install()
    assert hermes.metadata._extract_pricing({**ENTRY, "id": GLM}) == {"prompt": PRICES["prompt"]}


@pytest.mark.parametrize("where", [{}, {"provider": "opengateway"}, {"provider": "opengateway", "url": "https://proxy.example/v1"}])
def test_only_deepseek_is_kept_warm(hermes, where):
    prompt_cache.install()
    for model in (ECO, "deepseek/deepseek-v4.1-flash-ultrafast", "deepseek/deepseek-v4.1-flash-autoroute"):
        assert _kept_warm(hermes, _agent(model, **where))
    for model in (GLM, "anthropic/claude-opus-5.6", "openai/gpt-5.4-mini", "other/deepseek-like", "", None):
        assert not _kept_warm(hermes, _agent(model, **where))


def test_a_model_change_in_the_middle_of_a_chat_counts_at_once(hermes):
    prompt_cache.install()
    agent = _agent()
    assert _kept_warm(hermes, agent)
    agent.model = GLM
    assert not _kept_warm(hermes, agent)
    agent.model = ECO
    assert _kept_warm(hermes, agent)


def test_other_providers_keep_their_keep_alives(hermes):
    prompt_cache.install()
    assert _kept_warm(hermes, _agent(GLM, url="https://openrouter.ai/api/v1", provider="openrouter"))
    assert _kept_warm(hermes, _agent(GLM, url="https://apis.opengateway.ai.evil.example/v1"))


def test_no_prices_when_keep_alives_cannot_be_limited(hermes, monkeypatch):
    monkeypatch.delattr(hermes.warmer, "learned_window")
    assert prompt_cache.install() == 3
    with pytest.raises(TypeError):
        hermes.metadata._extract_pricing(ENTRY)


def test_a_limit_that_hermes_loads_late_is_in_place_before_any_price(hermes, monkeypatch):
    monkeypatch.delitem(sys.modules, "agent.prompt_cache_lifecycle.warmer")
    prompt_cache.install()
    monkeypatch.setitem(sys.modules, "agent.prompt_cache_lifecycle.warmer", hermes.warmer)
    assert hermes.metadata._extract_pricing(ENTRY) == {"prompt": PRICES["prompt"]}
    assert not _kept_warm(hermes, _agent(GLM))


def test_a_keep_alive_names_no_fallback_models(hermes):
    prompt_cache.install()
    replay = hermes.warmer.bounded_chat_replay
    request = {"model": ECO, "extra_body": {"extra": {"fallbacks": [GLM]}, "user": "u"}}
    assert replay(request, ECO) == {"model": ECO, "max_tokens": 1, "extra_body": {"user": "u"}}
    assert request["extra_body"]["extra"] == {"fallbacks": [GLM]}  # the chat's own request keeps them
    both = {"extra_body": {"extra": {"fallbacks": [GLM], "other": 1}}}
    assert replay(both, ECO)["extra_body"] == {"extra": {"other": 1}}
    assert replay({"model": ECO}, ECO) == {"model": ECO, "max_tokens": 1}
    assert replay(both, GLM)["extra_body"] == both["extra_body"]


def test_idle_compaction_is_skipped_on_opengateway_only(hermes):
    prompt_cache.install()
    reason = hermes.warmer._compaction_reason
    assert reason(_agent(), None, False, 0.0) == "cached_reads_cheaper"
    assert reason(_agent(why="small_context"), None) == "small_context"
    assert reason(_agent(model=GLM), None) == "not_kept_warm"
    assert reason(_agent(url="https://api.deepseek.com/v1"), None) == "due"
    assert reason(_agent(url="https://apis.opengateway.ai.evil.example/v1"), None) == "due"


def test_the_setting_turns_everything_off_at_once(hermes):
    prompt_cache.install()
    hermes.on = False
    with pytest.raises(TypeError):
        hermes.metadata._extract_pricing(ENTRY)
    assert hermes.warmer._compaction_reason(_agent(), None) == "due"
    assert _kept_warm(hermes, _agent(GLM))
    request = {"extra_body": {"extra": {"fallbacks": [GLM]}}}
    assert hermes.warmer.bounded_chat_replay(request, ECO)["extra_body"] == request["extra_body"]


def test_installing_twice_wraps_once_and_unloading_restores(hermes):
    def functions():
        warmer = hermes.warmer
        return (hermes.metadata._extract_pricing, warmer._compaction_reason, warmer.learned_window, warmer.bounded_chat_replay)

    before = functions()
    prompt_cache.install()
    wrapped = hermes.metadata._extract_pricing
    prompt_cache.install()
    assert hermes.metadata._extract_pricing is wrapped is not before[0]
    prompt_cache.uninstall()
    assert before == functions()


def test_unloading_leaves_a_later_wrapper_alone(hermes):
    prompt_cache.install()
    other = lambda payload: {}  # noqa: E731
    hermes.metadata._extract_pricing = other
    prompt_cache.uninstall()
    assert hermes.metadata._extract_pricing is other


def test_a_missing_hermes_function_is_left_out(hermes, monkeypatch):
    monkeypatch.delitem(sys.modules, "agent.prompt_cache_lifecycle.warmer")
    assert prompt_cache.install() == 1
    monkeypatch.setitem(sys.modules, "agent.prompt_cache_lifecycle.warmer", hermes.warmer)
    prompt_cache.on_turn(session_id="x")
    assert hermes.warmer._compaction_reason(_agent(), None) == "cached_reads_cheaper"


def test_report(tmp_path, monkeypatch):
    monkeypatch.setattr(prompt_cache, "enabled", lambda: True)
    path = str(tmp_path / "state.db")
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE session_model_usage (model, billing_base_url, task, api_call_count, input_tokens, "
               "cache_read_tokens, output_tokens, last_seen)")
    now = time.time()
    db.executemany("INSERT INTO session_model_usage VALUES (?,?,?,?,?,?,?,?)", [
        (ECO, URL, "", 9, 100_000, 800_000, 1_000, now),
        (ECO, URL + "/", "cache_warm", 1, 0, 100_000, 1, now),
        (ECO, URL, "", 50, 9_999_999, 0, 0, now - 90 * 86400),
        (ECO, "https://opengateway.example/v1", "", 5, 5, 5, 5, now),
        ("x/unpriced", URL, "", 1, 10, 0, 0, now),
    ])
    db.commit()
    db.close()
    lines = prompt_cache.report_lines([ENTRY], 30, path)
    assert "90.0% of 1,000,000 input tokens cached, 10 calls (1 keep-alives)" in lines[1]
    assert "$0.0037 at today's price, $0.0301 without the cache" in lines[1]
    assert "$" not in lines[2] and "x/unpriced" in lines[2]
    assert "none | minimal, low |" in lines[3]
