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
    for module in (metadata, warmer):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    state = SimpleNamespace(on=True, metadata=metadata, warmer=warmer)
    monkeypatch.setattr(prompt_cache, "enabled", lambda: state.on)
    yield state
    prompt_cache.uninstall()


def _agent(model=ECO, url=URL, why="due"):
    return SimpleNamespace(model=model, base_url=url, why=why)


def test_prices_are_read_past_the_modalities(hermes):
    with pytest.raises(TypeError):
        hermes.metadata._extract_pricing(ENTRY)
    assert prompt_cache.install() == 2
    assert hermes.metadata._extract_pricing(ENTRY) == {"prompt": PRICES["prompt"]}
    assert hermes.metadata._extract_pricing({**ENTRY, "pricing": None}) == {}
    assert hermes.metadata._extract_pricing({"prompt": "1"}) == {"prompt": "1"}


def test_idle_compaction_is_skipped_for_deepseek_on_opengateway_only(hermes):
    prompt_cache.install()
    reason = hermes.warmer._compaction_reason
    assert reason(_agent(), None, False, 0.0) == "cached_reads_cheaper"
    assert reason(_agent(why="small_context"), None) == "small_context"
    assert reason(_agent(model="z-ai/glm-5.3-flash-ultrafast"), None) == "due"
    assert reason(_agent(url="https://api.deepseek.com/v1"), None) == "due"
    assert reason(_agent(url="https://apis.opengateway.ai.evil.example/v1"), None) == "due"


def test_the_setting_turns_everything_off_at_once(hermes):
    prompt_cache.install()
    hermes.on = False
    with pytest.raises(TypeError):
        hermes.metadata._extract_pricing(ENTRY)
    assert hermes.warmer._compaction_reason(_agent(), None) == "due"


def test_installing_twice_wraps_once_and_unloading_restores(hermes):
    before = (hermes.metadata._extract_pricing, hermes.warmer._compaction_reason)
    prompt_cache.install()
    wrapped = hermes.metadata._extract_pricing
    prompt_cache.install()
    assert hermes.metadata._extract_pricing is wrapped is not before[0]
    prompt_cache.uninstall()
    assert before == (hermes.metadata._extract_pricing, hermes.warmer._compaction_reason)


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
