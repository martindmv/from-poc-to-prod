"""Run the Streamlit script headless with streamlit.testing (API calls faked)."""
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from tagsuggest.client import ApiError, TagSuggestClient

UI = str(Path(__file__).resolve().parent.parent / "tagsuggest" / "ui.py")
HEALTH = {"status": "ok", "models": ["data_science", "bert"], "default_model": "data_science",
          "thresholds": {"data_science": 0.05, "bert": 0.225}}


@pytest.fixture(autouse=True)
def clear_cache():
    st.cache_resource.clear()


@pytest.fixture
def fake_api(monkeypatch):
    calls = []
    monkeypatch.setattr(TagSuggestClient, "health", lambda self: HEALTH)

    def suggest(self, title, model=None, threshold=None):
        calls.append((title, model, threshold))
        if title == "boom":
            raise ApiError("Erreur 422 : title : too long")
        return {"model": model, "title": title, "tags": [{"tag": "python", "probability": 0.9},
                                                          {"tag": "json", "probability": 0.4}]}
    monkeypatch.setattr(TagSuggestClient, "suggest", suggest)
    return calls


def test_shows_error_when_api_is_down(monkeypatch):
    monkeypatch.setenv("TAGSUGGEST_API_URL", "http://127.0.0.1:9")
    at = AppTest.from_file(UI, default_timeout=30).run()
    assert "Impossible de joindre l'API" in at.error[0].value
    assert not at.tabs  # nothing else is rendered


def test_single_title(fake_api):
    at = AppTest.from_file(UI, default_timeout=30).run()
    assert at.sidebar.radio[0].value == "data_science"
    at.sidebar.radio[0].set_value("bert")
    at.text_input[0].input("How do I parse JSON in Python?")
    at.button[0].click()
    at.run()
    assert not at.exception
    assert fake_api == [("How do I parse JSON in Python?", "bert", 0.225)]
    assert at.dataframe[0].value["tag"].tolist() == ["python", "json"]


def submit(at, title="Python"):
    at.text_input[0].input(title)
    at.button(key="FormSubmitter:single-Suggérer les Tags").click()
    at.run()


def test_threshold_starts_at_each_model_threshold_and_is_sent(fake_api):
    at = AppTest.from_file(UI, default_timeout=30).run()
    assert at.sidebar.slider[0].value == 0.05
    assert at.button(key="reset_threshold").disabled
    at.sidebar.slider[0].set_value(0.3).run()
    submit(at)
    assert fake_api[-1] == ("Python", "data_science", 0.3)

    # Changing model goes back to that model's Threshold
    at.sidebar.radio[0].set_value("bert").run()
    assert at.sidebar.slider[0].value == 0.225
    at.sidebar.radio[0].set_value("data_science").run()
    assert at.sidebar.slider[0].value == 0.05


def test_reset_threshold(fake_api):
    at = AppTest.from_file(UI, default_timeout=30).run()
    at.sidebar.slider[0].set_value(0.3).run()
    at.button(key="reset_threshold").click().run()
    assert at.sidebar.slider[0].value == 0.05
    assert at.button(key="reset_threshold").disabled


def test_api_error_is_shown(fake_api):
    at = AppTest.from_file(UI, default_timeout=30).run()
    at.text_input[0].input("boom")
    at.button[0].click()
    at.run()
    assert "too long" in at.error[0].value


def test_empty_title_is_not_sent(fake_api):
    at = AppTest.from_file(UI, default_timeout=30).run()
    at.button[0].click()
    at.run()
    assert fake_api == []
    assert at.warning



@pytest.mark.parametrize("show, shown", [(None, True), ("0", False)])
def test_api_url_in_sidebar(fake_api, monkeypatch, show, shown):
    """tagsuggest.serve hides it: its API is internal, so the URL would point to the visitor's machine."""
    if show is not None:
        monkeypatch.setenv("TAGSUGGEST_SHOW_API_URL", show)
    at = AppTest.from_file(UI, default_timeout=30).run()
    assert any("API :" in c.value for c in at.sidebar.caption) is shown
