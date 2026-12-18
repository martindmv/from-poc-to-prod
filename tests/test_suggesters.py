"""Reload the models saved by the Lab 1 notebooks (skipped if they were not trained here)."""
from pathlib import Path

import numpy as np
import pytest

from tagsuggest import BertSuggester, DataScienceSuggester, MAX_TAGS, TagSuggester, load_suggester

MODELS = Path(__file__).resolve().parent.parent / "Lab1 - PoC" / "models"


@pytest.mark.parametrize("name, cls", [("data_science", DataScienceSuggester), ("bert", BertSuggester)])
def test_load_and_suggest(name, cls):
    model_dir = MODELS / name
    if not model_dir.exists():
        pytest.skip(f"{model_dir} not trained")
    suggester = load_suggester(model_dir)
    assert isinstance(suggester, cls)

    assert "python" in suggester.suggest_tags("How do I parse JSON in Python?")
    batch = suggester.suggest_batch(["jQuery ajax call returns undefined", "Difference between struct and class in C++"])
    assert len(batch) == 2
    for suggested in batch:
        assert 1 <= len(suggested) <= MAX_TAGS
        assert all(tag in suggester.tag_vocabulary for tag, _ in suggested)
        probas = [p for _, p in suggested]
        assert probas == sorted(probas, reverse=True)


def test_load_suggester_rejects_empty_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_suggester(tmp_path)


def test_bert_without_torch_says_which_extra_to_install(tmp_path, monkeypatch):
    (tmp_path / BertSuggester.CONFIG).write_text("{}")
    monkeypatch.setitem(__import__("sys").modules, "torch", None)  # import torch now raises ImportError
    with pytest.raises(ImportError, match=r"tagsuggest\[bert\]"):
        load_suggester(tmp_path)


class ConstantSuggester(TagSuggester):
    def predict_proba(self, titles):
        return np.tile([0.6, 0.3, 0.1], (len(titles), 1))


def test_threshold_of_one_call_overrides_the_model_threshold():
    suggester = ConstantSuggester(["a", "b", "c"], threshold=0.5)
    assert suggester.suggest_tags("t") == ["a"]
    assert suggester.suggest_tags("t", threshold=0.2) == ["a", "b"]
    assert [tag for tag, _ in suggester.suggest_batch(["t"], threshold=0.05)[0]] == ["a", "b", "c"]
    assert suggester.threshold == 0.5  # unchanged
