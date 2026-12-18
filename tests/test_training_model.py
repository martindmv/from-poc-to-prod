import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tagsuggest import TagSuggester, load_suggester
from training import promotion
from training.__main__ import MODEL_NAMES
from training.data_science import MODELS, train_and_save
from training.promotion import (Decision, decide_promotion, read_models_revision, read_training_info, render_report,
                                score_on_union, set_models_revision)

TOPICS = {"python": "pandas dataframe list dict", "java": "spring maven jvm class", "rust": "cargo borrow trait crate"}


def synthetic_questions(n=300, seed=0):
    rng = np.random.default_rng(seed)
    records = []
    for pid in range(n):
        tag = list(TOPICS)[pid % 3]
        words = rng.choice(TOPICS[tag].split(), size=3)
        records.append({"post_id": pid, "title": f"{tag} {' '.join(words)} question", "tags": [tag],
                        "creation_date": pd.NA})
    return pd.DataFrame(records)


def test_train_and_save_writes_a_loadable_pruned_model(tmp_path):
    info = train_and_save(tmp_path, data_revision="abc", grid=GRID, questions=synthetic_questions())

    suggester = load_suggester(tmp_path)
    assert suggester.tag_vocabulary == ["java", "python", "rust"]
    assert suggester.suggest_tags("rust cargo borrow question") == ["rust"]
    assert info["data_revision"] == "abc" and info["test_metrics"]["micro_f1"] > 0.9
    assert json.loads((tmp_path / "training_info.json").read_text())["params"]["prune_below"] > 0
    assert all(hasattr(e.coef_, "toarray") for e in suggester.pipeline.named_steps["clf"].estimators_)


GRID = {"C": [10], "ngram_range": [(1, 1)], "min_df": [1]}


def test_cli_model_names_match_the_trained_models():
    assert MODEL_NAMES == list(MODELS)


def test_capped_model_trains_on_the_most_recent_questions(tmp_path, monkeypatch):
    monkeypatch.setitem(MODELS, "data_science_10k", 60)
    info = train_and_save(tmp_path, model="data_science_10k", data_revision="abc", grid=GRID,
                          questions=synthetic_questions())
    assert info["model"] == "data_science_10k" and info["max_train_questions"] == 60
    assert info["dataset"]["train_questions"] == 60 and info["dataset"]["test_questions"] == 30
    assert read_training_info(tmp_path)["model"] == "data_science_10k"


def test_training_info_without_model_is_the_full_data_science(tmp_path):
    (tmp_path / "training_info.json").write_text(json.dumps({"data_revision": "abc"}))
    assert read_training_info(tmp_path) == {"model": "data_science", "max_train_questions": None, "data_revision": "abc"}


def test_compare_promotes_a_model_with_no_version_in_production(tmp_path, monkeypatch):
    monkeypatch.setitem(MODELS, "data_science_10k", 60)
    questions = synthetic_questions()
    train_and_save(tmp_path, model="data_science_10k", data_revision="abc", grid=GRID, questions=questions)
    monkeypatch.setattr("training.questions.load_questions", lambda revision: (questions, revision))
    asked = []
    monkeypatch.setattr(promotion, "download_champion", lambda revision, model: asked.append((revision, model)))

    decision, report = promotion.compare(tmp_path, champion_revision="0123456789abcdef")
    assert asked == [("0123456789abcdef", "data_science_10k")]
    assert decision.promote and decision.champion is None and decision.model == "data_science_10k"
    assert "`data_science_10k`" in report and "En production" not in report


def test_publish_uploads_every_model_in_one_commit(tmp_path, monkeypatch):
    for model in MODEL_NAMES:
        (tmp_path / model).mkdir()
        (tmp_path / model / "model.joblib").write_bytes(b"x")
        (tmp_path / model / "training_info.json").write_text(json.dumps(
            {"model": model, "data_revision": "abcdef0123456", "test_metrics": {"micro_f1": 0.4}}))
    commits = []

    class FakeApi:
        def create_commit(self, repo_id, operations, commit_message):
            commits.append(([o.path_in_repo for o in operations], commit_message))
            return type("Commit", (), {"oid": "f00"})()
    monkeypatch.setattr("huggingface_hub.HfApi", FakeApi)

    assert promotion.publish([tmp_path / m for m in MODEL_NAMES]) == "f00"
    assert len(commits) == 1
    assert sorted(commits[0][0]) == ["data_science/model.joblib", "data_science/training_info.json",
                                     "data_science_10k/model.joblib", "data_science_10k/training_info.json"]
    assert "abcdef0123" in commits[0][1]


class FixedSuggester(TagSuggester):
    def __init__(self, tag_vocabulary, probas, threshold=0.5):
        super().__init__(tag_vocabulary, threshold)
        self.probas = np.array(probas)

    def predict_proba(self, titles):
        return self.probas


def test_score_on_union_does_not_reward_a_model_for_ignoring_tags():
    tags = [["python", "new-tag"], ["java"]]
    old = FixedSuggester(["java", "python"], [[0.1, 0.9], [0.9, 0.1]])  # does not know new-tag
    new = FixedSuggester(["java", "new-tag", "python"], [[0.1, 0.9, 0.9], [0.9, 0.1, 0.1]])
    scores = score_on_union({"old": old, "new": new}, ["t1", "t2"], tags)
    assert scores["new"]["micro_f1"] == pytest.approx(1.0)
    assert scores["old"]["micro_f1"] < 1.0  # it misses new-tag, which counts against it


@pytest.mark.parametrize("champion, challenger, size, promote", [
    (0.40, 0.42, 30, True),
    (0.40, 0.40, 30, False),  # a tie keeps the model in production
    (0.40, 0.38, 30, False),
    (0.40, 0.50, 150, False),  # too large for Render
    (None, 0.30, 30, True),  # no version of this model in production yet
    (None, 0.30, 150, False),
])
def test_decide_promotion(champion, challenger, size, promote):
    champion = None if champion is None else {"micro_f1": champion}
    assert decide_promotion(champion, {"micro_f1": challenger}, size, max_size_mb=100)[0] is promote


def test_report_compares_with_production():
    info = {"dataset": {"test_questions": 10, "test_first_post_id": 5, "train_questions": 80, "val_questions": 10,
                        "tags": 3}, "params": {"C": 10, "ngram_range": [1, 1], "min_df": 1}, "threshold": 0.1,
            "data_revision": "abcdef0123456", "model_mb": 1.0, "training_seconds": 3, "scikit_learn": "1.9.1"}
    decision = Decision("data_science", True, "Mieux", {"micro_f1": 0.4}, {"micro_f1": 0.5})
    assert "| micro_f1 | 0.4000 | 0.5000 | +0.1000 |" in render_report(decision, info, "0123456789abcdef")


def test_set_models_revision_rewrites_only_the_pinned_sha(tmp_path):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM x\nARG MODELS_REPO=a/b\nARG MODELS_REVISION=7ee7a9a\nRUN echo ${MODELS_REVISION}\n")
    assert read_models_revision(dockerfile) == "7ee7a9a"
    set_models_revision(dockerfile, "0123abc")
    assert dockerfile.read_text() == "FROM x\nARG MODELS_REPO=a/b\nARG MODELS_REVISION=0123abc\nRUN echo ${MODELS_REVISION}\n"


def test_read_models_revision_of_the_real_dockerfile():
    assert len(read_models_revision(Path(__file__).resolve().parent.parent / "Dockerfile")) == 40
