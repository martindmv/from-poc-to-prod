"""Shared data loading, Tag Vocabulary, split, decision rule and metrics for both Lab 1 models.

Both notebooks import from here so they train and evaluate on exactly the same Questions.
"""
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "stackoverflow_posts.csv"
MIN_QUESTIONS_PER_TAG = 10
SEED = 42
MIN_TAGS, MAX_TAGS = 1, 5


# Keeps '#', '+' and a leading/inner '.', so c#, c++, .net and asp.net survive tokenisation.
TOKEN_RE = re.compile(r"\.?[\w#+]+(?:[.\-][\w#+]+)*")


def tokenize(text: str) -> list[str]:
    """Title tokenizer for the TF-IDF model (lives here so saved pipelines can be reloaded)."""
    return TOKEN_RE.findall(text.lower())


@dataclass
class Split:
    titles: list[str]
    y: np.ndarray  # (n_questions, n_tags) binary matrix


@dataclass
class Dataset:
    tag_vocabulary: list[str]
    train: Split
    val: Split
    test: Split


def load_questions(path: Path = DATA_PATH) -> pd.DataFrame:
    """One row per Question: post_id, title, tags (list of Tag names)."""
    rows = pd.read_csv(path)
    return (
        rows.sort_values(["post_id", "tag_position"])
        .groupby("post_id")
        .agg(title=("title", "first"), tags=("tag_name", list))
        .reset_index()
    )


def build_dataset(min_questions_per_tag: int = MIN_QUESTIONS_PER_TAG, seed: int = SEED) -> Dataset:
    questions = load_questions()
    counts = questions["tags"].explode().value_counts()
    vocab = set(counts[counts >= min_questions_per_tag].index)

    questions["tags"] = questions["tags"].apply(lambda ts: [t for t in ts if t in vocab])
    questions = questions[questions["tags"].str.len() > 0].reset_index(drop=True)

    mlb = MultiLabelBinarizer(classes=sorted(vocab))
    y = mlb.fit_transform(questions["tags"])
    titles = questions["title"].tolist()

    idx = np.arange(len(questions))
    idx_train, idx_rest = train_test_split(idx, test_size=0.2, random_state=seed)
    idx_val, idx_test = train_test_split(idx_rest, test_size=0.5, random_state=seed)

    def subset(ix):
        return Split([titles[i] for i in ix], y[ix])

    return Dataset(list(mlb.classes_), subset(idx_train), subset(idx_val), subset(idx_test))


def decide(probas: np.ndarray, threshold: float) -> np.ndarray:
    """Suggested Tags rule: Tags with proba >= threshold, at least MIN_TAGS and at most MAX_TAGS."""
    probas = np.atleast_2d(probas)
    order = np.argsort(-probas, axis=1)
    ranked = np.take_along_axis(probas, order, axis=1)
    keep_sorted = ranked >= threshold
    keep_sorted[:, :MIN_TAGS] = True
    keep_sorted[:, MAX_TAGS:] = False
    pred = np.zeros_like(probas, dtype=int)
    np.put_along_axis(pred, order, keep_sorted.astype(int), axis=1)
    return pred


def tune_threshold(y_true: np.ndarray, probas: np.ndarray, grid=np.arange(0.05, 0.95, 0.025)) -> float:
    """Threshold maximising micro-F1 on the given (validation) set."""
    scores = [f1_score(y_true, decide(probas, t), average="micro", zero_division=0) for t in grid]
    return round(float(grid[int(np.argmax(scores))]), 3)


def evaluate(y_true: np.ndarray, probas: np.ndarray, threshold: float, k: int = 3) -> dict:
    pred = decide(probas, threshold)
    topk = np.argsort(-probas, axis=1)[:, :k]
    hits = np.take_along_axis(y_true, topk, axis=1).sum(axis=1)
    return {
        "micro_f1": f1_score(y_true, pred, average="micro", zero_division=0),
        "macro_f1": f1_score(y_true, pred, average="macro", zero_division=0),
        f"precision@{k}": float((hits / k).mean()),
        f"recall@{k}": float((hits / y_true.sum(axis=1)).mean()),
    }


def to_tags(pred_row: np.ndarray, tag_vocabulary: list[str], probas_row: np.ndarray | None = None) -> list[str]:
    """Binary row -> list of Tag names, most probable first when probas are given."""
    ix = np.flatnonzero(pred_row)
    if probas_row is not None:
        ix = ix[np.argsort(-probas_row[ix])]
    return [tag_vocabulary[i] for i in ix]
