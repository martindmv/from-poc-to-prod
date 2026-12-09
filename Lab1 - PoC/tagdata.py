"""Shared data loading, Tag Vocabulary, split, decision rule and metrics for both Lab 1 models.

Both notebooks import from here so they train and evaluate on exactly the same Questions.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

# Rules needed at inference time live in the tagsuggest package (also used by serving).
from tagsuggest.rules import MAX_TAGS, MIN_TAGS, decide, to_tags, tokenize  # noqa: F401

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "stackoverflow_posts.csv"
MIN_QUESTIONS_PER_TAG = 10
SEED = 42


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

