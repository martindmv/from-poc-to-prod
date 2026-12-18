"""Temporal train/val/test split and Tag Vocabulary for the retraining pipeline.

Questions are ordered by post_id, which grows with creation time: the oldest go to train, the most recent to test.
The test set therefore measures what production faces, Questions asked after the training data, and it is always
more recent than what the model in production was trained on.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer

MIN_QUESTIONS_PER_TAG = 10
VAL_FRACTION = TEST_FRACTION = 0.1


@dataclass
class Split:
    post_ids: list[int]
    titles: list[str]
    tags: list[list[str]]  # every Tag of the Question, in or out of the Tag Vocabulary
    y: np.ndarray  # (n_questions, n_tags) binary matrix over the Tag Vocabulary


@dataclass
class Dataset:
    tag_vocabulary: list[str]
    train: Split
    val: Split
    test: Split

    def summary(self) -> dict:
        return {
            "tags": len(self.tag_vocabulary),
            **{f"{name}_questions": len(split.titles) for name, split in
               [("train", self.train), ("val", self.val), ("test", self.test)]},
            "test_first_post_id": int(self.test.post_ids[0]),
        }


def build_dataset(questions: pd.DataFrame, min_questions_per_tag: int = MIN_QUESTIONS_PER_TAG,
                  val_fraction: float = VAL_FRACTION, test_fraction: float = TEST_FRACTION,
                  max_train_questions: int | None = None) -> Dataset:
    """Split by post_id, then keep Tags present on at least `min_questions_per_tag` train Questions.

    With `max_train_questions`, train keeps only the most recent Questions before val; val and test do not change,
    so models trained on more or less data are scored on the same Questions.
    A Question with no Tag left in the Tag Vocabulary is dropped from its split.
    """
    questions = questions.sort_values("post_id").reset_index(drop=True)
    n = len(questions)
    n_test, n_val = round(n * test_fraction), round(n * val_fraction)
    parts = {"train": questions.iloc[: n - n_val - n_test],
             "val": questions.iloc[n - n_val - n_test: n - n_test],
             "test": questions.iloc[n - n_test:]}
    if max_train_questions is not None:
        parts["train"] = parts["train"].iloc[-max_train_questions:]

    counts = parts["train"]["tags"].explode().value_counts()
    vocab = sorted(counts[counts >= min_questions_per_tag].index)
    mlb = MultiLabelBinarizer(classes=vocab)
    known = set(vocab)

    def make_split(part: pd.DataFrame) -> Split:
        part = part[part["tags"].apply(lambda ts: any(t in known for t in ts))]
        y = mlb.fit_transform([[t for t in ts if t in known] for ts in part["tags"]])
        return Split(part["post_id"].tolist(), part["title"].tolist(), part["tags"].tolist(), y)

    return Dataset(vocab, *(make_split(parts[name]) for name in ("train", "val", "test")))
