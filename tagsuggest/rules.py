"""Inference-time rules shared by training (Lab 1 notebooks) and serving."""
import re

import numpy as np

MIN_TAGS, MAX_TAGS = 1, 5

# Keeps '#', '+' and a leading/inner '.', so c#, c++, .net and asp.net survive tokenisation.
TOKEN_RE = re.compile(r"\.?[\w#+]+(?:[.\-][\w#+]+)*")


def tokenize(text: str) -> list[str]:
    """Title tokenizer for the TF-IDF model. Saved pipelines reference it, so it must stay importable here."""
    return TOKEN_RE.findall(text.lower())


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


def to_tags(pred_row: np.ndarray, tag_vocabulary: list[str], probas_row: np.ndarray | None = None) -> list[str]:
    """Binary row -> list of Tag names, most probable first when probas are given."""
    ix = np.flatnonzero(pred_row)
    if probas_row is not None:
        ix = ix[np.argsort(-probas_row[ix])]
    return [tag_vocabulary[i] for i in ix]
