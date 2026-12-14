"""Metrics shared by the Lab 1 notebooks and the retraining pipeline."""
import numpy as np
from sklearn.metrics import f1_score

from tagsuggest.rules import decide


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


def align_probas(probas: np.ndarray, from_vocab: list[str], to_vocab: list[str]) -> np.ndarray:
    """Re-express a model's Tag probabilities in another Tag Vocabulary: 0 for a Tag the model does not know.

    Used to compare two models with different Tag Vocabularies on the same Questions.
    """
    probas = np.atleast_2d(probas)
    out = np.zeros((probas.shape[0], len(to_vocab)), dtype=probas.dtype)
    position = {tag: i for i, tag in enumerate(from_vocab)}
    for j, tag in enumerate(to_vocab):
        if tag in position:
            out[:, j] = probas[:, position[tag]]
    return out
