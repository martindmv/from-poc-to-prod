import numpy as np
import pytest

from tagsuggest.evaluation import align_probas, evaluate, tune_threshold


def test_align_probas_moves_columns_and_zeroes_unknown_tags():
    probas = np.array([[0.1, 0.9], [0.7, 0.2]])
    aligned = align_probas(probas, ["java", "python"], ["python", "rust", "java"])
    assert aligned.tolist() == [[0.9, 0.0, 0.1], [0.2, 0.0, 0.7]]


def test_align_probas_drops_tags_missing_from_target():
    assert align_probas(np.array([[0.3, 0.6]]), ["a", "b"], ["b"]).tolist() == [[0.6]]


def test_evaluate_perfect_predictions():
    y = np.array([[1, 0, 0], [0, 1, 1]])
    probas = y * 0.9 + 0.05
    metrics = evaluate(y, probas, threshold=0.5)
    assert metrics["micro_f1"] == pytest.approx(1.0)
    assert metrics["recall@3"] == pytest.approx(1.0)


def test_tune_threshold_picks_a_threshold_between_positives_and_negatives():
    y = np.array([[1, 0], [0, 1], [1, 1]])
    probas = np.where(y == 1, 0.4, 0.16)
    assert 0.16 < tune_threshold(y, probas) <= 0.4
