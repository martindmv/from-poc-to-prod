"""Train the data science models (TF-IDF + One-vs-Rest Logistic Regression) on the Hub dataset.

Same model as `Lab1 - PoC/01_data_science.ipynb`, with two production constraints:
- small coefficients are zeroed and stored sparse: with ~800 Tags and ~130k n-grams, dense coefficients weigh
  about 1 GB, while pruning |w| < 0.1 brings the model to ~25 MB with no loss on val (measured 2026-12-14);
- the scikit-learn version must be the one pinned in requirements-deploy.txt, which unpickles the model in production.
"""
import itertools
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
from joblib import parallel_config
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

from tagsuggest.evaluation import evaluate, tune_threshold
from tagsuggest.rules import tokenize
from tagsuggest.suggesters import DataScienceSuggester
from training.dataset import Dataset, build_dataset

# Measured on 2026-12-14 data: min_df=2 never won, the best C was 100 (edge of the first grid).
GRID = {"C": [10, 30, 100, 300], "ngram_range": [(1, 1), (1, 2)], "min_df": [1]}
PRUNE_BELOW = 0.1

# Models the pipeline trains: name (sub-folder in the models repo, model name in the API) -> maximum number of train
# Questions (None: all). Every model is scored on the same val and test Questions.
MODELS = {"data_science": None, "data_science_10k": 10_000}


def make_pipeline(C: float, ngram_range: tuple[int, int], min_df: int) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False,
                                  ngram_range=ngram_range, min_df=min_df, sublinear_tf=True)),
        ("clf", OneVsRestClassifier(LogisticRegression(C=C, max_iter=2000, solver="liblinear"), n_jobs=-1)),
    ])


def fit(pipeline: Pipeline, titles: list[str], y: np.ndarray) -> Pipeline:
    # Without max_nbytes=None, joblib shares the sparse matrix read-only and liblinear fails to sort its indices.
    with parallel_config(max_nbytes=None):
        return pipeline.fit(titles, y)


def prune(pipeline: Pipeline, below: float = PRUNE_BELOW) -> Pipeline:
    """Zero the coefficients smaller than `below` and store them sparse (in place)."""
    for estimator in pipeline.named_steps["clf"].estimators_:
        if hasattr(estimator, "coef_"):  # Tags with a single class in train get a constant predictor
            estimator.coef_[np.abs(estimator.coef_) < below] = 0
            estimator.sparsify()
    return pipeline


def train(ds: Dataset, grid: dict = GRID, log=print) -> tuple[Pipeline, float, dict, list[dict]]:
    """Grid search on val, then the best pipeline pruned, its threshold tuned on val. Returns (pipeline, threshold,
    best params, grid results)."""
    results = []
    for values in itertools.product(*grid.values()):
        params = dict(zip(grid, values))
        t0 = time.time()
        pipe = fit(make_pipeline(**params), ds.train.titles, ds.train.y)
        p_val = pipe.predict_proba(ds.val.titles)
        threshold = tune_threshold(ds.val.y, p_val)
        results.append({**params, "threshold": threshold, **evaluate(ds.val.y, p_val, threshold),
                        "seconds": round(time.time() - t0, 1)})
        log(results[-1])

    best = max(results, key=lambda r: r["micro_f1"])
    params = {k: best[k] for k in grid}
    pipe = prune(fit(make_pipeline(**params), ds.train.titles, ds.train.y))
    threshold = tune_threshold(ds.val.y, pipe.predict_proba(ds.val.titles))
    return pipe, threshold, params, results


def train_and_save(out: str | Path, model: str = "data_science", data_revision: str | None = None, grid: dict = GRID,
                   questions=None) -> dict:
    """Train `model` (a key of MODELS) on the Hub dataset at `data_revision` (or on `questions`), save it to `out`,
    return training_info.

    Writes model.joblib (read by tagsuggest's DataScienceSuggester), test_metrics.json and training_info.json.
    """
    if questions is None:
        from training.questions import load_questions
        questions, data_revision = load_questions(data_revision)
    max_train_questions = MODELS[model]
    ds = build_dataset(questions, max_train_questions=max_train_questions)
    print(f"Dataset for {model}:", ds.summary())

    t0 = time.time()
    pipe, threshold, params, _ = train(ds, grid)
    test_metrics = evaluate(ds.test.y, pipe.predict_proba(ds.test.titles), threshold)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / DataScienceSuggester.FILENAME
    joblib.dump({"pipeline": pipe, "tag_vocabulary": ds.tag_vocabulary, "threshold": threshold}, model_path)
    (out / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
    info = {
        "model": model,
        "max_train_questions": max_train_questions,
        "data_revision": data_revision,
        "dataset": ds.summary(),
        "params": {**params, "ngram_range": list(params["ngram_range"]), "prune_below": PRUNE_BELOW},
        "threshold": threshold,
        "test_metrics": test_metrics,
        "model_mb": round(model_path.stat().st_size / 1e6, 1),
        "training_seconds": round(time.time() - t0),
        "scikit_learn": sklearn.__version__,
        "python": platform.python_version(),
    }
    (out / "training_info.json").write_text(json.dumps(info, indent=2))
    print("Trained:", {k: info[k] for k in ("params", "threshold", "test_metrics", "model_mb", "training_seconds")})
    return info
