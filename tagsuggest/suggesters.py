"""Load a saved model and suggest Tags, with the same interface for both Lab 1 models."""
import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from tagsuggest.rules import decide


class TagSuggester(ABC):
    """A saved model plus its Tag Vocabulary and default Threshold."""

    def __init__(self, tag_vocabulary: list[str], threshold: float):
        self.tag_vocabulary = list(tag_vocabulary)
        self.threshold = float(threshold)

    @abstractmethod
    def predict_proba(self, titles: list[str]) -> np.ndarray:
        """(n_titles, n_tags) probability of each Tag."""

    def suggest_batch(self, titles: list[str], threshold: float | None = None) -> list[list[tuple[str, float]]]:
        """Suggested Tags with their probability, most probable first, for each Title.

        `threshold` replaces the model's own Threshold (tuned on val) for this call.
        """
        if not titles:
            return []
        probas = self.predict_proba(list(titles))
        pred = decide(probas, self.threshold if threshold is None else threshold)
        out = []
        for p_row, keep in zip(probas, pred):
            ix = np.flatnonzero(keep)
            ix = ix[np.argsort(-p_row[ix])]
            out.append([(self.tag_vocabulary[i], float(p_row[i])) for i in ix])
        return out

    def suggest_tags(self, title: str, threshold: float | None = None) -> list[str]:
        return [tag for tag, _ in self.suggest_batch([title], threshold)[0]]


class DataScienceSuggester(TagSuggester):
    """TF-IDF + One-vs-Rest Logistic Regression, saved as `model.joblib`."""

    FILENAME = "model.joblib"

    def __init__(self, pipeline, tag_vocabulary: list[str], threshold: float):
        super().__init__(tag_vocabulary, threshold)
        self.pipeline = pipeline

    @classmethod
    def load(cls, model_dir: str | Path) -> "DataScienceSuggester":
        import joblib

        saved = joblib.load(Path(model_dir) / cls.FILENAME)
        return cls(saved["pipeline"], saved["tag_vocabulary"], saved["threshold"])

    def predict_proba(self, titles: list[str]) -> np.ndarray:
        return self.pipeline.predict_proba(titles)


class BertSuggester(TagSuggester):
    """Fine-tuned BERT, saved with `save_pretrained` plus `suggestion_config.json`."""

    CONFIG = "suggestion_config.json"

    def __init__(self, model, tokenizer, tag_vocabulary: list[str], threshold: float, max_len: int,
                 batch_size: int = 64):
        super().__init__(tag_vocabulary, threshold)
        self.model, self.tokenizer = model.eval(), tokenizer
        self.max_len, self.batch_size = max_len, batch_size

    @classmethod
    def load(cls, model_dir: str | Path, device: str | None = None) -> "BertSuggester":
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as e:
            raise ImportError(f"Loading the BERT model in {model_dir} needs torch and transformers: "
                              "pip install 'tagsuggest[bert]'") from e

        model_dir = Path(model_dir)
        config = json.loads((model_dir / cls.CONFIG).read_text())
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        return cls(model, tokenizer, config["tag_vocabulary"], config["threshold"], config["max_len"])

    def predict_proba(self, titles: list[str]) -> np.ndarray:
        import torch

        out = []
        with torch.no_grad():
            for start in range(0, len(titles), self.batch_size):
                enc = self.tokenizer(titles[start:start + self.batch_size], padding=True, truncation=True,
                                     max_length=self.max_len, return_tensors="pt").to(self.model.device)
                out.append(torch.sigmoid(self.model(**enc).logits.float()).cpu())
        return torch.cat(out).numpy()


def load_suggester(model_dir: str | Path) -> TagSuggester:
    """Load whichever model is saved in `model_dir`, recognised by its files."""
    model_dir = Path(model_dir)
    if (model_dir / DataScienceSuggester.FILENAME).exists():
        return DataScienceSuggester.load(model_dir)
    if (model_dir / BertSuggester.CONFIG).exists():
        return BertSuggester.load(model_dir)
    raise FileNotFoundError(f"No saved model in {model_dir}")
