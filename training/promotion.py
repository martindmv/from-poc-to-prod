"""Compare a newly trained model with the one in production, and publish it if it does better.

The model in production is the `<model>/` folder of the models repo (`data_science/`, `data_science_10k/`) at the
revision pinned in the Dockerfile. Both models are scored on the new model's test set (the most recent Questions), in
the union of their Tag Vocabularies: a Tag that a model does not know counts as never suggested by it. A model with no
version in production yet is promoted if it fits the size budget.
"""
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer

from tagsuggest import TagSuggester, load_suggester
from tagsuggest.evaluation import align_probas, evaluate
from tagsuggest.suggesters import DataScienceSuggester

MODELS_REPO = "martindmv/tagsuggest-models"
REVISION_RE = re.compile(r"^(ARG MODELS_REVISION=)([0-9a-f]+)$", re.MULTILINE)


@dataclass
class Decision:
    model: str
    promote: bool
    reason: str
    champion: dict | None  # None: no version of this model in production yet
    challenger: dict


def score_on_union(models: dict[str, TagSuggester], titles: list[str], tags: list[list[str]]) -> dict[str, dict]:
    """Test metrics of each model, every one judged on the union of their Tag Vocabularies."""
    union = sorted(set().union(*(m.tag_vocabulary for m in models.values())))
    known = set(union)
    y = MultiLabelBinarizer(classes=union).fit_transform([[t for t in ts if t in known] for ts in tags])
    return {name: evaluate(y, align_probas(m.predict_proba(titles), m.tag_vocabulary, union), m.threshold)
            for name, m in models.items()}


def decide_promotion(champion: dict | None, challenger: dict, size_mb: float, max_size_mb: float) -> tuple[bool, str]:
    if size_mb > max_size_mb:
        return False, f"Modèle trop lourd : {size_mb:.0f} Mo > {max_size_mb:.0f} Mo"
    if champion is None:
        return True, "Pas encore de version de ce modèle en production"
    if challenger["micro_f1"] <= champion["micro_f1"]:
        return False, "Le micro-F1 n'est pas meilleur que celui du modèle en production"
    return True, "Le micro-F1 est meilleur que celui du modèle en production"


def render_report(decision: Decision, info: dict, champion_revision: str) -> str:
    """Markdown report of one model, used in the job summary and in the pull request body."""
    champion, challenger = decision.champion, decision.challenger
    if champion is None:
        scope = "Évalué sur son Vocabulaire de tags."
        header = "| Métrique | Nouveau |\n|---|---|"
        rows = "\n".join(f"| {name} | {challenger[name]:.4f} |" for name in challenger)
    else:
        scope = "Les deux modèles sont évalués sur l'union de leurs Vocabulaires de tags."
        header = "| Métrique | En production | Nouveau | Écart |\n|---|---|---|---|"
        rows = "\n".join(f"| {name} | {champion[name]:.4f} | {challenger[name]:.4f} | "
                         f"{challenger[name] - champion[name]:+.4f} |" for name in champion)
    ds, params = info["dataset"], info["params"]
    verdict = "nouveau modèle à mettre en production" if decision.promote else "modèle en production conservé"
    return f"""## Réentraînement de `{decision.model}` : {verdict}

{decision.reason}.

Jeu test : les {ds["test_questions"]} Questions les plus récentes (`post_id` à partir de {ds["test_first_post_id"]}). \
{scope}

{header}
{rows}

| | |
|---|---|
| Modèles en production | `{MODELS_REPO}` @ `{champion_revision[:10]}` |
| Données | `{info["data_revision"][:10]}` : {ds["train_questions"]} train, {ds["val_questions"]} val, \
{ds["test_questions"]} test ; {ds["tags"]} Tags |
| Hyperparamètres | C = {params["C"]}, n-grammes {tuple(params["ngram_range"])}, `min_df` = {params["min_df"]}, \
seuil {info["threshold"]} |
| Taille | {info["model_mb"]} Mo, entraîné en {info["training_seconds"]} s (scikit-learn {info["scikit_learn"]}) |
"""


def read_models_revision(dockerfile: str | Path = "Dockerfile") -> str:
    matches = REVISION_RE.findall(Path(dockerfile).read_text(encoding="utf-8"))
    if len(matches) != 1:
        raise ValueError(f"expected one 'ARG MODELS_REVISION=<sha>' line in {dockerfile}, found {len(matches)}")
    return matches[0][1]


def set_models_revision(dockerfile: str | Path, revision: str) -> None:
    read_models_revision(dockerfile)  # exactly one line to change
    path = Path(dockerfile)
    path.write_text(REVISION_RE.sub(rf"\g<1>{revision}", path.read_text(encoding="utf-8")), encoding="utf-8")


def download_champion(revision: str, model: str) -> TagSuggester | None:
    """The `model` in production at `revision` of the models repo, or None if it has no version there yet."""
    from huggingface_hub import snapshot_download

    local = Path(snapshot_download(MODELS_REPO, revision=revision, allow_patterns=[f"{model}/*"])) / model
    return load_suggester(local) if local.is_dir() else None


def read_training_info(model_dir: str | Path) -> dict:
    """training_info.json; models trained before there were several of them are the full `data_science`."""
    info = json.loads((Path(model_dir) / "training_info.json").read_text())
    return {"model": "data_science", "max_train_questions": None, **info}


def compare(challenger_dir: str | Path, champion_revision: str | None = None, max_size_mb: float = 100,
            dockerfile: str | Path = "Dockerfile") -> tuple[Decision, str]:
    """Score the challenger and the same model in production on the test set the challenger was trained with.
    Returns the decision and its markdown report."""
    from training.dataset import build_dataset
    from training.questions import load_questions

    challenger_dir = Path(challenger_dir)
    info = read_training_info(challenger_dir)
    questions, _ = load_questions(info["data_revision"])
    ds = build_dataset(questions, max_train_questions=info["max_train_questions"])
    challenger = load_suggester(challenger_dir)
    assert ds.tag_vocabulary == challenger.tag_vocabulary, "dataset differs from the one the model was trained on"

    champion_revision = champion_revision or read_models_revision(dockerfile)
    champion = download_champion(champion_revision, info["model"])
    models = {"challenger": challenger} if champion is None else {"champion": champion, "challenger": challenger}
    scores = score_on_union(models, ds.test.titles, ds.test.tags)
    size_mb = (challenger_dir / DataScienceSuggester.FILENAME).stat().st_size / 1e6
    promote, reason = decide_promotion(scores.get("champion"), scores["challenger"], size_mb, max_size_mb)
    decision = Decision(info["model"], promote, reason, scores.get("champion"), scores["challenger"])
    return decision, render_report(decision, info, champion_revision)


def publish(model_dirs: list[str | Path]) -> str:
    """Upload each model to `<model>/` of the models repo, in one commit; returns its sha. Needs HF_TOKEN (write)."""
    from huggingface_hub import CommitOperationAdd, HfApi

    operations, summary = [], []
    for model_dir in map(Path, model_dirs):
        info = read_training_info(model_dir)
        operations += [CommitOperationAdd(f"{info['model']}/{f.name}", str(f))
                       for f in sorted(model_dir.iterdir()) if f.is_file()]
        summary.append(f"{info['model']} (test micro-F1 {info['test_metrics']['micro_f1']:.4f})")
    data_revision = read_training_info(model_dirs[0])["data_revision"]
    commit = HfApi().create_commit(
        MODELS_REPO, operations,
        commit_message=f"Retrained on data {data_revision[:10]}: {', '.join(summary)}")
    return commit.oid
