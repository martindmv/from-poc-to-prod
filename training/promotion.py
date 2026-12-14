"""Compare a newly trained model with the one in production, and publish it if it does better.

The model in production is the `data_science/` folder of the models repo at the revision pinned in the Dockerfile.
Both models are scored on the new model's test set (the most recent Questions), in the union of their Tag
Vocabularies: a Tag that a model does not know counts as never suggested by it.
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
MODEL_SUBDIR = "data_science"
REVISION_RE = re.compile(r"^(ARG MODELS_REVISION=)([0-9a-f]+)$", re.MULTILINE)


@dataclass
class Decision:
    promote: bool
    reason: str
    champion: dict
    challenger: dict


def score_on_union(models: dict[str, TagSuggester], titles: list[str], tags: list[list[str]]) -> dict[str, dict]:
    """Test metrics of each model, every one judged on the union of their Tag Vocabularies."""
    union = sorted(set().union(*(m.tag_vocabulary for m in models.values())))
    known = set(union)
    y = MultiLabelBinarizer(classes=union).fit_transform([[t for t in ts if t in known] for ts in tags])
    return {name: evaluate(y, align_probas(m.predict_proba(titles), m.tag_vocabulary, union), m.threshold)
            for name, m in models.items()}


def decide_promotion(champion: dict, challenger: dict, size_mb: float, max_size_mb: float) -> tuple[bool, str]:
    if size_mb > max_size_mb:
        return False, f"Modèle trop lourd : {size_mb:.0f} Mo > {max_size_mb:.0f} Mo"
    if challenger["micro_f1"] <= champion["micro_f1"]:
        return False, "Le micro-F1 n'est pas meilleur que celui du modèle en production"
    return True, "Le micro-F1 est meilleur que celui du modèle en production"


def render_report(decision: Decision, info: dict, champion_revision: str) -> str:
    """Markdown report, used as the job summary and as the pull request body."""
    rows = "\n".join(f"| {name} | {decision.champion[name]:.4f} | {decision.challenger[name]:.4f} | "
                     f"{decision.challenger[name] - decision.champion[name]:+.4f} |" for name in decision.champion)
    ds, params = info["dataset"], info["params"]
    verdict = "nouveau modèle à mettre en production" if decision.promote else "modèle en production conservé"
    return f"""## Réentraînement du modèle data science : {verdict}

{decision.reason}.

Jeu test : les {ds["test_questions"]} Questions les plus récentes (`post_id` à partir de {ds["test_first_post_id"]}). \
Les deux modèles sont évalués sur l'union de leurs Vocabulaires de tags.

| Métrique | En production | Nouveau | Écart |
|---|---|---|---|
{rows}

| | |
|---|---|
| Modèle en production | `{MODELS_REPO}` @ `{champion_revision[:10]}` |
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


def download_champion(revision: str) -> TagSuggester:
    from huggingface_hub import snapshot_download

    local = snapshot_download(MODELS_REPO, revision=revision, allow_patterns=[f"{MODEL_SUBDIR}/*"])
    return load_suggester(Path(local) / MODEL_SUBDIR)


def compare(challenger_dir: str | Path, champion_revision: str | None = None, report_path: str | Path | None = None,
            max_size_mb: float = 100, dockerfile: str | Path = "Dockerfile") -> Decision:
    """Score both models on the test set the challenger was trained with; write the report if asked."""
    from training.dataset import build_dataset
    from training.questions import load_questions

    challenger_dir = Path(challenger_dir)
    info = json.loads((challenger_dir / "training_info.json").read_text())
    questions, _ = load_questions(info["data_revision"])
    ds = build_dataset(questions)
    challenger = load_suggester(challenger_dir)
    assert ds.tag_vocabulary == challenger.tag_vocabulary, "dataset differs from the one the model was trained on"

    champion_revision = champion_revision or read_models_revision(dockerfile)
    scores = score_on_union({"champion": download_champion(champion_revision), "challenger": challenger},
                            ds.test.titles, ds.test.tags)
    size_mb = (challenger_dir / DataScienceSuggester.FILENAME).stat().st_size / 1e6
    promote, reason = decide_promotion(scores["champion"], scores["challenger"], size_mb, max_size_mb)
    decision = Decision(promote, reason, scores["champion"], scores["challenger"])

    report = render_report(decision, info, champion_revision)
    print(report)
    if report_path:
        Path(report_path).write_text(report, encoding="utf-8")
    return decision


def publish(model_dir: str | Path) -> str:
    """Upload the model to `data_science/` of the models repo; returns the commit sha. Needs HF_TOKEN (write)."""
    from huggingface_hub import HfApi

    info = json.loads((Path(model_dir) / "training_info.json").read_text())
    commit = HfApi().upload_folder(
        folder_path=str(model_dir), path_in_repo=MODEL_SUBDIR, repo_id=MODELS_REPO,
        commit_message=f"data_science retrained on data {info['data_revision'][:10]} "
                       f"(test micro-F1 {info['test_metrics']['micro_f1']:.4f})")
    return commit.oid
