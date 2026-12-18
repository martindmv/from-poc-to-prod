"""HTTP API: suggest Tags for one Title, or for every Title of an uploaded CSV file.

Run:  .venv/Scripts/python.exe -m uvicorn tagsuggest.api:app
Config (environment variables):
  TAGSUGGEST_MODELS_DIR    folder holding one sub-folder per saved model (default: Lab1 - PoC/models)
  TAGSUGGEST_DEFAULT_MODEL model used when a request does not name one (default: data_science)
"""
import csv
import io
import os
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, StringConstraints

from tagsuggest.suggesters import TagSuggester, load_suggester

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "Lab1 - PoC" / "models"
MAX_TITLE_LENGTH = 300
MAX_BATCH_TITLES = 5000


class ModelName(str, Enum):
    data_science = "data_science"
    data_science_10k = "data_science_10k"
    bert = "bert"


Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TITLE_LENGTH)]
ModelQuery = Annotated[ModelName | None, Query(description="Defaults to the server's default model")]
ThresholdQuery = Annotated[float | None, Query(
    ge=0, le=1, description="Minimum probability of a Suggested Tag (still at least 1 and at most 5 Tags). "
                           "Defaults to the model's Threshold, tuned on val.")]


class SuggestRequest(BaseModel):
    title: Title = Field(examples=["How do I parse JSON in Python?"])


class SuggestedTag(BaseModel):
    tag: str
    probability: float


class Suggestion(BaseModel):
    title: str
    tags: list[SuggestedTag]


class SuggestResponse(Suggestion):
    model: ModelName
    threshold: float


class BatchResponse(BaseModel):
    model: ModelName
    threshold: float
    results: list[Suggestion]


class Health(BaseModel):
    status: str
    models: list[ModelName]
    default_model: ModelName
    thresholds: dict[ModelName, float] = Field(description="Default Threshold of each model, tuned on val")


def load_available_suggesters(models_dir: Path) -> dict[ModelName, TagSuggester]:
    """Every model saved under models_dir/<name>/ ; missing ones are simply not served."""
    return {name: load_suggester(models_dir / name.value)
            for name in ModelName if (models_dir / name.value).is_dir()}


def read_titles(content: bytes) -> list[str]:
    """Titles from a CSV file with a `title` column. Raises HTTPException on a malformed file."""
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(400, "The file must be UTF-8 encoded.")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or "title" not in [f.strip().lower() for f in reader.fieldnames]:
        raise HTTPException(422, "The CSV file must have a header row with a 'title' column.")
    column = next(f for f in reader.fieldnames if f.strip().lower() == "title")
    try:
        titles = [(row[column] or "").strip() for row in reader]
    except csv.Error as e:
        raise HTTPException(422, f"Malformed CSV file: {e}")
    if not titles:
        raise HTTPException(422, "The CSV file has no rows.")
    if len(titles) > MAX_BATCH_TITLES:
        raise HTTPException(413, f"At most {MAX_BATCH_TITLES} Titles per file.")
    # Line numbers as seen in the file (header is line 1).
    empty = [i + 2 for i, t in enumerate(titles) if not t]
    if empty:
        raise HTTPException(422, f"Empty Title on line(s) {empty[:10]}.")
    too_long = [i + 2 for i, t in enumerate(titles) if len(t) > MAX_TITLE_LENGTH]
    if too_long:
        raise HTTPException(422, f"Title longer than {MAX_TITLE_LENGTH} characters on line(s) {too_long[:10]}.")
    return titles


def create_app(suggesters: dict[ModelName, TagSuggester] | None = None,
               default_model: ModelName | None = None) -> FastAPI:
    """Build the API. Models are loaded once, at startup, unless `suggesters` is given (tests)."""
    default_model = default_model or ModelName(os.environ.get("TAGSUGGEST_DEFAULT_MODEL", "data_science"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if suggesters is None:
            models_dir = Path(os.environ.get("TAGSUGGEST_MODELS_DIR", DEFAULT_MODELS_DIR))
            app.state.suggesters = load_available_suggesters(models_dir)
        else:
            app.state.suggesters = suggesters
        if default_model not in app.state.suggesters:
            raise RuntimeError(f"Default model '{default_model.value}' is not available "
                               f"(found: {[m.value for m in app.state.suggesters]}).")
        yield

    app = FastAPI(title="Tag suggestion API",
                  description="Suggests Stack Overflow Tags from a Question's Title.", lifespan=lifespan)

    def get_suggester(model: ModelName | None, threshold: float | None) -> tuple[ModelName, TagSuggester, float]:
        model = model or default_model
        if model not in app.state.suggesters:
            raise HTTPException(404, f"Model '{model.value}' is not available on this server.")
        suggester = app.state.suggesters[model]
        return model, suggester, suggester.threshold if threshold is None else threshold

    def to_suggestion(title: str, tags: list[tuple[str, float]]) -> Suggestion:
        return Suggestion(title=title, tags=[SuggestedTag(tag=t, probability=p) for t, p in tags])

    @app.get("/health")
    def health() -> Health:
        return Health(status="ok", models=list(app.state.suggesters), default_model=default_model,
                      thresholds={name: s.threshold for name, s in app.state.suggesters.items()})

    @app.post("/suggest")
    def suggest(request: SuggestRequest, model: ModelQuery = None, threshold: ThresholdQuery = None) -> SuggestResponse:
        """Suggested Tags for one Title, most probable first."""
        model, suggester, threshold = get_suggester(model, threshold)
        tags = suggester.suggest_batch([request.title], threshold)[0]
        return SuggestResponse(model=model, threshold=threshold, **to_suggestion(request.title, tags).model_dump())

    @app.post("/suggest/batch")
    async def suggest_batch(file: UploadFile, model: ModelQuery = None, threshold: ThresholdQuery = None,
                            ) -> BatchResponse:
        """Suggested Tags for every Title of a UTF-8 CSV file with a `title` column."""
        model, suggester, threshold = get_suggester(model, threshold)
        titles = read_titles(await file.read())
        # CPU-bound: keep the event loop free
        results = await run_in_threadpool(suggester.suggest_batch, titles, threshold)
        return BatchResponse(model=model, threshold=threshold,
                             results=[to_suggestion(t, tags) for t, tags in zip(titles, results)])

    return app


app = create_app()
