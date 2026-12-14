"""Questions stored on the Hugging Face Hub, as one CSV file per collection.

Every file uses the long format of `data/stackoverflow_posts.csv`: one row per (Question, Tag), with columns
`post_id, tag_name, tag_position, title` and, for collections fetched from the API, `creation_date` (epoch seconds).
Files are read in name order; a Question present in several collections keeps its latest version.
"""
import io
from pathlib import Path

import pandas as pd

DATA_REPO = "martindmv/tagsuggest-data"
COLLECTIONS_DIR = "questions"
ROW_COLUMNS = ["post_id", "tag_name", "tag_position", "title", "creation_date"]


def to_questions(rows: pd.DataFrame) -> pd.DataFrame:
    """Long rows -> one row per Question: post_id, title, tags (ordered list), creation_date (may be missing)."""
    if "creation_date" not in rows:
        rows = rows.assign(creation_date=pd.NA)
    return (
        rows.sort_values(["post_id", "tag_position"])
        .groupby("post_id")
        .agg(title=("title", "first"), tags=("tag_name", list), creation_date=("creation_date", "first"))
        .reset_index()
        .astype({"creation_date": "Int64"})
    )


def read_collections(paths: list[Path]) -> pd.DataFrame:
    """All Questions of the given collection files, the latest collection winning, ordered by post_id."""
    paths = sorted(paths, key=lambda p: Path(p).name)
    if not paths:
        return to_questions(pd.DataFrame(columns=ROW_COLUMNS))
    frames = [to_questions(pd.read_csv(p)) for p in paths]
    return (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates("post_id", keep="last")
        .sort_values("post_id")
        .reset_index(drop=True)
    )


def load_questions(revision: str | None = None, repo_id: str = DATA_REPO) -> tuple[pd.DataFrame, str]:
    """Download every collection at `revision` (default: latest) and return (Questions, resolved commit sha)."""
    from huggingface_hub import HfApi, snapshot_download

    sha = HfApi().dataset_info(repo_id, revision=revision).sha
    local = Path(snapshot_download(repo_id, repo_type="dataset", revision=sha,
                                   allow_patterns=[f"{COLLECTIONS_DIR}/*.csv"]))
    return read_collections(list((local / COLLECTIONS_DIR).glob("*.csv"))), sha


def upload_collection(rows: pd.DataFrame, name: str, message: str, repo_id: str = DATA_REPO) -> str:
    """Add `questions/<name>` to the dataset repo; returns the new commit sha. Needs a write token (HF_TOKEN)."""
    from huggingface_hub import HfApi

    data = rows[ROW_COLUMNS].to_csv(index=False).encode("utf-8")
    info = HfApi().upload_file(path_or_fileobj=io.BytesIO(data), path_in_repo=f"{COLLECTIONS_DIR}/{name}",
                               repo_id=repo_id, repo_type="dataset", commit_message=message)
    return info.oid
