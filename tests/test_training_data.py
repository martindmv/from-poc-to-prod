import pandas as pd

from training.dataset import build_dataset
from training.questions import read_collections, to_questions


def rows(*questions):
    """(post_id, title, [tags]) -> long rows."""
    return pd.DataFrame([
        {"post_id": pid, "tag_name": tag, "tag_position": pos, "title": title}
        for pid, title, tags in questions for pos, tag in enumerate(tags)
    ])


def test_to_questions_groups_tags_in_position_order():
    long = rows((7, "Parse JSON", ["python", "json"])).iloc[::-1]
    q = to_questions(long)
    assert (q.loc[0, "post_id"], q.loc[0, "title"], q.loc[0, "tags"]) == (7, "Parse JSON", ["python", "json"])
    assert pd.isna(q.loc[0, "creation_date"])


def test_read_collections_keeps_latest_version_of_a_question(tmp_path):
    rows((1, "old title", ["java"]), (2, "other", ["c#"])).to_csv(tmp_path / "2009-seed.csv", index=False)
    newer = rows((1, "new title", ["kotlin"]), (3, "third", ["go"])).assign(creation_date=1_700_000_000)
    newer.to_csv(tmp_path / "2026-01-01_2026-02-01.csv", index=False)

    q = read_collections(list(tmp_path.glob("*.csv")))
    assert q["post_id"].tolist() == [1, 2, 3]
    assert q.loc[0, "title"] == "new title" and q.loc[0, "tags"] == ["kotlin"]
    assert q.loc[0, "creation_date"] == 1_700_000_000 and pd.isna(q.loc[1, "creation_date"])


def make_questions(n):
    # Even post_ids are python Questions, odd ones java; post_ids in reverse order to check the split sorts them.
    return to_questions(rows(*[(pid, f"title {pid}", ["python" if pid % 2 == 0 else "java", f"rare{pid}"])
                               for pid in reversed(range(n))]))


def test_split_is_temporal():
    ds = build_dataset(make_questions(100), min_questions_per_tag=2)
    assert (len(ds.train.titles), len(ds.val.titles), len(ds.test.titles)) == (80, 10, 10)
    assert max(ds.train.post_ids) < min(ds.val.post_ids)
    assert max(ds.val.post_ids) < min(ds.test.post_ids)
    assert ds.test.post_ids == sorted(ds.test.post_ids)


def test_tag_vocabulary_comes_from_train_only():
    questions = make_questions(100)
    # A Tag frequent in test but absent from train must not enter the Tag Vocabulary.
    questions["tags"] = [ts + ["new-tag"] if pid >= 90 else ts for pid, ts in zip(questions["post_id"], questions["tags"])]
    ds = build_dataset(questions, min_questions_per_tag=2)
    assert ds.tag_vocabulary == ["java", "python"]
    assert ds.test.y.shape == (10, 2)
    assert "new-tag" in ds.test.tags[0]  # raw Tags are kept for comparisons across Tag Vocabularies


def test_questions_without_known_tag_are_dropped():
    questions = make_questions(100)
    questions.loc[questions["post_id"] == 95, "tags"] = [["unknown"]]
    ds = build_dataset(questions, min_questions_per_tag=2)
    assert 95 not in ds.test.post_ids and len(ds.test.post_ids) == 9


def test_max_train_questions_keeps_the_most_recent_train_questions_and_the_same_val_test():
    full = build_dataset(make_questions(100), min_questions_per_tag=2)
    small = build_dataset(make_questions(100), min_questions_per_tag=2, max_train_questions=30)
    assert small.train.post_ids == list(range(50, 80))
    assert (small.val.post_ids, small.test.post_ids) == (full.val.post_ids, full.test.post_ids)
