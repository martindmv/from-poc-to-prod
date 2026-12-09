import numpy as np

from tagsuggest import MAX_TAGS, decide, to_tags, tokenize


def test_tokenize_keeps_programming_tags():
    assert tokenize("C# vs C++ in .NET and ASP.NET-MVC") == ["c#", "vs", "c++", "in", ".net", "and", "asp.net-mvc"]


def test_decide_keeps_tags_above_threshold():
    assert decide(np.array([0.9, 0.1, 0.6]), 0.5).tolist() == [[1, 0, 1]]


def test_decide_suggests_at_least_one_tag():
    assert decide(np.array([0.1, 0.3, 0.2]), 0.5).tolist() == [[0, 1, 0]]


def test_decide_suggests_at_most_max_tags():
    assert decide(np.full(10, 0.9), 0.5).sum() == MAX_TAGS


def test_to_tags_orders_by_probability():
    assert to_tags(np.array([1, 0, 1]), ["a", "b", "c"], np.array([0.6, 0.1, 0.9])) == ["c", "a"]
