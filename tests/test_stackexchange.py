import httpx
import pytest

from training.stackexchange import StackExchangeError, fetch_rows


def question(qid, created, title="t", tags=("python",)):
    return {"question_id": qid, "creation_date": created, "title": title, "tags": list(tags)}


class FakeApi:
    """Serves Questions oldest first, `page_size` at a time, honouring fromdate/todate like the real API."""

    def __init__(self, questions, page_size=2, backoff=None):
        self.questions, self.page_size, self.backoff = questions, page_size, backoff
        self.calls = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        params = request.url.params
        self.calls.append(dict(params))
        start, end = int(params["fromdate"]), int(params["todate"])
        window = [q for q in self.questions if start <= q["creation_date"] <= end]
        page = window[: self.page_size]
        body = {"items": page, "has_more": len(window) > len(page), "quota_remaining": 100}
        if self.backoff:
            body["backoff"] = self.backoff
        return httpx.Response(200, json=body)

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self.handler))


def test_walks_the_window_and_returns_long_rows():
    api = FakeApi([question(1, 100, tags=["python", "json"]), question(2, 101), question(3, 102), question(4, 103)])
    rows, complete = fetch_rows(100, 200, client=api.client())
    assert complete
    assert sorted(set(rows["post_id"])) == [1, 2, 3, 4]
    first = rows[rows["post_id"] == 1]
    assert first["tag_name"].tolist() == ["python", "json"] and first["tag_position"].tolist() == [0, 1]
    assert api.calls[0]["todate"] == "199"  # the window end is exclusive


def test_questions_sharing_a_second_are_not_lost_or_duplicated():
    api = FakeApi([question(1, 100), question(2, 101), question(3, 101), question(4, 102)])
    rows, _ = fetch_rows(100, 200, client=api.client())
    assert rows["post_id"].tolist() == [1, 2, 3, 4]


def test_stops_at_request_budget():
    api = FakeApi([question(i, 100 + i) for i in range(10)])
    rows, complete = fetch_rows(100, 200, max_requests=2, client=api.client())
    assert not complete and len(api.calls) == 2


def test_unescapes_titles_and_sends_key():
    api = FakeApi([question(1, 100, title="Why does &quot;x&quot; &amp; y fail?")])
    rows, _ = fetch_rows(100, 200, key="secret", client=api.client())
    assert rows["title"][0] == 'Why does "x" & y fail?'
    assert api.calls[0]["key"] == "secret"


def test_honours_backoff():
    slept = []
    api = FakeApi([question(1, 100)], backoff=5)
    fetch_rows(100, 200, client=api.client(), sleep=slept.append)
    assert slept == [5]


def test_api_error_is_raised():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(
        400, json={"error_id": 502, "error_name": "throttle_violation", "error_message": "too many requests"})))
    with pytest.raises(StackExchangeError, match="throttle_violation"):
        fetch_rows(100, 200, client=client)
