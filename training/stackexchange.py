"""Fetch Stack Overflow Questions from the Stack Exchange API, as long rows (one per Question and Tag).

Pages are walked by moving `fromdate` forward (keyset pagination) rather than with `page=N`, so a long window
never needs deep pages. Quota: 300 requests a day per IP without a key, 10 000 with one (SE_API_KEY).
"""
import html
import logging
import time

import httpx
import pandas as pd

from training.questions import ROW_COLUMNS

API_URL = "https://api.stackexchange.com/2.3/questions"
PAGE_SIZE = 100
log = logging.getLogger(__name__)


class StackExchangeError(RuntimeError):
    pass


def fetch_rows(fromdate: int, todate: int, key: str | None = None, max_requests: int = 250,
               client: httpx.Client | None = None, sleep=time.sleep) -> tuple[pd.DataFrame, bool]:
    """Questions created in [fromdate, todate) (epoch seconds), oldest first.

    Returns (rows, complete): `complete` is False when `max_requests` ran out before the end of the window;
    the next collection then resumes from the last creation date fetched.
    """
    client = client or httpx.Client(timeout=30)
    params = {"site": "stackoverflow", "sort": "creation", "order": "asc", "pagesize": PAGE_SIZE,
              "todate": todate - 1}  # todate is inclusive in the API
    if key:
        params["key"] = key

    items: dict[int, dict] = {}
    start = fromdate
    for _ in range(max_requests):
        response = client.get(API_URL, params=params | {"fromdate": start})
        body = response.json()
        if "error_id" in body:
            raise StackExchangeError(f"{body['error_id']} {body.get('error_name')}: {body.get('error_message')}")
        response.raise_for_status()

        page = body["items"]
        items.update((item["question_id"], item) for item in page)
        log.info("%d Questions so far, quota remaining %s", len(items), body.get("quota_remaining"))
        if body.get("backoff"):
            sleep(body["backoff"])
        if not body.get("has_more"):
            return _to_rows(items.values()), True
        # Several Questions can share the last second: restart from it, duplicates are dropped by question_id.
        last = page[-1]["creation_date"]
        start = last if last > start else last + 1
    return _to_rows(items.values()), False


def _to_rows(items) -> pd.DataFrame:
    return pd.DataFrame([
        {"post_id": item["question_id"], "tag_name": tag, "tag_position": position,
         "title": html.unescape(item["title"]), "creation_date": item["creation_date"]}
        for item in items for position, tag in enumerate(item["tags"])
    ], columns=ROW_COLUMNS)
