"""Small client for the tag suggestion API (used by the Streamlit UI)."""
import csv
import io

import httpx


class ApiError(Exception):
    """The API could not be reached, or refused the request. The message is meant for the user."""


class TagSuggestClient:
    def __init__(self, base_url: str, http: httpx.Client | None = None, timeout: float = 120):
        self.base_url = base_url.rstrip("/")
        self.http = http or httpx.Client(base_url=self.base_url, timeout=timeout)

    def health(self) -> dict:
        return self._request("GET", "/health")

    def suggest(self, title: str, model: str | None = None, threshold: float | None = None) -> dict:
        return self._request("POST", "/suggest", params=_params(model, threshold), json={"title": title})

    def suggest_batch(self, content: bytes, filename: str = "titles.csv", model: str | None = None,
                      threshold: float | None = None) -> dict:
        return self._request("POST", "/suggest/batch", params=_params(model, threshold),
                             files={"file": (filename, content, "text/csv")})

    def _request(self, method: str, path: str, **kwargs) -> dict:
        try:
            r = self.http.request(method, path, **kwargs)
        except httpx.TimeoutException as e:
            # On Windows a refused connection ends in a ConnectTimeout: that means unreachable, not slow.
            if not isinstance(e, httpx.ConnectTimeout):
                raise ApiError(f"L'API ({self.base_url}) n'a pas répondu à temps.")
            raise ApiError(f"Impossible de joindre l'API ({self.base_url}). Est-elle démarrée ?")
        except httpx.TransportError:
            raise ApiError(f"Impossible de joindre l'API ({self.base_url}). Est-elle démarrée ?")
        if r.is_success:
            return r.json()
        raise ApiError(f"Erreur {r.status_code} : {_detail(r)}")


def _params(model: str | None, threshold: float | None) -> dict:
    """Query parameters, leaving out those the server should default."""
    params = {"model": model} if model else {}
    if threshold is not None:
        params["threshold"] = threshold
    return params


def _detail(r: httpx.Response) -> str:
    """Readable message from a FastAPI error body (plain detail, or pydantic validation errors)."""
    try:
        detail = r.json()["detail"]
    except (ValueError, KeyError, TypeError):
        return r.text or r.reason_phrase
    if isinstance(detail, list):  # pydantic validation errors
        return " ; ".join(f"{'.'.join(map(str, e.get('loc', [])[1:]))} : {e.get('msg')}" for e in detail)
    return str(detail)


def results_to_csv(results: list[dict]) -> bytes:
    """Batch results as a CSV file: title, suggested_tags (space-separated, most probable first)."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["title", "suggested_tags"])
    for r in results:
        writer.writerow([r["title"], " ".join(t["tag"] for t in r["tags"])])
    return buf.getvalue().encode("utf-8")
