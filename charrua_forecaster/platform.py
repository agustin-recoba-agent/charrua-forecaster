"""Client for the Metaculus API, which Mantic's Crucible platform shares."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime

import requests

from charrua_forecaster.questions import Question, parse_post, parse_time

PAGE_SIZE = 100
MAX_PAGES = 30
RETRY_STATUSES = {429, 500, 502, 503, 504}
SAFE_STATUSES = {429, 503}  # the server refused the call before acting on it
PULSE_NAME = re.compile(r"market pulse challenge \d{2}q[1-4]")


@dataclass(frozen=True)
class Site:
    name: str
    api: str
    web: str


METACULUS = Site("metaculus", "https://www.metaculus.com/api", "https://www.metaculus.com")
CRUCIBLE = Site("crucible", "https://competitions.mantic.com/api", "https://competitions.mantic.com")
SITES = {site.name: site for site in (METACULUS, CRUCIBLE)}


class PlatformError(RuntimeError):
    pass


class Platform:
    def __init__(
        self,
        site: Site,
        token: str = "",
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        tries: int = 4,
    ) -> None:
        self.site = site
        self.session = session or requests.Session()
        self.session.headers["Accept-Language"] = "en"
        if token:
            self.session.headers["Authorization"] = f"Token {token}"
        self.sleep = sleep
        self.tries = tries
        self._tournament_listing = None  # one listing serves every lookup of a run

    def _request(self, method: str, path: str, repeatable: bool = True, **kwargs) -> requests.Response:
        """One API call, retried with backoff on timeouts, connection errors and 429/5xx.

        With `repeatable=False` (a comment, which would show twice) only failures where the server cannot
        have acted are retried: a connect timeout and 429 or 503. A read timeout or a 500 is raised.
        """
        url = f"{self.site.api}{path}"
        statuses = RETRY_STATUSES if repeatable else SAFE_STATUSES
        for attempt in range(1, self.tries + 1):
            try:
                response = self.session.request(method, url, timeout=(10, 60), **kwargs)
            except requests.ConnectTimeout as error:  # the request never left: safe to repeat
                failure = error
            except (requests.Timeout, requests.ConnectionError) as error:
                if not repeatable:
                    raise PlatformError(f"{method} {url} -> {type(error).__name__}, not repeated") from error
                failure = error
            else:
                if response.status_code < 400:
                    return response
                if response.status_code not in statuses:
                    raise PlatformError(f"{method} {url} -> {response.status_code}: {response.text[:300]}")
                failure = PlatformError(f"{method} {url} -> {response.status_code}: {response.text[:300]}")
            if attempt == self.tries:
                raise PlatformError(f"{method} {url} failed after {attempt} tries: {str(failure)[:300]}") from failure
            self.sleep(5 * 2**attempt)
        raise AssertionError("unreachable")

    def posts(self, params: dict) -> Iterator[dict]:
        """Every post the filter matches, walking offsets until an empty page."""
        for page in range(MAX_PAGES):
            batch = self._request(
                "GET", "/posts/", params={**params, "limit": PAGE_SIZE, "offset": page * PAGE_SIZE}
            ).json()
            results = batch.get("results", [])
            yield from results
            if not results or not batch.get("next"):
                return

    def questions(self, tournament: str, status: str, **filters) -> list[Question]:
        params = {"tournaments": tournament, "statuses": status, "with_cp": "true", **filters}
        return [question for post in self.posts(params) for question in parse_post(post, self.site.web, tournament)]

    def open_questions(self, tournament: str) -> list[Question]:
        return self.questions(tournament, "open")

    def recent_questions(self, tournament: str, count: int) -> list[Question]:
        """The most recently opened closed questions, from one page: real questions for a dry run."""
        params = {"tournaments": tournament, "statuses": "closed", "order_by": "-open_time", "limit": count}
        posts = self._request("GET", "/posts/", params=params).json().get("results", [])
        return [question for post in posts for question in parse_post(post, self.site.web, tournament)]

    def resolved_questions(self, tournament: str) -> list[Question]:
        return [q for q in self.questions(tournament, "resolved") if q.resolution is not None]

    def post_forecast(self, question: Question, payload: dict) -> None:
        body = [{"question": question.question_id, "source": "api", **payload}]
        self._request("POST", "/questions/forecast/", json=body)

    def post_comment(self, post_id: int, text: str) -> None:
        body = {"on_post": post_id, "text": text, "is_private": True, "included_forecast": True}
        self._request("POST", "/comments/create/", repeatable=False, json=body)

    def leaderboard(self, tournament: str) -> list[dict]:
        """Leaderboard entries; the endpoint takes a project id, so a slug is looked up first."""
        if not tournament.isdigit():
            tournament = str(self._request("GET", f"/projects/tournaments/{tournament}/").json()["id"])
        boards = self._request("GET", f"/leaderboards/project/{tournament}/").json()
        primary = next((board for board in boards if board.get("is_primary_leaderboard")), boards[0] if boards else {})
        return primary.get("entries", [])

    def active_bot_tournaments(self, now: datetime) -> list[str]:
        """Slugs of the FutureEval bot tournaments running at `now`."""
        return self._active_tournaments(now, lambda name: "bot tournament" in name)

    def active_pulse_tournaments(self, now: datetime) -> list[str]:
        """Slugs of the Market Pulse Challenge editions running at `now`, found by name and dates."""
        return self._active_tournaments(now, lambda name: PULSE_NAME.search(name) is not None)

    def _active_tournaments(self, now: datetime, wanted: Callable[[str], bool]) -> list[str]:
        if self._tournament_listing is None:
            self._tournament_listing = self._request("GET", "/projects/tournaments/").json()
        listing = self._tournament_listing
        found = []
        for project in listing.get("results", listing) if isinstance(listing, dict) else listing:
            start, end = parse_time(project.get("start_date")), parse_time(project.get("close_date"))
            if (
                wanted((project.get("name") or "").lower())
                and start is not None
                and start <= now
                and (end is None or now <= end)
            ):
                found.append(project["slug"])
        return found

    def username(self) -> str:
        return self._request("GET", "/users/me/").json()["username"]
