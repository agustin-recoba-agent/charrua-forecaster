from datetime import UTC, datetime

import pytest
import requests

from charrua_forecaster.platform import CRUCIBLE, METACULUS, Platform, PlatformError

from .fakes import Response, Session, binary_raw, post, question


def platform(answer, token="tok"):
    session = Session(answer)
    return Platform(METACULUS, token, session=session, sleep=lambda s: None), session


def test_token_header_and_pagination_until_the_last_page():
    pages = [
        {"results": [post(1, binary_raw(11)), post(2, binary_raw(12))], "next": "page-2"},
        {"results": [post(3, binary_raw(13))], "next": None},
    ]
    client, session = platform(lambda m, u, kw: Response(body=pages[kw["params"]["offset"] // 100]))
    questions = client.open_questions("minibench")
    assert [q.question_id for q in questions] == [11, 12, 13]
    assert session.headers["Authorization"] == "Token tok"
    params = session.calls[0][2]["params"]
    assert params["tournaments"] == "minibench" and params["statuses"] == "open" and params["with_cp"] == "true"


def test_an_empty_page_ends_the_walk_even_with_a_next_link():
    client, session = platform(lambda m, u, kw: Response(body={"results": [], "next": "more"}))
    assert client.open_questions("series-2") == []
    assert len(session.calls) == 1


def test_forecast_and_comment_bodies():
    client, session = platform(lambda m, u, kw: Response(body={}))
    client.post_forecast(question(), {"probability_yes": 0.3})
    client.post_comment(1, "why")
    (m1, u1, k1), (m2, u2, k2) = session.calls
    assert (m1, u1) == ("POST", "https://www.metaculus.com/api/questions/forecast/")
    assert k1["json"] == [{"question": 10, "source": "api", "probability_yes": 0.3}]
    assert u2.endswith("/api/comments/create/")
    assert k2["json"] == {"on_post": 1, "text": "why", "is_private": True, "included_forecast": True}


def test_rate_limits_are_retried_and_client_errors_are_not():
    answers = iter([Response(429, text="slow"), Response(body={"results": [], "next": None})])
    client, session = platform(lambda m, u, kw: next(answers))
    client.open_questions("x")
    assert len(session.calls) == 2
    client, _ = platform(lambda m, u, kw: Response(400, text="bad payload"))
    with pytest.raises(PlatformError, match="bad payload"):
        client.post_comment(1, "x")


def test_leaderboard_looks_up_a_slug():
    def answer(method, url, kw):
        if url.endswith("/projects/tournaments/minibench/"):
            return Response(body={"id": 33204})
        return Response(
            body=[
                {"is_primary_leaderboard": False, "entries": []},
                {"is_primary_leaderboard": True, "entries": [{"rank": 1}]},
            ]
        )

    client, session = platform(answer)
    assert client.leaderboard("minibench") == [{"rank": 1}]
    assert session.calls[-1][1] == "https://www.metaculus.com/api/leaderboards/project/33204/"
    client.leaderboard("33121")
    assert session.calls[-1][1].endswith("/leaderboards/project/33121/")


def tournament(slug, name, start, end):
    return {
        "slug": slug,
        "name": name,
        "start_date": f"{start}T00:00:00Z",
        "close_date": f"{end}T00:00:00Z" if end else None,
    }


def test_open_bot_tournaments_are_found_by_name_and_dates():
    now = datetime(2027, 1, 7, tzinfo=UTC)
    listing = {
        "results": [
            tournament("fall", "Fall 2026 FutureEval Bot Tournament", "2026-09-28", "2027-01-06"),
            tournament("spring", "Spring 2027 FutureEval Bot Tournament", "2027-01-05", "2027-05-06"),
            tournament("later", "Summer 2027 FutureEval Bot Tournament", "2027-05-18", None),
            tournament("other", "Epoch AI Robotics", "2026-04-24", None),
        ]
    }
    client, session = platform(lambda m, u, kw: Response(body=listing))
    assert client.active_bot_tournaments(now) == ["spring"]
    assert session.calls[0][1].endswith("/api/projects/tournaments/")


def test_crucible_uses_its_own_host():
    session = Session(lambda m, u, kw: Response(body={"results": [], "next": None}))
    Platform(CRUCIBLE, "t", session=session).open_questions("series-2")
    assert session.calls[0][1] == "https://competitions.mantic.com/api/posts/"


def flaky(first, then):
    """An answer function that raises or returns each item of `first`, then `then`."""
    queue = list(first)

    def answer(method, url, kw):
        item = queue.pop(0) if queue else then
        if isinstance(item, Exception):
            raise item
        return item

    return answer


def test_a_read_timeout_is_retried_on_reads_and_on_the_forecast_post():
    client, session = platform(
        flaky(
            [requests.ReadTimeout("slow"), Response(502, text="gateway")], Response(body={"results": [], "next": None})
        )
    )
    assert client.open_questions("x") == []
    assert len(session.calls) == 3
    client, session = platform(
        flaky([requests.ReadTimeout("slow"), requests.ConnectionError("reset")], Response(body={}))
    )
    client.post_forecast(question(), {"probability_yes": 0.3})
    assert len(session.calls) == 3


def test_timeouts_give_up_after_the_last_try_with_a_platform_error():
    client, session = platform(flaky([], requests.ReadTimeout("slow")))
    with pytest.raises(PlatformError, match="failed after 4 tries"):
        client.open_questions("x")
    assert len(session.calls) == 4


def test_a_comment_is_never_repeated_after_a_read_timeout_or_a_server_error():
    for failure in (requests.ReadTimeout("slow"), Response(500, text="boom"), requests.ConnectionError("reset")):
        client, session = platform(flaky([failure], Response(body={})))
        with pytest.raises(PlatformError):
            client.post_comment(1, "why")
        assert len(session.calls) == 1


def test_a_comment_is_repeated_when_the_server_cannot_have_acted():
    for failure in (requests.ConnectTimeout("no route"), Response(503, text="busy"), Response(429, text="slow")):
        client, session = platform(flaky([failure], Response(body={})))
        client.post_comment(1, "why")
        assert len(session.calls) == 2


def test_market_pulse_editions_are_found_by_name_and_dates_and_the_listing_is_read_once():
    listing = {
        "results": [
            {
                "slug": "market-pulse-26q4",
                "name": "Market Pulse Challenge 26Q4",
                "start_date": "2026-10-07T17:00:00Z",
                "close_date": "2027-01-06T18:00:00Z",
            },
            {
                "slug": "market-pulse-26q3",
                "name": "Market Pulse Challenge 26Q3",
                "start_date": "2026-07-08T21:00:00Z",
                "close_date": "2026-10-06T00:00:00Z",
            },
            {
                "slug": "market-pulse-27q1",
                "name": "Market Pulse Challenge 27Q1",
                "start_date": "2027-01-07T17:00:00Z",
                "close_date": "2027-04-07T00:00:00Z",
            },
            {
                "slug": "spring",
                "name": "Spring AIB bot tournament",
                "start_date": "2026-12-01T00:00:00Z",
                "close_date": None,
            },
            {
                "slug": "market-pulse-notes",
                "name": "Market Pulse notes",
                "start_date": "2026-01-01T00:00:00Z",
                "close_date": None,
            },
        ]
    }
    client, session = platform(lambda m, u, kw: Response(body=listing))
    now = datetime(2026, 12, 24, tzinfo=UTC)
    assert client.active_pulse_tournaments(now) == ["market-pulse-26q4"]
    assert client.active_bot_tournaments(now) == ["spring"]
    assert len(session.calls) == 1
    assert client.active_pulse_tournaments(datetime(2027, 1, 8, tzinfo=UTC)) == ["market-pulse-27q1"]
