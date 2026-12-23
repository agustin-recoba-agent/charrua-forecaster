import pytest
import requests

from charrua_forecaster import llm
from charrua_forecaster.llm import Gemini, GeminiPool, GroundingRefused, LlmError, QuotaExhausted, RateLimiter

from .fakes import Response, Session

OK = {"candidates": [{"content": {"parts": [{"text": "fine"}]}}]}


def gemini(answers, limiter=None):
    answers = list(answers)
    session = Session(lambda m, u, kw: _next(answers))
    sleeps = []
    return Gemini("flash", "key", session=session, sleep=sleeps.append, limiter=limiter), session, sleeps


def _next(answers):
    answer = answers.pop(0)
    if isinstance(answer, Exception):
        raise answer
    return answer


def test_a_server_retry_hint_sets_the_wait_and_the_call_then_succeeds():
    hinted = Response(429, text='{"error": {"details": [{"retryDelay": "17s"}]}}')
    model, session, sleeps = gemini([hinted, Response(body=OK)])
    assert model.complete("q", 0.3).text == "fine"
    assert sleeps == [18.0] and len(session.calls) == 2


def test_a_hung_call_is_retried_and_the_total_wait_is_bounded():
    model, session, sleeps = gemini([requests.Timeout("read timed out")] * 6)
    with pytest.raises(LlmError):
        model.complete("q", 0.3)
    assert len(session.calls) <= 4 and sum(sleeps) <= llm.RETRY_BUDGET
    assert session.calls[0][2]["timeout"] == llm.REQUEST_TIMEOUT


def test_a_daily_quota_is_not_retried_and_stops_later_calls_without_a_request():
    spent = Response(429, text='{"quotaId": "GenerateRequestsPerDayPerProjectPerModel"}')
    model, session, sleeps = gemini([spent])
    with pytest.raises(QuotaExhausted):
        model.complete("q", 0.3)
    with pytest.raises(QuotaExhausted):
        model.complete("q", 0.3)
    assert len(session.calls) == 1 and sleeps == []


def test_refused_grounding_is_tried_once_then_skipped_and_plain_calls_still_work():
    model, session, sleeps = gemini([Response(429, text="quota"), Response(body=OK)])
    with pytest.raises(GroundingRefused):
        model.complete("q", 0.2, search=True)
    with pytest.raises(GroundingRefused):
        model.complete("q", 0.2, search=True)
    assert len(session.calls) == 1 and sleeps == []  # no retry, and no second request
    assert model.complete("q", 0.3).text == "fine"


def test_the_limiter_spaces_request_starts():
    now = [0.0]
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    limiter = RateLimiter(rpm=12, clock=lambda: now[0], sleep=sleep)
    for _ in range(3):
        limiter.wait()
    assert waits == [5.0, 5.0]


def pool(*answer_lists):
    models = [gemini(answers)[0] for answers in answer_lists]
    for index, model in enumerate(models):
        model.name = f"m{index}"
    return GeminiPool(models), models


def test_the_pool_moves_on_when_a_model_has_no_daily_quota_and_remembers_it():
    spent = Response(429, text="Requests per day limit: PerDay")
    group, models = pool([spent], [Response(body=OK), Response(body=OK)])
    first = group.complete("q", 0.3)
    second = group.complete("q", 0.3)
    assert (first.text, first.model, second.model) == ("fine", "m1", "m1")
    assert models[0].daily_exhausted and len(models[0].session.calls) == 1  # asked once, then skipped


def test_the_pool_tries_the_next_model_when_one_stays_overloaded():
    overloaded = Response(503, text="high demand")
    group, _ = pool([overloaded] * 4, [Response(body=OK)])
    assert group.complete("q", 0.3).model == "m1"


def test_refused_grounding_is_remembered_for_every_model_in_the_pool():
    group, models = pool([Response(429, text="no grounding"), Response(body=OK)], [Response(body=OK)])
    with pytest.raises(GroundingRefused):
        group.complete("q", 0.2, search=True)
    assert group.grounding_refused and len(models[1].session.calls) == 0
    assert group.complete("q", 0.3).model == "m0"  # plain calls are not affected


def test_a_pool_with_nothing_left_raises_so_the_question_can_wait_or_fall_back():
    spent = Response(429, text="PerDay")
    group, _ = pool([spent], [spent])
    with pytest.raises(QuotaExhausted):
        group.complete("q", 0.3)


def test_a_client_error_is_not_retried():
    model, session, sleeps = gemini([Response(400, text="bad")])
    with pytest.raises(LlmError) as error:
        model.complete("q", 0.3)
    assert error.value.status == 400 and sleeps == [] and len(session.calls) == 1
