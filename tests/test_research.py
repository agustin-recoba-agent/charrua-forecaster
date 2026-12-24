from charrua_forecaster.llm import GroundingRefused
from charrua_forecaster.research import Researcher, keywords, render
from charrua_forecaster.websearch import PageFetcher

from .fakes import NOW, Response, ScriptedModel, Session, question


class FakeAskNews:
    def __init__(self):
        self.calls = []

    def latest(self, query):
        self.calls.append(("latest", query, None))
        return "fresh news"

    def archive(self, query, until=None):
        self.calls.append(("archive", query, until))
        return "old news"


def offline(method, url, kw):
    if "manifold" in url:
        return Response(body=[{"question": "Rain tomorrow?", "probability": 0.42}])
    if "polymarket" in url:
        return Response(body={"events": [{"markets": [{"question": "Rain?", "outcomePrices": '["0.4", "0.6"]'}]}]})
    if "example.org" in url:
        return Response(text="<html><script>x()</script><p>Rain   total: 12 mm</p></html>")
    return Response(500, text="down")


def public_fetcher(session):
    return PageFetcher(session, resolve=lambda host: ["93.184.216.34"], impersonate=lambda url, timeout: None)


def researcher(model=None):
    session = Session(offline)
    return Researcher(
        session,
        model or ScriptedModel("flash", ["searched facts"]),
        FakeAskNews(),
        fetcher=public_fetcher(session),
        gemini_search=True,
    )


def test_live_research_runs_every_free_source_then_a_gap_fill():
    r = researcher()
    sections = r(question(resolution_criteria="See https://example.org/rain."), True, None, NOW)
    assert sections["Latest news (AskNews)"] == "fresh news"
    assert sections["News archive (AskNews)"] == "old news"
    assert sections["Resolution source pages"] == "https://example.org/rain\nRain total: 12 mm"
    assert "Rain tomorrow? -> 42%" in sections["Manifold markets"]
    assert "Rain? -> Yes 40%" in sections["Polymarket markets"]
    assert sections["Gap fill (Gemini)"] == "searched facts"
    assert all(call["search"] for call in r.search_model.calls)


def test_archive_only_runs_on_full_questions():
    r = researcher()
    r(question(), False, None, NOW)
    assert [c[0] for c in r.asknews.calls] == ["latest"]


def test_backtests_read_only_the_archive_up_to_the_replayed_moment():
    r = researcher()
    sections = r(question(), True, NOW, NOW)
    assert sections == {"News archive (AskNews)": "old news"}
    assert r.asknews.calls == [("archive", "Test question", NOW)]
    assert r.search_model.calls == []


def test_one_market_failing_keeps_the_other():
    def polymarket_down(method, url, kw):
        return Response(503, text="refused") if "polymarket" in url else offline(method, url, kw)

    r = Researcher(Session(polymarket_down), None, None)
    sections = r(question(), False, None, NOW)
    assert "Polymarket markets" not in sections and "Manifold markets" in sections


def test_a_failing_source_is_left_out():
    r = researcher(ScriptedModel("flash", [RuntimeError("429")]))
    sections = r(question(), False, None, NOW)
    assert "Web search (Gemini)" not in sections and "Gap fill (Gemini)" not in sections
    assert sections["Latest news (AskNews)"] == "fresh news"


RSS = (
    "<rss><channel>"
    "<item><title>Anthropic ships a model - Reuters</title><pubDate>Tue, 22 Dec 2026 10:00:00 GMT</pubDate></item>"
    "<item><title>Second story - Wired</title><pubDate>Mon, 21 Dec 2026 10:00:00 GMT</pubDate></item>"
    "</channel></rss>"
)


def keyless(method, url, kw):
    if "news.google.com" in url:
        return Response(text=RSS)
    if "wikipedia.org" in url:
        page = {"title": "Rain", "index": 1, "extract": "Rain is water."}
        return Response(body={"query": {"pages": {"1": page}}})
    return offline(method, url, kw)


class Refused(ScriptedModel):
    grounding_refused = False

    def complete(self, prompt, temperature, search=False):
        self.calls.append({"search": search})
        self.grounding_refused = True
        raise GroundingRefused("no quota")


def test_when_grounding_is_refused_the_keyless_sources_still_give_research():
    model = Refused("flash", [""])
    r = Researcher(Session(keyless), model, None, gemini_search=True)
    sections = r(question(), False, None, NOW)
    headlines = sections["Headlines (Google News)"].splitlines()
    assert headlines == ["2026-12-22: Anthropic ships a model - Reuters", "2026-12-21: Second story - Wired"]
    assert sections["Encyclopedia (Wikipedia)"] == "Rain: Rain is water."
    assert "Web search (Gemini)" not in sections and "Gap fill (Gemini)" not in sections
    assert len(model.calls) == 1  # one refused call; the gap fill never tried


def test_the_search_budget_is_shared_by_every_question():
    model = ScriptedModel("flash", ["facts"])
    r = Researcher(Session(offline), model, None, search_budget=3, gemini_search=True)
    r(question(), False, None, NOW)  # a grounded search and a gap fill: 2 of 3
    r(question(), False, None, NOW)  # the search takes the last one, the gap fill finds none left
    assert len(model.calls) == 3 and r.search_budget == 0


def test_a_backtest_sees_only_headlines_dated_before_the_replayed_moment():
    r = Researcher(Session(keyless), None, None)
    sections = r(question(), False, NOW, NOW)
    assert list(sections) == ["Headlines (Google News)"]
    query = r.session.calls[0][2]["params"]["q"]
    assert "before:2026-12-06" in query and "after:2026-11-06" in query
    assert Researcher(Session(keyless), None, None, free_news=False)(question(), False, NOW, NOW) == {}


def test_a_rate_limited_news_feed_is_retried_once(monkeypatch):
    monkeypatch.setattr("charrua_forecaster.research.time.sleep", lambda s: None)
    answers = [Response(429, text="slow down"), Response(text=RSS)]
    r = Researcher(Session(lambda m, u, kw: answers.pop(0)), None, None)
    assert r._headlines(question(), None, NOW).startswith("2026-12-22")


def test_keywords_and_render():
    assert keywords("Will the price of Bitcoin be above $100,000 on 2027-01-01?") == "price Bitcoin above 2027-01-01"
    assert render({}) == "(no research available)"
    assert render({"A": "x"}) == "## A\nx"
