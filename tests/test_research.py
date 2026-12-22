from charrua_forecaster.research import Researcher, keywords, render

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


def researcher(model=None):
    return Researcher(Session(offline), model or ScriptedModel("flash", ["searched facts"]), FakeAskNews())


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


def test_keywords_and_render():
    assert keywords("Will the price of Bitcoin be above $100,000 on 2027-01-01?") == "price Bitcoin above 2027-01-01"
    assert render({}) == "(no research available)"
    assert render({"A": "x"}) == "## A\nx"
