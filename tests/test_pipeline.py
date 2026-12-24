import pytest

from charrua_forecaster import numeric
from charrua_forecaster.config import Settings
from charrua_forecaster.pipeline import Forecaster, ForecastError

from .fakes import NOW, ScriptedModel, question

BASE_RATE = "Similar events happen about one time in four. Base rate: 25%"


def flash(*answers):
    return ScriptedModel("flash", answers, first=[BASE_RATE])


class Research:
    def __init__(self, sections=None):
        self.sections = {"Latest news (AskNews)": "RESEARCH-TEXT"} if sections is None else sections
        self.calls = []

    def __call__(self, question, full, as_of, today):
        self.calls.append({"full": full, "as_of": as_of, "today": today})
        return self.sections


class Frontier(ScriptedModel):
    def __init__(self, answers, remaining):
        super().__init__("frontier", answers, cost=0.04)
        self.remaining = remaining

    def remaining_usd(self):
        if isinstance(self.remaining, Exception):
            raise self.remaining
        return self.remaining


def forecaster(model, frontier=None, research=None, **settings):
    settings.setdefault("binary_shrink", 1.0)  # most tests read the plain mean; one test covers the default
    return Forecaster(model, research or Research(), Settings(**settings), frontier, clock=lambda: NOW)


def test_binary_is_the_clamped_mean_of_three_runs():
    model = flash("Probability: 20%", "Probability: 30%", "Probability: 40%")
    result = forecaster(model).forecast(question())
    assert result.value == pytest.approx(0.3)
    assert result.payload == {"probability_yes": pytest.approx(0.3)}
    assert sorted(call["temperature"] for call in model.calls[1:]) == [0.3, 0.7, 1.0]


def test_binary_default_pulls_the_mean_toward_half():
    assert Settings().binary_shrink == 0.6
    result = forecaster(flash("Probability: 90%"), binary_shrink=Settings().binary_shrink).forecast(question())
    assert result.value == pytest.approx(0.74)
    assert "weighted 60% with 50% for the rest" in result.comment


def test_outside_view_is_written_blind_and_fed_to_the_runs():
    model = flash("Probability: 30%")
    forecaster(model).forecast(question())
    base_rate_prompt, run_prompt = model.calls[0]["prompt"], model.calls[1]["prompt"]
    assert "RESEARCH-TEXT" not in base_rate_prompt
    assert "RESEARCH-TEXT" in run_prompt and BASE_RATE in run_prompt


def test_a_failed_outside_view_does_not_stop_the_forecast():
    model = ScriptedModel("flash", ["Probability: 30%"], first=[RuntimeError("429")])
    result = forecaster(model).forecast(question())
    assert result.value == pytest.approx(0.3)
    assert "(not available)" in model.calls[1]["prompt"]


def test_disagreement_adds_two_runs():
    model = flash("Probability: 10%", "Probability: 60%", "Probability: 30%", "Probability: 30%", "Probability: 30%")
    result = forecaster(model).forecast(question())
    assert len(result.members) == 5


def test_failed_runs_are_dropped():
    model = flash("Probability: 20%", "no number here", RuntimeError("429"))
    result = forecaster(model).forecast(question())
    assert result.value == pytest.approx(0.2)
    assert sum(1 for m in result.members if m.error) == 2


def test_no_usable_run_raises():
    with pytest.raises(ForecastError):
        forecaster(flash("no number")).forecast(question())


def test_with_fallback_a_question_where_every_run_fails_gets_the_outside_view_base_rate():
    model = flash(RuntimeError("429"))
    result = forecaster(model).forecast(question(), allow_fallback=True)
    assert result.value == pytest.approx(0.25)  # BASE_RATE says 25%
    assert result.payload == {"probability_yes": pytest.approx(0.25)}
    assert "neutral prior" in result.comment and "25%" in result.comment


def test_the_fallback_is_flat_for_options_and_a_legal_cdf_for_a_range():
    mc = forecaster(flash(RuntimeError("down"))).forecast(question("multiple_choice"), allow_fallback=True)
    assert mc.value == pytest.approx({"Red": 1 / 3, "Green": 1 / 3, "Blue": 1 / 3})
    ranged = question("numeric")
    result = forecaster(flash(RuntimeError("down"))).forecast(ranged, allow_fallback=True)
    numeric.check(result.value, ranged)


def test_without_the_base_rate_the_fallback_uses_the_default_prior():
    model = ScriptedModel("flash", [RuntimeError("down")])
    assert forecaster(model).forecast(question(), allow_fallback=True).value == pytest.approx(0.35)


def test_frontier_runs_only_on_full_questions_with_credit():
    frontier = Frontier(["Probability: 50%"], remaining=40.0)
    result = forecaster(flash("Probability: 30%"), frontier).forecast(question(), full=True)
    assert [m.model for m in result.members].count("frontier") == 1
    assert result.value == pytest.approx((0.3 * 3 + 0.5) / 4)
    assert result.cost_usd == pytest.approx(0.04)
    assert forecaster(flash("Probability: 30%"), frontier).forecast(question(), full=False).members[-1].model == "flash"


@pytest.mark.parametrize("remaining", [2.0, None, RuntimeError("down")])
def test_frontier_is_skipped_below_reserve_without_a_limit_or_on_error(remaining):
    frontier = Frontier(["Probability: 50%"], remaining=remaining)
    result = forecaster(flash("Probability: 30%"), frontier, frontier_reserve_usd=5.0).forecast(question(), full=True)
    assert "frontier" not in [m.model for m in result.members]


def test_multiple_choice():
    model = flash("Red: 60%\nGreen: 30%\nBlue: 10%")
    result = forecaster(model).forecast(question("multiple_choice"))
    assert result.payload["probability_yes_per_category"] == pytest.approx({"Red": 0.6, "Green": 0.3, "Blue": 0.1})


def test_numeric_payload_is_a_valid_cdf_and_the_comment_summarises_it():
    answer = "\n".join(
        f"Percentile {p:g}: {v}"
        for p, v in zip((2.5, 5, 10, 25, 50, 75, 90, 95, 97.5), (10, 15, 20, 30, 40, 50, 60, 65, 70), strict=True)
    )
    q = question("numeric")
    result = forecaster(flash(answer)).forecast(q)
    numeric.check(result.payload["continuous_cdf"], q)
    assert result.comment.startswith("**Forecast:** median 40")


def test_comment_carries_outside_view_runs_and_sources():
    result = forecaster(flash("I reason here.\nProbability: 30%")).forecast(question())
    assert "Similar events happen" in result.comment
    assert "I reason here." in result.comment
    assert "Latest news (AskNews)" in result.comment
    assert "clamped to 3%-97%" in result.comment


def test_as_of_replays_the_past():
    research = Research()
    past = NOW.replace(year=2026, month=8)
    model = flash("Probability: 30%")
    forecaster(model, research=research).forecast(question(), as_of=past)
    assert research.calls[0]["as_of"] == past
    assert "Today is 2026-08-06" in model.calls[0]["prompt"]
