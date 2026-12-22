"""Crucible Series 2: question mapping, the forecast payload and the sample dry run, on real API posts."""

import json
from pathlib import Path

import numpy as np
import pytest

from charrua_forecaster import backtest, cli, numeric
from charrua_forecaster.config import Settings
from charrua_forecaster.pipeline import Forecaster
from charrua_forecaster.platform import CRUCIBLE, Platform
from charrua_forecaster.questions import DATE, DISCRETE, MULTIPLE_CHOICE, parse_post

from .fakes import NOW, Response, ScriptedModel, Session, question

POSTS = json.loads((Path(__file__).parent / "data" / "crucible_posts.json").read_text(encoding="utf-8"))
SITE = CRUCIBLE.web
CRUCIBLE_SETTINGS = Settings.from_env({"PLATFORM": "crucible"})


def parsed(index):
    (q,) = parse_post(POSTS[index], SITE, "series-2")
    return q


def answer(values):
    levels = (2.5, 5, 10, 25, 50, 75, 90, 95, 97.5)
    return "\n".join(f"Percentile {p:g}: {v}" for p, v in zip(levels, values, strict=True))


def forecast(q, reply):
    model = ScriptedModel("flash", [reply], first=["Base rate: 10"])
    return Forecaster(model, lambda *args: {}, CRUCIBLE_SETTINGS, clock=lambda: NOW).forecast(q)


def test_quantitative_question_keeps_its_bin_count_precision_and_written_bounds():
    q = parsed(0)
    assert q.type == DISCRETE
    assert q.cdf_size == 502
    assert q.precision == 0.1
    assert (q.lower, q.upper, q.nominal_lower, q.nominal_upper) == (0.95, 51.05, 1, 51)
    assert "Range: 1 to 51 rank." in q.text
    assert "It resolves in steps of 0.1." in q.text
    assert not q.multi_resolution


def test_date_question_names_its_granularity_and_many_resolutions():
    q = parsed(1)
    assert q.type == DATE and q.cdf_size == 48
    assert q.date_granularity == "day" and q.multi_resolution
    assert "Range: 2026-12-05 to 2027-01-20." in q.text
    assert "It resolves to the day." in q.text
    assert "scored against each of them" in q.text


def test_multiple_choice_question_keeps_its_options():
    q = parsed(2)
    assert q.type == MULTIPLE_CHOICE and len(q.options) == 5


def test_quantitative_forecast_is_a_valid_floored_cdf_of_the_right_length():
    q = parsed(0)
    result = forecast(q, answer((3, 4, 5, 7, 9, 12, 16, 20, 25)))
    cdf = result.payload["continuous_cdf"]
    numeric.check(cdf, q)
    assert len(cdf) == 502
    # Closed bounds: every bin holds at least its share of the 10% spread evenly.
    assert min(np.diff(cdf)) >= 0.10 / 501 * 0.999


def test_date_forecast_is_a_valid_cdf():
    q = parsed(1)
    dates = ["2026-12-20", "2026-12-25", "2027-01-01", "2027-01-10", "2027-01-25", *["2027-03-01"] * 4]
    result = forecast(q, answer(dates))
    numeric.check(result.payload["continuous_cdf"], q)


def test_uniform_share_floors_every_bin_and_zero_leaves_the_cdf_alone():
    q = question("discrete", lower=-0.5, upper=1000.5, cdf_size=1002, open_upper=False)
    sharp = numeric.from_percentiles({2.5: 400, 50: 500, 97.5: 600}, q)
    assert numeric.legal(sharp, q) == pytest.approx(sharp)
    floored = numeric.legal(sharp, q, uniform=0.10)
    assert min(np.diff(sharp)) < 0.10 / 1001 <= min(np.diff(floored)) / 0.999


def test_platform_profiles():
    assert CRUCIBLE_SETTINGS.tournaments == ("series-2",)
    assert CRUCIBLE_SETTINGS.full_pipeline_tournaments == ()
    assert CRUCIBLE_SETTINGS.uniform_floor == 0.10
    assert Settings.from_env({"PLATFORM": "crucible", "UNIFORM_FLOOR": "0.2"}).uniform_floor == 0.2
    metaculus = Settings.from_env({})
    assert metaculus.tournaments == Settings().tournaments and metaculus.uniform_floor == 0.0
    with pytest.raises(ValueError):
        Settings.from_env({"PLATFORM": "kalshi"})


def test_recent_questions_reads_one_page_of_closed_posts():
    session = Session(lambda m, u, kw: Response(body={"results": POSTS, "next": "more"}))
    questions = Platform(CRUCIBLE, session=session).recent_questions("series-2", 3)
    assert [q.post_id for q in questions] == [968, 972, 965]
    ((method, url, kwargs),) = session.calls
    assert (method, url) == ("GET", "https://competitions.mantic.com/api/posts/")
    assert kwargs["params"] == {"tournaments": "series-2", "statuses": "closed", "order_by": "-open_time", "limit": 3}


class SamplePlatform:
    def __init__(self):
        self.posted = []

    def recent_questions(self, tournament, count):
        return [parsed(0), parsed(1)][:count]

    def open_questions(self, tournament):
        raise AssertionError("a sample run lists no open questions")

    def post_forecast(self, q, payload):
        self.posted.append(q.question_id)

    def post_comment(self, post_id, text):
        self.posted.append(post_id)


def test_sample_dry_run_forecasts_closed_questions_and_posts_nothing(tmp_path):
    platform = SamplePlatform()
    reply = answer((3, 4, 5, 7, 9, 12, 16, 20, 25))
    model = ScriptedModel("flash", [reply])
    forecaster = Forecaster(model, lambda *args: {}, CRUCIBLE_SETTINGS, clock=lambda: NOW)
    out = tmp_path / "forecasts.json"
    code = cli.run(CRUCIBLE_SETTINGS, platform, forecaster, True, None, out, NOW, sample=1)
    assert code == 0 and platform.posted == []
    (record,) = json.loads(out.read_text())
    assert record["url"] == "https://competitions.mantic.com/questions/968/"
    assert len(record["payload"]["continuous_cdf"]) == 502


def test_sample_needs_dry_run():
    with pytest.raises(SystemExit):
        cli.main(["--platform", "crucible", "run", "--sample", "3"])


def test_backtest_skips_multi_resolution_questions():
    class Never:
        def forecast(self, *args, **kwargs):
            raise AssertionError("not forecast")

    summary = backtest.run([question("date", resolution="multiple_values")], Never())
    assert summary["questions"] == 0
