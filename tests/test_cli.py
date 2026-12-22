from datetime import timedelta

from charrua_forecaster import cli
from charrua_forecaster.config import Settings
from charrua_forecaster.pipeline import Forecast

from .fakes import NOW, question


class FakePlatform:
    def __init__(self, by_tournament, leaderboard=None):
        self.by_tournament = by_tournament
        self.board = leaderboard or []
        self.posted = []

    def open_questions(self, tournament):
        value = self.by_tournament[tournament]
        if isinstance(value, Exception):
            raise value
        return value

    def post_forecast(self, q, payload):
        self.posted.append(("forecast", q.question_id, payload))

    def post_comment(self, post_id, text):
        self.posted.append(("comment", post_id, text))

    def leaderboard(self, tournament):
        return self.board

    def username(self):
        return "charrua-bot"


class FakeForecaster:
    def __init__(self, fail_on=()):
        self.fail_on = set(fail_on)
        self.seen = []

    def forecast(self, q, full=False, as_of=None):
        self.seen.append((q.question_id, full))
        if q.question_id in self.fail_on:
            raise RuntimeError("boom")
        return Forecast(q, 0.3, {"probability_yes": 0.3}, "**Forecast:** 30.0%")


def closing(qid, hours, **kw):
    return question(question_id=qid, post_id=qid, close_time=NOW + timedelta(hours=hours), **kw)


SETTINGS = Settings(tournaments=("season", "minibench"), full_pipeline_tournaments=("season",))


def test_due_questions_skip_done_and_closing_and_sort_by_close():
    platform = FakePlatform(
        {
            "season": [
                closing(1, 5, tournament="season"),
                closing(2, 1, tournament="season"),
                closing(3, 2, already_forecast=True),
            ],
            "minibench": [closing(4, 0.05), closing(2, 1)],
        }
    )
    due, failures = cli.due_questions(platform, SETTINGS, NOW)
    assert [q.question_id for q in due] == [2, 1]
    assert failures == 0


def test_live_run_posts_forecast_then_comment_and_uses_the_full_pipeline_by_tournament():
    platform = FakePlatform({"season": [closing(1, 5, tournament="season")], "minibench": [closing(2, 3)]})
    forecaster = FakeForecaster()
    assert cli.run(SETTINGS, platform, forecaster, dry_run=False, limit=None, out=None, now=NOW) == 0
    assert [p[:2] for p in platform.posted] == [("forecast", 2), ("comment", 2), ("forecast", 1), ("comment", 1)]
    assert dict(forecaster.seen) == {1: True, 2: False}


def test_dry_run_posts_nothing_and_writes_the_forecasts(tmp_path):
    platform = FakePlatform({"season": [closing(1, 5)], "minibench": []})
    out = tmp_path / "out.json"
    assert cli.run(SETTINGS, platform, FakeForecaster(), dry_run=True, limit=None, out=out, now=NOW) == 0
    assert platform.posted == []
    assert '"probability_yes": 0.3' in out.read_text()


def test_one_failure_does_not_stop_the_rest_but_fails_the_run():
    platform = FakePlatform({"season": [closing(1, 5), closing(2, 6)], "minibench": RuntimeError("503")})
    code = cli.run(SETTINGS, platform, FakeForecaster(fail_on={1}), dry_run=False, limit=None, out=None, now=NOW)
    assert code == 1
    assert [p[:2] for p in platform.posted] == [("forecast", 2), ("comment", 2)]


def test_watch_lists_questions_open_too_long_without_a_forecast():
    platform = FakePlatform(
        {
            "season": [
                question(question_id=1, open_time=NOW - timedelta(hours=3)),
                question(question_id=2, open_time=NOW - timedelta(minutes=30)),
                question(question_id=3, open_time=NOW - timedelta(hours=5), already_forecast=True),
            ],
            "minibench": [],
        }
    )
    assert [q.question_id for q in cli.missed(platform, SETTINGS, NOW)] == [1]


def test_snapshot_finds_the_bot_on_the_leaderboard():
    board = [
        {"user": {"username": "other"}, "rank": 1},
        {"user": {"username": "charrua-bot"}, "rank": 57, "score": 300.5, "coverage": 40, "prize": 120.0},
    ]
    record = cli.snapshot(FakePlatform({}, board), Settings(tournaments=("season",)), NOW)
    assert record["bot"] == "charrua-bot"
    assert record["standings"]["season"] == {
        "entries": 2,
        "bot": {"rank": 57, "score": 300.5, "coverage": 40, "prize": 120.0},
    }
    assert record["frontier_credit_remaining_usd"] is None


def test_settings_from_env():
    settings = Settings.from_env({"TOURNAMENTS": "a, b", "FRONTIER_RESERVE_USD": "12", "GEMINI_MODEL": ""})
    assert settings.tournaments == ("a", "b")
    assert settings.frontier_reserve_usd == 12.0
    assert settings.gemini_model == Settings().gemini_model
    assert Settings.from_env({"TOURNAMENTS": ""}).tournaments == Settings().tournaments
