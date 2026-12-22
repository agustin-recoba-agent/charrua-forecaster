from charrua_forecaster.questions import DISCRETE, parse_post

from .fakes import binary_raw, post

SITE = "https://www.metaculus.com"


def test_plain_binary_post():
    raw = binary_raw(my_forecasts={"latest": {"forecast_values": [0.4, 0.6]}})
    (question,) = parse_post(post(7, raw), SITE, "minibench")
    assert question.post_id == 7 and question.question_id == 10
    assert question.url == "https://www.metaculus.com/questions/7/"
    assert question.already_forecast is True
    assert question.tournament == "minibench"
    assert question.close_time.isoformat() == "2026-12-06T15:00:00+00:00"
    assert "Resolution criteria:" in question.text


def test_group_unpacks_each_subquestion_with_shared_text():
    group = {
        "description": "Shared background.",
        "resolution_criteria": "Shared criteria.",
        "questions": [binary_raw(1, label="A", description=""), binary_raw(2, label="B", description="")],
    }
    questions = parse_post({"id": 3, "title": "Which one?", "group_of_questions": group}, SITE)
    assert [q.title for q in questions] == ["Which one? (A)", "Which one? (B)"]
    assert questions[0].description == "Shared background."


def test_crucible_quantitative_is_discrete_with_its_grid():
    raw = binary_raw(
        type="quantitative",
        scaling={"range_min": -0.5, "range_max": 9.5, "zero_point": None, "inbound_outcome_count": 10},
    )
    (question,) = parse_post(post(question=raw), "https://competitions.mantic.com", "series-2")
    assert question.type == DISCRETE
    assert question.cdf_size == 11
    assert question.url.startswith("https://competitions.mantic.com/questions/")


def test_unsupported_types_are_skipped():
    assert parse_post(post(question=binary_raw(type="conditional")), SITE) == []
    assert parse_post({"id": 5, "title": "Notebook"}, SITE) == []


def test_continuous_range_text_names_open_bounds():
    raw = binary_raw(
        type="numeric",
        unit="GW",
        scaling={
            "range_min": 0,
            "range_max": 50,
            "zero_point": None,
            "open_lower_bound": False,
            "open_upper_bound": True,
            "inbound_outcome_count": 200,
        },
    )
    (question,) = parse_post(post(question=raw), SITE)
    assert question.cdf_size == 201
    assert "cannot fall below 0 and can fall above 50" in question.text
