"""Questions as the bot sees them, parsed from Metaculus-platform post JSON."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

BINARY = "binary"
MULTIPLE_CHOICE = "multiple_choice"
NUMERIC = "numeric"
DISCRETE = "discrete"
DATE = "date"
CONTINUOUS = (NUMERIC, DISCRETE, DATE)
SUPPORTED = (BINARY, MULTIPLE_CHOICE, *CONTINUOUS)
# Crucible merged numeric and discrete into one wire type with discrete semantics.
_WIRE_ALIASES = {"quantitative": DISCRETE}


@dataclass(frozen=True)
class Question:
    post_id: int
    question_id: int
    type: str
    title: str
    url: str
    description: str = ""
    resolution_criteria: str = ""
    fine_print: str = ""
    unit: str = ""
    options: tuple[str, ...] = ()
    lower: float | None = None
    upper: float | None = None
    zero_point: float | None = None
    open_lower: bool = False
    open_upper: bool = False
    cdf_size: int = 201
    # Crucible Series 2 fields: the bin width (a ratio on a log scale), "day" or "week" for dates,
    # the bounds as the writer set them, and whether one forecast is scored against many values.
    precision: float | None = None
    date_granularity: str = ""
    nominal_lower: float | None = None
    nominal_upper: float | None = None
    multi_resolution: bool = False
    open_time: datetime | None = None
    close_time: datetime | None = None
    resolution: str | None = None
    already_forecast: bool = False
    # When our standing forecast was made and its values (the CDF, or [1 - p, p] for binary); None if unknown.
    my_forecast_time: datetime | None = None
    my_forecast_values: tuple[float, ...] = ()
    tournament: str = ""
    # Backtests only: the moment replayed (default: the open time) and the market price just before it.
    as_of: datetime | None = None
    market_prob: float | None = None

    @property
    def text(self) -> str:
        """Everything a forecaster should read about the question, in one block."""
        parts = [self.title]
        for label, body in (
            ("Background", self.description),
            ("Resolution criteria", self.resolution_criteria),
            ("Fine print", self.fine_print),
        ):
            if body.strip():
                parts.append(f"{label}:\n{body.strip()}")
        if self.options:
            parts.append("Options: " + "; ".join(self.options))
        if self.type in CONTINUOUS:
            parts.append(self.range_text())
        if self.multi_resolution:
            parts.append(
                "This question resolves to many values and the forecast is scored against each of them, "
                "so forecast how those values are spread."
            )
        return "\n\n".join(parts)

    def range_text(self) -> str:
        low = self.format_value(self.lower if self.nominal_lower is None else self.nominal_lower)
        high = self.format_value(self.upper if self.nominal_upper is None else self.nominal_upper)
        unit = f" {self.unit}" if self.unit and self.type != DATE else ""
        below = "can" if self.open_lower else "cannot"
        above = "can" if self.open_upper else "cannot"
        text = f"Range: {low} to {high}{unit}. The outcome {below} fall below {low} and {above} fall above {high}."
        if self.date_granularity:
            text += f" It resolves to the {self.date_granularity}."
        elif self.precision and self.zero_point is None:
            text += f" It resolves in steps of {self.precision:g}."
        return text

    def format_value(self, value: float | None) -> str:
        if value is None:
            return "?"
        if self.type == DATE:
            return datetime.fromtimestamp(value, tz=UTC).strftime("%Y-%m-%d")
        return f"{value:g}"


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _forecast_time(value) -> datetime | None:
    """A forecast's start time: Unix seconds on the Metaculus API, an ISO string elsewhere; None if neither."""
    if isinstance(value, bool) or value in (None, ""):
        return None
    if isinstance(value, int | float):
        return datetime.fromtimestamp(value, tz=UTC)
    try:
        return parse_time(str(value))
    except ValueError:
        return None


def parse_post(post: dict, site_url: str, tournament: str = "") -> list[Question]:
    """The forecastable questions in one post: one for a plain post, one per subquestion for a group."""
    url = f"{site_url}/questions/{post['id']}/"
    if post.get("question"):
        title = post.get("title") or post["question"].get("title", "")
        return _parsed([(post["question"], title)], post, url, tournament, {})
    group = post.get("group_of_questions")
    if group:
        shared = {key: group.get(key) or "" for key in ("description", "resolution_criteria", "fine_print")}
        members = [
            (sub, f"{post.get('title', '')} ({sub.get('label') or sub.get('title', '')})")
            for sub in group.get("questions", [])
        ]
        return _parsed(members, post, url, tournament, shared)
    return []


def _parsed(members, post, url, tournament, shared) -> list[Question]:
    questions = []
    for raw, title in members:
        kind = _WIRE_ALIASES.get(raw.get("type"), raw.get("type"))
        if kind not in SUPPORTED:
            continue
        scaling = raw.get("scaling") or {}
        inbound = scaling.get("inbound_outcome_count") or raw.get("inbound_outcome_count")
        my_forecasts = raw.get("my_forecasts") or {}
        latest = my_forecasts.get("latest") or {}
        questions.append(
            Question(
                post_id=int(post["id"]),
                question_id=int(raw["id"]),
                type=kind,
                title=title,
                url=url,
                description=raw.get("description") or shared.get("description", ""),
                resolution_criteria=raw.get("resolution_criteria") or shared.get("resolution_criteria", ""),
                fine_print=raw.get("fine_print") or shared.get("fine_print", ""),
                unit=raw.get("unit") or "",
                options=tuple(raw.get("options") or ()),
                lower=scaling.get("range_min"),
                upper=scaling.get("range_max"),
                zero_point=scaling.get("zero_point"),
                open_lower=bool(scaling.get("open_lower_bound", raw.get("open_lower_bound"))),
                open_upper=bool(scaling.get("open_upper_bound", raw.get("open_upper_bound"))),
                cdf_size=int(inbound) + 1 if inbound else 201,
                precision=raw.get("precision"),
                date_granularity=raw.get("date_granularity") or "",
                nominal_lower=scaling.get("nominal_min"),
                nominal_upper=scaling.get("nominal_max"),
                multi_resolution=bool(raw.get("multi_resolution")),
                open_time=parse_time(raw.get("open_time") or post.get("open_time")),
                close_time=parse_time(raw.get("scheduled_close_time") or post.get("scheduled_close_time")),
                resolution=None if raw.get("resolution") is None else str(raw["resolution"]),
                already_forecast=bool(latest),
                my_forecast_time=_forecast_time(latest.get("start_time")),
                my_forecast_values=tuple(float(v) for v in latest.get("forecast_values") or ()),
                tournament=tournament,
            )
        )
    return questions
