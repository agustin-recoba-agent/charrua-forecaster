"""The reasoning comment posted with every forecast."""

from __future__ import annotations

from charrua_forecaster import numeric
from charrua_forecaster.questions import BINARY, MULTIPLE_CHOICE, Question

RUN_CHARS = 1800
OUTSIDE_VIEW_CHARS = 800
COMMENT_CHARS = 9000


def summary(question: Question, value) -> str:
    if question.type == BINARY:
        return f"{value:.1%}"
    if question.type == MULTIPLE_CHOICE:
        return ", ".join(f"{option}: {p:.0%}" for option, p in value.items())
    low, mid, high = (question.format_value(numeric.quantile(value, q, question)) for q in (0.05, 0.5, 0.95))
    return f"median {mid}, 90% interval {low} to {high}"


def render_comment(
    question: Question, value, members, outside_view: str, sections: dict[str, str], clamp, shrink: float = 1.0
) -> str:
    used = [m for m in members if m.value is not None]
    method = f"clamped to {clamp[0]:.0%}-{clamp[1]:.0%}." if question.type == BINARY else "with a floor on every bin."
    if question.type == BINARY and shrink < 1.0:
        method = f"weighted {shrink:.0%} with 50% for the rest, {method}"
    lines = [
        f"**Forecast:** {summary(question, value)}",
        "",
        f"Plain mean of {len(used)} model runs ({', '.join(m.model for m in used)}), {method}",
        "Research used: " + (", ".join(sections) if sections else "none") + ".",
        "",
        "**Outside view, written before the research:**",
        _trim(outside_view, OUTSIDE_VIEW_CHARS),
    ]
    for number, member in enumerate(used, start=1):
        heading = f"**Run {number} ({member.model}): {summary(question, member.value)}**"
        lines += ["", heading, _trim(member.text, RUN_CHARS)]
    return _trim("\n".join(lines), COMMENT_CHARS)


def _trim(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 15].rstrip() + " [shortened]"
