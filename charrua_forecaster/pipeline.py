"""One question in, one forecast and its comment out. The same core serves Metaculus and Crucible."""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime

from charrua_forecaster import aggregate, extract, fallback, numeric, prompts
from charrua_forecaster.comment import render_comment, summary
from charrua_forecaster.config import Settings
from charrua_forecaster.llm import Model, OpenRouter
from charrua_forecaster.questions import BINARY, MULTIPLE_CHOICE, Question
from charrua_forecaster.research import render

log = logging.getLogger(__name__)

OUTSIDE_VIEW_MISSING = "(not available)"
FLASH_TEMPERATURES = (0.3, 0.7, 1.0)
EXTRA_TEMPERATURES = (0.5, 0.9)
FRONTIER_TEMPERATURE = 0.5

Research = Callable[[Question, bool, datetime | None, datetime], dict[str, str]]


class ForecastError(RuntimeError):
    pass


@dataclass
class Member:
    model: str
    text: str = ""
    value: float | dict | list | None = None
    error: str = ""
    cost: float = 0.0


@dataclass
class Forecast:
    question: Question
    value: float | dict | list
    payload: dict
    comment: str
    members: list[Member] = field(default_factory=list)
    cost_usd: float = 0.0
    outside_view: str = ""


class Forecaster:
    def __init__(
        self,
        flash: Model,
        research: Research,
        settings: Settings,
        frontier: OpenRouter | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        strict_outside_view: bool = False,
    ) -> None:
        self.flash = flash
        self.research = research
        self.settings = settings
        self.frontier = frontier
        self.clock = clock
        self.strict_outside_view = strict_outside_view

    def forecast(
        self, question: Question, full: bool = False, as_of: datetime | None = None, allow_fallback: bool = False
    ) -> Forecast:
        """Research, a blind outside view, an ensemble of runs, then the mean.

        `full` adds the archive search and the frontier model. `as_of` replays a past moment.
        With `allow_fallback`, a question where no run gave a usable answer gets a neutral prior
        and a comment that says so, instead of an error.
        """
        today = as_of or self.clock()
        try:
            ask = prompts.base_rate_strict if self.strict_outside_view else prompts.base_rate
            outside_view = self.flash.complete(ask(question, today), temperature=0.3).text
        except Exception as error:  # the runs can still forecast without it
            log.warning("outside view for question %s failed: %s", question.question_id, error)
            outside_view = OUTSIDE_VIEW_MISSING
        sections = self.research(question, full, as_of, today)
        prompt = prompts.forecast(question, render(sections), outside_view, today)
        runs = [(self.flash, t) for t in FLASH_TEMPERATURES]
        if full and self.frontier_allowed():
            runs.append((self.frontier, FRONTIER_TEMPERATURE))
        members = self._run(runs, prompt, question)
        values = [m.value for m in members if m.value is not None]
        discrete_answer = question.type in (BINARY, MULTIPLE_CHOICE)
        if discrete_answer and aggregate.spread(values) > self.settings.disagreement_threshold:
            members += self._run([(self.flash, t) for t in EXTRA_TEMPERATURES], prompt, question)
            values = [m.value for m in members if m.value is not None]
        if not values:
            errors = "; ".join(f"{m.model}: {m.error}" for m in members)
            if not allow_fallback:
                raise ForecastError(f"no run gave a usable forecast ({errors})")
            return self._fallback(question, outside_view, sections, errors)
        value = self._combine(question, values)
        comment = render_comment(
            question, value, members, outside_view, sections, self.settings.binary_clamp, self.settings.binary_shrink
        )
        cost = sum(m.cost for m in members)
        return Forecast(question, value, payload(question, value), comment, members, cost, outside_view)

    def _fallback(self, question: Question, outside_view: str, sections: dict[str, str], errors: str) -> Forecast:
        value = fallback.prior(question, outside_view, self.settings.binary_clamp, self.settings.mc_floor)
        log.warning("question %s gets a neutral prior: no usable run (%s)", question.question_id, errors)
        comment = "\n".join(
            [
                f"**Forecast:** {summary(question, value)}",
                "",
                "No model run gave a usable answer before this question closes, so this is a neutral prior: "
                "the outside view's base rate for a yes/no question, otherwise a flat spread over the options "
                "or the range.",
                "Research used: " + (", ".join(sections) if sections else "none") + ".",
                "",
                "**Outside view:**",
                outside_view.strip()[:800],
            ]
        )
        return Forecast(question, value, payload(question, value), comment)

    def frontier_allowed(self) -> bool:
        """Only on a key with a spending limit (donated credit), and only above the reserve."""
        if self.frontier is None:
            return False
        try:
            remaining = self.frontier.remaining_usd()
        except Exception as error:
            log.warning("frontier credit check failed: %s", error)
            return False
        if remaining is None:
            log.warning("frontier key has no spending limit; skipping it so no personal money is spent")
            return False
        return remaining >= self.settings.frontier_reserve_usd

    def _run(self, runs: list[tuple[Model, float]], prompt: str, question: Question) -> list[Member]:
        with ThreadPoolExecutor(max_workers=len(runs)) as pool:
            return list(pool.map(lambda run: self._member(run[0], run[1], prompt, question), runs))

    def _member(self, model: Model, temperature: float, prompt: str, question: Question) -> Member:
        member = Member(model=model.name)
        try:
            reply = model.complete(prompt, temperature=temperature)
            member.text = reply.text
            member.cost = reply.cost_usd
            member.model = reply.model or member.model
            member.value = self._parse(reply.text, question)
        except Exception as error:  # a failed run is dropped; the others still count
            member.error = str(error)[:200]
            log.warning("run %s on question %s failed: %s", model.name, question.question_id, member.error)
        return member

    def _parse(self, text: str, question: Question) -> float | dict | list:
        if question.type == BINARY:
            return extract.probability(text)
        if question.type == MULTIPLE_CHOICE:
            return extract.option_probabilities(text, question.options)
        return numeric.from_percentiles(extract.percentiles(text, question), question, self.settings.tail_widening)

    def _combine(self, question: Question, values: list) -> float | dict | list:
        if question.type == BINARY:
            return aggregate.binary(values, self.settings.binary_clamp, self.settings.binary_shrink)
        if question.type == MULTIPLE_CHOICE:
            return aggregate.multiple_choice(values, self.settings.mc_floor)
        return numeric.legal(aggregate.continuous(values), question, self.settings.uniform_floor)


def payload(question: Question, value: float | dict | list) -> dict:
    if question.type == BINARY:
        return {"probability_yes": value}
    if question.type == MULTIPLE_CHOICE:
        return {"probability_yes_per_category": value}
    return {"continuous_cdf": value}
