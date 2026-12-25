"""Read a question's title and text into what to forecast. Anything unclear gives `None`, never a guess."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

from charrua_forecaster.questions import BINARY, CONTINUOUS, Question

SPREAD, VIX_MAX, LEVEL, EPS = "spread", "vix_max", "level", "eps"
MONTHS = {
    m: i for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1)
}
CURLY_APOSTROPHE = "\N{RIGHT SINGLE QUOTATION MARK}"

# Names as they appear in titles -> data key. Futures are the series the question names.
ASSETS = {
    "nasdaq-100 futures": "NQ",
    "gold futures": "GC",
    "crude oil futures": "CL",
    "s&p 500 futures": "ES",
    "nvidia": "NVDA",
    "microsoft": "MSFT",
    "apple": "AAPL",
}
LEVEL_SERIES = {
    "ust 10y yield": "UST10Y",
    "ice bofa us high yield option-adjusted spread": "HYOAS",
}
COMPANIES = {
    "nvidia": "NVDA",
    "apple": "AAPL",
    "tesla": "TSLA",
    "amd": "AMD",
    "amazon": "AMZN",
    "meta": "META",
    "microsoft": "MSFT",
    "google": "GOOGL",
    "alphabet": "GOOGL",
}
# Companies whose published Market Pulse EPS results equal their GAAP diluted EPS and not the adjusted figure
# (checked against the results shown on the question pages for 25Q2 and 26Q1 to 26Q4, and against the SEC filings).
# A question text that names a basis wins; with no text, a company in this table resolves on its basis here,
# and any other company is not forecast.
EPS_BASIS_PROVEN = {"AAPL": "gaap", "AMD": "gaap", "AMZN": "gaap", "META": "gaap", "NVDA": "gaap", "MSFT": "gaap"}

_SPREAD_TITLE = re.compile(
    r"^how much will (?P<a>.+?) (?:total )?(?:stock )?(?:price )?returns? exceed (?P<b>.+?)(?:'s)? "
    r"in (?:these|the following) biweekly periods"
)
_OUTPERFORM_TITLE = re.compile(r"^will (?P<a>.+? futures) outperform (?P<b>s&p 500 futures) in total price return")
_LABEL = re.compile(r"\?\s*\((?P<label>.+)\)\s*$")
_PERIOD = re.compile(
    r"^(?P<m1>[A-Za-z]{3,9})\.? (?P<d1>\d{1,2})\s*[-\N{EN DASH}]\s*(?:(?P<m2>[A-Za-z]{3,9})\.? )?(?P<d2>\d{1,2})\b"
)
_EPS_TITLE = re.compile(r"first reported earnings per share after (?P<month>[a-z]+) (?P<year>\d{4})")


@dataclass(frozen=True)
class Spec:
    kind: str
    start: date | None = None  # first day of the period, when the question has one
    end: date | None = None
    assets: tuple[str, str] | None = None  # SPREAD: (A, B) for "A's return minus B's"
    series: str = ""  # LEVEL and VIX_MAX: the data key
    company: str = ""  # EPS: the ticker
    boundary: date | None = None  # EPS: the report must come after the end of this month
    eps_basis: str = ""  # EPS: "gaap" or "adjusted"
    binary: bool = False  # SPREAD asked as "will A beat B"

    @property
    def key(self) -> str:
        """What `PULSE_KINDS` lists: a spread pair such as "NQ-ES", "vix_max", "ust10y", "hyoas" or "eps"."""
        if self.kind == SPREAD:
            return "-".join(self.assets or ())
        return self.series.lower() if self.kind == LEVEL else self.kind


def parse_spec(question: Question) -> Spec | None:
    title = question.title.strip()
    lowered = title.lower().replace(CURLY_APOSTROPHE, "'")
    if "first reported earnings per share" in lowered:
        return _eps(question, lowered)
    return _period_question(question, title, lowered)


def _period_question(question: Question, title: str, lowered: str) -> Spec | None:
    period = _period(question, title)
    if period is None:
        return None
    start, end = period
    match = _SPREAD_TITLE.match(lowered)
    if match and question.type in CONTINUOUS and question.unit.lower() in ("pp", "%"):
        assets = tuple(ASSETS.get(_clean(match[g])) for g in ("a", "b"))
        if None in assets or assets[0] == assets[1]:
            return None
        return Spec(SPREAD, start, end, assets=assets)  # type: ignore[arg-type]
    match = _OUTPERFORM_TITLE.match(lowered)
    if match and question.type == BINARY:
        assets = tuple(ASSETS.get(_clean(match[g])) for g in ("a", "b"))
        return None if None in assets else Spec(SPREAD, start, end, assets=assets, binary=True)  # type: ignore[arg-type]
    if question.type not in CONTINUOUS:
        return None
    if "maximum intraday value of the vix" in lowered:
        return Spec(VIX_MAX, start, end, series="VIX")
    for name, key in LEVEL_SERIES.items():
        if f"ending value of the {name}" in lowered:
            return Spec(LEVEL, start, end, series=key)
    return None


def _clean(name: str) -> str:
    return name.strip().rstrip(".").removesuffix("'s").strip()


def _period(question: Question, title: str) -> tuple[date, date] | None:
    """The first and last day of the period in the label, with the year taken from the close time."""
    match = _LABEL.search(title)
    if not match or question.close_time is None:
        return None
    parts = _PERIOD.match(match["label"].strip())
    if not parts:
        return None
    first_month = MONTHS.get(parts["m1"][:3].lower())
    second_month = MONTHS.get((parts["m2"] or parts["m1"])[:3].lower())
    if not first_month or not second_month:
        return None
    close = question.close_time.date()
    for year in (close.year - 1, close.year, close.year + 1):
        try:
            start = date(year, first_month, int(parts["d1"]))
        except ValueError:
            continue
        if abs((start - close).days) <= 5:
            end_year = year + (second_month < first_month)
            try:
                end = date(end_year, second_month, int(parts["d2"]))
            except ValueError:
                return None
            return (start, end) if timedelta(days=3) <= end - start <= timedelta(days=20) else None
    return None


def _eps(question: Question, lowered: str) -> Spec | None:
    match = _EPS_TITLE.search(lowered)
    label = _LABEL.search(question.title)
    if not match or not label or question.type not in CONTINUOUS or question.unit not in ("$", "USD"):
        return None
    name = label["label"].strip().lower()
    company = COMPANIES.get(name) or (name.upper() if re.fullmatch(r"[a-z]{1,5}", name) else "")
    month = MONTHS.get(match["month"][:3])
    if not company or not month:
        return None
    year = int(match["year"])
    boundary = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
    return Spec(EPS, company=company, boundary=boundary, eps_basis=eps_basis(question.text))


def eps_basis(text: str) -> str:
    """ "adjusted" or "gaap" when the text says so unambiguously, else an empty string."""
    lowered = text.lower()
    non_gaap = bool(re.search(r"non-?\s?gaap|adjusted", lowered))
    gaap = bool(re.search(r"(?<!non-)(?<!non )\bgaap\b", lowered))
    if non_gaap and gaap:
        return ""  # a text that names both leaves it open which one resolves
    if non_gaap:
        return "adjusted"
    return "gaap" if gaap else ""
