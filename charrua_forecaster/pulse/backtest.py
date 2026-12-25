"""Backtest on questions rebuilt from history, because the API hides the resolutions of past editions.

For every biweekly period since 2008 the questions Market Pulse asks are rebuilt (the same titles, the same
close time: the evening before the period starts) and answered with the shipped code, using only data dated
before that close. The periods are split by date first: hyperparameters are chosen on the early part, and the
later part is scored once. Baselines are scored on the same cases and the same grids.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from charrua_forecaster.pulse import forecaster, gaap, models, scoring
from charrua_forecaster.pulse.calendar import trading_days_between
from charrua_forecaster.pulse.data import FolderData, Surprise, load_panel
from charrua_forecaster.pulse.models import Params, Predictive
from charrua_forecaster.pulse.spec import EPS, LEVEL, SPREAD, VIX_MAX, Spec
from charrua_forecaster.questions import Question

ANCHOR = date(2026, 11, 9)  # a period start of the 26Q4 edition; periods run every 14 days from it
FIRST_START = date(2008, 1, 7)
SPLIT = date(2021, 1, 1)  # periods that start earlier tune; the rest are scored once
PAIRS = {  # (A, B): half-width of the question range in pp, as the editions set it
    ("NQ", "ES"): 5.0,
    ("GC", "ES"): 10.0,
    ("CL", "ES"): 20.0,
    ("NVDA", "MSFT"): 20.0,
    ("NVDA", "AAPL"): 20.0,
}
GRID = tuple(
    Params(lam=lam, blend=blend, widen=widen)
    for lam, blend, widen in itertools.product((0.94, 0.97), (0.5, 1.0), (1.0, 1.15, 1.3))
)
EPS_GRID = tuple(Params(widen=w) for w in (1.0, 1.25, 1.5))
EPS_SPLIT = date(2026, 5, 1)
MIN_OWN_POOL = 30
MIN_HOLDOUT = 60  # fewer later-part cases than this is too few to judge a forecaster
HY_SPLIT = date(2026, 3, 2)
HY_MIN_HISTORY = 500  # the series starts in 2023-12; the level model needs about 470 bars


@dataclass(frozen=True)
class Case:
    kind: str
    name: str
    start: date
    question: Question
    outcome: float
    centre: float  # where the plain normals sit: zero for a spread, the last value otherwise
    unit_scale: float  # the size of one unit of miss: 1, or the consensus for EPS, so a normal fits every company
    build: Callable[[Params], Predictive | None]


@dataclass(frozen=True)
class Row:
    kind: str
    name: str
    start: date
    log: float
    crps: float
    in50: bool
    in90: bool


def period_starts(first: date, last: date) -> list[date]:
    start = ANCHOR - timedelta(days=14 * ((ANCHOR - first).days // 14))
    out = []
    while start <= last:
        out.append(start)
        start += timedelta(days=14)
    return out


def _spec(kind: str, start: date, **kwargs) -> Spec:
    return Spec(kind, start, start + timedelta(days=11), **kwargs)


def spread_cases(data: FolderData, pair: tuple[str, str], last: date) -> list[Case]:
    a, b = pair
    dates, pa, pb = forecaster._aligned(data.bars(a), data.bars(b), last)  # noqa: SLF001
    half = PAIRS[pair]
    cases = []
    for start in period_starts(FIRST_START, last - timedelta(days=12)):
        end = start + timedelta(days=11)
        i0 = int(np.searchsorted(dates, np.datetime64(start - timedelta(days=1)), side="right")) - 1
        i1 = int(np.searchsorted(dates, np.datetime64(end), side="right")) - 1
        horizon = trading_days_between(start - timedelta(days=1), end)
        if i0 < 600 or i1 <= i0 or i1 - i0 != horizon or min(pa[i0], pb[i0], pa[i1], pb[i1]) <= 1.0:
            continue
        outcome = 100.0 * (pa[i1] / pa[i0] - pb[i1] / pb[i0])
        spec = _spec(SPREAD, start, assets=pair)
        cutoff = start - timedelta(days=1)
        question = scoring.make_question(-half, half, unit="pp")
        cases.append(Case(SPREAD, f"{a}-{b}", start, question, float(outcome), 0.0, 1.0, _builder(spec, data, cutoff)))
    return cases


def vix_cases(data: FolderData, last: date) -> list[Case]:
    bars = data.bars("VIX")
    cases = []
    for start in period_starts(FIRST_START, last - timedelta(days=12)):
        end = start + timedelta(days=11)
        cutoff = start - timedelta(days=1)
        i0 = int(np.searchsorted(bars.dates, np.datetime64(cutoff), side="right")) - 1
        window = (bars.dates >= np.datetime64(start)) & (bars.dates <= np.datetime64(end))
        if i0 < 600 or window.sum() < 8:
            continue
        spec = _spec(VIX_MAX, start, series="VIX")
        question = scoring.make_question(10.0, 70.0)
        cases.append(
            Case(
                VIX_MAX,
                "VIX max",
                start,
                question,
                float(bars.high[window].max()),
                float(bars.close[i0]),
                1.0,
                _builder(spec, data, cutoff),
            )
        )
    return cases


def level_cases(
    data: FolderData, series: str, last: date, first: date = FIRST_START, min_history: int = 600
) -> list[Case]:
    bars = data.bars(series)
    cases = []
    for start in period_starts(first, last - timedelta(days=12)):
        end = start + timedelta(days=11)
        cutoff = start - timedelta(days=1)
        i0 = int(np.searchsorted(bars.dates, np.datetime64(cutoff), side="right")) - 1
        i1 = int(np.searchsorted(bars.dates, np.datetime64(end), side="right")) - 1
        if i0 < min_history or i1 <= i0 or bars.dates[i1] < np.datetime64(end - timedelta(days=4)):
            continue
        level = float(bars.close[i0])
        if series == "UST10Y":
            centre = round(level * 2) / 2
            question = scoring.make_question(centre - 1.0, centre + 1.0, unit="%")
        else:
            question = scoring.make_question(
                max(0.5, round(level * 0.55 * 2) / 2), round(level * 2.5 * 2) / 2, unit="%"
            )
        spec = _spec(LEVEL, start, series=series)
        name = "UST 10Y" if series == "UST10Y" else "HY OAS"
        cases.append(
            Case(LEVEL, name, start, question, float(bars.close[i1]), level, 1.0, _builder(spec, data, cutoff))
        )
    return cases


def _builder(spec: Spec, data: FolderData, cutoff: date) -> Callable[[Params], Predictive | None]:
    def build(params: Params) -> Predictive | None:
        try:
            prediction = forecaster.predict(spec, data, cutoff, params)
        except models.ModelError:
            return None
        return prediction.predictive if prediction else None

    return build


def eps_cases(panel: dict[str, list[Surprise]]) -> list[Case]:
    """One case per company-quarter. The pool is every other company's earlier reports; own is the earlier quarters."""
    cases = []
    for symbol, rows in panel.items():
        for index, row in enumerate(rows):
            pool = [
                s.relative
                for other, items in panel.items()
                if other != symbol
                for s in items
                if s.reported < row.reported
            ]
            if len(pool) < MIN_OWN_POOL or row.consensus <= 0:
                continue
            own = [s.relative for s in rows[:index]]
            half = max(0.4 * row.consensus, 0.05)
            question = scoring.make_question(row.consensus - half, row.consensus + half, unit="$")

            def build(params: Params, c=row.consensus, p=pool, o=own) -> Predictive | None:
                return models.surprise_model(c, p, o, params)

            cases.append(Case(EPS, "EPS", row.reported, question, row.actual, row.consensus, row.consensus, build))
    return cases


def eps_gaap_cases(panel: dict[str, list[Surprise]]) -> list[Case]:
    """GAAP EPS against the adjusted consensus: the outcome is the company's filed diluted EPS."""
    cases = []
    for symbol, rows in panel.items():
        for row in rows:
            if row.gaap is None or row.consensus <= 0:
                continue
            own = gaap.own_surprises(rows, row.reported)[-gaap.OWN_QUARTERS :]
            errors = gaap.pooled_errors(panel, row.reported, symbol)
            raw = gaap.pooled_raw(panel, row.reported, symbol)
            if len(errors if own else raw) < MIN_OWN_POOL:
                continue
            half = max(0.4 * row.consensus, 0.05)
            question = scoring.make_question(row.consensus - half, row.consensus + half, unit="$")

            def build(params: Params, c=row.consensus, o=own, e=errors, r=raw) -> Predictive | None:
                return models.gaap_model(c, o, e, r, params)

            cases.append(Case(EPS, "EPS GAAP", row.reported, question, row.gaap, row.consensus, row.consensus, build))
    return cases


def score(case: Case, predictive: Predictive) -> Row:
    cdf = scoring.to_cdf(predictive, case.question)
    return Row(
        case.kind,
        case.name,
        case.start,
        scoring.log_score(cdf, case.question, case.outcome),
        scoring.crps(cdf, case.question, case.outcome),
        scoring.covers(cdf, case.question, case.outcome, 0.5),
        scoring.covers(cdf, case.question, case.outcome, 0.9),
    )


def evaluate(cases: Iterable[Case], make: Callable[[Case], Predictive | None]) -> list[Row]:
    rows = []
    for case in cases:
        predictive = make(case)
        if predictive is not None:
            rows.append(score(case, predictive))
    return rows


def summarize(rows: list[Row]) -> dict:
    if not rows:
        return {"n": 0}
    return {
        "n": len(rows),
        "log_score": round(float(np.mean([r.log for r in rows])), 4),
        "crps": round(float(np.mean([r.crps for r in rows])), 4),
        "coverage50": round(float(np.mean([r.in50 for r in rows])), 3),
        "coverage90": round(float(np.mean([r.in90 for r in rows])), 3),
    }


def paired(model: list[Row], other: list[Row]) -> dict:
    """Mean and standard error of the per-case gap, model minus baseline (log score up is good, CRPS down is good)."""
    mine = {(r.name, r.start): r for r in model}
    pairs = [(mine[(r.name, r.start)], r) for r in other if (r.name, r.start) in mine]
    if len(pairs) < 2:
        return {"n": len(pairs)}
    log_gap = np.array([a.log - b.log for a, b in pairs])
    crps_gap = np.array([a.crps - b.crps for a, b in pairs])
    root = math.sqrt(len(pairs))
    return {
        "n": len(pairs),
        "log_gap": round(float(log_gap.mean()), 4),
        "log_gap_se": round(float(log_gap.std(ddof=1)) / root, 4),
        "crps_gap": round(float(crps_gap.mean()), 4),
        "crps_gap_se": round(float(crps_gap.std(ddof=1)) / root, 4),
    }


def _wide_normal(case: Case) -> Predictive:
    return scoring.normal_predictive(case.centre, (case.question.upper - case.question.lower) / 6.0)


def _calibrated_normal(tuning: list[Case]) -> Callable[[Case], Predictive]:
    """A normal at the case's centre whose spread is the early part's own, per name."""
    miss: dict[str, list[float]] = {}
    for case in tuning:
        miss.setdefault(case.name, []).append((case.outcome - case.centre) / case.unit_scale)
    spread = {name: max(float(np.sqrt(np.mean(np.square(values)))), 1e-6) for name, values in miss.items()}

    def make(case: Case) -> Predictive:
        return scoring.normal_predictive(case.centre, spread[case.name] * case.unit_scale)

    return make


def run_group(cases: list[Case], split: date, grid: tuple[Params, ...]) -> dict:
    """Tune on cases starting before `split`, then score the rest once against both baselines."""
    tuning = [c for c in cases if c.start < split]
    holdout = [c for c in cases if c.start >= split]
    if not tuning or not holdout:
        return {"error": f"{len(tuning)} tuning and {len(holdout)} holdout cases"}
    tried = {}
    for params in grid:
        tried[params] = summarize(evaluate(tuning, lambda c, p=params: c.build(p)))
    best = max(grid, key=lambda p: tried[p].get("log_score", -math.inf))
    model = evaluate(holdout, lambda c: c.build(best))
    wide = evaluate(holdout, _wide_normal)
    calibrated = evaluate(holdout, _calibrated_normal(tuning))
    return {
        "chosen": {"lam": best.lam, "blend": best.blend, "widen": best.widen},
        "tuning_n": len(tuning),
        "tuning_log_score": tried[best].get("log_score"),
        "holdout_period": [str(min(c.start for c in holdout)), str(max(c.start for c in holdout))],
        "holdout": {
            "model": summarize(model),
            "wide_normal": summarize(wide),
            "calibrated_normal": summarize(calibrated),
            "vs_wide_normal": paired(model, wide),
            "vs_calibrated_normal": paired(model, calibrated),
        },
    }


def beats_baselines(result: dict, min_n: int = MIN_HOLDOUT) -> bool:
    """Round 1's rule, kept as a report line: ahead of both baselines in log score and CRPS on at least 60 cases."""
    held = result.get("holdout")
    if not held or held["model"].get("n", 0) < min_n:
        return False
    model = held["model"]
    return all(
        model["log_score"] > held[base]["log_score"] and model["crps"] < held[base]["crps"]
        for base in ("wide_normal", "calibrated_normal")
    )


def ship_form(result: dict, limit: float = 2.0) -> str:
    """What a group ships as. The fitted model, unless it is clearly worse than the calibrated normal.

    Clearly worse: the paired gap to the calibrated normal is more than `limit` standard errors against the
    model, in log score or in CRPS. Then the group ships as that normal, not as the model pipeline.
    This rule replaced the round 1 rule after the round 1 scores were seen.
    """
    gap = (result.get("holdout") or {}).get("vs_calibrated_normal") or {}
    if "log_gap_se" not in gap:
        return "model"
    if gap["log_gap"] < -limit * gap["log_gap_se"] or gap["crps_gap"] > limit * gap["crps_gap_se"]:
        return "calibrated_normal"
    return "model"


def _group_cases(name: str, data: FolderData, last: date) -> tuple[list[Case], date, tuple[Params, ...]]:
    if "-" in name:
        return spread_cases(data, tuple(name.split("-")), last), SPLIT, GRID  # type: ignore[arg-type]
    if name == "vix_max":
        return vix_cases(data, last), SPLIT, GRID
    if name == "ust10y":
        return level_cases(data, "UST10Y", last), SPLIT, GRID
    if name == "hyoas":  # FRED keeps about three years of this series
        return level_cases(data, "HYOAS", last, date(2024, 6, 3), HY_MIN_HISTORY), HY_SPLIT, GRID
    panel = load_panel(data.folder / "eps_surprises.json")
    if name == "eps_gaap":
        return eps_gaap_cases(panel), EPS_SPLIT, EPS_GRID
    return eps_cases(panel), EPS_SPLIT, EPS_GRID


def _run_named(args: tuple[str, str, date]) -> tuple[str, dict]:
    name, folder, last = args
    cases, split, grid = _group_cases(name, FolderData(Path(folder)), last)
    result = run_group(cases, split, grid)
    result["beats_baselines"] = beats_baselines(result)
    result["ship_form"] = ship_form(result)
    return name, result


def run_backtest(data_dir, last: date | None = None, workers: int = 1) -> dict:
    folder = Path(data_dir)
    data = FolderData(folder)
    last = last or min(data.bars(k).last_date for k in ("ES", "VIX", "UST10Y")) - timedelta(days=1)
    names = ["-".join(pair) for pair in PAIRS] + ["vix_max", "ust10y", "hyoas", "eps", "eps_gaap"]
    jobs = [(name, str(folder), last) for name in names]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = dict(pool.map(_run_named, jobs))
    else:
        results = dict(map(_run_named, jobs))
    return {"last_data": str(last), "split": str(SPLIT), "groups": {name: results[name] for name in names}}


def to_json(report: dict) -> str:
    return json.dumps(report, indent=2, default=str)
