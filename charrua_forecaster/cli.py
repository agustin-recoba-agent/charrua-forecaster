"""Command line: run, backtest, watch and snapshot."""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import requests

from charrua_forecaster import backtest, calibration
from charrua_forecaster.config import Settings
from charrua_forecaster.llm import CachingModel, Gemini, GeminiPool, OpenRouter, RateLimiter
from charrua_forecaster.pipeline import Forecaster, ForecastError
from charrua_forecaster.platform import SITES, Platform
from charrua_forecaster.pulse import backtest as pulse_backtest
from charrua_forecaster.pulse import data as pulse_data
from charrua_forecaster.pulse.forecaster import PulseForecaster
from charrua_forecaster.pulse.schedule import update_due, worth_posting
from charrua_forecaster.questions import Question
from charrua_forecaster.research import AskNews, Researcher
from charrua_forecaster.websearch import PageFetcher, SearxngService, WebSearch

log = logging.getLogger("charrua_forecaster")


def build_platform(settings: Settings) -> Platform:
    token = settings.crucible_token if settings.platform == "crucible" else settings.metaculus_token
    return Platform(SITES[settings.platform], token)


def build_forecaster(
    settings: Settings,
    frontier: bool = True,
    free_news: bool = True,
    cache_dir: Path | None = None,
    strict_outside_view: bool = False,
) -> Forecaster:
    if not settings.gemini_api_key:
        raise SystemExit("GEMINI_API_KEY is not set")
    limiter = RateLimiter(settings.gemini_rpm)
    names = [settings.gemini_model, *(m for m in settings.gemini_fallback_models if m != settings.gemini_model)]
    flash = GeminiPool(
        [
            Gemini(
                name,
                settings.gemini_api_key,
                limiter=limiter,
                timeout=settings.gemini_timeout,
                retry_budget=settings.gemini_retry_budget,
            )
            for name in names
        ]
    )
    if cache_dir:  # every answer is kept, so a rerun never repeats a request
        cache_dir.mkdir(parents=True, exist_ok=True)
        flash = CachingModel(flash, cache_dir / "answers.jsonl")
    asknews = AskNews(settings.asknews_client_id, settings.asknews_secret) if settings.asknews_client_id else None
    session = requests.Session()
    web = None
    if settings.web_search == "searxng":  # the container only starts when a question needs research
        web = WebSearch(SearxngService(settings.searxng_url), session, PageFetcher(session))
    researcher = Researcher(
        session,
        flash,
        asknews,
        settings.fred_api_key,
        web=web,
        gemini_search=settings.web_search == "gemini",
        search_budget=settings.search_budget,
        free_news=free_news,
    )
    # Metaculus donates the frontier credit for its own tournaments only.
    use_frontier = frontier and settings.openrouter_api_key and settings.platform == "metaculus"
    model = None
    if use_frontier:
        model = OpenRouter(settings.frontier_model, settings.openrouter_api_key, settings.frontier_max_tokens)
    if cache_dir:
        researcher = backtest.CachingResearch(researcher, cache_dir / "research.jsonl")
    return Forecaster(flash, researcher, settings, model, strict_outside_view=strict_outside_view)


def build_pulse(settings: Settings) -> PulseForecaster | None:
    """The statistical forecaster for Market Pulse questions, or None when the mode is off."""
    if not settings.pulse or settings.platform != "metaculus":
        return None
    return PulseForecaster(pulse_data.LiveData(), kinds=settings.pulse_kinds, normal_kinds=settings.pulse_normal_kinds)


def due_questions(platform: Platform, settings: Settings, now: datetime) -> tuple[list[Question], int]:
    """Open questions that can still be answered, soonest close first.

    Those are the ones without our forecast and, in a Market Pulse tournament only, the ones with a forecast
    that are inside the update window (see `pulse.schedule`).
    """
    found: dict[int, Question] = {}
    failures = 0
    for tournament in settings.tournaments:
        try:
            for question in platform.open_questions(tournament):
                found.setdefault(question.question_id, question)
        except Exception as error:
            log.error("cannot list tournament %s: %s", tournament, error)
            failures += 1
    soonest = now + timedelta(minutes=settings.min_minutes_before_close)
    due = [
        q
        for q in found.values()
        if (not q.already_forecast or update_due(q, settings, now)) and (q.close_time is None or q.close_time > soonest)
    ]
    far = datetime.max.replace(tzinfo=UTC)
    return sorted(due, key=lambda q: q.close_time or far), failures


def with_discovered_tournaments(platform: Platform, settings: Settings, now: datetime) -> Settings:
    """Add the bot tournaments and Market Pulse editions that are open now, so a new season needs no variable change.

    MiniBench needs no help: its slug always points at the current round. A Market Pulse edition joins the
    list but not the full pipeline: its questions use the statistical forecasters, or the Flash runs.
    """
    try:
        found = platform.active_bot_tournaments(now)
    except Exception as error:  # the configured list still works
        log.warning("cannot look up open bot tournaments: %s", error)
        found = []
    try:
        pulse = platform.active_pulse_tournaments(now) if settings.pulse else []
    except Exception as error:
        log.warning("cannot look up open Market Pulse tournaments: %s", error)
        pulse = []
    new = tuple(slug for slug in found if slug not in settings.tournaments)
    new_pulse = tuple(slug for slug in pulse if slug not in settings.tournaments)
    if new or new_pulse:
        log.info("also forecasting open tournaments: %s", ", ".join(new + new_pulse))
    return dataclasses.replace(
        settings,
        tournaments=settings.tournaments + new + new_pulse,
        full_pipeline_tournaments=settings.full_pipeline_tournaments + new,
        pulse_tournaments=settings.pulse_tournaments
        + tuple(s for s in new_pulse if s not in settings.pulse_tournaments),
    )


def run(
    settings: Settings,
    platform: Platform,
    forecaster: Forecaster,
    dry_run: bool,
    limit: int | None,
    out: Path | None,
    now: datetime,
    sample: int = 0,
    clock: Callable[[], float] = time.monotonic,
    pulse: PulseForecaster | None = None,
) -> int:
    """Forecast due questions, or with `sample`, that many recently closed questions per tournament.

    The run stops starting questions after `run_budget_minutes`; the soonest-closing ones go first, so
    what it leaves is what has the most time left for the next run.
    """
    if sample:
        questions = [q for t in settings.tournaments for q in platform.recent_questions(t, sample)]
        failures = 0
    else:
        questions, failures = due_questions(platform, settings, now)
    log.info("%d questions to forecast", len(questions))
    records = []
    started = clock()
    budget_seconds = settings.run_budget_minutes * 60
    selected = questions[:limit]
    for done, question in enumerate(selected):
        elapsed = clock() - started
        if elapsed > budget_seconds:
            log.warning(
                "run budget of %g minutes spent; %d questions wait for the next run",
                settings.run_budget_minutes,
                len(selected) - done,
            )
            break
        # Close to the deadline a neutral prior beats no forecast; earlier, the next run tries again.
        soon = now + timedelta(seconds=elapsed, minutes=settings.fallback_minutes)
        closing = question.close_time is not None and question.close_time <= soon
        try:
            moment = now + timedelta(seconds=elapsed)
            forecast = _pulse_forecast(pulse, settings, question, moment)
            if question.already_forecast and not sample:  # an update: only a statistical forecast with news counts
                if forecast is None or not worth_posting(question, forecast, settings):
                    log.info("no update for %s", question.url)
                    continue
            elif forecast is None:
                forecast = forecaster.forecast(
                    question, full=question.tournament in settings.full_pipeline_tournaments, allow_fallback=closing
                )
            if not dry_run:
                platform.post_forecast(question, forecast.payload)
                platform.post_comment(question.post_id, forecast.comment)
            log.info("%s %s: %s", "would post" if dry_run else "posted", question.url, forecast.comment.splitlines()[0])
            records.append(
                {
                    "url": question.url,
                    "payload": forecast.payload,
                    "comment": forecast.comment,
                    "cost_usd": forecast.cost_usd,
                    "made_at": moment.isoformat(),
                    "update": question.already_forecast and not sample,
                }
            )
        except ForecastError as error:  # every run failed and there is time left: retry on the next run
            log.warning("question %s deferred to the next run: %s", question.url, error)
        except Exception as error:  # one question failing must not stop the others
            log.error("question %s failed: %s", question.url, error)
            failures += 1
    if out:
        out.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return 1 if failures else 0


def _pulse_forecast(pulse: PulseForecaster | None, settings: Settings, question: Question, moment: datetime):
    """The statistical forecast of a Market Pulse question, or None: not one, not recognised, or its data failed."""
    if pulse is None or not settings.is_pulse(question.tournament):
        return None
    try:
        return pulse.forecast(question, moment)
    except Exception as error:  # the model pipeline can still answer a new question
        log.warning("statistical forecast of %s failed: %s", question.url, error)
        return None


def missed(platform: Platform, settings: Settings, now: datetime) -> list[Question]:
    """Questions open long enough to have a forecast that still have none."""
    cutoff = now - timedelta(hours=settings.missed_after_hours)
    return [
        q
        for tournament in settings.tournaments
        for q in platform.open_questions(tournament)
        if not q.already_forecast and q.open_time and q.open_time <= cutoff
    ]


def snapshot(platform: Platform, settings: Settings, now: datetime) -> dict:
    username = platform.username()
    standings = {}
    for tournament in settings.tournaments:
        try:
            entries = platform.leaderboard(tournament)
        except Exception as error:
            standings[tournament] = {"error": str(error)[:200]}
            continue
        mine = next((e for e in entries if (e.get("user") or {}).get("username") == username), None)
        bot = {k: mine.get(k) for k in ("rank", "score", "coverage", "prize")} if mine else None
        standings[tournament] = {"entries": len(entries), "bot": bot}
    remaining = None
    if settings.openrouter_api_key:
        try:
            remaining = OpenRouter(settings.frontier_model, settings.openrouter_api_key, 1).remaining_usd()
        except Exception as error:
            log.warning("credit check failed: %s", error)
    return {
        "date": now.date().isoformat(),
        "bot": username,
        "standings": standings,
        "frontier_credit_remaining_usd": remaining,
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="charrua_forecaster")
    parser.add_argument("--platform", choices=sorted(SITES))
    parser.add_argument("--tournament", action="append", help="overrides TOURNAMENTS; repeatable")
    commands = parser.add_subparsers(dest="command", required=True)
    run_cmd = commands.add_parser("run", help="forecast open questions and post them")
    run_cmd.add_argument("--dry-run", action="store_true", help="forecast but post nothing")
    run_cmd.add_argument("--limit", type=int)
    run_cmd.add_argument("--out", type=Path, help="write the forecasts as JSON")
    run_cmd.add_argument(
        "--sample", type=int, default=0, help="with --dry-run: forecast this many recently closed questions instead"
    )
    test = commands.add_parser("backtest", help="score the bot on resolved questions; posts nothing")
    test.add_argument("--source", choices=("manifold", "metaculus", "file"), default="manifold")
    test.add_argument("--file", type=Path, help="questions as JSON lines (with --source file)")
    test.add_argument("--save", type=Path, help="also write the questions as JSON lines")
    test.add_argument("--limit", type=int, default=30)
    test.add_argument(
        "--closed-after",
        type=date.fromisoformat,
        required=True,
        help="only questions that closed after this date (set it after the model cutoff)",
    )
    test.add_argument("--frontier", action="store_true", help="also spend frontier credit")
    test.add_argument(
        "--no-free-news", action="store_true", help="leave out the keyless headlines: the baseline before they existed"
    )
    test.add_argument("--out", type=Path, help="write one scored row per question")
    test.add_argument("--workers", type=int, default=1, help="questions replayed at the same time")
    test.add_argument("--cache", type=Path, help="folder that keeps every model answer and research section")
    test.add_argument("--strict-outside-view", action="store_true", help="use the stricter outside-view prompt")
    data = commands.add_parser("dataset", help="collect resolved Manifold questions and split them by close date")
    data.add_argument("--closed-after", type=date.fromisoformat, required=True)
    data.add_argument("--min-traders", type=int, default=20)
    data.add_argument("--min-days", type=float, default=3.0)
    data.add_argument("--holdout-fraction", type=float, default=0.5)
    data.add_argument("--out-dir", type=Path, required=True)
    calib = commands.add_parser("calibrate", help="fit candidate changes on tuning rows, score them on the holdout")
    calib.add_argument("--tuning", type=Path, required=True, help="rows written by backtest --out")
    calib.add_argument("--holdout", type=Path, required=True)
    calib.add_argument("--strict-tuning", type=Path)
    calib.add_argument("--strict-holdout", type=Path)
    commands.add_parser("watch", help="exit 1 and list questions left without a forecast")
    commands.add_parser("pulse-sources", help="check that every Market Pulse data source answers from here")
    pulse_fetch = commands.add_parser("pulse-data", help="save the Market Pulse price and earnings history")
    pulse_fetch.add_argument("--out-dir", type=Path, required=True)
    pulse_test = commands.add_parser("pulse-backtest", help="score the statistical forecasters on rebuilt questions")
    pulse_test.add_argument("--data", type=Path, required=True, help="a folder written by pulse-data")
    pulse_test.add_argument("--out", type=Path, help="write the report as JSON")
    pulse_test.add_argument("--workers", type=int, default=1, help="question groups scored at the same time")
    pulse_real = commands.add_parser("pulse-real", help="score the forecasters on questions with published results")
    pulse_real.add_argument("--published", type=Path, required=True, help="the file of published results")
    pulse_real.add_argument("--data", type=Path, required=True, help="a folder written by pulse-data")
    pulse_real.add_argument("--out", type=Path)
    snap = commands.add_parser("snapshot", help="write leaderboard standing and credit left")
    snap.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run" and args.sample and not args.dry_run:
        parser.error("--sample needs --dry-run")

    env = {**os.environ, "PLATFORM": args.platform} if args.platform else os.environ
    settings = Settings.from_env(env)
    if args.tournament:
        settings = Settings(**{**settings.__dict__, "tournaments": tuple(args.tournament)})
    now = datetime.now(UTC)
    platform = build_platform(settings)
    if args.command in ("run", "watch") and settings.platform == "metaculus" and not args.tournament:
        settings = with_discovered_tournaments(platform, settings, now)

    if args.command == "pulse-sources":
        return _pulse_sources()
    if args.command == "pulse-data":
        return _pulse_data(args)
    if args.command == "pulse-backtest":
        return _pulse_backtest(args)
    if args.command == "pulse-real":
        return _pulse_real(args)
    if args.command == "dataset":
        return _dataset(args)
    if args.command == "calibrate":
        return _calibrate(args)
    if args.command == "run":
        return run(
            settings,
            platform,
            build_forecaster(settings),
            args.dry_run,
            args.limit,
            args.out,
            now,
            args.sample,
            pulse=build_pulse(settings),
        )
    if args.command == "backtest":
        return _backtest(args, settings, platform)
    if args.command == "watch":
        late = missed(platform, settings, now)
        for question in late:
            print(f"- {question.url} {question.title} (opened {question.open_time:%Y-%m-%d %H:%M} UTC)")
        return 1 if late else 0
    record = snapshot(platform, settings, now)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return 0


def _pulse_sources() -> int:
    """Fetch every source into a scratch folder and print one line each; exit 1 if any failed."""
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        status = pulse_data.fetch_all(Path(folder), pulse_data.PANEL_SYMBOLS[:6])
        live = pulse_data.LiveData()
        for symbol in ("NVDA", "AAPL"):
            try:
                row = live.consensus(symbol)
                status[f"consensus:{symbol}"] = (
                    f"ok {row.eps_mean} for quarter ending {row.quarter_end}" if row else "none"
                )
            except Exception as error:
                status[f"consensus:{symbol}"] = f"FAILED {error}"
    for name, line in status.items():
        print(f"{name}: {line}")
    return 1 if any("FAILED" in line for line in status.values()) else 0


def _pulse_data(args) -> int:
    status = pulse_data.fetch_all(args.out_dir, pulse_data.PANEL_SYMBOLS)
    for name, line in status.items():
        print(f"{name}: {line}")
    return 1 if any("FAILED" in line for line in status.values()) else 0


def _pulse_backtest(args) -> int:
    report = pulse_backtest.run_backtest(args.data, workers=args.workers)
    text = pulse_backtest.to_json(report)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def _pulse_real(args) -> int:
    from charrua_forecaster.pulse import real

    text = json.dumps(real.run(args.published, args.data), indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def _backtest(args, settings: Settings, platform: Platform) -> int:
    if args.source == "file":
        if not args.file:
            raise SystemExit("--source file needs --file")
        questions = backtest.load(args.file)
    elif args.source == "manifold":
        questions = backtest.manifold_questions(requests.Session(), args.limit, args.closed_after)
    else:
        questions = [q for t in settings.tournaments for q in platform.resolved_questions(t)]
    cutoff = datetime.combine(args.closed_after, datetime.min.time(), UTC)
    questions = [q for q in questions if q.close_time and q.close_time >= cutoff][: args.limit]
    if args.save:
        backtest.save(questions, args.save)
    forecaster = build_forecaster(
        settings,
        frontier=args.frontier,
        free_news=not args.no_free_news,
        cache_dir=args.cache,
        strict_outside_view=args.strict_outside_view,
    )
    summary = backtest.run(questions, forecaster, args.out, args.frontier, args.workers)
    print(json.dumps(summary, indent=2))
    return 0 if summary["scored"] else 1


def _dataset(args) -> int:
    """Write every question, then the tuning and holdout files, before any model runs."""
    questions = backtest.manifold_dataset(requests.Session(), args.closed_after, args.min_traders, args.min_days)
    tuning, holdout = backtest.split_by_date(questions, args.holdout_fraction)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    backtest.save(questions, args.out_dir / "all.jsonl")
    backtest.save(tuning, args.out_dir / "tuning.jsonl")
    backtest.save(holdout, args.out_dir / "holdout.jsonl")
    print(json.dumps({"questions": len(questions), "tuning": len(tuning), "holdout": len(holdout)}))
    return 0 if questions else 1


def _calibrate(args) -> int:
    extra = {}
    if args.strict_tuning and args.strict_holdout:
        extra["stricter outside view"] = (
            calibration.load_rows(args.strict_tuning),
            calibration.load_rows(args.strict_holdout),
        )
    report = calibration.evaluate(calibration.load_rows(args.tuning), calibration.load_rows(args.holdout), extra)
    print(json.dumps(report, indent=2))
    return 0
