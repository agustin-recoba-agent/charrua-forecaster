"""Command line: run, backtest, watch and snapshot."""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import requests

from charrua_forecaster import backtest
from charrua_forecaster.config import Settings
from charrua_forecaster.llm import Gemini, OpenRouter
from charrua_forecaster.pipeline import Forecaster
from charrua_forecaster.platform import SITES, Platform
from charrua_forecaster.questions import Question
from charrua_forecaster.research import AskNews, Researcher

log = logging.getLogger("charrua_forecaster")


def build_platform(settings: Settings) -> Platform:
    token = settings.crucible_token if settings.platform == "crucible" else settings.metaculus_token
    return Platform(SITES[settings.platform], token)


def build_forecaster(settings: Settings, frontier: bool = True) -> Forecaster:
    if not settings.gemini_api_key:
        raise SystemExit("GEMINI_API_KEY is not set")
    flash = Gemini(settings.gemini_model, settings.gemini_api_key)
    asknews = AskNews(settings.asknews_client_id, settings.asknews_secret) if settings.asknews_client_id else None
    researcher = Researcher(requests.Session(), flash, asknews, settings.fred_api_key)
    # Metaculus donates the frontier credit for its own tournaments only.
    use_frontier = frontier and settings.openrouter_api_key and settings.platform == "metaculus"
    model = None
    if use_frontier:
        model = OpenRouter(settings.frontier_model, settings.openrouter_api_key, settings.frontier_max_tokens)
    return Forecaster(flash, researcher, settings, model)


def due_questions(platform: Platform, settings: Settings, now: datetime) -> tuple[list[Question], int]:
    """Open questions without our forecast that can still be answered, soonest close first."""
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
    due = [q for q in found.values() if not q.already_forecast and (q.close_time is None or q.close_time > soonest)]
    far = datetime.max.replace(tzinfo=UTC)
    return sorted(due, key=lambda q: q.close_time or far), failures


def run(
    settings: Settings,
    platform: Platform,
    forecaster: Forecaster,
    dry_run: bool,
    limit: int | None,
    out: Path | None,
    now: datetime,
    sample: int = 0,
) -> int:
    """Forecast due questions, or with `sample`, that many recently closed questions per tournament."""
    if sample:
        questions = [q for t in settings.tournaments for q in platform.recent_questions(t, sample)]
        failures = 0
    else:
        questions, failures = due_questions(platform, settings, now)
    log.info("%d questions to forecast", len(questions))
    records = []
    for question in questions[:limit]:
        try:
            forecast = forecaster.forecast(question, full=question.tournament in settings.full_pipeline_tournaments)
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
                }
            )
        except Exception as error:  # one question failing must not stop the others
            log.error("question %s failed: %s", question.url, error)
            failures += 1
    if out:
        out.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return 1 if failures else 0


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
    test.add_argument("--out", type=Path, help="write one scored row per question")
    commands.add_parser("watch", help="exit 1 and list questions left without a forecast")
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

    if args.command == "run":
        return run(settings, platform, build_forecaster(settings), args.dry_run, args.limit, args.out, now, args.sample)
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
    summary = backtest.run(questions, build_forecaster(settings, frontier=args.frontier), args.out, args.frontier)
    print(json.dumps(summary, indent=2))
    return 0 if summary["scored"] else 1
