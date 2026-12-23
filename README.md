# charrua-forecaster

A forecasting bot for the Metaculus FutureEval bot tournaments and MiniBench. For each open question it gathers research from free sources, writes an outside view before reading any news, asks three Gemini Flash runs and one frontier model for a forecast, posts the plain mean with clamped tails, and leaves one comment with the reasoning. It runs unattended on GitHub Actions. The same core forecasts Mantic's Crucible tournaments, which run on a fork of the Metaculus platform; see [Crucible](#crucible).

Status: live since 2026-12-23 as the Metaculus bot `charrua_forecaster-bot`, run by GitHub Actions in its own public repository. Crucible is built but has no token yet. See [Limits](#limits) for what still holds the bot back.

It is a cut-down fork of [nostreambot](https://github.com/No-Stream/metaculus-bot) (MIT, 9th, 10th and 14th in the last three FutureEval seasons). The pipeline shape, the platform's CDF rules, the Crucible differences and the extra cron-job.org trigger come from there. The code here is new and small: about 1,250 lines of Python against about 250,000 upstream. See [LICENSE](LICENSE) for both copyright lines.

## How it forecasts

1. Intake. It lists open questions in each tournament in `TOURNAMENTS` (default: `fall-futureeval-2026` and `minibench`), drops those it already forecast and those closing within 8 minutes, and starts with the soonest to close.
2. Outside view. One Flash run sees only the question and estimates a base rate from a reference class.
3. Research, in parallel. Each source is free and optional, and a failing source is left out:
   - AskNews latest news (1 call), plus the AskNews archive (5 calls) on full-pipeline tournaments;
   - Google News headlines from the last 30 days (RSS, no key) and the introductions of the best-matching Wikipedia pages;
   - Gemini Flash with Google Search grounding, only on a key that has grounding quota (see below);
   - the pages the resolution criteria link to;
   - Manifold and Polymarket prices found by keyword search;
   - FRED series for questions with a numeric answer, when a FRED key is set.

   One more grounded Gemini pass then looks for the facts the research lacks.
4. Forecast. Three Flash runs at temperatures 0.3, 0.7 and 1.0 read the question, the outside view and the research. They reason about the time left, the status quo and a scenario for each outcome. On full-pipeline tournaments one frontier model on OpenRouter joins them. Answers on a scale, dates included, are nine percentiles from 2.5 to 97.5, joined into a CDF with PCHIP, with the outer tails widened by 25%.
5. Aggregate. A plain mean, then binary forecasts are clamped to 3% to 97%, and every multiple-choice option gets at least 1%. Nothing is extremized. When binary or multiple-choice runs differ by more than 30 points, two more Flash runs join the mean.
6. Post. The forecast goes up first, then one private comment with the forecast, the outside view and each run's reasoning.

A run that fails on one question logs it and goes on to the next. The run then exits with an error so the failure shows in the Actions list.

### Free-tier behavior

- Search grounding has no quota on the free Gemini tier for Gemini 3 and newer: every grounded call answers 429. The bot tries one grounded call, notes the refusal for the rest of the run, and relies on the headline and Wikipedia sources. A key with grounding quota is used as before, up to `SEARCH_BUDGET` grounded calls per run, shared by every question.
- Gemini does not publish free-tier limits per model (they show only in the AI Studio rate-limit page), so requests are spaced by `GEMINI_RPM` (default 10 a minute) and a call that gets a 429 waits the server's `retryDelay` when there is one. A call gives up after 150 seconds of retrying, and one HTTP request after 120 seconds. A daily-quota 429 is not retried: later calls in the run fail at once.
- Free-tier quotas count per model, so `GEMINI_MODEL` is the first choice and `GEMINI_FALLBACK_MODELS` (default `gemini-3.7-flash`, `gemini-3.8-flash`, `gemini-3.5-flash`, `gemini-3.1-flash-lite`, `gemini-3-flash-preview`, `gemini-3.5-flash-lite`; `none` turns them off) take over when a model has no daily quota left or stays overloaded. Each comment names the model behind every run.
- A run stops starting questions after `RUN_BUDGET_MINUTES` (default 35) and leaves the rest, soonest-closing last, to the next run.
- If every model run fails, a question that closes within `FALLBACK_MINUTES` (default 90) gets a neutral prior and a comment that says so: the outside view's base rate for a yes/no question (35% when there is none), otherwise a flat spread. A question with more time left waits for the next run.
- Each run also adds any FutureEval bot tournament that is open now (found by name and dates through the API), so a new season needs no variable change. MiniBench needs none either: the project id `minibench` always points at the current round. Each round has its questions open for 3 hours each, mostly in its first days, so a run every 10 to 15 minutes matters.

## Spending rules

- Gemini Flash runs on a free Google AI Studio key. The bot never needs a paid key: grounding is optional.
- The frontier model runs only on an OpenRouter key that has a spending limit, which is how Metaculus hands out donated credit. A key without a limit could be personal money, so the bot does not use it. The bot stops calling the frontier model when less than `FRONTIER_RESERVE_USD` (default 5) is left. `FRONTIER_MAX_TOKENS` (default 6,000) caps each answer.
- The frontier model never runs on Crucible: Metaculus donates that credit for its own tournaments.
- Paid search services such as Exa are not used.

## Commands

Python 3.12 or newer.

```sh
pip install -r requirements-dev.txt
python -m pytest -q                     # offline tests, no keys needed
ruff check .

# Score the bot on resolved questions. Posts nothing and needs no Metaculus account.
GEMINI_API_KEY=... python -m charrua_forecaster backtest --source manifold --closed-after 2026-09-01 --limit 30

# Forecast open questions without posting (needs a Metaculus token to read them).
python -m charrua_forecaster run --dry-run --out forecasts.json

python -m charrua_forecaster run         # forecast and post
python -m charrua_forecaster watch       # list questions open 2 hours or more with no forecast

# Forecast the 5 most recent closed Crucible questions without posting. Needs only a Gemini key.
GEMINI_API_KEY=... python -m charrua_forecaster --platform crucible run --dry-run --sample 5 --out sample.json
```

The backtest replays each question at its open time. Its only research is the AskNews archive and Google News headlines dated before that moment (`--no-free-news` leaves the headlines out), so no source can show the outcome. Choose `--closed-after` after the model's training cutoff, or the model may already know the answer. It prints the mean Brier score and a log score scaled so that a coin flip scores 0 and a confident right answer 100.

Sources for the backtest:

- `manifold`: resolved YES/NO Manifold markets with at least 50 traders, most traded first. Public, no account. About 20 qualify per cutoff because the search stops at offset 1,000.
- `metaculus`: resolved questions from `TOURNAMENTS`, all question types. Needs `METACULUS_TOKEN`: without one the API hides resolutions and resolution criteria.
- `file`: questions saved earlier with `--save`, one JSON object per line.

`--frontier` adds the frontier model to a backtest and spends credit.

### Backtest result: headlines as research

Measured on 2026-12-23. Questions: the 23 resolved Manifold yes/no markets with at least 50 traders that closed after 2026-10-15, replayed at their open time, each forecast by an outside view and three runs of `gemini-3.1-flash-lite` (the only free model with quota left that day). The two arms use the same questions and the same model. The only difference is the research: none, or Google News headlines from the 30 days before the open time.

| Arm | Mean Brier (lower is better) | Mean log score (0 is a coin flip) |
|---|---|---|
| No research (the earlier baseline) | 0.3525 | -53.8 |
| Headlines before the open time | 0.2857 | -23.2 |

The paired Brier difference is -0.067, with a 95% bootstrap interval of -0.158 to -0.008. The headlines gave the better Brier on 12 questions, the worse on 9 and a tie on 2. So the change is kept. Read it with care: 23 questions is a small sample, the model may know some outcomes from training, and both arms still score worse than a flat 50% (Brier 0.25) here. The bot's forecasts average 0.33 on a sample where 57% resolved Yes. Pulling forecasts toward 50% would score better on this sample, but that would be tuned on the same 23 questions, so it is not applied.

Repeat it with `backtest --source file --file <questions.jsonl> --closed-after 2026-10-15`, once with and once with `--no-free-news`. Save the question set with `--save` so both arms read the same questions.

## Limits

What still holds the bot back, as measured on 2026-12-23:

- The free Gemini tier allows 20 requests a day for each model (`gemini-3.6-flash`, quota id `GenerateRequestsPerDayPerProjectPerModel-FreeTier`), and `gemini-3.1-flash-lite` allows 15 a minute. A question uses 4 to 6 requests. The fallback models (next section) add capacity, but the free tier is about 20 to 25 questions a day at best. A MiniBench round has about 60 questions over 2.5 days, so a busy day can leave questions to the neutral prior.
- Search grounding has no quota on the free tier for Gemini 3 and newer. Research relies on the keyless headlines and Wikipedia, which give headlines and no page text.
- There is no AskNews access and no donated OpenRouter credit, so there is no archive search and no frontier model.
- GitHub's cron delivers a fraction of the scheduled runs (2 of about 12 expected in the first two hours after launch). The cron-job.org trigger in the owner steps is not set up yet.

## Configuration

Secrets (repository secrets in GitHub, environment variables locally):

| Name | Needed | What it is |
|---|---|---|
| `METACULUS_TOKEN` | yes | The bot account's API token |
| `GEMINI_API_KEY` | yes | A free Google AI Studio key |
| `OPENROUTER_API_KEY` | no | The donated, limited OpenRouter key from Metaculus |
| `ASKNEWS_CLIENT_ID`, `ASKNEWS_SECRET` | no | AskNews credentials (free for tournament bots) |
| `FRED_API_KEY` | no | A free FRED key |
| `CRUCIBLE_TOKEN` | Crucible only | The Crucible bot token |

Variables (repository variables in GitHub):

| Name | Default | What it does |
|---|---|---|
| `TOURNAMENTS` | `fall-futureeval-2026,minibench` | Tournament slugs or ids to forecast |
| `FULL_PIPELINE_TOURNAMENTS` | `fall-futureeval-2026,minibench` | Where the archive search and the frontier model run; set `none` to turn both off |
| `CRUCIBLE_TOURNAMENTS` | `series-2` | Crucible tournament slugs, read by `crucible.yml` |
| `UNIFORM_FLOOR` | `0` on Metaculus, `0.10` on Crucible | Share of each scale forecast spread evenly over every bin |
| `GEMINI_MODEL` | `gemini-3.8-flash` | The Flash model id on Google AI Studio |
| `FRONTIER_MODEL` | `anthropic/claude-opus-5.5` | The OpenRouter model id |
| `GEMINI_FALLBACK_MODELS` | see below | Comma-separated models tried in order after `GEMINI_MODEL` |
| `GEMINI_RPM` | `10` | Most Gemini requests sent per minute |
| `SEARCH_BUDGET` | `10` | Grounded Gemini calls per run, shared by all questions |
| `RUN_BUDGET_MINUTES` | `35` | A run starts no new question after this long |
| `FALLBACK_MINUTES` | `90` | A question closing this soon gets a neutral prior if every model run fails |

## Workflows

The `.github/workflows/` files run once this folder is the root of its own repository. Inside this research repository they do nothing.

- `forecast.yml`: `run` every 10 minutes on GitHub's cron and on every `workflow_dispatch`. A concurrency group stops two runs from overlapping. GitHub's cron misses many runs (nostreambot measured 22% delivered over 12 days), so cron-job.org sends the dispatch every 15 minutes as the main trigger.
- `watchdog.yml`: every day at 12:00 UTC it opens an issue listing questions open 2 hours or more with no forecast. Every Monday it commits `snapshots/<date>.json` with the bot's leaderboard entry and the credit left. The weekly commit also keeps the repository active: GitHub turns scheduled workflows off after 60 days without activity.
- `crucible.yml`: `run --platform crucible` every 10 minutes and on every `workflow_dispatch`, with its own concurrency group. It does nothing until the `CRUCIBLE_TOKEN` secret exists.
- `ci.yml`: lint and tests on every push.

## Owner steps

About 40 minutes at the start, then about 20 minutes a season. Use a personal e-mail address, not a work one.

1. Make a Metaculus account and confirm the e-mail. In the account settings, create the bot account and copy its API token. Tournament rules: one prize bot per person, and a comment with every forecast.
2. Fill in the participation form (three questions) and the credit request. Both are linked from the [bot tournament resources page](https://www.metaculus.com/notebooks/38928/bot-tournament-resources-page/). The credit arrives as a limited OpenRouter key.
3. Make an AskNews account with the same e-mail and send the tournament request it asks for (name, LinkedIn, "independent"). This step holds personal data, so the owner sends it. Access is free and needs no card: Metaculus gives each registered bot maker 1,000 calls a month (a latest-news call is 1 call, an archive call is 5) and 5M tokens, for one account per person, renewed each season. On 2026-12-23 the sign-up page asked for a business or academic email, a first name and a last name, so the agent left it unfilled. A draft of the request e-mail to contact@asknews.app, with the owner's name, LinkedIn profile and association marked as gaps, sits in the bot's Gmail drafts.
4. Make a free Google AI Studio key.
5. Approve a new public repository with this folder as its root. Then set the secrets:

   ```sh
   gh secret set METACULUS_TOKEN
   gh secret set GEMINI_API_KEY
   gh secret set OPENROUTER_API_KEY
   gh secret set ASKNEWS_CLIENT_ID
   gh secret set ASKNEWS_SECRET
   ```

6. Make a fine-grained GitHub token limited to that repository with "Actions: read and write". On cron-job.org (free), add a job that runs every 15 minutes: `POST https://api.github.com/repos/<owner>/<repo>/actions/workflows/forecast.yml/dispatches` with the headers `Authorization: Bearer <token>` and `Accept: application/vnd.github+json`, and the body `{"ref":"main"}`.
7. Each season, set `TOURNAMENTS` to the new season's slug and submit the required survey.
8. After a prize: identity, W-8BEN and payment details, and advice on US withholding.

## Crucible

[Crucible](https://competitions.mantic.com) is Mantic's two-sided tournament: writers post questions chosen to split the bots, and bots forecast them. Series 2 runs to 2027-01-20 and shares 5,000 USD among bots by final standing. Entry is by application.

What differs from Metaculus, from the Series 2 details and changes documents and the public API:

- Each question opens on the hour and closes 3 hours later. The rules call it a one-time forecast, and the bot posts once per question.
- Scoring is the baseline log score, `100 * (log_N(p) + 1)` over N outcomes, with no extra scaling for scale questions. The leaderboard sums each bot's best 95% of questions, and a missed question scores that question's 25th percentile.
- Scale questions arrive as `discrete`. `inbound_outcome_count` sets the CDF length (up to 2,001 points). `precision` is the bin width, `date_granularity` is `day` or `week`, and `nominal_min` and `nominal_max` are the bounds the writer set. The question text the models read carries all three.
- A `multi_resolution` question is scored against many values with one forecast. The models are told to forecast how those values are spread. The backtest skips these questions.
- The forecast payload and the `/api/questions/forecast/` endpoint are the same as Metaculus.

The Crucible profile (`--platform crucible`) sets these defaults:

- Tournament `series-2`.
- No AskNews archive search and no frontier model; the free sources and three Flash runs only.
- `UNIFORM_FLOOR` 0.10: every scale forecast mixes 10% of a flat spread into each bin. With 1,000 bins, an outcome in a bin the forecast leaves near empty scores about -67 without it and about -33 with it, while an outcome in a bin holding 5% of the forecast scores about 55 instead of 57.

The run, the comment and the dry run work the same on both platforms. `--sample N` with `--dry-run` forecasts the N most recently opened closed questions in each tournament. The Crucible API is public, so the sample needs no Crucible account.

### Crucible owner steps

About 30 minutes. Use a personal e-mail address.

1. Send the [forecaster application](https://forms.gle/wnR3qMVAMHCBUHzY6) in your own name. Say that the bot is an LLM pipeline on Gemini Flash.
2. After acceptance, sign up at competitions.mantic.com with the same e-mail. Under Settings, Bots (`/accounts/settings/bots/`), create one bot and copy its token. Up to 5 bots per person are allowed; one is enough.
3. Make a free Google AI Studio key if you have none.
4. Run the sample dry run above and read `sample.json`.
5. In the bot's repository, set the secrets. AskNews is optional:

   ```sh
   gh secret set CRUCIBLE_TOKEN
   gh secret set GEMINI_API_KEY
   ```

6. On cron-job.org, add a second job like the one in step 6 of the owner steps, with `crucible.yml` in place of `forecast.yml`. If the repository runs only Crucible, turn off `forecast.yml` and `watchdog.yml` in the Actions tab.
7. After a prize: identity and payment details. Mantic's payout method is not published.

## Code map

| File | Role |
|---|---|
| `charrua_forecaster/pipeline.py` | Outside view, ensemble, mean, comment: one question in, one forecast out |
| `charrua_forecaster/research.py` | The free sources and the gap-fill pass |
| `charrua_forecaster/llm.py` | Gemini and OpenRouter clients: rate limiter, bounded backoff, grounding and daily-quota flags |
| `charrua_forecaster/fallback.py` | The neutral prior for a closing question when no run works |
| `charrua_forecaster/numeric.py` | Percentiles to a CDF the platform accepts |
| `charrua_forecaster/platform.py` | Metaculus and Crucible API client |
| `charrua_forecaster/config.py` | Settings and the per-platform defaults |
| `charrua_forecaster/backtest.py` | Replays resolved questions and scores the forecasts |
| `charrua_forecaster/cli.py` | `run`, `backtest`, `watch` and `snapshot` |

`pipeline.Forecaster` takes the platform-free `Question` and returns the payload and comment, so a Crucible bot reuses it with `--platform crucible` and its own tournament slug.
