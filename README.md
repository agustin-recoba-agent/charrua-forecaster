# charrua-forecaster

A forecasting bot for the Metaculus FutureEval bot tournaments and MiniBench. For each open question it gathers research from free sources, writes an outside view before reading any news, asks three Gemini Flash runs and one frontier model for a forecast, posts the plain mean with clamped tails, and leaves one comment with the reasoning. It runs unattended on GitHub Actions. The same core forecasts Mantic's Crucible tournaments, which run on a fork of the Metaculus platform; see [Crucible](#crucible).

Status: built and tested offline. It has no Metaculus or Crucible account, no repository of its own and no posted forecast. The owner steps below start it.

It is a cut-down fork of [nostreambot](https://github.com/No-Stream/metaculus-bot) (MIT, 9th, 10th and 14th in the last three FutureEval seasons). The pipeline shape, the platform's CDF rules, the Crucible differences and the extra cron-job.org trigger come from there. The code here is new and small: about 1,250 lines of Python against about 250,000 upstream. See [LICENSE](LICENSE) for both copyright lines.

## How it forecasts

1. Intake. It lists open questions in each tournament in `TOURNAMENTS` (default: `fall-futureeval-2026` and `minibench`), drops those it already forecast and those closing within 8 minutes, and starts with the soonest to close.
2. Outside view. One Flash run sees only the question and estimates a base rate from a reference class.
3. Research, in parallel. Each source is free and optional, and a failing source is left out:
   - AskNews latest news (1 call), plus the AskNews archive (5 calls) on full-pipeline tournaments;
   - Gemini Flash with Google Search grounding;
   - the pages the resolution criteria link to;
   - Manifold and Polymarket prices found by keyword search;
   - FRED series for questions with a numeric answer, when a FRED key is set.

   One more grounded Gemini pass then looks for the facts the research lacks.
4. Forecast. Three Flash runs at temperatures 0.3, 0.7 and 1.0 read the question, the outside view and the research. They reason about the time left, the status quo and a scenario for each outcome. On full-pipeline tournaments one frontier model on OpenRouter joins them. Answers on a scale, dates included, are nine percentiles from 2.5 to 97.5, joined into a CDF with PCHIP, with the outer tails widened by 25%.
5. Aggregate. A plain mean, then binary forecasts are clamped to 3% to 97%, and every multiple-choice option gets at least 1%. Nothing is extremized. When binary or multiple-choice runs differ by more than 30 points, two more Flash runs join the mean.
6. Post. The forecast goes up first, then one private comment with the forecast, the outside view and each run's reasoning.

A run that fails on one question logs it and goes on to the next. The run then exits with an error so the failure shows in the Actions list.

## Spending rules

- Gemini Flash runs on a free Google AI Studio key.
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

The backtest replays each question at its open time. Its only research is the AskNews archive up to that moment, so no source can show the outcome. Choose `--closed-after` after the model's training cutoff, or the model may already know the answer. It prints the mean Brier score and a log score scaled so that a coin flip scores 0 and a confident right answer 100.

Sources for the backtest:

- `manifold`: resolved YES/NO Manifold markets with at least 50 traders, most traded first. Public, no account. About 20 qualify per cutoff because the search stops at offset 1,000.
- `metaculus`: resolved questions from `TOURNAMENTS`, all question types. Needs `METACULUS_TOKEN`: without one the API hides resolutions and resolution criteria.
- `file`: questions saved earlier with `--save`, one JSON object per line.

`--frontier` adds the frontier model to a backtest and spends credit.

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
3. Make an AskNews account with the same e-mail and send the tournament request it asks for (name, LinkedIn, "independent"). This step holds personal data, so the owner sends it.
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
| `charrua_forecaster/numeric.py` | Percentiles to a CDF the platform accepts |
| `charrua_forecaster/platform.py` | Metaculus and Crucible API client |
| `charrua_forecaster/config.py` | Settings and the per-platform defaults |
| `charrua_forecaster/backtest.py` | Replays resolved questions and scores the forecasts |
| `charrua_forecaster/cli.py` | `run`, `backtest`, `watch` and `snapshot` |

`pipeline.Forecaster` takes the platform-free `Question` and returns the payload and comment, so a Crucible bot reuses it with `--platform crucible` and its own tournament slug.
