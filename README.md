# charrua-forecaster

A forecasting bot for the Metaculus FutureEval bot tournaments and MiniBench. For each open question it gathers research from free sources, writes an outside view before reading any news, asks three Gemini Flash runs and one frontier model for a forecast, posts the plain mean with clamped tails, and leaves one comment with the reasoning. It runs unattended on GitHub Actions. Questions of the quarterly Market Pulse Challenge that it recognises get a statistical forecast from price and earnings data instead (see [Market Pulse mode](#market-pulse-mode)). The same core forecasts Mantic's Crucible tournaments, which run on a fork of the Metaculus platform; see [Crucible](#crucible).

Status: live since 2026-12-23 as the Metaculus bot `charrua_forecaster-bot`, run by GitHub Actions in its own public repository. The free-tier fixes below were deployed the same day (commit 24bb47f). The first scheduled Forecast run on that commit finished without error, found no open question to forecast and so did not exercise the model pool; the pool and the headline research were checked by a local dry run instead. Crucible is built but has no token yet. See [Limits](#limits) for what still holds the bot back.

It is a cut-down fork of [nostreambot](https://github.com/No-Stream/metaculus-bot) (MIT, 9th, 10th and 14th in the last three FutureEval seasons). The pipeline shape, the platform's CDF rules, the Crucible differences and the extra cron-job.org trigger come from there. The code here is new and small: about 1,250 lines of Python against about 250,000 upstream. See [LICENSE](LICENSE) for both copyright lines.

## How it forecasts

1. Intake. It lists open questions in each tournament in `TOURNAMENTS` (default: `fall-futureeval-2026` and `minibench`), drops those it already forecast and those closing within 8 minutes, and starts with the soonest to close.
2. Outside view. One Flash run sees only the question and estimates a base rate from a reference class.
3. Research, in parallel. Each source is free and optional, and a failing source is left out:
   - AskNews latest news (1 call), plus the AskNews archive (5 calls) on full-pipeline tournaments;
   - Google News headlines from the last 30 days (RSS, no key) and the introductions of the best-matching Wikipedia pages;
   - web search through SearXNG: 3 queries a question, dated snippets and the text of the top 3 pages (see [Web search](#web-search));
   - the pages the resolution criteria link to;
   - Manifold and Polymarket prices found by keyword search;
   - FRED series for questions with a numeric answer, when a FRED key is set.

   Gemini Flash with Google Search grounding, and a gap-fill pass after it, run only with `WEB_SEARCH=gemini`, on a key that has grounding quota.
4. Forecast. Three Flash runs at temperatures 0.3, 0.7 and 1.0 read the question, the outside view and the research. They reason about the time left, the status quo and a scenario for each outcome. On full-pipeline tournaments one frontier model on OpenRouter joins them. Answers on a scale, dates included, are nine percentiles from 2.5 to 97.5, joined into a CDF with PCHIP, with the outer tails widened by 25%.
5. Aggregate. A plain mean. A binary forecast is then weighted 60% with 50% for the rest (`BINARY_SHRINK`, see [Calibration backtest](#calibration-backtest)) and clamped to 3% to 97%, and every multiple-choice option gets at least 1%. Nothing is extremized. When binary or multiple-choice runs differ by more than 30 points, two more Flash runs join the mean.
6. Post. The forecast goes up first, then one private comment with the forecast, the outside view and each run's reasoning.

A run that fails on one question logs it and goes on to the next. The run then exits with an error so the failure shows in the Actions list.

### Free-tier behavior

- Search grounding has no quota on the free Gemini tier for Gemini 3 and newer: every grounded call answers 429. So grounded Gemini calls are off by default and web search comes from SearXNG instead. With `WEB_SEARCH=gemini` the bot tries one grounded call, notes a refusal for the rest of the run, and uses up to `SEARCH_BUDGET` grounded calls per run, shared by every question, on a key that has quota.
- Gemini does not publish free-tier limits per model (they show only in the AI Studio rate-limit page), so requests are spaced by `GEMINI_RPM` (default 10 a minute) and a call that gets a 429 waits the server's `retryDelay` when there is one. A call gives up after 150 seconds of retrying, and one HTTP request after 120 seconds. A daily-quota 429 is not retried: later calls in the run fail at once.
- Free-tier quotas count per model, so `GEMINI_MODEL` is the first choice and `GEMINI_FALLBACK_MODELS` (default `gemini-3.7-flash`, `gemini-3.8-flash`, `gemini-3.5-flash`, `gemini-3.1-flash-lite`, `gemini-3-flash-preview`, `gemini-3.5-flash-lite`; `none` turns them off) take over when a model has no daily quota left or stays overloaded. Each comment names the model behind every run.
- A run stops starting questions after `RUN_BUDGET_MINUTES` (default 35) and leaves the rest, soonest-closing last, to the next run.
- If every model run fails, a question that closes within `FALLBACK_MINUTES` (default 90) gets a neutral prior and a comment that says so: the outside view's base rate for a yes/no question (35% when there is none), otherwise a flat spread. A question with more time left waits for the next run.
- Each run also adds any FutureEval bot tournament that is open now (found by name and dates through the API), so a new season needs no variable change. MiniBench needs none either: the project id `minibench` always points at the current round. Each round has its questions open for 3 hours each, mostly in its first days, so a run every 10 to 15 minutes matters.

### Web search

Research includes live web search through [SearXNG](https://github.com/searxng/searxng), an open-source metasearch engine (AGPL-3.0, run as its own container, so none of its code is in this package). The design follows the local sharp-search MCP server: SearXNG on loopback, queried over its JSON API.

- `research.py` sends 3 queries a question (the key words, the key words with the month, the full title). `websearch.py` merges the results in turn, drops repeats and metaculus.com, and lists up to 8 with the date the engine gave, or `undated`. The snippets usually carry a date of their own.
- It then reads the top 3 pages that load, 800 characters each, under a 30 second limit. A page that answers 401, 403, 429 or 503 is tried again with a browser TLS fingerprint (`curl_cffi`). The same fetcher reads the resolution-source pages.
- The fetcher refuses every address that is not public, redirect hops included: loopback, private ranges, link-local (the cloud metadata address), non-http schemes and ports other than 80 and 443. A name is resolved before the request, so a DNS server that changes its answer between the check and the request is not covered; the bot holds no secret that a runner address could reach.
- The container is the image pinned by digest in `websearch.py`, published on `127.0.0.1` only. It starts on the first question that needs research, so a run with nothing to forecast never starts it (a start takes 7 to 12 seconds on a runner). One failed start is remembered and not retried in that run. The run then uses the other sources.
- A failed search never stops a forecast. Page text is quoted as data: the forecast and gap-fill prompts fence the research and tell the model to ignore instructions inside it.
- Measured on 2026-12-24 from three GitHub Actions runners, with 10 queries from real question titles: every query returned 24 to 32 results (10 of 10 useful, three times). Google CSE and Yahoo answered on every run. DuckDuckGo answered on one run and was refused on two. Brave is removed because it returns relative redirect links. If the engines refuse a runner, `WEB_SEARCH=off` or a `SEARXNG_URL` that points at another instance are the fallbacks.
- A before-and-after run on three open or just-closed questions from a runner: the web section added 4,000 to 5,000 characters a question and took 1 to 20 seconds. The Praxis closing-price question had only headlines and one linked page before. It now has a price-history page with the daily closes up to the day of the run.

## Spending rules

- Gemini Flash runs on a free Google AI Studio key. The bot never needs a paid key: web search runs on SearXNG, and grounding is optional.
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

The backtest replays each question at its open time (or at `as_of`, when a question file sets one). Its only research is the AskNews archive and Google News headlines dated before that moment (`--no-free-news` leaves the headlines out), so no source can show the outcome. Web search never runs in a backtest, because a live search can show how the question resolved (a test checks this). Choose `--closed-after` after the model's training cutoff, or the model may already know the answer. It prints the mean Brier score and a log score scaled so that a coin flip scores 0 and a confident right answer 100.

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

### Calibration backtest

Measured on 2026-12-23 and 2026-12-24. The question: does any simple change make the binary forecast better than the present bot, and does anything beat a constant 50%?

```sh
python -m charrua_forecaster dataset --closed-after 2026-10-15 --min-traders 10 --min-days 2 --out-dir DIR
GEMINI_API_KEY=... GEMINI_MODEL=<model> python -m charrua_forecaster backtest --source file \
  --file DIR/tuning.jsonl --closed-after 2026-10-15 --limit 1000 --workers 2 --cache DIR/cache --out DIR/rows_tuning.jsonl
# the same for holdout.jsonl, then:
python -m charrua_forecaster calibrate --tuning DIR/rows_tuning.jsonl --holdout DIR/rows_holdout.jsonl
```

- Questions: 225 resolved Manifold yes/no markets that closed after 2026-10-15, with at least 10 traders, a life of 2 to 150 days, no markets about the creator, the site or a game (a title filter) and at most 2 markets per title opening. Each is replayed 20% into its life, with the Google News headlines before that moment and the market price just before it. They were split by close date, 112 for tuning and 113 for the holdout, before any model ran. The free quota then forced a fixed subsample (every question whose index in its part is not 2 modulo 3): 75 tuning and 76 holdout questions.
- Model: `gemma-4-26b-a4b-it`, not a Flash model. The free Flash models have 20 to about 250 requests a day, shared with the live bot, and a single backtest pass needs about 650. The live bot does not use Gemma, so the test took nothing from it. The pipeline is the live one: an outside view and three runs, no grounding and no AskNews. Every answer is cached (`--cache`), so no request is sent twice.
- Gemma refused many calls (503 on high demand), so rows without an outside view or with fewer than three runs were rerun up to six times and then dropped: 71 of 75 tuning rows and 51 of 76 holdout rows are complete. The dropped rows are those that kept failing, so they are not a random sample.
- A change's weight was fitted on the tuning rows only. Each candidate was then scored once on the holdout, against the present bot and against a constant 50%. The interval is a 95% paired bootstrap of the mean Brier difference (10,000 resamples). A negative difference favours the candidate.

| Candidate | Weight | Tuning Brier | Holdout Brier | Holdout minus present bot | Holdout minus 50% |
|---|---|---|---|---|---|
| Constant 50% | | 0.250 | 0.250 | -0.093 (-0.180 to -0.009) | 0 |
| Present bot (mean of three runs) | | 0.222 | 0.343 | 0 | +0.093 (+0.009 to +0.180) |
| Median in place of the mean | | 0.224 | 0.345 | +0.002 (-0.006 to +0.010) | +0.095 (+0.010 to +0.182) |
| Shrink toward the outside view's base rate | 1.0 | 0.222 | 0.343 | 0 | +0.093 |
| Shrink toward 50% | 0.6 | 0.208 | 0.280 | -0.063 (-0.098 to -0.029) | +0.030 (-0.020 to +0.083) |
| Anchor on the market price | 0.6 | 0.212 | 0.269 | -0.074 (-0.116 to -0.036) | +0.019 (-0.040 to +0.080) |

Holdout sample: 51 questions, 64.7% resolved Yes (tuning: 71 questions, 47.9%). Lower Brier is better.

What it shows:

- **No change beats 50%.** The present bot is worse than a constant 50% on the holdout, and the interval excludes zero. The best candidates are not distinguishable from 50% (their intervals include zero) and none is below it.
- **Kept: shrink toward 50% with weight 0.6** (`BINARY_SHRINK`). It beat the present bot on the holdout by 0.063 with an interval that excludes zero. The reason is the one the 2026-12-23 backtest hinted at: the three runs are too confident and, here, too low (mean forecast 0.36 on a set that resolved 48% to 65% Yes).
- Not kept: the median (no effect), the outside view's base rate as the target (the fit chose weight 1.0, so it changes nothing; 13 of 71 tuning outside views gave no readable base rate) and the stricter outside-view prompt (`prompts.base_rate_strict`, `--strict-outside-view`), which was not run for lack of quota.
- The market anchor is also better than the present bot, but it is **not kept**. Here the anchor is the price of the same Manifold market, which is information a Metaculus question does not come with. A live version would need a similar market to exist and to be matched, and nothing here measures that. The code (`calibration.market_anchor`) is there to repeat the test with a matched market.

Read it with care. The test model is not the live model, and the holdout has 51 questions. The Yes rate drifts from 48% to 65% between the parts, which moves every score. Manifold markets are not Metaculus questions: Metaculus bot tournaments resolve Yes less often, which would favour a bot that leans No.

The result is evidence that the bot is overconfident, not that it has no skill. A forecaster that cannot beat 50% cannot win a prize. Keep the bot running on MiniBench only to collect real scores. Stop it if its first two weeks of resolved questions score below the community baseline, and test again with the live model when its quota allows.

## Market Pulse mode

The Market Pulse Challenge is a quarterly Metaculus tournament (USD 7,500 pool, 26Q4 id 33131) with rolling questions and spot scoring: only the forecast standing at each question's close counts. Bots may enter. This mode answers the questions it recognises from price and earnings data, with no model call for the number, and sends everything else to the pipeline above.

### What it does

- Discovery. Each `run` and `watch` lists the tournaments through the API and adds every project whose name matches "Market Pulse Challenge NNQN" and whose dates include now. 27Q1 needs no variable change. `MARKET_PULSE=off` turns the mode off.
- First forecast. A new question is forecast as soon as a run sees it, as before.
- Update. In a Market Pulse tournament only, a question that has our forecast is forecast again once it is within `PULSE_UPDATE_HOURS` (4) of its close, at least `PULSE_MIN_UPDATE_MINUTES` (55) after the last forecast, and only when there is something new: a daily price bar dated after our last forecast, or a CDF that moves by 0.01 or more anywhere. Without the time of our last forecast no update is made. A question that only the model pipeline can answer is never updated, so the Gemini quota is not spent twice. FutureEval and MiniBench keep their single forecast, and `tests/test_pulse_schedule.py` checks it.
- Statistical forecasters, for a question whose title and label read cleanly (anything unclear falls back):
  - relative return of Nasdaq-100, gold or crude oil futures against S&P 500 futures, and of Nvidia against Microsoft or Apple, over the period of the label;
  - maximum intraday VIX over the period;
  - ending value of the 10-year Treasury yield or the ICE BofA high-yield spread;
  - EPS of the first report after a month, on the basis the question text names (GAAP, or adjusted and non-GAAP). With no text, the basis that the published results prove for that company is used: GAAP for the six companies in `EPS_BASIS_PROVEN` (Apple, AMD, Amazon, Meta, Microsoft and Nvidia). A company with no text and no proof, and a text that names both bases, fall back.
- A source that fails, a history that is too short or too old (6 days), a CDF the platform would reject or an unrecognised question sends the question to the model pipeline.

### How the numbers are made

- Returns, yield changes and spread changes: the move over the period's trading days, divided by the volatility known on its first day (an EWMA blended with the two-year mean square), gives a sample of standardized moves from up to 20 years. The forecast rescales that sample by today's volatility, smooths it and mixes in 2% of a Student-t with 3 degrees of freedom. The spread is in percentage points of simple return, from the last close before the period to the last close in it. A period that has begun adds the part already realized.
- VIX maximum: the log of the highest intraday high over the same trading days, regressed on the log of the last close over every past window of that shape; residuals are scaled by a fitted function of the level.
- Adjusted EPS: consensus (Yahoo) times one plus the relative surprise. The surprise sample is the pool of 292 reported quarters of 74 large companies (Nasdaq, saved in `pulse/data/eps_surprises.json`), shifted toward the company's own average by as many quarters as it has against 4 of the pool.
- GAAP EPS: the consensus is an adjusted figure, so it is never used raw for a GAAP question. The company's recent gap is the mean of its last four (GAAP EPS less consensus) over consensus, from the SEC's XBRL filings. The centre is the consensus moved by that gap. The spread is the pool's past errors of exactly that rule (a quarter's gap less the mean of the same company's earlier gaps), which is wider than the adjusted surprise. A company with no GAAP history gets the pooled raw gaps, wider still. Test: `test_a_gaap_question_never_uses_the_adjusted_consensus_raw`.
- Calibrated normal: for each kind, a normal centred on the same quantity (zero spread, last value, last close, the consensus moved by the recent gap) with the root mean square of past misses. It is the form a group ships in when the model is clearly worse (see below).
- Sources, all free and keyless: Yahoo chart (ES=F, NQ=F, CL=F, GC=F, NVDA, MSFT, AAPL), the Cboe VIX history, FRED `DGS10` and `BAMLH0A0HYM2`, Nasdaq earnings surprises, Yahoo analyst estimates and the SEC XBRL company concepts. Plain `requests` calls get HTTP 429 from Yahoo and an HTTP/2 error from FRED on the build machine, so the fetcher presents a Chrome client through `curl_cffi`; with it every source answered on 2026-12-25. `python -m charrua_forecaster pulse-sources` checks them all. They were not checked from a GitHub-hosted runner: the token used here cannot push workflow files. The `pulse-sources.yml` job does it once the folder is in the bot's repository.

### Which groups ship

Round 1 shipped a group only if it beat both baselines on at least 60 later-part cases. That rule was wrong. A spread group that ties a calibrated normal is still a calibrated forecast with near-close updates, and the model pipeline has no measured skill on these questions and never updates. The rule now: a group ships as the fitted model unless it is clearly worse than the calibrated normal, meaning the paired gap is more than two standard errors against the model in log score or in CRPS. A group that is clearly worse ships as the calibrated normal itself, never as the pipeline (`PULSE_NORMAL_KINDS`). There is no minimum number of cases.

This rule was changed after the round 1 scores were seen, so it is a decision about what to ship and no pre-registered test. The round 1 numbers did not change: round 2 re-ran the same backtest and added a GAAP group. No group is clearly worse, so all nine kinds ship as the fitted model by default.

### Backtest

The rebuilt questions: every biweekly period since 2008-01 became a case that closes the evening before it starts, answered by the shipped code from data dated before that close. The split by date was fixed before any score was read. Periods starting before 2021-01-01 tune the hyperparameters from a small grid, and the later part is scored once. For EPS the split is 2026-05-01 and the cases are the 74 companies' reported quarters, each with only earlier reports in its pool.

Two baselines are scored on the same cases and grids. Wide normal: centred on the last value (zero for a spread, the consensus for EPS), standard deviation a sixth of the question range. Calibrated normal: same centre, with the root mean square miss of the tuning part. The pipeline's own shape was not run: it shares the free Gemini quota (about 20 requests a day for each model), and the same cases would need more than a thousand calls.

Higher log score is better (0 is a uniform forecast); lower CRPS is better. CRPS is in the question's unit: points for VIX, percentage points for spreads and yields, dollars for EPS. Coverage is the share of outcomes inside the central 50% and 90% intervals.

| Group | Later-part cases | Log score: model, wide, calibrated | CRPS: model, wide, calibrated | Coverage 50% / 90% | Log gap to calibrated, in standard errors |
|---|---|---|---|---|---|
| Nasdaq-100 vs S&P 500 | 151 | 0.469, 0.459, 0.442 | 0.948, 0.944, 0.946 | 54% / 89% | +0.9 |
| Gold vs S&P 500 | 151 | 0.344, 0.328, 0.314 | 2.143, 2.131, 2.160 | 55% / 93% | +1.1 |
| Crude oil vs S&P 500 | 152 | 0.366, 0.361, 0.378 | 4.178, 4.135, 4.137 | 49% / 91% | -0.3 |
| Nvidia vs Microsoft | 152 | 0.362, 0.331, 0.354 | 4.205, 4.233, 4.233 | 54% / 90% | +0.3 |
| Nvidia vs Apple | 152 | 0.267, 0.235, 0.284 | 4.620, 4.643, 4.601 | 47% / 90% | -0.9 |
| VIX maximum | 155 | 1.579, 0.753, 0.925 | 2.292, 3.647, 3.479 | 53% / 94% | +13 |
| 10-year yield | 155 | 1.156, 0.840, 1.130 | 0.095, 0.111, 0.096 | 54% / 92% | +1.3 |
| High-yield spread | 21 | 2.080, 0.955, 2.116 | 0.104, 0.242, 0.103 | 52% / 90% | -0.4 |
| EPS, adjusted basis | 168 | 0.950, 0.366, 0.374 | 0.191, 0.254, 0.256 | 70% / 92% | +5.2 |
| EPS, GAAP basis | 143 | -0.209, -0.292, -2.627 | 0.386, 0.341, 0.544 | 52% / 81% | +15 |

Later-part periods run from 2021-01-11 to 2026-12-07 (EPS: from 2026-05-01). For GAAP, the calibrated normal sits on the raw adjusted consensus, which is the figure a GAAP question must not use, so its poor score is the point. The full reports, with every paired gap and standard error, are in `reports/pulse-backtest-2026-12-24.json` (round 1) and `reports/pulse-backtest-round2-2026-12-25.json`.

- VIX maximum and adjusted EPS win by many standard errors. Most of the EPS gain is the learned beat: large companies report about 4% above the consensus, a shape a centred normal cannot hold.
- The five spread groups, the 10-year yield and the high-yield spread are within two standard errors of the calibrated normal. They are calibrated forecasts that update near the close, and nothing in the backtest says they are better than a plain normal.
- GAAP EPS beats the raw-consensus normal by a wide margin and the wide normal in log score (+0.41, standard error 0.18), but it is behind the wide normal in CRPS (0.386 against 0.341) and its 90% interval holds only 81% of the outcomes. It is too narrow. The hyperparameter picked on the tuning part (43 cases) was no widening. Revisit it when the panel has more GAAP quarters.
- FRED publishes only the last three years of the high-yield spread, which leaves 21 later-part cases.

Run it again with:

```sh
python -m charrua_forecaster pulse-data --out-dir data/pulse
python -m charrua_forecaster pulse-backtest --data data/pulse --out report.json --workers 4
```

### Results published on the question pages

The pages of the seven editions print results for the first four subquestions of some groups. They were read with the sharp-search fetch tool, and 82 results were collected into `reports/published-results-2026-12-24.json`, each with its page URL: 28 EPS, 28 revenue, 18 guidance and 8 spread. Another 18 rows (yes or no questions on S&P 500 additions) were left out. The API still hides the resolutions, and no page showed results for VIX, the yield, the spread or the Nasdaq-100 groups.

- Spread definition, confirmed. The 8 published gold and crude oil results of 26Q4 are reproduced by the code to 0.004 percentage points (rounding): the return runs from the last close before the first day to the last close of the period, on Yahoo's GC=F, CL=F and ES=F. The first day's close and open do not reproduce them.
- EPS basis, confirmed. Of the 28 published EPS results, 23 equal the diluted GAAP EPS in the company's SEC filing to the cent, 2 are within 0.01 (a fourth quarter derived as the year less nine months), and 3 are bounds that agree with it. The adjusted figure that Nasdaq publishes differs for AMD every quarter, for Amazon in two quarters, for Meta in three and for Apple in two. This is why a question with no basis in its text resolves as GAAP for those companies.
- Real questions, scored with data and reports dated before each close (`pulse-real`, `reports/pulse-real-2026-12-25.json`). Spreads, 8 cases: model 0.133 log score and 4.153 CRPS, calibrated normal 0.228 and 4.074, wide normal 0.159 and 4.148. That is too few cases to separate them. EPS, 12 cases (26Q1 to 26Q4, where the panel has the report): the GAAP model scores 0.327 in log score and 0.423 in CRPS, the adjusted model used raw -0.015 and 0.374, the calibrated normal on the raw consensus -1.065 and 0.395, the wide normal -0.300 and 0.311. The GAAP model is ahead on log score and behind the wide normal on CRPS, as in the backtest.

### Revenue

Revenue stays off. The published results give 28 revenue cases (4 companies by 7 editions). The consensus before each report came from dated news found with the search tool: a figure in billions near "expect", "estimate" or "consensus" in a page dated before the report, within 0.8 to 1.45 times the previous edition's revenue, with at least two pages within 3% of each other. 9 cases passed, 1 of them suspect (a quoted figure that is probably guidance), so 8 clean cases against the 30 needed. The file with every case and its URLs is `reports/revenue-sample-2026-12-24.json`. Revenue questions go to the model pipeline.

### What is not covered

- Revenue questions (above), NVIDIA's forward guidance, S&P 500 additions, the CNN Fear & Greed index and any question whose title the parser does not match.
- EPS questions with no basis in the text for a company that has no published result (Tesla, SpaceX, Google), and questions that name both bases. SpaceX also has no earnings history.
- Resolution sources not yet confirmed: the Cboe intraday high for VIX, the FRED daily value for the yield and the spread, and total return against plain price for the Nvidia pairs. The public API returns empty question text and the read of the bot token was refused, so the text of these questions was not seen. `PLAN-27Q1.md` lists the checks.
- Futures roll jumps stay in Yahoo's spliced series. The published gold and crude oil results include them, so the history does too.
- Dry-run forecasts for 26Q4: all 69 subquestions are closed or resolved, so none could be forecast. `dry-runs/26q4-last-period-2026-12-24.json` holds what the bot would have stood at the close of the 8 questions of the last period (Dec 21 to Jan 1, closed on 2026-12-21), from data through 2026-12-18. Score them against the resolutions after 2027-01-01. Nothing was posted.

## Limits

What still holds the bot back, as measured on 2026-12-23:

- The free Gemini tier allows 20 requests a day for each model (`gemini-3.6-flash`, quota id `GenerateRequestsPerDayPerProjectPerModel-FreeTier`), and `gemini-3.1-flash-lite` allows 15 a minute. A question uses 4 to 6 requests. The fallback models (next section) add capacity, but the free tier is about 20 to 25 questions a day at best. A MiniBench round has about 60 questions over 2.5 days, so a busy day can leave questions to the neutral prior.
- Search grounding has no quota on the free tier for Gemini 3 and newer, so the bot does not call it. Web search comes from SearXNG (see [Web search](#web-search)). If the container cannot start, research falls back to the keyless headlines and Wikipedia, which give headlines and no page text.
- There is no AskNews access and no donated OpenRouter credit, so there is no archive search and no frontier model.
- A read timeout or a 5xx on the Metaculus API is retried with backoff (4 tries), for reads and the forecast post. A comment is repeated only when the server cannot have acted (a connect timeout, a 429 or a 503), so it is never posted twice.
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
| `BINARY_SHRINK` | `0.6` | Weight of the model mean on a binary question; the rest goes to 50%. `1` turns it off |
| `GEMINI_RPM` | `10` | Most Gemini requests sent per minute |
| `GEMINI_TIMEOUT`, `GEMINI_RETRY_BUDGET` | `120`, `150` | Seconds one Gemini HTTP call may take, and how long one call may spend retrying. Backtests on a busy model raise both |
| `WEB_SEARCH` | `searxng` | `searxng` for the free search below, `gemini` for grounded Gemini calls (needs grounding quota), `off` for neither |
| `SEARXNG_URL` | (empty) | An already running SearXNG to use instead of starting a container |
| `SEARCH_BUDGET` | `10` | Grounded Gemini calls per run with `WEB_SEARCH=gemini`, shared by all questions |
| `RUN_BUDGET_MINUTES` | `35` | A run starts no new question after this long |
| `FALLBACK_MINUTES` | `90` | A question closing this soon gets a neutral prior if every model run fails |
| `MARKET_PULSE` | `on` | `off` turns Market Pulse mode off (no discovery, no statistical forecasts, no updates) |
| `PULSE_TOURNAMENTS` | (empty) | Extra Market Pulse slugs; open editions are found by name and dates anyway |
| `PULSE_KINDS` | all nine | The statistical forecasters in use: `NQ-ES,GC-ES,CL-ES,NVDA-MSFT,NVDA-AAPL,vix_max,ust10y,hyoas,eps` |
| `PULSE_NORMAL_KINDS` | (empty) | Kinds answered with the calibrated normal instead of the fitted model |
| `PULSE_UPDATE_HOURS` | `4` | A Market Pulse question may be updated this long before its close |
| `PULSE_MIN_UPDATE_MINUTES` | `55` | Least time between two forecasts of one question |
| `PULSE_CHANGE_THRESHOLD` | `0.01` | Without a new price bar, the CDF must move this much anywhere for an update |

## Workflows

The `.github/workflows/` files run once this folder is the root of its own repository. Inside this research repository they do nothing.

- `forecast.yml`: `run` every 10 minutes on GitHub's cron and on every `workflow_dispatch`. A concurrency group stops two runs from overlapping. GitHub's cron misses many runs (nostreambot measured 22% delivered over 12 days), so cron-job.org sends the dispatch every 15 minutes as the main trigger.
- `watchdog.yml`: every day at 12:00 UTC it opens an issue listing questions open 2 hours or more with no forecast. Every Monday it commits `snapshots/<date>.json` with the bot's leaderboard entry and the credit left. The weekly commit also keeps the repository active: GitHub turns scheduled workflows off after 60 days without activity.
- `crucible.yml`: `run --platform crucible` every 10 minutes and on every `workflow_dispatch`, with its own concurrency group. It does nothing until the `CRUCIBLE_TOKEN` secret exists.
- `pulse-sources.yml`: fetches every Market Pulse data source from a GitHub-hosted runner, on demand and every Monday.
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
| `charrua_forecaster/websearch.py` | SearXNG on demand, the search client and the page fetcher that refuses private addresses |
| `charrua_forecaster/llm.py` | Gemini and OpenRouter clients: rate limiter, bounded backoff, grounding and daily-quota flags |
| `charrua_forecaster/fallback.py` | The neutral prior for a closing question when no run works |
| `charrua_forecaster/numeric.py` | Percentiles to a CDF the platform accepts |
| `charrua_forecaster/platform.py` | Metaculus and Crucible API client |
| `charrua_forecaster/config.py` | Settings and the per-platform defaults |
| `charrua_forecaster/backtest.py` | Replays resolved questions and scores the forecasts; builds and splits the Manifold question set |
| `charrua_forecaster/calibration.py` | Fits and scores candidate changes on saved backtest rows, with bootstrap intervals |
| `charrua_forecaster/cli.py` | `run`, `backtest`, `dataset`, `calibrate`, `watch`, `snapshot`, `pulse-sources`, `pulse-data`, `pulse-backtest` and `pulse-real` |
| `charrua_forecaster/pulse/spec.py` | Reads a Market Pulse question's title and text into what to forecast; anything unclear gives none |
| `charrua_forecaster/pulse/data.py` | The free price, VIX, FRED and earnings sources, their parsers and the folder reader for backtests |
| `charrua_forecaster/pulse/models.py` | Volatility-scaled empirical distributions, the VIX regression and the surprise model |
| `charrua_forecaster/pulse/forecaster.py` | Turns a recognised question into a CDF or probability and a comment |
| `charrua_forecaster/pulse/schedule.py` | When a question is updated and whether an update has news |
| `charrua_forecaster/pulse/backtest.py` | Rebuilds past questions from history, scores them against two baselines and gives the ship verdict |
| `charrua_forecaster/pulse/gaap.py` | A company's recent GAAP gap and the pool's past errors of that rule |
| `charrua_forecaster/pulse/real.py` | Scores the forecasters on questions whose results the pages publish |
| `charrua_forecaster/pulse/calendar.py`, `scoring.py` | US trading days; log score and CRPS on a CDF grid |

`pipeline.Forecaster` takes the platform-free `Question` and returns the payload and comment, so a Crucible bot reuses it with `--platform crucible` and its own tournament slug.
