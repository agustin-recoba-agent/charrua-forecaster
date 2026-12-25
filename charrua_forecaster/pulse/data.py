"""Free market and earnings data: parsers, the live fetcher and a folder reader for backtests.

Every source needs no key and no account. Yahoo, FRED, Cboe and Nasdaq answer a plain `requests` call with
a bot-like client from some networks and not from others, so the live fetcher presents a Chrome client
through curl_cffi (already a dependency). `python -m charrua_forecaster pulse-sources` checks all of them.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import time
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)

# Series the forecasters use: key -> (source, id). Futures are Yahoo's spliced front-month series.
SERIES: dict[str, tuple[str, str]] = {
    "ES": ("yahoo", "ES=F"),
    "NQ": ("yahoo", "NQ=F"),
    "CL": ("yahoo", "CL=F"),
    "GC": ("yahoo", "GC=F"),
    "NVDA": ("yahoo", "NVDA"),
    "MSFT": ("yahoo", "MSFT"),
    "AAPL": ("yahoo", "AAPL"),
    "VIX": ("cboe", "VIX"),
    "UST10Y": ("fred", "DGS10"),
    "HYOAS": ("fred", "BAMLH0A0HYM2"),
}
YAHOO_START = 946684800  # 2000-01-01
YAHOO_HOSTS = ("query1.finance.yahoo.com", "query2.finance.yahoo.com")
CBOE_VIX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={id}"
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_CONCEPT_URL = "https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/us-gaap/{concept}.json"
SEC_HEADERS = {"User-Agent": "charrua-forecaster research bot"}  # the SEC asks for a name; no personal detail
EPS_CONCEPTS = ("EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted")
NASDAQ_SURPRISE_URL = "https://api.nasdaq.com/api/company/{symbol}/earnings-surprise"
# Large companies whose earnings surprises make the pool the EPS forecaster draws its shape from.
PANEL_SYMBOLS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "META",
    "GOOGL",
    "TSLA",
    "AMD",
    "AVGO",
    "NFLX",
    "ORCL",
    "CRM",
    "ADBE",
    "INTC",
    "QCOM",
    "CSCO",
    "IBM",
    "TXN",
    "MU",
    "JPM",
    "BAC",
    "WFC",
    "GS",
    "MS",
    "C",
    "V",
    "MA",
    "UNH",
    "JNJ",
    "PFE",
    "MRK",
    "LLY",
    "ABBV",
    "AMGN",
    "KO",
    "PEP",
    "WMT",
    "COST",
    "HD",
    "LOW",
    "MCD",
    "NKE",
    "SBUX",
    "DIS",
    "XOM",
    "CVX",
    "COP",
    "CAT",
    "DE",
    "BA",
    "GE",
    "HON",
    "LMT",
    "RTX",
    "UPS",
    "FDX",
    "T",
    "VZ",
    "CMCSA",
    "TMUS",
    "PYPL",
    "UBER",
    "AMAT",
    "LRCX",
    "KLAC",
    "ADI",
    "NOW",
    "INTU",
    "PM",
    "MO",
    "PG",
    "CL",
    "MDLZ",
    "BKNG",
]
PANEL_FILE = Path(__file__).with_name("data") / "eps_surprises.json"


class DataError(RuntimeError):
    pass


@dataclass(frozen=True)
class Bars:
    """Daily observations in date order. `high` is the intraday high when the source has it."""

    dates: np.ndarray  # datetime64[D]
    close: np.ndarray
    high: np.ndarray

    def __len__(self) -> int:
        return len(self.dates)

    @property
    def last_date(self) -> date:
        return self.dates[-1].astype("datetime64[D]").item()

    def until(self, day: date) -> Bars:
        """The observations on or before `day`."""
        cut = int(np.searchsorted(self.dates, np.datetime64(day), side="right"))
        return Bars(self.dates[:cut], self.close[:cut], self.high[:cut])


@dataclass(frozen=True)
class Surprise:
    """One reported quarter. `actual` and `consensus` are the vendor's adjusted figures; `gaap` is the diluted
    GAAP EPS from the company's filing, when it is known. `quarter` is the fiscal quarter-end month, "2026-10"."""

    reported: date
    actual: float
    consensus: float
    quarter: str = ""
    gaap: float | None = None

    @property
    def relative(self) -> float:
        """(actual - consensus) / |consensus|."""
        return (self.actual - self.consensus) / abs(self.consensus)

    @property
    def gaap_relative(self) -> float | None:
        """(GAAP EPS - the adjusted consensus) / |consensus|: what a GAAP question's forecast has to cover."""
        return None if self.gaap is None else (self.gaap - self.consensus) / abs(self.consensus)


@dataclass(frozen=True)
class Consensus:
    """Analyst consensus for the quarter about to be reported."""

    quarter_end: date
    eps_mean: float
    eps_low: float | None = None
    eps_high: float | None = None
    analysts: int | None = None
    revenue_mean: float | None = None


class DataProvider(Protocol):
    def bars(self, key: str) -> Bars: ...

    def consensus(self, symbol: str) -> Consensus | None: ...

    def eps_history(self, symbol: str) -> list[Surprise]: ...


def make_bars(dates, close, high=None) -> Bars:
    """Bars from parallel sequences; rows with a missing or non-positive close are dropped."""
    day = np.array([np.datetime64(d, "D") for d in dates], dtype="datetime64[D]")
    close = np.array([np.nan if c is None else c for c in close], dtype=float)
    high = close.copy() if high is None else np.array([np.nan if h is None else h for h in high], dtype=float)
    keep = np.isfinite(close)
    day, close, high = day[keep], close[keep], high[keep]
    high = np.where(np.isfinite(high), high, close)
    order = np.argsort(day, kind="stable")
    day, close, high = day[order], close[order], high[order]
    once = np.concatenate([[True], day[1:] != day[:-1]]) if len(day) else np.array([], dtype=bool)
    return Bars(day[once], close[once], high[once])


def parse_yahoo_chart(payload: dict) -> Bars:
    result = (payload.get("chart") or {}).get("result")
    if not result:
        raise DataError(f"Yahoo chart has no result: {str((payload.get('chart') or {}).get('error'))[:120]}")
    block = result[0]
    quote = block["indicators"]["quote"][0]
    days = [datetime.fromtimestamp(t, UTC).date() for t in block.get("timestamp") or []]
    return make_bars(days, quote["close"], quote.get("high"))


def parse_fred_csv(text: str) -> Bars:
    rows = list(csv.reader(io.StringIO(text)))
    if not rows or len(rows[0]) != 2:
        raise DataError("FRED csv has an unexpected header")
    days, values = [], []
    for day, value in rows[1:]:
        try:
            values.append(float(value))
        except ValueError:  # FRED writes "." (or nothing) for a day with no value
            continue
        days.append(day)
    return make_bars(days, values)


def parse_cboe_csv(text: str) -> Bars:
    reader = csv.DictReader(io.StringIO(text))
    days, close, high = [], [], []
    for row in reader:
        try:
            day = datetime.strptime(row["DATE"], "%m/%d/%Y").date()
            close.append(float(row["CLOSE"]))
            high.append(float(row["HIGH"]))
        except (KeyError, ValueError):
            continue
        days.append(day)
    if not days:
        raise DataError("Cboe csv has no rows")
    return make_bars(days, close, high)


def parse_nasdaq_surprises(payload: dict) -> list[Surprise]:
    """Reported quarters, oldest first. Nasdaq's EPS is the vendor's adjusted figure, and it keeps four quarters."""
    rows = (((payload.get("data") or {}).get("earningsSurpriseTable")) or {}).get("rows") or []
    found = []
    for row in rows:
        try:
            reported = datetime.strptime(row["dateReported"], "%m/%d/%Y").date()
            quarter = _quarter_month(row.get("fiscalQtrEnd"))
            found.append(Surprise(reported, float(row["eps"]), float(row["consensusForecast"]), quarter))
        except (KeyError, TypeError, ValueError):
            continue
    return sorted((s for s in found if s.consensus != 0), key=lambda s: s.reported)


def _quarter_month(text: str | None) -> str:
    """ "Oct 2026" -> "2026-10"; an empty string when the vendor gives nothing readable."""
    try:
        return datetime.strptime(str(text), "%b %Y").strftime("%Y-%m")
    except ValueError:
        return ""


def parse_edgar_quarters(payload: dict) -> dict[date, float]:
    """Diluted GAAP EPS by quarter end from an XBRL company concept.

    A filing gives three-month figures for the first three quarters. The fourth is the year less the nine
    months, as the filings imply; a later filing of the same period replaces an earlier one.
    """
    entries = (payload.get("units") or {}).get("USD/shares") or []
    latest: dict[tuple[date, date], tuple[str, float]] = {}
    for item in entries:
        try:
            span = (date.fromisoformat(item["start"]), date.fromisoformat(item["end"]))
            value = float(item["val"])
        except (KeyError, TypeError, ValueError):
            continue
        if span not in latest or item.get("filed", "") >= latest[span][0]:
            latest[span] = (item.get("filed", ""), value)
    quarters: dict[date, float] = {}
    for (start, end), (_, value) in latest.items():
        if 80 <= (end - start).days <= 100:
            quarters[end] = value
    for (start, end), (_, value) in latest.items():
        if not 350 <= (end - start).days <= 380:
            continue
        nine = [(e, v) for (s, e), (_, v) in latest.items() if s == start and 260 <= (e - s).days <= 285 and e < end]
        if nine and end not in quarters:
            quarters[end] = round(value - max(nine)[1], 4)
    return dict(sorted(quarters.items()))


def attach_gaap(rows: list[Surprise], quarters: dict[date, float]) -> list[Surprise]:
    """Rows with the GAAP figure of the quarter that ends in each row's quarter month (within 10 days of it)."""
    out = []
    for row in rows:
        gaap = None
        if row.quarter:
            year, month = (int(part) for part in row.quarter.split("-"))
            for end, value in quarters.items():
                if end.year == year and end.month == month:
                    gaap = value
        out.append(replace(row, gaap=gaap))
    return out


def parse_yahoo_trend(payload: dict, symbol: str = "") -> list[Consensus]:
    """The consensus rows of Yahoo's earningsTrend module, current quarter first."""
    try:
        trend = payload["quoteSummary"]["result"][0]["earningsTrend"]["trend"]
    except (KeyError, IndexError, TypeError) as error:
        raise DataError(f"Yahoo earningsTrend for {symbol} is empty") from error
    found = []
    for row in trend:
        estimate = row.get("earningsEstimate") or {}
        mean = (estimate.get("avg") or {}).get("raw")
        if mean is None or not row.get("endDate"):
            continue
        found.append(
            Consensus(
                quarter_end=date.fromisoformat(row["endDate"]),
                eps_mean=float(mean),
                eps_low=(estimate.get("low") or {}).get("raw"),
                eps_high=(estimate.get("high") or {}).get("raw"),
                analysts=(estimate.get("numberOfAnalysts") or {}).get("raw"),
                revenue_mean=((row.get("revenueEstimate") or {}).get("avg") or {}).get("raw"),
            )
        )
    return found


def load_panel(path: Path = PANEL_FILE) -> dict[str, list[Surprise]]:
    """Earnings surprises of a wide set of large companies, saved by `pulse-data`."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        symbol: [
            Surprise(
                date.fromisoformat(r["reported"]), r["actual"], r["consensus"], r.get("quarter", ""), r.get("gaap")
            )
            for r in rows
        ]
        for symbol, rows in raw.items()
    }


def save_panel(panel: dict[str, list[Surprise]], path: Path) -> None:
    raw = {
        symbol: [
            {"reported": s.reported.isoformat(), "actual": s.actual, "consensus": s.consensus, "quarter": s.quarter}
            | ({} if s.gaap is None else {"gaap": s.gaap})
            for s in rows
        ]
        for symbol, rows in sorted(panel.items())
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(raw, indent=1) + "\n", encoding="utf-8")


def save_bars(bars: Bars, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "close", "high"])
        writer.writerows(zip(bars.dates.astype(str), bars.close, bars.high, strict=True))


def load_bars(path: Path) -> Bars:
    text = path.read_text(encoding="utf-8")
    rows = list(csv.DictReader(io.StringIO(text)))
    return make_bars([r["date"] for r in rows], [float(r["close"]) for r in rows], [float(r["high"]) for r in rows])


class FolderData:
    """Data saved by `pulse-data`: one csv per series and the surprise panel. Used by the backtest."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._bars: dict[str, Bars] = {}

    def bars(self, key: str) -> Bars:
        if key not in self._bars:
            self._bars[key] = load_bars(self.folder / f"{key}.csv")
        return self._bars[key]

    def consensus(self, symbol: str) -> Consensus | None:
        return None

    def eps_history(self, symbol: str) -> list[Surprise]:
        return load_panel(self.folder / "eps_surprises.json").get(symbol, [])


class LiveData:
    """Fetches each series once per run and keeps it. A source that fails raises `DataError`."""

    def __init__(self, session=None, sleep=time.sleep, tries: int = 3) -> None:
        self._session = session
        self._yahoo_ready = False
        self._crumb = ""
        self.sleep = sleep
        self.tries = tries
        self._bars: dict[str, Bars] = {}
        self._trend: dict[str, list[Consensus]] = {}
        self._history: dict[str, list[Surprise]] = {}
        self._cik: dict[str, int] | None = None

    @property
    def session(self):
        if self._session is None:
            from curl_cffi import requests as cffi  # imported late: tests and the model path never need it

            self._session = cffi.Session(impersonate="chrome")
        return self._session

    def _get(self, url: str, **kwargs):
        last = ""
        for attempt in range(1, self.tries + 1):
            try:
                response = self.session.get(url, timeout=45, **kwargs)
                if response.status_code == 200:
                    return response
                last = f"HTTP {response.status_code}"
            except Exception as error:  # a network failure retries like a 5xx
                last = f"{type(error).__name__}: {str(error)[:80]}"
            if attempt < self.tries:
                self.sleep(2.0 * attempt)
        raise DataError(f"{url.split('?')[0]}: {last}")

    def bars(self, key: str) -> Bars:
        if key not in self._bars:
            if key not in SERIES:
                raise DataError(f"unknown series {key}")
            source, ident = SERIES[key]
            if source == "yahoo":
                self._bars[key] = self._yahoo_bars(ident)
            elif source == "fred":
                self._bars[key] = parse_fred_csv(self._get(FRED_URL.format(id=ident)).text)
            else:
                self._bars[key] = self._vix()
        return self._bars[key]

    def _yahoo_bars(self, symbol: str) -> Bars:
        end = int(time.time()) + 86400
        query = f"period1={YAHOO_START}&period2={end}&interval=1d"
        last = None
        for host in YAHOO_HOSTS:
            try:
                response = self._get(f"https://{host}/v8/finance/chart/{symbol}?{query}")
                return parse_yahoo_chart(response.json())
            except DataError as error:
                last = error
        raise last  # type: ignore[misc]

    def _vix(self) -> Bars:
        try:
            return parse_cboe_csv(self._get(CBOE_VIX_URL).text)
        except DataError as error:  # Yahoo carries the same index
            log.warning("Cboe VIX history failed (%s); trying Yahoo", error)
            return self._yahoo_bars("^VIX")

    def _yahoo_crumb(self) -> str:
        if not self._yahoo_ready:
            try:
                self.session.get("https://fc.yahoo.com", timeout=30)  # sets the cookie; the page itself is a 404
            except Exception as error:
                log.debug("yahoo cookie page: %s", error)
            self._crumb = self._get("https://query1.finance.yahoo.com/v1/test/getcrumb").text.strip()
            self._yahoo_ready = True
        return self._crumb

    def trend(self, symbol: str) -> list[Consensus]:
        if symbol not in self._trend:
            crumb = self._yahoo_crumb()
            url = f"https://query2.finance.yahoo.com/v10/finance/quoteSummary/{symbol}?modules=earningsTrend&crumb={crumb}"
            self._trend[symbol] = parse_yahoo_trend(self._get(url).json(), symbol)
        return self._trend[symbol]

    def consensus(self, symbol: str) -> Consensus | None:
        """The consensus for the quarter that Yahoo calls the current one (the next to be reported)."""
        rows = self.trend(symbol)
        return rows[0] if rows else None

    def gaap_quarters(self, symbol: str) -> dict[date, float]:
        """Diluted GAAP EPS by quarter end from the SEC's free XBRL API; empty when the company is not found."""
        if self._cik is None:
            tickers = self._get(SEC_TICKERS_URL, headers=SEC_HEADERS).json()
            self._cik = {row["ticker"]: int(row["cik_str"]) for row in tickers.values()}
        if symbol not in self._cik:
            return {}
        for concept in EPS_CONCEPTS:
            try:
                url = SEC_CONCEPT_URL.format(cik=self._cik[symbol], concept=concept)
                quarters = parse_edgar_quarters(self._get(url, headers=SEC_HEADERS).json())
            except DataError:  # the company files under the other concept
                continue
            if quarters:
                return quarters
        return {}

    def eps_history(self, symbol: str) -> list[Surprise]:
        """Reported quarters with their GAAP figure where the SEC has it; the GAAP lookup may fail alone."""
        if symbol not in self._history:
            url = NASDAQ_SURPRISE_URL.format(symbol=symbol)
            rows = parse_nasdaq_surprises(self._get(url, headers={"Accept": "application/json"}).json())
            try:
                rows = attach_gaap(rows, self.gaap_quarters(symbol))
            except DataError as error:
                log.warning("no GAAP history for %s: %s", symbol, error)
            self._history[symbol] = rows
        return self._history[symbol]


def fetch_all(folder: Path, panel_symbols: list[str], live: LiveData | None = None) -> dict[str, str]:
    """Save every series and the surprise panel into `folder`; returns one status line per source."""
    live = live or LiveData()
    status: dict[str, str] = {}
    for key in SERIES:
        try:
            bars = live.bars(key)
            save_bars(bars, folder / f"{key}.csv")
            status[key] = f"ok {len(bars)} rows to {bars.last_date}"
        except Exception as error:
            status[key] = f"FAILED {error}"
    panel: dict[str, list[Surprise]] = {}
    for symbol in panel_symbols:
        try:
            panel[symbol] = live.eps_history(symbol)
        except Exception as error:
            status[f"eps:{symbol}"] = f"FAILED {error}"
        live.sleep(1.0)
    if panel:
        save_panel(panel, folder / "eps_surprises.json")
    status["eps_panel"] = f"{len(panel)} companies, {sum(len(v) for v in panel.values())} quarters"
    return status
