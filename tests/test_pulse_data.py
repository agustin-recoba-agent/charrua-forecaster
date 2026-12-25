import json
from datetime import date

import numpy as np
import pytest

from charrua_forecaster.pulse import data
from charrua_forecaster.pulse.data import DataError, LiveData, make_bars

from .fakes import Response, Session

YAHOO = {
    "chart": {
        "result": [
            {
                "timestamp": [1798000000, 1798086400, 1798172800],  # 2026-12-23 to 12-25 UTC
                "indicators": {"quote": [{"close": [10.0, None, 12.0], "high": [10.5, 11.0, 12.5]}]},
            }
        ]
    }
}


def test_yahoo_chart_drops_a_day_without_a_close():
    bars = data.parse_yahoo_chart(YAHOO)
    assert list(bars.close) == [10.0, 12.0]
    assert list(bars.high) == [10.5, 12.5]


def test_yahoo_error_payload_raises():
    with pytest.raises(DataError):
        data.parse_yahoo_chart({"chart": {"result": None, "error": {"code": "Not Found"}}})


def test_fred_skips_missing_values():
    bars = data.parse_fred_csv("observation_date,DGS10\n2026-12-21,4.20\n2026-12-22,.\n2026-12-23,4.25\n")
    assert [str(d) for d in bars.dates] == ["2026-12-21", "2026-12-23"]
    assert list(bars.close) == [4.20, 4.25]


def test_cboe_rows_carry_the_intraday_high():
    bars = data.parse_cboe_csv(
        "DATE,OPEN,HIGH,LOW,CLOSE\n12/22/2026,16.0,18.5,15.5,16.4\n12/23/2026,16.4,17.0,15.0,15.7\n"
    )
    assert list(bars.high) == [18.5, 17.0]
    assert bars.last_date == date(2026, 12, 23)


def test_nasdaq_surprises_come_oldest_first_and_skip_broken_rows():
    payload = {
        "data": {
            "earningsSurpriseTable": {
                "rows": [
                    {"dateReported": "11/17/2026", "eps": 2.68, "consensusForecast": "2.47"},
                    {"dateReported": "8/26/2026", "eps": 2.22, "consensusForecast": "2.09"},
                    {"dateReported": "5/20/2026", "eps": 1.87, "consensusForecast": "N/A"},
                ]
            }
        }
    }
    rows = data.parse_nasdaq_surprises(payload)
    assert [r.reported for r in rows] == [date(2026, 8, 26), date(2026, 11, 17)]
    assert rows[1].relative == pytest.approx(0.21 / 2.47)


def test_yahoo_trend_gives_the_consensus_per_quarter():
    payload = {
        "quoteSummary": {
            "result": [
                {
                    "earningsTrend": {
                        "trend": [
                            {
                                "endDate": "2027-01-31",
                                "earningsEstimate": {
                                    "avg": {"raw": 2.87},
                                    "low": {"raw": 2.5},
                                    "high": {"raw": 3.1},
                                    "numberOfAnalysts": {"raw": 44},
                                },
                                "revenueEstimate": {"avg": {"raw": 130e9}},
                            },
                            {"endDate": "2027-04-30", "earningsEstimate": {}},
                        ]
                    }
                }
            ]
        }
    }
    (row,) = data.parse_yahoo_trend(payload, "NVDA")
    assert (row.quarter_end, row.eps_mean, row.analysts, row.revenue_mean) == (date(2027, 1, 31), 2.87, 44, 130e9)


def test_bars_are_sorted_deduplicated_and_cut_by_date():
    bars = make_bars(["2026-01-05", "2026-01-02", "2026-01-02"], [3.0, 1.0, 1.0])
    assert list(bars.close) == [1.0, 3.0]
    assert list(bars.until(date(2026, 1, 3)).close) == [1.0]
    assert len(bars.until(date(2025, 1, 1))) == 0


def test_a_saved_panel_and_series_read_back_the_same(tmp_path):
    panel = {"AAA": [data.Surprise(date(2026, 1, 2), 1.1, 1.0)]}
    data.save_panel(panel, tmp_path / "eps_surprises.json")
    assert data.load_panel(tmp_path / "eps_surprises.json") == panel
    bars = make_bars(["2026-01-02", "2026-01-05"], [1.0, 2.0], [1.5, 2.5])
    data.save_bars(bars, tmp_path / "ES.csv")
    back = data.FolderData(tmp_path).bars("ES")
    assert np.array_equal(back.close, bars.close) and np.array_equal(back.high, bars.high)


def test_the_shipped_panel_reads_and_covers_many_companies():
    panel = data.load_panel()
    assert len(panel) >= 50 and sum(len(rows) for rows in panel.values()) >= 150


def test_live_fetch_retries_then_raises_a_data_error():
    calls = []

    def answer(method, url, kw):
        calls.append(url)
        return Response(429, text="slow down")

    live = LiveData(Session(answer), sleep=lambda s: None, tries=3)
    with pytest.raises(DataError, match="HTTP 429"):
        live.bars("UST10Y")
    assert len(calls) == 3


def test_live_series_is_fetched_once_and_cached():
    calls = []

    def answer(method, url, kw):
        calls.append(url)
        return Response(text="observation_date,DGS10\n2026-12-21,4.20\n")

    live = LiveData(Session(answer), sleep=lambda s: None)
    live.bars("UST10Y")
    live.bars("UST10Y")
    assert len(calls) == 1


def test_vix_falls_back_to_yahoo_when_cboe_fails():
    def answer(method, url, kw):
        if "cboe" in url:
            return Response(503, text="down")
        return Response(text=json.dumps(YAHOO))

    live = LiveData(Session(answer), sleep=lambda s: None, tries=1)
    assert len(live.bars("VIX")) == 2


EDGAR = {
    "units": {
        "USD/shares": [
            {"start": "2025-03-30", "end": "2025-06-28", "val": 0.54, "filed": "2025-08-06"},
            {"start": "2025-03-30", "end": "2025-06-28", "val": 0.55, "filed": "2026-08-05"},  # a later filing wins
            {"start": "2024-12-29", "end": "2025-09-27", "val": 1.73, "filed": "2025-11-05"},  # nine months
            {"start": "2025-06-29", "end": "2025-09-27", "val": 0.75, "filed": "2025-11-05"},
            {"start": "2024-12-29", "end": "2025-12-27", "val": 2.65, "filed": "2026-02-04"},  # the year
            {"start": "bad", "end": "2025-12-27", "val": 1.0},
        ]
    }
}


def test_edgar_quarters_take_the_latest_filing_and_derive_the_fourth_from_the_year():
    quarters = data.parse_edgar_quarters(EDGAR)
    assert quarters[date(2025, 6, 28)] == 0.55
    assert quarters[date(2025, 9, 27)] == 0.75
    assert quarters[date(2025, 12, 27)] == pytest.approx(0.92)  # 2.65 less the nine months' 1.73


def test_gaap_is_attached_by_quarter_month():
    rows = [
        data.Surprise(date(2026, 2, 3), 1.24, 1.11, "2025-12"),
        data.Surprise(date(2026, 5, 5), 1.11, 1.06, "2026-03"),
        data.Surprise(date(2026, 8, 4), 1.44, 1.35, ""),
    ]
    quarters = {date(2025, 12, 27): 0.92, date(2026, 3, 28): 0.84}
    out = data.attach_gaap(rows, quarters)
    assert [r.gaap for r in out] == [0.92, 0.84, None]
    assert out[0].gaap_relative == pytest.approx((0.92 - 1.11) / 1.11)
    assert out[2].gaap_relative is None


def test_nasdaq_rows_carry_the_quarter_month():
    payload = {
        "data": {
            "earningsSurpriseTable": {
                "rows": [
                    {"fiscalQtrEnd": "Oct 2026", "dateReported": "11/17/2026", "eps": 2.68, "consensusForecast": "2.47"}
                ]
            }
        }
    }
    assert data.parse_nasdaq_surprises(payload)[0].quarter == "2026-10"


def test_the_panel_keeps_gaap_through_a_save_and_load(tmp_path):
    rows = [
        data.Surprise(date(2026, 2, 3), 1.24, 1.11, "2025-12", 0.92),
        data.Surprise(date(2026, 5, 5), 1.1, 1.0, "2026-03"),
    ]
    data.save_panel({"AMD": rows}, tmp_path / "p.json")
    assert data.load_panel(tmp_path / "p.json")["AMD"] == rows


def test_live_gaap_quarters_use_the_sec_company_concept_and_the_company_without_one_gets_none():
    def answer(method, url, kw):
        assert kw["headers"]["User-Agent"]
        if url.endswith("company_tickers.json"):
            return Response(body={"0": {"cik_str": 2488, "ticker": "AMD", "title": "AMD"}})
        if "EarningsPerShareDiluted" in url:
            return Response(body=EDGAR)
        return Response(404, text="no")

    live = LiveData(Session(answer), sleep=lambda s: None, tries=1)
    assert live.gaap_quarters("AMD")[date(2025, 9, 27)] == 0.75
    assert live.gaap_quarters("ZZZZ") == {}


def test_the_shipped_panel_has_gaap_for_most_quarters():
    panel = data.load_panel()
    rows = [s for items in panel.values() for s in items]
    assert sum(s.gaap is not None for s in rows) > 0.7 * len(rows)
