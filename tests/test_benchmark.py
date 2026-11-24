import pandas as pd
import pytest

import benchmark as b


def prices():
    idx = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"])
    return pd.DataFrame({"AAA": [100, 110, 120], "XLI": [50, 50, 55], "SPY": [400, 400, 420]},
                        index=idx, dtype=float)


def test_open_position_beats_etf():
    tr = [{"date": "2026-01-05", "side": "BUY", "ticker": "AAA", "shares": 10,
           "price": 100, "amount": 1000}]
    s = b.summarize(b.run(tr, prices(), {"AAA": "XLI"}))
    assert s["actual_pl"] == pytest.approx(200)       # 10 sh * (120-100)
    assert s["sector_pl"] == pytest.approx(100)       # +10% on $1000
    assert s["spy_pl"] == pytest.approx(50)           # +5%
    assert s["alpha_sector_$"] == pytest.approx(100) and s["beats_sector"] and s["beats_spy"]
    assert s["actual_ret"] == pytest.approx(20)


def test_closed_position_realized_and_shadow_sold_same_fraction():
    tr = [{"date": "2026-01-05", "side": "BUY", "ticker": "AAA", "shares": 10,
           "price": 100, "amount": 1000},
          {"date": "2026-01-06", "side": "SELL", "ticker": "AAA", "shares": 10,
           "price": 110, "amount": 1100}]
    s = b.summarize(b.run(tr, prices(), {"AAA": "XLI"}))
    assert s["actual_pl"] == pytest.approx(100)       # realized, later 120 irrelevant
    assert s["sector_pl"] == pytest.approx(0)         # XLI flat 50 -> 50 by the sale date
    assert s["spy_pl"] == pytest.approx(0)
    assert s["beats_sector"]


def test_partial_sell_and_loser():
    tr = [{"date": "2026-01-06", "side": "BUY", "ticker": "AAA", "shares": 10,
           "price": 110, "amount": 1100},
          {"date": "2026-01-07", "side": "SELL", "ticker": "AAA", "shares": 5,
           "price": 105, "amount": 525}]
    s = b.summarize(b.run(tr, prices(), {"AAA": "XLI"}))
    # cash 525 + 5 sh * 120 - 1100 = 25
    assert s["actual_pl"] == pytest.approx(25)
    assert s["sector_pl"] == pytest.approx(110)       # $1100 in XLI 50->55 = +10%
    assert not s["beats_sector"]


def test_empty():
    assert b.run([], prices(), {}).empty and b.summarize(b.run([], prices(), {})) == {}
