"""
benchmark.py - did the trades beat the benchmark?

Method ("same dollars, same dates"): every buy in data/positions.json["trades"] is
mirrored by buying the same dollar amount of (a) the stock's sector ETF and (b) SPY on the
same date. Every sell sells the same FRACTION of that shadow position. Open positions are
marked to the latest close. Because the cash flows are identical, the difference in
profit is purely stock selection (+ timing), measured in dollars.

    alpha_$ = actual P/L - shadow P/L          return_% = P/L / dollars invested

DEMO: the tickers are fictional, so prices here are SYNTHETIC (seeded random paths that pass
through the recorded fill prices). Nothing is real market data.

Limits: prices are unadjusted closes (dividends ignored for both sides); the actual side
uses your real fill prices on trade dates and closes afterwards.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
BROAD = "SPY"

SECTOR_TO_ETF = {
    "Technology": "XLK", "Healthcare": "XLV", "Financial Services": "XLF",
    "Consumer Cyclical": "XLY", "Consumer Discretionary": "XLY",
    "Consumer Defensive": "XLP", "Consumer Staples": "XLP", "Industrials": "XLI",
    "Energy": "XLE", "Utilities": "XLU", "Basic Materials": "XLB", "Materials": "XLB",
    "Real Estate": "XLRE", "Communication Services": "XLC",
}
ETF_NAMES = {
    "XLK": "Technology", "XLV": "Health Care", "XLF": "Financials",
    "XLY": "Consumer Discretionary", "XLP": "Consumer Staples", "XLI": "Industrials",
    "XLE": "Energy", "XLU": "Utilities", "XLB": "Materials", "XLRE": "Real Estate",
    "XLC": "Communication Services", "SPY": "S&P 500",
}
_KNOWN = {"NVLX": "XLK", "VRNT": "XLK", "HLXT": "XLV", "TRSP": "XLI", "CRSN": "XLY",
          "PRMR": "XLE", "FNBK": "XLF", "STFD": "XLP"}

# Synthetic benchmark paths: (start price, end price) for each ETF over the window.
_BENCH = {"SPY": (560.0, 596.0), "XLK": (225.0, 241.0), "XLV": (145.0, 148.0),
          "XLI": (128.0, 134.0), "XLY": (212.0, 214.0), "XLE": (88.0, 85.0),
          "XLF": (49.0, 52.0), "XLP": (80.0, 82.0), "XLU": (78.0, 81.0),
          "XLB": (90.0, 91.0), "XLRE": (42.0, 43.0), "XLC": (95.0, 100.0)}


def etf_for(ticker: str) -> str:
    """Sector ETF for a (fictional) demo ticker; anything unknown benchmarks to SPY."""
    return _KNOWN.get(ticker, BROAD)


def _bridge(days, anchors, vol, seed):
    """Daily closes through every (date, price) anchor: noisy, but exact at the anchors."""
    import zlib
    rng = np.random.default_rng(zlib.crc32(seed.encode()))
    anchors = sorted((pd.Timestamp(d), float(p)) for d, p in anchors)
    out = pd.Series(index=days, dtype=float)
    for (d0, p0), (d1, p1) in zip(anchors, anchors[1:]):
        seg = days[(days >= d0) & (days <= d1)]
        n = len(seg) - 1
        if n < 1:
            continue
        r = rng.normal(0, vol, n)
        r = r - r.mean() + np.log(p1 / p0) / n      # hit p1 exactly on d1
        out.loc[seg] = p0 * np.exp(np.concatenate([[0], np.cumsum(r)]))
    first, last = anchors[0], anchors[-1]
    out.loc[days[days <= first[0]]] = first[1]
    out.loc[days[days >= last[0]]] = last[1]
    return out


def fetch_prices(tickers: list, start: str, trades: list | None = None) -> pd.DataFrame:
    """SYNTHETIC daily closes (demo): stocks pass through their recorded fill prices and
    end at the sample current price; ETFs/SPY drift between fixed start and end levels."""
    pipe = json.loads((DATA_DIR / "pipeline_output.json").read_text(encoding="utf-8"))
    end = pd.Timestamp(pipe["date"])
    days = pd.bdate_range(pd.Timestamp(start) - pd.Timedelta(days=7), end)
    cur = {t: f.get("current_price") for t, f in pipe.get("forecast", {}).items()}
    cols = {}
    for tk in sorted(set(tickers)):
        if tk in _BENCH:
            p0, p1 = _BENCH[tk]
            cols[tk] = _bridge(days, [(days[0], p0), (days[-1], p1)], 0.008, tk)
            continue
        pts = [(t["date"], t["price"]) for t in (trades or []) if t["ticker"] == tk]
        if not pts:
            continue
        last = cur.get(tk) or pts[-1][1]
        anchors = pts + [(end, last)]
        # one anchor per date (repeat fills the same day keep the last price)
        anchors = list({pd.Timestamp(d): p for d, p in anchors}.items())
        cols[tk] = _bridge(days, anchors, 0.014, tk)
    return pd.DataFrame(cols, index=days)


def run(trades: list, prices: pd.DataFrame, etf_of: dict) -> pd.DataFrame:
    """Daily cumulative P/L for the actual trades vs sector-ETF and SPY shadows.

    Returns a DataFrame indexed by date: invested, actual_pl, sector_pl, spy_pl.
    """
    if not trades:
        return pd.DataFrame()
    # Same-day trades: process BUYs before SELLs (as unmatched_sells does). Ledger order within
    # a day is arbitrary, and a SELL read before its BUY would be skipped as unmatched, leaving
    # the BUY "held" forever and marked to market, which overstated the actual side.
    tr = sorted(trades, key=lambda x: (x["date"], x["side"] != "BUY"))
    px = prices.ffill()
    days = px.index[px.index >= pd.Timestamp(tr[0]["date"])]

    def at(col, day):
        return float(px[col].loc[:day].iloc[-1])

    held, u_sec, u_spy = {}, {}, {}
    flow = sec_flow = spy_flow = invested = 0.0
    rows, i = [], 0
    for day in days:
        while i < len(tr) and pd.Timestamp(tr[i]["date"]) <= day:
            t = tr[i]; i += 1
            tk, n, amt = t["ticker"], t["shares"], t["amount"]
            etf = etf_of[tk]
            if t["side"] == "BUY":
                held[tk] = held.get(tk, 0) + n
                u_sec[tk] = u_sec.get(tk, 0) + amt / at(etf, day)
                u_spy[tk] = u_spy.get(tk, 0) + amt / at(BROAD, day)
                flow -= amt; sec_flow -= amt; spy_flow -= amt; invested += amt
            else:
                # Only the part of a sale that closes a purchase in the ledger can be
                # measured; sales of shares bought before the ledger starts are skipped.
                matched = min(n, held.get(tk, 0))
                if matched <= 1e-9:
                    continue
                amt *= matched / n
                n = matched
                frac = min(1.0, n / held[tk])
                s_units, p_units = u_sec.get(tk, 0) * frac, u_spy.get(tk, 0) * frac
                sec_flow += s_units * at(etf, day)
                spy_flow += p_units * at(BROAD, day)
                u_sec[tk] = u_sec.get(tk, 0) - s_units
                u_spy[tk] = u_spy.get(tk, 0) - p_units
                held[tk] = held.get(tk, 0) - n
                flow += amt
        rows.append({
            "date": day, "invested": invested,
            "actual_pl": flow + sum(n * at(tk, day) for tk, n in held.items() if n > 1e-9),
            "sector_pl": sec_flow + sum(u * at(etf_of[tk], day) for tk, u in u_sec.items()),
            "spy_pl": spy_flow + sum(u * at(BROAD, day) for tk, u in u_spy.items()),
        })
    return pd.DataFrame(rows).set_index("date")


def summarize(series: pd.DataFrame) -> dict:
    """Final-day totals, returns on dollars invested, and alpha."""
    if series.empty:
        return {}
    last = series.iloc[-1]
    inv = last["invested"] or float("nan")
    out = {"as_of": series.index[-1].date().isoformat(), "invested": last["invested"]}
    for k in ("actual", "sector", "spy"):
        out[f"{k}_pl"] = last[f"{k}_pl"]
        out[f"{k}_ret"] = last[f"{k}_pl"] / inv * 100
    out["alpha_sector_$"] = out["actual_pl"] - out["sector_pl"]
    out["alpha_spy_$"] = out["actual_pl"] - out["spy_pl"]
    out["alpha_sector_pct"] = out["actual_ret"] - out["sector_ret"]
    out["alpha_spy_pct"] = out["actual_ret"] - out["spy_ret"]
    out["beats_sector"] = out["alpha_sector_$"] > 0
    out["beats_spy"] = out["alpha_spy_$"] > 0
    return out


def monthly(series: pd.DataFrame) -> pd.DataFrame:
    """Per-calendar-month P/L: what each side earned DURING the month (change in cumulative
    P/L between month-ends), plus the cumulative return on dollars invested at month-end."""
    if series.empty:
        return pd.DataFrame()
    last = series.groupby(series.index.to_period("M")).last()
    delta = last[["actual_pl", "sector_pl", "spy_pl"]].diff()
    delta.iloc[0] = last[["actual_pl", "sector_pl", "spy_pl"]].iloc[0]
    out = pd.DataFrame({
        "Month": [p.strftime("%b %Y") for p in last.index],
        "Your P/L ($)": delta["actual_pl"].round(2).values,
        "Sector ETFs ($)": delta["sector_pl"].round(2).values,
        "SPY ($)": delta["spy_pl"].round(2).values,
        "Alpha vs sector ($)": (delta["actual_pl"] - delta["sector_pl"]).round(2).values,
        "Alpha vs SPY ($)": (delta["actual_pl"] - delta["spy_pl"]).round(2).values,
        "Invested to date ($)": last["invested"].round(2).values,
        "Your cum. %": (last["actual_pl"] / last["invested"] * 100).round(2).values,
        "Sector cum. %": (last["sector_pl"] / last["invested"] * 100).round(2).values,
        "SPY cum. %": (last["spy_pl"] / last["invested"] * 100).round(2).values,
    })
    return out


def unmatched_sells(trades: list) -> list:
    """Sells (or parts of sells) with no earlier purchase in the ledger: [(ticker, date, shares)]."""
    held, out = {}, []
    for t in sorted(trades, key=lambda x: (x["date"], x["side"] != "BUY")):
        tk = t["ticker"]
        if t["side"] == "BUY":
            held[tk] = held.get(tk, 0) + t["shares"]
        else:
            short = t["shares"] - held.get(tk, 0)
            if short > 1e-9:
                out.append((tk, t["date"], short))
            held[tk] = max(0.0, held.get(tk, 0) - t["shares"])
    return out


def evaluate(trades: list, prices: pd.DataFrame | None = None) -> dict:
    """Full report: portfolio series + summary, and a per-stock breakdown."""
    unmatched = unmatched_sells(trades)
    buys = {t["ticker"] for t in trades if t["side"] == "BUY"}
    trades = [t for t in trades if t["ticker"] in buys]
    tickers = sorted(buys)
    etf_of = {tk: etf_for(tk) for tk in tickers}
    if prices is None:
        first = min(t["date"] for t in trades)
        prices = fetch_prices(tickers + sorted(set(etf_of.values())) + [BROAD], first, trades)
    series = run(trades, prices, etf_of)
    per = []
    for tk in tickers:
        s = summarize(run([t for t in trades if t["ticker"] == tk], prices, etf_of))
        s.update(ticker=tk, etf=etf_of[tk])
        per.append(s)
    return {"series": series, "summary": summarize(series), "per_stock": per,
            "etf_of": etf_of, "unmatched": unmatched,
            "monthly": monthly(series)}
