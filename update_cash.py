"""
update_cash.py - keep data/positions.json (cash + holdings) in sync with the broker.

positions.json is the single source of truth for cash_available and open_positions.
daily_pipeline.py never records buys/sells itself; run this after each broker fill.

Usage (from stock-trading-system/):
    python update_cash.py --show
    python update_cash.py --set 2250.00
    python update_cash.py --set-value 2172.00                  # total account value from Merrill
    python update_cash.py --buy  MAR --shares 2 --price 428.39 [--stop 411.75]
    python update_cash.py --sell MAR --shares 2 --price 440.00
    python update_cash.py --sell MAR --all --price 440.00      # close whole position
    python update_cash.py --import fills.csv                   # batch of buy fills (CSV/TSV)
    python update_cash.py --set-stop TRSP --stop 109.10         # record a stop AFTER you place it

Fill files need a header row with a ticker column (Stock/Symbol/Ticker), a shares column
(Shares/Quantity/Qty) and a price column (Price/Fill Price/Avg Price). Optional: Date.
$ and commas are fine. A Stop column is ignored on import: record stops separately with
--set-stop once the broker has finalized the purchase and you have placed the order.

Add --dry-run to preview without writing, --force to allow cash to go negative,
--file PATH to operate on a different positions file.
"""

import argparse
import json
import os
import sys
import tempfile
from datetime import date
from pathlib import Path

DEFAULT_FILE = Path(__file__).resolve().parent / "data" / "positions.json"


def load(path: Path) -> dict:
    if path.exists():
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    else:
        d = {}
    d.setdefault("cash_available", 0.0)
    d.setdefault("open_positions", {})
    d.setdefault("stop_loss_orders", {})
    d.setdefault("trades", [])   # dated ledger used by the benchmark comparison
    return d


def save(path: Path, d: dict) -> None:
    d["as_of"] = date.today().isoformat()
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)
    os.replace(tmp, path)  # atomic: never leaves a half-written file


def set_account_value(d: dict, value: float) -> str:
    """Record the broker's total account value (cash + holdings at market) and today's date.

    Stored separately from cash_available. It is a reported figure, never computed here,
    because the app only knows holdings at cost, not at market.
    """
    if value < 0:
        raise ValueError("Account value cannot be negative.")
    d["account_value"] = round(float(value), 2)
    d["account_value_date"] = date.today().isoformat()
    return f"Account value set to ${d['account_value']:,.2f} (as of {d['account_value_date']})."


def show(d: dict) -> None:
    print(f"Cash available: ${d['cash_available']:,.2f}")
    if d.get("account_value") is not None:
        print(f"Account value:  ${d['account_value']:,.2f} (as of {d.get('account_value_date', '?')})")
    pos = d["open_positions"]
    if not pos:
        print("Open positions: none")
        return
    print("Open positions:")
    for t, p in pos.items():
        print(f"  {t}: shares={p.get('shares')}  cost_basis={p.get('cost_basis')}  "
              f"stop={p.get('stop')}  added={p.get('added_date')}")


# -- Reusable operations (used by the CLI and by the dashboard) -----------------

_ALIASES = {
    "ticker": ("stock", "symbol", "ticker", "security"),
    "shares": ("shares", "quantity", "qty", "filled", "filled qty"),
    "price":  ("price", "fill price", "avg price", "average price", "executed price"),
    "date":   ("date", "trade date", "fill date", "executed"),
}


def _num(x) -> float:
    """'$1,234.50' -> 1234.5; accounting negatives '($255.54)' -> -255.54."""
    t = str(x).replace("$", "").replace(",", "").strip()
    if t.startswith("(") and t.endswith(")"):
        return -float(t[1:-1].strip())
    return float(t)


def _trade_date(settle) -> str:
    """broker lists SETTLEMENT dates; US equities settle T+1, so the trade happened the
    previous business day (ignores market holidays)."""
    from datetime import timedelta
    d = date.fromisoformat(_iso(settle))
    d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.isoformat()


def parse_fills(text: str) -> list:
    """Parse pasted/uploaded broker fills into [{ticker, shares, price, date?}, ...].

    Accepts tab-, comma- or space-separated text with a header row. Raises ValueError
    with a row-specific message on anything it cannot read, so nothing is half-imported.
    """
    lines = [ln for ln in text.replace("\r", "").split("\n")
             if ln.strip() and ln.strip().lower() != "false"]
    if len(lines) < 2:
        raise ValueError("Need a header row and at least one fill.")

    # Broker downloads (title lines, order or activity columns): keep completed buys only
    first = lines[0].lower().replace('"', "")
    if first.startswith("exported on") or any(
            k in first for k in ("trade action", "description", "status")):
        try:
            rows = parse_sells("\n".join(lines), include_buys=True)
        except ValueError as e:
            if str(e).startswith("Row "):
                raise
            rows = []
        buys = [{k: r[k] for k in ("ticker", "shares", "price", "date") if k in r}
                for r in rows if r["side"] == "BUY"]
        if not buys:
            raise ValueError("No completed purchases found in this file. Open stop orders go "
                             "in section 2, sales in the sales section.")
        return buys

    def split(ln):
        if "\t" in ln:
            return [c.strip() for c in ln.split("\t")]
        if "," in ln:
            import csv
            return [c.strip() for c in next(csv.reader([ln]))]
        return ln.split()

    header = [h.strip().lower() for h in split(lines[0])]
    col = {}
    for key, names in _ALIASES.items():
        for i, h in enumerate(header):
            if h in names:
                col[key] = i
                break
    missing = [k for k in ("ticker", "shares", "price") if k not in col]
    if missing:
        raise ValueError(f"Header is missing column(s): {', '.join(missing)}. "
                         f"Found: {', '.join(header)}")
    fills = []
    act = header.index("trade action") if "trade action" in header else None
    for n, ln in enumerate(lines[1:], start=2):
        cells = split(ln)
        if act is not None and act < len(cells) and cells[act].strip().upper() == "SELL":
            raise ValueError(f"Row {n} is a SELL. Record sales in section 3 (sales), "
                             f"not as purchases.")
        try:
            f = {"ticker": cells[col["ticker"]].upper().strip(),
                 "shares": _num(cells[col["shares"]]),
                 "price": _num(cells[col["price"]])}
            if "date" in col and col["date"] < len(cells) and cells[col["date"]]:
                f["date"] = cells[col["date"]].strip()
        except (IndexError, ValueError):
            raise ValueError(f"Row {n} could not be read: {ln!r}")
        if not f["ticker"].isalpha() or f["shares"] <= 0 or f["price"] <= 0:
            raise ValueError(f"Row {n} has an invalid ticker, share count or price: {ln!r}")
        fills.append(f)
    return fills


def _iso(s) -> str:
    """Best-effort conversion of a broker date string to YYYY-MM-DD (today if unreadable)."""
    from datetime import datetime
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%m-%d-%Y"):
        try:
            return datetime.strptime(str(s).strip(), fmt).date().isoformat()
        except ValueError:
            pass
    return date.today().isoformat()


def _log_trade(d: dict, side: str, t: str, shares: float, price: float,
               amount: float, trade_date=None) -> None:
    d.setdefault("trades", []).append({
        "date": _iso(trade_date) if trade_date else date.today().isoformat(),
        "side": side, "ticker": t, "shares": shares,
        "price": round(price, 4), "amount": round(amount, 2)})


def apply_buy(d: dict, t: str, shares: float, price: float,
              stop: float | None = None, force: bool = False,
              trade_date=None) -> float:
    """Record one buy fill into d (mutates). Returns the cost. Raises ValueError."""
    if shares <= 0 or price <= 0:
        raise ValueError(f"{t}: shares and price must be > 0")
    cost = shares * price
    if cost > d["cash_available"] + 1e-9 and not force:
        raise ValueError(f"{t}: cost ${cost:,.2f} exceeds cash ${d['cash_available']:,.2f}")
    pos = d["open_positions"]
    cur = pos.get(t)
    if cur and cur.get("shares"):
        total = cur["shares"] + shares
        avg = (cur["shares"] * cur["cost_basis"] + cost) / total
        cur.update(shares=total, cost_basis=round(avg, 4))
    else:
        pos[t] = {"shares": shares, "cost_basis": round(price, 4),
                  "stop": None, "added_date": date.today().isoformat()}
    if stop is not None:
        pos[t]["stop"] = stop
    if pos[t].get("stop") is not None:
        d["stop_loss_orders"][t] = pos[t]["stop"]
    d["cash_available"] = round(d["cash_available"] - cost, 2)
    _log_trade(d, "BUY", t, shares, price, cost, trade_date)
    return cost


def import_fills(d: dict, fills: list, force: bool = False,
                 allow_duplicates: bool = False) -> list:
    """Apply a batch of buy fills to d ALL-OR-NOTHING. Returns report lines.

    Duplicate protection: a fill identical (ticker/shares/price/date) to one already
    imported is skipped, so pasting the same download twice cannot double-count.
    On any error d is left untouched and ValueError is raised.
    """
    import copy
    work = copy.deepcopy(d)
    log = work.setdefault("fills_log", [])
    report = []
    matched = set()
    for f in fills:
        key = f"{f['ticker']}|{f['shares']:g}|{f['price']:.4f}|{f.get('date', '')}"
        # Also match the ledger: a hand-entered buy is dated the day it was typed in,
        # which can be weeks after the broker's date. Each entry matches only once.
        match = next((i for i, t in enumerate(d.get("trades", []))
                      if f.get("date") and i not in matched
                      and t["side"] == "BUY" and t["ticker"] == f["ticker"]
                      and abs(t["shares"] - f["shares"]) < 1e-9
                      and abs(t["price"] - f["price"]) < 0.005
                      and abs((date.fromisoformat(t["date"])
                               - date.fromisoformat(_iso(f["date"]))).days) <= 45), None)
        in_ledger = match is not None
        if in_ledger:
            matched.add(match)
        if (key in log or in_ledger) and not allow_duplicates:
            report.append(f"SKIPPED duplicate: {f['ticker']} {f['shares']:g} @ ${f['price']:,.2f}")
            continue
        cost = apply_buy(work, f["ticker"], f["shares"], f["price"], force=force,
                         trade_date=f.get("date"))
        log.append(key)
        report.append(f"BOUGHT {f['ticker']}: {f['shares']:g} @ ${f['price']:,.2f} = ${cost:,.2f}")
    d.clear()
    d.update(work)
    return report


def parse_sells(text: str, include_buys: bool = False) -> list:
    """Parse pasted/uploaded broker SELL executions into
    [{ticker, shares, price, date?, amount?}].

    Handles the broker account-activity export (Settlement date, Description, Type,
    Symbol/ CUSIP, Quantity, Price, Amount): sales have a NEGATIVE quantity, total /
    blank-symbol rows are ignored, and Amount (net of fees) is used as the cash proceeds.
    Also handles simple Stock, Shares, Price files. With Trade Action / Status columns
    only filled SELL rows are used.
    """
    import csv
    lines = [ln for ln in text.replace("\r", "").split("\n") if ln.strip()]

    def split(ln):
        if "\t" in ln:
            return [c.strip() for c in ln.split("\t")]
        if "," in ln:
            return [c.strip() for c in next(csv.reader([ln]))]
        return ln.split()

    aliases = {
        "ticker": _ALIASES["ticker"] + ("symbol/ cusip", "symbol/cusip"),
        "shares": _ALIASES["shares"],
        "price": _ALIASES["price"],
        "date": _ALIASES["date"] + ("settlement date", "settlement"),
        "amount": ("amount", "net amount", "proceeds"),
    }

    def find_cols(h):
        col = {}
        for key, names in aliases.items():
            for i, name in enumerate(h):
                if name in names:
                    col[key] = i
                    break
        return col

    # Skip any title/preamble lines above the header row.
    start = None
    for i, ln in enumerate(lines):
        h = [c.strip().lower().lstrip("﻿") for c in split(ln)]
        if all(k in find_cols(h) for k in ("ticker", "shares", "price")):
            start, header = i, h
            break
    if start is None:
        raise ValueError("Header row not found. Need Symbol/Stock, Quantity/Shares and "
                         "Price columns.")
    col = find_cols(header)
    act = header.index("trade action") if "trade action" in header else None
    stat = header.index("status") if "status" in header else None
    desc = header.index("description") if "description" in header else None
    sells = []
    for n, ln in enumerate(lines[start + 1:], start=start + 2):
        cells = split(ln)
        try:
            sym = cells[col["ticker"]].strip() if col["ticker"] < len(cells) else ""
            if not sym:          # "Total Nov 2026" and blank rows
                continue
            if act is not None and cells[act].strip().upper() not in (
                    ("SELL", "BUY") if include_buys else ("SELL",)):
                continue
            if stat is not None and cells[stat].strip().upper() not in (
                    "FILLED", "EXECUTED", "CLOSED", "COMPLETE", "COMPLETED"):
                continue
            if desc is not None and act is None and (
                    col["shares"] >= len(cells)
                    or cells[col["shares"]].strip() in ("", "--")):
                continue                            # dividends/interest: no quantity
            qty = _num(cells[col["shares"]])
            is_buy = False
            if act is None and desc is not None:   # activity export: mixed row types
                d_txt = cells[desc].strip().lower()
                is_sale = qty < 0 or d_txt.startswith("sale")
                is_buy = include_buys and qty > 0 and d_txt.startswith(("purchase", "buy"))
                if not (is_sale or is_buy):
                    continue                        # dividends, interest, transfers, etc.
            elif include_buys and act is not None:
                is_buy = cells[act].strip().upper() == "BUY"
            s = {"ticker": sym.upper(), "shares": abs(qty),
                 "price": _num(cells[col["price"]]), "side": "BUY" if is_buy else "SELL"}
            if "date" in col and col["date"] < len(cells) and cells[col["date"]]:
                s["date"] = cells[col["date"]].strip()
                if header[col["date"]].startswith("settlement"):
                    s["date"] = _trade_date(s["date"])
            if "amount" in col and col["amount"] < len(cells) and cells[col["amount"]]:
                s["amount"] = abs(_num(cells[col["amount"]]))
        except (IndexError, ValueError):
            raise ValueError(f"Row {n} could not be read: {ln!r}")
        if not s["ticker"].isalpha() or s["shares"] <= 0 or s["price"] <= 0:
            raise ValueError(f"Row {n} has an invalid ticker, share count or price: {ln!r}")
        sells.append(s)
    if not sells:
        raise ValueError("No SELL rows found in this file.")
    return sells


def import_history(d: dict, rows: list) -> list:
    """Merge broker trade history (from parse_sells(include_buys=True)) into the ledger.

    HISTORY ONLY: cash and open positions are NOT changed. Rows are matched to existing
    ledger entries by ticker/side/shares/price (any date) so nothing is double counted;
    a matched entry just takes the broker's date. Returns report lines.
    """
    led = d.setdefault("trades", [])
    report = []
    for r in rows:
        amt = r.get("amount") or r["shares"] * r["price"]
        new = {"date": _iso(r.get("date")), "side": r["side"], "ticker": r["ticker"],
               "shares": r["shares"], "price": round(r["price"], 4), "amount": round(amt, 2)}
        same = [t for t in led if t["ticker"] == new["ticker"] and t["side"] == new["side"]
                and abs(t["shares"] - new["shares"]) < 1e-9
                and abs(t["price"] - new["price"]) < 0.005]
        exact = [t for t in same if t["date"] == new["date"]]
        if exact:
            report.append(f"already recorded: {new['side']} {new['ticker']} {new['date']}")
        elif same:
            same[0].update(date=new["date"], amount=new["amount"])
            report.append(f"date corrected: {new['side']} {new['ticker']} -> {new['date']}")
        else:
            led.append(new)
            report.append(f"added: {new['side']} {new['ticker']} {new['shares']:g} @ "
                          f"${new['price']:,.2f} on {new['date']}")
    led.sort(key=lambda t: t["date"])
    return report


def apply_sell(d: dict, t: str, shares: float, price: float, force: bool = False,
               proceeds: float | None = None, trade_date=None) -> float:
    """Record one sell fill into d (mutates). Returns proceeds. Raises ValueError."""
    if shares <= 0 or price <= 0:
        raise ValueError(f"{t}: shares and price must be > 0")
    cur = d["open_positions"].get(t)
    if not cur:
        raise ValueError(f"{t} is not an open position.")
    held = cur.get("shares") or 0
    if shares > held + 1e-9 and not force:
        raise ValueError(f"{t}: selling {shares:g} but only {held:g} held")
    if proceeds is None:
        proceeds = shares * price
    d["cash_available"] = round(d["cash_available"] + proceeds, 2)
    _log_trade(d, "SELL", t, shares, price, proceeds, trade_date)
    remaining = held - shares
    if remaining <= 1e-9:
        d["open_positions"].pop(t, None)
        d["stop_loss_orders"].pop(t, None)
    else:
        cur["shares"] = remaining
    return proceeds


def import_sells(d: dict, sells: list, force: bool = False,
                 allow_duplicates: bool = False) -> list:
    """Apply a batch of sell fills to d ALL-OR-NOTHING. Returns report lines.

    Identical sells already imported (ticker/shares/price/date) are skipped so the same
    download cannot be applied twice. On any error d is untouched and ValueError raised.
    """
    import copy
    work = copy.deepcopy(d)
    log = work.setdefault("fills_log", [])
    report = []
    for s in sells:
        key = f"SELL|{s['ticker']}|{s['shares']:g}|{s['price']:.4f}|{s.get('date', '')}"
        if key in log and not allow_duplicates:
            report.append(f"SKIPPED duplicate: {s['ticker']} {s['shares']:g} @ ${s['price']:,.2f}")
            continue
        basis = (work["open_positions"].get(s["ticker"]) or {}).get("cost_basis")
        proceeds = apply_sell(work, s["ticker"], s["shares"], s["price"], force=force,
                              proceeds=s.get("amount"), trade_date=s.get("date"))
        log.append(key)
        pl = f", P/L ${proceeds - s['shares'] * basis:+,.2f}" if basis else ""
        report.append(f"SOLD {s['ticker']}: {s['shares']:g} @ ${s['price']:,.2f} "
                      f"= ${proceeds:,.2f}{pl}")
    d.clear()
    d.update(work)
    return report


def set_stop(d: dict, t: str, stop: float) -> None:
    """Record a stop for an open position (call after the stop order is placed)."""
    if t not in d["open_positions"]:
        raise ValueError(f"{t} is not an open position.")
    if stop <= 0:
        raise ValueError("stop must be > 0")
    d["open_positions"][t]["stop"] = stop
    d["stop_loss_orders"][t] = stop


_STOP_ALIASES = {
    "ticker": _ALIASES["ticker"],
    "stop": ("stop", "stop price", "stop trigger", "stop trigger price", "trigger price",
             "trigger", "trailing stop", "trailing stop price", "stop loss", "stop_price"),
}


def parse_stops(text: str) -> list:
    """Parse pasted/uploaded stop orders into [{ticker, stop}, ...].

    Needs a header row with a ticker column (Stock/Symbol/Ticker) and a stop column
    (Stop/Stop Price/Trigger Price/Trailing Stop...). Extra columns are ignored.
    """
    import csv
    import re
    lines = [ln for ln in text.replace("\r", "").split("\n") if ln.strip()]
    if len(lines) < 2:
        raise ValueError("Need a header row and at least one stop.")

    def split(ln):
        if "\t" in ln:
            return [c.strip() for c in ln.split("\t")]
        if "," in ln:
            return [c.strip() for c in next(csv.reader([ln]))]
        return ln.split()

    def names_of(ln):
        return [h.strip().lower().lstrip("﻿") for h in split(ln)]

    # Broker exports put title lines above the header and "false" below the rows
    start = next((i for i, ln in enumerate(lines)
                  if set(names_of(ln)) & set(_STOP_ALIASES["ticker"])
                  and set(names_of(ln)) & set(_STOP_ALIASES["stop"] + ("order type",))), 0)
    lines = [ln for ln in lines[start:] if ln.strip().lower() != "false"]
    header = names_of(lines[0])
    col = {}
    for key, names in _STOP_ALIASES.items():
        for i, h in enumerate(header):
            if h in names:
                col[key] = i
                break
    # broker order export: no stop column; the price sits in the Order Type text
    # ("... Stop price: $29.22"). Only OPEN SELL orders are used.
    merrill = "stop" not in col and "order type" in header
    missing = [k for k in ("ticker", "stop") if k not in col and not (k == "stop" and merrill)]
    if missing:
        raise ValueError(f"Header is missing column(s): {', '.join(missing)}. "
                         f"Found: {', '.join(header)}")
    act = header.index("trade action") if "trade action" in header else None
    stat = header.index("status") if "status" in header else None
    stops = []
    for n, ln in enumerate(lines[1:], start=2):
        cells = split(ln)
        try:
            if act is not None and cells[act].strip().upper() != "SELL":
                continue
            if stat is not None and cells[stat].strip().upper() != "OPEN":
                continue
            if merrill:
                m = re.search(r"stop price:\s*\$?([\d,]+\.?\d*)", cells[header.index("order type")], re.I)
                if not m:
                    raise ValueError("no stop price")
                price = _num(m.group(1))
            else:
                price = _num(cells[col["stop"]])
            s = {"ticker": cells[col["ticker"]].upper().strip(), "stop": price}
        except (IndexError, ValueError):
            raise ValueError(f"Row {n} could not be read: {ln!r}")
        if not s["ticker"].isalpha() or s["stop"] <= 0:
            raise ValueError(f"Row {n} has an invalid ticker or stop price: {ln!r}")
        stops.append(s)
    return stops


def import_stops(d: dict, stops: list) -> list:
    """Apply a batch of stops ALL-OR-NOTHING. Returns report lines; raises ValueError."""
    import copy
    work = copy.deepcopy(d)
    report = []
    for s in stops:
        set_stop(work, s["ticker"], s["stop"])
        report.append(f"STOP {s['ticker']}: ${s['stop']:,.2f}")
    d.clear()
    d.update(work)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--show", action="store_true", help="Print cash and holdings")
    g.add_argument("--set", type=float, metavar="AMOUNT", help="Set cash_available directly")
    g.add_argument("--set-value", type=float, metavar="AMOUNT",
                   help="Record total account value (cash + holdings at market) from Merrill")
    g.add_argument("--buy", metavar="TICKER", help="Record a buy fill")
    g.add_argument("--sell", metavar="TICKER", help="Record a sell fill")
    g.add_argument("--import", dest="import_file", type=Path, metavar="FILE",
                   help="Batch-record buy fills from a CSV/TSV file")
    g.add_argument("--import-sells", type=Path, metavar="FILE",
                   help="Batch-record broker sales from a CSV/TSV file")
    g.add_argument("--set-stop", metavar="TICKER",
                   help="Record a stop you have placed (use with --stop)")
    g.add_argument("--import-stops", type=Path, metavar="FILE",
                   help="Batch-record placed stops from a CSV/TSV file (Stock, Stop)")
    ap.add_argument("--shares", type=float, help="Shares filled")
    ap.add_argument("--all", action="store_true", help="With --sell: sell the whole position")
    ap.add_argument("--price", type=float, help="Fill price per share")
    ap.add_argument("--stop", type=float, help="With --buy: trailing stop price")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="Allow negative cash / oversell")
    ap.add_argument("--file", type=Path, default=DEFAULT_FILE)
    a = ap.parse_args()

    d = load(a.file)

    if a.show:
        show(d)
        return 0

    if a.set is not None:
        if a.set < 0 and not a.force:
            print("Refusing negative cash (use --force).")
            return 1
        d["cash_available"] = round(a.set, 2)

    elif a.set_value is not None:
        try:
            print(set_account_value(d, a.set_value))
        except ValueError as e:
            print(e)
            return 1

    elif a.import_file:
        try:
            text = a.import_file.read_text(encoding="utf-8-sig")
            print("\n".join(import_fills(d, parse_fills(text), force=a.force)))
        except (ValueError, OSError) as e:
            print(f"Import failed, nothing recorded: {e}")
            return 1

    elif a.import_sells:
        try:
            text = a.import_sells.read_text(encoding="utf-8-sig")
            print("\n".join(import_sells(d, parse_sells(text), force=a.force)))
        except (ValueError, OSError) as e:
            print(f"Import failed, nothing recorded: {e}")
            return 1

    elif a.import_stops:
        try:
            text = a.import_stops.read_text(encoding="utf-8-sig")
            print("\n".join(import_stops(d, parse_stops(text))))
        except (ValueError, OSError) as e:
            print(f"Import failed, nothing recorded: {e}")
            return 1

    elif a.set_stop:
        if a.stop is None:
            print("--stop PRICE is required with --set-stop.")
            return 1
        try:
            set_stop(d, a.set_stop.upper(), a.stop)
        except ValueError as e:
            print(e)
            return 1

    elif a.buy or a.sell:
        t = (a.buy or a.sell).upper()
        pos = d["open_positions"]
        if a.price is None or a.price <= 0:
            print("--price is required (> 0).")
            return 1

        if a.buy:
            if not a.shares or a.shares <= 0:
                print("--shares is required (> 0) for --buy.")
                return 1
            try:
                apply_buy(d, t, a.shares, a.price, a.stop, a.force)
            except ValueError as e:
                print(f"{e} (use --force to override the cash check).")
                return 1

        else:  # sell
            cur = pos.get(t)
            if not cur:
                print(f"{t} is not an open position.")
                return 1
            held = cur.get("shares") or 0
            qty = held if a.all else a.shares
            if not qty or qty <= 0:
                print("Give --shares N or --all for --sell.")
                return 1
            try:
                apply_sell(d, t, qty, a.price, a.force)
            except ValueError as e:
                print(f"{e} (use --force).")
                return 1

    show(d)
    if a.dry_run:
        print("(dry run - nothing written)")
        return 0
    save(a.file, d)
    print(f"Saved {a.file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
