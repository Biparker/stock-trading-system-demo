"""
Glossary for the dashboard.

Hover tooltips are added automatically: `install(st)` wraps st.metric and
st.dataframe so any label / column header found in GLOSSARY gets a "?" help
icon with its definition. Labels that already pass their own help= are left alone.
`render_glossary(st)` draws the full searchable list (used in the sidebar).
"""

import re

# term -> plain-English definition. Keys are matched case-insensitively.
GLOSSARY = {
    # ── Risk / return statistics ──────────────────────────────────────────────
    "Sharpe Ratio": "Average return divided by how much returns vary (their standard "
                    "deviation, with a 0% risk-free rate). Higher means steadier gains per unit "
                    "of risk. Above ~1 is good, below 0 means losses on average.",
    "Simulated Sharpe Ratio": "Sharpe ratio of the whole portfolio across 1,000 simulated 90-day "
                    "outcomes, annualized. It is a projection from the forecasts, not realized "
                    "performance. The simulation uses the stocks' historical correlations, and "
                    "it can exceed every single stock's Sharpe because diversification cuts risk.",
    "Win Rate": "Share of simulated outcomes that finished with a profit.",
    "Mean Return": "Average 90-day return across all simulated outcomes.",
    "Median": "The middle simulated outcome: half did better, half did worse.",
    "Mean Annual Return": "Average return from the backtest, expressed per year.",
    "Max Drawdown": "Biggest peak-to-trough drop in value during the period, averaged across "
                    "simulations. Shows how bad the dip can get before any recovery.",
    "5th Percentile": "Worst-5% cutoff: only 1 in 20 simulated outcomes did worse than this.",
    "95th Percentile": "Best-5% cutoff: only 1 in 20 simulated outcomes did better than this.",
    "Worst Case (5th %ile)": "Only 1 in 20 simulated outcomes did worse than this.",
    "Best Case (95th %ile)": "Only 1 in 20 simulated outcomes did better than this.",
    "Risk/Reward Ratio": "Size of the best-5% outcome divided by the size of the worst-5% outcome. "
                    "Above 1 means more upside than downside at the tails.",
    "Portfolio Volatility": "Standard deviation of simulated 90-day portfolio returns: how widely "
                    "outcomes are spread. Bigger means a bumpier ride.",
    "P(Loss > 5%)": "Probability that a simulated outcome lost more than 5%.",
    "Confidence": "Overall confidence score (0-100) scored from the simulation results, such as win rate "
                  "and Sharpe. It is not a probability of profit.",
    "Daily Volatility": "Typical day-to-day price swing (standard deviation of daily returns).",
    "Annualized Vol": "Daily volatility scaled to a year (multiplied by the square root of 252 trading days).",
    "Volatility": "How much a price moves around. Higher volatility = bigger swings both ways.",
    "Correlation": "How closely two stocks move together, from -1 (opposite) to +1 (in lockstep). "
                   "Low correlation is what makes diversification work.",
    "Alpha": "Return beyond the benchmark. Positive means you beat it.",
    "Alpha vs sector ETFs": "Your return minus what the same dollars would have earned in each stock's "
                    "sector ETF. Positive means you beat the sector.",
    "Alpha vs SPY": "Your return minus the S&P 500 (SPY) over the same period.",
    "Same $ in sector ETFs": "What the same dollars would have returned if put in each stock's sector ETF instead.",

    # ── Forecast ──────────────────────────────────────────────────────────────
    "MAPE": "Mean Absolute Percentage Error: on average the forecast missed the actual price by "
            "this percent. Lower is better.",
    "Forecast Base Price": "Price the forecast starts from (the latest close).",
    "Mean Forecast": "Average of the forecast prices over the horizon.",
    "Forecast High": "Highest price the forecast reaches over the horizon.",
    "Forecast Δ": "Forecast change from the base price to the end of the horizon, in percent.",
    "90-Day Forecast": "Expected price change over 90 days, per the forecast model.",
    "Forecast Trend": "Direction the forecast model expects the price to move.",
    "Forecast Ret%": "Forecast 90-day return in percent.",
    "90-Day Target": "Forecast price at the end of the 90-day horizon.",
    "Price Target": "Forecast price at the end of the 90-day horizon.",
    "Rank score": "Combined forecast + sentiment score used to decide which candidates to buy first.",

    # ── Backtest / volatility measures ────────────────────────────────────────
    "ATR(14)": "Average True Range over 14 days: the stock's typical daily price range in dollars. "
               "Used to size the trailing stop.",
    "ATR % Price": "ATR as a percent of the share price, so volatility can be compared across stocks.",
    "Parkinson Vol": "Volatility estimated from each day's high-low range. Uses more information "
                     "than close-to-close moves.",
    "Stage 2": "Backtest gate: the stock passes only if its Sharpe, mean return, and chance of a "
               "large loss all meet the thresholds.",

    # ── Stops and orders ──────────────────────────────────────────────────────
    "Trailing Stop": "Sell order that follows the price up but never down. It triggers if the price "
                     "falls the set percent below its high, locking in gains and capping losses.",
    "Stop Loss": "Price at which the position is sold to limit the loss.",
    "Stop %": "How far below the high the trailing stop sits, in percent.",
    "Stop": "Recommended trailing-stop distance for this stock.",
    "Entry Price": "Price at which the position is planned to be bought.",
    "Skip if open below": "If the stock opens below this price the buy is skipped. The forecast "
                          "assumptions no longer hold.",
    "Buy limit (ceiling)": "Highest price you should pay. Above this the buy is skipped.",
    "Shares at ceiling": "Number of shares the budget buys at the buy limit.",
    "Max cost": "Most the buy could cost, at the buy limit.",
    "Cash Remaining": "Cash left after open positions and planned buys.",
    "Cash available": "Cash available for new buys, per recorded fills.",
    "Budget": "Total money allocated to the strategy.",
    "Account value": "Total value of the Merrill account (cash + holdings at market), as you last "
                     "entered it. The app can't read this from Merrill, so it shows the date entered.",
    "Holdings at market": "Account value minus cash: what your open positions are worth now. "
                          "The delta compares it with what you paid.",

    "ATR Stop %": "Trailing-stop distance derived from the stock's ATR, as a percent of price.",
    "Action": "Today's decision for this stock: buy, hold, or monitor. Exits are handled by the trailing stop.",
    "Recommendation": "Model's overall call for this stock based on the simulation and confidence score.",
    "Current Price": "Latest closing price.",
    "Positions to Buy": "Stocks the pipeline recommends buying today.",
    "Positions Held": "Stocks you already own; their trailing stops manage the exit.",
    "Pipeline Mode": "Live = real market data and models; Mock = offline demo data.",
    "Last Run": "Date of the most recent pipeline run.",
    "Data Source": "Where the sentiment inputs come from.",
    "Your trades": "Combined return of the trades you actually recorded.",

    # ── Sentiment ─────────────────────────────────────────────────────────────
    "Sentiment Score": "0-100 score of news/filing tone for the stock. Blends SEC EDGAR filings "
                       "(70%) and Yahoo analyst consensus (30%). Higher is more positive.",
    "Sentiment": "0-100 score of news/filing tone for the stock. Higher is more positive.",
    "Sentiment Mult": "Factor that scales position size by sentiment and filing risk, kept between 0.3 and 1.5.",
    "Position Multiplier": "Factor that scales position size by sentiment and filing risk, kept between 0.3 and 1.5.",
    "Negative wording": "How much risk language the stock's filings contain.",

    # ── Diversification ───────────────────────────────────────────────────────
    "Diversification": "Spreading money across stocks, sectors, and sizes so one bad holding "
                       "can't sink the portfolio.",
    "Sector": "Industry group the company belongs to (e.g. Energy, Healthcare).",
    "Monte Carlo": "Running thousands of random price scenarios from the forecast and volatility "
                   "to see the range of possible outcomes.",
}

GLOSSARY["Missing data"] = (
    "A '—' means the value isn't available. Some tiles can't tell 'missing' from zero and "
    "show 0 or 0.00% when a number is absent, so a zero on its own is not proof of a real zero.")

# What the app does when an input needed for a term is missing. Every entry describes
# behaviour that exists in the code (file/function noted) so it can be re-checked.
_SIM_MISSING = (
    "Volatility not found in the stock's forecast file: assumes 1.5% daily. "
    "Historical correlations can't be fetched: assumes 0.5 between every pair of stocks "
    ". Any holding without a dollar amount: all holdings are weighted "
    "equally. A stock with no forecast is left out, and the portfolio simulation needs at least 2 stocks.")
_SENT_MISSING = (
    "No EDGAR or Yahoo data: a placeholder 'synthetic neutral' signal is used (score 50, neutral, "
    "medium risk, multiplier 1.0, confidence 0) and flagged '⚠️ SYNTHETIC NEUTRAL'. If a refresh "
    "fails, the stale cached report is used. An unrecognized label counts as neutral and an "
    "unrecognized risk level as medium.")
_BT_MISSING = (
    "Stop % or price missing from the backtest: no backtest result is created, so the stock "
    "cannot be bought. If the pass/fail flag is missing it is recomputed from the numbers; a "
    "missing chance-of-loss counts as 100% (a fail).")
_CASH_MISSING = (
    "Cash comes from data/positions.json. If that field is missing or unreadable the pipeline "
    "assumes $2,250.00. The dashboard uses the same $2,250 if the run saved no budget.")

IF_MISSING = {
    "Simulated Sharpe Ratio": _SIM_MISSING, "Win Rate": _SIM_MISSING, "Mean Return": _SIM_MISSING,
    "Median": _SIM_MISSING, "Max Drawdown": _SIM_MISSING, "5th Percentile": _SIM_MISSING,
    "95th Percentile": _SIM_MISSING, "Worst Case (5th %ile)": _SIM_MISSING,
    "Best Case (95th %ile)": _SIM_MISSING, "Risk/Reward Ratio": _SIM_MISSING,
    "Portfolio Volatility": _SIM_MISSING, "P(Loss > 5%)": _SIM_MISSING,
    "Daily Volatility": "Volatility not found in the forecast file: assumes 1.5% daily.",
    "Annualized Vol": "Volatility not found in the forecast file: assumes 1.5% daily.",
    "Correlation": "If price history can't be fetched, 0.5 is used for every pair. Assuming "
                   "0 would overstate diversification.",
    "MAPE": "If the forecast file has no MAPE, model confidence defaults to 0.5.",
    "90-Day Forecast": "A forecast older than 5 days is regenerated; if there is none, the stock is "
                       "skipped in the simulation.",
    "Rank score": "Missing forecast confidence counts as 0 and a missing sentiment score as 50 "
                  ", so a stock with no sentiment still gets 20 points from it.",
    "Sentiment Score": _SENT_MISSING, "Sentiment": _SENT_MISSING,
    "Sentiment Mult": _SENT_MISSING, "Position Multiplier": _SENT_MISSING,
    "Negative wording": "No filing data: shown as medium risk.",
    "Stage 2": _BT_MISSING, "Stop %": _BT_MISSING, "Stop": _BT_MISSING,
    "Trailing Stop": _BT_MISSING, "Stop Loss": _BT_MISSING, "Entry Price": _BT_MISSING,
    "Account value": "Not entered yet: shows '—' and nothing is estimated. No default is used.",
    "Holdings at market": "Needs an entered account value; without one the tile is hidden.",
    "Budget": _CASH_MISSING, "Cash Remaining": _CASH_MISSING, "Cash available": _CASH_MISSING,
    "Sector": "If a stock's sector can't be found it is labelled 'Other'.",
    "Alpha vs sector ETFs": "If a stock's sector ETF can't be determined, SPY is used instead "
                            ".",
    "Same $ in sector ETFs": "If a stock's sector ETF can't be determined, SPY is used instead "
                             ".",
    "Alpha vs SPY": "A sale with no earlier purchase in the trade ledger is skipped, since it "
                    "can't be measured.",
}

_NORMALIZED = {re.sub(r"\s+", " ", k).strip().lower(): v for k, v in GLOSSARY.items()}
_NORMALIZED_MISSING = {re.sub(r"\s+", " ", k).strip().lower(): v for k, v in IF_MISSING.items()}


def _norm(label):
    return re.sub(r"\s+", " ", re.sub(r"[^\w%()\-/Δ>$.\s]", "", label)).strip().lower()


def lookup(label):
    """Tooltip text for a label (definition + what happens if data is missing), or None."""
    if not isinstance(label, str):
        return None
    key = _norm(label)
    text = _NORMALIZED.get(key)
    if text is None:
        return None
    missing = _NORMALIZED_MISSING.get(key)
    return f"{text}\n\n**If data is missing:** {missing}" if missing else text


def install(st):
    """Add glossary tooltips to every st.metric / column.metric / st.dataframe call."""
    from streamlit.delta_generator import DeltaGenerator

    if getattr(DeltaGenerator, "_glossary_installed", False):
        return

    orig_metric = DeltaGenerator.metric

    def metric(self, label, value, *args, **kwargs):
        # positional args beyond value are only delta / delta_color, so help is keyword-only here
        if kwargs.get("help") is None and len(args) < 3:
            tip = lookup(label)
            if tip:
                kwargs["help"] = tip
        return orig_metric(self, label, value, *args, **kwargs)

    orig_dataframe = DeltaGenerator.dataframe

    def dataframe(self, data=None, *args, **kwargs):
        try:
            import pandas as pd
            if isinstance(data, pd.DataFrame) and not args:
                cfg = dict(kwargs.get("column_config") or {})
                for col in data.columns:
                    tip = lookup(str(col))
                    if tip and col not in cfg:
                        cfg[col] = st.column_config.Column(help=tip)
                if cfg:
                    kwargs["column_config"] = cfg
        except Exception:
            pass  # tooltips are cosmetic; never break the table
        return orig_dataframe(self, data, *args, **kwargs)

    DeltaGenerator.metric = metric
    DeltaGenerator.dataframe = dataframe
    # st.metric / st.dataframe were bound to the main DeltaGenerator at import time; rebind
    st.metric = st._main.metric
    st.dataframe = st._main.dataframe
    DeltaGenerator._glossary_installed = True


def render_glossary(st):
    """Full glossary as a searchable expander (for the sidebar)."""
    with st.expander("📖 Glossary"):
        q = st.text_input("Search terms", key="glossary_search", label_visibility="collapsed",
                          placeholder="Search terms…").strip().lower()
        for term in sorted(GLOSSARY, key=str.lower):
            if q and q not in term.lower() and q not in GLOSSARY[term].lower():
                continue
            miss = IF_MISSING.get(term)
            st.markdown(f"**{term}** — {GLOSSARY[term]}"
                        + (f"\n\n*If data is missing:* {miss}" if miss else ""))
