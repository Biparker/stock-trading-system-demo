"""
Streamlit dashboard — Stock Trading System DEMO (sample data)
=============================================================
Run locally:
    streamlit run dashboard/app.py

All data is synthetic (fictional companies and tickers). Regenerate it with:
    python generate_demo_data.py
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

# Ensure stock-trading-system/ is on the path so data_loader / charts import cleanly
sys.path.insert(0, str(Path(__file__).parent))   # dashboard/
sys.path.insert(0, str(Path(__file__).parent.parent))  # stock-trading-system/

import streamlit as st
import pandas as pd

from data_loader import (
    load_pipeline_output,
    load_filing_risks,
    load_forecast_series,
    load_forecast_metadata,
    load_backtest_raw,
    get_action_badge,
)
from charts import (
    forecast_chart,
    sharpe_bar_chart,
    mean_return_bar_chart,
    portfolio_performance_chart,
    risk_reward_chart,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Stock Trading Dashboard (Demo)",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Presentation mode: large fonts so the audience can read from the back ─────
# Streamlit sizes text in rem, so raising the root size scales almost everything.
PRESENTATION_FONT_PX = 16       # default is 16; lower this for normal desktop use
PLOT_FONT_SCALE = 1.0           # multiplier for font sizes inside Plotly charts
PLOT_FONT_MIN = 0               # base chart font (axis ticks, legends)

st.markdown(
    f"<style>html {{ font-size: {PRESENTATION_FONT_PX}px !important; }}"
    "section[data-testid='stSidebar'] { min-width: 24rem !important; }"
    "</style>",
    unsafe_allow_html=True,
)


def _scale_fonts(node):
    """Recursively scale every `size` found inside a *font dict of a Plotly figure dict."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k.endswith("font") and isinstance(v, dict) and isinstance(v.get("size"), (int, float)):
                v["size"] = round(v["size"] * PLOT_FONT_SCALE)
            _scale_fonts(v)
    elif isinstance(node, (list, tuple)):
        for v in node:
            _scale_fonts(v)


def _big_fonts(fig):
    import plotly.graph_objects as _go
    d = fig.to_dict()
    _scale_fonts(d)
    lay = d.setdefault("layout", {})
    base = lay.setdefault("font", {})
    base["size"] = max(round(base.get("size", 0) * PLOT_FONT_SCALE), PLOT_FONT_MIN)
    return _go.Figure(d)


_orig_plotly_chart = getattr(st.plotly_chart, "_orig", st.plotly_chart)  # rerun-safe


def _plotly_chart_big(fig, *args, **kwargs):
    try:
        fig = _big_fonts(fig)
    except Exception:
        pass  # never let styling break a chart
    return _orig_plotly_chart(fig, *args, **kwargs)


_plotly_chart_big._orig = _orig_plotly_chart
st.plotly_chart = _plotly_chart_big

# Clear cache on every run to prevent stale data
import glossary
glossary.install(st)   # hover definitions on metrics and table headers

st.cache_data.clear()

# ── Load pipeline data ────────────────────────────────────────────────────────
data = load_pipeline_output()

import update_cash as _uc

# Same thresholds and factors as the real system (backtest_sim.py / signal_rules.py)
LOSS_TOLERANCE_PCT = 7.5
_LABEL_MULT = {"very_bullish": 1.3, "bullish": 1.15, "neutral": 1.0,
               "bearish": 0.7, "very_bearish": 0.5}
_RISK_MULT = {"low": 1.0, "medium": 1.0, "high": 0.8, "very_high": 0.6}

_SEED_POSITIONS = _uc.DEFAULT_FILE   # data/positions.json: the pristine sample holdings


def _session_positions_file(reset: bool = False) -> Path:
    """Each browser session edits its own temp copy of positions.json, so one
    viewer's Record Fills never shows up for another viewer."""
    f = st.session_state.get("_positions_file")
    if reset or not f or not Path(f).exists():
        folder = Path(tempfile.mkdtemp(prefix="demo_positions_"))
        f = str(folder / "positions.json")
        shutil.copy(_SEED_POSITIONS, f)
        st.session_state["_positions_file"] = f
    return Path(f)


_POS_FILE = _session_positions_file()

# Live cash comes from this session's positions file (updated by Record Fills)
try:
    _live_cash = _uc.load(_POS_FILE)["cash_available"]
except Exception:
    _live_cash = data.get("cash_remaining", 0)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📈 Trading Dashboard")
    st.caption("B. I. Parker Data Science")
    st.divider()

    mode_label = {"mock": "🟡 Mock (offline)", "live": "🟢 Live", "demo": "🧪 Demo (sample data)",
                  "no_data": "🔴 No data yet"}.get(data.get("mode", ""), "⚪ Unknown")
    st.metric("Pipeline Mode", mode_label)
    st.metric("Last Run",      data.get("date", "—"))
    st.metric("Budget",        f"${data.get('budget', 2250):,.0f}")
    st.metric("Cash Remaining",f"${_live_cash:,.2f}")
    st.divider()

    all_tickers = data.get("all_tickers", ["AMGN"])
    selected_ticker = st.selectbox("🔍 Ticker Detail View", all_tickers)
    st.divider()
    glossary.render_glossary(st)
    st.divider()

    # Quick actions list
    st.subheader("Today's Actions")
    for t in data.get("tickers_to_buy", []):
        st.success(f"BUY  {t}")
    for t in data.get("tickers_to_hold", []):
        st.warning(f"HOLD  {t}")
    for t in data.get("tickers_to_monitor", []):
        st.info(f"WATCH  {t}")

    st.divider()
    if st.button("🔄 Refresh Data"):
        st.cache_data.clear()
        st.rerun()
    if st.button("♻️ Reset demo holdings"):
        _session_positions_file(reset=True)
        st.rerun()

    if data.get("mode") == "no_data":
        st.error(
            "No pipeline data found.\n\n"
            "Run this command in your terminal:\n\n"
            "```\npython generate_demo_data.py\n```"
        )

# ── Header ────────────────────────────────────────────────────────────────────
st.title("📊 Stock Trading System Dashboard")
st.caption(
    f"Daily Briefing — {data.get('date', '—')}  •  "
    f"B. I. Parker Data Science and Consulting LLC  •  "
    f"Pipeline: Stage 1 (Screen) → 2 (Forecast) → 3 (Sentiment) → 4 (Backtest) → 5 (Advice)"
)

# ── How it works: pipeline diagram ───────────────────────────────────────────
_PIPE_STEPS = [
    ("1", "Screen",      "Large caps in all 11 sectors; drop sharp 20-day fallers", "#4C78A8", False),
    ("2", "Forecast",    "Prophet 90-day price forecast",                       "#54A24B", False),
    ("3", "Sentiment",   "SEC filing tone + analyst consensus, 0-100",          "#B279A2", True),
    ("4", "Backtest",    "Buy once, trailing stop, 90 days; Sharpe / return / loss gates", "#E8833A", False),
    ("5", "Monte Carlo", "Range of possible outcomes",                          "#7A7A7A", False),
    ("6", "Advice",      "Buy / Hold / Watch; shares by risk and cash",         "#C0392B", True),
]
with st.expander("🧭 How the pipeline works", expanded=True):
    _parts = [
        f'<div style="flex:1;min-width:130px;background:{c};color:#fff;border-radius:10px;'
        f'padding:12px 10px;text-align:center;">'
        f'<div style="font-size:0.9em;opacity:0.9;">STEP {n}</div>'
        f'<div style="font-size:1.25em;font-weight:700;">{name}</div>'
        f'<div style="font-size:0.95em;margin-top:6px;">{desc}</div>'
        + ('<div style="margin-top:8px;font-size:0.85em;background:rgba(255,255,255,0.25);'
           'border-radius:6px;padding:2px 6px;display:inline-block;">AI for text only</div>' if ai else '')
        + '</div>'
        for n, name, desc, c, ai in _PIPE_STEPS
    ]
    _arrow = '<div style="align-self:center;font-size:1.6em;color:#888;">&#9654;</div>'
    st.markdown(
        '<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:stretch;">'
        + _arrow.join(_parts) + '</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "No AI model decides what to buy: every screen, score, backtest and buy rule is "
        "plain, testable code. AI is used only to extract quoted filing risks (step 3) and "
        "to write the plain-English summary (step 6)."
    )

st.info(
    "🧪 **DEMO — sample data.** Companies, tickers, prices, forecasts and results are "
    "fictional and randomly generated. Nothing here is real market data or investment advice."
)

# ── CRITICAL: Broker Account Monitoring Reminder ─────────────────────────────
st.warning(
    "🔔 **CRITICAL: Check Your Broker Account Daily**\n\n"
    "Trailing stop loss orders execute automatically at the broker. "
    "You must check your broker account DAILY to confirm if any positions were closed. "
    "When a stop triggers:\n"
    "1. Position closes automatically\n"
    "2. Cash is freed up\n"
    "3. Select new candidate stocks to maintain 4-7 positions\n"
    "4. Update tickers list and run pipeline when ready\n\n"
    "**Without daily broker monitoring, you may miss exits and fail to redeploy freed capital.**"
)
st.divider()

# ── Row 1: Daily Briefing ─────────────────────────────────────
st.subheader("📋 Daily Briefing")
col_a, col_b, col_d = st.columns(3)
col_a.metric("Positions to Buy",  len(data.get("tickers_to_buy",  [])))
col_b.metric("Positions Held",    len(data.get("tickers_to_hold", [])))
col_d.metric("Cash Remaining",    f"${_live_cash:,.2f}",
             delta=f"of ${data.get('budget', 2250):.0f} budget")

user_prompt = data.get("user_prompt", "")
if user_prompt:
    st.info(f"{user_prompt}")
st.divider()

# ── Event Calendar Alerts ─────────────────────────────────────────────────────
event_alerts = data.get("event_alerts", [])
if event_alerts:
    st.subheader("⚠️ Upcoming Events (next " + str(data.get("event_guard_window", 10)) + " days)")
    for alert in event_alerts:
        ticker   = alert.get("ticker", "")
        etype    = alert.get("event_type", "").replace("_", " ").title()
        edate    = alert.get("event_date", "")
        days     = alert.get("days_until_event", 0)
        sev      = alert.get("severity", "info")
        ctx      = alert.get("position_context", "").title()
        rec      = alert.get("recommendation", "")
        msg      = f"**{ticker}** [{ctx}] — {etype} on {edate} ({days} day{'s' if days != 1 else ''})  \n{rec}"
        if sev == "critical":
            st.error(msg)
        elif sev == "warning":
            st.warning(msg)
        else:
            st.info(msg)
    st.divider()

# ── Row 2: Portfolio Combined Scores ──────────────────────────────────────────
st.subheader("📊 Combined Scores — All Candidates")
combined_scores = data.get("combined_scores", {})
if combined_scores:
    st.plotly_chart(
        portfolio_performance_chart(combined_scores, data.get("actions_by_ticker", {})),
        width='stretch'
    )

    st.caption("The score only **ranks** candidates (who gets cash first). A stock is bought when "
               "its forecast rule says include, its backtest passes, and no real sentiment "
               "veto applies. Sized by risk and limited by cash.")

    _buy_plan = data.get("buy_plan", {}) or {}
    _blockers = data.get("monitor_reasons", {}) or {}

    def _decision_detail(t):
        if t in _buy_plan:
            p = _buy_plan[t]
            return (f"Buy {p['shares']} sh @ ${p['price']:.2f} = ${p['cost']:,.2f}; "
                    f"stop ${p['stop_price']:.2f}")
        return _blockers.get(t, "—")

    # Score table
    score_rows = []
    for t, score in combined_scores.items():
        action = data.get("actions_by_ticker", {}).get(t, "monitor")
        label, _ = get_action_badge(action)
        bt = data.get("backtest", {}).get(t, {})
        fc = data.get("forecast", {}).get(t, {})
        se = data.get("sentiment", {}).get(t, {})
        score_rows.append({
            "Ticker":        t,
            "Sector":        fc.get("sector", "—"),
            "Action":        label,
            "Decision detail": _decision_detail(t),
            "Rank score":    f"{score:.1f}",
            "Forecast Trend":fc.get("forecast_trend", "—"),
            "Forecast Ret%": f"{fc.get('predicted_return_pct', 0):+.1f}%",
            "Sentiment":     f"{se.get('sentiment_score', 0):.0f}/100",
            "Sharpe":        f"{bt.get('sharpe_at_recommended', 0):.3f}",
            "Stop":          bt.get("recommended_stop_label", "—"),
        })
    st.dataframe(pd.DataFrame(score_rows), width='stretch', hide_index=True)
else:
    st.info("Run `python generate_demo_data.py` to generate the sample data.")

st.divider()

# ── Row 3: Ticker Detail Tabs ─────────────────────────────────────────────────
st.subheader(f"🔬 Detail View — {selected_ticker}")

# Load raw data for selected ticker
forecast_series  = load_forecast_series(selected_ticker)
forecast_meta    = load_forecast_metadata(selected_ticker)
backtest_raw     = load_backtest_raw(selected_ticker)
forecast_signal  = data.get("forecast",  {}).get(selected_ticker, {})
sentiment_signal = data.get("sentiment", {}).get(selected_ticker, {})
backtest_signal  = data.get("backtest",  {}).get(selected_ticker, {})
action_str       = data.get("actions_by_ticker", {}).get(selected_ticker, "monitor")

# KPI strip for selected ticker
k1, k2, k3, k4 = st.columns(4)
current_price = forecast_signal.get("current_price") or \
                forecast_meta.get("current_metrics", {}).get("current_price", 0)
target_price  = forecast_signal.get("target_price", 0)
# stop_dollar_amount is the per-share stop DISTANCE (pct x price), not a price level
stop_distance = backtest_signal.get("stop_dollar_amount")
stop_price    = (current_price - stop_distance) if (stop_distance and current_price) else None
sentiment_sc  = sentiment_signal.get("sentiment_score", 0)

k1.metric("Current Price",   f"${current_price:.2f}")
k2.metric("90-Day Target",   f"${target_price:.2f}",
          delta=f"{forecast_signal.get('predicted_return_pct', 0):+.1f}%")
k3.metric("Trailing Stop",
          f"${stop_price:.2f}" if stop_price else "—",
          delta=f"-{backtest_signal.get('recommended_stop_pct', 0):.2f}%" if stop_price else None,
          delta_color="inverse")
k4.metric("Sentiment Score", f"{sentiment_sc:.1f} / 100")

# Action badge
action_label, action_color = get_action_badge(action_str)
badge_map = {"green": st.success, "red": st.error,
             "orange": st.warning, "blue": st.info}
badge_fn = badge_map.get(action_color, st.info)
badge_fn(f"**{selected_ticker} Recommendation: {action_label}**")

# Demo fallback when no model key is set: answer from the stored sections by keyword (no network)
_CANNED_KEYS = {
    "Forecast": ("forecast", "predict", "target", "prophet", "price", "confidence", "error", "mape"),
    "Monte Carlo": ("monte", "simulat", "path", "median", "range", "score", "worst"),
    "Backtest": ("backtest", "stop", "sharpe", "pass", "fail", "trailing"),
    "Sentiment": ("sentiment", "filing tone", "analyst", "tone"),
    "Filing risks": ("risk", "filing", "sec"),
    "Decision": ("buy", "bought", "decision", "action", "why", "monitor"),
    "Your position": ("position", "hold", "shares", "cost"),
}


def _canned_answer(summary: dict, question: str) -> str:
    q = question.lower()
    best = max(summary["sections"], key=lambda t: sum(k in q for k in _CANNED_KEYS.get(t, ())))
    hit = sum(k in q for k in _CANNED_KEYS.get(best, ()))
    if not hit:
        return ("Demo mode (no model key set): I can answer questions about the forecast, Monte Carlo, "
                "backtest, sentiment, filing risks, or the decision for this stock.")
    return f"{summary['sections'][best]}\n\n(Demo mode: answered from the stored summary, no model call.)"


# ── Stock summary (stored per run; never regenerated here) ───────────────────
import summary_store as _ss
_sum = _ss.load(selected_ticker, str(data.get("date") or "undated")[:10])
with st.expander(f"📝 Plain-English summary: {selected_ticker}", expanded=False):
    if not _sum:
        st.info(f"No stored summary for {selected_ticker} in this run. It is created at the end "
                f"of the pipeline, or run: `python summary_agent.py {selected_ticker}`")
    else:
        st.markdown("**Overview (written by AI)**")
        st.write((_sum.get("overview") or _ss.NO_OVERVIEW).replace("$", "\\$"))
        for _title, _txt in _sum["sections"].items():
            st.markdown(f"**{_title}**")
            st.write(_txt.replace("$", "\\$"))
        st.caption(f"Model {_sum['model']} (temperature {_sum['temperature']}), guidance "
                   f"{_sum['guidance_version']}, facts hash {_sum['facts_hash'][:12]}. "
                   "Information only; not financial advice.")
        # Follow-up questions: answered from the stored sections and glossary only
        _hist_key = f"sum_hist_{selected_ticker}"
        _hist = st.session_state.setdefault(_hist_key, [])
        for _q, _a in _hist:
            st.markdown(f"**You:** {_q}")
            st.write(_a.replace("$", "\\$"))
        with st.form(f"sum_q_{selected_ticker}", clear_on_submit=True):
            _question = st.text_input("Ask a follow-up question about this summary")
            _go = st.form_submit_button("Ask")
        if _go and _question.strip():
            try:
                if os.getenv("OPENAI_API_KEY"):
                    import summary_agent as _sa
                    _facts = _sa.facts_of(_sum)
                    _reply = _sa.ask(selected_ticker, _facts, _hist, _question.strip())
                else:
                    _reply = _canned_answer(_sum, _question)
                if not _hist or _hist[-1][0] != _question.strip():   # refusals are not appended
                    _hist.append((_question.strip(), _reply))
                st.rerun()
            except Exception as _e:
                st.error(f"Could not answer: {_e}")

# Display order: Monte Carlo comes before Strategy. tab4 is still the Strategy
# block and tab5 the Monte Carlo block below, so they are unpacked swapped.
tab1, tab2, tab3, tab5, tab4, tab6, tab7, tab8 = st.tabs([
    "📈 Forecast", "📉 Backtest", "📰 Sentiment", "🎲 Monte Carlo", "🎯 Strategy", "💼 Portfolio",
    "🧾 Record Fills", "🏁 vs Benchmark"
])

# ── Tab 1: Forecast ───────────────────────────────────────────────────────────
with tab1:
    st.markdown("#### Prophet 90-Day Price Forecast")
    st.plotly_chart(
        forecast_chart(
            forecast_series,
            selected_ticker,
            stop_price=stop_price,
            entry_price=current_price if current_price else None,
            price_history=forecast_meta.get("price_history"),
            model_metrics=forecast_meta.get("model_metrics"),
            forecast_signal=forecast_signal if forecast_signal else None,
        ),
        width='stretch',
    )
    if forecast_meta:
        cm = forecast_meta.get("current_metrics", {})
        dc = forecast_meta.get("data_characteristics", {})
        fs = forecast_meta.get("forecast_summary", {})
        mm = forecast_meta.get("model_metrics", {})
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Forecast Base Price", f"${cm.get('current_price') or 0:.2f}")
        c2.metric("Mean Forecast", f"${fs.get('mean') or 0:.2f}")
        c3.metric("Forecast High", f"${fs.get('max') or 0:.2f}")
        c4.metric("Forecast Δ",    f"{fs.get('change_pct') or 0:+.2f}%")
        c5.metric("MAPE",          f"{mm.get('mape') or 0:.2f}%")
        trend = dc.get("trend", {})
        st.caption(
            f"**Trend:** {trend.get('direction','—')} "
            f"(R²={trend.get('r_squared',0):.3f})  •  "
            f"**Volatility:** {dc.get('volatility',{}).get('level','—')}  •  "
            f"**Model:** {forecast_meta.get('selected_method','—').upper()}"
        )
    if forecast_signal:
        st.markdown(
            f"**Interpretation:** {forecast_signal.get('reasoning','—')}"
        )

# ── Tab 2: Backtest ───────────────────────────────────────────────────────────
with tab2:
    st.markdown("#### 3-Year ATR Trailing Stop Backtest")

    if backtest_raw:
        # Methodology note
        st.caption(backtest_raw.get("methodology", ""))

        # Stats strip
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("ATR(14)",       f"${backtest_raw.get('atr14', 0):.2f}"
                                    if "atr14" in backtest_raw else "—")
        b2.metric("ATR % Price",   f"{backtest_raw.get('atr_pct_of_price', 0):.2f}%"
                                    if "atr_pct_of_price" in backtest_raw else "—")
        b3.metric("Parkinson Vol", f"{backtest_raw.get('parkinson_sigma_pct', 0):.3f}%"
                                    if "parkinson_sigma_pct" in backtest_raw else "—")
        b4.metric("Stage 2",       "✅ PASS" if backtest_raw.get("stage2_pass") else "❌ FAIL")

        # Results table
        results = backtest_raw.get("results", {})
        recommended = backtest_raw.get("recommended_stop", "")
        if results:
            rows = []
            for label, m in results.items():
                rows.append({
                    "Stop Level":   label + (" ★" if label == recommended else ""),
                    "Sharpe":       f"{m['sharpe']:.3f}",
                    "Mean Ret%":    f"{m['mean_ret_pct']:+.2f}%",
                    "Median Ret%":  f"{m['median_ret_pct']:+.2f}%",
                    f"P(Loss>{LOSS_TOLERANCE_PCT:g}%)": f"{m['p_loss_tol']:.2f}%" if 'p_loss_tol' in m else "—",
                    "P(Profit)":    f"{m['p_profit']:.1f}%",
                    "P(Profit>5%)": f"{m['p_profit_gt5']:.1f}%" if 'p_profit_gt5' in m else "—",
                    "P(Stopped)":   f"{m['avg_stops_yr'] * 100:.1f}%" if backtest_raw.get("accounting_version", 0) >= 4 else "—",
                })
            df = pd.DataFrame(rows)
            st.dataframe(df, width='stretch', hide_index=True)

        col_l, col_r = st.columns(2)
        with col_l:
            st.plotly_chart(
                sharpe_bar_chart(backtest_raw, selected_ticker),
                width='stretch',
            )
        with col_r:
            st.plotly_chart(
                mean_return_bar_chart(backtest_raw, selected_ticker),
                width='stretch',
            )
    else:
        st.info(f"No backtest data found for {selected_ticker}. "
                f"Run: `python generate_demo_data.py`")

    if backtest_signal:
        st.markdown(
            f"**Sizing Advice:** {backtest_signal.get('position_size_advice','—')}"
        )

# ── Tab 3: Sentiment ──────────────────────────────────────────────────────────
with tab3:
    st.markdown("#### Sentiment Analysis — EDGAR Financial Filings")

    # Portfolio-wide sentiment comparison
    st.markdown("**Portfolio Sentiment Scores**")
    sentiment_data = data.get("sentiment", {})
    all_tickers = data.get("all_tickers", [])

    # Build sentiment table for all tickers
    sentiment_rows = []
    for ticker in all_tickers:
        sent = sentiment_data.get(ticker, {})
        if sent:
            sentiment_rows.append({
                "Ticker": ticker,
                "Score": f"{sent.get('sentiment_score', 0):.1f}",
                "Label": sent.get("sentiment_label", "—").capitalize(),
                "Confidence": f"{sent.get('confidence', 0):.2%}",
                "Negative wording": sent.get("risk_level", "—").upper(),
                "Filing risks": "; ".join(
                    r["topic"] for r in ((load_filing_risks(ticker) or {}).get("risks") or [])[:2]
                ) or "—",
            })

    if sentiment_rows:
        sentiment_df = pd.DataFrame(sentiment_rows)
        st.dataframe(sentiment_df, width='stretch', hide_index=True)
        st.caption(
            "Negative wording = how heavily the latest SEC filing text uses negative and "
            "uncertain words. It sizes positions (High cuts shares by 20%) but is not a risk "
            "rating for the company. For actual risks, see the Filing risks column and the "
            "quoted filing risks below."
        )
    else:
        st.warning("No sentiment data available")

    # Selected ticker details
    st.markdown("---")
    st.markdown(f"**Detailed Analysis: {selected_ticker}**")

    if sentiment_signal:
        # Metrics
        s1, s3, s4 = st.columns(3)
        s1.metric("Sentiment Score",    f"{sentiment_signal.get('sentiment_score',0):.1f}/100")
        s3.metric("Negative wording",   sentiment_signal.get("risk_level","—").upper())
        s4.metric("Position Multiplier",f"{sentiment_signal.get('position_multiplier',1.0):.2f}×")

        # Progress bar
        score = sentiment_signal.get("sentiment_score", 50)
        label = sentiment_signal.get("sentiment_label", "neutral")

        # Color code based on score
        if score >= 65:
            st.success(f"✅ Bullish Sentiment: {score:.1f}/100 — {label.upper().replace('_',' ')}")
        elif score >= 55:
            st.info(f"ℹ️ Slightly Bullish: {score:.1f}/100 — {label.upper().replace('_',' ')}")
        elif score >= 45:
            st.warning(f"⚠️ Neutral: {score:.1f}/100 — {label.upper().replace('_',' ')}")
        else:
            st.error(f"❌ Bearish Sentiment: {score:.1f}/100 — {label.upper().replace('_',' ')}")

        # Key risks
        key_risks = sentiment_signal.get("key_risks", [])
        if key_risks:
            st.markdown("**Most frequent negative wordage:**")
            for risk in key_risks:
                st.markdown(f"- {risk}")

        # Confidence and recommendation
        confidence = sentiment_signal.get("confidence", 0)
        rec = sentiment_signal.get('recommendation','—').upper()

        st.markdown("**Analysis Metadata**")
        col1, col2, col3 = st.columns(3)
        col1.metric("Confidence", f"{confidence:.1%}")
        col2.metric("Data Source", "EDGAR filings + Yahoo analyst consensus")
        col3.metric("Recommendation", rec)

        st.caption(f"Method: finance word list on SEC filings (70%) + analyst consensus (30%)  •  "
                   f"Updated: {data.get('date', '—')}")
    else:
        st.info(f"Limited sentiment data for {selected_ticker}. "
                f"EDGAR filings analysis in progress...")

    # SEC filing risks: the filing's own words under a short topic label
    st.markdown("---")
    st.markdown(f"**Risks from the latest SEC filing: {selected_ticker}**")
    _fr = load_filing_risks(selected_ticker)
    if not _fr:
        st.info("Not read yet. Run the pipeline, or: "
                f"`python filing_risks.py {selected_ticker}`")
    else:
        _f = _fr.get("filing")
        if _f:
            st.caption(f"[{_f['form']} filed {_f['filing_date']}]({_f['url']})")
        if not _fr["risks"]:
            st.info("No risk passed the checks for this filing. That does not mean there are none.")
        for _r in _fr["risks"]:
            # escape $ so dollar amounts are not rendered as math
            st.markdown(f"**{_r['topic']}**".replace("$", "\\$"))
            st.markdown(f"> {_r['quote']}".replace("$", "\\$"))
        st.caption("Quotes are verbatim (spacing aside). Topics are chosen by an AI model and "
                   "the list may miss important risks. Information only - not used for buy decisions.")

# ── Tab 4: Strategy ───────────────────────────────────────────────────────────
with tab4:
    st.markdown("#### Trading Strategy Advice")

    # Combined score
    cs = data.get("combined_scores", {}).get(selected_ticker)
    _bp = (data.get("buy_plan", {}) or {}).get(selected_ticker)
    _why = (data.get("monitor_reasons", {}) or {}).get(selected_ticker)
    if _bp:
        st.success(f"**BUY** — {_bp['shares']} shares @ ${_bp['price']:.2f} "
                   f"(${_bp['cost']:,.2f}), stop ${_bp['stop_price']:.2f}. "
                   f"Forecast include + backtest pass + no sentiment veto + reward/risk pass.")
        if _bp.get("stop_distance") and _bp.get("target_price"):
            from datetime import date as _date
            from drift_check import buy_band, stop_check

            st.markdown("##### Drift check — use this advice when the price has moved")
            _k = selected_ticker
            d1, d2 = st.columns(2)
            _allow = d1.slider("Drift allowance (% of the stop distance, each side)",
                               0, 60, 25, key=f"allow_{_k}",
                               help="A volatile stock has a wide stop, so it tolerates more "
                                    "drift in dollars than a calm one.")
            _minrr = d2.number_input("Minimum reward/risk", 0.5, 5.0, 1.25, 0.05, key=f"rr_{_k}")
            try:
                _band = buy_band(_bp["price"], _bp["stop_distance"], _bp["target_price"],
                                 _bp.get("max_cost", _bp["cost"]), buy_date=_date.today(),
                                 allowance_frac=_allow / 100.0, min_rr=_minrr)
            except ValueError as _e:
                _band = None
                st.error(f"Cannot compute the band: {_e}")
            if _band:
                st.markdown("**Order 1 — BUY** (place a *limit* order at the ceiling)")
                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Skip if open below", f"${_band.floor:,.2f}")
                b2.metric("Buy limit (ceiling)", f"${_band.buy_limit:,.2f}")
                b3.metric("Shares at ceiling", _band.shares)
                b4.metric("Max cost", f"${_band.max_cost:,.2f}")
                if not _band.valid:
                    st.error("This buy fails the rules at today's numbers; do not place it.")
                for _n in _band.notes:
                    st.warning(_n)
                _live = st.number_input("Current price (optional, to test the band)",
                                        0.0, step=0.01, key=f"live_{_k}")
                if _live > 0 and _band.valid:
                    if _live < _band.floor:
                        st.error(f"${_live:,.2f} is below the floor: SKIP and re-run the pipeline. "
                                 f"A large drop can mean the situation has changed.")
                    elif _live > _band.ceiling:
                        st.error(f"${_live:,.2f} is above the ceiling: SKIP. Reward/risk or "
                                 f"drift is out of range, and you would be chasing the price.")
                    else:
                        st.success(f"${_live:,.2f} is inside the band: GO. "
                                   f"Buy limit ${_band.buy_limit:,.2f}.")

                st.markdown("**Order 2 — protective SELL TRAILING STOP**")
                st.error(
                    "⚠️ **Confirm with the broker that the purchase is FINALIZED (settled) "
                    "before placing the trailing stop order.** Placing it earlier risks a "
                    "Free Ride Violation. The date below is only an estimate "
                    "(weekdays, holidays ignored).")
                from drift_check import next_business_day as _nbd
                st.caption(f"If bought today ({_date.today():%a %m/%d}), the earliest likely "
                           f"stop date is {_nbd(_date.today()):%a %m/%d} "
                           f"(~{_band.unprotected_days} day(s) unprotected).")
                s1, s2 = st.columns(2)
                _fill = s1.number_input("Actual fill price", 0.0, step=0.01, key=f"fill_{_k}")
                _cur = s2.number_input("Price now (after settlement)", 0.0, step=0.01,
                                       key=f"now_{_k}")
                if _fill > 0 and _cur > 0:
                    _sc = stop_check(_fill, _cur, _bp["stop_distance"])
                    {"PLACE": st.success, "PLACE_WARN": st.warning,
                     "STOP_BREACHED": st.error}[_sc.verdict](f"**{_sc.verdict}** — {_sc.message}")
                else:
                    st.caption(f"Enter the fill and current price to get the stop. "
                               f"{_band.stop_after_fill}")
    elif _why:
        st.warning(f"**NOT BOUGHT** — {_why}")
    if cs:
        _fc_conf = forecast_signal.get("model_confidence")
        _ss = sentiment_signal.get("sentiment_score")
        _parts = ""
        if _fc_conf is not None and _ss is not None:
            _parts = (f" For {selected_ticker}: ({_fc_conf:.2f} × 0.60 + {_ss:.0f}/100 × 0.40) "
                      f"× 100 = {cs:.1f}.")
        st.info(
            f"**Ranking score {cs:.1f} / 100.** It decides which candidates get the cash first "
            f"when there is not enough for all of them. It is not a buy threshold: a stock is "
            f"bought only if it passes the forecast, backtest, sentiment and reward/risk "
            f"checks.\n\n"
            f"**Formula:** forecast model confidence × 60% + sentiment score × 40%.{_parts}\n\n"
            "- **Forecast model confidence (60%)** measures how closely the Prophet model "
            "fit past prices (0.85 if the typical error is under 1%, 0.60 if under 3%, "
            "else 0.40). It is not the predicted return, so a larger forecast gain does "
            "not raise the score.\n"
            "- **Sentiment score (40%)** is the 0–100 score: SEC filing tone (70%) blended "
            "with Yahoo analyst consensus (30%) when analysts cover the stock.\n\n"
            "The *Sentiment Mult* above is **not** this weight. The sentiment weight in the "
            "ranking is always 40%. The multiplier is a separate sizing hint."
        )

    # Strategy grid
    sg1, sg2, sg3, sg4 = st.columns(4)
    sg1.metric("Action",        action_label)
    sg2.metric("Entry Price",   f"${current_price:.2f}" if current_price else "—")
    sg3.metric("Price Target",  f"${target_price:.2f}"  if target_price  else "—")
    sg4.metric("Stop Loss",     f"${stop_price:.2f}"    if stop_price    else "—")

    sg5, sg6, sg7, sg8 = st.columns(4)
    sg5.metric("Stop %",
               f"{backtest_signal.get('recommended_stop_pct',0):.2f}%"
               if backtest_signal else "—")
    sg6.metric("Sharpe Ratio",
               f"{backtest_signal.get('sharpe_at_recommended',0):.3f}"
               if backtest_signal else "—")
    sg7.metric("Mean Annual Return",
               f"{backtest_signal.get('mean_annual_return_pct',0):+.2f}%"
               if backtest_signal else "—")
    sg8.metric("Sentiment Mult",
               f"{sentiment_signal.get('position_multiplier',1.0):.2f}×"
               if sentiment_signal else "—",
               help="Sentiment label factor × risk factor, kept between 0.3 and 1.5. "
                    "See the explanation below the grid.")

    # Why the sentiment multiplier differs from stock to stock
    if sentiment_signal:
        _lab = sentiment_signal.get("sentiment_label", "neutral")
        _rsk = sentiment_signal.get("risk_level", "medium")
        _lm, _rm = _LABEL_MULT.get(_lab, 1.0), _RISK_MULT.get(_rsk, 1.0)
        _raw = _lm * _rm
        _final = sentiment_signal.get("position_multiplier", _raw)
        _clamp = ("" if 0.3 <= _raw <= 1.5
                  else f" (limited to the 0.3–1.5 range, so {_raw:.2f} becomes {_final:.2f})")
        st.info(
            f"**Why {selected_ticker}'s sentiment multiplier is {_final:.2f}×:** "
            f"its sentiment label is **{_lab.replace('_', ' ')}** (factor {_lm:.2f}) and its "
            f"negative-wording level is **{_rsk.replace('_', ' ')}** (factor {_rm:.2f}). "
            f"{_lm:.2f} × {_rm:.2f} = {_raw:.2f}{_clamp}.\n\n"
            "The multiplier changes from stock to stock because each stock gets its own "
            "sentiment label from its SEC filings blended with Yahoo analyst consensus, "
            "and its risk level from the risk language in those filings. "
            "Factors: very bullish 1.30, bullish 1.15, neutral 1.00, bearish 0.70, "
            "very bearish 0.50; risk low or medium 1.0, high 0.8, very high 0.6.\n\n"
            "**It is informational right now.** The number of shares to buy is set by the "
            "backtest's max position size, not by this multiplier. Read it as a "
            "sentiment-based hint for how large a position you might be comfortable with, "
            "where 1.0× is a normal position."
        )

    # Risk/reward chart
    if current_price and stop_price and target_price:
        st.plotly_chart(
            risk_reward_chart(current_price, stop_price, target_price,
                              selected_ticker),
            width='stretch',
        )

    # Broker caution note
    st.warning(
        "⚠️ **Broker Order Reminder:** After purchasing, wait at least one "
        "full trading day (next business day) before placing the trailing stop "
        "sell order. Same-day stop orders risk a Free Ride Violation."
    )

# ── Tab 5: Monte Carlo Risk Simulation ────────────────────────────────────────
with tab5:
    st.markdown("#### Monte Carlo Risk Simulation (1,000 GBM Paths)")

    mc_data = data.get("monte_carlo", {}).get(selected_ticker)
    if mc_data and mc_data.get("forecast"):
        # Forecast & Volatility
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric(
            "90-Day Forecast",
            f"{mc_data['forecast']['expected_change_pct']:+.2f}%"
        )
        mc2.metric(
            "Daily Volatility",
            f"{mc_data['volatility']['daily_sigma_pct'] * 100:.2f}%"
        )
        mc3.metric(
            "Annualized Vol",
            f"{mc_data['volatility']['annualized_sigma_pct'] * 100:.2f}%"
        )
        mc4.metric(
            "ATR Stop %",
            f"{mc_data['strategy']['atr_stop_pct']:.2f}%"
        )

        # Results
        st.markdown("**Strategy Results**")
        res = mc_data.get("results", {})

        mcr1, mcr2, mcr3, mcr4 = st.columns(4)
        mcr1.metric("Win Rate", f"{res.get('win_rate_pct', 0):.1f}%")
        mcr2.metric("Mean Return", f"{res.get('mean_return_pct', 0):+.2f}%")
        mcr3.metric("Sharpe Ratio", f"{res.get('sharpe_ratio', 0):.3f}")
        mcr4.metric("Max Drawdown", f"{res.get('max_drawdown_pct', 0):.2f}%")

        # Risk metrics
        mcr5, mcr6, mcr7, mcr8 = st.columns(4)
        mcr5.metric("Confidence", f"{mc_data.get('confidence_score', 0)}/100")
        mcr6.metric("Recommendation", mc_data.get('recommendation', 'NEUTRAL').upper())
        mcr7.metric("P(Loss > 5%)", f"{res.get('prob_loss_gt_5pct', 0):.1f}%")
        mcr8.metric("5th Percentile", f"{res.get('percentile_5_pct', 0):+.2f}%")

        # Probability distribution
        st.markdown("**Return Distribution**")
        mc_chart_cols = st.columns(2)

        with mc_chart_cols[0]:
            # Return distribution
            if "percentile_" in str(res.keys()):
                dist_data = {
                    "Percentile": ["5th", "25th", "50th (Median)", "75th", "95th"],
                    "Return %": [
                        res.get('percentile_5_pct', 0),
                        res.get('percentile_25_pct', 0),
                        res.get('median_return_pct', 0),
                        res.get('percentile_75_pct', 0),
                        res.get('percentile_95_pct', 0),
                    ]
                }
                import plotly.graph_objects as go
                fig = go.Figure(data=[
                    go.Bar(x=dist_data["Percentile"], y=dist_data["Return %"],
                           marker_color=['red' if x < 0 else 'green' for x in dist_data["Return %"]])
                ])
                fig.update_layout(
                    title=f"{selected_ticker} — Return Distribution",
                    xaxis_title="Probability Percentile",
                    yaxis_title="Expected Return %",
                    height=400,
                    template="plotly_dark"
                )
                st.plotly_chart(fig, width='stretch')

        with mc_chart_cols[1]:
            # Confidence gauge
            import plotly.graph_objects as go
            confidence = mc_data.get('confidence_score', 0)
            fig = go.Figure(data=[go.Indicator(
                mode="gauge+number+delta",
                value=confidence,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Confidence Score"},
                delta={'reference': 50},
                gauge={'axis': {'range': [0, 100]},
                       'bar': {'color': 'darkblue'},
                       'steps': [
                           {'range': [0, 30], 'color': '#ffcccc'},
                           {'range': [30, 70], 'color': '#ffffcc'},
                           {'range': [70, 100], 'color': '#ccffcc'}
                       ],
                       'threshold': {'line': {'color': 'red', 'width': 4},
                                   'thickness': 0.75,
                                   'value': 50}}
            )])
            fig.update_layout(height=400, template="plotly_dark")
            st.plotly_chart(fig, width='stretch')

        # Summary
        st.markdown("**Summary**")
        st.info(
            f"Based on {mc_data.get('forecast', {}).get('expected_change_pct', 0):+.1f}% expected return "
            f"over 90 days and {mc_data['volatility']['daily_sigma_pct'] * 100:.2f}% daily volatility, "
            f"the ATR {mc_data['strategy']['atr_stop_pct']:.1f}% stop loss strategy has a "
            f"{res.get('win_rate_pct', 0):.1f}% win rate with {res.get('max_drawdown_pct', 0):.1f}% "
            f"maximum drawdown risk."
        )
    else:
        st.warning(f"No Monte Carlo data available for {selected_ticker}. "
                   f"Run: `python generate_demo_data.py`")

# ── Tab 6: Portfolio Analysis ─────────────────────────────────────────────────
with tab6:
    st.markdown("#### Portfolio-Level Risk Analysis")

    portfolio_data = data.get("portfolio_analysis", {})

    if not portfolio_data:
        st.warning("No portfolio analysis data. Portfolio analysis runs only with 2-7 tickers.")
    else:
        # Portfolio MC
        pmc = portfolio_data.get("monte_carlo", {})
        if pmc:
            st.markdown("**Portfolio Monte Carlo (1,000 Correlated Paths)**")

            portfolio_size = pmc.get("portfolio_size", 0)
            tickers_in_portfolio = pmc.get("tickers", [])
            weights = pmc.get("weights", {})

            # Show portfolio composition
            comp_cols = st.columns(max(portfolio_size, len(tickers_in_portfolio), 1))
            for i, ticker in enumerate(tickers_in_portfolio):
                with comp_cols[i]:
                    st.metric(
                        ticker,
                        f"{weights.get(ticker, 0) * 100:.0f}%",
                        "of portfolio"
                    )

            # Portfolio results
            st.markdown("**Results**")
            pres = pmc.get("results", {})

            por1, por2, por3, por4 = st.columns(4)
            por1.metric("Mean Return", f"{pres.get('mean_return_pct', 0):+.1f}%")
            por2.metric("Win Rate", f"{pres.get('win_rate_pct', 0):.1f}%")
            por3.metric("Simulated Sharpe Ratio", f"{pres.get('sharpe_ratio', 0):.3f}")
            por4.metric("Max Drawdown", f"{pres.get('max_drawdown_pct', 0):.1f}%")

            por5, por6, por7, por8 = st.columns(4)
            por5.metric("5th Percentile", f"{pres.get('percentile_5_pct', 0):+.1f}%", "worst 5%")
            por6.metric("Median", f"{pres.get('median_return_pct', 0):+.1f}%")
            por7.metric("95th Percentile", f"{pres.get('percentile_95_pct', 0):+.1f}%", "best 5%")
            por8.metric("Confidence", f"{pmc.get('confidence_score', 0)}/100")

            # Recommendation
            rec = pmc.get("recommendation", "HOLD")
            if "CAUTION" in rec:
                st.error(f"⚠️ {rec}")
            elif "STRONG" in rec:
                st.success(f"✅ {rec}")
            else:
                st.info(f"ℹ️ {rec}")

        # Diversification
        div = portfolio_data.get("diversification", {})
        if div:
            st.markdown("---")
            st.markdown("**Diversification Analysis**")

            rating = div.get("overall_rating", "UNKNOWN")
            if rating == "WELL_DIVERSIFIED":
                st.success(f"✅ Rating: {rating}")
            elif rating == "ACCEPTABLE":
                st.warning(f"⚠️ Rating: {rating}")
            else:
                st.error(f"❌ Rating: {rating}")

            # Sector breakdown
            sector_div = div.get("sector_diversity", {})
            sectors = sector_div.get("sectors", {})

            if sectors:
                st.markdown("**Sector Breakdown**")
                sector_cols = st.columns(len(sectors))
                # portfolio_size is only set when portfolio Monte Carlo exists; fall back
                # to the sector counts so this section never depends on it.
                _sector_total = sum(sectors.values()) or 0
                for i, (sector, count) in enumerate(sectors.items()):
                    with sector_cols[i]:
                        pct = (count / _sector_total) * 100 if _sector_total > 0 else 0
                        st.metric(sector, f"{count} ({pct:.0f}%)")

            # Issues
            issues = div.get("all_issues", [])
            if issues:
                st.markdown("**⚠️ Rebalancing Issues**")
                for issue in issues:
                    st.warning(issue)
            else:
                st.success("No rebalancing issues — portfolio is well-balanced")

            # Recommendation
            rec = div.get("recommendation", "")
            st.info(rec)

        # Portfolio MC Charts
        if pmc and pmc.get('results'):
            st.markdown("---")
            st.markdown("**Portfolio Return Distribution**")

            pres = pmc.get('results', {})

            # Create return distribution chart
            import plotly.graph_objects as go

            dist_cols = st.columns(2)

            with dist_cols[0]:
                # Return percentile chart
                percentiles = ["5th", "25th", "Median", "75th", "95th"]
                returns = [
                    pres.get('percentile_5_pct', 0),
                    pres.get('percentile_25_pct', 0),
                    pres.get('median_return_pct', 0),
                    pres.get('percentile_75_pct', 0),
                    pres.get('percentile_95_pct', 0),
                ]

                fig = go.Figure(data=[
                    go.Bar(
                        x=percentiles,
                        y=returns,
                        marker_color=[
                            '#ef4444' if r < 0 else '#22c55e'
                            for r in returns
                        ],
                        text=[f"{r:+.1f}%" for r in returns],
                        textposition='outside',
                        textfont=dict(size=18),
                    )
                ])
                fig.update_layout(
                    title=dict(text="Portfolio Return Distribution (90-day forecast)", font=dict(size=22)),
                    font=dict(size=16),
                    xaxis_title="Probability Percentile",
                    yaxis_title="Expected Return %",
                    height=400,
                    template="plotly_dark",
                    showlegend=False,
                )
                fig.add_hline(y=0, line_dash="dash", line_color="gray", annotation_text="Breakeven")
                st.plotly_chart(fig, width='stretch')

            with dist_cols[1]:
                # Portfolio confidence gauge
                confidence = pmc.get('confidence_score', 0)
                rec_text = pmc.get('recommendation', 'HOLD')

                fig = go.Figure(data=[go.Indicator(
                    mode="gauge+number+delta",
                    value=confidence,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Portfolio Confidence", 'font': {'size': 26}},
                    number={'font': {'size': 64}},
                    delta={'reference': 50, 'suffix': " vs Neutral", 'font': {'size': 24}},
                    gauge={
                        'axis': {'range': [0, 100], 'tickfont': {'size': 18}},
                        'bar': {'color': 'darkblue'},
                        'steps': [
                            {'range': [0, 30], 'color': '#ffcccc'},
                            {'range': [30, 70], 'color': '#ffffcc'},
                            {'range': [70, 100], 'color': '#ccffcc'}
                        ],
                        'threshold': {
                            'line': {'color': 'red', 'width': 4},
                            'thickness': 0.75,
                            'value': 50
                        }
                    }
                )])
                fig.update_layout(
                    height=400,
                    template="plotly_dark",
                    annotations=[
                        dict(
                            text=rec_text,
                            x=0.5,
                            y=-0.15,
                            xref='paper',
                            yref='paper',
                            showarrow=False,
                            font=dict(size=20, color='#1f2937')
                        )
                    ]
                )
                st.plotly_chart(fig, width='stretch')

            # Risk metrics comparison
            st.markdown("**Risk Metrics Summary**")
            risk_cols = st.columns(4)

            with risk_cols[0]:
                st.metric(
                    "Portfolio Volatility",
                    f"{pres.get('std_return_pct', 0):.2f}%",
                    "90-day std dev"
                )

            with risk_cols[1]:
                st.metric(
                    "Best Case (95th %ile)",
                    f"{pres.get('percentile_95_pct', 0):+.1f}%",
                    "top 5% outcome"
                )

            with risk_cols[2]:
                st.metric(
                    "Worst Case (5th %ile)",
                    f"{pres.get('percentile_5_pct', 0):+.1f}%",
                    "worst 5% outcome"
                )

            with risk_cols[3]:
                st.metric(
                    "Risk/Reward Ratio",
                    f"{abs(pres.get('percentile_95_pct', 0) / pres.get('percentile_5_pct', 1)) if pres.get('percentile_5_pct', 1) != 0 else 0:.2f}x",
                    "upside/downside"
                )

            # Summary interpretation
            st.markdown("**Portfolio Summary**")
            mean_ret = pres.get('mean_return_pct', 0)
            win_rate = pres.get('win_rate_pct', 0)
            sharpe = pres.get('sharpe_ratio', 0)
            max_dd = abs(pres.get('max_drawdown_pct', 0))

            if mean_ret > 10:
                summary_color = "success"
                summary_icon = "✅"
            elif mean_ret > 0:
                summary_color = "info"
                summary_icon = "ℹ️"
            else:
                summary_color = "error"
                summary_icon = "⚠️"

            summary_text = (
                f"{summary_icon} **Portfolio Monte Carlo Analysis** ({pmc.get('n_simulations', 0)} simulations):\n\n"
                f"Based on your {pmc.get('portfolio_size', 0)}-stock portfolio with dollar-value weighting, "
                f"the 90-day outlook shows a **{mean_ret:+.1f}% mean return** with a **{win_rate:.1f}% win rate**. "
                f"The simulated Sharpe ratio of {sharpe:.3f} indicates {'strong' if sharpe > 0.5 else 'weak'} risk-adjusted returns. "
                f"Maximum portfolio drawdown risk is **{max_dd:.1f}%**, which occurs in {pres.get('portfolio_stop_hits_pct', 0):.0f}% of simulations. "
                f"Overall portfolio confidence is **{confidence}/100** ({rec_text})."
            )

            getattr(st, summary_color)(summary_text)

# ── Tab 7: Record Fills (broker confirmations -> positions.json) ──────────────
with tab7:
    st.markdown("#### Record broker fills")
    st.caption("Enter what the broker actually filled. Nothing is recorded from the "
               "recommendations themselves. Holdings and cash change only here. "
               "(Demo: changes last only for your browser session. Use "
               "**Reset demo holdings** in the sidebar to start over.)")

    _pos_file = _POS_FILE
    _state = _uc.load(_pos_file)
    if st.session_state.get("fills_msg"):
        st.success(st.session_state.pop("fills_msg"))

    # ---- open positions -----------------------------------------------------
    st.markdown("**Open positions**")
    _held = _state["open_positions"]
    _cost_total = sum((p.get("shares") or 0) * (p.get("cost_basis") or 0) for p in _held.values())
    _av, _av_date = _state.get("account_value"), _state.get("account_value_date")
    bal1, bal2, bal3 = st.columns(3)
    bal1.metric("Cash available", f"${_state['cash_available']:,.2f}")
    bal2.metric("Account value", f"${_av:,.2f}" if _av is not None else "—",
                f"as of {_av_date}" if _av is not None else "not entered yet",
                delta_color="off",
                help="Total value from Merrill (cash + holdings at market). Enter it below; "
                     "the app only tracks holdings at cost.")
    if _av is not None:
        _implied = _av - _state["cash_available"]
        bal3.metric("Holdings at market", f"${_implied:,.2f}",
                    f"{_implied - _cost_total:+,.2f} vs cost ${_cost_total:,.2f}",
                    help="Account value minus cash. Compared with what you paid for the open positions.")
        if _av_date and (pd.Timestamp.today().normalize() - pd.Timestamp(_av_date)).days > 7:
            st.warning(f"Account value was entered on {_av_date}. Update it so these figures stay accurate.")
    with st.expander("Update balances from Merrill"):
        st.caption("Enter the cash and total account value shown at Merrill. Saving replaces the "
                   "stored figures; it does not record any trades.")
        _bc1, _bc2 = st.columns(2)
        _new_cash = _bc1.number_input("Cash ($)", min_value=0.0, step=1.0, format="%.2f",
                                      value=float(_state["cash_available"]), key="bal_cash")
        _new_av = _bc2.number_input("Total account value ($)", min_value=0.0, step=1.0, format="%.2f",
                                    value=float(_av if _av is not None else 0.0), key="bal_value")
        if st.button("Save balances", key="bal_save"):
            if _new_av and _new_av < _new_cash:
                st.error("Account value can't be less than cash. Check the two figures.")
            else:
                _state["cash_available"] = round(_new_cash, 2)
                if _new_av:
                    _uc.set_account_value(_state, _new_av)
                _uc.save(_pos_file, _state)
                st.session_state["fills_msg"] = "Balances saved."
                st.rerun()
    if _held:
        st.dataframe(pd.DataFrame([{
            "Stock": t, "Shares": p.get("shares"), "Cost basis": p.get("cost_basis"),
            "Cost": round((p.get("shares") or 0) * (p.get("cost_basis") or 0), 2),
            "Stop": p["stop"] if p.get("stop") is not None else "NOT PLACED",
            "Bought": p.get("added_date"),
        } for t, p in _held.items()]), hide_index=True, width='stretch')
        _nostop = [t for t, p in _held.items() if p.get("stop") is None]
        if _nostop:
            st.warning(f"No stop recorded yet for: {', '.join(_nostop)}. These positions are "
                       f"unprotected until the trailing stop is placed.")
    else:
        st.info("No open positions recorded.")

    # ---- record buy fills -----------------------------------------------------
    st.markdown("**1. Record purchases (Order 1 fills)**")
    _planned = [t for t in (data.get("buy_plan") or {}) if t not in _held]
    _template = "Stock\tShares\tPrice\n" + "".join(
        f"{t}\t{data['buy_plan'][t]['shares']}\t\n" for t in _planned)
    _up = st.file_uploader("Upload the broker download (CSV or TSV)", type=["csv", "tsv", "txt"],
                           key="fills_upload")
    _default = _up.getvalue().decode("utf-8-sig") if _up else _template
    _txt = st.text_area(
        "…or paste / edit here. Columns: Stock, Shares, Price (a Date column is optional). "
        "The template lists planned shares only: enter the price you were actually filled at "
        "and correct shares if they differ.",
        value=_default, height=170,
        key=f"fills_text_{(_up.file_id if _up else 'tpl')}")
    if _up:
        st.info("File loaded. Review the preview below, tick the confirmation box and click "
                "**Record fills** to update holdings and cash. Nothing changes until then.")

    _fills, _err = [], None
    try:
        _fills = _uc.parse_fills(_txt)
    except ValueError as _e:
        _err = str(_e)
    if _err:
        st.error(_err)
    else:
        _preview = _uc.load(_pos_file)
        try:
            _lines = _uc.import_fills(_preview, _fills)
            _spent = _state["cash_available"] - _preview["cash_available"]
            st.dataframe(pd.DataFrame(_fills), hide_index=True, width='stretch')
            st.caption(f"Preview: spends ${_spent:,.2f}; cash after = "
                       f"${_preview['cash_available']:,.2f}. "
                       + " ".join(l for l in _lines if l.startswith("SKIPPED")))
            _ok = st.checkbox("These are broker-confirmed fills", key="fills_confirm")
            if st.button("Record fills", type="primary", disabled=not _ok):
                _live_state = _uc.load(_pos_file)
                _done = _uc.import_fills(_live_state, _fills)
                _uc.save(_pos_file, _live_state)
                st.session_state["fills_msg"] = "Recorded:\n\n" + "\n\n".join(_done)
                st.rerun()
        except ValueError as _e:
            st.error(f"Cannot record: {_e}")

    # ---- record a placed stop -------------------------------------------------
    st.markdown("**2. Record a stop once you have placed it (Order 2)**")
    st.error("⚠️ **Confirm with the broker that the purchase is FINALIZED (settled) before "
             "placing the trailing stop order.** Use the Strategy tab's drift check to get the "
             "trail amount from your actual fill.")
    _stop_tpl = "Stock\tStop\n" + "".join(f"{t}\t\n" for t in _held)
    _sup = st.file_uploader("Upload stop orders (CSV or TSV: Stock, Stop)",
                            type=["csv", "tsv", "txt"], key="stops_upload")
    _sdefault = _sup.getvalue().decode("utf-8-sig") if _sup else _stop_tpl
    _stxt = st.text_area(
        "…or paste / edit here. Columns: Stock, Stop (the trigger price you placed).",
        value=_sdefault, height=120,
        key=f"stops_text_{(_sup.file_id if _sup else 'tpl')}")
    if _sup or _stxt.strip() != _stop_tpl.strip():
        try:
            _stops = _uc.parse_stops(_stxt)
            _stp = _uc.load(_pos_file)
            _uc.import_stops(_stp, _stops)
            st.dataframe(pd.DataFrame(_stops), hide_index=True, width='stretch')
            _sok = st.checkbox("These stops are placed with the broker", key="stops_confirm")
            if st.button("Record stops", type="primary", disabled=not _sok):
                _sl = _uc.load(_pos_file)
                _sdone = _uc.import_stops(_sl, _stops)
                _uc.save(_pos_file, _sl)
                st.session_state["fills_msg"] = "Recorded:\n\n" + "\n\n".join(_sdone)
                st.rerun()
        except ValueError as _e:
            st.error(f"Cannot record stops: {_e}")

    st.markdown("**Or record one stop manually**")
    _need = [t for t, p in _held.items() if p.get("stop") is None] or list(_held)
    if _need:
        r1, r2 = st.columns(2)
        _st_t = r1.selectbox("Position", _need, key="stop_ticker")
        _adv = (data.get("buy_plan") or {}).get(_st_t, {}).get("stop_price")
        _st_p = r2.number_input("Stop trigger price you placed", 0.0, step=0.01,
                                value=float(_adv or 0.0), key="stop_price_in")
        if st.button("Record stop"):
            try:
                _s2 = _uc.load(_pos_file)
                _uc.set_stop(_s2, _st_t, _st_p)
                _uc.save(_pos_file, _s2)
                st.success(f"Recorded stop ${_st_p:,.2f} for {_st_t}.")
            except ValueError as _e:
                st.error(str(_e))

    # ---- record sales (stop triggered / manual sell) --------------------------
    st.markdown("**3. Record sales (stop triggered or manual sell)**")
    st.caption("Upload the broker account-activity download (Settlement date, Description, "
               "Type, Symbol/ CUSIP, Quantity, Price, Amount). Only sale rows (negative "
               "quantity) are used, and the net Amount is added to cash. A simple "
               "Stock, Shares, Price file also works. The position is reduced or closed.")
    _sell_tpl = "Stock\tShares\tPrice\n" + "".join(
        f"{t}\t{p.get('shares')}\t\n" for t, p in _held.items())
    _slup = st.file_uploader("Upload sales (CSV or TSV)", type=["csv", "tsv", "txt"],
                             key="sells_upload")
    _sldefault = _slup.getvalue().decode("utf-8-sig") if _slup else _sell_tpl
    _sltxt = st.text_area(
        "…or paste / edit here. Enter the price you were actually sold at.",
        value=_sldefault, height=120,
        key=f"sells_text_{(_slup.file_id if _slup else 'tpl')}")
    if _slup or _sltxt.strip() != _sell_tpl.strip():
        try:
            _sells = _uc.parse_sells(_sltxt)
            _slp = _uc.load(_pos_file)
            _sl_lines = _uc.import_sells(_slp, _sells)
            _gain = _slp["cash_available"] - _state["cash_available"]
            st.dataframe(pd.DataFrame(_sells), hide_index=True, width='stretch')
            st.caption(f"Preview: adds ${_gain:,.2f}; cash after = "
                       f"${_slp['cash_available']:,.2f}.  " + "  |  ".join(_sl_lines))
            _slok = st.checkbox("These sales are broker-confirmed", key="sells_confirm")
            if st.button("Record sales", type="primary", disabled=not _slok):
                _sll = _uc.load(_pos_file)
                _sldone = _uc.import_sells(_sll, _sells)
                _uc.save(_pos_file, _sll)
                st.session_state["fills_msg"] = "Recorded:\n\n" + "\n\n".join(_sldone)
                st.rerun()
        except ValueError as _e:
            st.error(f"Cannot record sales: {_e}")

# ── Tab 8: Results vs benchmark ───────────────────────────────────────────────
with tab8:
    import json
    import time as _time
    import plotly.graph_objects as _go
    import benchmark as _bm

    st.markdown("#### Are the trades beating the benchmark?")
    st.caption("Every buy is mirrored by buying the **same dollars on the same date** in the "
               "stock's sector ETF and in SPY; every sell sells the same fraction. Open "
               "positions are marked to the latest close, so the gap is pure stock selection. "
               "Dividends are ignored on both sides.")

    with st.expander("Import broker trade history (exact dates and prices for benchmarking)"):
        st.caption("Upload the broker account-activity download (CSV) for any months, "
                   "e.g. October and November. Purchases and sales are added to the trade "
                   "ledger used here. **History only: your cash and open positions are not "
                   "changed.** Trades already recorded are matched, not duplicated, and "
                   "take the broker's date. Broker dates are settlement dates, so they can "
                   "be a day after the actual fill.")
        _hups = st.file_uploader("broker activity files", type=["csv", "tsv", "txt"],
                                 accept_multiple_files=True, key="hist_upload")
        if _hups:
            try:
                _hrows = []
                for _f in _hups:
                    _hrows += _uc.parse_sells(_f.getvalue().decode("utf-8-sig"),
                                              include_buys=True)
                _hprev = _uc.load(_POS_FILE)
                _hlines = _uc.import_history(_hprev, _hrows)
                st.dataframe(pd.DataFrame(_hrows), hide_index=True, width='stretch')
                st.caption("  |  ".join(_hlines))
                if st.button("Add to trade ledger", type="primary", key="hist_go"):
                    _hl = _uc.load(_POS_FILE)
                    _hdone = _uc.import_history(_hl, _hrows)
                    _uc.save(_POS_FILE, _hl)
                    st.session_state.pop("bench_cache", None)
                    st.session_state["fills_msg"] = ("Trade history imported:\n\n"
                                                     + "\n\n".join(_hdone))
                    st.rerun()
            except ValueError as _e:
                st.error(f"Cannot import history: {_e}")

    _trades = _uc.load(_POS_FILE).get("trades", [])
    if not _trades:
        st.info("No trades in the ledger yet. Record fills on the Record Fills tab and they "
                "will be measured here.")
    else:
        _sig = json.dumps(_trades, sort_keys=True)
        _c = st.session_state.get("bench_cache")
        _refresh = st.button("Refresh prices", key="bench_refresh")
        if _refresh or not _c or _c["sig"] != _sig or _time.time() - _c["t"] > 900:
            with st.spinner("Fetching prices…"):
                try:
                    _c = {"sig": _sig, "t": _time.time(), "res": _bm.evaluate(_trades)}
                    st.session_state["bench_cache"] = _c
                except Exception as _e:
                    _c = None
                    st.error(f"Could not fetch benchmark prices: {_e}")
        if _c:
            _r, _s = _c["res"], _c["res"]["summary"]
            _beat_all = _s["beats_sector"] and _s["beats_spy"]
            _msg = (f"As of {_s['as_of']}: portfolio **{_s['actual_ret']:+.2f}%** "
                    f"(\\${_s['actual_pl']:+,.2f}) vs sector ETFs **{_s['sector_ret']:+.2f}%** "
                    f"and S&P 500 **{_s['spy_ret']:+.2f}%** on \\${_s['invested']:,.2f} invested.")
            if _beat_all:
                st.success("✅ Beating both benchmarks. " + _msg)
            elif _s["beats_sector"] or _s["beats_spy"]:
                st.warning("⚠️ Beating only one benchmark. " + _msg)
            else:
                st.error("❌ Behind both benchmarks. " + _msg)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Your trades", f"{_s['actual_ret']:+.2f}%", f"${_s['actual_pl']:+,.2f}")
            k2.metric("Same $ in sector ETFs", f"{_s['sector_ret']:+.2f}%",
                      f"${_s['sector_pl']:+,.2f}", delta_color="off")
            k3.metric("Alpha vs sector ETFs", f"{_s['alpha_sector_pct']:+.2f} pts",
                      f"${_s['alpha_sector_$']:+,.2f}")
            k4.metric("Alpha vs SPY", f"{_s['alpha_spy_pct']:+.2f} pts",
                      f"${_s['alpha_spy_$']:+,.2f}")

            _ser = _r["series"]
            _den = _ser["invested"].replace(0, float("nan"))
            _fig = _go.Figure()
            for _col, _name, _clr, _w in (("actual_pl", "Your trades", "#16a34a", 3),
                                          ("sector_pl", "Sector ETFs (same $)", "#2563eb", 2),
                                          ("spy_pl", "SPY (same $)", "#9ca3af", 2)):
                _fig.add_trace(_go.Scatter(x=_ser.index, y=(_ser[_col] / _den * 100),
                                           name=_name, mode="lines",
                                           line=dict(color=_clr, width=_w)))
            _fig.add_hline(y=0, line_dash="dot", line_color="#6b7280")
            _fig.update_layout(title="Return on dollars invested", yaxis_title="Return (%)",
                               height=380, margin=dict(l=10, r=10, t=50, b=10),
                               legend=dict(orientation="h", y=-0.15), hovermode="x unified")
            st.plotly_chart(_fig, width='stretch')

            st.markdown("**Month by month**")
            st.dataframe(_r["monthly"], hide_index=True, width='stretch')
            st.caption("P/L columns are what each side earned during that month "
                       "(change since the previous month-end, open positions marked to "
                       "market). Cum. % is the running return on all dollars invested to date.")

            st.markdown("**Benchmarks used**")
            _bmrows, _grp = [], {}
            for p in _r["per_stock"]:
                _grp.setdefault(p["etf"], []).append(p)

            def _bm_row(label, sym, desc, stocks, inv, act_pl, bm_pl):
                return {
                    "Benchmark": label, "Symbol": sym, "Tracks": desc,
                    "Used for": stocks, "$ mirrored": round(inv, 2),
                    "Weight": f"{inv / _s['invested'] * 100:.1f}%",
                    "Benchmark %": round(bm_pl / inv * 100, 2) if inv else None,
                    "Your %": round(act_pl / inv * 100, 2) if inv else None,
                    "Alpha (pts)": round((act_pl - bm_pl) / inv * 100, 2) if inv else None,
                    "Alpha ($)": round(act_pl - bm_pl, 2),
                    "Result": "✅ Beating" if act_pl > bm_pl else "❌ Behind",
                }
            for _etf, _ps in sorted(_grp.items()):
                _bmrows.append(_bm_row(
                    "Sector ETF", _etf, f"SPDR {_bm.ETF_NAMES.get(_etf, '')} Select Sector",
                    ", ".join(p["ticker"] for p in _ps),
                    sum(p["invested"] for p in _ps), sum(p["actual_pl"] for p in _ps),
                    sum(p["sector_pl"] for p in _ps)))
            _bmrows.append(_bm_row(
                "Sector ETFs, combined (dollar-weighted)", "blend",
                "Each trade vs its own sector ETF, weighted by $ invested",
                "All stocks", _s["invested"], _s["actual_pl"], _s["sector_pl"]))
            _bmrows.append(_bm_row(
                "Broad market", "SPY", "S&P 500 (SPDR S&P 500 ETF)",
                "All stocks", _s["invested"], _s["actual_pl"], _s["spy_pl"]))
            st.dataframe(pd.DataFrame(_bmrows), hide_index=True, width='stretch')
            st.caption("Each sector ETF row compares only the stocks it is used for. The two "
                       "bottom rows compare the whole portfolio. The combined benchmark is "
                       "dollar-weighted, not an equal-weight average: each ETF counts in "
                       "proportion to the dollars you put into its stocks (Weight column).")

            st.markdown("**By stock**")
            _held_now = set(_uc.load(_POS_FILE)["open_positions"])
            _rows = [{
                "Stock": p["ticker"],
                "Status": "Open" if p["ticker"] in _held_now else "Closed",
                "Benchmark ETF": f"{p['etf']} ({_bm.ETF_NAMES.get(p['etf'], '')})",
                "Invested": round(p["invested"], 2),
                "Your P/L": round(p["actual_pl"], 2),
                "Your %": round(p["actual_ret"], 2),
                "ETF %": round(p["sector_ret"], 2),
                "Alpha (pts)": round(p["alpha_sector_pct"], 2),
                "Alpha ($)": round(p["alpha_sector_$"], 2),
                "Beat ETF": "✅" if p["beats_sector"] else "❌",
                "SPY %": round(p["spy_ret"], 2),
                "Beat SPY": "✅" if p["beats_spy"] else "❌",
            } for p in _r["per_stock"]]
            st.dataframe(pd.DataFrame(_rows), hide_index=True, width='stretch')
            if _r.get("unmatched"):
                st.info(f"**Excluded from all benchmark totals:** sales of shares bought "
                        f"before {min(t['date'] for t in _trades)} (earlier months such as "
                        f"September), because the purchase is outside the imported history "
                        f"and the cost is unknown. "
                        + ", ".join(f"{t} sold {sh:g} on {dt}" for t, dt, sh in _r["unmatched"])
                        + ". Import an earlier broker download if you want them included.")
            _w = sum(1 for p in _r["per_stock"] if p["beats_sector"])
            st.caption(f"{_w} of {len(_r['per_stock'])} stocks beat their sector ETF. "
                       "A short track record is mostly noise: judge the strategy over "
                       "many trades and several months, not days.")

    st.divider()
    st.markdown("**Evidence: results to date**")
    st.image(str(Path(__file__).parent / "assets" / "benchmark_evidence.png"),
             caption="Return on dollars invested, July to mid-December 2026: your trades "
                     "(+0.18%) vs. the same dollars in sector ETFs (-0.67%) and SPY.",
             width='stretch')

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "**Disclaimer:** DEMO WITH SAMPLE DATA. All companies and numbers are fictional. This dashboard is for informational purposes only and does not "
    "constitute financial advice. All analysis is based on historical data and "
    "quantitative models. Past performance does not guarantee future results. "
    "Always conduct your own due diligence.  |  B. I. Parker Data Science and Consulting LLC  "
    "|  Made with Claude (Anthropic)"
)

# Made with Claude
