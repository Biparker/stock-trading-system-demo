"""
summary_agent.py - trial: a plain-English summary of one stock's analysis.

Code writes every section from the saved results, so the figures and their meanings
cannot be invented. A single Mellea call writes the short overview of where the signals
agree and conflict; requirements reject new numbers, sell advice and over-length text.
Follow-up questions are answered from the same saved results, with the same limits.
Information only: nothing here feeds buy decisions.

    python summary_agent.py PFE          # stored summary, then ask questions (blank line ends)
    python summary_agent.py PFE --refresh  # force a new overview for the same run

Each summary is stored on creation in summaries/ with its provenance (model, guidance
version, facts hash); later views and the dashboard read the stored copy.
"""

import hashlib
import json
import logging
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import summary_store
from dotenv import load_dotenv
from mellea import start_session
from mellea.stdlib.requirements import req, simple_validate
from mellea.stdlib.sampling import RejectionSamplingStrategy

# Same thresholds as the real system's backtest_sim.py (the demo has no backtest code)
ACCOUNTING_VERSION = 7
MIN_SHARPE, MIN_MEAN_RET_PCT = 0.2, 2.0
LOSS_TOLERANCE_PCT, MAX_P_LOSS_PCT = 7.5, 5.0

logging.disable(logging.WARNING)   # hide Mellea's progress messages
BASE = Path(__file__).resolve().parent
load_dotenv(BASE / ".env")
MODEL = os.getenv("SUMMARY_MODEL", "gpt-4.1")
TEMPERATURE = 0.2
GUIDANCE_VERSION = "2026-12-10.6"  # bump whenever the wording templates or prompts change
MAX_WORDS = 130
STALE_FORECAST_DAYS = 5
STALE_SENTIMENT_DAYS = 30


def _load(name: str) -> dict:
    path = BASE / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def score_breakdown(r: dict) -> str:
    """Mirror of PortfolioMonteCarloAnalyzer.calculate_confidence, in words."""
    win, sharpe, dip = r["win_rate_pct"], r["sharpe_ratio"], abs(r["max_drawdown_pct"])
    parts = ["starts at 50"]
    parts.append("+15 because more than 60 of 100 paths gained" if win > 60 else
                 "+10 because more than 55 of 100 paths gained" if win > 55 else
                 "-15 because fewer than 45 of 100 paths gained" if win < 45 else
                 "+0 for the share of paths that gained")
    parts.append("+10 for a Sharpe ratio above 0.5" if sharpe > 0.5 else
                 "+5 for a Sharpe ratio above 0" if sharpe > 0 else "+0 for the Sharpe ratio")
    parts.append(f"+10 for an average worst dip under 5%" if dip < 5 else
                 "+5 for an average worst dip under 10%" if dip < 10 else
                 f"-10 for an average worst dip of {dip:.1f}%, over 15%" if dip > 15 else
                 f"+0 because the average worst dip is {dip:.1f}%")
    return "; ".join(parts)


def sections(ticker: str) -> dict:
    """Fixed-wording sections built from saved results."""
    out = _load("data/pipeline_output.json")
    fc = out.get("forecast", {}).get(ticker)
    mc = out.get("monte_carlo", {}).get(ticker)
    bt = out.get("backtest", {}).get(ticker)
    st = out.get("sentiment", {}).get(ticker)
    if not (fc or mc or bt or st):
        raise SystemExit(f"{ticker}: not in the pipeline output; run the pipeline first.")

    def missing(what: str) -> str:
        return f"Unavailable: {what} was not found in the saved results. Rerun the pipeline."

    ages = (out.get("data_ages") or {}).get(ticker) or {}
    s = {}

    if fc:
        mape = (_load(f"forecasts/{ticker}_forecast_report.json").get("model_metrics") or {}).get("mape")
        err = (f" (typical error {mape:.1f}%)" if mape is not None else "")
        age = ages.get("forecast_days")
        stale = (f" This forecast is {age} days old." if age is not None
                 and age > STALE_FORECAST_DAYS else "")
        s["Forecast"] = (
            f"The Prophet model expects the price to go from ${fc['current_price']:.2f} to "
            f"${fc['target_price']:.2f} ({fc['predicted_return_pct']:+.1f}%) over its forecast period. "
            f"Its confidence of {fc['model_confidence']:.2f} reflects how closely the model fits PAST "
            f"prices{err}, not how well it has predicted future ones." + stale)
    else:
        s["Forecast"] = missing("the forecast")

    if mc:
        r = mc["results"]
        s["Monte Carlo"] = (
            f"Starting from that forecast and adding the stock's usual daily swings, about "
            f"{r['win_rate_pct']:.0f} of 100 simulated paths ended higher after 90 trading days. The "
            f"middle result was {r['median_return_pct']:+.1f}%, and 90 of 100 fell between "
            f"{r['percentile_5_pct']:+.1f}% and {r['percentile_95_pct']:+.1f}%.")
    else:
        s["Monte Carlo"] = missing("the Monte Carlo simulation")

    pos = _load("data/positions.json").get("open_positions", {}).get(ticker)
    raw = _load(f"Analysis_Outcomes/{ticker}_stage2_backtest.json")
    if pos:
        # The backtest is an entry test for new buys; a holding is protected by its trailing
        # stop, so no pass/fail is reported and the saved sources are not compared.
        s["Backtest"] = ("The backtest is an entry test for new buys, so it is not applied to a "
                         "stock you already hold. Your trailing stop manages this position.")
    elif not raw:
        s["Backtest"] = missing("the backtest file")
    elif raw.get("accounting_version") != ACCOUNTING_VERSION:
        s["Backtest"] = ("WARNING: this backtest was made with the old accounting that left out "
                         "stopped-out trades. Rerun the pipeline; do not rely on it.")
    else:
        row = raw["results"][raw["recommended_stop"]]
        s["Backtest"] = (
            f"A 90-day simulation based on the past 3 years of average return and daily swings, "
            f"using only a {row['stop_pct']:.2f}% trailing stop: "
            f"{row['p_profit']:.0f} of 100 runs made money, "
            f"{row['p_loss_tol']:.0f} of 100 lost more than {LOSS_TOLERANCE_PCT:g}%, average result "
            f"{row['mean_ret_pct']:+.1f}%, Sharpe ratio {row['sharpe']:.2f}. It "
            f"{'PASSES' if raw['stage2_pass'] else 'FAILS'} the rule of Sharpe above {MIN_SHARPE:g}, "
            f"average result of at least {MIN_MEAN_RET_PCT:g}%, and fewer than {MAX_P_LOSS_PCT:g} of 100 "
            f"losing more than {LOSS_TOLERANCE_PCT:g}%. It is a simulation, not a replay of actual trades, "
            f"and ignores trading costs.")
        # FR-012: the pipeline output and the backtest file must agree; flag it if not
        if bt:
            diffs = []
            if bool(bt.get("stage2_pass")) != bool(raw.get("stage2_pass")):
                diffs.append(f"pass/fail (pipeline output says "
                             f"{'pass' if bt.get('stage2_pass') else 'fail'}, backtest file says "
                             f"{'pass' if raw.get('stage2_pass') else 'fail'})")
            if bt.get("recommended_stop_label") not in (None, raw.get("recommended_stop")):
                diffs.append(f"recommended stop (pipeline output {bt.get('recommended_stop_label')}, "
                             f"backtest file {raw.get('recommended_stop')})")
            if diffs:
                s["Backtest"] += ("\nWARNING: the two saved backtest sources disagree on "
                                  + " and ".join(diffs) + ". Rerun the pipeline.")

    if st:
        rating = st.get("analyst_rating")
        basis = ("Filing tone and analyst consensus" if rating and
                 str(rating).lower() not in ("none", "unknown", "n/a", "")
                 else "Filing tone alone (no analyst coverage was available)")
        age = ages.get("sentiment_days")
        stale = (f" This sentiment is {age} days old." if age is not None
                 and age > STALE_SENTIMENT_DAYS else "")
        s["Sentiment"] = (f"{basis} score {st['sentiment_score']:.0f} out of 100 "
                          f"({st['sentiment_label'].replace('_', ' ')})." + stale)
    else:
        s["Sentiment"] = missing("the sentiment result")

    risks = _load("data/filing_risks.json").get(ticker, {}).get("risks", [])
    # Summarized in code as the topics flagged; the verbatim quotes stay on the dashboard
    s["Filing risks"] = (
        f"The latest SEC filing flags {len(risks)} risk topic{'s' if len(risks) != 1 else ''}: "
        + "; ".join(x["topic"] for x in risks) + "." if risks else "None passed the checks.")

    # FR-006: the pipeline's action and not-bought reason, exactly as recorded
    action = (out.get("actions_by_ticker") or {}).get(ticker, "none")
    why = (out.get("monitor_reasons") or {}).get(ticker)
    if pos:
        stop =(f"a stop is recorded at ${pos['stop']:.2f}" if pos.get("stop") is not None
                else "NO trailing stop is recorded")
        dollars = (bt or {}).get("stop_dollar_amount")
        gap = (f" A {dollars:.2f} dollar fall a share on {pos['shares']:g} shares is about "
               f"${pos['shares'] * dollars:.2f}." if dollars is not None else "")
        s["Your position"] = (f"You hold {pos['shares']:g} shares bought at "
                              f"${pos['cost_basis']:.2f}; {stop}.{gap} A trailing stop measures "
                              f"that fall from the highest price after it is placed, and the actual "
                              f"sale price can be lower if the price gaps down. "
                              f"Pipeline action: {action}.")
    else:
        s["Decision"] = (f"Pipeline action: {action}." + (f" Not bought: {why}." if why else ""))
    return s


def details(ticker: str) -> dict:
    """Reference facts for follow-up answers only: not displayed, not given to the overview.

    Holds the Monte Carlo confidence score with its points breakdown (FR-010) and the
    stop-hit figure, so "why is the score 75?" can be answered from facts and never guessed.
    """
    mc = _load("data/pipeline_output.json").get("monte_carlo", {}).get(ticker)
    if not mc:
        return {}
    r = mc["results"]
    return {"Monte Carlo detail": (
        f"About {r['portfolio_stop_hits_pct']:.0f} of 100 paths dropped more than 5% from a high "
        f"along the way. The confidence score of {mc['confidence_score']} is a points tally, not a "
        f"probability: it {score_breakdown(r)}. Because it starts from the forecast, this is not a "
        f"second opinion on it.")}


# Promotional or endorsing wording: describing a result is fine ("bullish forecast"), selling
# the stock is not. Information only, so the agent never talks a stock up or down.
PROMO = re.compile(
    r"\b(promising|attractive|compelling|opportunit\w*|bargain|undervalued|great|excellent|"
    r"stellar|fantastic|terrific|no-brainer|safe bet|top pick|winner|"
    r"(strong|good|solid|smart|obvious) (buy|pick|choice|hold|investment)|"
    r"worth (buying|owning|holding|adding)|good time to|can't (go|lose))\b", re.I)


def promo_issue(text: str):
    m = PROMO.search(text)
    return (False, f"Do not use promotional or endorsing wording (found '{m.group(0)}'); "
                   "describe the results only.") if m else None


def _numbers(text: str) -> set:
    return {n.rstrip(".,") for n in re.findall(r"\d[\d,]*\.?\d*", text)}   # "100," is 100


def overview_check(facts: str):
    known = _numbers(facts)
    # A holding's Backtest section says the test is not applied, so there is no result to mention
    need_backtest = "entry test for new buys" not in facts

    def check(text: str):
        new = _numbers(text) - known
        if new:
            return False, f"These numbers are not in the facts: {', '.join(sorted(new))}."
        if re.search(r"\bsell\w*|\bsold\b", text, re.I):
            return False, "Do not mention selling."
        bad = promo_issue(text)
        if bad:
            return bad
        if re.search(r"\bconfirm(s|ed|ing)?\b|\bcorroborat", text, re.I):
            return False, "Monte Carlo does not confirm the forecast; do not say anything does."
        if need_backtest and "backtest" not in text.lower():
            return False, "Mention the backtest result."
        if len(text.split()) > MAX_WORDS:
            return False, f"Use at most {MAX_WORDS} words."
        return True, "Passed."

    return check


def _session():
    return start_session("openai", MODEL, model_options={"temperature": TEMPERATURE},
                         # the installed Brotli package cannot decode OpenAI's "br" replies
                         default_headers={"Accept-Encoding": "gzip, deflate"})


def overview(ticker: str, facts: str):
    result = _session().instruct(
        "Write a short overview of {{ticker}} for a retail investor, using only the facts. Say "
        "where the signals agree, where they conflict, and what to watch. Use plain English, "
        f"at most {MAX_WORDS} words, no headings, no advice to buy or sell, and no promotional "
        "wording such as promising, attractive or opportunity.",
        user_variables={"ticker": ticker},
        grounding_context={"facts": facts},
        requirements=[req("Uses only the given facts",
                          validation_fn=simple_validate(overview_check(facts)))],
        strategy=RejectionSamplingStrategy(loop_budget=3),
        return_sampling_results=True,
    )
    return str(result.result) if result.success else None


# Meanings of the terms, so follow-ups can explain them without guessing
GLOSSARY = """\
Trailing stop: a sell order at the broker that follows the price up and triggers after a set fall from the high.
Sharpe ratio: average return divided by how much returns vary; higher means steadier gains.
Typical error (MAPE): average percentage gap between the model's fitted prices and actual past prices.
Percentile range: the span that contains the stated share of simulated results.
Sentiment score: 0 is very negative, 50 neutral, 100 very positive.
Buy rule: forecast says include, backtest passes, no sentiment veto, reward large enough for the risk, and a free slot and cash."""


def answer_check(allowed: str):
    known = _numbers(allowed)

    def check(text: str):
        new = _numbers(text) - known
        if new:
            return False, (f"These numbers are not in the facts: {', '.join(sorted(new))}. "
                           "Do not calculate or estimate new figures.")
        if re.search(r"\b(you should|i recommend|i suggest|i would|i'd)\b[^.]*\b(buy|sell|hold)", text, re.I):
            return False, "Do not advise buying, selling or holding."
        bad = promo_issue(text)
        if bad:
            return bad
        return True, "Passed."

    return check


def ask(ticker: str, facts: str, history: list, question: str) -> str:
    if re.search(r"\bshould i\b.*\b(buy|sell|hold|keep|add)\b", question, re.I):
        return ("I don't give buy, sell or hold advice. I can explain any of the results above, "
                "including what your stop would do.")
    talk = "\n".join(f"Q: {q}\nA: {a}" for q, a in history[-4:]) or "none"
    result = _session().instruct(
        "Answer the investor's question about {{ticker}} in plain English, in at most 120 words, "
        "using only the facts and glossary. If they do not contain the answer, say so plainly. "
        "Do not give advice to buy, sell or hold, do not predict, and do not calculate new "
        "numbers.\nQuestion: {{question}}",
        user_variables={"ticker": ticker, "question": question},
        grounding_context={"facts": facts, "glossary": GLOSSARY, "earlier": talk},
        requirements=[req("Uses only the given facts", validation_fn=simple_validate(
            answer_check(f"{facts}\n{GLOSSARY}\n{question}")))],
        strategy=RejectionSamplingStrategy(loop_budget=3),
        return_sampling_results=True,
    )
    if not result.success:
        return "I couldn't answer that from the saved results without adding unsupported figures."
    reply = str(result.result)
    history.append((question, reply))
    return reply


def facts_of(summary: dict) -> str:
    """The facts for follow-ups come from the STORED sections, so they match what was shown."""
    parts = dict(summary["sections"])
    parts.update(summary.get("details") or {})      # follow-up-only reference facts
    return "\n".join(f"{k}: {v}" for k, v in parts.items())


def get_summary(ticker: str, refresh: bool = False) -> dict:
    """The stored summary for this pipeline run; built and stored (immediately) if absent.

    The sections are rebuilt in code (cheap, deterministic). The stored copy is reused when
    the facts hash is unchanged, so the model writes the overview once per run and every
    later view is identical. Raises SystemExit if the stock is not in the pipeline output.
    """
    run_date = str(_load("data/pipeline_output.json").get("date") or "undated")[:10]
    s = sections(ticker)
    facts = "\n".join(f"{k}: {v}" for k, v in s.items())
    extra = details(ticker)
    facts_hash = hashlib.sha256((facts + json.dumps(extra, sort_keys=True)).encode("utf-8")).hexdigest()
    stored = summary_store.load(ticker, run_date)
    # a stored summary whose overview failed validation is retried, not frozen
    if (stored and not refresh and stored.get("overview") and stored.get("facts_hash") == facts_hash
            and stored.get("guidance_version") == GUIDANCE_VERSION and stored.get("model") == MODEL):
        return stored
    try:
        text = overview(ticker, facts)           # None when every attempt failed validation
    except Exception as e:                       # model/API failure never blocks the sections
        print(f"Overview not generated: {e}", file=sys.stderr)
        text = None
    summary = {
        "ticker": ticker, "run_date": run_date,
        "model": MODEL, "temperature": TEMPERATURE, "guidance_version": GUIDANCE_VERSION,
        "facts_hash": facts_hash,
        "created": datetime.now().isoformat(timespec="seconds"),
        "overview": text,
        "sections": s,
        "details": extra,
    }
    summary_store.save(summary)                  # stored the moment it is produced
    return summary


def build_report(ticker: str) -> tuple:
    """Return (report_text, facts) from the stored summary."""
    summary = get_summary(ticker)
    return summary_store.render(summary), facts_of(summary)


def main(ticker: str) -> None:
    summary = get_summary(ticker, refresh="--refresh" in sys.argv)
    print("\n" + summary_store.render(summary))
    print(f"Summary stored in {summary_store.path_for(ticker, summary['run_date']).relative_to(BASE)}")
    facts = facts_of(summary)

    history = []
    print("\nAsk a follow-up question (blank line to finish).")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        print(ask(ticker, facts, history, question))


if __name__ == "__main__":
    main(next((a for a in sys.argv[1:] if not a.startswith("--")), "PFE").upper())
