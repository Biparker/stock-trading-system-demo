# Stock Trading System: Demo Dashboard

A Streamlit demo of the stock trading dashboard that runs entirely on **sample data**.
All companies, tickers, prices, forecasts and results are fictional and randomly
generated. Nothing is real market data or investment advice.

The real system (Prophet forecasts, EDGAR + Yahoo analyst sentiment, ATR backtests, Monte Carlo)
is not included. The demo just reads the same file layout that system produces.

## Key features

**All tickers, companies and prices in this demo are fictional and synthetic** (e.g. NVLX, HLXT, CRSN, TRSP, PRMR, FNBK, STFD, VRNT). Nothing is real market data.

- **Diversification check** (*Portfolio* tab): rates the portfolio WELL_DIVERSIFIED / ACCEPTABLE / needs attention from four checks: sector concentration, pairwise correlation, position-size balance and portfolio size (4-7 positions). Shows the sector breakdown and lists any rebalancing issues, alongside a 1,000-path correlated Monte Carlo simulation.
- **Benchmark comparison** (*vs Benchmark* tab): "same dollars, same dates". Every buy is mirrored into the stock's sector ETF and into SPY; every sell sells the same fraction. The profit difference is your alpha in dollars and points, with a per-stock "beat the ETF?" table. Because the tickers are fictional, benchmark prices are synthetic, seeded paths that pass through the recorded fill prices.
- **Buy plan with drift check** (*Strategy* tab): buy-validity band, trailing stop check and reward/risk gate.
- **Record Fills** (per browser session): paste or upload fills, placed stops and sales; holdings, cash and benchmark update.

## Run it

Full run and maintenance instructions: [docs/operator-instructions.html](docs/operator-instructions.html).

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

## What you will see

Fictional universe of 8 stocks: 4 **buy**, 2 **hold**, 2 **monitor**
(one fails reward/risk, one has a forecast below the current price).

| Tab | Shows |
|---|---|
| Forecast | 90-day forecast with confidence band and residual distribution |
| Backtest | ATR trailing-stop results by stop level |
| Sentiment | Sentiment score, risk level, key risks |
| Monte Carlo | 1,000-path simulation per stock |
| Strategy | Buy plan, drift-check band, trailing stop check, risk/reward, and plain-English explanations of the ranking score and the sentiment multiplier |
| Portfolio | Correlated portfolio simulation and diversification check |
| Record Fills | Paste broker fills; updates holdings and cash |
| vs Benchmark | Demo trades vs sector ETF and SPY, same dollars and dates |

**Record Fills is per browser session.** Changes never touch the shared sample data
and disappear when the session ends. Use **Reset demo holdings** in the sidebar to
start over between presentations.

## Regenerate the sample data

```bash
python generate_demo_data.py                    # dated today
python generate_demo_data.py --as-of 2026-11-13 # fixed date
```

Output is seeded, so the same date gives identical data. Edit the `UNIVERSE` table at
the top of `generate_demo_data.py` to change companies, prices or outlooks. The script
asserts that each stock's designed role (buy/hold/monitor) matches what the
rules actually decide.

## Deploy on Streamlit Community Cloud

Point it at this repo with main file path `dashboard/app.py`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Runs the real dashboard headlessly for every ticker and checks the Record Fills flow.

## Layout

```
dashboard/            app.py, charts.py, data_loader.py
generate_demo_data.py synthetic data generator
update_cash.py        fill parsing and cash/position bookkeeping
drift_check.py        buy band and trailing stop check
data/                 pipeline_output.json, positions.json (generated)
forecasts/            per-ticker forecast JSON (generated)
Analysis_Outcomes/    per-ticker backtest JSON (generated)
```

## Plain-English summaries

Each stock has a stored summary (`summaries/`, built from the fictional data by `summary_agent.py`). Viewing it needs no API key. The follow-up question box calls the model through Mellea and needs `OPENAI_API_KEY` in the environment; without it the box shows an error and everything else works.
