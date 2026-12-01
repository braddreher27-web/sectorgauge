# SectorGauge

A free, macro-aware sector rotation screener for all S&P 500 stocks. It scores sectors and stocks, explains every
score in plain English, and lets you build your own basket. It is a research tool, not a robo-advisor: it never
picks, allocates or rebalances for anyone.

FIN 677 Disruptive Innovations in FinTech, final project by Bradley Dreher.

## Pages
- **Dashboard:** S&P 500 valuation gauge, distance from the all-time high, macro panel, 11 sector tiles.
- **Sectors:** sector ETF valuation and technicals, then stocks grouped by sub-industry.
- **Screener:** optional filters, results split into Beaten down / In between / Overextended.
- **Scenarios:** set a 12-month macro outlook and see how sectors did in similar past periods.
- **My Basket:** your lists, weights, diversification score, backtest against SPY and CSV export.
- **Method:** how every score works, data sources and limitations.
- **Stock page:** valuation, technicals, balance sheet, quality, safety, macro sensitivity, pros and cons.

## How it is built
- `app.py`: the Streamlit website.
- `app_data/`: scores and history built in Google Colab (Steps 1-7 notebooks) from public data: Yahoo Finance,
  SEC EDGAR, FRED, and the Caldara-Iacoviello Geopolitical Risk Index.
- Sector prices, sector RSI and the macro panel refresh live once a day.
- The FRED API key is stored in Streamlit's private Secrets settings as `FRED_API_KEY`, never in this repository.

## Disclaimer
General research, not personalized investment advice. Past performance does not predict future results.
