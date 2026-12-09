"""SectorGauge — a macro-aware sector rotation screener for the S&P 500.

FIN 677 final project (Bradley Dreher). Research tool only: it never picks, allocates or rebalances for anyone.
Stock-level scores come from the saved data in app_data/ (built in Colab, Steps 1-6).
Sector prices, sector RSI and the macro panel are refreshed live once a day.
"""
from functools import partial
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf

st.set_page_config(page_title='SectorGauge', page_icon='📊', layout='wide')
ss = st.session_state
st.markdown('''<style>
section[data-testid="stSidebar"] div[role="radiogroup"] label p {font-size: 1.2rem; font-weight: 600;}
section[data-testid="stSidebar"] div[role="radiogroup"] label {padding: 0.25rem 0;}
section[data-testid="stSidebar"] h1 {font-size: 1.9rem;}
button[data-baseweb="tab"] p {font-size: 1.05rem; font-weight: 600;}
.main div[role="radiogroup"] label p, [data-testid="stMain"] div[role="radiogroup"] label p {font-size: 1.05rem; font-weight: 600;}
[data-testid="stMetricLabel"] p {font-size: 0.98rem;}
[data-testid="stCaptionContainer"] p {font-size: 0.92rem;}
</style>''', unsafe_allow_html=True)

DATA = Path(__file__).parent / 'app_data'
if not (DATA / 'stocks_master.parquet').exists():   # data files uploaded to the repo's main folder
    DATA = Path(__file__).parent
SECTOR_ETFS = {'Communication Services': 'XLC', 'Consumer Discretionary': 'XLY', 'Consumer Staples': 'XLP',
               'Energy': 'XLE', 'Financials': 'XLF', 'Health Care': 'XLV', 'Industrials': 'XLI',
               'Information Technology': 'XLK', 'Materials': 'XLB', 'Real Estate': 'XLRE', 'Utilities': 'XLU'}
ETF_SECTOR = {v: k for k, v in SECTOR_ETFS.items()}
LISTS = ['Interested', 'Not interested', 'Short watch']
DEFAULT_WEIGHTS = {'valuation_score': 30, 'technical_score': 25, 'balance_sheet_score': 20, 'quality_score': 25}
DISCLAIMER = ('SectorGauge is a research tool, not investment advice. It never picks, allocates or rebalances '
              'for you: you make every decision, and the app supplies the evidence.')
SCENARIO_DISCLAIMER = ('Rough guide only. Results show how sectors and stocks have typically performed in similar '
                       'past conditions, based on a limited sample. This is research, not a forecast or '
                       'investment advice.')


# ----------------------------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load(name):
    p = DATA / f'{name}.parquet'
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    if isinstance(df.index, pd.DatetimeIndex) or name in ('etf_close', 'stock_close', 'macro_fred', 'gpr',
                                                          'sector_pe_history', 'sp500_pe_history'):
        df.index = pd.to_datetime(df.index)
    return df


def rsi(prices, n=14):
    d = prices.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn)


def to_4h(close_1h):
    c = close_1h.copy()
    c.index = c.index.tz_convert('America/New_York')
    minutes = c.index.hour * 60 + c.index.minute
    half = np.where(minutes < 13 * 60 + 30, '09:30', '13:30')
    key = pd.to_datetime(pd.Index(c.index.date).astype(str) + ' ' + half)
    return c.groupby(key).last()


@st.cache_data(ttl=86400, show_spinner="Fetching today's sector prices...")
def live_etf_prices():
    """Daily closes and 4-hour bars for the 11 sector ETFs and SPY. Returns (daily, 4h) or (None, None)."""
    tickers = list(SECTOR_ETFS.values()) + ['SPY']
    try:
        daily = yf.download(tickers, period='2y', auto_adjust=True, progress=False)['Close']
        hourly = yf.download(tickers, period='60d', interval='1h', auto_adjust=True, progress=False)['Close']
        return daily.dropna(how='all'), to_4h(hourly)
    except Exception:
        return None, None


@st.cache_data(ttl=86400, show_spinner='Loading daily price bars...')
def live_ohlc(ticker):
    """One year of daily open/high/low/close/volume bars for one stock, refreshed once a day."""
    try:
        d = yf.download(ticker.replace('.', '-'), period='1y', interval='1d', auto_adjust=True, progress=False)
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d = d[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
        return d if len(d) > 30 else None
    except Exception:
        return None


def daily_bar_chart(t, d):
    """Daily OHLC bar chart with volume and daily RSI(14) panels."""
    r14 = rsi(d['Close'])
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.58, 0.17, 0.25])
    fig.add_trace(go.Ohlc(x=d.index, open=d['Open'], high=d['High'], low=d['Low'], close=d['Close'], name=t), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d['Close'].rolling(50).mean(), name='50-day average',
                             line=dict(width=1)), 1, 1)
    fig.add_trace(go.Bar(x=d.index, y=d['Volume'], name='Volume', marker_color='#9ca3af'), 2, 1)
    fig.add_trace(go.Scatter(x=d.index, y=r14, name='RSI (14, daily)', line=dict(width=1.5, color='#1f2937')), 3, 1)
    for lvl in (30, 70):
        fig.add_hline(y=lvl, line_dash='dot', line_color='#9ca3af', row=3, col=1)
    fig.update_yaxes(range=[0, 100], row=3, col=1, title_text='RSI')
    fig.update_yaxes(title_text='Price', row=1, col=1)
    fig.update_xaxes(rangeslider_visible=False, rangebreaks=[dict(bounds=['sat', 'mon'])])
    fig.update_layout(height=560, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
    return fig, r14


FRED_LIVE = {'Fed funds rate': ('DFF', 'fed_funds'), '10-year Treasury yield': ('DGS10', 'treasury_10y'),
             'CPI': ('CPIAUCSL', 'cpi'), 'WTI crude oil': ('DCOILWTICO', 'wti_oil'), 'VIX': ('VIXCLS', 'vix'),
             'Policy uncertainty': ('USEPUINDXM', 'policy_uncertainty')}


@st.cache_data(ttl=86400, show_spinner='Fetching macro data from FRED...')
def live_fred():
    try:
        key = st.secrets['FRED_API_KEY']
    except Exception:
        return None
    start = (pd.Timestamp.today() - pd.DateOffset(years=6)).strftime('%Y-%m-%d')
    out = {}
    for label, (sid, _) in FRED_LIVE.items():
        try:
            r = requests.get('https://api.stlouisfed.org/fred/series/observations',
                             params={'series_id': sid, 'api_key': key, 'file_type': 'json',
                                     'observation_start': start}, timeout=20)
            obs = pd.DataFrame(r.json()['observations'])
            s = pd.to_numeric(obs['value'], errors='coerce')
            s.index = pd.to_datetime(obs['date'])
            out[label] = s.dropna()
        except Exception:
            pass
    return out or None


def macro_series():
    live = live_fred() or {}
    snap = load('macro_fred')
    out = {}
    for label, (_, col) in FRED_LIVE.items():
        s = live.get(label)
        out[label] = s if s is not None and len(s) else snap[col].dropna()
    return out, bool(live)


def technicals(px_, px4h, bench):
    t = pd.DataFrame(index=px_.columns)
    t['rsi_daily'] = rsi(px_).ffill().iloc[-1]
    r4 = rsi(px4h) if px4h is not None else None
    t['rsi_4h'] = r4.ffill().iloc[-1] if r4 is not None else np.nan
    for label, d in [('3m', 63), ('6m', 126), ('12m', 252)]:
        if len(px_) > d:
            t[f'rel_return_{label}'] = ((px_.iloc[-1] / px_.iloc[-1 - d] - 1)
                                        - (bench.iloc[-1] / bench.iloc[-1 - d] - 1)) * 100
    ma50 = px_.rolling(50).mean()
    tags = pd.DataFrame(index=px_.columns)
    tags['Oversold'] = t['rsi_daily'] < 35
    tags['Overbought'] = t['rsi_daily'] > 65
    tags['Building momentum'] = ((px_.iloc[-1] / px_.iloc[-22] > 1) & (px_.iloc[-1] > ma50.iloc[-1])
                                 & (ma50.iloc[-1] > ma50.iloc[-11]))
    if r4 is not None:
        tags['4-hour RSI recovering'] = (r4.iloc[-10:].min() < 30) & (r4.iloc[-1] > 30) & (r4.iloc[-1] > r4.iloc[-3])
    t['tags'] = tags.apply(lambda r: ', '.join(k for k, v in r.items() if v is True or v == True), axis=1)
    cols = [c for c in ['rel_return_3m', 'rel_return_6m', 'rel_return_12m'] if c in t]
    mom = t[cols].mean(axis=1).rank(pct=True) * 100
    room = ((70 - t['rsi_daily']) / 40 * 100).clip(0, 100)
    t['technical_score'] = (0.7 * mom + 0.3 * room).round(0)
    return t


def scaled_line(series, name, height=200, where=None):
    """Line chart whose vertical axis fits the data's own range (not forced to start at 0), so small moves
    in slow-moving numbers such as interest rates are easy to see."""
    s = series.dropna()
    if not len(s):
        return
    lo, hi = float(s.min()), float(s.max())
    pad = (hi - lo) * 0.08 or max(abs(hi) * 0.05, 0.1)
    fig = px.line(x=s.index, y=s.values, height=height, labels={'x': '', 'y': name})
    fig.update_yaxes(range=[lo - pad, hi + pad])
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), hovermode='x unified')
    (where or st).plotly_chart(fig, width='stretch')


def lin(x, worst, best):
    return float(np.clip(100 * (x - worst) / (best - worst), 0, 100))


def composite(df, weights):
    w = pd.Series(weights, dtype=float)
    if w.sum() == 0:
        w = pd.Series(DEFAULT_WEIGHTS, dtype=float)
    parts = df[list(w.index)]
    have = parts.notna().mul(w, axis=1).sum(axis=1)
    return (parts.fillna(0).mul(w, axis=1).sum(axis=1) / have).where(have >= w.sum() / 2).round(0)


def txt(x, na='N/A'):
    """Text for display; missing values (NaN, None, 'nan', empty) show as N/A instead of 'nan'."""
    if x is None or (isinstance(x, float) and pd.isna(x)) or str(x).strip().lower() in ('', 'nan', 'none', '—'):
        return na
    return str(x)


def fmt(x, pattern='{:.1f}', na='—'):
    try:
        return na if x is None or pd.isna(x) else pattern.format(x)
    except (TypeError, ValueError):
        return na


# ----------------------------------------------------------------------------------------------
# Load everything once
# ----------------------------------------------------------------------------------------------
stocks = load('stocks_master')
if stocks is None:
    st.error('Data files are missing. Upload the app_data folder from the Step 7 notebook to GitHub.')
    st.stop()
for c in ['pros', 'cons']:
    if c in stocks:
        stocks[c] = (stocks[c].fillna('').astype(str)
                     .str.replace(r'by (-?\d+) points', r'by \1%', regex=True)
                     .str.replace(r'fell ([\d.]+) points in 2020-23', r'fell by \1% of sales in 2020-23', regex=True))
for c in ['tier', 'safety_label', 'screener_group']:
    if c in stocks:
        stocks[c] = stocks[c].astype(str).replace({'nan': '—', 'None': '—'})
sector_val = load('sector_valuation_latest')
sector_val['tier'] = sector_val['tier'].astype(object).map(txt)
sector_pe_hist = load('sector_pe_history')
sp500_pe = load('sp500_pe_history')
pe_hist = load('pe_history_monthly')
stock_close = load('stock_close')
etf_snap = load('etf_close')
states = load('scenario_states')
_ff = load('macro_fred')['fed_funds'].dropna().resample('ME').last()
_d = _ff.shift(-12) - _ff
_fed = pd.Series(np.select([_d <= -0.5, _d >= 0.5], ['cutting', 'raising'], 'holding'), index=_ff.index).where(_d.notna())
states = states.join(_fed.rename('fed'), how='left')
fwd_rel = load('scenario_forward_rel_returns')
macro_betas = load('macro_betas')
corr = load('sector_correlation')
sector_crash = load('sector_crash')
gpr = load('gpr')
gpr = gpr.iloc[:, 0] if gpr is not None else None

live_daily, live_4h = live_etf_prices()
etf = etf_snap.copy()
if live_daily is not None and len(live_daily):
    etf = live_daily.combine_first(etf_snap).sort_index()
    sector_tech = technicals(etf[list(SECTOR_ETFS.values())], live_4h[list(SECTOR_ETFS.values())]
                             if live_4h is not None else None, etf['SPY'])
    prices_live = True
else:
    sector_tech = load('sector_technicals').set_index('etf')
    prices_live = False
sector_tech.index = [ETF_SECTOR.get(i, i) for i in sector_tech.index]

# Streamlit forgets a page's choices when you leave it; touching them here keeps filters and scenario settings
# exactly as you left them when you come back.
for _k in list(ss.keys()):
    if isinstance(_k, str) and (_k.startswith(('flt_', 'sc_', 'alt_sc_')) or
                                _k in ('alt_pick', 'macro_period', 'sector', 'stock_tab')):
        ss[_k] = ss[_k]

for key, default in [('choice', {}), ('conviction', {}), ('fine', {}), ('moat', {}), ('ticker', 'AAPL'),
                     ('page', 'Dashboard'), ('sector', 'Information Technology')]:
    ss.setdefault(key, default)

# ----------------------------------------------------------------------------------------------
# Sidebar: navigation, stock search, composite weights
# ----------------------------------------------------------------------------------------------
PAGES = ['Dashboard', 'Sectors', 'Screener', 'Scenarios', 'Other investments', 'My Basket', 'Method', 'Stock page']
st.sidebar.title('📊 SectorGauge')
st.sidebar.radio('Go to', PAGES, key='page')

labels = [f'{t} — {n}' for t, n in zip(stocks.index, stocks['name'])]
def _open_from_search():
    pick = ss.get('stock_search')
    if pick:
        ss.ticker = pick.split(' — ')[0]
        ss.page = 'Stock page'
st.sidebar.selectbox('Open a stock', labels, index=None, placeholder='Type a ticker or name',
                     key='stock_search', on_change=_open_from_search)

with st.sidebar.expander('Composite score weights', expanded=False):
    st.caption('The composite blends four scores (each 0-100). Slide to match your style; the weights are scaled '
               'to add up to 100%.')
    weights = {}
    weights['valuation_score'] = st.slider('Valuation', 0, 100, 30, 5)
    st.caption('How cheap the stock is: P/E, price/free cash flow and EV/EBITDA, half against its own 5-year '
               'history and half against its sector peers today. Cheaper = higher.')
    weights['technical_score'] = st.slider('Technicals', 0, 100, 25, 5)
    st.caption('Price momentum: 12-month return vs SPY skipping the last month, its sector\'s momentum, whether it '
               'is above its 200-day average, and a penalty if RSI is above 70 (overextended).')
    weights['balance_sheet_score'] = st.slider('Balance sheet', 0, 100, 20, 5)
    st.caption('Financial strength: net debt / EBITDA, interest coverage and debt to equity. Less debt = higher. '
               'Skipped for banks and insurers.')
    weights['quality_score'] = st.slider('Quality and moat', 0, 100, 25, 5)
    st.caption('How hard the business is to compete with: returns on capital vs its sector, pricing power through '
               '2021-23 inflation, a durable record of growth and profits, cash-backed earnings, scale in its '
               'sub-industry, and a bonus for hard-to-replicate assets (satellites, rail, pipelines, networks).')
    _tot = sum(weights.values()) or 1
    st.markdown('**Actual weights in the composite:** ' + ', '.join(
        f"{n} {v / _tot * 100:.0f}%" for n, v in zip(['Valuation', 'Technicals', 'Balance sheet', 'Quality'],
                                                    weights.values())))
    st.caption('The sliders only need to make sense relative to each other: all four at 100 is the same as all '
               'four at 25 (each 25%).')

# ----------------------------------------------------------------------------------------------
# Daily repricing: fresh prices for all stocks once a day; scores that depend on price are recomputed.
# Fundamentals (10-K data) change once a year and come from the saved files.
# ----------------------------------------------------------------------------------------------
@st.cache_data(ttl=6 * 3600, show_spinner="Updating today's prices for all 500 stocks (about a minute, once a day)...")
def live_stock_prices(tickers):
    try:
        back = {t.replace('.', '-'): t for t in tickers}
        d = yf.download(list(back), period='14mo', auto_adjust=True, progress=False, threads=True)
        c, v = d['Close'].rename(columns=back), d['Volume'].rename(columns=back)
        idx = pd.to_datetime(c.index)
        c.index = v.index = idx.tz_localize(None) if idx.tz is not None else idx
        if len(c) < 260 or c.ffill().iloc[-1].notna().mean() < 0.8:
            return None, None
        return c, v
    except Exception:
        return None, None


def wmean(parts, weights):
    p = pd.DataFrame(parts)
    w = pd.Series(weights, dtype=float)
    have = p.notna().mul(w, axis=1).sum(axis=1)
    return (p.fillna(0).mul(w, axis=1).sum(axis=1) / have).where(have > 0)


def reprice(df, px_, vol_):
    """Recompute every price-based field from daily closes px_ (and volume vol_)."""
    px_ = px_.ffill().reindex(columns=df.index)
    last = px_.iloc[-1]
    spy_ = etf['SPY'].reindex(px_.index).ffill()
    for label, d in [('ret_1w', 5), ('ret_1m', 21), ('ret_3m', 63), ('ret_6m', 126), ('ret_12m', 252)]:
        df[label] = (last / px_.iloc[-1 - d] - 1) * 100
    for label, d in [('rel_return_3m', 63), ('rel_return_6m', 126), ('rel_return_12m', 252)]:
        df[label] = df[f"ret_{label.split('_')[-1]}"] - (spy_.iloc[-1] / spy_.iloc[-1 - d] - 1) * 100
    ytd = px_[px_.index.year < px_.index.max().year]
    df['ret_ytd'] = (last / ytd.iloc[-1] - 1) * 100 if len(ytd) else np.nan
    sma = {n: px_.rolling(n).mean().iloc[-1] for n in (20, 50, 200)}
    for n, v in sma.items():
        df[f'vs_sma{n}'] = (last / v - 1) * 100
    df['sma50_vs_200'] = (sma[50] / sma[200] - 1) * 100
    df['above_200d'] = last > sma[200]
    hi, lo = px_.iloc[-252:].max(), px_.iloc[-252:].min()
    df['pct_from_52w_high'] = (last / hi - 1) * 100
    df['pct_above_52w_low'] = (last / lo - 1) * 100
    df['rsi_daily'] = rsi(px_).iloc[-1]
    df['volatility_pct'] = px_.pct_change(fill_method=None).iloc[-252:].std() * np.sqrt(252) * 100
    df['mom_12_1'] = ((px_.iloc[-22] / px_.iloc[-253] - 1) - (spy_.iloc[-22] / spy_.iloc[-253] - 1)) * 100
    e = etf[list(SECTOR_ETFS.values())].ffill()
    smom = ((e.iloc[-22] / e.iloc[-253] - 1) - (etf['SPY'].ffill().iloc[-22] / etf['SPY'].ffill().iloc[-253] - 1)) * 100
    srank = smom.rank(pct=True) * 100
    df['sector_mom_rank'] = df['sector'].map({sec: srank[t] for sec, t in SECTOR_ETFS.items()})
    # Signal tags (daily); the 4-hour tag is kept from the saved data
    ma50 = px_.rolling(50).mean()
    tags = pd.DataFrame({'Oversold': df['rsi_daily'] < 35, 'Overbought': df['rsi_daily'] > 65,
                         'Building momentum': (last / px_.iloc[-22] > 1) & (last > ma50.iloc[-1])
                                              & (ma50.iloc[-1] > ma50.iloc[-11])}, index=df.index)
    if vol_ is not None:
        v = vol_.reindex(columns=df.index)
        tags['High volume at lows'] = (df['pct_above_52w_low'] <= 10) & (v.iloc[-10:].mean() >= 1.5 * v.iloc[-60:].mean())
    four_h = df.get('tags', pd.Series('', index=df.index)).fillna('').str.contains('4-hour RSI recovering')
    df['tag_4h_rsi_recovering'] = four_h
    tags['4-hour RSI recovering'] = four_h
    df['tags'] = tags.apply(lambda r: ', '.join(k for k, val in r.items() if val is True or val == True), axis=1)
    not_ext = 100 - ((df['rsi_daily'] - 70) / 15).clip(0, 1) * 100
    df['technical_score'] = wmean({'mom': df['mom_12_1'].rank(pct=True) * 100, 'sec': df['sector_mom_rank'],
                                   'trend': df['above_200d'].map({True: 100.0, False: 0.0}), 'ext': not_ext},
                                  {'mom': 50, 'sec': 20, 'trend': 15, 'ext': 15}).round(0)
    # Valuation at today's price (needs the inputs saved by the Step 5b notebook)
    if 'eps_used' in df and 'price_snap' in df:
        ratio = (last / df['price_snap']).where(lambda r: r.between(0.33, 3))
        price = last.where(ratio.notna())
        df['pe'] = (price / df['eps_used']).where(price.notna(), df['pe'])
        df['pfcf'] = (price / df['fcfps_used']).where(price.notna(), df['pfcf'])
        if 'market_cap' in df:
            df['market_cap'] = (df['market_cap'] * ratio).where(ratio.notna(), df['market_cap'])
            ev = df['market_cap'] + df['net_debt_used'].fillna(0)
            df['ev_ebitda'] = (ev / df['ebitda_used']).where(df['sector'] != 'Financials')
        if pe_hist is not None:
            for col, out in [('pe', 'pe_pct'), ('pfcf', 'pfcf_pct')]:
                H = pe_hist.pivot_table(index='date', columns='ticker', values=col)
                H = H[H.index >= H.index.max() - pd.DateOffset(years=5)].reindex(columns=df.index)
                cnt = H.notna().sum()
                cur = df[col].where(df[col] > 0)
                df[out] = ((H.le(cur, axis=1)).sum() / cnt * 100).where((cnt >= 24) & cur.notna())
        df['val_pct'] = df[['pe_pct', 'pfcf_pct']].mean(axis=1)
        df['own_pct'] = df['val_pct']
        peer = [df[c].where(df[c] > 0).groupby(df['sector']).rank(pct=True) * 100 for c in ['pe', 'pfcf', 'ev_ebitda'] if c in df]
        df['peer_pct'] = pd.concat(peer, axis=1).mean(axis=1)
        df['valuation_score'] = (100 - df[['own_pct', 'peer_pct']].mean(axis=1)).round(0)
        df['tier'] = (pd.cut(df['val_pct'], [-0.01, 20, 40, 60, 80, 100],
                             labels=['Deep value', 'Below average', 'Fair', 'Above average', 'Rich'])
                        .astype(str).replace('nan', 'Not meaningful'))
    return df


live_px, live_vol = live_stock_prices(tuple(stocks.index))
stocks_live = live_px is not None
stocks = reprice(stocks, live_px if stocks_live else stock_close, live_vol if stocks_live else None)
PRICES_AS_OF = (live_px if stocks_live else stock_close).index.max()
if 'market_cap' not in stocks:
    stocks['market_cap'] = np.nan
stocks['index_weight_pct'] = stocks['market_cap'] / stocks['market_cap'].sum() * 100
stocks['market_cap_b'] = stocks['market_cap'] / 1e9
down = (stocks['rsi_daily'] < 40) & (stocks['pct_from_52w_high'] <= -15)
over = (stocks['rsi_daily'] > 60) & (stocks['pct_from_52w_high'] >= -5)
stocks['screener_group'] = np.select([down, over], ['Beaten down', 'Overextended'], 'In between')
stocks['composite_score'] = composite(stocks, weights)

THEMES = {
    'Nuclear power': ['CEG', 'VST', 'NRG', 'PEG', 'DUK', 'SO', 'ETR', 'D', 'GEV'],
    'Data centers and AI infrastructure': ['EQIX', 'DLR', 'ANET', 'SMCI', 'DELL', 'VRT', 'ETN', 'NVDA', 'AVGO'],
    'AI chips': ['NVDA', 'AMD', 'AVGO', 'MU', 'QCOM', 'INTC', 'MRVL', 'ARM'],
    'Streaming': ['NFLX', 'DIS', 'WBD', 'PARA', 'PSKY', 'CMCSA', 'ROKU', 'SPOT'],
    'Cybersecurity': ['PANW', 'CRWD', 'FTNT', 'ZS', 'NET', 'GEN', 'OKTA'],
    'Cloud and software': ['MSFT', 'AMZN', 'GOOGL', 'GOOG', 'ORCL', 'CRM', 'NOW', 'ADBE', 'SNOW', 'WDAY'],
    'Defense': ['LMT', 'NOC', 'GD', 'RTX', 'LHX', 'HII', 'LDOS'],
    'Space and satellites': ['LMT', 'NOC', 'LHX', 'BA', 'TDY', 'RTX'],
    'Payments': ['V', 'MA', 'PYPL', 'AXP', 'FI', 'FIS', 'GPN'],
    'Power grid and electrification': ['ETN', 'GEV', 'PWR', 'HUBB', 'VRT', 'EMR'],
    'Electric vehicles and batteries': ['TSLA', 'GM', 'F', 'ALB'],
}
THEMES = {k: [t for t in v if t in stocks.index] for k, v in THEMES.items()}
stocks['themes'] = [', '.join(k for k, v in THEMES.items() if t in v) for t in stocks.index]


def f1(x):
    return f'{x:.1f}'


PRO_RULES = [
    (lambda r: r['pe_pct'] <= 20, lambda r: 'P/E in the bottom 20% of its 5-year range'),
    (lambda r: r['peer_pct'] <= 20, lambda r: 'Cheaper than 80% of its sector peers'),
    (lambda r: r['net_debt_ebitda'] <= 0, lambda r: 'More cash than long-term debt'),
    (lambda r: 0 < r['net_debt_ebitda'] <= 1, lambda r: f"Low debt: net debt {f1(r['net_debt_ebitda'])}x EBITDA"),
    (lambda r: r['interest_coverage'] >= 10, lambda r: f"Interest covered {r['interest_coverage']:.0f}x by operating income"),
    (lambda r: r['moat_type'] != '', lambda r: f"Hard-to-replicate assets: {r['moat_type']}"),
    (lambda r: r['subindustry_leader'] == True, lambda r: 'Largest company in its sub-industry by revenue'),
    (lambda r: r['q_durability'] >= 80, lambda r: f"Durable: revenue grew in {r['revenue_up_years']:.0f} of {r['growth_years']:.0f} years, profitable in {r['profit_years']:.0f} of {r['profit_years_of']:.0f}"),
    (lambda r: r['margin_change_2020_23_pts'] >= 0, lambda r: 'Held its margins through the 2021-23 inflation'),
    (lambda r: r['fcf_conversion'] >= 1, lambda r: 'Profits backed by cash: free cash flow at least equals net income'),
    (lambda r: r['roic_years_above_8pct'] >= 8, lambda r: f"ROIC above 8% in {r['roic_years_above_8pct']:.0f} of the last 10 years"),
    (lambda r: r['div_yield_pct'] >= 3, lambda r: f"Dividend yield about {r['div_yield_pct']:.1f}%"),
    (lambda r: r['beta'] < 0.8, lambda r: f"Low beta ({r['beta']:.2f})"),
    (lambda r: r['mom_12_1'] >= 10, lambda r: f"Strong momentum: beat SPY by {r['mom_12_1']:.0f}% (12 months, skipping the last month)"),
    (lambda r: r['sector_mom_rank'] >= 80, lambda r: 'Its sector is one of the strongest by 12-month momentum'),
    (lambda r: r['rsi_daily'] < 35, lambda r: f"Oversold: daily RSI {r['rsi_daily']:.0f}"),
    (lambda r: r['tag_4h_rsi_recovering'] == True, lambda r: '4-hour RSI recovering from oversold'),
]
CON_RULES = [
    (lambda r: pd.isna(r['pe']), lambda r: 'Negative or missing earnings: no P/E'),
    (lambda r: r['pe_pct'] >= 80, lambda r: 'P/E in the top 20% of its 5-year range'),
    (lambda r: r['peer_pct'] >= 80, lambda r: 'More expensive than 80% of its sector peers'),
    (lambda r: r['net_debt_ebitda'] >= 3, lambda r: f"High debt: net debt {f1(r['net_debt_ebitda'])}x EBITDA"),
    (lambda r: r['debt_to_equity'] >= 2, lambda r: f"High debt to equity ({f1(r['debt_to_equity'])}x)"),
    (lambda r: r['interest_coverage'] < 3, lambda r: f"Interest coverage below 3x ({f1(r['interest_coverage'])}x)"),
    (lambda r: r['margin_change_2020_23_pts'] <= -3, lambda r: f"Margin fell by {abs(r['margin_change_2020_23_pts']):.1f}% of sales in 2020-23"),
    (lambda r: r['fcf_conversion'] < 0.5, lambda r: 'Weak cash backing: free cash flow under half of net income'),
    (lambda r: r['q_durability'] <= 40, lambda r: 'Uneven record: revenue or profits fell in many of the last 10 years'),
    (lambda r: r['beta'] > 1.3, lambda r: f"High beta ({r['beta']:.2f})"),
    (lambda r: r['volatility_pct'] > 40, lambda r: f"Volatile: {r['volatility_pct']:.0f}% a year"),
    (lambda r: r['mom_12_1'] <= -15, lambda r: f"Weak momentum: lagged SPY by {abs(r['mom_12_1']):.0f}%"),
    (lambda r: r['above_200d'] == False, lambda r: 'Price below its 200-day average'),
    (lambda r: r['rsi_daily'] > 70, lambda r: f"Overbought: daily RSI {r['rsi_daily']:.0f}"),
]


@st.cache_data(show_spinner=False)
def pros_cons(df):
    def apply(r, rules):
        out = []
        for test, text in rules:
            try:
                if bool(test(r)):
                    out.append(text(r))
            except Exception:
                pass   # a missing input means the rule does not apply
        return ' | '.join(out)
    return ([apply(r, PRO_RULES) for _, r in df.iterrows()], [apply(r, CON_RULES) for _, r in df.iterrows()])


_pc_cols = [c for c in stocks.columns if c not in ('composite_score', 'pros', 'cons')]
stocks['pros'], stocks['cons'] = pros_cons(stocks[_pc_cols])

SCORE_GUIDE = '''
**Every score runs from 0 to 100, and higher always means more attractive on that measure.** A high score does not
mean a stock has gone up; it means it looks better on the evidence that score uses. Each score ranks stocks against
each other (and against their own history), so 50 is roughly middle of the pack.

| Score | High score means | Built from (source) |
|---|---|---|
| **Valuation** | Cheap: priced low vs its own 5-year history and vs its sector peers today | P/E, price/free cash flow, EV/EBITDA (SEC 10-K filings + daily prices) |
| **Technicals** | Strong trend: beating SPY over 12 months, sector also strong, above its 200-day average, not overbought | Daily prices (Yahoo Finance) |
| **Balance sheet** | Little debt, easily covered by profits | Net debt / EBITDA, interest coverage, debt to equity (10-K) |
| **Quality and moat** | A durable business that earns high returns and is hard to compete with | Returns on capital, margins through 2021-23 inflation, years of growth and profit, cash backing, scale, hard-to-replicate assets (10-K) |
| **Safety** (shown separately) | Lower risk: moves less than the market and fell less in past crashes | Beta, volatility, drops in 2008 / 2020 / 2022, balance sheet |
| **Composite** | Best blend of the four above, using your slider weights | Valuation 30%, technicals 25%, balance sheet 20%, quality 25% by default |
| **Sector score** | A sector that is reasonably priced, has momentum, broad participation and quality companies | Median P/E vs 10 years, ETF momentum, % of stocks above 200-day average, company quality, RSI |

Scores can disagree, and that is useful: a stock can be high quality (strong business) but low valuation (expensive),
or cheap but weak on technicals (still falling). The pros and cons on each stock page explain why.
'''

SECTOR_PARTS = {'Valuation': 25, 'Momentum': 25, 'Breadth': 20, 'Quality': 20, 'Not overextended': 10}


def sector_scores():
    """Sector score from five measures, each 0-100. Missing parts are skipped and the rest scaled up."""
    e, spy = etf[list(SECTOR_ETFS.values())].ffill(), etf['SPY'].ffill()
    mom = ((e.iloc[-22] / e.iloc[-253] - 1) - (spy.iloc[-22] / spy.iloc[-253] - 1)) * 100
    mom.index = [ETF_SECTOR[i] for i in mom.index]
    g = stocks.groupby('sector')
    breadth = g['above_200d'].mean() * 100
    capw = stocks['market_cap'].fillna(0)
    q = stocks['quality_score']
    quality = (q * capw).groupby(stocks['sector']).sum() / capw.where(q.notna(), 0).groupby(stocks['sector']).sum()
    df = pd.DataFrame({'mom_12_1': mom, 'breadth_pct': breadth, 'quality_capw': quality})
    df = df.join(sector_val[['median_pe', 'pe_pct', 'tier']]).join(sector_tech[['rsi_daily', 'rsi_4h', 'tags']])
    parts = pd.DataFrame({
        'Valuation': 100 - df['pe_pct'],
        'Momentum': df['mom_12_1'].rank(pct=True) * 100,
        'Breadth': df['breadth_pct'],
        'Quality': df['quality_capw'],
        'Not overextended': 100 - ((df['rsi_daily'] - 70) / 15).clip(0, 1) * 100,
    })
    w = pd.Series(SECTOR_PARTS, dtype=float)
    have = parts.notna().mul(w, axis=1).sum(axis=1)
    df['sector_score'] = (parts.fillna(0).mul(w, axis=1).sum(axis=1) / have).round(0)
    return df.join(parts.round(0).add_prefix('part_')).sort_values('sector_score', ascending=False)


SECTOR_SCORE_HELP = (
    '**Sector score (0-100)** blends five measures:\n'
    '- **Valuation 25%:** 100 minus where the sector\'s median P/E sits in its own 10-year history (cheaper = higher).\n'
    '- **Momentum 25%:** the sector ETF\'s 12-month return vs SPY, skipping the last month, ranked among the 11 sectors.\n'
    '- **Breadth 20%:** the share of the sector\'s stocks trading above their 200-day average. A rally led by a few '
    'giants scores lower than one where most stocks are rising.\n'
    '- **Quality 20%:** the average quality and moat score of its stocks, weighted by company size.\n'
    '- **Not overextended 10%:** 100 unless the ETF\'s daily RSI is above 70; falls to 0 at RSI 85.')

st.sidebar.caption(DISCLAIMER)
st.sidebar.caption(f"Prices: {'live, refreshed daily' if stocks_live else 'saved snapshot'} (as of {PRICES_AS_OF:%b %d, %Y}). "
                   'Company fundamentals: latest annual 10-K filings.')


def open_stock(ticker, anchor=None):
    """Open a stock's page on its Technicals section; remember where we came from (page and spot on the page)
    so the Back button can return there."""
    if ss.get('page') != 'Stock page':
        ss.prev_page = ss.get('page')
        ss.return_anchor = anchor
    ss.ticker = ticker
    ss.page = 'Stock page'
    ss.stock_tab = 'Technicals'
    ss.ed_n = ss.get('ed_n', 0) + 1   # gives every clickable table a fresh state, so the same row can be clicked again


def _editor_open(key, tickers):
    """Open the stock whose 'Open' box was ticked in an editable table."""
    for i, change in ss[key].get('edited_rows', {}).items():
        if change.get('Open') and int(i) < len(tickers) and tickers[int(i)] is not None:
            open_stock(tickers[int(i)])
            return


def link_buttons(tickers, key, per_row=8):
    """A grid of ticker buttons; clicking one opens that stock's page."""
    for start in range(0, len(tickers), per_row):
        cols = st.columns(per_row)
        for col, t in zip(cols, tickers[start:start + per_row]):
            col.button(f'{t} ↗', key=f'{key}_{t}', on_click=open_stock, args=(t,), help=f'Open the {t} stock page')


def _table_select(key, tickers):
    rows = ss[key]['selection']['rows']
    if rows:
        open_stock(tickers[rows[0]])


def anchor_id(text):
    return 'sg-' + re.sub(r'[^a-z0-9]+', '-', str(text).lower()).strip('-')


def page_anchor(text):
    """An invisible marker the Back button can scroll to."""
    st.markdown(f"<div id='{anchor_id(text)}'></div>", unsafe_allow_html=True)


def scroll_back():
    """After Back, scroll to the spot the user clicked from (set by open_stock)."""
    target = ss.pop('scroll_to', None)
    if target:
        components.html(f"""<script>
            setTimeout(function() {{
                var el = window.parent.document.getElementById('{target}');
                if (el) {{ el.scrollIntoView({{behavior: 'instant', block: 'start'}}); }}
            }}, 400);
        </script>""", height=0)


STOCK_ROW_COLS = [1.0, 3.2, 1.1, 1.4, 0.7, 1.0, 1.1, 2.4]


def stock_table(df, key, anchor=None):
    """Stock list where each ticker is a clickable link that opens the stock's Technicals."""
    head = st.columns(STOCK_ROW_COLS)
    for col, h in zip(head, ['Ticker', 'Name', 'Index %', 'P/E tier', 'RSI', 'Safety', 'Composite', 'Themes']):
        col.caption(f'**{h}**')
    st.markdown("<hr style='margin:0.1rem 0; border:none; border-top:2px solid rgba(160,160,160,0.6)'>",
                unsafe_allow_html=True)
    for t, r in df.iterrows():
        c = st.columns(STOCK_ROW_COLS, vertical_alignment='center')
        c[0].button(t, key=f"{key}_{t}_{ss.get('ed_n', 0)}", type='tertiary', on_click=open_stock,
                    args=(t, anchor_id(anchor) if anchor else None), help=f'Open {t} technicals')
        c[1].write(r['name'])
        c[2].write(fmt(r.get('index_weight_pct'), '{:.2f}'))
        c[3].write(txt(r['tier']))
        c[4].write(fmt(r['rsi_daily'], '{:.0f}'))
        c[5].write(txt(r['safety_label']))
        c[6].write(fmt(r['composite_score'], '{:.0f}'))
        c[7].caption(r.get('themes') or '')
        st.markdown("<hr style='margin:0.1rem 0; border:none; border-top:1px solid rgba(160,160,160,0.35)'>",
                    unsafe_allow_html=True)


def list_editor(df, key):
    """Table with an 'Add to list' dropdown per stock (Interested / Not interested / Short watch)."""
    if df is None or len(df) == 0:
        st.caption('No stocks match.')
        return
    key = f"{key}_{ss.get('ed_n', 0)}"
    view = pd.DataFrame({
        'Open': [False] * len(df),
        'Add to list': [ss.choice.get(t, '') for t in df.index],
        'Ticker': df.index, 'Name': df['name'].values, 'Sector': df['sector'].values,
        'Composite': df['composite_score'].values, 'Safety': df['safety_label'].values,
        'Market value $B': df['market_cap_b'].round(0).values, 'P/E': df['pe'].round(1).values,
        'Div yield %': df.get('div_yield_pct', pd.Series(np.nan, index=df.index)).values,
        '3-mo return %': df['ret_3m'].round(1).values,
        'P/E tier': df['tier'].map(txt).values, 'RSI': df['rsi_daily'].round(0).values, 'Tags': df['tags'].values,
    })
    edited = st.data_editor(view, key=key, hide_index=True, width='stretch',
                            disabled=[c for c in view.columns if c not in ('Add to list', 'Open')],
                            on_change=partial(_editor_open, key, list(df.index)),
                            column_config={'Open': st.column_config.CheckboxColumn(
                                               width='small', help='Tick to open this stock\'s page'),
                                           'Add to list': st.column_config.SelectboxColumn(
                                               options=[''] + LISTS, width='small')})
    for t, v in zip(edited['Ticker'], edited['Add to list']):
        if v in LISTS:
            ss.choice[t] = v
        elif t in ss.choice and not v:
            ss.choice.pop(t)


# ----------------------------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------------------------
def _trend(now, ago, word_up, word_down, hold, tol):
    return word_up if now - ago > tol else word_down if ago - now > tol else hold


MACRO_INFO = {
    'Fed funds rate': dict(
        fmt='{:.2f}%',
        what='The interest rate banks charge each other overnight. The Federal Reserve sets a target for it, and '
             'it moves almost every other borrowing rate in the economy.',
        why='Lower rates make borrowing cheaper and have usually helped real estate, utilities, smaller companies and '
            'growth stocks, while banks can earn less on loans. Rising rates do the opposite and tend to slow the economy.',
        reading=lambda n, a, s1, s5: (f"The Fed is {_trend(n, a, 'raising rates', 'cutting rates', 'holding rates steady', 0.25)}: "
                                      f"{a:.2f}% a year ago, {n:.2f}% today, "
                                      f"{'above' if n > s5.mean() else 'below'} its 5-year average of {s5.mean():.2f}%.")),
    '10-year Treasury yield': dict(
        fmt='{:.2f}%',
        what='What the U.S. government pays to borrow for 10 years. It sets mortgage and corporate borrowing costs and '
             'is the "safe" return that stocks compete with.',
        why='Rising yields make future profits worth less today, which tends to hurt long-duration stocks (tech, real '
            'estate, utilities) and help banks and insurers, which earn more on their money. Falling yields do the reverse.',
        reading=lambda n, a, s1, s5: (f"Yields have {_trend(n, a, 'risen', 'fallen', 'held roughly steady', 0.25)} over the year: "
                                      f"{a:.2f}% a year ago, {n:.2f}% today. The 5-year range is {s5.min():.2f}% to {s5.max():.2f}%.")),
    'CPI inflation (12-month)': dict(
        fmt='{:.1f}%',
        what='How much consumer prices rose over the last 12 months (Consumer Price Index). The Fed targets about 2%.',
        why='High inflation squeezes profit margins unless a company can raise prices (pricing power), and it keeps the '
            'Fed from cutting rates. Energy and materials have tended to hold up better in high inflation; long-duration '
            'growth stocks worse.',
        reading=lambda n, a, s1, s5: (f"Prices rose {n:.1f}% over the last 12 months (a year ago: {a:.1f}%). That is "
                                      f"{'well above' if n > 3 else 'near' if n >= 1.5 else 'below'} the Fed's 2% target, and "
                                      f"{_trend(n, a, 'heating up', 'cooling', 'steady', 0.3)} compared with a year ago.")),
    'WTI crude oil': dict(
        fmt='${:.2f}',
        what='The price of a barrel of U.S. crude oil (West Texas Intermediate), in dollars.',
        why='Higher oil lifts energy producers\' profits and hurts airlines, trucking, chemical makers and consumer '
            'spending through gas prices. It also feeds directly into inflation.',
        reading=lambda n, a, s1, s5: (f"Oil is ${n:.2f} a barrel, {(n / a - 1) * 100:+.0f}% from a year ago (${a:.2f}), and "
                                      f"{'above' if n > s5.mean() else 'below'} its 5-year average of ${s5.mean():.2f}.")),
    'VIX': dict(
        fmt='{:.1f}',
        what='The market\'s "fear gauge": how much the S&P 500 is expected to swing over the next 30 days, worked out '
             'from options prices. Under 20 is calm, 20-30 is nervous, above 30 is fear.',
        why='Spikes above 30 have often come near market lows, when good companies get sold along with everything else. '
            'Very low readings can mean investors are complacent. Low-beta, high-safety stocks tend to hold up best when it rises.',
        reading=lambda n, a, s1, s5: (f"The VIX is {n:.1f}, which is "
                                      f"{'calm' if n < 20 else 'nervous' if n <= 30 else 'fearful'}; "
                                      f"its 1-year average is {s1.mean():.1f} and its 5-year high was {s5.max():.1f}.")),
    'Policy uncertainty': dict(
        fmt='{:.0f}',
        what='The Economic Policy Uncertainty Index (Baker, Bloom and Davis), from FRED. It measures how often major '
             'newspapers write about uncertainty over taxes, regulation, trade and tariffs, government spending and '
             'the Fed. 100 equals the 1985-2009 average. There is no reliable free measure of whether policy is '
             'becoming more or less business-friendly, so this tracks the closest measurable thing: how unsettled '
             'the rules are.',
        why='When the rules are unclear, companies delay hiring and investment, and stocks tend to swing more. Highly '
            'regulated or trade-exposed industries (health care, banks, energy, manufacturers that import parts) feel '
            'it most; steady, domestic businesses (utilities, consumer staples) usually less.',
        reading=lambda n, a, s1, s5: (f"The index is {n:.0f}: {'well above' if n > 150 else 'above' if n > 110 else 'near' if n >= 90 else 'below'} "
                                      f"its long-run norm of 100, and {'above' if n > s1.mean() else 'below'} its 1-year average "
                                      f"of {s1.mean():.0f}. A year ago it was {a:.0f}.")),
    'Geopolitical Risk Index': dict(
        fmt='{:.0f}',
        what='Counts how often major newspapers write about wars, terrorism and military tension (Caldara and '
             'Iacoviello). 100 equals the 1985-2019 average.',
        why='Spikes have tended to help defense and energy stocks and hurt airlines, travel and companies that depend '
            'on global trade and supply chains.',
        reading=lambda n, a, s1, s5: (f"The index is {n:.0f}, {(n / 100 - 1) * 100:+.0f}% versus its long-run norm of 100, "
                                      f"and {'above' if n > s1.mean() else 'below'} its 1-year average of {s1.mean():.0f}.")),
}


def page_dashboard():
    st.title('Dashboard')
    st.caption(DISCLAIMER)

    # S&P 500 valuation gauge and distance from all-time high
    spy = etf['SPY'].dropna()
    from_ath = (spy.iloc[-1] / spy.max() - 1) * 100
    c1, c2, c3 = st.columns([1.2, 1, 1])
    if sp500_pe is not None:
        s = sp500_pe.iloc[:, 0].dropna() if isinstance(sp500_pe, pd.DataFrame) else sp500_pe.dropna()
        pct = (s <= s.iloc[-1]).mean() * 100
        fig = go.Figure(go.Indicator(
            mode='gauge+number', value=round(pct), number={'suffix': 'th pct'},
            title={'text': f'S&P 500 median P/E {s.iloc[-1]:.1f} vs its history since {s.index.min():%Y}'},
            gauge={'axis': {'range': [0, 100]}, 'bar': {'color': '#1f2937'},
                   'steps': [{'range': [0, 20], 'color': '#d1fae5'}, {'range': [20, 40], 'color': '#ecfdf5'},
                             {'range': [40, 60], 'color': '#f3f4f6'}, {'range': [60, 80], 'color': '#fef3c7'},
                             {'range': [80, 100], 'color': '#fee2e2'}]}))
        fig.update_layout(height=230, margin=dict(l=20, r=20, t=60, b=10))
        c1.plotly_chart(fig, width='stretch')
    c2.metric('SPY', f'{spy.iloc[-1]:,.2f}', f'{(spy.iloc[-1] / spy.iloc[-2] - 1) * 100:+.2f}% today')
    c2.metric('Distance from all-time high', f'{from_ath:.1f}%')
    c3.metric('All-time high', f'{spy.max():,.2f}', f'{spy.idxmax():%b %d, %Y}', delta_color='off')

    # Macro panel
    st.subheader('Macro panel')
    m, is_live = macro_series()
    period = st.radio('Chart period', ['1 year', '5 years'], horizontal=True, key='macro_period')
    yrs = 1 if period == '1 year' else 5
    cpi = m['CPI'].dropna()
    series = {'Fed funds rate': m['Fed funds rate'], '10-year Treasury yield': m['10-year Treasury yield'],
              'CPI inflation (12-month)': (cpi.pct_change(12, fill_method=None) * 100).dropna(),
              'WTI crude oil': m['WTI crude oil'], 'VIX': m['VIX']}
    if m.get('Policy uncertainty') is not None:
        series['Policy uncertainty'] = m['Policy uncertainty']
    cols = st.columns(2)
    for i, (label, s) in enumerate((k, v) for k, v in series.items() if v is not None and len(v)):
        info = MACRO_INFO[label]
        end = s.index.max()
        now, ago = s.iloc[-1], s.asof(end - pd.DateOffset(years=1))
        s1, s5 = s[s.index >= end - pd.DateOffset(years=1)], s[s.index >= end - pd.DateOffset(years=5)]
        f = info['fmt']
        with cols[i % 2].container(border=True):
            st.markdown(f'**{label}**')
            c = st.columns(4)
            c[0].metric('Today', f.format(now))
            c[1].metric('A year ago', f.format(ago))
            c[2].metric('1-year average', f.format(s1.mean()))
            c[3].metric('5-year average', f.format(s5.mean()))
            scaled_line(s1 if yrs == 1 else s5, label, height=190)
            st.markdown(f"**Now:** {info['reading'](now, ago, s1, s5)}")
            st.caption(f"5-year range: {f.format(s5.min())} to {f.format(s5.max())}. Data as of {end:%b %d, %Y}.")
            with st.expander('What it is and why it matters'):
                st.markdown(f"**What it is:** {info['what']}")
                st.markdown(f"**Why it matters for sectors:** {info['why']}")
    st.caption(f"Source: FRED{' (live, refreshed daily)' if is_live else ' (saved snapshot)'}. Policy uncertainty "
               'and CPI are monthly; the rest are daily.')

    with st.expander('What the scores mean (read this first)'):
        st.markdown(SCORE_GUIDE)

    # Sector tiles
    st.subheader('Sectors')
    with st.expander('How the sector score works'):
        st.markdown(SECTOR_SCORE_HELP)
    tiles = sector_scores()
    cols = st.columns(4)
    for i, (sec, r) in enumerate(tiles.iterrows()):
        with cols[i % 4].container(border=True):
            st.markdown(f'**{sec}** · {SECTOR_ETFS[sec]}')
            st.metric('Score', fmt(r['sector_score'], '{:.0f}'),
                      f"{fmt(r['mom_12_1'], '{:+.1f}')}% vs SPY (12-1 mo)")
            st.caption(f"Value {fmt(r['part_Valuation'], '{:.0f}')} · Momentum {fmt(r['part_Momentum'], '{:.0f}')} · "
                       f"Breadth {fmt(r['breadth_pct'], '{:.0f}')}% · Quality {fmt(r['part_Quality'], '{:.0f}')}")
            st.caption(f"P/E {fmt(r['median_pe'])} ({txt(r['tier'])}) · RSI {fmt(r['rsi_daily'], '{:.0f}')}")
            st.caption(r['tags'] or 'No active signals')
            st.button('Open', key=f'tile_{sec}', on_click=lambda s=sec: ss.update(sector=s, page='Sectors'))


def page_sectors():
    st.title('Sectors')
    sec = st.selectbox('Sector', list(SECTOR_ETFS), key='sector')
    etf_t = SECTOR_ETFS[sec]
    sv, tr = sector_val.loc[sec], sector_tech.loc[sec]
    c = st.columns(5)
    c[0].metric(f'{etf_t} median P/E', fmt(sv['median_pe']), txt(sv['tier']), delta_color='off')
    c[1].metric('10-year range', f"{fmt(sv['pe_10y_low'])} - {fmt(sv['pe_10y_high'])}")
    c[2].metric('Percentile vs 10 years', fmt(sv['pe_pct'], '{:.0f}'))
    c[3].metric('6-month return vs SPY', f"{fmt(tr.get('rel_return_6m'), '{:+.1f}')}%")
    c[4].metric('RSI daily / 4-hour', f"{fmt(tr['rsi_daily'], '{:.0f}')} / {fmt(tr['rsi_4h'], '{:.0f}')}")
    if tr['tags']:
        st.info(f"Signals: {tr['tags']}")
    sc_row = sector_scores().loc[sec]
    st.markdown(f"**Sector score: {fmt(sc_row['sector_score'], '{:.0f}')} / 100**")
    st.dataframe(pd.DataFrame({
        'Score': [sc_row[f'part_{k}'] for k in SECTOR_PARTS],
        'Weight': [f'{v}%' for v in SECTOR_PARTS.values()],
        'Based on': [f"Median P/E {fmt(sc_row['median_pe'])}, {fmt(sc_row['pe_pct'], '{:.0f}')}th percentile of 10 years",
                     f"12-1 month return vs SPY {fmt(sc_row['mom_12_1'], '{:+.1f}')}%",
                     f"{fmt(sc_row['breadth_pct'], '{:.0f}')}% of its stocks above their 200-day average",
                     'Size-weighted average quality and moat score of its stocks',
                     f"Daily RSI {fmt(sc_row['rsi_daily'], '{:.0f}')}"]},
        index=list(SECTOR_PARTS)), width='stretch')
    with st.expander('How the sector score works'):
        st.markdown(SECTOR_SCORE_HELP)
    if sector_pe_hist is not None and sec in sector_pe_hist:
        scaled_line(sector_pe_hist[sec], 'Median P/E', height=220)

    members = stocks[stocks['sector'] == sec].copy()
    q = st.text_input('Search this sector', placeholder='Ticker or company name')
    show_all = st.toggle('Show all stocks in each group (default: top 10 by index weight)')
    if q:
        members = members[members.index.str.contains(q, case=False) | members['name'].str.contains(q, case=False)]
    w = members.get('index_weight_pct', pd.Series(0, index=members.index)).fillna(0)
    members['w'] = w
    order = members.groupby('sub_industry')['w'].sum().sort_values(ascending=False)
    st.caption('Grouped by GICS sub-industry, largest first. Click a ticker to open its technicals; the Back '
               'button there brings you back to this spot.')
    for sub in order.index:
        g = members[members['sub_industry'] == sub].sort_values('w', ascending=False)
        page_anchor(sub)
        st.markdown(f'**{sub}** · {len(g)} stocks · {order[sub]:.2f}% of the index')
        stock_table(g if show_all else g.head(10), key=f'sec_{sec}_{sub}', anchor=sub)
        st.divider()
    scroll_back()


INF = np.inf
PERF = {'Up': (0, INF), 'Up 10%+': (10, INF), 'Up 20%+': (20, INF), 'Up 30%+': (30, INF), 'Up 50%+': (50, INF),
        'Down': (-INF, 0), 'Down 10%+': (-INF, -10), 'Down 20%+': (-INF, -20), 'Down 30%+': (-INF, -30),
        'Down 50%+': (-INF, -50)}
GROWTH = {'Positive': (0, INF), 'Over 5%': (5, INF), 'Over 10%': (10, INF), 'Over 20%': (20, INF),
          'Over 30%': (30, INF), 'Negative': (-INF, 0)}
SMA = {'Price above': (0, INF), 'Price below': (-INF, 0), 'Price 10%+ above': (10, INF), 'Price 10%+ below': (-INF, -10)}
# Screener filters: (label, column, {option: (low, high)}). A stock passes when low <= value < high.
FILTERS = {
    'Descriptive': [
        ('Market value', 'market_cap_b', {'Mega (over 200B)': (200, INF), 'Large (50-200B)': (50, 200),
                                          'Mid-large (10-50B)': (10, 50), 'Under 10B': (0, 10), 'Over 50B': (50, INF)}),
        ('Dividend yield', 'div_yield_pct', {'None (0%)': (-INF, 0.05), 'Positive (over 0%)': (0.05, INF),
                                             'Over 1%': (1, INF), 'Over 2%': (2, INF), 'Over 3%': (3, INF),
                                             'Over 4%': (4, INF), 'Over 5%': (5, INF)}),
        ('Average volume (3 months)', 'avg_volume_m', {'Over 500K': (0.5, INF), 'Over 1M': (1, INF),
                                                       'Over 2M': (2, INF), 'Over 5M': (5, INF), 'Over 10M': (10, INF)}),
        ('Relative volume (10-day vs 3-month)', 'rel_volume', {'Over 1.5': (1.5, INF), 'Over 2': (2, INF),
                                                               'Under 0.75': (0, 0.75)}),
        ('Beta', 'beta', {'Under 0.5': (-INF, 0.5), 'Under 1': (-INF, 1), '0.5 to 1': (0.5, 1), '1 to 1.5': (1, 1.5),
                          'Over 1': (1, INF), 'Over 1.5': (1.5, INF), 'Over 2': (2, INF)}),
        ('Volatility (1 year)', 'volatility_pct', {'Under 20%': (-INF, 20), 'Under 30%': (-INF, 30),
                                                   'Over 40%': (40, INF), 'Over 60%': (60, INF)}),
    ],
    'Fundamental': [
        ('P/E', 'pe', {'Profitable (has a P/E)': (0, INF), 'Under 10': (0, 10), 'Under 15': (0, 15),
                       'Under 20': (0, 20), 'Under 25': (0, 25), '15 to 25': (15, 25), 'Over 30': (30, INF),
                       'Over 50': (50, INF)}),
        ('Price/sales', 'ps', {'Under 1': (0, 1), 'Under 2': (0, 2), 'Under 5': (0, 5), 'Over 5': (5, INF),
                               'Over 10': (10, INF)}),
        ('Price/book', 'pb', {'Under 1': (0, 1), 'Under 3': (0, 3), 'Under 5': (0, 5), 'Over 5': (5, INF)}),
        ('EV/EBITDA', 'ev_ebitda', {'Under 10': (0, 10), 'Under 15': (0, 15), 'Under 20': (0, 20), 'Over 20': (20, INF)}),
        ('Return on equity', 'roe_pct', {'Positive': (0, INF), 'Over 10%': (10, INF), 'Over 15%': (15, INF),
                                         'Over 20%': (20, INF), 'Over 30%': (30, INF), 'Negative': (-INF, 0)}),
        ('Gross margin', 'gross_margin_pct', {'Over 20%': (20, INF), 'Over 40%': (40, INF), 'Over 60%': (60, INF),
                                              'Over 80%': (80, INF)}),
        ('Operating margin', 'op_margin_pct', {'Positive': (0, INF), 'Over 10%': (10, INF), 'Over 20%': (20, INF),
                                               'Over 30%': (30, INF), 'Negative': (-INF, 0)}),
        ('Net margin', 'net_margin_pct', {'Positive': (0, INF), 'Over 10%': (10, INF), 'Over 20%': (20, INF),
                                          'Negative': (-INF, 0)}),
        ('Sales growth (last year)', 'sales_growth_1y', GROWTH),
        ('Sales growth (3-year average)', 'sales_cagr_3y', GROWTH),
        ('Earnings growth (last year)', 'earnings_growth_1y', GROWTH),
        ('Debt to equity', 'debt_to_equity', {'Under 0.1': (-INF, 0.1), 'Under 0.5': (-INF, 0.5),
                                              'Under 1': (-INF, 1), 'Over 1': (1, INF), 'Over 2': (2, INF)}),
        ('Net debt / EBITDA', 'net_debt_ebitda', {'Net cash (0 or less)': (-INF, 0.0001), 'Under 1': (-INF, 1),
                                                  'Under 2': (-INF, 2), 'Over 3': (3, INF)}),
        ('Interest coverage', 'interest_coverage', {'Over 5x': (5, INF), 'Over 10x': (10, INF), 'Under 3x': (-INF, 3)}),
    ],
    'Technical': [
        ('Performance: 1 week', 'ret_1w', PERF),
        ('Performance: 1 month', 'ret_1m', PERF),
        ('Performance: 3 months', 'ret_3m', PERF),
        ('Performance: 6 months', 'ret_6m', PERF),
        ('Performance: 1 year', 'ret_12m', PERF),
        ('Performance: year to date', 'ret_ytd', PERF),
        ('RSI (14, daily)', 'rsi_daily', {'Oversold (under 30)': (-INF, 30), 'Under 35': (-INF, 35),
                                          'Under 40': (-INF, 40), '40 to 60': (40, 60), 'Over 60': (60, INF),
                                          'Over 65': (65, INF), 'Overbought (over 70)': (70, INF)}),
        ('20-day average', 'vs_sma20', SMA),
        ('50-day average', 'vs_sma50', SMA),
        ('200-day average', 'vs_sma200', SMA),
        ('50-day vs 200-day average', 'sma50_vs_200', {'50-day above 200-day (golden cross)': (0, INF),
                                                       '50-day below 200-day (death cross)': (-INF, 0)}),
        ('52-week high', 'pct_from_52w_high', {'At a new high (within 1%)': (-1, INF), 'Within 5%': (-5, INF),
                                               '10%+ below': (-INF, -10), '20%+ below': (-INF, -20),
                                               '30%+ below': (-INF, -30), '50%+ below': (-INF, -50)}),
        ('52-week low', 'pct_above_52w_low', {'Within 5%': (-INF, 5), 'Within 10%': (-INF, 10),
                                              '20%+ above': (20, INF), '50%+ above': (50, INF),
                                              '100%+ above': (100, INF)}),
    ],
    'SectorGauge scores': [
        ('Composite score', 'composite_score', {'80+': (80, INF), '70+': (70, INF), '60+': (60, INF),
                                                'Under 40': (-INF, 40)}),
        ('Quality and moat score', 'quality_score', {'80+': (80, INF), '70+': (70, INF), '60+': (60, INF),
                                                     'Under 40': (-INF, 40)}),
        ('Valuation score', 'valuation_score', {'80+': (80, INF), '60+': (60, INF), 'Under 40': (-INF, 40)}),
        ('Technical score', 'technical_score', {'80+': (80, INF), '60+': (60, INF), 'Under 40': (-INF, 40)}),
        ('Safety score', 'safety_score', {'High (67+)': (66.5, INF), '60+': (60, INF), 'Low (under 34)': (-INF, 33.5)}),
    ],
}
SCREEN_KEYS = [f'flt_{col}' for grp in FILTERS.values() for _, col, _ in grp] + [
    'flt_sectors_off', 'flt_subs', 'flt_tags', 'flt_tiers', 'flt_hard_assets', 'flt_leader', 'flt_plan_oversold',
    'flt_plan_overbought', 'flt_plan_pe40', 'flt_plan_beta1', 'flt_plan_safety60', 'flt_plan_cov5']


def screen(df, f):
    """Apply the screener. f maps a column to its (low, high) range, plus a few named filters.
    Every filter is optional; a stock with missing data does not pass a filter on that data."""
    m = pd.Series(True, index=df.index)
    for col, (lo, hi) in f.get('ranges', {}).items():
        if col in df:
            v = pd.to_numeric(df[col], errors='coerce')
            m &= (v >= lo) & (v < hi)
    if f.get('sectors_off'):   m &= ~df['sector'].isin(f['sectors_off'])
    if f.get('subs'):          m &= df['sub_industry'].isin(f['subs'])
    if f.get('tags'):          m &= df['tags'].fillna('').apply(lambda t: any(x in t for x in f['tags']))
    if f.get('tiers'):         m &= df['tier'].isin(f['tiers'])
    if f.get('themes'):        m &= df['themes'].fillna('').apply(lambda t: any(x in t for x in f['themes']))
    if f.get('hard_assets') and 'moat_type' in df:      m &= df['moat_type'].fillna('') != ''
    if f.get('leader') and 'subindustry_leader' in df:  m &= df['subindustry_leader'] == True
    # The six filters named in the project plan
    if f.get('plan_oversold'):   m &= df['rsi_daily'] < 35
    if f.get('plan_overbought'): m &= df['rsi_daily'] > 65
    if f.get('plan_pe40'):       m &= df['pe_pct'] <= 40
    if f.get('plan_beta1'):      m &= df['beta'] < 1
    if f.get('plan_safety60'):   m &= df['safety_score'] >= 60
    if f.get('plan_cov5'):       m &= df['interest_coverage'] > 5
    return df[m.fillna(False)]


def _reset_screener():
    for k in SCREEN_KEYS + ['flt_themes']:
        ss.pop(k, None)


PRESETS = {
    'Quality at a fair price': ({'flt_quality_score': '70+', 'flt_pe': 'Under 25', 'flt_composite_score': '60+'},
                                'Strong businesses (quality 70+) at a P/E under 25 with a composite of 60+.'),
    'Beaten-down quality': ({'flt_quality_score': '70+', 'flt_pct_from_52w_high': '20%+ below', 'flt_rsi_daily': 'Under 40'},
                            'Quality 70+ stocks that are 20%+ below their 52-week high with RSI under 40.'),
    'Momentum leaders': ({'flt_technical_score': '80+', 'flt_vs_sma200': 'Price above',
                          'flt_sma50_vs_200': '50-day above 200-day (golden cross)'},
                         'Technical score 80+, in an uptrend above the 200-day average, golden cross.'),
    'Dividend income': ({'flt_div_yield_pct': 'Over 3%', 'flt_safety_score': '60+', 'flt_net_debt_ebitda': 'Under 2'},
                        'Yield over 3% with safety 60+ and manageable debt.'),
    'Low-risk defensives': ({'flt_beta': 'Under 1', 'flt_safety_score': 'High (67+)', 'flt_volatility_pct': 'Under 30%'},
                            'Beta under 1, high safety score and volatility under 30%.'),
    'Deep value': ({'flt_valuation_score': '80+', 'flt_pe': 'Profitable (has a P/E)'},
                   'Valuation score 80+ (cheap vs its own history and its peers), profitable.'),
    'Hard-to-replicate moats': ({'flt_hard_assets': True, 'flt_quality_score': '60+'},
                                'Hard-to-replicate assets (networks, permits, satellites) with quality 60+.'),
}


def _apply_preset(name):
    _reset_screener()
    ss.update(PRESETS[name][0])


def page_screener():
    st.title('Screener')
    st.caption('Set any filters you like; everything is optional. Mark stocks Interested, Not interested or Short '
               'watch in the results. Price filters use daily prices as of '
               f'{stock_close.index.max():%b %d, %Y}.')
    f = {'ranges': {}}
    c = st.columns([2, 2, 1])
    f['sectors_off'] = c[0].multiselect('Switch sectors off', list(SECTOR_ETFS), key='flt_sectors_off')
    f['subs'] = c[1].multiselect('Only these sub-industries', sorted(stocks['sub_industry'].dropna().unique()),
                                 key='flt_subs')
    c[2].button('Reset all filters', on_click=_reset_screener)
    st.markdown('**One-click presets**')
    pc = st.columns(len(PRESETS))
    active = [n for n, (vals, _) in PRESETS.items() if all(ss.get(k) == v for k, v in vals.items())]
    for col, (name, (_, desc)) in zip(pc, PRESETS.items()):
        col.button(name, key=f'preset_{name}', on_click=_apply_preset, args=(name,), help=desc,
                   type='primary' if name in active else 'secondary', width='stretch')
    if active:
        st.caption(f'Preset on: **{active[0]}** ({PRESETS[active[0]][1]}) Change any filter below to adjust it, '
                   'or press Reset all filters.')
    unavailable = []
    tabs = st.tabs(list(FILTERS) + ['Signals, moat and themes', 'Plan filters'])
    for tab, (group, items) in zip(tabs, FILTERS.items()):
        with tab:
            cols = st.columns(4)
            for i, (label, col, opts) in enumerate(items):
                if col not in stocks:
                    unavailable.append(label)
                    continue
                pick = cols[i % 4].selectbox(label, ['Any'] + list(opts), key=f'flt_{col}')
                if pick != 'Any':
                    f['ranges'][col] = opts[pick]
    with tabs[-2]:
        c = st.columns(3)
        f['tags'] = c[0].multiselect('Signal tags', ['Oversold', 'Overbought', 'Building momentum',
                                                     'High volume at lows', '4-hour RSI recovering'], key='flt_tags')
        f['tiers'] = c[1].multiselect('Valuation tier', ['Deep value', 'Below average', 'Fair', 'Above average', 'Rich'],
                                      key='flt_tiers')
        f['hard_assets'] = c[2].toggle('Hard-to-replicate assets only', key='flt_hard_assets')
        f['leader'] = c[2].toggle('Largest in its sub-industry only', key='flt_leader')
        f['themes'] = st.multiselect('Themes (a hand-made list, see Method)', list(THEMES), key='flt_themes')
    with tabs[-1]:
        st.caption('The six filters named in the original project plan.')
        c = st.columns(3)
        f['plan_oversold'] = c[0].toggle('Only oversold (RSI below 35)', key='flt_plan_oversold')
        f['plan_overbought'] = c[0].toggle('Only overbought (RSI above 65)', key='flt_plan_overbought')
        f['plan_pe40'] = c[1].toggle('P/E in bottom 40% of its own history', key='flt_plan_pe40')
        f['plan_beta1'] = c[1].toggle('Beta below 1', key='flt_plan_beta1')
        f['plan_safety60'] = c[2].toggle('Safety score 60 or higher', key='flt_plan_safety60')
        f['plan_cov5'] = c[2].toggle('Interest coverage above 5x', key='flt_plan_cov5')
    if unavailable:
        st.caption('Not available until the updated data file is uploaded: ' + ', '.join(unavailable))

    res = screen(stocks, f).sort_values('composite_score', ascending=False)
    n_active = len(f['ranges']) + sum(bool(f.get(k)) for k in f if k != 'ranges')
    c = st.columns(2)
    c[0].metric('Stocks matching', f'{len(res)} of {len(stocks)}')
    c[1].metric('Filters on', n_active)
    st.caption(f'{len(stocks)} tickers = 500 companies; Alphabet, Fox and News Corp each have two share classes.')
    sig = abs(hash((tuple(res.index), repr(sorted(f['ranges'].items())), repr(sorted((k, str(v)) for k, v in f.items()
                                                                                     if k != 'ranges'))))) % 10**8
    notes = {'All results': 'every stock that passes your filters',
             'Beaten down': 'RSI below 40 and at least 15% under the 52-week high',
             'In between': 'neither beaten down nor overextended',
             'Overextended': 'RSI above 60 and within 5% of the 52-week high'}
    counts = {g: (len(res) if g == 'All results' else int((res['screener_group'] == g).sum())) for g in notes}
    grp = 'All results'
    if st.toggle('Split results by beaten down / in between / overextended', key='flt_split'):
        grp = st.radio('Show', list(notes)[1:], horizontal=True, key='flt_view',
                       format_func=lambda g: f'{g} ({counts[g]})')
        st.caption(notes[grp])
    g = res if grp == 'All results' else res[res['screener_group'] == grp]
    list_editor(g, key=f'ed_{grp}_{sig}')
    st.selectbox('Open a stock from these results', [f'{t} — {n}' for t, n in zip(res.index, res['name'])],
                 index=None, key='screen_open',
                 on_change=lambda: ss.get('screen_open') and open_stock(ss.screen_open.split(' — ')[0]))


FACTORS = {'yield_10y': ('10-year Treasury yield', ['any', 'lower', 'same', 'higher']),
           'fed': ('Fed interest rate', ['any', 'cutting', 'holding', 'raising']),
           'inflation': ('Inflation', ['any', 'lower', 'same', 'higher']),
           'oil': ('Oil price', ['any', 'lower', 'same', 'higher']),
           'growth': ('Economy (jobs and growth)', ['any', 'faster', 'same', 'slowing']),
           'geopolitical': ('Geopolitical conflict', ['any', 'lower', 'same', 'higher'])}
CHOICE_LABEL = {'any': 'Any', 'lower': 'Lower', 'same': 'About the same', 'higher': 'Higher',
                'cutting': 'Cutting', 'holding': 'Holding steady', 'raising': 'Raising',
                'slowing': 'Slowing', 'faster': 'Speeding up'}
DIRECTION = {'higher': 1, 'lower': -1, 'same': 0, 'any': 0, 'slowing': 1, 'faster': -1,
             'raising': 1, 'cutting': -1, 'holding': 0}


FACTOR_HELP = {
    'fed': 'The Fed funds rate (FRED). "Cutting" means the Fed lowered it by half a percent or more over the next '
           '12 months (for example, from 4.5% to 3.75%); "raising" means it rose by that much; otherwise "holding".',
    'yield_10y': 'The 10-year U.S. Treasury yield (FRED). "Higher" means it rose by more than half a percent over the '
                 'next 12 months (for example, from 4.0% to 4.6%); "lower" means it fell by more than that; '
                 'anything in between is "same".',
    'inflation': 'The 12-month CPI inflation rate (FRED). "Higher" means the inflation rate itself rose by more than '
                 '1% over the next 12 months (for example, from 3.0% to 4.2%); "lower" means it fell by more than 1%.',
    'oil': 'The price of WTI crude oil (FRED). "Higher" means up 20% or more over the next 12 months; "lower" means '
           'down 20% or more.',
    'geopolitical': 'The Caldara-Iacoviello Geopolitical Risk Index, which counts newspaper articles about wars, '
                    'terrorism and military tension. "Higher" means its average over the next 12 months was at least '
                    '15% above the previous 12 months; "lower" means at least 15% below.',
    'growth': 'Is the economy speeding up or slowing down? Measured by the unemployment rate (FRED), the most reliable '
              'monthly sign of growth. "Slowing" means unemployment rose by half a percent or more over the next 12 '
              'months (for example, from 4.0% to 4.5%), which usually means a slowdown or recession; "speeding up" '
              'means it fell by that much as companies hired.',
    'policy_uncertainty': 'The Economic Policy Uncertainty Index (Baker, Bloom and Davis) measures how often major '
                          'newspapers write about uncertainty over taxes, regulation, trade, government spending and '
                          'the Fed. It spiked around the 2008 financial crisis, the 2011 debt-ceiling fight, the 2016 '
                          'election and Brexit, and the 2020 pandemic. "Higher" means its 12-month average rose at '
                          'least 15% versus the year before; "lower" means it fell at least 15%.',
}


def episodes(months):
    """Group back-to-back matching months into separate episodes (one stretch of history = one episode)."""
    months = pd.DatetimeIndex(sorted(months))
    if not len(months):
        return []
    m = months.year * 12 + months.month
    ids = np.cumsum(np.r_[True, np.diff(m) != 1])
    return [months[ids == i] for i in np.unique(ids)]


def episode_label(e):
    return f'{e[0]:%b %Y}' if len(e) == 1 else f'{e[0]:%b %Y} – {e[-1]:%b %Y}'


def closest_outlook(outlook):
    """If no past period matches every choice, relax the fewest choices (back to 'any') that gives the most
    past periods. Returns (outlook used, list of relaxed factors)."""
    active = [k for k, v in outlook.items() if v != 'any']
    if episodes(match_months(outlook)) or not active:
        return outlook, []
    from itertools import combinations
    for n_drop in range(1, len(active)):
        best = None
        for drop in combinations(active, n_drop):
            trial = {k: ('any' if k in drop else v) for k, v in outlook.items()}
            n_eps = len(episodes(match_months(trial)))
            if n_eps and (best is None or n_eps > best[0]):
                best = (n_eps, trial, list(drop))
        if best:
            return best[1], best[2]
    return outlook, []


def run_scenario(outlook, min_eps=3):
    """Average each sector's 12-month return vs SPY within each past episode, then across episodes (each counts once)."""
    eps = episodes(match_months(outlook))
    if not eps:
        return pd.DataFrame(), 0, [], ''
    per = pd.DataFrame({i: fwd_rel.loc[e].mean() for i, e in enumerate(eps)}).T
    have = per.notna().sum()
    table = pd.DataFrame({'Average vs SPY (%)': per.mean().round(1),
                          'Beat SPY in': per.gt(0).sum().astype(int).astype(str) + ' of ' + have.astype(str) + ' periods'})
    table.index = [ETF_SECTOR.get(e, e) for e in table.index]
    warn = (f'Only {len(eps)} past period{"s" if len(eps) != 1 else ""} match. Treat this as a weak signal.'
            if len(eps) < min_eps else '')
    return table.sort_values('Average vs SPY (%)', ascending=False), len(eps), eps, warn


FACTOR_SHORT = {'fed': 'Fed rate', 'yield_10y': '10-yr yield', 'inflation': 'Inflation', 'oil': 'Oil', 'geopolitical': 'Geopolitical risk',
                'growth': 'Growth', 'policy_uncertainty': 'Policy uncertainty'}


def match_months(outlook):
    m = pd.Series(True, index=states.index)
    for k, v in outlook.items():
        if v != 'any':
            m &= states[k] == v
    return states.index[m.fillna(False)].intersection(fwd_rel.index)


@st.cache_data(show_spinner=False)
def single_factor_history():
    """Average 12-month return vs SPY for each sector, one factor and direction at a time."""
    cols, counts = {}, {}
    for k, (label, opts) in FACTORS.items():
        for v in opts:
            if v in ('any', 'same', 'holding'):
                continue
            eps = episodes(match_months({k: v}))
            name = f'{FACTOR_SHORT[k]} {CHOICE_LABEL.get(v, v).lower()}'
            cols[name] = (pd.DataFrame({i: fwd_rel.loc[e].mean() for i, e in enumerate(eps)}).T.mean()
                          if eps else pd.Series(np.nan, index=fwd_rel.columns))
            counts[name] = len(eps)
    t = pd.DataFrame(cols)
    t.index = [ETF_SECTOR.get(e, e) for e in t.index]
    return t.round(1), counts


def outlook_selectors(store, prefix):
    """Six outlook dropdowns. Each choice is saved the moment it is picked and every dropdown is rebuilt from
    the saved choices, so changing one never resets another."""
    saved = ss.setdefault(store, {k: 'any' for k in FACTORS})
    for k in FACTORS:
        saved.setdefault(k, 'any')

    def _save(k):
        saved[k] = ss[f'{prefix}_{k}']

    def _reset():
        for k in FACTORS:
            saved[k] = 'any'
            ss.pop(f'{prefix}_{k}', None)

    cols = st.columns(3)
    for i, (k, (label, opts)) in enumerate(FACTORS.items()):
        cur = saved[k] if saved[k] in opts else 'any'
        cols[i % 3].selectbox(label, opts, index=opts.index(cur), key=f'{prefix}_{k}', on_change=_save,
                              args=(k,), help=FACTOR_HELP[k], format_func=lambda v: CHOICE_LABEL.get(v, v))
    st.button('Reset all to "any"', key=f'{prefix}_reset', on_click=_reset)
    return {k: saved[k] for k in FACTORS}


def page_scenarios():
    st.title('Scenarios')
    st.caption(SCENARIO_DISCLAIMER)
    st.caption('Set your outlook for the next 12 months; leave a factor on "any" to ignore it. SectorGauge finds the '
               'times since 1999 when that actually happened and shows how each sector did over the following year '
               'compared with SPY. Hover the ? next to a factor to see exactly how it is measured.')
    outlook = outlook_selectors('scenario', 'scn')
    chosen = any(v != 'any' for v in outlook.values())
    used, relaxed = closest_outlook(outlook) if chosen else (outlook, [])
    if relaxed:
        st.info('No past period matched all of your choices, so this shows the **closest match**: it ignores '
                + ' and '.join(f"**{FACTORS[k][0].lower()} ({CHOICE_LABEL.get(outlook[k], outlook[k]).lower()})**"
                               for k in relaxed)
                + ', which almost never happened together with your other choices.')
    table, n, eps, warn = run_scenario(used) if chosen else (pd.DataFrame(), 0, [], '')
    if chosen and n:
        st.caption(f'Based on {n} separate past period{"s" if n != 1 else ""} when this happened.')

    # Do these moves usually happen together?
    active = {k: v for k, v in outlook.items() if v not in ('any', 'same', 'holding')}
    if len(active) >= 2:
        notes = []
        items = list(active.items())
        for i in range(len(items)):
            for j in range(len(items)):
                if i == j:
                    continue
                (ka, va), (kb, vb) = items[i], items[j]
                base = states[states[ka] == va]
                if len(base) and kb in base:
                    share = (base[kb] == vb).mean() * 100
                    notes.append((share, f'When **{FACTOR_SHORT[ka].lower()} was {va}**, '
                                         f'{FACTOR_SHORT[kb].lower()} was also {vb} in **{share:.0f}%** of those months.'))
        notes = sorted(set(notes))
        if notes and notes[0][0] < 15:
            st.warning('**Unusual combination:** ' + notes[0][1].replace('**', '') + ' These moves rarely happen '
                       'together, so few past periods match. Consider leaving one of them on "any".')

    if not chosen:
        st.info('Pick at least one factor above to see how sectors did in similar past periods. The table at the '
                'bottom of this page shows each factor on its own.')
    elif n == 0:
        st.error('No past period matches this exact combination. Set fewer factors to "any".')
    else:
        if warn:
            st.warning(warn)
        fig = px.bar(table.reset_index().rename(columns={'index': 'Sector'}).sort_values('Average vs SPY (%)'),
                     x='Average vs SPY (%)', y='Sector', orientation='h', height=380,
                     color='Average vs SPY (%)', color_continuous_scale='RdYlGn', color_continuous_midpoint=0)
        fig.update_layout(coloraxis_showscale=False, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width='stretch')
        st.dataframe(table, width='stretch')
        spy_m = etf['SPY'].resample('ME').last()
        spy_f = (spy_m.shift(-12) / spy_m - 1) * 100
        rows = []
        for e in eps:
            r_ = fwd_rel.loc[e].mean().dropna()
            r_.index = [ETF_SECTOR.get(x, x) for x in r_.index]
            rows.append({'When it happened': episode_label(e),
                         'SPY over the next 12 months (%)': round(spy_f.reindex(e).mean(), 1),
                         'Best sector vs SPY': f'{r_.idxmax()} ({r_.max():+.1f}%)' if len(r_) else '—',
                         'Worst sector vs SPY': f'{r_.idxmin()} ({r_.min():+.1f}%)' if len(r_) else '—'})
        with st.expander(f'See the {n} past periods behind this result'):
            st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')

    if active and macro_betas is not None:
        exp = st.expander('Stocks most affected by this outlook')
        exp.caption('From each stock\'s monthly sensitivity to the factors since 2007, after removing the overall '
                   'market\'s effect. Higher = historically helped by these moves.')
        cols_b = {k: ('growth_unemp' if k == 'growth' else k) for k in active}
        s_ = sum(DIRECTION[v] * macro_betas[cols_b[k]] for k, v in active.items() if cols_b[k] in macro_betas)
        s_ = pd.Series(s_, index=macro_betas.index).dropna().sort_values(ascending=False)
        names = stocks['name'].reindex(s_.index)
        c = exp.columns(2)
        for col, title, part in [(c[0], 'Historically helped', s_.head(10)), (c[1], 'Historically hurt', s_.tail(10))]:
            col.markdown(f'**{title}** (click a row to open)')
            k = f"sens_{title}_{ss.get('ed_n', 0)}"
            col.dataframe(pd.DataFrame({'Ticker': part.index, 'Name': names.reindex(part.index).values,
                                        'Sensitivity': part.round(2).values}),
                          key=k, hide_index=True, width='stretch', selection_mode='single-row',
                          on_select=partial(_table_select, k, list(part.index)))

    with st.expander('What history says, one factor at a time'):
        st.caption('Each column is one move over a 12-month period since 1999, with the number of separate past '
                   'periods behind it. Each cell is the sector\'s average 12-month return minus SPY (green = beat SPY). '
                   'Use it to check your instincts, for example "when oil rises, energy outperforms."')
        hist, counts = single_factor_history()
        hist.columns = [f'{c} ({counts[c]} periods)' for c in hist.columns]
        fig = px.imshow(hist, text_auto='.1f', color_continuous_scale='RdYlGn', color_continuous_midpoint=0,
                        aspect='auto', height=520)
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False)
        fig.update_xaxes(tickangle=-35)
        st.plotly_chart(fig, width='stretch')

    with st.expander('How sectors move together, and how they held up in crashes'):
        fig = px.imshow(corr, text_auto='.2f', color_continuous_scale='RdBu_r', zmin=-1, zmax=1, aspect='auto',
                        height=520)
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width='stretch')
        st.caption('Correlation of monthly returns over the last 5 years. Lower numbers mean two sectors move more '
                   'independently, which helps diversification.')
        st.markdown('**Worst peak-to-trough fall in each crash (%)**')
        st.dataframe(sector_crash, width='stretch')


def diversification(holdings, w, groups, prices):
    """0-100 diversification score from 4 parts, plus plain-English reasons for what drags it down.
    groups = sector (stocks) or 'Other: <type>' (bonds, gold, ...)."""
    n = len(holdings)
    sec_w = w.groupby(groups.reindex(holdings)).sum() * 100
    parts = {'Number of holdings': min(100.0, n / 20 * 100),
             'Largest sector weight': lin(sec_w.max(), 60, 25),
             'Largest single-holding weight': lin(w.max() * 100, 25, 5)}
    rets = prices[[h for h in holdings if h in prices]].iloc[-756:].pct_change(fill_method=None)
    avg_corr = np.nan
    if rets.shape[1] >= 2:
        cm = rets.corr().values
        avg_corr = np.nanmean(cm[np.triu_indices_from(cm, k=1)])
        parts['Average correlation between holdings'] = lin(avg_corr, 0.8, 0.3)
    score = round(np.mean(list(parts.values())))
    reasons = {'Number of holdings': f'Only {n} holdings; about 20-30 removes most single-company risk.',
               'Largest sector weight': f'{sec_w.idxmax()} is {sec_w.max():.0f}% of the basket.',
               'Largest single-holding weight': f'Largest position is {w.max() * 100:.0f}% of the basket.',
               'Average correlation between holdings': f'Holdings move together (average correlation {avg_corr:.2f}).'}
    drags = [reasons[k] for k, v in parts.items() if v < 60]
    return score, parts, drags, sec_w


def basket_weights(holdings):
    """Holdings with a Target % keep it; the rest share what is left (high conviction counts double)."""
    tg = {t: float(ss.target[t]) for t in holdings if pd.notna(ss.target.get(t)) and float(ss.target[t]) >= 0}
    auto = [t for t in holdings if t not in tg]
    pinned = sum(tg.values())
    note = ''
    if pinned > 100 or (pinned > 0 and not auto):
        scale = 100 / pinned if pinned else 0
        if pinned > 100:
            note = f'Your targets add up to {pinned:.0f}%, so they were scaled down to fit 100%.'
        elif pinned < 100:
            note = f'Your targets add up to {pinned:.0f}% and every holding has one, so they were scaled up to 100%.'
        w = {t: v * scale for t, v in tg.items()}
        w.update({t: 0.0 for t in auto})
    else:
        rest = 100 - pinned
        mult = {t: 2.0 if ss.conviction.get(t) else 1.0 for t in auto}
        tot = sum(mult.values()) or 1
        w = dict(tg)
        w.update({t: rest * m / tot for t, m in mult.items()})
    return pd.Series(w).reindex(holdings).fillna(0) / 100, note


def backtest_stats(r, rf):
    curve = (1 + r).cumprod()
    years = len(r) / 252
    ann = curve.iloc[-1] ** (1 / years) - 1
    vol = r.std() * np.sqrt(252)
    return {'Annual return %': ann * 100, 'Volatility %': vol * 100,
            'Sharpe ratio': (ann - rf) / vol if vol else np.nan,
            'Max drawdown %': (curve / curve.cummax() - 1).min() * 100}, curve


def page_basket():
    st.title('My Basket')
    st.caption('Your three lists. The Interested list (stocks plus any other investments you add) is the basket '
               'used for weights, diversification and the backtest.')
    ss.setdefault('alt_hold', [])
    ss.setdefault('target', {})

    def _quick_add():
        for t in ss.get('quick_add', []):
            ss.choice[t] = 'Interested'
        ss.quick_add = []

    def _alt_add():
        for t in ss.get('alt_add', []):
            if t not in ss.alt_hold:
                ss.alt_hold.append(t)
        ss.alt_add = []
    c = st.columns([2, 2, 2])
    c[0].multiselect('Quick add stocks', list(stocks.index), key='quick_add', on_change=_quick_add,
                     placeholder='Type tickers')
    c[1].multiselect('Add other investments', list(ALTS), key='alt_add', on_change=_alt_add,
                     format_func=lambda t: f'{t} — {ALTS[t][0]}', placeholder='Bonds, gold, Bitcoin...')
    up = c[2].file_uploader('Load a saved basket (CSV from Export)', type='csv', key=f"imp_{ss.get('imp_n', 0)}")
    if up is not None:
        try:
            saved = pd.read_csv(up, index_col=0)
            n_loaded = 0
            for t, row in saved.iterrows():
                tgt = row.get('target_pct', np.nan)
                if t in stocks.index and row.get('list') in LISTS:
                    ss.choice[t] = row['list']
                elif t in ALTS and t not in ss.alt_hold:
                    ss.alt_hold.append(t)
                else:
                    continue
                ss.conviction[t] = str(row.get('high_conviction', False)).lower() == 'true'
                if pd.notna(tgt):
                    ss.target[t] = float(tgt)
                n_loaded += 1
            ss.imp_n = ss.get('imp_n', 0) + 1
            ss.import_msg = f'Loaded {n_loaded} holdings from your file.'
            st.rerun()
        except Exception:
            st.error('Could not read that file. Use a CSV made with the Export button.')
    if ss.get('import_msg'):
        st.success(ss.pop('import_msg'))

    for name in LISTS[1:]:
        members = [t for t, v in ss.choice.items() if v == name]
        with st.expander(f'{name} — {len(members)} stocks'):
            if members:
                d = stocks.loc[members]
                k = f"lst_{name}_{ss.get('ed_n', 0)}"
                st.dataframe(pd.DataFrame({'Ticker': members, 'Name': d['name'].values,
                                           'Composite': d['composite_score'].values,
                                           'Reasons': np.where(name == 'Short watch', d['cons'], d['pros'])}),
                             key=k, hide_index=True, width='stretch', selection_mode='single-row',
                             on_select=partial(_table_select, k, members))
                st.caption('Click a row to open the stock page.')

    stock_hold = [t for t, v in ss.choice.items() if v == 'Interested' and t in stocks.index]
    alt_hold = [t for t in ss.alt_hold if t in ALTS]
    hold = stock_hold + alt_hold
    st.subheader(f'Interested — {len(stock_hold)} stocks, {len(alt_hold)} other investments')
    if not hold:
        st.info('Add stocks from the Screener, a sector page, a stock page or the quick-add box above, and other '
                'investments from the box above or the Other investments page.')
        return

    # Prices for everything in the basket (stocks: saved daily history; others: live daily history)
    prices = stock_close.copy()
    altp = alt_prices() if alt_hold else None
    if altp is not None:
        prices = prices.join(altp[[t for t in alt_hold if t in altp]].reindex(prices.index, method='ffill'))
    spy_r_all = etf['SPY'].reindex(prices.index).pct_change(fill_method=None)

    def alt_beta(t):
        if t not in prices:
            return np.nan
        r_ = pd.concat([prices[t].pct_change(fill_method=None), spy_r_all], axis=1).iloc[-756:].dropna()
        return r_.cov().iloc[0, 1] / r_.iloc[:, 1].var() if len(r_) > 250 else np.nan

    info = pd.DataFrame(index=hold)
    info['name'] = [stocks.loc[t, 'name'] if t in stocks.index else ALTS[t][0] for t in hold]
    info['group'] = [stocks.loc[t, 'sector'] if t in stocks.index else f'Other: {ALTS[t][1]}' for t in hold]
    info['beta'] = [stocks.loc[t, 'beta'] if t in stocks.index else alt_beta(t) for t in hold]
    info['composite'] = [stocks.loc[t, 'composite_score'] if t in stocks.index else np.nan for t in hold]
    info['safety'] = [stocks.loc[t, 'safety_score'] if t in stocks.index else np.nan for t in hold]
    info['why'] = [stocks.loc[t, 'pros'] if t in stocks.index else ALTS[t][2].split('. ')[0] + '.' for t in hold]

    st.caption('**Setting weights:** type a **Target %** for any holding to lock it (for example, Lennar 10). '
               'Holdings left blank share whatever is left, and **High conviction** gives one of them double '
               'the share. Tick **Open** to see a stock\'s page; its Back button returns you here.')
    link_buttons(stock_hold, key='lnk_interested')
    bkey = f"basket_{abs(hash(tuple(hold))) % 10**8}_{ss.get('ed_n', 0)}"
    ed = st.data_editor(pd.DataFrame({
        'Open': [False] * len(hold),
        'Ticker': hold, 'Name': info['name'].values, 'Sector / type': info['group'].values,
        'Target %': [ss.target.get(t, np.nan) for t in hold],
        'High conviction': [ss.conviction.get(t, False) for t in hold],
        'Composite': info['composite'].values, 'Safety': info['safety'].values,
        'Why': info['why'].values, 'Remove': [False] * len(hold)}),
        key=bkey, hide_index=True, width='stretch', on_change=partial(_editor_open, bkey, stock_hold + [None] * len(alt_hold)),
        disabled=['Ticker', 'Name', 'Sector / type', 'Composite', 'Safety', 'Why'],
        column_config={'Open': st.column_config.CheckboxColumn(width='small'),
                       'Target %': st.column_config.NumberColumn(min_value=0, max_value=100, step=0.5, format='%.1f',
                                                                 help='Leave blank for automatic'),
                       'High conviction': st.column_config.CheckboxColumn(help='Gets double the automatic share')})
    for _, r in ed.iterrows():
        t = r['Ticker']
        ss.conviction[t] = bool(r['High conviction'])
        if pd.notna(r['Target %']):
            ss.target[t] = float(r['Target %'])
        else:
            ss.target.pop(t, None)
        if r['Remove']:
            ss.choice.pop(t, None)
            if t in ss.alt_hold:
                ss.alt_hold.remove(t)
            ss.target.pop(t, None)
            st.rerun()

    w, note = basket_weights(hold)
    if note:
        st.warning(note)
    wt = pd.DataFrame({'Name': info['name'], 'Weight %': (w * 100).round(1),
                       'Set by': ['your target' if t in ss.target else ('auto, high conviction' if ss.conviction.get(t)
                                                                       else 'automatic') for t in hold]})
    st.markdown('**Final weights**')
    st.dataframe(wt.sort_values('Weight %', ascending=False), width='stretch')

    b_ok = info['beta'].notna()
    beta = (w[b_ok] * info.loc[b_ok, 'beta']).sum() / w[b_ok].sum() if w[b_ok].sum() else np.nan
    score, parts, drags, sec_w = diversification(hold, w, info['group'], prices)
    c = st.columns(4)
    c[0].metric('Holdings', len(hold))
    c[1].metric('Basket beta', fmt(beta, '{:.2f}'))
    c[2].metric('Largest sector or type', f'{sec_w.idxmax()} ({sec_w.max():.0f}%)')
    c[3].metric('Diversification score', f'{score} / 100')
    if len(hold) < 15:
        st.warning(f'Only {len(hold)} holdings. About 20 is the suggested minimum.')
    if sec_w.max() > 40:
        st.warning(f'{sec_w.max():.0f}% is in {sec_w.idxmax()}, more than 40% in one group.')
    if drags:
        st.markdown('**What drags the diversification score down:**\n' + '\n'.join(f'- {x}' for x in drags))
    with st.expander('How the diversification score is built'):
        st.dataframe(pd.DataFrame({'Part': list(parts), 'Score': [round(v) for v in parts.values()]}),
                     hide_index=True, width='content')

    st.subheader('Backtest against SPY')
    years = st.radio('Period', [3, 5, 10], index=1, horizontal=True, format_func=lambda y: f'{y} years')
    start = prices.index.max() - pd.DateOffset(years=years)
    r = prices.loc[start:, [h for h in hold if h in prices]].pct_change(fill_method=None).iloc[1:]
    ww = w.reindex(r.columns)
    port = (r.fillna(0) * ww).sum(axis=1) / r.notna().mul(ww).sum(axis=1)
    spy_r = etf['SPY'].reindex(r.index).pct_change(fill_method=None).fillna(0)
    ff = macro_series()[0]['Fed funds rate']
    rf = ff[ff.index >= start].mean() / 100 if len(ff) else 0.0
    rf = 0.0 if pd.isna(rf) else rf
    s_p, curve_p = backtest_stats(port.fillna(0), rf)
    s_s, curve_s = backtest_stats(spy_r, rf)
    st.dataframe(pd.DataFrame({'Basket': s_p, 'SPY': s_s}).round(2), width='content')
    st.line_chart(pd.DataFrame({'Basket': curve_p, 'SPY': curve_s}), height=300)
    st.caption('Weights are held constant (rebalanced daily). A holding with a shorter history (for example, '
               'Bitcoin before 2014) only counts from when its prices start. Survivorship bias: the backtest uses '
               'stocks that are in the S&P 500 today, so past results look better than they would have in real '
               'time. Sharpe ratio uses the average fed funds rate as the risk-free rate.')

    rows = []
    for t in list(ss.choice) + alt_hold:
        is_stock = t in stocks.index
        if not is_stock and t not in ALTS:
            continue
        rows.append({'ticker': t, 'list': ss.choice.get(t, 'Interested'),
                     'type': 'Stock' if is_stock else 'Other investment',
                     'name': stocks.loc[t, 'name'] if is_stock else ALTS[t][0],
                     'sector_or_type': stocks.loc[t, 'sector'] if is_stock else ALTS[t][1],
                     'weight_pct': round(float(w.get(t, 0)) * 100, 2),
                     'target_pct': ss.target.get(t, np.nan),
                     'high_conviction': bool(ss.conviction.get(t, False)),
                     'composite_score': stocks.loc[t, 'composite_score'] if is_stock else np.nan,
                     'safety_score': stocks.loc[t, 'safety_score'] if is_stock else np.nan,
                     'pros': stocks.loc[t, 'pros'] if is_stock else '', 'cons': stocks.loc[t, 'cons'] if is_stock else ''})
    export = pd.DataFrame(rows).set_index('ticker')
    st.caption('Your lists are not saved when you close the site. Export them, then load the file next time.')
    st.download_button('Export basket as CSV', export.to_csv().encode(), 'sectorgauge_basket.csv', 'text/csv')


# ----------------------------------------------------------------------------------------------
# Other investments (beyond S&P 500 stocks)
# ----------------------------------------------------------------------------------------------
ALTS = {
    'IEF': ('7-10 year U.S. Treasury bonds', 'Bonds',
            'A fund of U.S. government bonds maturing in 7-10 years, the closest fund to "the 10-year Treasury." '
            'Pays interest and usually rises when interest rates fall. Often steadies a portfolio when stocks fall '
            'because of a recession, but not when inflation is the problem (as in 2022).'),
    'TLT': ('20+ year U.S. Treasury bonds', 'Bonds',
            'Long-term government bonds. Much more sensitive to interest rates than IEF: a 1% move in long yields '
            'moves the price roughly 15-18% the other way.'),
    'TIP': ('Inflation-protected Treasuries (TIPS)', 'Bonds',
            'Government bonds whose value is adjusted up with consumer prices, so they hold value better when '
            'inflation runs hot.'),
    'BIL': ('1-3 month Treasury bills (cash)', 'Cash',
            'Very short-term government debt: the closest thing to cash that earns the current short-term interest '
            'rate, with almost no price swings.'),
    'GLD': ('Gold', 'Precious metals',
            'Tracks the price of gold. No income, but historically a hedge against currency weakness, crises and '
            'geopolitical stress; often moves differently from stocks.'),
    'SLV': ('Silver', 'Precious metals',
            'Tracks the price of silver. Part precious metal, part industrial metal (solar panels, electronics), so '
            'it swings much more than gold.'),
    'USO': ('Crude oil', 'Commodities',
            'Tracks oil futures. Useful to express a view on oil, but futures roll costs can make long-term returns '
            'lag the oil price itself.'),
    'DBC': ('Broad commodities', 'Commodities',
            'A basket of energy, metals and farm commodity futures. Historically one of the better performers when '
            'inflation is rising.'),
    'BTC-USD': ('Bitcoin', 'Crypto',
                'The largest cryptocurrency, priced in U.S. dollars and trading 7 days a week. Extremely volatile, '
                'with drops of 50-80% in the past; a speculative position, not a hedge with a long track record.'),
}


@st.cache_data(ttl=86400, show_spinner='Fetching prices for other investments...')
def alt_prices():
    try:
        d = yf.download(list(ALTS) + ['SPY'], period='max', auto_adjust=True, progress=False)['Close']
        d.index = pd.to_datetime(d.index).tz_localize(None) if d.index.tz is not None else pd.to_datetime(d.index)
        return d.sort_index()
    except Exception:
        return None


def alt_scenario(months):
    px_ = alt_prices()
    if px_ is None or not len(months):
        return None
    mth = px_.resample('ME').last()
    spy_f = mth['SPY'].shift(-12) / mth['SPY'] - 1
    rows = {}
    for t, (name, _, _) in ALTS.items():
        if t not in mth:
            continue
        rel = ((mth[t].shift(-12) / mth[t] - 1) - spy_f) * 100
        per = pd.Series([rel.reindex(e).mean() for e in episodes(months)]).dropna()
        if len(per):
            rows[name] = {'Average vs SPY (%)': per.mean(), 'Beat SPY in': f'{(per > 0).sum()} of {len(per)} periods'}
    return pd.DataFrame(rows).T.sort_values('Average vs SPY (%)', ascending=False).round(1) if rows else None


def page_alternatives():
    st.title('Other investments')
    st.caption('Beyond S&P 500 stocks: government bonds, cash, gold, silver, commodities and Bitcoin, through '
               'widely traded funds. Prices refresh once a day from Yahoo Finance. ' + DISCLAIMER)
    px_ = alt_prices()
    if px_ is None:
        st.error('Prices for other investments are unavailable right now. Try again later.')
        return
    spy = px_['SPY'].dropna()
    rows = []
    for t, (name, kind, _) in ALTS.items():
        if t not in px_:
            continue
        p = px_[t].dropna()
        if len(p) < 30:
            continue
        end = p.index.max()
        def ret(off):
            a = p.asof(end - off)
            return (p.iloc[-1] / a - 1) * 100 if pd.notna(a) else np.nan
        five = p.asof(end - pd.DateOffset(years=5))
        dr = p.pct_change(fill_method=None).dropna()
        per_year = 365 if t == 'BTC-USD' else 252
        p5 = p[p.index >= end - pd.DateOffset(years=5)]
        both = pd.concat([p.resample('ME').last().pct_change(fill_method=None),
                          spy.resample('ME').last().pct_change(fill_method=None)], axis=1, sort=True).dropna().iloc[-60:]
        rows.append({'Ticker': t, 'Investment': name, 'Type': kind, 'Price': p.iloc[-1],
                     '1 month %': ret(pd.DateOffset(months=1)), '3 months %': ret(pd.DateOffset(months=3)),
                     '1 year %': ret(pd.DateOffset(years=1)),
                     '5 years, per year %': ((p.iloc[-1] / five) ** (1 / 5) - 1) * 100 if pd.notna(five) else np.nan,
                     'Volatility %': dr.iloc[-per_year:].std() * np.sqrt(per_year) * 100,
                     'Worst drop, 5 yrs %': (p5 / p5.cummax() - 1).min() * 100,
                     'Correlation with SPY': both.corr().iloc[0, 1] if len(both) > 12 else np.nan,
                     'RSI (14, daily)': rsi(p).iloc[-1]})
    spy_row = {'Ticker': 'SPY', 'Investment': 'S&P 500 (for comparison)', 'Type': 'Stocks', 'Price': spy.iloc[-1],
               '1 month %': (spy.iloc[-1] / spy.asof(spy.index.max() - pd.DateOffset(months=1)) - 1) * 100,
               '3 months %': (spy.iloc[-1] / spy.asof(spy.index.max() - pd.DateOffset(months=3)) - 1) * 100,
               '1 year %': (spy.iloc[-1] / spy.asof(spy.index.max() - pd.DateOffset(years=1)) - 1) * 100,
               '5 years, per year %': ((spy.iloc[-1] / spy.asof(spy.index.max() - pd.DateOffset(years=5))) ** 0.2 - 1) * 100,
               'Volatility %': spy.pct_change(fill_method=None).iloc[-252:].std() * np.sqrt(252) * 100,
               'Worst drop, 5 yrs %': ((lambda q: (q / q.cummax() - 1).min())(spy[spy.index >= spy.index.max() - pd.DateOffset(years=5)])) * 100,
               'Correlation with SPY': 1.0, 'RSI (14, daily)': rsi(spy).iloc[-1]}
    table = pd.DataFrame(rows + [spy_row]).set_index('Ticker')
    alt_list = list(table.index)

    def _pick_alt():
        rows_ = ss['alt_table']['selection']['rows']
        if rows_ and alt_list[rows_[0]] in ALTS:
            ss.alt_pick = alt_list[rows_[0]]
            ss.scroll_to = anchor_id('look closer')
    st.dataframe(table.round(2).reset_index(), key='alt_table', hide_index=True, width='stretch',
                 selection_mode='single-row', on_select=_pick_alt)
    st.caption('Click a row to see that investment\'s daily chart and details below.')
    st.caption('Correlation with SPY uses 5 years of monthly returns: near 0 or negative means it has tended to move '
               'independently of stocks, which is what diversifies a portfolio. Bitcoin trades 7 days a week, so its '
               'volatility is annualized over 365 days.')
    m, _ = macro_series()
    y10 = m['10-year Treasury yield']
    if y10 is not None and len(y10):
        st.info(f'The 10-year Treasury itself currently yields {y10.iloc[-1]:.2f}% a year if held to maturity '
                f'(FRED, {y10.index.max():%b %d, %Y}). IEF is the closest fund to owning it.')

    page_anchor('look closer')
    st.subheader('Look closer')
    pick = st.selectbox('Investment', list(ALTS), format_func=lambda t: f'{t} — {ALTS[t][0]}', key='alt_pick')
    name, kind, what = ALTS[pick]
    st.markdown(f'**{name}** ({kind}). {what}')
    ss.setdefault('alt_hold', [])
    in_basket = pick in ss.alt_hold
    st.button('✓ In My Basket' if in_basket else f'Add {pick} to My Basket', key=f'alt_add_{pick}',
              disabled=in_basket, type='primary',
              on_click=lambda p=pick: ss.alt_hold.append(p) if p not in ss.alt_hold else None)
    bars = live_ohlc(pick)
    if bars is not None:
        fig, _ = daily_bar_chart(pick, bars)
        st.plotly_chart(fig, width='stretch')
        st.caption('Daily bars, last 12 months, with volume and daily RSI(14).')
    p = px_[pick].dropna()
    crash = {}
    for cname, (a_, b_) in {'2008': ('2007-10-09', '2009-03-09'), 'March 2020': ('2020-02-19', '2020-03-23'),
                            '2022': ('2022-01-03', '2022-10-12')}.items():
        w = p.loc[a_:b_]
        if len(w) and w.index.min() <= pd.Timestamp(a_) + pd.Timedelta(days=7):
            crash[cname] = (w.iloc[-1] / w.iloc[0] - 1) * 100
    if crash:
        spy_c = {k: (spy.loc[a_:b_].iloc[-1] / spy.loc[a_:b_].iloc[0] - 1) * 100 for k, (a_, b_) in
                 {'2008': ('2007-10-09', '2009-03-09'), 'March 2020': ('2020-02-19', '2020-03-23'),
                  '2022': ('2022-01-03', '2022-10-12')}.items() if k in crash}
        st.markdown('**During stock market crashes** (return from the S&P 500 peak to its bottom):')
        st.dataframe(pd.DataFrame({name: crash, 'S&P 500 (SPY)': spy_c}).round(1), width='stretch')

    st.subheader('How these investments did in past macro scenarios')
    st.caption('Same method as the Scenarios page: separate past episodes since 1999 when your outlook happened, '
               'and each investment\'s 12-month return minus SPY, with each episode counted once. Funds that started '
               'later (for example, Bitcoin in 2014) cover fewer episodes.')
    outlook = outlook_selectors('alt_outlook', 'altn')
    if any(v != 'any' for v in outlook.values()):
        used, relaxed = closest_outlook(outlook)
        if relaxed:
            st.info('No past period matched all of your choices; showing the closest match, which ignores '
                    + ' and '.join(FACTORS[k][0].lower() for k in relaxed) + '.')
        months = match_months(used)
        t_ = alt_scenario(months)
        st.caption(f'Based on {len(episodes(months))} separate past periods when this happened.')
        if t_ is None or not len(t_):
            st.error('No past period matches this combination. Set fewer factors to "any".')
        else:
            st.dataframe(t_, width='stretch')
    mth = px_.resample('ME').last()
    spy_f = mth['SPY'].shift(-12) / mth['SPY'] - 1
    hist = {}
    for k, (label, opts) in FACTORS.items():
        for v in opts:
            if v in ('any', 'same', 'holding'):
                continue
            mm = match_months({k: v})
            eps_ = episodes(mm)
            hist[f'{FACTOR_SHORT[k]} {CHOICE_LABEL.get(v, v).lower()} ({len(eps_)} periods)'] = {
                ALTS[t][0]: pd.Series([(((mth[t].shift(-12) / mth[t] - 1) - spy_f) * 100).reindex(e).mean()
                                       for e in eps_]).mean() for t in ALTS if t in mth}
    hist = pd.DataFrame(hist).round(1)
    st.markdown('**One factor at a time: average 12-month return vs SPY after each move** (green = beat SPY)')
    fig = px.imshow(hist, text_auto='.1f', color_continuous_scale='RdYlGn', color_continuous_midpoint=0,
                    aspect='auto', height=420)
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False)
    fig.update_xaxes(tickangle=-35)
    st.plotly_chart(fig, width='stretch')
    scroll_back()


def page_stock():
    t = ss.get('ticker')
    if t not in stocks.index:
        st.info('Pick a stock from the sidebar search, a sector page or the screener.')
        return
    r = stocks.loc[t]
    prev = ss.get('prev_page')
    if prev and prev != 'Stock page':
        st.button(f'← Back to {prev}', type='primary',
                  on_click=lambda: ss.update(page=prev, scroll_to=ss.get('return_anchor')))
    st.title(f"{t} — {r['name']}")
    st.caption(f"{r['sector']} · {r['sub_industry']} · {fmt(r.get('index_weight_pct'), '{:.2f}')}% of the index"
               + (f" · Themes: {r['themes']}" if r.get('themes') else ''))
    c = st.columns(4)
    c[0].metric('Composite score', fmt(r['composite_score'], '{:.0f}'))
    c[1].metric('Safety score', fmt(r['safety_score'], '{:.0f}'), r['safety_label'], delta_color='off')
    c[2].metric('Valuation tier', txt(r['tier']))
    c[3].metric('Signals', r['tags'] or 'No active signals')
    b = st.columns(3)
    for i, name in enumerate(LISTS):
        b[i].button(f'Add to {name}', key=f'add_{name}', on_click=lambda n=name: ss.choice.update({t: n}),
                    type='primary' if ss.choice.get(t) == name else 'secondary')

    SECTIONS = ['Technicals', 'Valuation', 'Balance sheet', 'Quality and moat', 'Safety',
                'Macro sensitivity', 'Pros and cons']
    ss.setdefault('stock_tab', 'Technicals')
    section = st.radio('Section', SECTIONS, key='stock_tab', horizontal=True, label_visibility='collapsed')
    st.divider()
    if section == 'Valuation':
        c = st.columns(4)
        c[0].metric('P/E', fmt(r['pe']))
        c[1].metric('P/E percentile (5 years)', fmt(r['pe_pct'], '{:.0f}'))
        c[2].metric('Price / free cash flow', fmt(r['pfcf']))
        c[3].metric('P/FCF percentile (5 years)', fmt(r['pfcf_pct'], '{:.0f}'))
        c = st.columns(4)
        c[0].metric('EV / EBITDA', fmt(r.get('ev_ebitda')))
        c[1].metric('Vs own history (percentile)', fmt(r.get('own_pct', r['val_pct']), '{:.0f}'))
        c[2].metric('Vs sector peers (percentile)', fmt(r.get('peer_pct'), '{:.0f}'))
        c[3].metric('Valuation score', fmt(r['valuation_score'], '{:.0f}'))
        st.caption('Valuation score = 100 minus the average of the two percentiles, so cheaper scores higher. '
                   'A percentile of 20 vs peers means it is cheaper than 80% of its sector today.')
        st.caption('Tiers by percentile of its own 5-year history: 0-20 Deep value, 20-40 Below average, '
                   '40-60 Fair, 60-80 Above average, 80-100 Rich. P/E uses the latest annual 10-K earnings, '
                   'so it differs from trailing-12-month P/Es on other sites.')
        if pe_hist is not None:
            h = pe_hist[pe_hist['ticker'] == t].set_index('date')[['pe']].dropna()
            if len(h):
                scaled_line(h['pe'], 'P/E (month-end)', height=250)
    if section == 'Technicals':
        c = st.columns(4)
        bars = live_ohlc(t)
        rsi_now = rsi(bars['Close']).iloc[-1] if bars is not None else r['rsi_daily']
        c[0].metric('RSI (14, daily)', fmt(rsi_now, '{:.0f}'),
                    'live' if bars is not None else 'saved', delta_color='off')
        c[1].metric('RSI 4-hour (signal tag only)', fmt(r['rsi_4h'], '{:.0f}'))
        c[2].metric('From 52-week high', f"{fmt(r['pct_from_52w_high'])}%")
        c[3].metric('Above 52-week low', f"{fmt(r['pct_above_52w_low'])}%")
        st.dataframe(pd.DataFrame({'vs SPY (%)': [r['rel_return_3m'], r['rel_return_6m'], r['rel_return_12m']]},
                                  index=['3 months', '6 months', '12 months']).round(1))
        c = st.columns(4)
        c[0].metric('Momentum 12-1 vs SPY', f"{fmt(r.get('mom_12_1'), '{:+.1f}')}%")
        c[1].metric('Sector momentum rank', fmt(r.get('sector_mom_rank'), '{:.0f}'))
        above = r.get('above_200d')
        c[2].metric('Above 200-day average', '—' if above is None or pd.isna(above) else ('Yes' if above else 'No'))
        c[3].metric('Technical score', fmt(r['technical_score'], '{:.0f}'))
        st.caption('Technical score = 50% stock momentum (12 months skipping the last month, ranked vs all 500), '
                   '20% sector momentum, 15% above the 200-day average, 15% not overextended (penalty above RSI 70).')
        if bars is not None:
            fig, _ = daily_bar_chart(t, bars)
            st.plotly_chart(fig, width='stretch')
            st.caption('Daily bars, last 12 months: each bar shows the day\'s open (left tick), high, low and close '
                       '(right tick). Middle panel: daily volume. Bottom: RSI(14) on daily closes, with 30 (oversold) '
                       'and 70 (overbought) lines.')
        elif t in stock_close:
            scaled_line(stock_close[t].dropna().iloc[-252:], 'Daily close (saved data)', height=250)
            st.caption('Live daily bars are unavailable right now, so this shows saved daily closes.')
    if section == 'Balance sheet':
        if r['sector'] == 'Financials':
            st.info('Not applicable: for banks and insurers, borrowing is the business, so debt ratios mislead.')
        c = st.columns(4)
        c[0].metric('Net debt / EBITDA', fmt(r['net_debt_ebitda'], '{:.2f}x'))
        c[1].metric('Interest coverage', fmt(r['interest_coverage'], '{:.1f}x'))
        c[2].metric('Debt to equity', fmt(r.get('debt_to_equity'), '{:.2f}x'))
        c[3].metric('Balance sheet score', fmt(r['balance_sheet_score'], '{:.0f}'))
        st.caption('Score = net debt / EBITDA 50%, interest coverage 25%, debt to equity 25%; missing parts are skipped.')
        st.caption('Fixed vs floating debt: not available from SEC summary data (listed as a known limitation).')
    if section == 'Quality and moat':
        c = st.columns(3)
        c[0].metric('Quality and moat score', fmt(r['quality_score'], '{:.0f}'))
        c[1].metric('Hard-to-replicate assets', r.get('moat_type') or 'None identified')
        c[2].metric('Largest in its sub-industry', 'Yes' if r.get('subindustry_leader') == True else 'No')
        parts = pd.DataFrame({
            'Score': [r.get('q_returns_on_capital'), r.get('q_pricing_power'), r.get('q_durability'),
                      r.get('q_cash_backing'), r.get('q_scale')],
            'Weight': ['30%', '20%', '25%', '10%', '15%'],
            'What it shows': [
                f"Median ROIC {fmt(r.get('roic_median_10y', np.nan) * 100 if pd.notna(r.get('roic_median_10y')) else np.nan, '{:.0f}')}% "
                f"over 10 years; above 8% in {fmt(r.get('roic_years_above_8pct'), '{:.0f}')} years",
                f"Margin change 2020-23: {fmt(r.get('margin_change_2020_23_pts', r.get('gm_change_2020_23_pts')), '{:+.1f}')}% of sales",
                f"Revenue grew in {fmt(r.get('revenue_up_years'), '{:.0f}')} of {fmt(r.get('growth_years'), '{:.0f}')} years; "
                f"profitable in {fmt(r.get('profit_years'), '{:.0f}')} of {fmt(r.get('profit_years_of'), '{:.0f}')}",
                f"Free cash flow / net income (3 years): {fmt(r.get('fcf_conversion'), '{:.2f}')}",
                'Revenue rank within its sub-industry in the S&P 500']},
            index=['Returns on capital', 'Pricing power', 'Durability', 'Cash backing', 'Scale'])
        st.dataframe(parts, width='stretch')
        st.caption('Hard-to-replicate assets add a 10-point bonus (capped at 100). That list is a fixed, '
                   'judgment-based list of sub-industries, shown on the Method page.')
        st.slider('Your moat rating (opinion, 1 = none, 5 = very wide)', 1, 5, ss.moat.get(t, 3), key=f'moat_{t}',
                  on_change=lambda: ss.moat.update({t: ss[f'moat_{t}']}))
        st.caption('Your moat rating is labeled as your opinion and is not part of the composite score.')
    if section == 'Safety':
        c = st.columns(4)
        c[0].metric('Beta (3 years)', fmt(r['beta'], '{:.2f}'))
        c[1].metric('Volatility (1 year)', f"{fmt(r['volatility_pct'], '{:.0f}')}%")
        c[2].metric('Average crash drop', f"{fmt(r['avg_crash_drop_pct'], '{:.0f}')}%")
        c[3].metric('Safety score', fmt(r['safety_score'], '{:.0f}'), r['safety_label'], delta_color='off')
        st.dataframe(pd.DataFrame({'Worst drop %': [r.get('drop_2008'), r.get('drop_Mar 2020'), r.get('drop_2022')]},
                                  index=['2008', 'March 2020', '2022']).round(0))
        st.caption('Safety = beta 35%, volatility 25%, worst drop in past crashes 20%, balance sheet 20%. '
                   'High 67+, Medium 34-66, Low below 34.')
    if section == 'Macro sensitivity':
        if macro_betas is not None and t in macro_betas.index:
            mb = macro_betas.loc[t].drop('sector', errors='ignore').astype(float).rename({
                'yield_10y': '10-year yield', 'inflation': 'Inflation', 'oil': 'Oil', 'geopolitical': 'Geopolitical risk',
                'growth_unemp': 'Unemployment (slowing growth)', 'policy_uncertainty': 'Policy uncertainty'})
            fig = px.bar(mb.reset_index(), x=mb.name or 0, y='index', orientation='h', height=300,
                         labels={'index': '', mb.name or 0: 'Extra monthly return (%) per typical move'})
            fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, width='stretch')
            st.caption('Monthly returns since 2007 regressed on each factor, with the market\'s return removed.')
        else:
            st.info('Not enough monthly history for this stock.')
    if section == 'Pros and cons':
        c = st.columns(2)
        c[0].markdown('**Pros**\n' + ('\n'.join(f'- {p}' for p in r['pros'].split(' | ')) if r['pros'] else '\n- None'))
        c[1].markdown('**Cons**\n' + ('\n'.join(f'- {p}' for p in r['cons'].split(' | ')) if r['cons'] else '\n- None'))
        st.caption('Every pro and con comes from a fixed rule applied to the data. AI never writes them.')


def page_method():
    st.title('Method')
    st.markdown("""
**What SectorGauge is.** A macro-aware sector rotation screener over all S&P 500 stocks. It scores sectors and
stocks, explains every score in plain English, and lets you build your own basket. It is not a robo-advisor: it never
picks, allocates or rebalances for anyone.

### Scores
| Score | Inputs | Weight |
|---|---|---|
| Valuation | P/E, price/free cash flow and EV/EBITDA: 50% vs the stock's own 5-year history (10 years for sectors), 50% vs sector peers today. Tiers describe own history | 30% of composite |
| Technicals | 12-month return vs SPY skipping the last month (50%), sector momentum (20%), above 200-day average (15%), not overextended: penalty above RSI 70 (15%) | 25% |
| Balance sheet | Net debt / EBITDA 50%, interest coverage 25%, debt to equity 25% (not applicable to financial companies) | 20% |
| Quality and moat | Returns on capital vs sector 30%, pricing power through 2021-23 inflation 20%, durability (years of growth and profit) 25%, cash backing 10%, scale in sub-industry 15%, +10 bonus for hard-to-replicate assets | 25% |
| Safety (separate) | Beta 35%, volatility 25%, worst drop in 2008 / March 2020 / 2022 20%, balance sheet 20% | Shown beside the composite |
| Diversification (basket) | Holdings count, largest sector, largest stock, average correlation | Basket only |
| Macro sensitivity | Monthly return sensitivity to the 10-year yield, CPI, oil, unemployment, geopolitical risk, policy uncertainty | Scenarios |

Missing scores are skipped and the remaining weights are scaled up. You can change the composite weights in the sidebar.

**Daily updates.** Once a day the site downloads fresh prices for every stock, sector ETF and other investment.
Everything that depends on price is recalculated: returns, RSI, moving averages, momentum, signal tags, P/E,
P/FCF, EV/EBITDA, valuation percentiles, technical, valuation and composite scores, and pros and cons.
Company fundamentals (debt, margins, returns on capital) come from annual 10-K filings and are refreshed by
rerunning the Colab notebooks after new filings.

**Themes (opinion).** Nuclear power, data centers and AI infrastructure, AI chips, streaming, cybersecurity, cloud
and software, defense, space and satellites, payments, power grid and electrification, and electric vehicles. These
are a hand-made list of companies for browsing, not data, and they do not affect any score.

**Scenarios.** Matching months are grouped into separate episodes (back-to-back months = one episode), and each
episode counts once in the averages. Each choice shows how many past episodes match it together with your other
choices. The six factors are the 10-year yield, the Fed rate, inflation, oil, growth and
geopolitical conflict. Policy uncertainty was tested and dropped from Scenarios (it stays on the Dashboard): its
spikes are short, rare and mostly coincide with recessions, so it added little independent evidence. A panel flags
combinations that rarely happen together (for example, oil falling while inflation rises). The single-factor table
shows each sector's average 12-month return vs SPY after each move since 1999, with the number of months and
separate years behind it.

**Other investments.** Treasury bonds (IEF, TLT), inflation-protected bonds (TIP), T-bills (BIL), gold (GLD),
silver (SLV), oil (USO), broad commodities (DBC) and Bitcoin (BTC-USD), from Yahoo Finance daily prices.

**Sector score.** Valuation 25% (median P/E vs its 10-year history), momentum 25% (ETF 12-1 month return vs SPY,
ranked among sectors), breadth 20% (share of its stocks above their 200-day average), quality 20% (size-weighted
quality and moat score of its stocks), not overextended 10% (penalty above RSI 70).

**Hard-to-replicate assets (the one judgment-based input).** A fixed list of sub-industries where a newcomer would
need decades, permits or a network to compete: cable and satellite, telecom and towers, data centers, railroads,
pipelines, electric, gas and water utilities, quarries (construction materials), landfills (environmental services),
exchanges and financial data, payment networks, aerospace and defense, and chip equipment. It is applied by
sub-industry, not by an opinion about any single company.

**Why these inputs.** Valuation mean reversion (Campbell and Shiller), momentum skipping the latest month
(Jegadeesh and Titman), industry momentum (Moskowitz and Grinblatt),
quality and profitability factors (Novy-Marx; Fama and French), and diversification research showing that about
20-30 stocks remove most single-company risk.

### Evidence: did higher scores lead to better returns?
""")
    ev = load('evidence_quintiles')
    if ev is not None and len(ev):
        st.caption('Each month, stocks were split into five equal groups by score, and each group\'s average return '
                   'over the next 12 months was measured (%). Q5 = highest scores. Only valuation and momentum could '
                   'be tested, because the other scores were not saved month by month. Uses today\'s S&P 500 '
                   'members (survivorship bias) and overlapping 12-month windows.')
        st.dataframe(ev, width='stretch')
    else:
        st.caption('Run the Step 5b notebook and upload evidence_quintiles.parquet to show this test.')
    st.markdown("""
### Data sources (all public and free)
- **Prices:** Yahoo Finance via yfinance (daily and hourly).
- **Fundamentals:** SEC EDGAR company facts API (10-K filings). Each number is used only from the day after its
  filing date, to avoid look-ahead bias. About 11 companies with two share classes use Yahoo's reported diluted EPS.
- **Macro:** FRED (fed funds, 10-year yield, CPI, WTI oil, VIX, unemployment, Economic Policy Uncertainty).
- **Geopolitical risk:** Caldara and Iacoviello Geopolitical Risk Index.
- **Constituents:** public S&P 500 list with GICS sectors and sub-industries. Index weights are estimated from
  price x diluted shares.

### Known limitations
- Small samples: some scenario combinations match only a few past periods; the app shows the count and warns.
- Survivorship bias: backtests and history use today's S&P 500 members.
- P/E uses annual 10-K earnings, so it lags quarterly results.
- Fixed vs floating debt is not available from SEC summary data.

### Disclaimer
SectorGauge publishes general research, not personalized advice (Lowe v. SEC publisher exclusion).
Nothing here is investment advice. Past performance does not predict future results.
""")


PAGE_FUNCS = {'Dashboard': page_dashboard, 'Sectors': page_sectors, 'Screener': page_screener,
              'Scenarios': page_scenarios, 'Other investments': page_alternatives, 'My Basket': page_basket, 'Method': page_method, 'Stock page': page_stock}
PAGE_FUNCS[ss.page]()
