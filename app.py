"""SectorGauge — a macro-aware sector rotation screener for the S&P 500.

FIN 677 final project (Bradley Dreher). Research tool only: it never picks, allocates or rebalances for anyone.
Stock-level scores come from the saved data in app_data/ (built in Colab, Steps 1-6).
Sector prices, sector RSI and the macro panel are refreshed live once a day.
"""
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title='SectorGauge', page_icon='📊', layout='wide')
ss = st.session_state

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


FRED_LIVE = {'Fed funds rate': ('DFF', 'fed_funds'), '10-year Treasury yield': ('DGS10', 'treasury_10y'),
             'CPI': ('CPIAUCSL', 'cpi'), 'WTI crude oil': ('DCOILWTICO', 'wti_oil'), 'VIX': ('VIXCLS', 'vix')}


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


def lin(x, worst, best):
    return float(np.clip(100 * (x - worst) / (best - worst), 0, 100))


def composite(df, weights):
    w = pd.Series(weights, dtype=float)
    if w.sum() == 0:
        w = pd.Series(DEFAULT_WEIGHTS, dtype=float)
    parts = df[list(w.index)]
    have = parts.notna().mul(w, axis=1).sum(axis=1)
    return (parts.fillna(0).mul(w, axis=1).sum(axis=1) / have).where(have >= w.sum() / 2).round(0)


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
for c in ['tier', 'safety_label', 'screener_group']:
    if c in stocks:
        stocks[c] = stocks[c].astype(str).replace({'nan': '—', 'None': '—'})
sector_val = load('sector_valuation_latest')
sector_pe_hist = load('sector_pe_history')
sp500_pe = load('sp500_pe_history')
pe_hist = load('pe_history_monthly')
stock_close = load('stock_close')
etf_snap = load('etf_close')
states = load('scenario_states')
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

for key, default in [('choice', {}), ('conviction', {}), ('fine', {}), ('moat', {}), ('ticker', 'AAPL'),
                     ('page', 'Dashboard'), ('sector', 'Information Technology')]:
    ss.setdefault(key, default)

# ----------------------------------------------------------------------------------------------
# Sidebar: navigation, stock search, composite weights
# ----------------------------------------------------------------------------------------------
PAGES = ['Dashboard', 'Sectors', 'Screener', 'Scenarios', 'My Basket', 'Method', 'Stock page']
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
    st.caption('The composite blends four scores. Change the weights to match your style.')
    weights = {
        'valuation_score': st.slider('Valuation', 0, 100, 30, 5),
        'technical_score': st.slider('Technicals', 0, 100, 25, 5),
        'balance_sheet_score': st.slider('Balance sheet', 0, 100, 20, 5),
        'quality_score': st.slider('Quality and moat', 0, 100, 25, 5),
    }
    st.caption(f'Total: {sum(weights.values())} (scaled to 100%)')
stocks['composite_score'] = composite(stocks, weights)

st.sidebar.caption(DISCLAIMER)
st.sidebar.caption(f"Sector prices: {'live (refreshed daily)' if prices_live else 'saved snapshot'} · "
                   f"Stock scores as of {stock_close.index.max():%b %d, %Y}")


def open_stock(ticker):
    ss.ticker = ticker
    ss.page = 'Stock page'


def _table_select(key, tickers):
    rows = ss[key]['selection']['rows']
    if rows:
        open_stock(tickers[rows[0]])


def stock_table(df, key):
    """Clickable stock table: clicking a row opens the stock page."""
    view = pd.DataFrame({
        'Ticker': df.index, 'Name': df['name'].values,
        'Share of index %': df.get('index_weight_pct', pd.Series(np.nan, index=df.index)).values,
        'P/E tier': df['tier'].values, 'RSI': df['rsi_daily'].values,
        'Safety': df['safety_label'].values, 'Composite': df['composite_score'].values,
    })
    st.dataframe(view, key=key, hide_index=True, on_select=partial(_table_select, key, list(df.index)),
                 selection_mode='single-row', width='stretch',
                 column_config={'Share of index %': st.column_config.NumberColumn(format='%.2f'),
                                'RSI': st.column_config.NumberColumn(format='%.0f'),
                                'Composite': st.column_config.ProgressColumn(min_value=0, max_value=100,
                                                                             format='%.0f')})


def list_editor(df, key):
    """Table with an 'Add to list' dropdown per stock (Interested / Not interested / Short watch)."""
    view = pd.DataFrame({
        'Add to list': [ss.choice.get(t, '') for t in df.index],
        'Ticker': df.index, 'Name': df['name'].values, 'Sector': df['sector'].values,
        'Composite': df['composite_score'].values, 'Safety': df['safety_label'].values,
        'P/E tier': df['tier'].values, 'RSI': df['rsi_daily'].round(0).values, 'Tags': df['tags'].values,
    })
    edited = st.data_editor(view, key=key, hide_index=True, width='stretch',
                            disabled=[c for c in view.columns if c != 'Add to list'],
                            column_config={'Add to list': st.column_config.SelectboxColumn(
                                options=[''] + LISTS, width='small')})
    for t, v in zip(edited['Ticker'], edited['Add to list']):
        if v in LISTS:
            ss.choice[t] = v
        elif t in ss.choice and not v:
            ss.choice.pop(t)


# ----------------------------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------------------------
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
    rows = []
    for label in ['Fed funds rate', '10-year Treasury yield', 'WTI crude oil', 'VIX']:
        s = m[label]
        if s is None or s.empty:
            continue
        last = s[s.index >= s.index.max() - pd.DateOffset(years=1)]
        note = 'Under 20 is normal' if label == 'VIX' else ''
        rows.append({'Indicator': label, 'Today': s.iloc[-1], '1-year average': last.mean(),
                     'Vs average': 'Above' if s.iloc[-1] > last.mean() else 'Below', 'Note': note})
    cpi = m['CPI']
    yoy = cpi.pct_change(12) * 100
    yearly = yoy.groupby(yoy.index.year).last().dropna().tail(4)
    rows.append({'Indicator': 'CPI inflation (12-month)', 'Today': yoy.dropna().iloc[-1],
                 '1-year average': yoy.dropna().iloc[-12:].mean(), 'Vs average': '',
                 'Note': 'Past years: ' + ', '.join(f'{y}: {v:.1f}%' for y, v in yearly.iloc[:-1].items())})
    if gpr is not None:
        g = gpr.dropna()
        g1, g5 = g[g.index >= g.index.max() - pd.DateOffset(years=1)], g[g.index >= g.index.max() - pd.DateOffset(years=5)]
        rows.append({'Indicator': 'Geopolitical Risk Index', 'Today': g.iloc[-1], '1-year average': g1.mean(),
                     'Vs average': 'Above' if g.iloc[-1] > g1.mean() else 'Below',
                     'Note': f'5-year range {g5.min():.0f}-{g5.max():.0f} (100 = 1985-2019 average)'})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch',
                 column_config={'Today': st.column_config.NumberColumn(format='%.2f'),
                                '1-year average': st.column_config.NumberColumn(format='%.2f')})
    st.caption(f"Source: FRED{' (live)' if is_live else ' (saved snapshot)'}; Caldara and Iacoviello GPR index.")

    # Sector tiles
    st.subheader('Sectors')
    st.caption('Sector score = 50% technical score of the sector ETF + 50% valuation score '
               '(100 minus where its median P/E sits in its own 10-year history). Click a tile to open it.')
    tiles = sector_tech.join(sector_val[['median_pe', 'pe_pct', 'tier']], how='left')
    tiles['sector_score'] = (0.5 * tiles['technical_score'] + 0.5 * (100 - tiles['pe_pct'])).round(0)
    tiles = tiles.sort_values('sector_score', ascending=False)
    cols = st.columns(4)
    for i, (sec, r) in enumerate(tiles.iterrows()):
        with cols[i % 4].container(border=True):
            st.markdown(f'**{sec}** · {SECTOR_ETFS[sec]}')
            st.metric('Score', fmt(r['sector_score'], '{:.0f}'),
                      f"{fmt(r.get('rel_return_6m'), '{:+.1f}')} pts vs SPY (6 mo)")
            st.caption(f"P/E {fmt(r['median_pe'])} ({r['tier']}) · RSI {fmt(r['rsi_daily'], '{:.0f}')}")
            st.caption(r['tags'] or 'No signal tags')
            st.button('Open', key=f'tile_{sec}', on_click=lambda s=sec: ss.update(sector=s, page='Sectors'))


def page_sectors():
    st.title('Sectors')
    sec = st.selectbox('Sector', list(SECTOR_ETFS), key='sector')
    etf_t = SECTOR_ETFS[sec]
    sv, tr = sector_val.loc[sec], sector_tech.loc[sec]
    c = st.columns(5)
    c[0].metric(f'{etf_t} median P/E', fmt(sv['median_pe']), sv['tier'], delta_color='off')
    c[1].metric('10-year range', f"{fmt(sv['pe_10y_low'])} - {fmt(sv['pe_10y_high'])}")
    c[2].metric('Percentile vs 10 years', fmt(sv['pe_pct'], '{:.0f}'))
    c[3].metric('6-month return vs SPY', f"{fmt(tr.get('rel_return_6m'), '{:+.1f}')} pts")
    c[4].metric('RSI daily / 4-hour', f"{fmt(tr['rsi_daily'], '{:.0f}')} / {fmt(tr['rsi_4h'], '{:.0f}')}")
    if tr['tags']:
        st.info(f"Signals: {tr['tags']}")
    if sector_pe_hist is not None and sec in sector_pe_hist:
        st.line_chart(sector_pe_hist[sec].dropna().rename('Median P/E'), height=200)

    members = stocks[stocks['sector'] == sec].copy()
    q = st.text_input('Search this sector', placeholder='Ticker or company name')
    show_all = st.toggle('Show all stocks in each group (default: top 10 by index weight)')
    if q:
        members = members[members.index.str.contains(q, case=False) | members['name'].str.contains(q, case=False)]
    w = members.get('index_weight_pct', pd.Series(0, index=members.index)).fillna(0)
    members['w'] = w
    order = members.groupby('sub_industry')['w'].sum().sort_values(ascending=False)
    st.caption('Grouped by GICS sub-industry, largest first. Click a row to open the stock page.')
    for sub in order.index:
        g = members[members['sub_industry'] == sub].sort_values('w', ascending=False)
        st.markdown(f'**{sub}** · {len(g)} stocks · {order[sub]:.2f}% of the index')
        stock_table(g if show_all else g.head(10), key=f'sec_{sec}_{sub}')


def screen(df, sectors_off=(), only_oversold=False, only_overbought=False, pe_bottom_40=False,
           beta_below_1=False, safety_60_plus=False, coverage_above_5=False):
    m = pd.Series(True, index=df.index)
    if sectors_off:      m &= ~df['sector'].isin(sectors_off)
    if only_oversold:    m &= df['rsi_daily'] < 35
    if only_overbought:  m &= df['rsi_daily'] > 65
    if pe_bottom_40:     m &= df['pe_pct'] <= 40
    if beta_below_1:     m &= df['beta'] < 1
    if safety_60_plus:   m &= df['safety_score'] >= 60
    if coverage_above_5: m &= df['interest_coverage'] > 5
    return df[m.fillna(False)]


def page_screener():
    st.title('Screener')
    st.caption('Every filter is optional. Mark stocks Interested, Not interested or Short watch; '
               'they appear in My Basket.')
    off = st.multiselect('Switch sectors off', list(SECTOR_ETFS))
    c = st.columns(3)
    f = dict(sectors_off=off,
             only_oversold=c[0].toggle('Only oversold (RSI below 35)'),
             only_overbought=c[0].toggle('Only overbought (RSI above 65)'),
             pe_bottom_40=c[1].toggle('P/E in bottom 40% of its own history'),
             beta_below_1=c[1].toggle('Beta below 1'),
             safety_60_plus=c[2].toggle('Safety score 60 or higher'),
             coverage_above_5=c[2].toggle('Interest coverage above 5x'))
    res = screen(stocks, **f).sort_values('composite_score', ascending=False)
    st.metric('Stocks matching', f'{len(res)} of {len(stocks)}')
    st.caption(f'{len(stocks)} tickers = 500 companies; Alphabet, Fox and News Corp each have two share classes.')
    sig = abs(hash((tuple(res.index), tuple(sorted(f.items(), key=str)).__repr__()))) % 10**8
    for grp, note in [('Beaten down', 'RSI below 40 and at least 15% under the 52-week high'),
                      ('In between', 'neither beaten down nor overextended'),
                      ('Overextended', 'RSI above 60 and within 5% of the 52-week high')]:
        g = res[res['screener_group'] == grp]
        with st.expander(f'{grp} — {len(g)} stocks ({note})', expanded=(grp == 'Beaten down')):
            list_editor(g, key=f'ed_{grp}_{sig}')
    st.selectbox('Open a stock from these results', [f'{t} — {n}' for t, n in zip(res.index, res['name'])],
                 index=None, key='screen_open',
                 on_change=lambda: ss.get('screen_open') and open_stock(ss.screen_open.split(' — ')[0]))


FACTORS = {'yield_10y': ('10-year Treasury yield', ['any', 'lower', 'same', 'higher']),
           'inflation': ('Inflation', ['any', 'lower', 'same', 'higher']),
           'oil': ('Oil price', ['any', 'lower', 'same', 'higher']),
           'geopolitical': ('Geopolitical conflict', ['any', 'lower', 'same', 'higher']),
           'growth': ('Economic growth', ['any', 'slowing', 'same', 'faster']),
           'policy_uncertainty': ('Policy uncertainty (e.g. a new administration)', ['any', 'lower', 'same', 'higher'])}
DIRECTION = {'higher': 1, 'lower': -1, 'same': 0, 'any': 0, 'slowing': 1, 'faster': -1}


def run_scenario(outlook, min_years=3):
    match = pd.Series(True, index=states.index)
    for k, v in outlook.items():
        if v != 'any':
            match &= states[k] == v
    months = states.index[match.fillna(False)]
    rel = fwd_rel.loc[fwd_rel.index.intersection(months)]
    table = pd.DataFrame({'Average vs SPY (pts)': rel.mean(), 'Beat SPY (% of months)': (rel > 0).mean() * 100,
                          'Months': rel.notna().sum()})
    table.index = [ETF_SECTOR.get(e, e) for e in table.index]
    n_years = len(set(d.year for d in rel.index))
    warn = (f'Small sample: only {len(rel)} matching months across about {n_years} separate years. '
            'Treat this as a weak signal.' if n_years < min_years else '')
    return table.sort_values('Average vs SPY (pts)', ascending=False).round(1), len(rel), n_years, warn


def page_scenarios():
    st.title('Scenarios')
    st.warning(SCENARIO_DISCLAIMER)
    st.caption('Set your outlook for the next 12 months. Factors left on "any" are ignored. The engine finds past '
               'months since 1999 when the same thing happened over the following year, and ranks sectors by '
               'their return minus SPY over those 12 months.')
    cols = st.columns(3)
    outlook = {k: cols[i % 3].selectbox(label, opts, key=f'sc_{k}') for i, (k, (label, opts)) in enumerate(FACTORS.items())}
    table, n, years, warn = run_scenario(outlook)
    c = st.columns(2)
    c[0].metric('Matching past months', n)
    c[1].metric('Separate years they cover', years)
    if n == 0:
        st.error('No past period matches this exact combination. Set fewer factors to "any".')
    else:
        if warn:
            st.warning(warn)
        fig = px.bar(table.reset_index().rename(columns={'index': 'Sector'}).sort_values('Average vs SPY (pts)'),
                     x='Average vs SPY (pts)', y='Sector', orientation='h', height=380,
                     color='Average vs SPY (pts)', color_continuous_scale='RdYlGn', color_continuous_midpoint=0)
        fig.update_layout(coloraxis_showscale=False, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width='stretch')
        st.dataframe(table, width='stretch')

    active = {k: v for k, v in outlook.items() if v not in ('any', 'same')}
    if active and macro_betas is not None:
        st.subheader('Most sensitive stocks to this outlook')
        st.caption('From each stock\'s monthly sensitivity to the factors since 2007, after removing the overall '
                   'market\'s effect. Higher = historically helped by these moves.')
        s = sum(DIRECTION[v] * macro_betas['growth_unemp' if k == 'growth' else k] for k, v in active.items())
        s = pd.Series(s, index=macro_betas.index).dropna().sort_values(ascending=False)
        names = stocks['name'].reindex(s.index)
        c = st.columns(2)
        c[0].markdown('**Historically helped**')
        c[0].dataframe(pd.DataFrame({'Name': names.head(10), 'Sensitivity': s.head(10).round(2)}), width='stretch')
        c[1].markdown('**Historically hurt**')
        c[1].dataframe(pd.DataFrame({'Name': names.tail(10), 'Sensitivity': s.tail(10).round(2)}), width='stretch')

    st.subheader('How sectors move together (last 5 years, monthly)')
    fig = px.imshow(corr, text_auto='.2f', color_continuous_scale='RdBu_r', zmin=-1, zmax=1, aspect='auto', height=520)
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width='stretch')
    st.caption('Lower numbers mean two sectors move more independently, which helps diversification.')
    st.subheader('Crash performance: worst peak-to-trough fall (%)')
    st.dataframe(sector_crash, width='stretch')


def diversification(holdings, w):
    """0-100 diversification score from 4 parts, plus plain-English reasons for what drags it down."""
    n = len(holdings)
    sec_w = w.groupby(stocks.loc[holdings, 'sector']).sum() * 100
    parts = {'Number of holdings': min(100.0, n / 20 * 100),
             'Largest sector weight': lin(sec_w.max(), 60, 25),
             'Largest single-stock weight': lin(w.max() * 100, 25, 5)}
    rets = stock_close[[h for h in holdings if h in stock_close]].iloc[-756:].pct_change(fill_method=None)
    avg_corr = np.nan
    if rets.shape[1] >= 2:
        cm = rets.corr().values
        avg_corr = cm[np.triu_indices_from(cm, k=1)].mean()
        parts['Average correlation between holdings'] = lin(avg_corr, 0.8, 0.3)
    score = round(np.mean(list(parts.values())))
    reasons = {'Number of holdings': f'Only {n} holdings; about 20-30 removes most single-company risk.',
               'Largest sector weight': f'{sec_w.idxmax()} is {sec_w.max():.0f}% of the basket.',
               'Largest single-stock weight': f'Largest position is {w.max() * 100:.0f}% of the basket.',
               'Average correlation between holdings': f'Holdings move together (average correlation {avg_corr:.2f}).'}
    drags = [reasons[k] for k, v in parts.items() if v < 60]
    return score, parts, drags, sec_w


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
    st.caption('Your three lists. Only the Interested list is treated as the basket for weights and the backtest.')

    def _quick_add():
        for t in ss.get('quick_add', []):
            ss.choice[t] = 'Interested'
        ss.quick_add = []
    st.multiselect('Quick add to Interested', list(stocks.index), key='quick_add', on_change=_quick_add,
                   placeholder='Type tickers')

    for name in LISTS[1:]:
        members = [t for t, v in ss.choice.items() if v == name]
        with st.expander(f'{name} — {len(members)} stocks'):
            if members:
                d = stocks.loc[members]
                st.dataframe(pd.DataFrame({'Name': d['name'], 'Composite': d['composite_score'],
                                           'Reasons': np.where(name == 'Short watch', d['cons'], d['pros'])}),
                             width='stretch')

    hold = [t for t, v in ss.choice.items() if v == 'Interested' and t in stocks.index]
    st.subheader(f'Interested — {len(hold)} stocks')
    if not hold:
        st.info('Add stocks from the Screener, a sector page, a stock page, or the quick-add box above.')
        return
    d = stocks.loc[hold]
    ed = st.data_editor(pd.DataFrame({
        'Ticker': hold, 'Name': d['name'].values, 'Sector': d['sector'].values,
        'High conviction': [ss.conviction.get(t, False) for t in hold],
        'Fine-tune': [ss.fine.get(t, 1.0) for t in hold],
        'Composite': d['composite_score'].values, 'Safety': d['safety_score'].values,
        'Reasons (pros)': d['pros'].values, 'Remove': [False] * len(hold)}),
        key=f'basket_{abs(hash(tuple(hold))) % 10**8}', hide_index=True, width='stretch',
        disabled=['Ticker', 'Name', 'Sector', 'Composite', 'Safety', 'Reasons (pros)'],
        column_config={'Fine-tune': st.column_config.NumberColumn(min_value=0.25, max_value=3.0, step=0.25,
                                                                  help='Multiplies the weight'),
                       'High conviction': st.column_config.CheckboxColumn(help='Doubles the weight')})
    for _, r in ed.iterrows():
        ss.conviction[r['Ticker']] = bool(r['High conviction'])
        ss.fine[r['Ticker']] = float(r['Fine-tune'] or 1.0)
        if r['Remove']:
            ss.choice.pop(r['Ticker'], None)
            st.rerun()

    mult = pd.Series({t: (2 if ss.conviction.get(t) else 1) * ss.fine.get(t, 1.0) for t in hold})
    w = mult / mult.sum()
    beta = (w * stocks.loc[hold, 'beta']).sum() / w[stocks.loc[hold, 'beta'].notna()].sum()
    score, parts, drags, sec_w = diversification(hold, w)
    c = st.columns(4)
    c[0].metric('Holdings', len(hold))
    c[1].metric('Basket beta', fmt(beta, '{:.2f}'))
    c[2].metric('Largest sector', f'{sec_w.idxmax()} ({sec_w.max():.0f}%)')
    c[3].metric('Diversification score', f'{score} / 100')
    if len(hold) < 15:
        st.warning(f'Only {len(hold)} stocks. About 20 is the suggested minimum.')
    if sec_w.max() > 40:
        st.warning(f'{sec_w.max():.0f}% is in {sec_w.idxmax()}, more than 40% in one sector.')
    if drags:
        st.markdown('**What drags the diversification score down:**\n' + '\n'.join(f'- {x}' for x in drags))
    st.dataframe(pd.DataFrame({'Part': list(parts), 'Score': [round(v) for v in parts.values()]}),
                 hide_index=True, width='content')

    st.subheader('Backtest against SPY')
    years = st.radio('Period', [3, 5, 10], index=1, horizontal=True, format_func=lambda y: f'{y} years')
    start = stock_close.index.max() - pd.DateOffset(years=years)
    r = stock_close.loc[start:, [h for h in hold if h in stock_close]].pct_change(fill_method=None).iloc[1:]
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
    st.caption('Weights are held constant (rebalanced daily). Survivorship bias: the backtest uses stocks that are '
               'in the S&P 500 today, so past results look better than they would have in real time. '
               'Sharpe ratio uses the average fed funds rate as the risk-free rate.')

    export = stocks.loc[[t for t in ss.choice if t in stocks.index],
                        ['name', 'sector', 'composite_score', 'safety_score', 'tier', 'pros', 'cons']].copy()
    export.insert(0, 'list', [ss.choice[t] for t in export.index])
    export.insert(1, 'weight_pct', (w.reindex(export.index) * 100).round(2))
    st.download_button('Export basket as CSV', export.to_csv().encode(), 'sectorgauge_basket.csv', 'text/csv')


def page_stock():
    t = ss.get('ticker')
    if t not in stocks.index:
        st.info('Pick a stock from the sidebar search, a sector page or the screener.')
        return
    r = stocks.loc[t]
    st.title(f"{t} — {r['name']}")
    st.caption(f"{r['sector']} · {r['sub_industry']} · {fmt(r.get('index_weight_pct'), '{:.2f}')}% of the index")
    c = st.columns(4)
    c[0].metric('Composite score', fmt(r['composite_score'], '{:.0f}'))
    c[1].metric('Safety score', fmt(r['safety_score'], '{:.0f}'), r['safety_label'], delta_color='off')
    c[2].metric('Valuation tier', r['tier'])
    c[3].metric('Signals', r['tags'] or 'None')
    b = st.columns(3)
    for i, name in enumerate(LISTS):
        b[i].button(f'Add to {name}', key=f'add_{name}', on_click=lambda n=name: ss.choice.update({t: n}),
                    type='primary' if ss.choice.get(t) == name else 'secondary')

    tabs = st.tabs(['Valuation', 'Technicals', 'Balance sheet', 'Quality and moat', 'Safety',
                    'Macro sensitivity', 'Pros and cons'])
    with tabs[0]:
        c = st.columns(4)
        c[0].metric('P/E', fmt(r['pe']))
        c[1].metric('P/E percentile (5 years)', fmt(r['pe_pct'], '{:.0f}'))
        c[2].metric('Price / free cash flow', fmt(r['pfcf']))
        c[3].metric('P/FCF percentile (5 years)', fmt(r['pfcf_pct'], '{:.0f}'))
        st.caption('Tiers by percentile of its own 5-year history: 0-20 Deep value, 20-40 Below average, '
                   '40-60 Fair, 60-80 Above average, 80-100 Rich. P/E uses the latest annual 10-K earnings, '
                   'so it differs from trailing-12-month P/Es on other sites.')
        if pe_hist is not None:
            h = pe_hist[pe_hist['ticker'] == t].set_index('date')[['pe']].dropna()
            if len(h):
                st.line_chart(h.rename(columns={'pe': 'P/E (month-end)'}), height=250)
    with tabs[1]:
        c = st.columns(4)
        c[0].metric('RSI daily', fmt(r['rsi_daily'], '{:.0f}'))
        c[1].metric('RSI 4-hour', fmt(r['rsi_4h'], '{:.0f}'))
        c[2].metric('From 52-week high', f"{fmt(r['pct_from_52w_high'])}%")
        c[3].metric('Above 52-week low', f"{fmt(r['pct_above_52w_low'])}%")
        st.dataframe(pd.DataFrame({'vs SPY (pts)': [r['rel_return_3m'], r['rel_return_6m'], r['rel_return_12m']]},
                                  index=['3 months', '6 months', '12 months']).round(1))
        st.metric('Technical score', fmt(r['technical_score'], '{:.0f}'))
        if t in stock_close:
            st.line_chart(stock_close[t].dropna().iloc[-252:].rename('Price (1 year, adjusted)'), height=250)
    with tabs[2]:
        if r['sector'] == 'Financials':
            st.info('Not applicable: for banks and insurers, borrowing is the business, so debt ratios mislead.')
        c = st.columns(3)
        c[0].metric('Net debt / EBITDA', fmt(r['net_debt_ebitda'], '{:.2f}x'))
        c[1].metric('Interest coverage', fmt(r['interest_coverage'], '{:.1f}x'))
        c[2].metric('Balance sheet score', fmt(r['balance_sheet_score'], '{:.0f}'))
        st.caption('Fixed vs floating debt: not available from SEC summary data (listed as a known limitation).')
    with tabs[3]:
        c = st.columns(3)
        c[0].metric('Gross margin change 2020-23', f"{fmt(r['gm_change_2020_23_pts'], '{:+.1f}')} pts")
        c[1].metric('Years ROIC above 8% (last 10)', fmt(r['roic_years_above_8pct'], '{:.0f}'))
        c[2].metric('Quality score', fmt(r['quality_score'], '{:.0f}'))
        st.slider('Your moat rating (opinion, 1 = none, 5 = very wide)', 1, 5, ss.moat.get(t, 3), key=f'moat_{t}',
                  on_change=lambda: ss.moat.update({t: ss[f'moat_{t}']}))
        st.caption('Your moat rating is labeled as your opinion and is not part of the composite score.')
    with tabs[4]:
        c = st.columns(4)
        c[0].metric('Beta (3 years)', fmt(r['beta'], '{:.2f}'))
        c[1].metric('Volatility (1 year)', f"{fmt(r['volatility_pct'], '{:.0f}')}%")
        c[2].metric('Average crash drop', f"{fmt(r['avg_crash_drop_pct'], '{:.0f}')}%")
        c[3].metric('Safety score', fmt(r['safety_score'], '{:.0f}'), r['safety_label'], delta_color='off')
        st.dataframe(pd.DataFrame({'Worst drop %': [r.get('drop_2008'), r.get('drop_Mar 2020'), r.get('drop_2022')]},
                                  index=['2008', 'March 2020', '2022']).round(0))
        st.caption('Safety = beta 35%, volatility 25%, worst drop in past crashes 20%, balance sheet 20%. '
                   'High 67+, Medium 34-66, Low below 34.')
    with tabs[5]:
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
    with tabs[6]:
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
| Valuation | P/E and price/free cash flow as a percentile of the stock's own 5-year range (10 years for sectors), in five tiers | 30% of composite |
| Technicals | Daily and 4-hour RSI(14), 3/6/12-month return vs SPY, distance from 52-week high and low | 25% |
| Balance sheet | Net debt / EBITDA, interest coverage (not applicable to financial companies) | 20% |
| Quality and moat | Gross margin held through 2021-23 inflation; years of ROIC above 8% | 25% |
| Safety (separate) | Beta 35%, volatility 25%, worst drop in 2008 / March 2020 / 2022 20%, balance sheet 20% | Shown beside the composite |
| Diversification (basket) | Holdings count, largest sector, largest stock, average correlation | Basket only |
| Macro sensitivity | Monthly return sensitivity to the 10-year yield, CPI, oil, unemployment, geopolitical risk, policy uncertainty | Scenarios |

Missing scores are skipped and the remaining weights are scaled up. You can change the composite weights in the sidebar.

**Why these inputs.** Valuation mean reversion (Campbell and Shiller), industry momentum (Moskowitz and Grinblatt),
quality and profitability factors (Novy-Marx; Fama and French), and diversification research showing that about
20-30 stocks remove most single-company risk.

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
              'Scenarios': page_scenarios, 'My Basket': page_basket, 'Method': page_method, 'Stock page': page_stock}
PAGE_FUNCS[ss.page]()
