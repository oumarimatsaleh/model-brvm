import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import joblib, requests
import urllib3
urllib3.disable_warnings()
from pathlib import Path
from datetime import date
from bs4 import BeautifulSoup

MODELS_DIR = Path('models')
DATA_DIR   = Path('data')

# ── Feature engineering ───────────────────────────────────────────
def _rsi(s, w):
    d = s.diff()
    return 100 - 100 / (1 + d.clip(lower=0).rolling(w).mean() /
                           ((-d.clip(upper=0)).rolling(w).mean() + 1e-9))

def _engineer_features(df):
    chunks = []
    for sym, g in df.groupby('symbol'):
        g = g.sort_values('date').copy()
        p = g['close_price']
        o = g['open'] if 'open' in g.columns else p
        g['lr_1d'] = np.log(p / (p.shift(1) + 1e-9))
        for w in [20, 60, 90, 120, 180, 240, 360, 480, 720]:
            g[f'mom_{w}d'] = p.pct_change(w)
        g['mom_12m_vs_1m']  = g['mom_360d'] / (abs(g['mom_20d'])  + 1e-9)
        g['mom_24m_vs_6m']  = g['mom_720d'] / (abs(g['mom_180d']) + 1e-9)
        g['mom_24m_vs_12m'] = g['mom_720d'] / (abs(g['mom_360d']) + 1e-9)
        g['mom_6m_vs_3m']   = g['mom_180d'] / (abs(g['mom_90d'])  + 1e-9)
        g['mom_12m_vs_3m']  = g['mom_360d'] / (abs(g['mom_90d'])  + 1e-9)
        for w in [5, 10, 20, 60, 90, 120, 180, 240]:
            g[f'vol_{w}d'] = g['lr_1d'].rolling(w).std()
        g['vol_ratio_5_20']  = g['vol_5d']  / (g['vol_20d']  + 1e-9)
        g['vol_ratio_20_90'] = g['vol_20d'] / (g['vol_90d']  + 1e-9)
        for rw in [14, 28, 63, 126]:
            g[f'rsi_{rw}'] = _rsi(p, rw)
        ema20  = p.ewm(span=20,  adjust=False).mean()
        ema50  = p.ewm(span=50,  adjust=False).mean()
        ema100 = p.ewm(span=100, adjust=False).mean()
        ema200 = p.ewm(span=200, adjust=False).mean()
        g['price_vs_ema20']  = p / (ema20  + 1e-9) - 1
        g['price_vs_ema50']  = p / (ema50  + 1e-9) - 1
        g['price_vs_ema100'] = p / (ema100 + 1e-9) - 1
        g['price_vs_ema200'] = p / (ema200 + 1e-9) - 1
        g['ema20_vs_ema200'] = ema20 / (ema200 + 1e-9) - 1
        sma60  = p.rolling(60).mean()
        sma120 = p.rolling(120).mean()
        sma200 = p.rolling(200, min_periods=100).mean()
        g['price_vs_sma60']  = p / (sma60  + 1e-9) - 1
        g['price_vs_sma120'] = p / (sma120 + 1e-9) - 1
        g['price_vs_sma200'] = p / (sma200 + 1e-9) - 1
        g['zscore_60d']  = (p - sma60)  / (p.rolling(60).std()  + 1e-9)
        g['zscore_120d'] = (p - sma120) / (p.rolling(120).std() + 1e-9)
        v = g['volume']
        g['vol_ratio_90d']  = v / (v.rolling(90).mean()  + 1e-9)
        g['vol_ratio_180d'] = v / (v.rolling(180).mean() + 1e-9)
        g['log_volume']     = np.log1p(v)
        g['mom360_x_vol180'] = g['mom_360d'] * g['vol_180d']
        g['mom180_x_vol90']  = g['mom_180d'] * g['vol_90d']
        g['jour_mois']    = g['date'].dt.day
        g['jour_semaine'] = g['date'].dt.dayofweek
        for w in [1, 2, 3, 5, 7]:
            g[f'ret_{w}d'] = p.pct_change(w)
        lr1d = np.log(p / (p.shift(1) + 1e-9))
        for w in [3, 5, 7]:
            g[f'vol_{w}d'] = lr1d.rolling(w).std()
        ema3 = p.ewm(span=3, adjust=False).mean()
        ema5 = p.ewm(span=5, adjust=False).mean()
        g['price_vs_ema3'] = p / (ema3 + 1e-9) - 1
        g['price_vs_ema5'] = p / (ema5 + 1e-9) - 1
        if 'high' in g.columns and 'low' in g.columns:
            h_col = g['high']
            l_col = g['low']
            g['hl_ratio']    = (h_col - l_col) / (p + 1e-9)
            g['close_vs_hl'] = (p - l_col)     / (h_col - l_col + 1e-9)
            if 'open' in g.columns:
                g['body_ratio'] = (p - o) / (h_col - l_col + 1e-9)
        if 'open' in g.columns:
            g['gap_open'] = (o - p.shift(1)) / (p.shift(1) + 1e-9)
        delta = p.diff()
        gain  = delta.clip(lower=0).rolling(10).mean()
        loss  = (-delta.clip(upper=0)).rolling(10).mean()
        g['rsi_10'] = 100 - (100 / (1 + gain / (loss + 1e-9)))
        chunks.append(g)
    return pd.concat(chunks).sort_values(['symbol', 'date'])


# ── Scraping BRVM live ────────────────────────────────────────────
print("Scraping BRVM...")
headers = {'User-Agent': 'Mozilla/5.0'}
r = requests.get('https://www.brvm.org/fr/cours-actions/0', headers=headers, timeout=20, verify=False)
soup = BeautifulSoup(r.text, 'html.parser')
tables = soup.find_all('table')
rows = tables[3].find_all('tr')[1:]
data = []
for row in rows:
    cols = [td.get_text(strip=True) for td in row.find_all('td')]
    if len(cols) >= 7:
        try:
            data.append({
                'symbol':       cols[0].strip(),
                'cours_veille': float(cols[3].replace(' ','').replace('\xa0','').replace(',','.') or 0),
                'cours_open':   float(cols[4].replace(' ','').replace('\xa0','').replace(',','.') or 0),
                'cours_close':  float(cols[5].replace(' ','').replace('\xa0','').replace(',','.') or 0),
                'volume':       int(cols[2].replace(' ','').replace('\xa0','') or 0),
                'variation':    float(cols[6].replace(',','.').replace('%','').strip() or 0),
            })
        except:
            pass
df_live = pd.DataFrame(data)
print(f"  {len(df_live)} actions scrappees depuis brvm.org")

# ── Charger donnees historiques + fondamentaux ────────────────────
df_raw = pd.read_csv(DATA_DIR / 'dataset_enrichi_1m_latest.csv', parse_dates=['date'])
df_raw.rename(columns={'Close': 'close_price', 'Volume': 'volume'}, inplace=True)
fund_path = DATA_DIR / 'fundamentals_brvm.csv'
if fund_path.exists():
    df_raw = df_raw.merge(pd.read_csv(fund_path), on='symbol', how='left')
hist_path = DATA_DIR / 'hist_fundamentals_brvm.csv'
if hist_path.exists():
    df_h = pd.read_csv(hist_path)
    df_raw['annee'] = df_raw['date'].dt.year - 1
    df_raw = df_raw.merge(df_h, on=['symbol','annee'], how='left')

d_max = df_raw['date'].max().date()
print(f"  Dataset historique : jusqu'au {d_max}")

# ── Injecter prix live du 16/04/2026 ─────────────────────────────
LOOKBACK = 750
today_ts = pd.Timestamp(date(2026, 4, 16))

chunks = []
for sym, g in df_raw.groupby('symbol'):
    g = g.sort_values('date').copy()
    g_recent = g.tail(LOOKBACK).copy()
    row_live = df_live[df_live['symbol'] == sym]
    if not row_live.empty:
        rv = row_live.iloc[0]
        prix = float(rv['cours_close']) if rv['cours_close'] > 0 else float(rv['cours_veille'])
        if prix > 0:
            new_row = g.iloc[-1].to_dict()
            new_row['date'] = today_ts
            new_row['close_price'] = prix
            new_row['volume'] = int(rv.get('volume', 0))
            open_p = float(rv.get('cours_open', 0))
            new_row['open'] = open_p if open_p > 0 else prix
            new_row['high'] = prix
            new_row['low'] = prix
            new_row['annee'] = today_ts.year - 1
            g_recent = pd.concat([g_recent, pd.DataFrame([new_row])], ignore_index=True)
    chunks.append(g_recent)

df_combined = pd.concat(chunks).sort_values(['symbol', 'date'])
print(f"  Prix live injectes pour {len(chunks)} actions")

# ── Feature engineering ───────────────────────────────────────────
print("Feature engineering en cours...")
df_feat = _engineer_features(df_combined)
last = (df_feat.replace([np.inf, -np.inf], np.nan)
               .groupby('symbol').last().reset_index())

# ── Prediction avec modele 3j ─────────────────────────────────────
bundle = joblib.load(MODELS_DIR / 'bundle_target_3j.joblib')
features = bundle['features']
avail    = [f for f in features if f in last.columns]
missing  = [f for f in features if f not in last.columns]

if missing:
    print(f"  Features manquantes: {missing}")

df_p = last[['symbol'] + avail].dropna(subset=avail).copy()
df_p = df_p.merge(last[['symbol', 'close_price', 'date']], on='symbol', how='left')

X = df_p[avail].values
df_p['pred_alpha']  = bundle['reg'].predict(X)
df_p['prob_hausse'] = bundle['clf'].predict_proba(X)[:, 1] * 100
df_p['score'] = (df_p['pred_alpha'].rank(pct=True) * 0.60 +
                 df_p['prob_hausse'].rank(pct=True) * 0.40)
df_p['secteur'] = df_p['symbol'].map(bundle['sector_map']).fillna('Autre')
df_p['liquide'] = df_p['symbol'].isin(bundle['liquid_symbols'])
df_p['signal']  = df_p['prob_hausse'].apply(
    lambda x: 'HAUSSE' if x >= 55 else ('BAISSE' if x <= 45 else 'NEUTRE'))
df_p = df_p.sort_values('score', ascending=False).reset_index(drop=True)
df_p.index += 1

# ── Affichage ─────────────────────────────────────────────────────
wf = bundle['evaluation']['walk_forward']
print()
print('='*70)
print('  PREDICTION MODELE 3j')
print('  Periode : 14/04/2026 -> 17/04/2026 (3 jours de trading)')
print('  Prix utilises : live BRVM du 16/04/2026')
print(f"  WF Spearman : {wf['spearman_mean']:.4f}  |  % periodes positives : {wf['pct_mois_positif']:.1f}%")
print('='*70)

print()
print('  TOP 10 - HAUSSE predite')
print(f"  {'#':<4} {'Symbole':<8} {'Cours FCFA':>12} {'P(hausse)':>10} {'Score':>7} {'Signal':<8} {'Liquide'}")
print('  ' + '-'*62)
for rank, row in df_p.head(10).iterrows():
    liq = 'OUI' if row['liquide'] else 'non'
    print(f"  {rank:<4} {row['symbol']:<8} {row['close_price']:>12,.0f} {row['prob_hausse']:>9.1f}% {row['score']:>7.3f} {row['signal']:<8} {liq}")

print()
print('  FLOP 10 - BAISSE predite')
print(f"  {'#':<4} {'Symbole':<8} {'Cours FCFA':>12} {'P(hausse)':>10} {'Score':>7} {'Signal':<8} {'Liquide'}")
print('  ' + '-'*62)
for rank, row in df_p.tail(10).sort_values('score').iterrows():
    liq = 'OUI' if row['liquide'] else 'non'
    print(f"  {rank:<4} {row['symbol']:<8} {row['close_price']:>12,.0f} {row['prob_hausse']:>9.1f}% {row['score']:>7.3f} {row['signal']:<8} {liq}")

print()
print('  Repartition signaux:')
for sig, cnt in df_p['signal'].value_counts().items():
    print(f'    {sig}: {cnt} actions')

print()
print('  NOTE: 17/04/2026 est encore futur -> pas de retours reels disponibles.')
print('  Revenez le 17/04 pour comparer les resultats.')
