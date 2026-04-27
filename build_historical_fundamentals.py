"""
build_historical_fundamentals.py
=================================
Construit des features fondamentales HISTORIQUES pour chaque action BRVM,
en utilisant uniquement les données déjà disponibles sur GitHub.

Sources :
  - {TICKER}.daily.csv   → prix quotidiens (2000-2026)
  - {TICKER}.yearly.csv  → prix annuels (pour market cap approx)
  - {TICKER}.indicator.csv → Valorisation + Cours_Actuel (pour nb d'actions)

Features produites (par symbole + année) :
  market_cap_log   — log10(capitalisation boursière approx en XOF)
  annual_ret       — rendement prix annuel (ex: 0.15 = +15%)
  annual_vol       — volatilité annuelle des rendements quotidiens
  annual_vol_norm  — volatilité normalisée (vol / vol_5ans)
  52w_hi_ratio     — prix actuel / plus haut 52 semaines
  52w_lo_ratio     — prix actuel / plus bas 52 semaines
  price_vs_sma200  — close / SMA200 (trend long terme)
  annual_turnover  — volume annuel / capitalisation (liquidité relative)

Sortie :
  data/hist_fundamentals_brvm.csv
  → Colonnes clés : symbol, annee, + toutes les features ci-dessus
  → Mergé par run_brvm_1m.py sur (symbol, annee = year(date))

Lancement :
  python build_historical_fundamentals.py

Durée : ~3-5 minutes (téléchargement de 48 tickers)
"""

import sys, time, warnings
from pathlib import Path
from io import StringIO

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
RAW_BASE = "https://raw.githubusercontent.com/Fredysessie/brvm-data-public/main/data"
API_BASE = "https://api.github.com/repos/Fredysessie/brvm-data-public/contents/data"
DATA_DIR = Path('data')
DATA_DIR.mkdir(exist_ok=True)
OUT_PATH = DATA_DIR / 'hist_fundamentals_brvm.csv'
DELAY    = 0.35

INDICES_PREFIX = [
    'BRVM-', 'BRVM30', 'BRVMAG', 'BRVMAS', 'BRVMC',
    'BRVMDI', 'BRVMFI', 'BRVMIN', 'BRVMPA', 'BRVMPR',
    'BRVMSP', 'BRVMTR', 'currency_data',
]

# ─────────────────────────────────────────────────────────────
# 1. LISTE DES TICKERS
# ─────────────────────────────────────────────────────────────
print("=" * 64)
print("1. TICKERS DISPONIBLES")
print("=" * 64)

def get_tickers():
    r = requests.get(API_BASE, headers={"User-Agent": "BRVM-ML"}, timeout=20)
    r.raise_for_status()
    return sorted([
        i['name'] for i in r.json()
        if i['type'] == 'dir'
        and not any(i['name'].startswith(p) for p in INDICES_PREFIX)
    ])

tickers = get_tickers()
print(f"  {len(tickers)} tickers : {tickers[:6]}...{tickers[-3:]}")

# ─────────────────────────────────────────────────────────────
# 2. TÉLÉCHARGEMENT
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("2. TELECHARGEMENT DONNEES (daily + indicator)")
print("=" * 64)

def fetch_csv(url):
    try:
        r = requests.get(url, timeout=20)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        df = pd.read_csv(StringIO(r.text))
        return df if not df.empty else None
    except Exception:
        return None

def parse_valorisation(val):
    if pd.isna(val):
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        s = str(val).strip().upper().replace('\xa0', ' ')
        for suffix, mult in [('T', 1e12), ('B', 1e9), ('G', 1e9), ('M', 1e6), ('K', 1e3)]:
            if suffix in s:
                try:
                    return float(s.replace(suffix, '').replace(' ', '').replace(',', '.')) * mult
                except ValueError:
                    pass
        try:
            return float(s.replace(' ', '').replace(',', '.'))
        except ValueError:
            return None

daily_data   = {}   # ticker → DataFrame daily
indicator_data = {} # ticker → dict {shares_outstanding, ...}

for i, ticker in enumerate(tickers, 1):
    print(f"  [{i:02d}/{len(tickers)}] {ticker:<8}", end='  ')

    # Daily
    df_d = fetch_csv(f"{RAW_BASE}/{ticker}/{ticker}.daily.csv")
    if df_d is not None and 'Date' in df_d.columns:
        df_d['Date'] = pd.to_datetime(df_d['Date'])
        df_d = df_d.sort_values('Date').reset_index(drop=True)
        daily_data[ticker] = df_d
        print(f"daily={len(df_d)}L", end='  ')
    else:
        print("daily=MISS", end='  ')

    # Indicator (pour nb actions ≈ Valorisation / Cours_Actuel)
    df_i = fetch_csv(f"{RAW_BASE}/{ticker}/{ticker}.indicator.csv")
    if df_i is not None and not df_i.empty:
        row = df_i.iloc[0]
        val    = parse_valorisation(row.get('Valorisation'))
        cours  = float(str(row.get('Cours_Actuel', 0)).replace(',', '.').replace(' ', '') or 0)
        if val and cours and cours > 0:
            shares = val / cours
            indicator_data[ticker] = {'shares': shares, 'valorisation': val, 'cours_actuel': cours}
            print(f"shares={shares/1e6:.1f}M ✓")
        else:
            print("indicator=partiel")
    else:
        print("indicator=MISS")

    time.sleep(DELAY)

print(f"\n  daily OK : {len(daily_data)}/{len(tickers)}")
print(f"  indicator OK : {len(indicator_data)}/{len(tickers)}")

# ─────────────────────────────────────────────────────────────
# 3. CALCUL DES FEATURES HISTORIQUES PAR ANNÉE
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("3. CALCUL FEATURES PAR ANNEE")
print("=" * 64)

records = []

for ticker, df in daily_data.items():
    if 'Close' not in df.columns and 'close' not in df.columns:
        continue

    # Normaliser colonnes
    df.columns = [c.lower() for c in df.columns]
    if 'close' not in df.columns:
        continue

    df = df.sort_values('date').reset_index(drop=True)
    close = df['close']
    volume = df['volume'] if 'volume' in df.columns else pd.Series(np.nan, index=df.index)
    high   = df['high']   if 'high'   in df.columns else close
    low    = df['low']    if 'low'    in df.columns else close

    # Log return quotidien
    df['lr'] = np.log(close / close.shift(1))

    # SMA 200
    df['sma200'] = close.rolling(200, min_periods=100).mean()

    # Nombre de titres (constant par ticker)
    shares = indicator_data.get(ticker, {}).get('shares', None)

    # Itérer par année
    for annee, grp in df.groupby(df['date'].dt.year):
        if len(grp) < 20:   # moins de 20 séances → ignorer
            continue

        last   = grp.iloc[-1]   # dernier jour de l'année
        first  = grp.iloc[0]    # premier jour de l'année

        c_last  = last['close']
        c_first = first['close']

        # ── Rendement annuel ──────────────────────────────────
        annual_ret = (c_last / c_first) - 1 if c_first > 0 else np.nan

        # ── Volatilité annuelle ───────────────────────────────
        # Annualisée : std(lr_daily) * sqrt(252)
        annual_vol = grp['lr'].std() * np.sqrt(252) if len(grp) > 10 else np.nan

        # ── Capitalisation boursière approximée ───────────────
        market_cap = None
        if shares is not None and shares > 0:
            market_cap = shares * c_last
        market_cap_log = np.log10(market_cap) if market_cap and market_cap > 0 else np.nan

        # ── Liquidité : volume annuel / market cap ────────────
        vol_annual = grp['volume'].sum() if 'volume' in grp.columns else 0
        turnover = (vol_annual * c_last / market_cap) if market_cap and market_cap > 0 and vol_annual > 0 else np.nan

        # ── Ratio 52 semaines ─────────────────────────────────
        hi52 = grp['high'].max()   if 'high' in grp.columns else grp['close'].max()
        lo52 = grp['low'].min()    if 'low'  in grp.columns else grp['close'].min()
        hi52_ratio = c_last / hi52 if hi52 > 0 else np.nan   # 1.0 = au plus haut
        lo52_ratio = c_last / lo52 if lo52 > 0 else np.nan   # >1 = bien au-dessus du plus bas

        # ── Prix vs SMA200 ────────────────────────────────────
        sma200_last = last['sma200']
        price_vs_sma200 = (c_last / sma200_last - 1) if (not pd.isna(sma200_last) and sma200_last > 0) else np.nan

        records.append({
            'symbol':           ticker,
            'annee':            int(annee),
            'annual_ret':       round(annual_ret, 6) if not pd.isna(annual_ret) else np.nan,
            'annual_vol':       round(annual_vol, 6) if not pd.isna(annual_vol) else np.nan,
            'market_cap_log':   round(market_cap_log, 4) if not pd.isna(market_cap_log) else np.nan,
            'hi52_ratio':       round(hi52_ratio, 4) if not pd.isna(hi52_ratio) else np.nan,
            'lo52_ratio':       round(lo52_ratio, 4) if not pd.isna(lo52_ratio) else np.nan,
            'price_vs_sma200':  round(price_vs_sma200, 6) if not pd.isna(price_vs_sma200) else np.nan,
            'annual_turnover':  round(turnover, 6) if turnover and not pd.isna(turnover) else np.nan,
        })

df_hist = pd.DataFrame(records).sort_values(['symbol', 'annee']).reset_index(drop=True)

print(f"  Lignes générées : {len(df_hist):,}")
print(f"  Symboles : {df_hist['symbol'].nunique()}")
print(f"  Années   : {df_hist['annee'].min()} → {df_hist['annee'].max()}")

# Normaliser annual_vol par la médiane sur 5 ans glissants
print("\n  Calcul annual_vol_norm (volatilité normalisée par 5 ans)...")
chunks = []
for sym, grp in df_hist.groupby('symbol'):
    grp = grp.copy().sort_values('annee')
    vol_med5 = grp['annual_vol'].rolling(5, min_periods=2).median()
    grp['annual_vol_norm'] = grp['annual_vol'] / (vol_med5 + 1e-9)
    chunks.append(grp)
df_hist = pd.concat(chunks).reset_index(drop=True)

# ─────────────────────────────────────────────────────────────
# 4. COUVERTURE
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("4. TAUX DE COUVERTURE")
print("=" * 64)

feat_cols = [c for c in df_hist.columns if c not in ('symbol', 'annee')]
for col in feat_cols:
    n_ok  = df_hist[col].notna().sum()
    n_tot = len(df_hist)
    print(f"  {col:<25} : {n_ok:5}/{n_tot} ({n_ok/n_tot*100:.0f}%)")

# ─────────────────────────────────────────────────────────────
# 5. APERÇU
# ─────────────────────────────────────────────────────────────
print("\n  Aperçu (SGBC) :")
sgbc = df_hist[df_hist['symbol'] == 'SGBC'].tail(8)
print(sgbc[['symbol','annee','annual_ret','annual_vol','market_cap_log','price_vs_sma200']].to_string(index=False))

# ─────────────────────────────────────────────────────────────
# 6. SAUVEGARDE
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("5. SAUVEGARDE")
print("=" * 64)

df_hist.to_csv(OUT_PATH, index=False)
size_kb = OUT_PATH.stat().st_size / 1024
print(f"  Fichier : {OUT_PATH}")
print(f"  Taille  : {size_kb:.0f} KB")
print(f"  Lignes  : {len(df_hist):,}")
print(f"  Colonnes: {df_hist.columns.tolist()}")

print(f"""
RESUME
------
  {len(df_hist):,} lignes (symbol × annee)
  {df_hist['symbol'].nunique()} actions
  {df_hist['annee'].min()} → {df_hist['annee'].max()}

  Features générées :
    annual_ret       rendement prix annuel (momentum long terme)
    annual_vol       volatilité annuelle annualisée
    annual_vol_norm  vol normalisée (régime de vol actuel vs historique)
    market_cap_log   log10(capitalisation approx)
    hi52_ratio       prix / plus haut annuel  (momentum relatif)
    lo52_ratio       prix / plus bas annuel   (momentum relatif)
    price_vs_sma200  position vs tendance long terme
    annual_turnover  liquidité relative (volume / market cap)

  Intégration dans run_brvm_1m.py :
    df['annee'] = df['date'].dt.year
    df = df.merge(df_hist, on=['symbol','annee'], how='left')
    → Les NaN sont remplis par médiane dans la section 2
""")
