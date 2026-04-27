"""
BRVM Data Preparation — Horizon 1 Mois
=======================================
Fusionne deux sources de données :

  Source 1 : GitHub (Fredysessie/brvm-data-public)
    → OHLCV quotidien pour 66 tickers (2000-2026)
    → Indices BRVM (BRVM30, BRVMAG, BRVMAS, ...)
    → Données de change (USD, EUR)

  Source 2 : API SGI (dataset-gen (1).py)
    → Variable cible : target_future_variation_30d
    → past_variation_7d

Sortie :
    data/dataset_enrichi_1m_YYYYMMDD.csv
    → Utilisé directement par run_brvm_1m.py

Lancement :
    python prepare_data_1m.py

Prérequis :
    - data/dataset_sgi_30d_*.csv  (généré par dataset-gen (1).py 30)
    - Connexion internet (pour GitHub)
"""

import sys, glob, time, warnings
from pathlib import Path
from datetime import datetime
from io import StringIO

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
API_BASE  = "https://api.github.com/repos/Fredysessie/brvm-data-public/contents/data"
RAW_BASE  = "https://raw.githubusercontent.com/Fredysessie/brvm-data-public/main/data"
DATA_DIR  = Path('data')
DATA_DIR.mkdir(exist_ok=True)

DATE_START = "2000-01-01"
DATE_END   = "2026-12-31"
DELAY      = 0.3           # secondes entre requêtes GitHub

# Indices BRVM utiles pour les features marché
BRVM_INDICES = ['BRVM30', 'BRVMAG', 'BRVMTR']  # composite, agriculture, transport

# Devises utiles
CURRENCY_TICKERS = ['USD', 'EUR']

# Actions à exclure (indices, pas des actions individuelles)
INDICES_PREFIX = ['BRVM-', 'BRVM30', 'BRVMAG', 'BRVMAS', 'BRVMC',
                  'BRVMDI', 'BRVMFI', 'BRVMIN', 'BRVMPA', 'BRVMPR',
                  'BRVMSP', 'BRVMTR']

# ─────────────────────────────────────────────────────────────
# SECTION 1 — TÉLÉCHARGEMENT GITHUB (OHLCV)
# ─────────────────────────────────────────────────────────────
print("=" * 64)
print("1. TELECHARGEMENT GITHUB (OHLCV)")
print("=" * 64)

def get_tickers_github():
    """Récupère la liste des tickers disponibles sur GitHub."""
    try:
        r = requests.get(API_BASE, headers={"User-Agent": "BRVM-ML"}, timeout=15)
        r.raise_for_status()
        items = r.json()
        all_tickers = [i['name'] for i in items
                       if i['type'] == 'dir' and i['name'] != 'currency_data']
        # Séparer actions vs indices
        actions = [t for t in all_tickers
                   if not any(t.startswith(p) for p in INDICES_PREFIX)]
        indices = [t for t in all_tickers
                   if any(t.startswith(p) for p in INDICES_PREFIX)]
        return actions, indices
    except Exception as e:
        print(f"  ERREUR API GitHub : {e}")
        return [], []

def download_ohlcv(ticker, frequency='daily'):
    """Télécharge les données OHLCV pour un ticker."""
    url = f"{RAW_BASE}/{ticker}/{ticker}.{frequency}.csv"
    try:
        r = requests.get(url, timeout=20)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        df = pd.read_csv(StringIO(r.text), parse_dates=['Date'])
        if df.empty or 'Date' not in df.columns:
            return None
        df = df[df['Date'] >= pd.to_datetime(DATE_START)]
        df = df[df['Date'] <= pd.to_datetime(DATE_END)]
        df = df.sort_values('Date').reset_index(drop=True)
        df.columns = [c.lower() for c in df.columns]  # lowercase
        return df if not df.empty else None
    except Exception:
        return None

def download_currency(ticker):
    """Télécharge les données de change depuis GitHub."""
    url = f"{RAW_BASE}/currency_data/{ticker}.json"
    try:
        r = requests.get(url, timeout=15)
        if r.status_code != 200:
            return None
        data = r.json()
        if not data:
            return None
        # Format : {"2020-01-01": 655.957, ...}
        df = pd.DataFrame(list(data.items()), columns=['date', f'fx_{ticker.lower()}'])
        df['date'] = pd.to_datetime(df['date'])
        df = df[df['date'] >= pd.to_datetime(DATE_START)].sort_values('date')
        return df
    except Exception:
        return None

# Récupérer les tickers
actions_gh, indices_gh = get_tickers_github()
print(f"  Tickers actions : {len(actions_gh)}")
print(f"  Indices BRVM    : {len(indices_gh)}")

# Télécharger OHLCV pour toutes les actions
print(f"\n  Telechargement OHLCV ({len(actions_gh)} actions)...")
ohlcv_data = {}
for i, ticker in enumerate(actions_gh, 1):
    print(f"  [{i:02d}/{len(actions_gh)}] {ticker:<10}", end=' ')
    df = download_ohlcv(ticker)
    if df is not None:
        ohlcv_data[ticker] = df
        print(f"OK ({len(df)} lignes, {df['date'].max().date()})")
    else:
        print("non disponible")
    time.sleep(DELAY)

print(f"\n  Actions telechargeees : {len(ohlcv_data)}/{len(actions_gh)}")

# Télécharger indices BRVM (pour features marché)
print(f"\n  Telechargement indices BRVM...")
indices_data = {}
for idx in BRVM_INDICES:
    if idx in indices_gh:
        df = download_ohlcv(idx)
        if df is not None:
            indices_data[idx] = df
            print(f"  {idx} : {len(df)} lignes")
        time.sleep(DELAY)

# Télécharger devises
print(f"\n  Telechargement devises...")
currency_data = {}
for curr in CURRENCY_TICKERS:
    df = download_currency(curr)
    if df is not None:
        currency_data[curr] = df
        print(f"  {curr} : {len(df)} lignes")
    time.sleep(DELAY)

# ─────────────────────────────────────────────────────────────
# SECTION 2 — CONSTRUCTION DU DATASET OHLCV LONG FORMAT
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("2. CONSTRUCTION DATASET LONG FORMAT")
print("=" * 64)

chunks = []
for ticker, df in ohlcv_data.items():
    df = df.copy()
    df['symbol'] = ticker
    # Renommer close → close_price pour compatibilité SGI
    df.rename(columns={'close': 'close_price'}, inplace=True)
    # Garder uniquement les colonnes utiles
    cols = ['date', 'symbol', 'open', 'high', 'low', 'close_price', 'volume']
    df = df[[c for c in cols if c in df.columns]]
    chunks.append(df)

if not chunks:
    print("  ERREUR : Aucune donnee OHLCV telechargee.")
    sys.exit(1)

df_ohlcv = pd.concat(chunks).sort_values(['symbol', 'date']).reset_index(drop=True)
print(f"  Dataset OHLCV : {df_ohlcv.shape[0]:,} lignes | {df_ohlcv['symbol'].nunique()} symboles")
print(f"  Periode : {df_ohlcv['date'].min().date()} -> {df_ohlcv['date'].max().date()}")
print(f"  Colonnes : {df_ohlcv.columns.tolist()}")

# ─────────────────────────────────────────────────────────────
# SECTION 3 — FEATURES MARCHÉ (indices BRVM)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("3. FEATURES MARCHE (indices BRVM)")
print("=" * 64)

# Utiliser BRVMTR (composite) ou BRVM30 comme marché de référence
market_idx = None
for idx_name in ['BRVMTR', 'BRVM30', 'BRVMAG']:
    if idx_name in indices_data:
        market_idx = indices_data[idx_name].copy()
        print(f"  Indice de reference : {idx_name}")
        break

market_features = pd.DataFrame()
if market_idx is not None:
    market_idx = market_idx.sort_values('date')
    p = market_idx['close']

    market_features = market_idx[['date']].copy()
    # Rendements de l'indice
    market_features['market_ret_1d']  = np.log(p / p.shift(1))
    market_features['market_ret_5d']  = np.log(p / p.shift(5))
    market_features['market_ret_20d'] = np.log(p / p.shift(20))
    # Volatilité marché
    market_features['market_vol_20d'] = market_features['market_ret_1d'].rolling(20).std()
    # Tendance marché (Z-score)
    sma60 = p.rolling(60).mean()
    std60 = p.rolling(60).std()
    market_features['market_zscore']  = (p - sma60) / (std60 + 1e-9)
    # RSI marché
    delta = p.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    market_features['market_rsi']     = 100 - (100 / (1 + gain/(loss+1e-9)))

    market_features = market_features.dropna(subset=['date'])
    print(f"  Features marche : {[c for c in market_features.columns if c != 'date']}")

    # Fusionner avec le dataset principal
    df_ohlcv = df_ohlcv.merge(market_features, on='date', how='left')
    mkt_cols = [c for c in market_features.columns if c != 'date']
    # Forward fill (les indices n'ont pas de données les week-ends)
    df_ohlcv[mkt_cols] = df_ohlcv.groupby('symbol')[mkt_cols].ffill()
    print(f"  Features marche ajoutees : {len(mkt_cols)}")
else:
    print("  Aucun indice BRVM disponible, features marche ignorees.")
    mkt_cols = []

# ─────────────────────────────────────────────────────────────
# SECTION 4 — FEATURES DEVISE
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("4. FEATURES DEVISE")
print("=" * 64)

fx_cols = []
for curr, df_fx in currency_data.items():
    col_name = f'fx_{curr.lower()}'
    if col_name in df_fx.columns:
        df_ohlcv = df_ohlcv.merge(
            df_fx[['date', col_name]],
            on='date', how='left'
        )
        # Forward fill
        df_ohlcv[col_name] = df_ohlcv.groupby('symbol')[col_name].ffill()
        # Variation de la devise (signal)
        df_ohlcv[f'{col_name}_ret_5d'] = df_ohlcv.groupby('symbol')[col_name].pct_change(5)
        fx_cols += [col_name, f'{col_name}_ret_5d']
        print(f"  {curr} : {df_fx[col_name].notna().sum()} valeurs")

if fx_cols:
    print(f"  Features devise ajoutees : {fx_cols}")
else:
    print("  Aucune donnee devise disponible.")

# ─────────────────────────────────────────────────────────────
# SECTION 5 — FEATURES TECHNIQUES ENRICHIES (OHLCV complet)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("5. FEATURES ATR REEL (High-Low-Close)")
print("=" * 64)

# L'ATR réel utilise High et Low — bien meilleur que |lr_1d|
has_hl = 'high' in df_ohlcv.columns and 'low' in df_ohlcv.columns
if has_hl:
    print("  Calcul ATR reel (True Range) par symbole...")
    atr_chunks = []
    for sym, grp in df_ohlcv.groupby('symbol'):
        g = grp.copy()
        h, l, c = g['high'], g['low'], g['close_price']
        # True Range = max(H-L, |H-C_prev|, |L-C_prev|)
        c_prev = c.shift(1)
        tr = pd.concat([
            (h - l),
            (h - c_prev).abs(),
            (l - c_prev).abs()
        ], axis=1).max(axis=1)
        g['atr_14_real'] = tr.rolling(14).mean()
        g['atr_28_real'] = tr.rolling(28).mean()
        # Normaliser par le prix
        g['atr_14_pct']  = g['atr_14_real'] / (c + 1e-9)
        g['atr_28_pct']  = g['atr_28_real'] / (c + 1e-9)
        # Bollinger Bands (High-Low range / SMA20)
        sma20 = c.rolling(20).mean()
        g['hl_ratio']    = (h - l) / (sma20 + 1e-9)
        # Position dans la range journalière
        g['close_vs_hl'] = (c - l) / (h - l + 1e-9)
        atr_chunks.append(g)
    df_ohlcv = pd.concat(atr_chunks).sort_values(['symbol','date']).reset_index(drop=True)
    ohlcv_extra_cols = ['atr_14_real','atr_28_real','atr_14_pct','atr_28_pct',
                        'hl_ratio','close_vs_hl']
    print(f"  Features OHLCV extra : {ohlcv_extra_cols}")
else:
    ohlcv_extra_cols = []
    print("  High/Low non disponibles, ATR reel ignore.")

# ─────────────────────────────────────────────────────────────
# SECTION 6 — CHARGEMENT CIBLE (API SGI)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("6. CHARGEMENT CIBLE (API SGI — target_30d)")
print("=" * 64)

# Chercher d'abord dans data/, puis dans le dossier courant
files_30d = (sorted(glob.glob(str(DATA_DIR / 'dataset_sgi_30d_*.csv'))) +
             sorted(glob.glob('dataset_sgi_30d_*.csv')))

if not files_30d:
    print("  ERREUR : dataset_sgi_30d_*.csv non trouve.")
    print("  Lancez : python 'dataset-gen (1).py' 30")
    # Continuer sans la cible (les features seront pretes pour plus tard)
    df_sgi = None
else:
    df_sgi = pd.read_csv(files_30d[-1])
    df_sgi['date'] = pd.to_datetime(df_sgi['date'])
    df_sgi.rename(columns={
        'target_future_variation_30d': 'target_1m',
        'close_price': 'close_price_sgi'
    }, inplace=True)
    # Garder uniquement la cible et past_variation_7d
    sgi_cols = ['date', 'symbol', 'target_1m', 'past_variation_7d']
    df_sgi = df_sgi[[c for c in sgi_cols if c in df_sgi.columns]]
    print(f"  Fichier SGI : {Path(files_30d[-1]).name}")
    print(f"  Lignes      : {len(df_sgi):,}")
    print(f"  Colonnes    : {df_sgi.columns.tolist()}")

# ─────────────────────────────────────────────────────────────
# SECTION 7 — FUSION GITHUB + SGI
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("7. FUSION GITHUB + SGI")
print("=" * 64)

if df_sgi is not None:
    # Normaliser les noms de symboles (parfois des différences de casse)
    df_ohlcv['symbol'] = df_ohlcv['symbol'].str.upper().str.strip()
    df_sgi['symbol']   = df_sgi['symbol'].str.upper().str.strip()

    # Fusion LEFT sur GitHub (on garde tout l'historique OHLCV)
    df_merged = df_ohlcv.merge(df_sgi, on=['date', 'symbol'], how='left')
    n_with_target = df_merged['target_1m'].notna().sum()
    print(f"  Lignes totales              : {len(df_merged):,}")
    print(f"  Lignes avec target_1m       : {n_with_target:,} ({n_with_target/len(df_merged)*100:.1f}%)")
    print(f"  Symboles dans GitHub        : {df_ohlcv['symbol'].nunique()}")
    print(f"  Symboles dans SGI           : {df_sgi['symbol'].nunique()}")
    print(f"  Symboles en commun          : {len(set(df_ohlcv['symbol'].unique()) & set(df_sgi['symbol'].unique()))}")
else:
    print("  Pas de donnees SGI → dataset sans cible (features uniquement)")
    df_merged = df_ohlcv.copy()
    df_merged['target_1m']        = np.nan
    df_merged['past_variation_7d'] = np.nan

# ─────────────────────────────────────────────────────────────
# SECTION 8 — VÉRIFICATION ET NETTOYAGE FINAL
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("8. VERIFICATION ET NETTOYAGE")
print("=" * 64)

# Garder uniquement les symboles avec assez de données
min_obs = 252  # au moins 1 an de données
counts = df_merged.groupby('symbol').size()
valid_symbols = counts[counts >= min_obs].index.tolist()
df_merged = df_merged[df_merged['symbol'].isin(valid_symbols)]
print(f"  Symboles avec >= {min_obs} obs : {len(valid_symbols)}")

# Résumé des colonnes disponibles
all_new_cols = mkt_cols + fx_cols + ohlcv_extra_cols
print(f"\n  Colonnes finales ({len(df_merged.columns)}) :")
print(f"    Base         : date, symbol, open, high, low, close_price, volume")
print(f"    Marche       : {mkt_cols}")
print(f"    Devise       : {fx_cols}")
print(f"    OHLCV extra  : {ohlcv_extra_cols}")
print(f"    SGI cible    : target_1m, past_variation_7d")

print(f"\n  Dataset final : {df_merged.shape[0]:,} lignes | {df_merged['symbol'].nunique()} symboles")
print(f"  Periode       : {df_merged['date'].min().date()} -> {df_merged['date'].max().date()}")

# Vérifier la couverture de la cible
if 'target_1m' in df_merged.columns:
    pct = df_merged['target_1m'].notna().mean() * 100
    print(f"  Cible target_1m non-nulle : {pct:.1f}%")

# ─────────────────────────────────────────────────────────────
# SECTION 9 — SAUVEGARDE
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("9. SAUVEGARDE")
print("=" * 64)

today = datetime.now().strftime('%Y%m%d_%H%M')
output_path = DATA_DIR / f'dataset_enrichi_1m_{today}.csv'
df_merged.to_csv(output_path, index=False)

size_mb = output_path.stat().st_size / 1024 / 1024
print(f"  Fichier sauvegarde : {output_path}")
print(f"  Taille             : {size_mb:.1f} MB")
print(f"  Lignes             : {len(df_merged):,}")

# Aussi sauvegarder comme "latest" pour run_brvm_1m.py
latest_path = DATA_DIR / 'dataset_enrichi_1m_latest.csv'
df_merged.to_csv(latest_path, index=False)
print(f"  Latest             : {latest_path}")

# ─────────────────────────────────────────────────────────────
# SECTION 10 — RÉSUMÉ
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("RESUME FINAL")
print("=" * 64)
print(f"""
  Sources fusionnees :
    GitHub OHLCV    : {len(ohlcv_data)} actions
    Indices BRVM    : {len(indices_data)} indices
    Devises         : {len(currency_data)} devises
    API SGI (cible) : {'OK' if df_sgi is not None else 'NON DISPONIBLE'}

  Dataset enrichi :
    Lignes          : {len(df_merged):,}
    Symboles        : {df_merged['symbol'].nunique()}
    Nouvelles features : {len(all_new_cols)}
      - Marche      : {len(mkt_cols)} (rendements/vol/RSI indice BRVM)
      - Devise      : {len(fx_cols)} (USD, EUR vs XOF)
      - OHLCV reel  : {len(ohlcv_extra_cols)} (ATR reel, close vs high-low)

  Prochaine etape :
    Modifier run_brvm_1m.py pour charger dataset_enrichi_1m_latest.csv
    Les nouvelles features seront automatiquement detectees par la MI
    et integrees dans le top 20 si elles sont informatives.

  Commande :
    python run_brvm_1m.py
""")
