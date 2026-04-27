"""
BRVM ML Pipeline — Horizon 6 Mois
===================================
Adapté de run_brvm_3m.py pour l'horizon 180 jours.

Différences clés vs 3 mois :
  - Cible   : target_6m (rendement 180j) depuis dataset_sgi_180d_*.csv
  - Features: momentum très long terme (mom_480d, mom_720d = 2 ans)
  - XGBoost : encore plus régularisé (max_depth=3, lr=0.01)
  - Walk-forward : splits semi-annuels (8 splits sur 4 ans)
  - Liquidité : seuil 8% (6 mois = signal encore plus patient)

Lancement :
  python run_brvm_6m.py

Prérequis :
  - data/dataset_sgi_180d_*.csv         (généré par dataset-gen (1).py 180)
  - data/dataset_enrichi_1m_latest.csv  (généré par prepare_data_1m.py)
  - data/fundamentals_brvm.csv
  - data/hist_fundamentals_brvm.csv
"""

import sys, warnings, glob, logging
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import joblib
from scipy.stats import spearmanr
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    f1_score, roc_auc_score, accuracy_score,
)
from sklearn.feature_selection import mutual_info_regression
from xgboost import XGBRegressor, XGBClassifier
from brvm_features import add_brvm_features, BRVM_FEATURE_COLS

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
logging.basicConfig(level=logging.WARNING)

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
DATA_DIR     = Path('data')
MODELS_DIR   = Path('models')
MODELS_DIR.mkdir(exist_ok=True)
RANDOM_SEED  = 42
TOP_K_FEAT   = 20
TARGET       = 'target_relative'   # alpha 6m vs BRVMTR
TARGET_RAW   = 'target_6m'         # rendement absolu 180j
HORIZON_DAYS = 180
TOP_N        = 5

MIN_LIQUIDITY_PCT = 0.08   # 8% des jours de bourse (signal patient = seuil plus bas)

# ── XGBoost 6m : régularisé mais pas constant ─────────────────
# Horizon long → signal fondamental domine → max_depth=4
# Valeurs trop agressives (lambda=3, mcw=25) → prédictions constantes
XGB_PARAMS = dict(
    max_depth         = 4,     # assez profond pour différencier les stocks
    learning_rate     = 0.012, # légèrement plus lent qu'1m (0.02)
    n_estimators      = 1000,
    subsample         = 0.75,
    colsample_bytree  = 0.75,
    min_child_weight  = 18,    # entre 15 (3m) et 25 → bon compromis
    reg_alpha         = 0.15,
    reg_lambda        = 1.8,
    random_state      = RANDOM_SEED,
    n_jobs            = -1,
    early_stopping_rounds = 50,
)

# ── Mapping secteurs BRVM ─────────────────────────────────────
SECTOR_MAP = {
    'ABJC': 'Finance',   'BICB': 'Banque',    'BICC': 'Banque',
    'BNBC': 'Banque',    'BOAB': 'Banque',    'BOABF':'Banque',
    'BOAC': 'Banque',    'BOAM': 'Banque',    'BOAN': 'Banque',
    'BOAS': 'Banque',    'CABC': 'Banque',    'CBIBF':'Banque',
    'ECOC': 'Banque',    'ETIT': 'Telecom',   'SGBC': 'Banque',
    'SIBC': 'Banque',    'UNXC': 'Finance',   'UNLC': 'Finance',
    'CFAC': 'Agroalimentaire', 'CIEC': 'Distribution',
    'ONTBF':'Distribution',    'PALC': 'Agroalimentaire',
    'PRSC': 'Agroalimentaire', 'SIVC': 'Agroalimentaire',
    'SLBC': 'Agroalimentaire', 'SMBC': 'Agroalimentaire',
    'SOAC': 'Agroalimentaire', 'STBC': 'Agroalimentaire',
    'SDCC': 'Distribution',    'SDSC': 'Distribution',
    'NEIC': 'Industrie',  'NSBC': 'Finance',  'NTLC': 'Industrie',
    'ONTBV':'Distribution',    'ORAC': 'Services',
    'ORGT': 'Services',   'SAFC': 'Industrie','SCRC': 'Autre',
    'SEMC': 'Autre',      'SHEC': 'Industrie','SICC': 'Industrie',
    'SNTS': 'Autre',      'SOGC': 'Services', 'SPHC': 'Sante',
    'STAC': 'Agroalimentaire', 'SVOC': 'Energie',
    'TTLC': 'Energie',    'TTLS': 'Energie',
    'FTSC': 'Finance',    'LNBB': 'Autre',
}

# ─────────────────────────────────────────────────────────────
# SECTION 1 — CHARGEMENT DES DONNÉES
# ─────────────────────────────────────────────────────────────
print("=" * 64)
print("1. CHARGEMENT DES DONNEES")
print("=" * 64)

# ── Source A : Dataset enrichi (OHLCV + features marché) ─────
enriched_files = (
    sorted(DATA_DIR.glob('dataset_enrichi_1m_latest.csv')) +
    sorted(DATA_DIR.glob('dataset_enrichi_1m_*.csv'), reverse=True)
)
if not enriched_files:
    raise FileNotFoundError(
        "dataset_enrichi_1m_latest.csv introuvable.\n"
        "Lancez d'abord : python prepare_data_1m.py"
    )

df = pd.read_csv(enriched_files[0])
df['date'] = pd.to_datetime(df['date'])

# Supprimer les cibles courtes si présentes
for col in ['target_1m', 'target_relative', 'target_future_variation_30d',
            'target_3m', 'target_future_variation_90d']:
    if col in df.columns:
        df.drop(columns=[col], inplace=True)

print(f"  Enrichi  : {enriched_files[0].name}")
print(f"  Lignes   : {len(df):,} | Symboles : {df['symbol'].nunique()}")

# ── Source B : Cible 180j (SGI) ──────────────────────────────
sgi_180d = (
    sorted(DATA_DIR.glob('dataset_sgi_180d_*.csv'), reverse=True) +
    sorted(Path('.').glob('dataset_sgi_180d_*.csv'), reverse=True)
)
if not sgi_180d:
    raise FileNotFoundError(
        "dataset_sgi_180d_*.csv introuvable.\n"
        "Lancez : python 'dataset-gen (1).py' 180"
    )

df_sgi = pd.read_csv(sgi_180d[0])
df_sgi['date'] = pd.to_datetime(df_sgi['date'])
df_sgi.rename(columns={'target_future_variation_180d': TARGET_RAW}, inplace=True)
keep = ['date', 'symbol', TARGET_RAW]
if 'past_variation_7d' in df_sgi.columns:
    keep.append('past_variation_7d')
df_sgi = df_sgi[[c for c in keep if c in df_sgi.columns]]

print(f"  SGI 180j : {sgi_180d[0].name}")
print(f"  Lignes   : {len(df_sgi):,} | Target : {TARGET_RAW}")

# ── Fusion ───────────────────────────────────────────────────
df['symbol'] = df['symbol'].str.upper().str.strip()
df_sgi['symbol'] = df_sgi['symbol'].str.upper().str.strip()
df = df.merge(df_sgi, on=['date', 'symbol'], how='left')

df.sort_values(['symbol', 'date'], inplace=True)
df.reset_index(drop=True, inplace=True)

n_with_target = df[TARGET_RAW].notna().sum()
print(f"\n  Fusion   : {len(df):,} lignes")
print(f"  Avec target_6m : {n_with_target:,} ({n_with_target/len(df)*100:.1f}%)")
print(f"  Periode  : {df['date'].min().date()} -> {df['date'].max().date()}")

# ── FIX 1 : Volume 0 ─────────────────────────────────────────
print("\n" + "-" * 48)
print("  Filtrage volume=0")
print("-" * 48)
if 'volume' in df.columns:
    n_bef = len(df)
    zero_vol     = df['volume'] <= 0
    last_obs_idx = df.groupby('symbol')['date'].idxmax()
    df = df[~zero_vol | df.index.isin(last_obs_idx)].reset_index(drop=True)
    print(f"  Supprimees : {n_bef - len(df):,} lignes")
else:
    print("  Colonne volume absente — ignore.")

# ── FIX 2 : Cible relative (alpha vs BRVMTR 180j) ────────────
print("\n" + "-" * 48)
print("  Cible relative 6m (alpha vs BRVMTR)")
print("-" * 48)

if 'market_ret_1d' in df.columns and TARGET_RAW in df.columns:
    mkt_daily = (df[['date', 'market_ret_1d']]
                 .drop_duplicates('date')
                 .sort_values('date')
                 .set_index('date')['market_ret_1d'])
    # Forward rolling sum sur 180 jours (min 90 observations)
    mkt_fwd180 = mkt_daily.iloc[::-1].rolling(180, min_periods=90).sum().iloc[::-1]
    mkt_fwd180.name = 'mkt_fwd180'
    df = df.merge(mkt_fwd180.reset_index(), on='date', how='left')
    df[TARGET] = df[TARGET_RAW] - (np.expm1(df['mkt_fwd180'].fillna(0)) * 100)
    df.drop(columns=['mkt_fwd180'], inplace=True)
    pct_pos = (df[TARGET] > 0).mean() * 100
    print(f"  target_relative = target_6m - BRVMTR_180j")
    print(f"  Alpha positif   : {pct_pos:.1f}%")
else:
    TARGET = TARGET_RAW
    df[TARGET] = df[TARGET_RAW]
    print(f"  market_ret_1d absent -> cible absolue utilisee")

# ── FIX 3 : Filtre liquidité ──────────────────────────────────
print("\n" + "-" * 48)
print("  Filtre liquidite (training only)")
print("-" * 48)
LIQUIDITY_CUTOFF = pd.Timestamp('2020-12-31')
df_train_liq = df[df['date'] <= LIQUIDITY_CUTOFF]
total_days   = df_train_liq['date'].nunique()
sym_days     = df_train_liq.groupby('symbol')['date'].nunique()
liq_ratio    = sym_days / total_days

liquid_symbols   = liq_ratio[liq_ratio >= MIN_LIQUIDITY_PCT].index.tolist()
illiquid_symbols = liq_ratio[liq_ratio <  MIN_LIQUIDITY_PCT].index.tolist()
df['liquid'] = df['symbol'].isin(liquid_symbols)

print(f"  Seuil      : >= {MIN_LIQUIDITY_PCT*100:.0f}%")
print(f"  Liquides   : {len(liquid_symbols)}")
print(f"  Illiquides : {illiquid_symbols}")

# ── FIX 4 : Normalisation rang par date ───────────────────────
print("\n" + "-" * 48)
print("  Normalisation croisee (rank par date)")
print("-" * 48)
if TARGET in df.columns:
    TARGET_RANK = f'{TARGET}_rank'
    df[TARGET_RANK] = df.groupby('date')[TARGET].rank(pct=True, method='average')
    TARGET_TRAIN = TARGET_RANK
    print(f"  Entrainement sur rang normalise : {TARGET_RANK}")
else:
    TARGET_TRAIN = TARGET

# ─────────────────────────────────────────────────────────────
# SECTION 2 — FEATURES FONDAMENTALES
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("2. FEATURES FONDAMENTALES")
print("=" * 64)
fund_cols = []

fund_path = DATA_DIR / 'fundamentals_brvm.csv'
if fund_path.exists():
    fund_df = pd.read_csv(fund_path)
    df = df.merge(fund_df, on='symbol', how='left')
    static_cols = [c for c in fund_df.columns if c != 'symbol']
    for col in static_cols:
        df[col] = df[col].fillna(df[col].median())
    fund_cols += static_cols
    print(f"  Statique  : {len(static_cols)} features ({fund_path.name})")

hist_path = DATA_DIR / 'hist_fundamentals_brvm.csv'
if hist_path.exists():
    df_hf = pd.read_csv(hist_path)
    df['annee'] = df['date'].dt.year - 1
    df = df.merge(df_hf, on=['symbol', 'annee'], how='left')
    hist_cols = [c for c in df_hf.columns if c not in ('symbol', 'annee')]
    for col in hist_cols:
        df[col] = df[col].fillna(df[col].median())
    fund_cols += hist_cols
    print(f"  Historique: {len(hist_cols)} features ({hist_path.name})")

print(f"  Total     : {len(fund_cols)} features fondamentales")

# ─────────────────────────────────────────────────────────────
# SECTION 3 — SECTEURS
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("3. SECTEURS")
print("=" * 64)

df['secteur']    = df['symbol'].map(SECTOR_MAP).fillna('Autre')
sector_dummies   = pd.get_dummies(df['secteur'], prefix='secteur')
sector_cols      = sector_dummies.columns.tolist()
df = pd.concat([df, sector_dummies], axis=1)
print(f"  Secteurs : {sorted(df['secteur'].unique())}")

# ─────────────────────────────────────────────────────────────
# SECTION 4 — FEATURE ENGINEERING (adapté 6m)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("4. FEATURE ENGINEERING (horizon 6 mois)")
print("=" * 64)

def compute_rsi(series, window=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(window).mean()
    loss  = (-delta.clip(upper=0)).rolling(window).mean()
    return 100 - (100 / (1 + gain / (loss + 1e-9)))

def compute_bollinger(series, window=20):
    sma   = series.rolling(window).mean()
    std   = series.rolling(window).std()
    upper = sma + 2 * std
    lower = sma - 2 * std
    width = (upper - lower) / (sma + 1e-9)
    pct_b = (series - lower) / (upper - lower + 1e-9)
    return width, pct_b

def engineer_features_6m(df):
    """
    Feature engineering pour horizon 6 mois.
    Differences vs 3m :
      - Momentum tres long terme jusqu'a 720j (2 ans)
      - RSI sur fenetres 63j et 126j (semestre)
      - EMA 200 et 300
      - Volume rolling jusqu'a 180j
      - Lags du target sur 6m et 12m
    """
    chunks  = []
    symbols = df['symbol'].unique()

    for i, sym in enumerate(symbols):
        if i % 10 == 0:
            print(f"  {i}/{len(symbols)} actions...", end='\r')
        g = df[df['symbol'] == sym].sort_values('date').copy()
        p, v = g['close_price'], g['volume']

        # ── Log returns ───────────────────────────────────────
        for w in [1, 3, 5, 10, 20]:
            g[f'lr_{w}d'] = np.log(p / p.shift(w))

        # ── Momentum jusqu'a 2 ans (tres long terme) ──────────
        for w in [3, 5, 10, 20, 60, 90, 120, 180, 240, 360, 480, 720]:
            g[f'mom_{w}d'] = p.pct_change(w)

        # Ratios momentum (mean-reversion / continuation signals)
        g['mom_12m_vs_1m']  = g['mom_360d']  / (abs(g['mom_20d'])  + 1e-9)
        g['mom_24m_vs_6m']  = g['mom_720d']  / (abs(g['mom_180d']) + 1e-9)
        g['mom_6m_vs_3m']   = g['mom_180d']  / (abs(g['mom_90d'])  + 1e-9)

        # ── Volatilites ───────────────────────────────────────
        for w in [5, 10, 20, 60, 90, 180]:
            g[f'vol_{w}d'] = g['lr_1d'].rolling(w).std()

        g['vol_ratio_5_20']   = g['vol_5d']   / (g['vol_20d']  + 1e-9)
        g['vol_ratio_20_90']  = g['vol_20d']  / (g['vol_90d']  + 1e-9)
        g['vol_ratio_90_180'] = g['vol_90d']  / (g['vol_180d'] + 1e-9)

        # ATR
        g['atr_14']  = g['lr_1d'].abs().rolling(14).mean()
        g['atr_28']  = g['lr_1d'].abs().rolling(28).mean()
        g['atr_63']  = g['lr_1d'].abs().rolling(63).mean()
        g['atr_126'] = g['lr_1d'].abs().rolling(126).mean()  # semestre

        # ── RSI — fenetres jusqu'au semestre ──────────────────
        g['rsi_14']     = compute_rsi(p, 14)
        g['rsi_28']     = compute_rsi(p, 28)
        g['rsi_63']     = compute_rsi(p, 63)
        g['rsi_126']    = compute_rsi(p, 126)   # semestre (nouveau 6m)
        g['rsi_zscore'] = ((g['rsi_14'] - g['rsi_14'].rolling(180).mean())
                           / (g['rsi_14'].rolling(180).std() + 1e-9))

        # ── EMA — tres longues tendances ──────────────────────
        ema20  = p.ewm(span=20,  adjust=False).mean()
        ema50  = p.ewm(span=50,  adjust=False).mean()
        ema100 = p.ewm(span=100, adjust=False).mean()
        ema200 = p.ewm(span=200, adjust=False).mean()
        ema300 = p.ewm(span=300, adjust=False).mean()  # nouveau 6m (~14 mois)
        g['price_vs_ema20']  = p / (ema20  + 1e-9) - 1
        g['price_vs_ema50']  = p / (ema50  + 1e-9) - 1
        g['price_vs_ema100'] = p / (ema100 + 1e-9) - 1
        g['price_vs_ema200'] = p / (ema200 + 1e-9) - 1
        g['price_vs_ema300'] = p / (ema300 + 1e-9) - 1
        g['ema20_vs_ema200'] = ema20  / (ema200 + 1e-9) - 1
        g['ema50_vs_ema300'] = ema50  / (ema300 + 1e-9) - 1   # tendance tres longue

        # SMA
        sma60  = p.rolling(60).mean()
        sma120 = p.rolling(120).mean()
        sma200 = p.rolling(200, min_periods=100).mean()
        g['price_vs_sma60']  = p / (sma60  + 1e-9) - 1
        g['price_vs_sma120'] = p / (sma120 + 1e-9) - 1
        g['price_vs_sma200'] = p / (sma200 + 1e-9) - 1

        # ── MACD ──────────────────────────────────────────────
        ema12 = p.ewm(span=12, adjust=False).mean()
        ema26 = p.ewm(span=26, adjust=False).mean()
        macd  = ema12 - ema26
        g['macd_hist'] = macd - macd.ewm(span=9, adjust=False).mean()
        g['macd_norm'] = g['macd_hist'] / (p + 1e-9)

        # ── Z-score ───────────────────────────────────────────
        g['zscore_60d']  = (p - sma60)  / (p.rolling(60).std()  + 1e-9)
        g['zscore_120d'] = (p - sma120) / (p.rolling(120).std() + 1e-9)
        g['zscore_200d'] = (p - sma200) / (p.rolling(200).std() + 1e-9)

        # ── Volume ────────────────────────────────────────────
        v90  = v.rolling(90).mean()
        v180 = v.rolling(180).mean()
        g['vol_ratio_90d']  = v / (v90  + 1e-9)
        g['vol_ratio_180d'] = v / (v180 + 1e-9)
        g['log_volume']     = np.log1p(v)
        g['vol_shock']      = (v / (v.rolling(20).mean() + 1e-9)).clip(0, 10)

        # ── Interactions ──────────────────────────────────────
        g['mom180_x_vol90']  = g['mom_180d'] * g['vol_90d']
        g['mom360_x_vol180'] = g['mom_360d'] * g['vol_180d']
        g['mom180_x_rsi63']  = g['mom_180d'] * (g['rsi_63'] / 100)

        # ── Bollinger ─────────────────────────────────────────
        g['bb_width'], g['bb_pct_b'] = compute_bollinger(p, 20)

        # ── Past variation ────────────────────────────────────
        if 'past_variation_7d' in g.columns:
            g['past_var_7d'] = g['past_variation_7d']

        # ── Lags du target 6m (mean-reversion semestrielle) ───
        if TARGET in g.columns:
            g['target_lag_6m']  = g[TARGET].shift(HORIZON_DAYS)
            g['target_lag_12m'] = g[TARGET].shift(HORIZON_DAYS * 2)

        chunks.append(g)

    print()
    return pd.concat(chunks).sort_values(['symbol', 'date']).reset_index(drop=True)

df_feat = engineer_features_6m(df)
print("  Ajout features BRVM specifiques...")
df_feat = add_brvm_features(df_feat)

# ── Listes de features par catégorie ─────────────────────────
ENRICHED_FEATURES = [
    'atr_14_real','atr_28_real','atr_14_pct','atr_28_pct',
    'hl_ratio','close_vs_hl',
    'market_ret_1d','market_ret_5d','market_ret_20d',
    'market_vol_20d','market_zscore','market_rsi',
    'fx_usd','fx_eur','fx_usd_ret_5d','fx_eur_ret_5d',
]
ENRICHED_FEATURES = [f for f in ENRICHED_FEATURES if f in df_feat.columns]

TECH_FEATURES = [
    'lr_1d','lr_3d','lr_5d','lr_10d','lr_20d',
    'mom_3d','mom_5d','mom_10d','mom_20d','mom_60d',
    'mom_90d','mom_120d','mom_180d','mom_240d','mom_360d','mom_480d','mom_720d',
    'mom_12m_vs_1m','mom_24m_vs_6m','mom_6m_vs_3m',
    'vol_5d','vol_10d','vol_20d','vol_60d','vol_90d','vol_180d',
    'vol_ratio_5_20','vol_ratio_20_90','vol_ratio_90_180',
    'atr_14','atr_28','atr_63','atr_126',
    'rsi_14','rsi_28','rsi_63','rsi_126','rsi_zscore',
    'price_vs_ema20','price_vs_ema50','price_vs_ema100','price_vs_ema200','price_vs_ema300',
    'ema20_vs_ema200','ema50_vs_ema300',
    'price_vs_sma60','price_vs_sma120','price_vs_sma200',
    'macd_hist','macd_norm',
    'zscore_60d','zscore_120d','zscore_200d',
    'vol_ratio_90d','vol_ratio_180d','log_volume','vol_shock',
    'mom180_x_vol90','mom360_x_vol180','mom180_x_rsi63',
    'bb_width','bb_pct_b',
    'past_var_7d',
    'target_lag_6m','target_lag_12m',
]

# ── Features saisonnières ─────────────────────────────────────
print("  Ajout features saisonnieres BRVM...")
df_feat['mois']      = df_feat['date'].dt.month
df_feat['trimestre'] = df_feat['date'].dt.quarter
df_feat['semestre']  = (df_feat['mois'] > 6).astype(int)  # nouveau 6m
df_feat['jour_mois'] = df_feat['date'].dt.day
df_feat['saison_resultats']    = df_feat['mois'].isin([3, 4]).astype(int)
df_feat['saison_dividendes']   = df_feat['mois'].isin([5, 6]).astype(int)
df_feat['saison_fin_exercice'] = df_feat['mois'].isin([11, 12]).astype(int)
df_feat['proche_fin_mois']     = (df_feat['jour_mois'] >= 27).astype(int)
df_feat['debut_semestre']      = ((df_feat['mois'].isin([1, 7])) &
                                   (df_feat['jour_mois'] <= 10)).astype(int)
df_feat['mois_sin'] = np.sin(2 * np.pi * df_feat['mois'] / 12)
df_feat['mois_cos'] = np.cos(2 * np.pi * df_feat['mois'] / 12)
df_feat['trim_sin'] = np.sin(2 * np.pi * df_feat['trimestre'] / 4)
df_feat['trim_cos'] = np.cos(2 * np.pi * df_feat['trimestre'] / 4)

SEASONAL_FEATURES = [
    'mois_sin','mois_cos','trim_sin','trim_cos',
    'semestre',
    'saison_resultats','saison_dividendes','saison_fin_exercice',
    'proche_fin_mois','debut_semestre',
]

AVAILABLE_FEATURES = (
    [f for f in TECH_FEATURES      if f in df_feat.columns] +
    [f for f in ENRICHED_FEATURES  if f in df_feat.columns] +
    [f for f in SEASONAL_FEATURES  if f in df_feat.columns] +
    [f for f in fund_cols          if f in df_feat.columns] +
    [f for f in sector_cols        if f in df_feat.columns] +
    [f for f in BRVM_FEATURE_COLS  if f in df_feat.columns]
)
FEATURE_COLS = list(dict.fromkeys(AVAILABLE_FEATURES))

n_tech = len([f for f in TECH_FEATURES     if f in FEATURE_COLS])
n_enr  = len([f for f in ENRICHED_FEATURES if f in FEATURE_COLS])
n_seas = len([f for f in SEASONAL_FEATURES if f in FEATURE_COLS])
n_fund = len([f for f in fund_cols         if f in FEATURE_COLS])
n_sect = len([f for f in sector_cols       if f in FEATURE_COLS])

print(f"  Total features disponibles : {len(FEATURE_COLS)}")
print(f"    Techniques   : {n_tech}")
print(f"    Enrichies    : {n_enr}")
print(f"    Saisonnieres : {n_seas}")
print(f"    Fondamentales: {n_fund}")
print(f"    Secteurs     : {n_sect}")

# ─────────────────────────────────────────────────────────────
# SECTION 5 — SPLIT TEMPOREL
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("5. SPLIT TEMPOREL (cutoff 2020-12-31)")
print("=" * 64)

CUTOFF   = pd.Timestamp('2020-12-31')
test_df  = df_feat[df_feat['date'] >  CUTOFF].copy()
train_df_all = df_feat[df_feat['date'] <= CUTOFF].copy()
train_df     = train_df_all[train_df_all['symbol'].isin(liquid_symbols)].copy()

n_rem = len(train_df_all) - len(train_df)
print(f"  Cutoff : {CUTOFF.date()}")
print(f"  Train  : {len(train_df):,} obs | {train_df['symbol'].nunique()} actions liquides")
print(f"           (illiquides supprimes : {n_rem:,}, {n_rem/len(train_df_all)*100:.1f}%)")
print(f"  Test   : {len(test_df):,} obs | {test_df['symbol'].nunique()} actions (toutes)")

# ─────────────────────────────────────────────────────────────
# SECTION 6 — SÉLECTION FEATURES (MI)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("6. SELECTION FEATURES (Mutual Information)")
print("=" * 64)

train_clean = (train_df[FEATURE_COLS + [TARGET_TRAIN]]
               .replace([np.inf, -np.inf], np.nan)
               .dropna())

mi = mutual_info_regression(
    train_clean[FEATURE_COLS],
    train_clean[TARGET_TRAIN],
    random_state=RANDOM_SEED,
    n_jobs=-1,
)
mi_series = pd.Series(mi, index=FEATURE_COLS).sort_values(ascending=False)
SELECTED  = mi_series[mi_series > mi_series.max() * 0.01].head(TOP_K_FEAT).index.tolist()

print(f"  Features selectionnees : {len(SELECTED)}/{len(FEATURE_COLS)}")
print("  Top 10 :")
for feat in SELECTED[:10]:
    print(f"    {feat:<35} MI={mi_series[feat]:.4f}")

n_t = sum(1 for f in SELECTED if f in TECH_FEATURES)
n_s = sum(1 for f in SELECTED if f in SEASONAL_FEATURES)
n_f = sum(1 for f in SELECTED if f in fund_cols)
n_x = sum(1 for f in SELECTED if f in sector_cols)
print(f"\n  Repartition : technique={n_t} | saisonnier={n_s} | fondamental={n_f} | secteur={n_x}")

# ─────────────────────────────────────────────────────────────
# SECTION 7 — ENTRAÎNEMENT MODÈLE GLOBAL
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("7. ENTRAINEMENT MODELE GLOBAL (XGBoost Reg + Clf)")
print("=" * 64)

def prepare_xy(data, features, target, cap=1.0):
    clean = (data[features + [target]]
             .replace([np.inf, -np.inf], np.nan)
             .dropna())
    X     = clean[features].values
    y_reg = clean[target].clip(0, cap).values
    y_clf = (clean[target] > 0.5).astype(int).values
    return X, y_reg, y_clf, clean.index

X_train, y_train_reg, y_train_clf, _ = prepare_xy(train_df, SELECTED, TARGET_TRAIN, cap=1.0)
X_test,  y_test_reg,  y_test_clf,  _ = prepare_xy(test_df,  SELECTED, TARGET,       cap=80.0)

print(f"  Train : {X_train.shape} | Test : {X_test.shape}")

print("  Entrainement XGBRegressor...")
reg = XGBRegressor(objective='reg:squarederror', **XGB_PARAMS)
reg.fit(X_train, y_train_reg,
        eval_set=[(X_test, y_test_reg)], verbose=False)

print("  Entrainement XGBClassifier...")
clf = XGBClassifier(objective='binary:logistic', eval_metric='logloss', **XGB_PARAMS)
clf.fit(X_train, y_train_clf,
        eval_set=[(X_test, y_test_clf)], verbose=False)

print("  Modeles entraines.")

# ─────────────────────────────────────────────────────────────
# SECTION 8 — MODÈLES PAR SECTEUR
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("8. MODELES PAR SECTEUR")
print("=" * 64)

sector_models = {}
for secteur in sorted(df_feat['secteur'].unique()):
    tr_s = train_df[train_df['secteur'] == secteur]
    te_s = test_df[test_df['secteur']   == secteur]
    if len(tr_s) < 200:
        continue
    X_tr_s, y_tr_s, _, _ = prepare_xy(tr_s, SELECTED, TARGET_TRAIN, cap=1.0)
    X_te_s, y_te_s, _, _ = prepare_xy(te_s, SELECTED, TARGET,       cap=80.0)
    sp_params = {k: v for k, v in XGB_PARAMS.items()
                 if k not in ('early_stopping_rounds', 'n_estimators')}
    r_s = XGBRegressor(objective='reg:squarederror', n_estimators=400, **sp_params)
    r_s.fit(X_tr_s, y_tr_s, verbose=False)
    sector_models[secteur] = r_s
    sp_s = 0.0
    if len(X_te_s) > 10:
        sp_s, _ = spearmanr(r_s.predict(X_te_s), y_te_s)
    print(f"  {secteur:<20} -> {len(X_tr_s):>5} train | Spearman test = {sp_s:.4f}")

# ─────────────────────────────────────────────────────────────
# SECTION 9 — ÉVALUATION GLOBALE (test set)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("9. EVALUATION GLOBALE (test set 2021-2026)")
print("=" * 64)

pred_reg  = reg.predict(X_test)
pred_prob = clf.predict_proba(X_test)[:, 1]
pred_clf  = (pred_prob >= 0.5).astype(int)

sp, _  = spearmanr(pred_reg, y_test_reg)
rmse   = np.sqrt(mean_squared_error(y_test_reg, pred_reg))
mae    = mean_absolute_error(y_test_reg, pred_reg)
r2     = r2_score(y_test_reg, pred_reg)
acc    = accuracy_score(y_test_clf, pred_clf)
f1     = f1_score(y_test_clf, pred_clf, zero_division=0)
try:
    auc = roc_auc_score(y_test_clf, pred_prob)
except Exception:
    auc = float('nan')

print(f"\n  -- Regression -----------------------------------------")
print(f"  Spearman rho : {sp:.4f}")
print(f"  RMSE         : {rmse:.4f}")
print(f"  MAE          : {mae:.4f}")
print(f"  R2           : {r2:.4f}")
print(f"\n  -- Classification -------------------------------------")
print(f"  Accuracy     : {acc*100:.2f}%")
print(f"  F1-score     : {f1:.4f}")
print(f"  AUC-ROC      : {auc:.4f}")

# ─────────────────────────────────────────────────────────────
# SECTION 10 — WALK-FORWARD VALIDATION (SEMI-ANNUELLE)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("10. WALK-FORWARD VALIDATION (semi-annuelle, 2021-2024)")
print("=" * 64)
print("  Splits semi-annuels — fenetre test = 6 mois")

wf_results = []

# Splits tous les 6 mois : Jan 2021 → Jul 2023 (6 splits)
test_start     = pd.Timestamp('2021-01-01')
test_end       = df_feat['date'].max() - timedelta(days=HORIZON_DAYS)
half_year_starts = pd.date_range(start=test_start, end=test_end, freq='6MS')
MAX_SPLITS     = 6
half_year_starts = half_year_starts[:MAX_SPLITS]
print(f"  Nombre de splits : {len(half_year_starts)}")

for i, h_start in enumerate(half_year_starts):
    h_end = h_start + pd.DateOffset(months=6) - pd.Timedelta(days=1)

    tr = df_feat[(df_feat['date'] < h_start) &
                 (df_feat['symbol'].isin(liquid_symbols))]
    te = df_feat[(df_feat['date'] >= h_start) & (df_feat['date'] <= h_end)]

    if len(tr) < 1000 or len(te) < 10:
        continue

    X_tr, y_tr, _, _ = prepare_xy(tr, SELECTED, TARGET_TRAIN, cap=1.0)
    X_te, y_te, _, _ = prepare_xy(te, SELECTED, TARGET,       cap=80.0)

    if len(X_tr) < 500 or len(X_te) < 5:
        continue

    wf_params = {k: v for k, v in XGB_PARAMS.items()
                 if k not in ('early_stopping_rounds', 'n_estimators')}
    r_wf = XGBRegressor(objective='reg:squarederror', n_estimators=400, **wf_params)
    r_wf.fit(X_tr, y_tr, verbose=False)

    p_wf     = r_wf.predict(X_te)
    sp_wf, _ = spearmanr(p_wf, y_te)

    sem_label = f"{h_start.year}-S{'1' if h_start.month <= 6 else '2'}"
    wf_results.append({
        'semestre': sem_label,
        'spearman': round(sp_wf, 4),
        'n_test':   len(X_te),
    })
    print(f"  Split {i+1}/{len(half_year_starts)} ({sem_label}) — Spearman = {sp_wf:.4f}  N={len(X_te)}")

if wf_results:
    wf_df    = pd.DataFrame(wf_results)
    sp_mean  = wf_df['spearman'].mean()
    sp_std   = wf_df['spearman'].std()
    sp_pos   = (wf_df['spearman'] > 0).mean() * 100

    print(f"\n  -- Resultats Walk-Forward -------------------------")
    print(f"  Spearman moyen     : {sp_mean:.4f} +/- {sp_std:.4f}")
    print(f"  Semestres positifs : {sp_pos:.1f}%")
    print(f"  Min / Max          : {wf_df['spearman'].min():.4f} / {wf_df['spearman'].max():.4f}")
else:
    sp_mean, sp_std, sp_pos = 0.0, 0.0, 0.0
    wf_df = pd.DataFrame()

# ─────────────────────────────────────────────────────────────
# SECTION 11 — PALMARÈS ACTUEL
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("11. PALMARES ACTUEL (derniere observation)")
print("=" * 64)

last_obs = (df_feat.replace([np.inf, -np.inf], np.nan)
                   .groupby('symbol').last()
                   .reset_index())

avail = [f for f in SELECTED if f in last_obs.columns]
last_clean = last_obs[['symbol'] + avail].dropna().copy()

if not last_clean.empty:
    X_last = last_clean[avail].values
    last_clean['pred_alpha_%'] = reg.predict(X_last)
    last_clean['prob_hausse']  = clf.predict_proba(X_last)[:, 1] * 100
    last_clean['score']        = (last_clean['pred_alpha_%'].rank(pct=True) * 0.60 +
                                  last_clean['prob_hausse'].rank(pct=True)  * 0.40)
    last_clean['secteur']      = last_clean['symbol'].map(SECTOR_MAP).fillna('Autre')
    last_clean['liquide']      = last_clean['symbol'].isin(liquid_symbols)

    palmares_full = last_clean.sort_values('score', ascending=False).reset_index(drop=True)
    palmares_full['rang'] = palmares_full.index + 1
    palmares = palmares_full.head(10)

    print(f"\n  Top 10 — Horizon 6 Mois :")
    print(f"  (L=liquide, -=peu liquide)")
    print(f"  {'Rang':<5} {'Sym':<8}{'L':1} {'Secteur':<18} {'Alpha%':>8} {'Prob%':>7} {'Score':>7}")
    print(f"  {'-'*60}")
    for rang, (_, row) in enumerate(palmares.iterrows(), 1):
        liq_mk = "L" if row['liquide'] else "-"
        print(f"  {rang:<5} {row['symbol']:<8}{liq_mk} {row['secteur']:<18} "
              f"{row['pred_alpha_%']:>7.3f}  {row['prob_hausse']:>6.1f}% "
              f"{row['score']:>7.3f}")
    n_liq = palmares['liquide'].sum()
    print(f"\n  {n_liq}/10 titres liquides dans le top 10")

# ─────────────────────────────────────────────────────────────
# SECTION 12 — SAUVEGARDE BUNDLE
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("12. SAUVEGARDE BUNDLE")
print("=" * 64)

trained_at = datetime.now().strftime('%Y%m%d_%H%M')

wf_summary = {}
if wf_results:
    wf_summary = {
        'spearman_mean':          round(sp_mean, 4),
        'spearman_std':           round(sp_std,  4),
        'pct_semesters_positive': round(sp_pos,  1),
        'n_splits':               len(wf_results),
    }

bundle_6m = {
    'reg':              reg,
    'clf':              clf,
    'sector_models':    sector_models,
    'features':         SELECTED,
    'liquid_symbols':   liquid_symbols,
    'illiquid_symbols': illiquid_symbols,
    'sector_map':       SECTOR_MAP,
    'horizon':          'target_6m',
    'horizon_days':     HORIZON_DAYS,
    'trained_at':       trained_at,
    'version':          'v1_6m',
    'cutoff_train':     str(CUTOFF.date()),
    'evaluation': {
        'test_set': {
            'spearman': round(sp,  4),
            'rmse':     round(rmse, 4),
            'mae':      round(mae,  4),
            'r2':       round(r2,   4),
            'accuracy': round(acc,  4),
            'f1':       round(f1,   4),
            'auc_roc':  round(auc,  4) if not np.isnan(auc) else None,
        },
        'walk_forward': wf_summary,
    },
}

bundle_path = MODELS_DIR / f'bundle_6m_v1_{trained_at}.joblib'
joblib.dump(bundle_6m, bundle_path)

latest_path = MODELS_DIR / 'bundle_target_6m.joblib'
joblib.dump(bundle_6m, latest_path)

print(f"  Bundle sauvegarde : {bundle_path} ({bundle_path.stat().st_size/1024/1024:.1f} MB)")
print(f"  Bundle latest     : {latest_path}")

# ─────────────────────────────────────────────────────────────
# RÉSUMÉ FINAL
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("RESUME FINAL — MODELE 6 MOIS v1")
print("=" * 64)
print(f"""
  Features utilisees    : {len(SELECTED)} (sur {len(FEATURE_COLS)} disponibles)
    dont technique      : {n_t}
    dont saisonnier     : {n_s}
    dont fondamental    : {n_f}
    dont secteur        : {n_x}

  Modele global (test 2020-2026) :
    Spearman rho        : {sp:.4f}
    RMSE                : {rmse:.4f}
    MAE                 : {mae:.4f}
    R2                  : {r2:.4f}
    Accuracy            : {acc*100:.2f}%
    F1-score            : {f1:.4f}
    AUC-ROC             : {auc:.4f}

  Walk-forward semi-annuel ({len(wf_results)} splits) :
    Spearman moyen      : {sp_mean:.4f} +/- {sp_std:.4f}
    Semestres positifs  : {sp_pos:.1f}%

  Actions illiquides exclues de l'entrainement : {illiquid_symbols}
  Bundle sauvegarde     : {bundle_path.name}
""")
