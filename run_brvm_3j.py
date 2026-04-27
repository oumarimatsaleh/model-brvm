"""
BRVM ML Pipeline — Horizon 3 Jours (Microstructure)
=====================================================
Modèle court terme basé sur les MICROSTRUCTURES DE MARCHÉ de la BRVM.

Philosophie :
  La BRVM est un marché peu liquide sans HFT ni arbitrageurs.
  Les déséquilibres offre/demande persistent 3-5 jours.
  → On exploite l'inertie de prix et les pics de volume,
    PAS les fondamentaux (irrelevants sur 3 jours).

Features clés (microstructure BRVM) :
  - volume_spike        : pic de volume = signal fort sur marché étroit
  - streak_hausse       : nb jours consécutifs en hausse = inertie
  - hi_5j_ratio         : prix vs plus haut 5j = cassure de résistance
  - hl_ratio            : amplitude bougie = clarté du mouvement
  - jour_semaine        : lundi ≠ vendredi sur BRVM
  - past_var_7d         : variation passée SGI = continuation

Features EXCLUES intentionnellement :
  - RSI 14j  (trop lent pour 3j)
  - SMA 200  (irrelevant sur 3j)
  - Fondamentaux annuels (irrelevants sur 3j)

Cible : target_3j = rendement forward 3 jours vs BRVMTR_3j (alpha)

Lancement :
  python run_brvm_3j.py

Prérequis :
  - data/dataset_sgi_3d_*.csv         (python "dataset-gen (1).py" 3)
  - data/dataset_enrichi_1m_latest.csv (prepare_data_1m.py)
"""

import sys, warnings, logging
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import joblib
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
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
TOP_K_FEAT   = 15       # moins de features sur horizon court
TARGET       = 'target_relative'
TARGET_RAW   = 'target_3j'
HORIZON_DAYS = 3

MIN_LIQUIDITY_PCT = 0.05   # 5% — on garde presque tout (liquidité = signal ici)

# ── XGBoost 3j : arbres peu profonds, apprentissage rapide ───
# Patterns microstructure = simples et locaux → max_depth=3
XGB_PARAMS = dict(
    max_depth         = 3,
    learning_rate     = 0.05,
    n_estimators      = 300,
    subsample         = 0.80,
    colsample_bytree  = 0.80,
    min_child_weight  = 5,
    reg_alpha         = 0.05,
    reg_lambda        = 1.0,
    random_state      = RANDOM_SEED,
    n_jobs            = -1,
    early_stopping_rounds = 30,
)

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
    'ORGT': 'Services',   'SAFC': 'Industrie','SCRC': 'Autre',
    'SEMC': 'Autre',      'SHEC': 'Industrie','SICC': 'Industrie',
    'SNTS': 'Autre',      'SOGC': 'Services', 'SPHC': 'Sante',
    'STAC': 'Agroalimentaire', 'SVOC': 'Energie',
    'TTLC': 'Energie',    'TTLS': 'Energie',
    'FTSC': 'Finance',    'LNBB': 'Autre',
}

# ─────────────────────────────────────────────────────────────
# SECTION 1 — CHARGEMENT
# ─────────────────────────────────────────────────────────────
print("=" * 64)
print("1. CHARGEMENT DES DONNEES")
print("=" * 64)

enriched_files = (
    sorted(DATA_DIR.glob('dataset_enrichi_1m_latest.csv')) +
    sorted(DATA_DIR.glob('dataset_enrichi_1m_*.csv'), reverse=True)
)
if not enriched_files:
    raise FileNotFoundError("dataset_enrichi_1m_latest.csv introuvable.")

df = pd.read_csv(enriched_files[0])
df['date'] = pd.to_datetime(df['date'])

# Nettoyer cibles autres horizons
for col in ['target_1m', 'target_relative', 'target_future_variation_30d',
            'target_3m', 'target_6m', 'target_12m']:
    if col in df.columns:
        df.drop(columns=[col], inplace=True)

print(f"  Enrichi  : {enriched_files[0].name}")
print(f"  Lignes   : {len(df):,} | Symboles : {df['symbol'].nunique()}")

# Cible 3j SGI
sgi_3d = (
    sorted(DATA_DIR.glob('dataset_sgi_3d_*.csv'), reverse=True) +
    sorted(Path('.').glob('dataset_sgi_3d_*.csv'), reverse=True)
)
if not sgi_3d:
    raise FileNotFoundError(
        "dataset_sgi_3d_*.csv introuvable.\n"
        "Lancez : python \"dataset-gen (1).py\" 3"
    )

df_sgi = pd.read_csv(sgi_3d[0])
df_sgi['date'] = pd.to_datetime(df_sgi['date'])

# Renommer la colonne cible (peut être target_future_variation_3d ou target_3j)
for col in df_sgi.columns:
    if 'variation' in col.lower() and '3' in col:
        df_sgi.rename(columns={col: TARGET_RAW}, inplace=True)
        break

keep = ['date', 'symbol', TARGET_RAW]
if 'past_variation_7d' in df_sgi.columns:
    keep.append('past_variation_7d')
df_sgi = df_sgi[[c for c in keep if c in df_sgi.columns]]

print(f"  SGI 3j   : {sgi_3d[0].name}")
print(f"  Lignes   : {len(df_sgi):,} | Target : {TARGET_RAW}")

df['symbol']     = df['symbol'].str.upper().str.strip()
df_sgi['symbol'] = df_sgi['symbol'].str.upper().str.strip()
df = df.merge(df_sgi, on=['date', 'symbol'], how='left')
df.sort_values(['symbol', 'date'], inplace=True)
df.reset_index(drop=True, inplace=True)

n_with = df[TARGET_RAW].notna().sum()
print(f"\n  Fusion   : {len(df):,} lignes")
print(f"  Avec target_3j : {n_with:,} ({n_with/len(df)*100:.1f}%)")
print(f"  Periode  : {df['date'].min().date()} -> {df['date'].max().date()}")

# ── FIX 1 : Volume 0 ─────────────────────────────────────────
print("\n" + "-" * 48)
print("  Filtrage volume=0")
print("-" * 48)
if 'volume' in df.columns:
    n_bef        = len(df)
    zero_vol     = df['volume'] <= 0
    last_obs_idx = df.groupby('symbol')['date'].idxmax()
    df = df[~zero_vol | df.index.isin(last_obs_idx)].reset_index(drop=True)
    print(f"  Supprimees : {n_bef - len(df):,} lignes")

# ── FIX 2 : Cible relative (alpha vs BRVMTR 3j) ──────────────
print("\n" + "-" * 48)
print("  Cible relative 3j (alpha vs BRVMTR)")
print("-" * 48)
if 'market_ret_1d' in df.columns and TARGET_RAW in df.columns:
    mkt_daily  = (df[['date', 'market_ret_1d']]
                  .drop_duplicates('date').sort_values('date')
                  .set_index('date')['market_ret_1d'])
    mkt_fwd3   = mkt_daily.iloc[::-1].rolling(3, min_periods=2).sum().iloc[::-1]
    mkt_fwd3.name = 'mkt_fwd3'
    df = df.merge(mkt_fwd3.reset_index(), on='date', how='left')
    df[TARGET] = df[TARGET_RAW] - (np.expm1(df['mkt_fwd3'].fillna(0)) * 100)
    df.drop(columns=['mkt_fwd3'], inplace=True)
    pct_pos = (df[TARGET] > 0).mean() * 100
    print(f"  target_relative = target_3j - BRVMTR_3j")
    print(f"  Alpha positif   : {pct_pos:.1f}%")
else:
    TARGET = TARGET_RAW
    df[TARGET] = df[TARGET_RAW]

# ── FIX 3 : Filtre liquidité ──────────────────────────────────
print("\n" + "-" * 48)
print("  Filtre liquidite")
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

# ── FIX 4 : Rang croisé ──────────────────────────────────────
print("\n" + "-" * 48)
print("  Normalisation rang par date")
print("-" * 48)
TARGET_RANK  = f'{TARGET}_rank'
df[TARGET_RANK] = df.groupby('date')[TARGET].rank(pct=True, method='average')
TARGET_TRAIN = TARGET_RANK
print(f"  Entrainement sur : {TARGET_RANK}")

# ─────────────────────────────────────────────────────────────
# SECTION 2 — FEATURE ENGINEERING MICROSTRUCTURE BRVM
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("2. FEATURE ENGINEERING MICROSTRUCTURE BRVM")
print("=" * 64)
print("  (Volume, inertie de prix, calendrier, structure de bougie)")

def engineer_microstructure(df):
    chunks  = []
    symbols = df['symbol'].unique()

    for i, sym in enumerate(symbols):
        if i % 10 == 0:
            print(f"  {i}/{len(symbols)} actions...", end='\r')

        g = df[df['symbol'] == sym].sort_values('date').copy()
        p = g['close_price']
        v = g['volume']
        h = g['High']  if 'High'  in g.columns else p
        l = g['Low']   if 'Low'   in g.columns else p
        o = g['Open']  if 'Open'  in g.columns else p

        # ══════════════════════════════════════════════
        # A. MICROSTRUCTURE DE VOLUME
        # ══════════════════════════════════════════════

        # Pic de volume : signal #1 sur marché étroit
        # Volume élevé = gros acteur entre en jeu = signal directionnel
        v5   = v.rolling(5).mean()
        v10  = v.rolling(10).mean()
        v20  = v.rolling(20).mean()
        g['volume_spike_5']  = v / (v5  + 1e-9)   # vs moyenne 5j
        g['volume_spike_10'] = v / (v10 + 1e-9)   # vs moyenne 10j
        g['volume_spike_20'] = v / (v20 + 1e-9)   # vs moyenne 20j

        # Tendance du volume sur 3j (accélération ou décélération)
        v3 = v.rolling(3).mean()
        g['volume_trend_3j'] = v3 / (v10 + 1e-9)  # volume récent vs moyen

        # Volume × direction (signal combiné)
        ret_1d = p.pct_change(1)
        g['volume_x_ret']    = g['volume_spike_20'] * ret_1d.clip(-0.1, 0.1)

        # Log volume (distribution plus normale)
        g['log_volume'] = np.log1p(v)

        # ══════════════════════════════════════════════
        # B. INERTIE DE PRIX (spécifique BRVM)
        # ══════════════════════════════════════════════

        # Retours très courts (1, 2, 3 jours)
        for w in [1, 2, 3, 5]:
            g[f'ret_{w}d'] = p.pct_change(w)

        # Streak : nb de jours consécutifs dans la même direction
        # Sur BRVM, un streak de 2-3 jours = fort signal de continuation
        direction = np.sign(ret_1d)
        streak = []
        count  = 0
        prev   = 0
        for d in direction:
            if pd.isna(d) or d == 0:
                streak.append(0)
                count = 0
                prev  = 0
            elif d == prev:
                count += 1
                streak.append(count if d > 0 else -count)
            else:
                count = 1
                prev  = d
                streak.append(count if d > 0 else -count)
        g['streak']          = streak                    # positif=hausse, négatif=baisse
        g['streak_abs']      = np.abs(streak)            # intensité du streak
        g['streak_positive'] = (np.array(streak) > 0).astype(int)

        # Prix vs plus haut/bas récent (cassures = signal fort)
        g['hi_3j_ratio'] = p / (p.rolling(3).max()  + 1e-9)  # proche du plus haut 3j ?
        g['hi_5j_ratio'] = p / (p.rolling(5).max()  + 1e-9)  # proche du plus haut 5j ?
        g['lo_3j_ratio'] = p / (p.rolling(3).min()  + 1e-9)  # au-dessus du plus bas 3j ?
        g['lo_5j_ratio'] = p / (p.rolling(5).min()  + 1e-9)

        # ══════════════════════════════════════════════
        # C. STRUCTURE DE BOUGIE (bid-ask approximé)
        # ══════════════════════════════════════════════

        # Amplitude de la bougie : petite amplitude = momentum clair
        g['hl_ratio']     = (h - l) / (p + 1e-9)         # amplitude / prix
        g['close_vs_hl']  = (p - l) / (h - l + 1e-9)     # position dans la bougie [0,1]
        g['body_ratio']   = (p - o) / (h - l + 1e-9)     # corps / mèche
        g['upper_shadow'] = (h - p.clip(upper=h)) / (h - l + 1e-9)  # mèche haute
        g['lower_shadow'] = (p.clip(lower=l) - l) / (h - l + 1e-9)  # mèche basse

        # Gap d'ouverture (si Open disponible)
        g['gap_open']     = (o - p.shift(1)) / (p.shift(1) + 1e-9)

        # ══════════════════════════════════════════════
        # D. INDICATEURS COURTS (adaptés au 3j)
        # ══════════════════════════════════════════════

        # EMA très courtes (pas de SMA 200 ici !)
        ema3  = p.ewm(span=3,  adjust=False).mean()
        ema5  = p.ewm(span=5,  adjust=False).mean()
        ema10 = p.ewm(span=10, adjust=False).mean()
        g['price_vs_ema3']  = p / (ema3  + 1e-9) - 1
        g['price_vs_ema5']  = p / (ema5  + 1e-9) - 1
        g['price_vs_ema10'] = p / (ema10 + 1e-9) - 1
        g['ema3_vs_ema10']  = ema3 / (ema10 + 1e-9) - 1   # croisement rapide

        # RSI très court (7j seulement — le 14j est trop lent)
        delta = p.diff()
        gain  = delta.clip(lower=0).rolling(7).mean()
        loss  = (-delta.clip(upper=0)).rolling(7).mean()
        g['rsi_7'] = 100 - (100 / (1 + gain / (loss + 1e-9)))

        # Volatilité très courte
        g['vol_3d'] = ret_1d.rolling(3).std()
        g['vol_5d'] = ret_1d.rolling(5).std()

        # ══════════════════════════════════════════════
        # E. CALENDRIER BRVM
        # ══════════════════════════════════════════════
        # Effets calendaires très marqués sur marché peu liquide

        g['jour_semaine']    = g['date'].dt.dayofweek     # 0=lundi, 4=vendredi
        g['jour_mois']       = g['date'].dt.day
        g['est_lundi']       = (g['date'].dt.dayofweek == 0).astype(int)
        g['est_vendredi']    = (g['date'].dt.dayofweek == 4).astype(int)
        g['fin_mois']        = (g['date'].dt.day >= 25).astype(int)
        g['debut_mois']      = (g['date'].dt.day <= 5).astype(int)

        # ══════════════════════════════════════════════
        # F. SIGNAL SGI (déjà fourni dans les données)
        # ══════════════════════════════════════════════
        if 'past_variation_7d' in g.columns:
            g['past_var_7d'] = g['past_variation_7d']

        chunks.append(g)

    print()
    return pd.concat(chunks).sort_values(['symbol', 'date']).reset_index(drop=True)

df_feat = engineer_microstructure(df)

# ── Features BRVM spécifiques (Limit Up/Down, T+3, Suspension) ──
print("\n  Ajout features BRVM specifiques...")
df_feat = add_brvm_features(df_feat)
print(f"  Features BRVM ajoutees : {[f for f in BRVM_FEATURE_COLS if f in df_feat.columns]}")

# ─────────────────────────────────────────────────────────────
# SECTION 3 — SECTEURS
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("3. SECTEURS")
print("=" * 64)
df_feat['secteur']  = df_feat['symbol'].map(SECTOR_MAP).fillna('Autre')
sector_dummies      = pd.get_dummies(df_feat['secteur'], prefix='secteur')
sector_cols         = sector_dummies.columns.tolist()
df_feat = pd.concat([df_feat, sector_dummies], axis=1)
print(f"  Secteurs : {sorted(df_feat['secteur'].unique())}")

# ─────────────────────────────────────────────────────────────
# Définition des features (microstructure uniquement)
# ─────────────────────────────────────────────────────────────
MICRO_FEATURES = [
    # Volume — signal #1
    'volume_spike_5', 'volume_spike_10', 'volume_spike_20',
    'volume_trend_3j', 'volume_x_ret', 'log_volume',
    # Inertie de prix
    'ret_1d', 'ret_2d', 'ret_3d', 'ret_5d',
    'streak', 'streak_abs', 'streak_positive',
    'hi_3j_ratio', 'hi_5j_ratio', 'lo_3j_ratio', 'lo_5j_ratio',
    # Structure de bougie
    'hl_ratio', 'close_vs_hl', 'body_ratio',
    'upper_shadow', 'lower_shadow', 'gap_open',
    # Indicateurs courts
    'price_vs_ema3', 'price_vs_ema5', 'price_vs_ema10', 'ema3_vs_ema10',
    'rsi_7', 'vol_3d', 'vol_5d',
    # Calendrier BRVM
    'jour_semaine', 'jour_mois',
    'est_lundi', 'est_vendredi', 'fin_mois', 'debut_mois',
    # Signal SGI passé
    'past_var_7d',
]

# Features enrichies marché (gardées — contexte marché utile même à 3j)
MARKET_FEATURES = [
    'market_ret_1d', 'market_ret_5d', 'market_vol_20d', 'market_rsi',
    'hl_ratio', 'close_vs_hl',
]
MARKET_FEATURES = [f for f in MARKET_FEATURES if f in df_feat.columns and f not in MICRO_FEATURES]

FEATURE_COLS = list(dict.fromkeys(
    [f for f in MICRO_FEATURES    if f in df_feat.columns] +
    [f for f in MARKET_FEATURES   if f in df_feat.columns] +
    [f for f in sector_cols       if f in df_feat.columns] +
    [f for f in BRVM_FEATURE_COLS if f in df_feat.columns]
))

print(f"\n  Total features disponibles : {len(FEATURE_COLS)}")
print(f"    Microstructure : {len([f for f in MICRO_FEATURES if f in FEATURE_COLS])}")
print(f"    Marche         : {len([f for f in MARKET_FEATURES if f in FEATURE_COLS])}")
print(f"    Secteurs       : {len([f for f in sector_cols if f in FEATURE_COLS])}")

# ─────────────────────────────────────────────────────────────
# SECTION 4 — SPLIT TEMPOREL
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("4. SPLIT TEMPOREL (cutoff 2020-12-31)")
print("=" * 64)

CUTOFF       = pd.Timestamp('2020-12-31')
test_df      = df_feat[df_feat['date'] >  CUTOFF].copy()
train_df_all = df_feat[df_feat['date'] <= CUTOFF].copy()
train_df     = train_df_all[train_df_all['symbol'].isin(liquid_symbols)].copy()

n_rem = len(train_df_all) - len(train_df)
print(f"  Cutoff : {CUTOFF.date()}")
print(f"  Train  : {len(train_df):,} obs | {train_df['symbol'].nunique()} actions")
print(f"  Test   : {len(test_df):,} obs | {test_df['symbol'].nunique()} actions")

# ─────────────────────────────────────────────────────────────
# SECTION 5 — SÉLECTION FEATURES (MI)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("5. SELECTION FEATURES (Mutual Information)")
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
print("  Top features :")
for feat in SELECTED[:10]:
    print(f"    {feat:<30} MI={mi_series[feat]:.4f}")

# ─────────────────────────────────────────────────────────────
# SECTION 6 — ENTRAÎNEMENT
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("6. ENTRAINEMENT (XGBoost Reg + Clf)")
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
X_test,  y_test_reg,  y_test_clf,  _ = prepare_xy(test_df,  SELECTED, TARGET,       cap=10.0)

print(f"  Train : {X_train.shape} | Test : {X_test.shape}")

reg = XGBRegressor(objective='reg:squarederror', **XGB_PARAMS)
reg.fit(X_train, y_train_reg, eval_set=[(X_test, y_test_reg)], verbose=False)

clf = XGBClassifier(objective='binary:logistic', eval_metric='logloss', **XGB_PARAMS)
clf.fit(X_train, y_train_clf, eval_set=[(X_test, y_test_clf)], verbose=False)
print("  Modeles entraines.")

# ─────────────────────────────────────────────────────────────
# SECTION 7 — ÉVALUATION TEST SET
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("7. EVALUATION (test set 2021-2026)")
print("=" * 64)

pred_reg  = reg.predict(X_test)
pred_prob = clf.predict_proba(X_test)[:, 1]
pred_clf  = (pred_prob >= 0.5).astype(int)

sp, _  = spearmanr(pred_reg, y_test_reg)
acc    = accuracy_score(y_test_clf, pred_clf)
f1     = f1_score(y_test_clf, pred_clf, zero_division=0)
try:    auc = roc_auc_score(y_test_clf, pred_prob)
except: auc = float('nan')

print(f"  Spearman rho : {sp:.4f}")
print(f"  Accuracy     : {acc*100:.2f}%")
print(f"  F1-score     : {f1:.4f}")
print(f"  AUC-ROC      : {auc:.4f}")

# ─────────────────────────────────────────────────────────────
# SECTION 8 — WALK-FORWARD MENSUEL
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("8. WALK-FORWARD (mensuel, 2021-2024)")
print("=" * 64)

wf_results = []
month_starts = pd.date_range('2021-01-01', '2024-12-01', freq='MS')[:36]
print(f"  Nombre de splits : {len(month_starts)}")

for i, m_start in enumerate(month_starts):
    m_end = m_start + pd.offsets.MonthEnd(0)
    tr = df_feat[(df_feat['date'] < m_start) & df_feat['symbol'].isin(liquid_symbols)]
    te = df_feat[(df_feat['date'] >= m_start) & (df_feat['date'] <= m_end)]
    if len(tr) < 500 or len(te) < 10: continue
    X_tr, y_tr, _, _ = prepare_xy(tr, SELECTED, TARGET_TRAIN, cap=1.0)
    X_te, y_te, _, _ = prepare_xy(te, SELECTED, TARGET, cap=10.0)
    if len(X_tr) < 200 or len(X_te) < 5: continue
    wf_params = {k: v for k, v in XGB_PARAMS.items() if k not in ('early_stopping_rounds', 'n_estimators')}
    r_wf = XGBRegressor(objective='reg:squarederror', n_estimators=200, **wf_params)
    r_wf.fit(X_tr, y_tr, verbose=False)
    sp_wf, _ = spearmanr(r_wf.predict(X_te), y_te)
    wf_results.append({'mois': m_start.strftime('%Y-%m'), 'spearman': round(sp_wf, 4), 'n': len(X_te)})
    if (i + 1) % 6 == 0:
        recent = [r['spearman'] for r in wf_results[-6:]]
        print(f"  Split {i+1}/{len(month_starts)} — Spearman moyen (6 derniers) = {np.mean(recent):.4f}")

if wf_results:
    wf_df   = pd.DataFrame(wf_results)
    sp_mean = wf_df['spearman'].mean()
    sp_std  = wf_df['spearman'].std()
    sp_pos  = (wf_df['spearman'] > 0).mean() * 100
    print(f"\n  Spearman moyen : {sp_mean:.4f} +/- {sp_std:.4f}")
    print(f"  Mois positifs  : {sp_pos:.1f}% ({int(sp_pos/100*len(wf_df))}/{len(wf_df)})")
    print(f"  Min / Max      : {wf_df['spearman'].min():.4f} / {wf_df['spearman'].max():.4f}")
else:
    sp_mean, sp_std, sp_pos = 0.0, 0.0, 0.0
    wf_df = pd.DataFrame()

# ─────────────────────────────────────────────────────────────
# SECTION 9 — PALMARÈS ACTUEL
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("9. PALMARES ACTUEL (derniere observation)")
print("=" * 64)

last_obs   = (df_feat.replace([np.inf, -np.inf], np.nan)
                     .groupby('symbol').last().reset_index())
avail      = [f for f in SELECTED if f in last_obs.columns]
last_clean = last_obs[['symbol'] + avail].dropna(subset=avail).copy()

if not last_clean.empty:
    X_last = last_clean[avail].values
    last_clean['pred_alpha']  = reg.predict(X_last)
    last_clean['prob_hausse'] = clf.predict_proba(X_last)[:, 1] * 100
    last_clean['score']       = (last_clean['pred_alpha'].rank(pct=True)  * 0.60 +
                                 last_clean['prob_hausse'].rank(pct=True) * 0.40)
    last_clean['secteur']     = last_clean['symbol'].map(SECTOR_MAP).fillna('Autre')
    last_clean['liquide']     = last_clean['symbol'].isin(liquid_symbols)

    palmares = last_clean.sort_values('score', ascending=False).head(10).reset_index(drop=True)
    print(f"\n  Top 10 — Horizon 3 Jours :")
    print(f"  {'#':<4} {'Sym':<8}{'L':1} {'Secteur':<18} {'Alpha':>7} {'Prob%':>7} {'Score':>7}")
    print(f"  {'-'*58}")
    for i, (_, row) in enumerate(palmares.iterrows()):
        liq = 'L' if row['liquide'] else '-'
        print(f"  {i+1:<4} {row['symbol']:<8}{liq} {row['secteur']:<18} "
              f"{row['pred_alpha']:>6.4f}  {row['prob_hausse']:>6.1f}% {row['score']:>6.3f}")

# ─────────────────────────────────────────────────────────────
# SECTION 10 — SAUVEGARDE BUNDLE
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("10. SAUVEGARDE BUNDLE")
print("=" * 64)

trained_at = datetime.now().strftime('%Y%m%d_%H%M')
wf_summary = {}
if wf_results:
    wf_summary = {
        'spearman_mean':    round(sp_mean, 4),
        'spearman_std':     round(sp_std,  4),
        'pct_mois_positif': round(sp_pos,  1),
        'n_splits':         len(wf_results),
    }

bundle = {
    'reg':              reg,
    'clf':              clf,
    'features':         SELECTED,
    'liquid_symbols':   liquid_symbols,
    'illiquid_symbols': illiquid_symbols,
    'sector_map':       SECTOR_MAP,
    'horizon':          'target_3j',
    'horizon_days':     HORIZON_DAYS,
    'trained_at':       trained_at,
    'version':          'v1_3j_microstructure',
    'cutoff_train':     str(CUTOFF.date()),
    'evaluation': {
        'test_set': {
            'spearman': round(sp,  4),
            'accuracy': round(acc, 4),
            'f1':       round(f1,  4),
            'auc_roc':  round(auc, 4) if not np.isnan(auc) else None,
        },
        'walk_forward': wf_summary,
    },
}

bundle_path = MODELS_DIR / f'bundle_3j_v1_{trained_at}.joblib'
latest_path = MODELS_DIR / 'bundle_target_3j.joblib'
joblib.dump(bundle, bundle_path)
joblib.dump(bundle, latest_path)
print(f"  Bundle : {bundle_path} ({bundle_path.stat().st_size/1024/1024:.1f} MB)")
print(f"  Latest : {latest_path}")

print(f"""
RESUME FINAL — MODELE 3 JOURS (Microstructure BRVM)
  Features : {len(SELECTED)} microstructure (sur {len(FEATURE_COLS)} disponibles)
  Test  Spearman : {sp:.4f}  |  AUC: {auc:.4f}  |  Acc: {acc:.1%}
  WF    Spearman : {sp_mean:.4f} +/- {sp_std:.4f}  ({sp_pos:.0f}% mois positifs)
  Bundle : {latest_path}
""")
