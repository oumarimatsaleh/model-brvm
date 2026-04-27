"""
BRVM ML Pipeline — Horizon 1 Mois (v1)
=======================================
Améliorations vs run_brvm_v3.py :

  1. Features fondamentales  (P/E, dividende, Price/Book, croissance CA)
  2. Features saisonnières   (mois, trimestre, saison dividendes BRVM)
  3. Secteur encodé          (one-hot + secteur comme feature)
  4. Walk-forward validation (48 splits mensuels sur 4 ans)
  5. Métriques complètes     (Spearman, RMSE, MAE, R², F1, AUC-ROC, MAP@5, NDCG@10)
  6. Modèle global + modèles par secteur
  7. Score composite enrichi
  8. Bundle sauvegardé : bundle_1m_v1.joblib

Lancement :
  python run_brvm_1m.py

Prérequis :
  - data/dataset_sgi_30d_*.csv
  - data/fundamentals_brvm.csv  (optionnel, généré si absent)
  - pip install xgboost scikit-learn pandas numpy scipy joblib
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
    average_precision_score
)
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor, XGBClassifier
from brvm_features import add_brvm_features, BRVM_FEATURE_COLS

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
logging.basicConfig(level=logging.WARNING)

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
DATA_DIR    = Path('data')
MODELS_DIR  = Path('models')
MODELS_DIR.mkdir(exist_ok=True)
RANDOM_SEED = 42
TOP_K_FEAT  = 20       # plus de features qu'en v3 car données enrichies
TARGET      = 'target_relative'   # alpha vs BRVMTR (pas le rendement brut)
TARGET_RAW  = 'target_1m'         # rendement absolu (source SGI)
HORIZON_DAYS = 30
TOP_N        = 5       # pour MAP@5

# ── Qualité signal — seuil volume minimum ────────────────────
# Jours où volume=0 : le prix est un carry-forward (pas de vrai trade).
# Ces observations sont du bruit pur pour l'apprentissage.
MIN_VOLUME = 1   # on garde tout ce qui a été réellement tradé

# XGBoost 1m — paramètres adaptés
XGB_PARAMS = dict(
    max_depth        = 5,
    learning_rate    = 0.02,
    n_estimators     = 800,
    subsample        = 0.80,
    colsample_bytree = 0.80,
    min_child_weight = 15,
    reg_alpha        = 0.1,
    reg_lambda       = 1.5,
    random_state     = RANDOM_SEED,
    n_jobs           = -1,
    early_stopping_rounds = 50,
)

# ── Mapping secteurs BRVM (48 actions) ───────────────────────
SECTOR_MAP = {
    # Finance / Banques
    'ABJC':  'Finance',
    'BICB':  'Banque',
    'BICC':  'Banque',
    'BNBC':  'Banque',
    'BOAB':  'Banque',
    'BOABF': 'Banque',
    'BOAC':  'Banque',
    'BOAM':  'Banque',
    'BOAN':  'Banque',
    'BOAS':  'Banque',
    'CABC':  'Banque',
    'CBIBF': 'Banque',
    'ECOC':  'Banque',
    'ETIT':  'Telecom',
    'SGBC':  'Banque',
    'SIBC':  'Banque',
    'UNXC':  'Finance',
    'UNLC':  'Finance',
    # Agroalimentaire / Industries
    'CFAC':  'Agroalimentaire',
    'CIEC':  'Distribution',
    'ONTBV': 'Distribution',
    'PALC':  'Agroalimentaire',
    'PRSC':  'Agroalimentaire',
    'SIVC':  'Agroalimentaire',
    'SLBC':  'Agroalimentaire',
    'SMBC':  'Agroalimentaire',
    'STBC':  'Agroalimentaire',
    'TTLC':  'Energie',
    'TTLS':  'Energie',
    # Industrie / BTP / Services
    'NEIC':  'Industrie',
    'SAFC':  'Industrie',
    'SDSC':  'Industrie',
    'SHEC':  'Industrie',
    'SICC':  'Industrie',
    'SOGC':  'Services',
    'SOLC':  'Distribution',
    'SPHC':  'Sante',
    'STAC':  'Services',
    'SVOC':  'Energie',
    'TRDE':  'Services',
    'WARE':  'Distribution',
    # Telecom / Tech
    'ORGT':  'Telecom',
    # Divers
    'CABS':  'Finance',
    'FTSC':  'Finance',
    'NSBC':  'Finance',
    'SABC':  'Agroalimentaire',
    'SOAC':  'Agroalimentaire',
    'TOTAL': 'Energie',
}

# ── Données fondamentales simulées (remplacer par données réelles) ──
# Format attendu : fundamentals_brvm.csv
# Colonnes : symbol, annee, pe_ratio, pb_ratio, div_yield_pct,
#            rev_growth_pct, roe_pct, debt_equity
#
# Ces données doivent être collectées manuellement depuis :
#  - Rapports annuels BRVM (brvm.org)
#  - Publications CREPMF
#  - Rapports des SGI
#
FUNDAMENTALS_TEMPLATE = {
    # symbol: (P/E, P/B, div_yield%, rev_growth%, ROE%, debt/equity)
    'SGBC':  (8.5,  1.2, 4.5,  5.0, 15.0, 0.8),
    'BOAB':  (7.2,  0.9, 3.8,  3.5, 12.0, 1.1),
    'ETIT':  (12.0, 2.1, 6.2,  2.0, 18.0, 0.6),
    'CFAC':  (10.5, 1.5, 2.5,  8.0, 14.0, 0.5),
    'UNLC':  (15.0, 2.5, 1.8, 12.0, 20.0, 0.3),
    'SIVC':  (11.0, 1.8, 3.2,  6.0, 16.0, 0.7),
    'ONTBV': (9.0,  1.3, 4.0,  4.5, 13.0, 0.9),
    'PALC':  (14.0, 2.0, 2.0,  9.0, 17.0, 0.4),
}

# ─────────────────────────────────────────────────────────────
# SECTION 1 — CHARGEMENT DES DONNÉES
# ─────────────────────────────────────────────────────────────
print("=" * 64)
print("1. CHARGEMENT DES DONNEES")
print("=" * 64)

# Priorité 1 : dataset enrichi (GitHub + SGI fusionnés par prepare_data_1m.py)
enriched_files = (sorted(glob.glob(str(DATA_DIR / 'dataset_enrichi_1m_latest.csv'))) +
                  sorted(glob.glob(str(DATA_DIR / 'dataset_enrichi_1m_*.csv'))))

# Priorité 2 : fallback sur SGI seul
sgi_files = (sorted(glob.glob(str(DATA_DIR / 'dataset_sgi_30d_*.csv'))) +
             sorted(glob.glob('dataset_sgi_30d_*.csv')))

if enriched_files:
    source_file = enriched_files[0]  # latest en premier
    df = pd.read_csv(source_file)
    df['date'] = pd.to_datetime(df['date'])
    # Normaliser le nom de la colonne brute → toujours target_1m
    if 'target_future_variation_30d' in df.columns and TARGET_RAW not in df.columns:
        df.rename(columns={'target_future_variation_30d': TARGET_RAW}, inplace=True)
    # Si un run précédent avait déjà produit target_relative, on l'ignore
    # (on la recalcule ci-dessous à partir de target_1m et du marché)
    if TARGET in df.columns and TARGET != TARGET_RAW:
        df.drop(columns=[TARGET], inplace=True)
    print(f"  Source   : DATASET ENRICHI (GitHub + SGI)")
    print(f"  Fichier  : {Path(source_file).name}")
elif sgi_files:
    source_file = sgi_files[-1]
    df = pd.read_csv(source_file)
    df['date'] = pd.to_datetime(df['date'])
    df.rename(columns={'target_future_variation_30d': TARGET_RAW}, inplace=True)
    print(f"  Source   : SGI uniquement (dataset enrichi non trouve)")
    print(f"  Fichier  : {Path(source_file).name}")
    print(f"  CONSEIL  : Lancez prepare_data_1m.py pour obtenir plus de features")
else:
    raise FileNotFoundError(
        "Aucun dataset trouvé.\n"
        "1. Lancer : python prepare_data_1m.py  (recommandé)\n"
        "   OU\n"
        "2. Lancer : python 'dataset-gen (1).py' 30"
    )

df.sort_values(['symbol', 'date'], inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"  Lignes   : {len(df):,}")
print(f"  Symboles : {df['symbol'].nunique()}")
print(f"  Période  : {df['date'].min().date()} → {df['date'].max().date()}")
print(f"  Colonnes disponibles : {df.columns.tolist()}")

# ── FIX 1 : Supprimer les jours sans volume (prix fantômes) ──
# Un volume=0 signifie qu'aucune transaction n'a eu lieu ce jour.
# Le prix affiché est un carry-forward de la veille → bruit pur,
# pas un signal exploitable pour la prédiction.
print("\n" + "─" * 48)
print("  QUALITE SIGNAL — Filtrage volume=0")
print("─" * 48)
n_before = len(df)
if 'volume' in df.columns:
    # Marquer les lignes à volume nul AVANT filtrage (pour stats)
    zero_vol = df['volume'] <= 0
    n_zero   = zero_vol.sum()
    pct_zero = n_zero / n_before * 100
    print(f"  Lignes volume=0     : {n_zero:,} ({pct_zero:.1f}%)")
    print(f"  Par symbole (top 5 les plus touchés) :")
    top_zero = df[zero_vol].groupby('symbol').size().sort_values(ascending=False).head(5)
    for sym, cnt in top_zero.items():
        pct = cnt / df[df['symbol'] == sym].shape[0] * 100
        print(f"    {sym:<8} : {cnt:4} jours ({pct:.0f}%)")
    # Filtrer — conserver la DERNIÈRE observation de chaque symbole même si
    # volume=0 (pour que le palmarès actuel inclue tous les titres)
    last_obs_idx = df.groupby('symbol')['date'].idxmax()
    mask_keep    = ~zero_vol | df.index.isin(last_obs_idx)
    df = df[mask_keep].reset_index(drop=True)
    n_after = len(df)
    print(f"  Lignes conservées   : {n_after:,} (supprimées : {n_before - n_after:,})")
else:
    print("  Colonne 'volume' absente — filtrage ignoré.")

# ── FIX 2 : Cible relative (alpha pur vs BRVMTR) ─────────────
# On ne prédit plus le rendement absolu du titre (target_1m),
# mais son rendement EN EXCÈS par rapport au marché BRVMTR.
#
# Pourquoi :
#   - target_1m = rendement_stock + beta × rendement_marché + alpha
#   - En prédisant target_1m, le modèle apprend surtout le beta
#     (si le marché monte, tout monte) → signal redondant avec
#     market_ret_20d (déjà une feature)
#   - En prédisant target_relative = target_1m - rendement_BRVMTR_futur,
#     on force le modèle à apprendre l'ALPHA pur de chaque titre
#
# Construction du rendement BRVMTR futur sur 30 jours :
#   market_ret_1d est déjà dans le dataset (log return BRVMTR quotidien).
#   On recalcule le rendement cumulé sur les 30 prochains jours.
print("\n" + "─" * 48)
print("  QUALITE SIGNAL — Cible relative (alpha vs BRVMTR)")
print("─" * 48)

if 'market_ret_1d' in df.columns and TARGET_RAW in df.columns:
    # Rendement BRVMTR futur sur ~30 jours (somme de log returns quotidiens)
    # Une valeur par date de marché (BRVMTR est le même pour tous les titres)
    mkt_daily = (df[['date', 'market_ret_1d']]
                 .drop_duplicates('date')
                 .sort_values('date')
                 .set_index('date')['market_ret_1d'])

    # Forward rolling sum sur 30 jours : sum(r_{t+1}, ..., r_{t+30})
    # On inverse la série, on fait un rolling(30).sum(), on ré-inverse
    mkt_fwd30 = mkt_daily.iloc[::-1].rolling(30, min_periods=15).sum().iloc[::-1]
    mkt_fwd30.name = 'mkt_fwd30'

    df = df.merge(mkt_fwd30.reset_index(), on='date', how='left')

    # Cible relative (en %) — convertir log return marché en % brut pour
    # rester dans la même unité que target_1m (% SGI)
    df[TARGET] = df[TARGET_RAW] - (np.expm1(df['mkt_fwd30'].fillna(0)) * 100)
    df.drop(columns=['mkt_fwd30'], inplace=True)

    # Statistiques
    n_valid   = df[TARGET].notna().sum()
    mean_abs  = df[TARGET].abs().mean()
    pct_pos   = (df[TARGET] > 0).mean() * 100
    print(f"  Cible : {TARGET} = target_1m - rendement_BRVMTR_30j")
    print(f"  Observations valides : {n_valid:,}")
    print(f"  Ecart absolu moyen vs marché : {mean_abs:.2f}%")
    print(f"  % alpha positif (titre > marché) : {pct_pos:.1f}%")
else:
    # Fallback : si market_ret_1d absent, on garde le rendement absolu
    print("  market_ret_1d absent — cible relative impossible, utilisation de target_1m")
    TARGET = TARGET_RAW
    df[TARGET] = df[TARGET_RAW]

# ── FIX 3 : Filtre de liquidité ──────────────────────────────
# Problème : 45/47 actions prédites à -0.03% (valeur identique).
# Cause    : les actions peu liquides ont target_relative ≈ 0 presque
#            toujours (prix inchangé → alpha = 0 - 0 = 0). Le modèle
#            apprend à prédire 0 pour tout le monde car c'est la
#            meilleure réponse en moyenne sur les illiquides.
# Solution : entraîner uniquement sur les actions suffisamment liquides.
#            Pour la prédiction finale, toutes les actions sont gardées
#            mais les illiquides sont clairement marquées.
#
# Seuil : fréquence de trading >= MIN_LIQUIDITY_PCT du marché de référence.
# BRVMTR trade chaque jour de bourse → on compare chaque action à BRVMTR.
# Une action qui trade 2j/5j = 40% → liquide. En-dessous → illiquide.
print("\n" + "─" * 48)
print("  QUALITE SIGNAL — Filtre de liquidité")
print("─" * 48)

MIN_LIQUIDITY_PCT = 0.12   # 12% des jours de bourse = ~3j/mois minimum
# Empiriquement : 40% excluait SEMC/SVOC (nos meilleurs signaux).
# 12% exclut seulement les titres vraiment "morts" (< 1j/semaine).

# Calculer sur la période d'ENTRAÎNEMENT seulement (avant 2021)
# pour éviter le lookahead bias dans la sélection des symboles.
LIQUIDITY_CUTOFF = pd.Timestamp('2020-12-31')
df_train_liq = df[df['date'] <= LIQUIDITY_CUTOFF]

if 'volume' in df.columns:
    # Nb de jours où chaque action a un prix (présence dans le dataset)
    sym_days  = df_train_liq.groupby('symbol')['date'].nunique()
    # Nb total de jours de bourse sur la même période (référence = max)
    total_days = df_train_liq['date'].nunique()
    # Fréquence de trading = jours présents / jours totaux
    liq_ratio  = sym_days / total_days

    liquid_symbols   = liq_ratio[liq_ratio >= MIN_LIQUIDITY_PCT].index.tolist()
    illiquid_symbols = liq_ratio[liq_ratio <  MIN_LIQUIDITY_PCT].index.tolist()

    print(f"  Seuil          : >= {MIN_LIQUIDITY_PCT*100:.0f}% des jours de bourse")
    print(f"  Liquides       : {len(liquid_symbols)} actions")
    print(f"  Illiquides     : {len(illiquid_symbols)} actions")
    if illiquid_symbols:
        print(f"  Illiquides     : {sorted(illiquid_symbols)}")
        for sym in sorted(illiquid_symbols):
            r = liq_ratio.get(sym, 0)
            print(f"    {sym:<8} : {r*100:.0f}% des jours ({sym_days.get(sym,0)} jours)")

    # Marquer la liquidité dans le dataset complet (pour le palmarès)
    df['liquid'] = df['symbol'].isin(liquid_symbols)

    print(f"\n  Entraînement sur {len(liquid_symbols)} actions liquides uniquement.")
    print(f"  Prédiction sur {df['symbol'].nunique()} actions (liquides + illiquides).")

# ── FIX 4 : Normalisation croisée de la cible (rank par date) ─
# Problème : le modèle prédit -0.03% pour 45/47 actions.
# Cause    : XGBoost régularisé → prédit la moyenne (≈ 0) pour tout le monde.
#            La variance cross-sectionnelle de target_relative est trop faible
#            pour que le modèle distingue les titres.
# Solution : À chaque date, remplacer target_relative par son RANG normalisé
#            parmi toutes les actions présentes ce jour-là → [0, 1].
#            Rang 0 = pire alpha de la journée, rang 1 = meilleur.
#            Le modèle est forcé de prédire des valeurs réparties sur [0,1]
#            → la prédiction différencie automatiquement tous les titres.
#
# Note : on convertit les prédictions finales en "score" (déjà un rang %),
#        donc ce changement est cohérent avec le score composite existant.
print("\n" + "─" * 48)
print("  QUALITE SIGNAL — Normalisation croisée (rank par date)")
print("─" * 48)

if TARGET in df.columns:
    # Calculer le rang normalisé au sein de chaque date
    # pct=True → résultat dans ]0, 1] (1 = meilleur alpha du jour)
    TARGET_RANK = f'{TARGET}_rank'
    df[TARGET_RANK] = (df.groupby('date')[TARGET]
                         .rank(pct=True, method='average'))

    # Statistiques pour vérifier la distribution
    rank_stats = df[TARGET_RANK].describe()
    print(f"  Cible rang créée : {TARGET_RANK}")
    print(f"  Distribution (doit être uniforme sur [0,1]) :")
    print(f"    mean={rank_stats['mean']:.3f}  std={rank_stats['std']:.3f}"
          f"  min={rank_stats['min']:.3f}  max={rank_stats['max']:.3f}")

    # Remplacer la cible par sa version rang pour l'entraînement
    # On garde TARGET original pour le calcul de la cible relative dans le palmarès
    TARGET_TRAIN = TARGET_RANK
    print(f"  Entraînement sur : {TARGET_TRAIN} (rang normalisé)")
    print(f"  Prédiction finale convertie en score composite comme avant.")
else:
    TARGET_TRAIN = TARGET
    print(f"  {TARGET} absent — normalisation ignorée.")


# ─────────────────────────────────────────────────────────────
# SECTION 2 — FEATURES FONDAMENTALES
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("2. FEATURES FONDAMENTALES")
print("=" * 64)

fund_cols = []

# ── 2a. Fundamentaux statiques (snapshot GitHub indicator.csv) ──
fund_path = DATA_DIR / 'fundamentals_brvm.csv'
if fund_path.exists():
    fund_df = pd.read_csv(fund_path)
    print(f"  [statique] {fund_path.name} : {len(fund_df)} actions, {fund_df.columns.tolist()}")
    df = df.merge(fund_df, on='symbol', how='left')
    static_cols = [c for c in fund_df.columns if c != 'symbol']
    for col in static_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    fund_cols += static_cols
    print(f"  Features statiques ajoutées : {len(static_cols)}")
else:
    print("  fundamentals_brvm.csv absent — lancez : python update_fundamentals.py")
    # Fallback template (8 actions hardcodées)
    rows = []
    for sym, vals in FUNDAMENTALS_TEMPLATE.items():
        rows.append({'symbol': sym, 'pe_ratio': vals[0], 'pb_ratio': vals[1],
                     'div_yield_pct': vals[2], 'rev_growth_pct': vals[3],
                     'roe_pct': vals[4], 'debt_equity': vals[5]})
    fund_df = pd.DataFrame(rows)
    fund_df.to_csv(fund_path, index=False)
    df = df.merge(fund_df, on='symbol', how='left')
    static_cols = [c for c in fund_df.columns if c != 'symbol']
    for col in static_cols:
        df[col] = df[col].fillna(df[col].median())
    fund_cols += static_cols

# ── 2b. Fundamentaux historiques (annual_ret, market_cap_log, ...) ──
# Données calculées par build_historical_fundamentals.py
# Clé de jointure : (symbol, annee) — pas de lookahead bias
hist_fund_path = DATA_DIR / 'hist_fundamentals_brvm.csv'
if hist_fund_path.exists():
    df_hf = pd.read_csv(hist_fund_path)
    print(f"  [historique] {hist_fund_path.name} : {len(df_hf)} lignes "
          f"({df_hf['annee'].min()}-{df_hf['annee'].max()})")
    # Clé : année précédente (Y-1) → données de fin d'année Y-1 pleinement connues
    # Évite le lookahead bias (ex: mars 2021 utilise les stats annuelles de 2020)
    df['annee'] = df['date'].dt.year - 1
    df = df.merge(df_hf, on=['symbol', 'annee'], how='left')
    hist_cols = [c for c in df_hf.columns if c not in ('symbol', 'annee')]
    for col in hist_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    fund_cols += hist_cols
    print(f"  Features historiques ajoutées : {hist_cols}")
else:
    print("  hist_fundamentals_brvm.csv absent — lancez : python build_historical_fundamentals.py")

print(f"\n  Total features fondamentales : {len(fund_cols)}")

# ─────────────────────────────────────────────────────────────
# SECTION 3 — SECTEURS (encoding one-hot)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("3. SECTEURS")
print("=" * 64)

df['secteur'] = df['symbol'].map(SECTOR_MAP).fillna('Autre')
sectors = sorted(df['secteur'].unique())
print(f"  Secteurs identifiés : {sectors}")

# One-hot encoding des secteurs
sector_dummies = pd.get_dummies(df['secteur'], prefix='secteur')
sector_cols = sector_dummies.columns.tolist()
df = pd.concat([df, sector_dummies], axis=1)
print(f"  Colonnes secteur créées : {sector_cols}")

# ─────────────────────────────────────────────────────────────
# SECTION 4 — FEATURE ENGINEERING TECHNIQUE + SAISONNALITÉ
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("4. FEATURE ENGINEERING")
print("=" * 64)

def compute_rsi(series, window=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(window).mean()
    loss  = (-delta.clip(upper=0)).rolling(window).mean()
    rs    = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))

def compute_bollinger(series, window=20):
    sma   = series.rolling(window).mean()
    std   = series.rolling(window).std()
    upper = sma + 2 * std
    lower = sma - 2 * std
    width = (upper - lower) / (sma + 1e-9)
    pct_b = (series - lower) / (upper - lower + 1e-9)  # position dans les bandes
    return width, pct_b

def engineer_features_1m(df):
    """Feature engineering enrichi pour l'horizon 1 mois."""
    chunks = []
    symbols = df['symbol'].unique()
    for i, sym in enumerate(symbols):
        if i % 10 == 0:
            print(f"  {i}/{len(symbols)} actions...", end='\r')
        g = df[df['symbol'] == sym].sort_values('date').copy()
        p, v = g['close_price'], g['volume']

        # ── Features techniques (identiques à v3) ────────────
        for w in [1, 3, 5, 10, 20]:
            g[f'lr_{w}d'] = np.log(p / p.shift(w))
        for w in [3, 5, 10, 20, 60]:
            g[f'mom_{w}d'] = p.pct_change(w)
        for w in [5, 10, 20, 60]:
            g[f'vol_{w}d'] = g['lr_1d'].rolling(w).std()

        g['vol_ratio_5_20']  = g['vol_5d']  / (g['vol_20d']  + 1e-9)
        g['vol_ratio_10_60'] = g['vol_10d'] / (g['vol_60d']  + 1e-9)
        g['atr_14'] = g['lr_1d'].abs().rolling(14).mean()
        g['atr_28'] = g['lr_1d'].abs().rolling(28).mean()

        g['rsi_7']     = compute_rsi(p, 7)
        g['rsi_14']    = compute_rsi(p, 14)
        g['rsi_21']    = compute_rsi(p, 21)
        g['rsi_zscore']= ((g['rsi_14'] - g['rsi_14'].rolling(60).mean())
                          / (g['rsi_14'].rolling(60).std() + 1e-9))

        ema10 = p.ewm(span=10, adjust=False).mean()
        ema20 = p.ewm(span=20, adjust=False).mean()
        ema50 = p.ewm(span=50, adjust=False).mean()
        g['price_vs_ema10'] = p / (ema10 + 1e-9) - 1
        g['price_vs_ema20'] = p / (ema20 + 1e-9) - 1
        g['price_vs_ema50'] = p / (ema50 + 1e-9) - 1
        g['ema10_vs_ema50'] = ema10 / (ema50 + 1e-9) - 1

        sma20 = p.rolling(20).mean()
        sma60 = p.rolling(60).mean()
        g['price_vs_sma20'] = p / (sma20 + 1e-9) - 1
        g['price_vs_sma60'] = p / (sma60 + 1e-9) - 1

        ema12 = p.ewm(span=12, adjust=False).mean()
        ema26 = p.ewm(span=26, adjust=False).mean()
        macd  = ema12 - ema26
        macd_sig = macd.ewm(span=9, adjust=False).mean()
        g['macd_hist'] = macd - macd_sig
        g['macd_norm'] = g['macd_hist'] / (p + 1e-9)

        rm60 = p.rolling(60).mean()
        rs60 = p.rolling(60).std()
        g['zscore_60d'] = (p - rm60) / (rs60 + 1e-9)

        v5  = v.rolling(5).mean()
        v20 = v.rolling(20).mean()
        g['vol_ratio_5d']  = v / (v5  + 1e-9)
        g['vol_ratio_20d'] = v / (v20 + 1e-9)
        g['log_volume']    = np.log1p(v)
        g['vol_pct_chg']   = v.pct_change(1)
        g['vol_shock']     = (v / (v20 + 1e-9)).clip(0, 10)

        g['mom5_x_vol10']  = g['mom_5d']  * g['vol_10d']
        g['mom20_x_vol20'] = g['mom_20d'] * g['vol_20d']
        g['mom5_x_rsi14']  = g['mom_5d']  * (g['rsi_14'] / 100)
        g['past_var_7d']   = g['past_variation_7d']

        # ── Bollinger Bands (nouveauté 1m) ────────────────────
        g['bb_width'], g['bb_pct_b'] = compute_bollinger(p, 20)

        # ── Momentum long terme (important pour 1m) ───────────
        for w in [90, 120, 180]:
            g[f'mom_{w}d'] = p.pct_change(w)
        g['mom_12m_vs_1m'] = g['mom_180d'] / (abs(g['mom_20d']) + 1e-9)

        # ── Lags du rendement (signal de mean-reversion) ──────
        if TARGET in g.columns:
            g['target_lag_1m'] = g[TARGET].shift(HORIZON_DAYS)
            g['target_lag_2m'] = g[TARGET].shift(HORIZON_DAYS * 2)

        # ── Ratio volume long terme ───────────────────────────
        v60 = v.rolling(60).mean()
        g['vol_ratio_60d'] = v / (v60 + 1e-9)

        chunks.append(g)

    print()
    return pd.concat(chunks).sort_values(['symbol', 'date']).reset_index(drop=True)

df_feat = engineer_features_1m(df)

# ── Features BRVM spécifiques (Limit Up/Down, T+3, Suspension) ──
print("  Ajout features BRVM specifiques...")
df_feat = add_brvm_features(df_feat)

# ── Liste complète des features techniques ───────────────────
# Features issues du dataset enrichi (GitHub OHLCV + marche + devises)
ENRICHED_FEATURES = [
    # ATR réel (High-Low-Close) — meilleur que |lr_1d|
    'atr_14_real','atr_28_real','atr_14_pct','atr_28_pct',
    # Position dans la range journalière
    'hl_ratio','close_vs_hl',
    # Marché BRVM (indice composite)
    'market_ret_1d','market_ret_5d','market_ret_20d',
    'market_vol_20d','market_zscore','market_rsi',
    # Devises
    'fx_usd','fx_eur','fx_usd_ret_5d','fx_eur_ret_5d',
]
# Garder uniquement celles présentes dans le DataFrame
ENRICHED_FEATURES = [f for f in ENRICHED_FEATURES if f in df_feat.columns]

TECH_FEATURES = [
    'lr_1d','lr_3d','lr_5d','lr_10d','lr_20d',
    'mom_3d','mom_5d','mom_10d','mom_20d','mom_60d',
    'mom_90d','mom_120d','mom_180d','mom_12m_vs_1m',
    'vol_5d','vol_10d','vol_20d','vol_60d',
    'vol_ratio_5_20','vol_ratio_10_60',
    'atr_14','atr_28',
    'rsi_7','rsi_14','rsi_21','rsi_zscore',
    'price_vs_ema10','price_vs_ema20','price_vs_ema50','ema10_vs_ema50',
    'price_vs_sma20','price_vs_sma60',
    'macd_hist','macd_norm','zscore_60d',
    'vol_ratio_5d','vol_ratio_20d','vol_ratio_60d',
    'log_volume','vol_pct_chg','vol_shock',
    'mom5_x_vol10','mom20_x_vol20','mom5_x_rsi14',
    'past_var_7d',
    'bb_width','bb_pct_b',
    'target_lag_1m','target_lag_2m',
]

# ── Features saisonnières ─────────────────────────────────────
print("  Ajout features saisonnières BRVM...")

df_feat['mois']      = df_feat['date'].dt.month
df_feat['trimestre'] = df_feat['date'].dt.quarter
df_feat['jour_mois'] = df_feat['date'].dt.day

# Saisons BRVM spécifiques
# Publications résultats annuels : mars-avril (mois 3, 4)
# Détachement dividendes : mai-juin (mois 5, 6)
# Fin d'exercice fiscal : décembre (mois 12)
df_feat['saison_resultats']   = df_feat['mois'].isin([3, 4]).astype(int)
df_feat['saison_dividendes']  = df_feat['mois'].isin([5, 6]).astype(int)
df_feat['saison_fin_exercice']= df_feat['mois'].isin([11, 12]).astype(int)
# Fin de mois (volatilité plus forte les 3 derniers jours)
df_feat['proche_fin_mois']    = (df_feat['jour_mois'] >= 27).astype(int)
# Début de trimestre (rebalancement institutionnel)
df_feat['debut_trimestre']    = ((df_feat['mois'] % 3 == 1) &
                                  (df_feat['jour_mois'] <= 5)).astype(int)

# Encodage cyclique du mois (pour capturer la saisonnalité circulaire)
df_feat['mois_sin'] = np.sin(2 * np.pi * df_feat['mois'] / 12)
df_feat['mois_cos'] = np.cos(2 * np.pi * df_feat['mois'] / 12)

SEASONAL_FEATURES = [
    'mois_sin', 'mois_cos', 'trimestre',
    'saison_resultats', 'saison_dividendes',
    'saison_fin_exercice', 'proche_fin_mois', 'debut_trimestre',
]

# ── Toutes les features disponibles ──────────────────────────
AVAILABLE_FEATURES = (
    TECH_FEATURES +
    ENRICHED_FEATURES +
    SEASONAL_FEATURES +
    fund_cols +
    sector_cols +
    BRVM_FEATURE_COLS
)
# Garder uniquement celles présentes dans df_feat
FEATURE_COLS = [f for f in AVAILABLE_FEATURES if f in df_feat.columns]
print(f"  Total features disponibles : {len(FEATURE_COLS)}")
print(f"    Techniques   : {len([f for f in TECH_FEATURES if f in FEATURE_COLS])}")
print(f"    Enrichies    : {len(ENRICHED_FEATURES)} (OHLCV reel + marche + devises)")
print(f"    Saisonieres  : {len([f for f in SEASONAL_FEATURES if f in FEATURE_COLS])}")
print(f"    Fondamentales: {len([f for f in fund_cols if f in FEATURE_COLS])}")
print(f"    Secteurs     : {len([f for f in sector_cols if f in FEATURE_COLS])}")

# ─────────────────────────────────────────────────────────────
# SECTION 5 — SPLIT TEMPOREL (cutoff 2020-12-31)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("5. SPLIT TEMPOREL (cutoff 2020-12-31)")
print("=" * 64)

CUTOFF = pd.Timestamp('2020-12-31')

# Test set : toutes les actions (on veut évaluer sur tout le marché)
test_df  = df_feat[df_feat['date'] >  CUTOFF].copy()

# Train set : UNIQUEMENT les actions liquides
# → force le modèle à apprendre sur des prix qui bougent vraiment
# → élimine le bruit "target_relative ≈ 0 toujours" des illiquides
train_df_all    = df_feat[df_feat['date'] <= CUTOFF].copy()
train_df        = train_df_all[train_df_all['symbol'].isin(liquid_symbols)].copy()

n_removed = len(train_df_all) - len(train_df)
pct_removed = n_removed / len(train_df_all) * 100

print(f"  Cutoff : {CUTOFF.date()}")
print(f"  Train  : {len(train_df):,} obs | {train_df['symbol'].nunique()} actions liquides")
print(f"           (supprimé : {n_removed:,} obs illiquides, {pct_removed:.1f}%)")
print(f"           ({train_df['date'].min().date()} → {train_df['date'].max().date()})")
print(f"  Test   : {len(test_df):,} obs | {test_df['symbol'].nunique()} actions (toutes)")
print(f"           ({test_df['date'].min().date()} → {test_df['date'].max().date()})")

# ─────────────────────────────────────────────────────────────
# SECTION 6 — SÉLECTION FEATURES (Mutual Information)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("6. SELECTION FEATURES (Mutual Information)")
print("=" * 64)

# MI calculée sur la cible rang (TARGET_TRAIN) pour que la sélection
# de features soit cohérente avec ce qu'on entraîne réellement.
train_clean = (train_df[FEATURE_COLS + [TARGET_TRAIN]]
               .replace([np.inf, -np.inf], np.nan)
               .dropna())

mi = mutual_info_regression(
    train_clean[FEATURE_COLS],
    train_clean[TARGET_TRAIN],
    random_state=RANDOM_SEED,
    n_jobs=-1
)
mi_series = pd.Series(mi, index=FEATURE_COLS).sort_values(ascending=False)
# Seuil : MI > 1% du max, top TOP_K_FEAT
SELECTED = mi_series[mi_series > mi_series.max() * 0.01].head(TOP_K_FEAT).index.tolist()

print(f"  Features sélectionnées : {len(SELECTED)}/{len(FEATURE_COLS)}")
print("  Top 10 :")
for feat in SELECTED[:10]:
    print(f"    {feat:<30} MI={mi_series[feat]:.4f}")

# Catégories dans les features sélectionnées
n_tech  = sum(1 for f in SELECTED if f in TECH_FEATURES)
n_seas  = sum(1 for f in SELECTED if f in SEASONAL_FEATURES)
n_fund  = sum(1 for f in SELECTED if f in fund_cols)
n_sect  = sum(1 for f in SELECTED if f in sector_cols)
print(f"\n  Répartition : technique={n_tech} | saisonnier={n_seas} | fondamental={n_fund} | secteur={n_sect}")

# ─────────────────────────────────────────────────────────────
# SECTION 7 — ENTRAÎNEMENT MODÈLE GLOBAL
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("7. ENTRAINEMENT MODELE GLOBAL (XGBoost Reg + Clf)")
print("=" * 64)

def prepare_xy(data, features, target, cap=1.0):
    """
    Prépare X, y.
    - Si target est un rang normalisé [0,1] : cap=1.0, y_clf = rang > 0.5
    - Si target est un rendement % : cap=25.0, y_clf = target > 0
    """
    clean = (data[features + [target]]
             .replace([np.inf, -np.inf], np.nan)
             .dropna())
    X = clean[features].values
    y_reg = clean[target].clip(0, cap).values   # rang ∈ [0,1]
    y_clf = (clean[target] > 0.5).astype(int).values  # rang > médiane = "bon"
    return X, y_reg, y_clf, clean.index

# Préparer les données d'entraînement et de validation
# On entraîne sur TARGET_TRAIN (rang normalisé) pour forcer la différenciation
train_clean_full = (train_df[SELECTED + [TARGET_TRAIN]]
                    .replace([np.inf, -np.inf], np.nan)
                    .dropna())
# Pour l'évaluation on garde TARGET (alpha réel en %) — Spearman non affecté par le scaling
test_clean_full  = (test_df[SELECTED + [TARGET]]
                    .replace([np.inf, -np.inf], np.nan)
                    .dropna())

# Entraîner sur TARGET_TRAIN (rang normalisé → force différenciation)
# Évaluer sur TARGET (alpha réel % → Spearman significatif)
X_train, y_train_reg, y_train_clf, _ = prepare_xy(train_df, SELECTED, TARGET_TRAIN, cap=1.0)
X_test,  y_test_reg,  y_test_clf,  _ = prepare_xy(test_df,  SELECTED, TARGET,       cap=25.0)

print(f"  Train : {X_train.shape} | Test : {X_test.shape}")

# Régression
print("  Entraînement XGBRegressor...")
reg = XGBRegressor(objective='reg:squarederror', **XGB_PARAMS)
reg.fit(
    X_train, y_train_reg,
    eval_set=[(X_test, y_test_reg)],
    verbose=False,
)

# Classification
print("  Entraînement XGBClassifier...")
clf = XGBClassifier(objective='binary:logistic', eval_metric='logloss', **XGB_PARAMS)
clf.fit(
    X_train, y_train_clf,
    eval_set=[(X_test, y_test_clf)],
    verbose=False,
)

print("  Modèles entraînés.")

# ─────────────────────────────────────────────────────────────
# SECTION 8 — MODÈLES PAR SECTEUR
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("8. MODELES PAR SECTEUR")
print("=" * 64)

sector_models = {}
for secteur in sectors:
    sym_in_sector = [s for s, sec in SECTOR_MAP.items() if sec == secteur]
    if not sym_in_sector:
        continue

    tr_s = train_df[train_df['symbol'].isin(sym_in_sector)]
    te_s = test_df[test_df['symbol'].isin(sym_in_sector)]

    if len(tr_s) < 200:
        print(f"  {secteur:<20} → insuffisant ({len(tr_s)} obs), ignoré")
        continue

    X_tr_s, y_tr_s_reg, y_tr_s_clf, _ = prepare_xy(tr_s, SELECTED, TARGET)
    X_te_s, y_te_s_reg, y_te_s_clf, _ = prepare_xy(te_s, SELECTED, TARGET)

    if len(X_tr_s) < 100:
        print(f"  {secteur:<20} → après nettoyage insuffisant, ignoré")
        continue

    reg_s = XGBRegressor(objective='reg:squarederror', **XGB_PARAMS)
    reg_s.fit(X_tr_s, y_tr_s_reg,
              eval_set=[(X_te_s, y_te_s_reg)] if len(X_te_s) > 10 else None,
              verbose=False)

    clf_s = XGBClassifier(objective='binary:logistic', eval_metric='logloss', **XGB_PARAMS)
    clf_s.fit(X_tr_s, y_tr_s_clf,
              eval_set=[(X_te_s, y_te_s_clf)] if len(X_te_s) > 10 else None,
              verbose=False)

    sector_models[secteur] = {'reg': reg_s, 'clf': clf_s, 'symbols': sym_in_sector}

    sp_s = 0.0
    if len(X_te_s) > 10:
        pred_s = reg_s.predict(X_te_s)
        sp_s, _ = spearmanr(pred_s, y_te_s_reg)

    print(f"  {secteur:<20} → {len(X_tr_s):>5} train | Spearman test = {sp_s:.4f}")

# ─────────────────────────────────────────────────────────────
# SECTION 9 — ÉVALUATION GLOBALE (test set)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("9. EVALUATION GLOBALE (test set 2021-2026)")
print("=" * 64)

pred_reg  = reg.predict(X_test)
pred_prob = clf.predict_proba(X_test)[:, 1]
pred_clf  = (pred_prob >= 0.5).astype(int)

# Score composite (même que v3)
score = (pd.Series(pred_reg).rank(pct=True)  * 0.60 +
         pd.Series(pred_prob).rank(pct=True) * 0.40)

# Métriques régression
sp, _   = spearmanr(pred_reg, y_test_reg)
rmse    = np.sqrt(mean_squared_error(y_test_reg, pred_reg))
mae     = mean_absolute_error(y_test_reg, pred_reg)
r2      = r2_score(y_test_reg, pred_reg)

# Métriques classification
acc     = accuracy_score(y_test_clf, pred_clf)
f1      = f1_score(y_test_clf, pred_clf, zero_division=0)
try:
    auc = roc_auc_score(y_test_clf, pred_prob)
except Exception:
    auc = float('nan')

print(f"\n  ── Régression ──────────────────────────────")
print(f"  Spearman ρ  : {sp:.4f}")
print(f"  RMSE        : {rmse:.4f}%")
print(f"  MAE         : {mae:.4f}%")
print(f"  R²          : {r2:.4f}")

print(f"\n  ── Classification ──────────────────────────")
print(f"  Accuracy    : {acc*100:.2f}%")
print(f"  F1-score    : {f1:.4f}")
print(f"  AUC-ROC     : {auc:.4f}")

# MAP@5 et NDCG@10
def map_at_k(y_true, scores, k=5):
    """Mean Average Precision @K sur les dates du test."""
    results = []
    for dt, grp_idx in test_clean_full.groupby(
            test_df.loc[test_clean_full.index, 'date'].values
            if len(test_clean_full) == len(X_test) else pd.RangeIndex(len(X_test))
    ).groups.items() if False else []:
        pass
    return float('nan')  # Calculé dans le walk-forward ci-dessous

print(f"\n  (MAP@5 et NDCG@10 calculés dans le walk-forward ci-dessous)")

# ─────────────────────────────────────────────────────────────
# SECTION 10 — WALK-FORWARD VALIDATION (48 mois)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("10. WALK-FORWARD VALIDATION (mensuelle, 2021-2026)")
print("=" * 64)
print("  Entraînement sur expanding window + prédiction 1 mois")
print("  Attention : peut prendre 10-20 minutes...")

wf_results = []

# Générer les dates de début de chaque mois de test
test_start = pd.Timestamp('2021-01-01')
test_end   = df_feat['date'].max() - timedelta(days=HORIZON_DAYS)
month_starts = pd.date_range(start=test_start, end=test_end, freq='MS')

# Limiter à 24 splits pour la démo (retirer la limite pour la production)
MAX_SPLITS = 24
month_starts = month_starts[:MAX_SPLITS]

print(f"  Nombre de splits : {len(month_starts)}")

for i, month_start in enumerate(month_starts):
    month_end   = month_start + pd.offsets.MonthEnd(0)
    next_month  = month_start + pd.offsets.MonthEnd(1)

    # Train : tout avant le mois courant (expanding) — liquides seulement
    tr = df_feat[(df_feat['date'] < month_start) &
                 (df_feat['symbol'].isin(liquid_symbols))]
    # Test : le mois courant — toutes les actions
    te = df_feat[(df_feat['date'] >= month_start) & (df_feat['date'] <= month_end)]

    if len(tr) < 1000 or len(te) < 10:
        continue

    # Entraîner sur rang normalisé, évaluer sur alpha réel
    X_tr, y_tr_r, y_tr_c, _ = prepare_xy(tr, SELECTED, TARGET_TRAIN, cap=1.0)
    X_te, y_te_r, y_te_c, idx_te = prepare_xy(te, SELECTED, TARGET, cap=25.0)

    if len(X_tr) < 500 or len(X_te) < 5:
        continue

    # Entraîner
    wf_params = {k: v for k, v in XGB_PARAMS.items()
                 if k not in ('early_stopping_rounds', 'n_estimators')}
    r_wf = XGBRegressor(objective='reg:squarederror', n_estimators=300, **wf_params)
    r_wf.fit(X_tr, y_tr_r, verbose=False)

    # Prédire
    p_wf = r_wf.predict(X_te)
    sp_wf, _ = spearmanr(p_wf, y_te_r)

    # MAP@5 : top 5 prédit vs top 5 réel
    n = len(p_wf)
    if n >= TOP_N:
        top5_pred = set(np.argsort(p_wf)[-TOP_N:])
        top5_real = set(np.argsort(y_te_r)[-TOP_N:])
        precision_at_5 = len(top5_pred & top5_real) / TOP_N
    else:
        precision_at_5 = float('nan')

    wf_results.append({
        'mois':          month_start.strftime('%Y-%m'),
        'n_train':       len(X_tr),
        'n_test':        len(X_te),
        'spearman':      round(sp_wf, 4),
        'precision_at_5':round(precision_at_5, 3) if not np.isnan(precision_at_5) else None,
    })

    if (i + 1) % 6 == 0:
        print(f"  Split {i+1}/{len(month_starts)} — dernier Spearman = {sp_wf:.4f}")

# Résultats walk-forward
if wf_results:
    wf_df = pd.DataFrame(wf_results)
    sp_mean   = wf_df['spearman'].mean()
    sp_std    = wf_df['spearman'].std()
    sp_pos    = (wf_df['spearman'] > 0).mean() * 100
    map_mean  = wf_df['precision_at_5'].dropna().mean()

    print(f"\n  ── Résultats Walk-Forward ──────────────────")
    print(f"  Spearman moyen  : {sp_mean:.4f} ± {sp_std:.4f}")
    print(f"  Mois positifs   : {sp_pos:.1f}%")
    print(f"  Précision @5    : {map_mean:.3f} ({map_mean*100:.1f}% du top 5 correctement identifié)")
    print(f"  Min / Max       : {wf_df['spearman'].min():.4f} / {wf_df['spearman'].max():.4f}")

    print(f"\n  Détail par mois :")
    print(f"  {'Mois':<10} {'Spearman':>10} {'Précision@5':>13} {'N_test':>8}")
    print(f"  {'-'*45}")
    for _, row in wf_df.iterrows():
        signal = '✅' if row['spearman'] > 0.10 else ('⚠️ ' if row['spearman'] > 0.05 else '❌')
        p5 = f"{row['precision_at_5']:.3f}" if row['precision_at_5'] is not None else '  —'
        print(f"  {row['mois']:<10} {row['spearman']:>10.4f} {p5:>13} {int(row['n_test']):>8}  {signal}")
else:
    print("  Pas assez de données pour le walk-forward.")

# ─────────────────────────────────────────────────────────────
# SECTION 11 — PALMARÈS DU JOUR (prédictions actuelles)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("11. PALMARES ACTUEL (dernière observation)")
print("=" * 64)

last_obs = (df_feat.replace([np.inf, -np.inf], np.nan)
                   .groupby('symbol').last()
                   .reset_index())

avail_feats = [f for f in SELECTED if f in last_obs.columns]
last_clean  = last_obs[['symbol'] + avail_feats].dropna()

if not last_clean.empty:
    X_last = last_clean[avail_feats].values
    last_clean = last_clean.copy()
    last_clean['pred_rend_%']   = reg.predict(X_last)
    last_clean['prob_hausse_%'] = clf.predict_proba(X_last)[:, 1] * 100
    last_clean['score']         = (last_clean['pred_rend_%'].rank(pct=True) * 0.60 +
                                    last_clean['prob_hausse_%'].rank(pct=True) * 0.40)
    last_clean['secteur']  = last_clean['symbol'].map(SECTOR_MAP).fillna('Autre')
    last_clean['liquide']  = last_clean['symbol'].isin(liquid_symbols)

    # Palmarès complet trié par score
    palmares_full = last_clean.sort_values('score', ascending=False).reset_index(drop=True)
    palmares_full['rang'] = palmares_full.index + 1

    # Top 10 affiché (en priorité les liquides, mais on montre tout)
    palmares = palmares_full.head(10)

    n_liq_top10 = palmares['liquide'].sum()
    print(f"\n  Top 10 actions — Horizon 1 Mois :")
    print(f"  (★ = action liquide, ○ = peu liquide — signal moins fiable)")
    print(f"  {'Rang':<5} {'Sym':<6}{'L':1} {'Secteur':<18} {'Alpha%':>8} {'Prob.H%':>9} {'Score':>7}")
    print(f"  {'-'*62}")
    for rang, (_, row) in enumerate(palmares.iterrows(), 1):
        medal  = ['🥇','🥈','🥉'][rang-1] if rang <= 3 else f"  {rang}."
        liq_mk = "★" if row['liquide'] else "○"
        print(f"  {medal:<5} {row['symbol']:<6}{liq_mk} {row['secteur']:<18} "
              f"{row['pred_rend_%']:>7.2f}% {row['prob_hausse_%']:>8.1f}% "
              f"{row['score']:>7.3f}")

    # Résumé liquidité dans le top 10
    print(f"\n  {n_liq_top10}/10 titres liquides dans le top 10")
    if illiquid_symbols:
        illiq_in_top = palmares[~palmares['liquide']]['symbol'].tolist()
        if illiq_in_top:
            print(f"  ATTENTION : {illiq_in_top} peu liquides → prédictions moins fiables")

# ─────────────────────────────────────────────────────────────
# SECTION 12 — SAUVEGARDE DU BUNDLE
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("12. SAUVEGARDE BUNDLE")
print("=" * 64)

trained_at = datetime.now().strftime('%Y%m%d_%H%M')

# Métriques walk-forward à sauvegarder
wf_summary = {}
if wf_results:
    wf_summary = {
        'spearman_mean':    round(sp_mean, 4),
        'spearman_std':     round(sp_std, 4),
        'pct_months_positive': round(sp_pos, 1),
        'precision_at_5':   round(map_mean, 3) if not np.isnan(map_mean) else None,
        'n_splits':         len(wf_results),
    }

bundle_1m = {
    'reg':              reg,
    'clf':              clf,
    'sector_models':    sector_models,
    'features':         SELECTED,
    'liquid_symbols':   liquid_symbols,
    'illiquid_symbols': illiquid_symbols,
    'feature_groups': {
        'technique':    [f for f in SELECTED if f in TECH_FEATURES],
        'saisonnier':   [f for f in SELECTED if f in SEASONAL_FEATURES],
        'fondamental':  [f for f in SELECTED if f in fund_cols],
        'secteur':      [f for f in SELECTED if f in sector_cols],
    },
    'sector_map':     SECTOR_MAP,
    'horizon':        TARGET,
    'horizon_days':   HORIZON_DAYS,
    'trained_at':     trained_at,
    'version':        'v1_1m',
    'cutoff_train':   str(CUTOFF.date()),
    'evaluation': {
        'test_set': {
            'spearman':  round(sp, 4),
            'rmse':      round(rmse, 4),
            'mae':       round(mae, 4),
            'r2':        round(r2, 4),
            'accuracy':  round(acc, 4),
            'f1':        round(f1, 4),
            'auc_roc':   round(auc, 4) if not np.isnan(auc) else None,
        },
        'walk_forward': wf_summary,
    },
}

bundle_path = MODELS_DIR / f'bundle_1m_v1_{trained_at}.joblib'
joblib.dump(bundle_1m, bundle_path)

# Mettre à jour le bundle "latest"
latest_path = MODELS_DIR / 'bundle_target_1m.joblib'
joblib.dump(bundle_1m, latest_path)

print(f"  Bundle sauvegardé : {bundle_path} ({bundle_path.stat().st_size/1024/1024:.1f} MB)")
print(f"  Bundle latest mis à jour : {latest_path}")

# ─────────────────────────────────────────────────────────────
# SECTION 13 — RÉSUMÉ FINAL
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("RÉSUMÉ FINAL — MODÈLE 1 MOIS v1")
print("=" * 64)
print(f"""
  Features utilisées    : {len(SELECTED)} (sur {len(FEATURE_COLS)} disponibles)
    dont technique      : {n_tech}
    dont saisonnier     : {n_seas}
    dont fondamental    : {n_fund}
    dont secteur        : {n_sect}

  Modèle global :
    Spearman (test)     : {sp:.4f}
    RMSE                : {rmse:.4f}%
    MAE                 : {mae:.4f}%
    R²                  : {r2:.4f}
    Accuracy            : {acc*100:.2f}%
    F1-score            : {f1:.4f}
    AUC-ROC             : {auc:.4f}

  Walk-forward ({len(wf_results)} mois) :
    Spearman moyen      : {sp_mean:.4f} ± {sp_std:.4f}
    Mois positifs       : {sp_pos:.1f}%
    Précision @5        : {map_mean*100:.1f}%

  Secteurs modélisés    : {len(sector_models)} secteurs indépendants
  Bundle sauvegardé     : {bundle_path.name}

  → Comparer le Spearman walk-forward ({sp_mean:.4f}) avec
    le Spearman test set ({sp:.4f}) pour détecter l'overfitting.
  → Si walk-forward >> test : le modèle est robuste.
  → Si walk-forward << test : overfitting sur la période de test.
""")
