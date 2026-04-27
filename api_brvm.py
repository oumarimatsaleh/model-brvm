"""
API FastAPI — BRVM Palmarès ML Multi-Horizons
==============================================
Endpoints :
  GET  /                          → statut + version des modèles
  GET  /palmares/{horizon}        → palmarès top-N pour un horizon
  GET  /palmares/all              → palmarès tous horizons en une requête
  GET  /action/{symbol}           → prédictions pour une action (tous horizons)
  GET  /metrics                   → métriques de performance des modèles
  GET  /export/excel              → télécharge le palmarès en Excel
  GET  /export/pdf                → télécharge le palmarès en PDF

Horizons valides :
  3j  → 3 jours  (microstructure)
  1sem→ 1 semaine (microstructure)
  1m  → 1 mois  (30 jours)
  3m  → 3 mois  (90 jours)
  6m  → 6 mois  (180 jours)
  12m → 12 mois (365 jours)

Lancement local :
  uvicorn api_brvm:app --reload --port 8000

Lancement Docker :
  docker-compose up
"""

import io, sys, logging, glob
from pathlib import Path
from datetime import datetime, date

import numpy as np
import pandas as pd
import joblib

from brvm_features import add_brvm_features

from typing import List, Optional
from pydantic import BaseModel

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

# ── Logging ──────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s  %(levelname)s  %(message)s')
log = logging.getLogger('brvm_api')

# ── Chemins ──────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
MODELS_DIR = BASE_DIR / 'models'
DATA_DIR   = BASE_DIR / 'data'

HORIZON_CONFIG = {
    '3j':  {'label': '3 Jours',  'days': 3,   'bundle': 'bundle_target_3j.joblib'},
    '1sem':{'label': '1 Semaine','days': 7,   'bundle': 'bundle_target_1sem.joblib'},
    '1m':  {'label': '1 Mois',   'days': 30,  'bundle': 'bundle_target_1m.joblib'},
    '3m':  {'label': '3 Mois',   'days': 90,  'bundle': 'bundle_target_3m.joblib'},
    '6m':  {'label': '6 Mois',   'days': 180, 'bundle': 'bundle_target_6m.joblib'},
    '12m': {'label': '12 Mois',  'days': 365, 'bundle': 'bundle_target_12m.joblib'},
}

# ── Chargement des 4 bundles au démarrage ─────────────────────
log.info('Chargement des bundles...')
BUNDLES = {}
for h, cfg in HORIZON_CONFIG.items():
    bp = MODELS_DIR / cfg['bundle']
    if bp.exists():
        BUNDLES[h] = joblib.load(bp)
        ev = BUNDLES[h].get('evaluation', {})
        wf = ev.get('walk_forward', {})
        log.info(f"  {h} : {len(BUNDLES[h]['features'])} features "
                 f"| WF Spearman={wf.get('spearman_mean','?')}"
                 f" | trained={BUNDLES[h].get('trained_at','?')}")
    else:
        log.warning(f"  {h} : bundle introuvable ({bp})")

if not BUNDLES:
    raise RuntimeError('Aucun bundle trouvé dans models/. Lancez run_brvm_1m.py d\'abord.')

log.info(f'{len(BUNDLES)} bundles chargés : {list(BUNDLES.keys())}')

# ── Chargement complet (toutes dates) ────────────────────────
# ── Modèles Pydantic ─────────────────────────────────────────
class Cotation(BaseModel):
    symbol:    str
    close:     float
    volume:    int = 0
    open:      Optional[float] = None
    variation: float = 0.0

class PredictRequest(BaseModel):
    date:      str
    cotations: List[Cotation]
    top_n:     int = 10


# ── Chargement brut (sans feature engineering) ───────────────
def _load_raw_csv() -> pd.DataFrame:
    """Charge les CSV et les fondamentaux — sans feature engineering."""
    enriched = DATA_DIR / 'dataset_enrichi_1m_latest.csv'
    if not enriched.exists():
        raise HTTPException(500, 'dataset_enrichi_1m_latest.csv introuvable.')

    df = pd.read_csv(enriched, parse_dates=['date'])
    df.rename(columns={'Close': 'close_price', 'Volume': 'volume'}, inplace=True)

    # Données live (gap-fill depuis live_updates.csv)
    live_path = DATA_DIR / 'live_updates.csv'
    if live_path.exists():
        df_live = pd.read_csv(live_path, parse_dates=['date'])
        if not df_live.empty:
            d_max = df['date'].max()
            df_live = df_live[df_live['date'] > d_max]
            if not df_live.empty:
                df = pd.concat([df, df_live], ignore_index=True).sort_values(['symbol', 'date'])
                log.info(f"live_updates: +{len(df_live)} lignes jusqu'au {df_live['date'].max().date()}")

    # Fondamentaux statiques
    fund_path = DATA_DIR / 'fundamentals_brvm.csv'
    if fund_path.exists():
        df_fund = pd.read_csv(fund_path)
        df = df.merge(df_fund, on='symbol', how='left')

    # Fondamentaux historiques (Y-1)
    hist_path = DATA_DIR / 'hist_fundamentals_brvm.csv'
    if hist_path.exists():
        df_hist = pd.read_csv(hist_path)
        df['annee'] = df['date'].dt.year - 1
        df = df.merge(df_hist, on=['symbol', 'annee'], how='left')

    return df


# ── Feature engineering ───────────────────────────────────────
def _apply_features(df: pd.DataFrame) -> pd.DataFrame:
    """Applique tout le feature engineering sur un DataFrame brut."""
    def compute_rsi(series, w=14):
        d = series.diff()
        g = d.clip(lower=0).rolling(w).mean()
        l = (-d.clip(upper=0)).rolling(w).mean()
        return 100 - (100 / (1 + g / (l + 1e-9)))

    chunks = []
    for sym, g in df.groupby('symbol'):
        g = g.sort_values('date').copy()
        p = g['close_price']
        g['lr_1d'] = np.log(p / p.shift(1))
        for w in [20, 60, 90, 120, 180, 240, 360, 480, 720]:
            g[f'mom_{w}d'] = p.pct_change(w)
        g['mom_12m_vs_1m']  = g['mom_360d']  / (abs(g['mom_20d'])  + 1e-9)
        g['mom_24m_vs_6m']  = g['mom_720d']  / (abs(g['mom_180d']) + 1e-9)
        g['mom_24m_vs_12m'] = g['mom_720d']  / (abs(g['mom_360d']) + 1e-9)
        g['mom_6m_vs_3m']   = g['mom_180d']  / (abs(g['mom_90d'])  + 1e-9)
        for w in [5, 10, 20, 60, 90, 120, 180, 240]:
            g[f'vol_{w}d'] = g['lr_1d'].rolling(w).std()
        g['vol_ratio_5_20']   = g['vol_5d']  / (g['vol_20d']  + 1e-9)
        g['vol_ratio_20_90']  = g['vol_20d'] / (g['vol_90d']  + 1e-9)
        g['vol_ratio_90_180'] = g.get('vol_90d', pd.Series(dtype=float)) / (g.get('vol_180d', pd.Series(dtype=float)) + 1e-9) if 'vol_90d' in g.columns else np.nan
        for w in [14, 28, 63, 126]:
            g[f'rsi_{w}'] = compute_rsi(p, w)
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
        v  = g['volume']
        v90  = v.rolling(90).mean()
        v180 = v.rolling(180).mean()
        g['vol_ratio_90d']  = v / (v90  + 1e-9)
        g['vol_ratio_180d'] = v / (v180 + 1e-9)
        g['log_volume']     = np.log1p(v)
        g['mom_12m_vs_3m']  = g['mom_360d'] / (abs(g.get('mom_90d', pd.Series(0, index=g.index))) + 1e-9)
        g['mom360_x_vol180'] = g['mom_360d'] * g.get('vol_180d', pd.Series(0, index=g.index))
        g['mom180_x_vol90']  = g['mom_180d'] * g.get('vol_90d',  pd.Series(0, index=g.index))
        g['jour_mois']    = g['date'].dt.day
        g['jour_semaine'] = g['date'].dt.dayofweek
        for w in [1, 2, 3, 5, 7]:
            g[f'ret_{w}d'] = p.pct_change(w)
        lr1d = np.log(p / p.shift(1))
        for w in [3, 5, 7]:
            g[f'vol_{w}d'] = lr1d.rolling(w).std()
        ema3 = p.ewm(span=3, adjust=False).mean()
        ema5 = p.ewm(span=5, adjust=False).mean()
        g['price_vs_ema3'] = p / (ema3 + 1e-9) - 1
        g['price_vs_ema5'] = p / (ema5 + 1e-9) - 1
        if 'open' in g.columns:
            g['gap_open'] = (g['open'] - p.shift(1)) / (p.shift(1) + 1e-9)
        if 'open' in g.columns and 'high' in g.columns and 'low' in g.columns:
            g['body_ratio'] = (p - g['open']) / (g['high'] - g['low'] + 1e-9)
        delta = p.diff()
        for rw_short in [7, 10]:
            gain = delta.clip(lower=0).rolling(rw_short).mean()
            loss = (-delta.clip(upper=0)).rolling(rw_short).mean()
            g[f'rsi_{rw_short}'] = 100 - (100 / (1 + gain / (loss + 1e-9)))
        chunks.append(g)

    df_feat = pd.concat(chunks).sort_values(['symbol', 'date'])
    df_feat = add_brvm_features(df_feat)
    return df_feat.replace([np.inf, -np.inf], np.nan)


def load_full_data() -> pd.DataFrame:
    """Charge et enrichit tout le dataset (toutes dates, tous symboles)."""
    return _apply_features(_load_raw_csv())


# ── Injection de cotations live ───────────────────────────────
def build_live_obs(cotations: List[Cotation], pred_date: str) -> pd.DataFrame:
    """
    Injecte les cotations du jour dans l'historique, recalcule les features
    et retourne la dernière observation par symbole (= les prix injectés).
    """
    BRVM_LIMIT = 7.4
    df_raw  = _load_raw_csv()
    today   = pd.Timestamp(pred_date)
    ref_last = df_raw.groupby('symbol').last().reset_index()

    new_rows = []
    for c in cotations:
        ref = ref_last[ref_last['symbol'] == c.symbol.upper()]
        if ref.empty:
            continue
        row = ref.iloc[0].to_dict()
        prix  = c.close if c.close > 0 else row['close_price']
        open_ = c.open  if c.open  else prix
        row['date']          = today
        row['close_price']   = prix
        row['open']          = open_
        row['high']          = prix
        row['low']           = prix
        row['volume']        = c.volume
        row['variation']     = c.variation
        row['annee']         = today.year - 1
        row['at_limit_up']   = 1 if c.variation >=  BRVM_LIMIT else 0
        row['at_limit_down'] = 1 if c.variation <= -BRVM_LIMIT else 0
        new_rows.append(row)

    if not new_rows:
        raise HTTPException(400, "Aucun symbole reconnu dans les cotations fournies.")

    df_injected = pd.concat([df_raw, pd.DataFrame(new_rows)], ignore_index=True)
    df_feat     = _apply_features(df_injected)
    return df_feat.groupby('symbol').last().reset_index()


def load_data() -> pd.DataFrame:
    """Retourne la dernière observation par action (compatibilité)."""
    df_feat = load_full_data()
    return df_feat.groupby('symbol').last().reset_index()


def get_obs_on_date(df_full: pd.DataFrame, date_str: str) -> pd.DataFrame:
    """
    Retourne les observations pour une date précise.
    Si aucune donnée exacte pour cette date, prend la dernière date disponible
    avant ou égale à la date demandée (par symbole).
    """
    target = pd.Timestamp(date_str)
    df_before = df_full[df_full['date'] <= target]
    if df_before.empty:
        raise HTTPException(404, f"Aucune donnée disponible avant le {date_str}.")
    return df_before.groupby('symbol').last().reset_index()


def get_obs_range(df_full: pd.DataFrame, start_str: str, end_str: str) -> pd.DataFrame:
    """
    Retourne toutes les observations entre start et end (une ligne par date×symbole).
    """
    start = pd.Timestamp(start_str)
    end   = pd.Timestamp(end_str)
    mask  = (df_full['date'] >= start) & (df_full['date'] <= end)
    df_range = df_full[mask]
    if df_range.empty:
        raise HTTPException(404, f"Aucune donnée entre {start_str} et {end_str}.")
    return df_range


def predict_palmares(last_obs: pd.DataFrame, horizon: str, top_n: int) -> list:
    """Génère le palmarès pour un horizon donné."""
    b = BUNDLES[horizon]
    features = b['features']
    reg = b['reg']
    clf = b['clf']
    liquid = set(b['liquid_symbols'])
    sector_map = b['sector_map']

    avail = [f for f in features if f in last_obs.columns]
    df = last_obs[['symbol'] + avail].dropna(subset=avail).copy()

    if df.empty:
        raise HTTPException(500, f'Données insuffisantes pour le modèle {horizon}.')

    X = df[avail].values
    df['pred_alpha'] = reg.predict(X)
    df['prob']       = clf.predict_proba(X)[:, 1] * 100
    df['score']      = (df['pred_alpha'].rank(pct=True) * 0.60 +
                        df['prob'].rank(pct=True)       * 0.40)
    df['secteur']    = df['symbol'].map(sector_map).fillna('Autre')
    df['liquide']    = df['symbol'].isin(liquid)

    palmares = df.sort_values('score', ascending=False).head(top_n).reset_index(drop=True)

    return [
        {
            'rang':        i + 1,
            'symbol':      row['symbol'],
            'secteur':     row['secteur'],
            'pred_alpha':  round(float(row['pred_alpha']), 4),
            'score_alpha': round((float(row['pred_alpha']) - 0.5) * 200, 1),
            'prob_hausse': round(float(row['prob']), 2),
            'signal':      'HAUSSE' if float(row['prob']) >= 53 else ('BAISSE' if float(row['prob']) <= 47 else 'NEUTRE'),
            'liquide':     bool(row['liquide']),
        }
        for i, (_, row) in enumerate(palmares.iterrows())
    ]


# ── App FastAPI ───────────────────────────────────────────────
app = FastAPI(
    title       = 'BRVM Palmarès API',
    description = 'API de prédiction ML multi-horizons pour la BRVM (3j, 1sem, 1m, 3m, 6m, 12m)',
    version     = '3.0',
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ['*'],
    allow_methods  = ['GET', 'POST'],
    allow_headers  = ['*'],
)

# ── GET / ─────────────────────────────────────────────────────
@app.get('/', tags=['Statut'])
def root():
    """Statut de l'API et informations sur les modèles chargés."""
    models_info = {}
    for h, b in BUNDLES.items():
        ev = b.get('evaluation', {})
        wf = ev.get('walk_forward', {})
        models_info[h] = {
            'horizon_days': b.get('horizon_days'),
            'trained_at':   b.get('trained_at'),
            'cutoff_train': b.get('cutoff_train'),
            'n_features':   len(b.get('features', [])),
            'n_liquid':     len(b.get('liquid_symbols', [])),
            'wf_spearman':  wf.get('spearman_mean'),
            'wf_pct_pos':   wf.get('pct_quarters_positive',
                             wf.get('pct_semesters_positive',
                             wf.get('pct_years_positive'))),
        }
    return {
        'status':       'ok',
        'version':      '2.0',
        'horizons':     list(BUNDLES.keys()),
        'models':       models_info,
        'generated_at': datetime.now().isoformat(),
    }


# ── GET /palmares/all ─────────────────────────────────────────
# IMPORTANT : doit être AVANT /palmares/{horizon} pour éviter le conflit de routing
@app.get('/palmares/all', tags=['Palmarès'])
def get_all_palmares(
    top_n: int = Query(default=5, ge=1),
):
    """Palmarès pour les 6 horizons en une seule requête."""
    last   = load_data()
    result = {}
    for h in BUNDLES:
        try:
            result[h] = {
                'label':        HORIZON_CONFIG[h]['label'],
                'horizon_days': HORIZON_CONFIG[h]['days'],
                'palmares':     predict_palmares(last, h, top_n),
            }
        except Exception as e:
            result[h] = {'error': str(e)}

    return {
        'generated_at': datetime.now().isoformat(),
        'top_n':        top_n,
        'data':         result,
    }


# ── GET /palmares/{horizon} ───────────────────────────────────
@app.get('/palmares/{horizon}', tags=['Palmarès'])
def get_palmares(
    horizon: str,
    top_n:  int = Query(default=10, ge=1, description='Nombre d\'actions à retourner'),
    start:  str = Query(default=None, description='Date de départ YYYY-MM-DD — le modèle utilise les données de cette date pour prédire. Défaut = dernière date disponible.'),
    end:    str = Query(default=None, description='Date cible YYYY-MM-DD — date à laquelle on espère voir le résultat (informatif, non utilisé par le modèle).'),
):
    """
    Palmarès prédit pour un horizon donné.

    - **horizon** : `3j` | `1sem` | `1m` | `3m` | `6m` | `12m`
    - **top_n** : nombre d'actions à retourner (défaut=10)
    - **start** : date de départ YYYY-MM-DD (ex: `2026-04-20`) — features calculées à cette date
    - **end** : date cible YYYY-MM-DD (ex: `2026-04-23`) — uniquement pour l'affichage

    **Exemple** : `start=2026-04-20&end=2026-04-23` → prédit avec les données du 20/04, résultat attendu le 23/04
    """
    if horizon not in BUNDLES:
        raise HTTPException(400,
            f"Horizon '{horizon}' invalide. Valeurs acceptées : {list(BUNDLES.keys())}")

    if start:
        obs = get_obs_on_date(load_full_data(), start)
    else:
        obs  = load_data()
        start = str(obs['date'].max().date()) if 'date' in obs.columns else str(date.today())

    records     = predict_palmares(obs, horizon, top_n)
    data_as_of  = str(obs['date'].max().date()) if 'date' in obs.columns else start
    end_display = end or str((pd.Timestamp(start) + pd.Timedelta(days=HORIZON_CONFIG[horizon]['days'])).date())

    return {
        'horizon':      horizon,
        'label':        HORIZON_CONFIG[horizon]['label'],
        'horizon_days': HORIZON_CONFIG[horizon]['days'],
        'start':        start,
        'end':          end_display,
        'data_as_of':   data_as_of,
        'generated_at': datetime.now().isoformat(),
        'top_n':        top_n,
        'palmares':     records,
    }


# ── GET /historique/{horizon} ────────────────────────────────
@app.get('/historique/{horizon}', tags=['Historique'])
def get_historique(
    horizon: str,
    start:   str = Query(..., description='Date début YYYY-MM-DD'),
    end:     str = Query(..., description='Date fin YYYY-MM-DD'),
    top_n:   int = Query(default=5, ge=1, description='Nombre d\'actions par date'),
):
    """
    Palmarès prédit jour par jour entre deux dates.

    - **horizon** : `3j` | `1sem` | `1m` | `3m` | `6m` | `12m`
    - **start** / **end** : période YYYY-MM-DD
    - **top_n** : nombre d'actions retournées par date (défaut=5)
    """
    if horizon not in BUNDLES:
        raise HTTPException(400,
            f"Horizon '{horizon}' invalide. Valeurs acceptées : {list(BUNDLES.keys())}")

    df_full  = load_full_data()
    df_range = get_obs_range(df_full, start, end)
    dates    = sorted(df_range['date'].dt.date.unique())

    result = []
    for d in dates:
        obs = df_range[df_range['date'].dt.date == d].copy()
        if obs.empty:
            continue
        try:
            records = predict_palmares(obs, horizon, top_n)
            result.append({
                'date':     str(d),
                'palmares': records,
            })
        except Exception as e:
            result.append({'date': str(d), 'error': str(e)})

    return {
        'horizon':      horizon,
        'label':        HORIZON_CONFIG[horizon]['label'],
        'start':        start,
        'end':          end,
        'n_dates':      len(result),
        'generated_at': datetime.now().isoformat(),
        'historique':   result,
    }


# ── GET /action/{symbol} ──────────────────────────────────────
@app.get('/action/{symbol}', tags=['Actions'])
def get_action(
    symbol: str,
    start:  str = Query(default=None, description='Date début YYYY-MM-DD (active le mode historique)'),
    end:    str = Query(default=None, description='Date fin YYYY-MM-DD'),
):
    """
    Prédictions pour une action spécifique sur tous les horizons.

    - **symbol** : code BRVM (ex: `SGBC`, `SVOC`, `BICC`)
    - Sans `start`/`end` : prédiction sur la dernière date disponible
    - Avec `start` et `end` : série temporelle de prédictions jour par jour
    """
    symbol = symbol.upper().strip()

    def _predict_row(row):
        preds = {}
        for h, b in BUNDLES.items():
            features = b['features']
            avail    = [f for f in features if f in row.index and pd.notna(row[f])]
            if len(avail) < len(features):
                missing = [f for f in features if f not in avail]
                preds[h] = {'error': f'{len(missing)} features manquantes', 'missing': missing}
                continue
            X      = row[features].values.reshape(1, -1)
            pred_a = float(b['reg'].predict(X)[0])
            prob_h = float(b['clf'].predict_proba(X)[0][1]) * 100
            preds[h] = {
                'label':        HORIZON_CONFIG[h]['label'],
                'horizon_days': HORIZON_CONFIG[h]['days'],
                'pred_alpha':   round(pred_a, 4),
                'score_alpha':  round((pred_a - 0.5) * 200, 1),
                'prob_hausse':  round(prob_h, 2),
                'signal':       'HAUSSE' if prob_h >= 53 else ('BAISSE' if prob_h <= 47 else 'NEUTRE'),
                'liquide':      symbol in b['liquid_symbols'],
                'secteur':      b['sector_map'].get(symbol, 'Autre'),
            }
        return preds

    # ── Mode historique (start + end fournis) ─────────────────
    if start and end:
        df_full  = load_full_data()
        df_range = get_obs_range(df_full, start, end)
        df_sym   = df_range[df_range['symbol'] == symbol]
        if df_sym.empty:
            raise HTTPException(404, f"Aucune donnée pour '{symbol}' entre {start} et {end}.")

        serie = []
        for d, grp in df_sym.groupby(df_sym['date'].dt.date):
            row = grp.iloc[-1]
            try:
                serie.append({'date': str(d), 'predictions': _predict_row(row)})
            except Exception as e:
                serie.append({'date': str(d), 'error': str(e)})

        return {
            'symbol':       symbol,
            'mode':         'historique',
            'start':        start,
            'end':          end,
            'n_dates':      len(serie),
            'generated_at': datetime.now().isoformat(),
            'serie':        serie,
        }

    # ── Mode dernière date ────────────────────────────────────
    last = load_data()
    if symbol not in last['symbol'].values:
        raise HTTPException(404, f"Action '{symbol}' introuvable.")

    row = last[last['symbol'] == symbol].iloc[0]
    return {
        'symbol':       symbol,
        'mode':         'latest',
        'generated_at': datetime.now().isoformat(),
        'predictions':  _predict_row(row),
    }


# ── POST /predict ────────────────────────────────────────────
@app.post('/predict', tags=['Prédiction live'])
def predict_live(req: PredictRequest):
    """
    Prédit les palmarès pour les **6 horizons** à partir des cotations du jour.

    Envoyer la liste des prix de clôture → reçoit top N pour 3j, 1sem, 1m, 3m, 6m, 12m.

    **Body exemple :**
    ```json
    {
      "date": "2026-04-20",
      "top_n": 10,
      "cotations": [
        {"symbol": "SGBC",  "close": 14000, "volume": 1200, "variation": 0.5},
        {"symbol": "BICC",  "close": 8500,  "volume": 450,  "variation": -1.2},
        {"symbol": "STAC",  "close": 3200,  "volume": 800,  "variation": 2.1}
      ]
    }
    ```

    - **date** : date des cotations fournies (YYYY-MM-DD)
    - **cotations** : liste des prix du jour — `close` obligatoire, `volume` et `variation` recommandés
    - **top_n** : nombre d'actions par horizon (défaut=10)
    """
    obs     = build_live_obs(req.cotations, req.date)
    result  = {}
    pred_ts = pd.Timestamp(req.date)

    for h, cfg in HORIZON_CONFIG.items():
        if h not in BUNDLES:
            continue
        try:
            end_date = str((pred_ts + pd.Timedelta(days=cfg['days'])).date())
            result[h] = {
                'label':        cfg['label'],
                'horizon_days': cfg['days'],
                'end':          end_date,
                'palmares':     predict_palmares(obs, h, req.top_n),
            }
        except Exception as e:
            result[h] = {'error': str(e)}

    return {
        'date':         req.date,
        'n_symbols':    len(req.cotations),
        'generated_at': datetime.now().isoformat(),
        'horizons':     result,
    }


# ── GET /metrics ──────────────────────────────────────────────
@app.get('/metrics', tags=['Modèles'])
def get_metrics():
    """Métriques de performance walk-forward et test set pour chaque modèle."""
    metrics = {}
    for h, b in BUNDLES.items():
        ev = b.get('evaluation', {})
        wf = ev.get('walk_forward', {})
        ts = ev.get('test_set', {})
        pct_key = next((k for k in wf if 'pct' in k), None)
        metrics[h] = {
            'label':            HORIZON_CONFIG[h]['label'],
            'trained_at':       b.get('trained_at'),
            'cutoff_train':     b.get('cutoff_train'),
            'n_features':       len(b.get('features', [])),
            'liquid_symbols':   b.get('liquid_symbols', []),
            'illiquid_symbols': b.get('illiquid_symbols', []),
            'walk_forward': {
                'spearman_mean': wf.get('spearman_mean'),
                'spearman_std':  wf.get('spearman_std'),
                'pct_positive':  wf.get(pct_key) if pct_key else None,
                'n_splits':      wf.get('n_splits'),
            },
            'test_set': {
                'spearman': ts.get('spearman'),
                'accuracy': ts.get('accuracy'),
                'auc_roc':  ts.get('auc_roc'),
                'f1':       ts.get('f1'),
            },
        }
    return {
        'generated_at': datetime.now().isoformat(),
        'metrics':      metrics,
    }


# ── GET /export/excel ─────────────────────────────────────────
@app.get('/export/excel', tags=['Export'])
def export_excel(top_n: int = Query(default=10, ge=1)):
    """Télécharge le palmarès complet en Excel (.xlsx)."""
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        from openpyxl.utils import get_column_letter
    except ImportError:
        raise HTTPException(500, 'openpyxl non installé. pip install openpyxl')

    last = load_data()
    wb   = Workbook()
    wb.remove(wb.active)

    HEADER_CLR = '1F4E79'
    GOLD       = 'FFD700'
    SILVER     = 'C0C0C0'
    BRONZE     = 'CD7F32'
    GREEN      = 'E2EFDA'
    thin = Side(style='thin', color='CCCCCC')
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    # Feuille Résumé
    ws_sum = wb.create_sheet('Resume')
    ws_sum.append(['BRVM — Palmarès ML Multi-Horizons',
                   f'Généré le {datetime.now().strftime("%d/%m/%Y %H:%M")}'])
    ws_sum['A1'].font = Font(bold=True, size=14, color=HEADER_CLR)
    ws_sum.append([])
    ws_sum.append(['Horizon', 'Top 1', 'Top 2', 'Top 3', 'Prob hausse #1', 'WF Spearman'])

    for h in BUNDLES:
        try:
            records = predict_palmares(last, h, 3)
            wf = BUNDLES[h].get('evaluation', {}).get('walk_forward', {})
            sp = wf.get('spearman_mean', '')
            row = [HORIZON_CONFIG[h]['label']]
            for r in records[:3]:
                row.append(r['symbol'])
            row += [''] * (3 - len(records))
            row.append(f"{records[0]['prob_hausse']:.1f}%" if records else '')
            row.append(f"{sp:.4f}" if sp else '')
            ws_sum.append(row)
        except Exception:
            pass

    ws_sum.column_dimensions['A'].width = 14
    for col in ['B', 'C', 'D', 'E', 'F']:
        ws_sum.column_dimensions[col].width = 14

    # Une feuille par horizon
    for h in BUNDLES:
        try:
            records = predict_palmares(last, h, top_n)
            ws = wb.create_sheet(HORIZON_CONFIG[h]['label'])
            headers = ['Rang', 'Symbole', 'Secteur', 'Alpha prédit', 'Prob hausse %', 'Score', 'Liquide']
            ws.append(headers)
            for cell in ws[1]:
                cell.font      = Font(bold=True, color='FFFFFF')
                cell.fill      = PatternFill('solid', fgColor=HEADER_CLR)
                cell.alignment = Alignment(horizontal='center')
                cell.border    = border

            for i, r in enumerate(records):
                row = [r['rang'], r['symbol'], r['secteur'],
                       r['pred_alpha'], r['prob_hausse'], r['score'],
                       'Oui' if r['liquide'] else 'Non']
                ws.append(row)
                clr = [GOLD, SILVER, BRONZE][i] if i < 3 else ('FFFFFF' if i % 2 == 0 else 'F5F5F5')
                for cell in ws[ws.max_row]:
                    cell.fill      = PatternFill('solid', fgColor=clr)
                    cell.alignment = Alignment(horizontal='center')
                    cell.border    = border
            for col_idx in range(1, len(headers) + 1):
                ws.column_dimensions[get_column_letter(col_idx)].width = 15
        except Exception:
            pass

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    fname = f'palmares_brvm_{datetime.now().strftime("%Y%m%d")}.xlsx'
    return StreamingResponse(
        buf,
        media_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        headers={'Content-Disposition': f'attachment; filename={fname}'},
    )


# ── GET /export/pdf ───────────────────────────────────────────
@app.get('/export/pdf', tags=['Export'])
def export_pdf(top_n: int = Query(default=10, ge=1)):
    """Télécharge le palmarès complet en PDF."""
    try:
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.platypus import (SimpleDocTemplate, Table, TableStyle,
                                        Paragraph, Spacer, HRFlowable)
    except ImportError:
        raise HTTPException(500, 'reportlab non installé. pip install reportlab')

    last = load_data()
    buf  = io.BytesIO()
    doc  = SimpleDocTemplate(buf, pagesize=landscape(A4),
                             leftMargin=1.5*cm, rightMargin=1.5*cm,
                             topMargin=1.5*cm, bottomMargin=1.5*cm)
    styles  = getSampleStyleSheet()
    story   = []

    BLUE_C   = colors.HexColor('#1F4E79')
    GOLD_C   = colors.HexColor('#FFD700')
    SILVER_C = colors.HexColor('#C0C0C0')
    BRONZE_C = colors.HexColor('#CD7F32')
    GREEN_C  = colors.HexColor('#C6EFCE')

    title_style = ParagraphStyle('T', parent=styles['Title'], fontSize=18,
                                 textColor=BLUE_C, spaceAfter=4)
    sub_style   = ParagraphStyle('S', parent=styles['Normal'], fontSize=9,
                                 textColor=colors.grey)
    h2_style    = ParagraphStyle('H2', parent=styles['Heading2'], fontSize=13,
                                 textColor=BLUE_C, spaceBefore=14, spaceAfter=6)

    story.append(Paragraph('BRVM — Palmarès ML Multi-Horizons', title_style))
    story.append(Paragraph(
        f'Généré le {datetime.now().strftime("%d/%m/%Y à %H:%M")} | API v2.0',
        sub_style))
    story.append(HRFlowable(width='100%', color=BLUE_C, thickness=1.5, spaceAfter=12))

    col_w = [1.2*cm, 3*cm, 4*cm, 3.5*cm, 3.5*cm, 2.8*cm, 2*cm]

    for h in BUNDLES:
        try:
            records = predict_palmares(last, h, top_n)
        except Exception:
            continue

        story.append(Paragraph(f'Horizon — {HORIZON_CONFIG[h]["label"]}', h2_style))
        headers = ['Rang', 'Symbole', 'Secteur', 'Alpha prédit', 'Prob hausse%', 'Score', 'Liquide']
        data = [headers]
        for r in records:
            data.append([
                str(r['rang']), r['symbol'], r['secteur'],
                f"{r['pred_alpha']:.4f}", f"{r['prob_hausse']:.1f}%",
                f"{r['score']:.3f}", 'Oui' if r['liquide'] else 'Non',
            ])

        cmds = [
            ('BACKGROUND', (0, 0), (-1, 0), BLUE_C),
            ('TEXTCOLOR',  (0, 0), (-1, 0), colors.white),
            ('FONTNAME',   (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE',   (0, 0), (-1, -1), 9),
            ('ALIGN',      (0, 0), (-1, -1), 'CENTER'),
            ('GRID',       (0, 0), (-1, -1), 0.4, colors.lightgrey),
        ]
        for i in range(1, len(data)):
            bg = [GOLD_C, SILVER_C, BRONZE_C][i-1] if i <= 3 else (GREEN_C if i % 2 == 0 else colors.white)
            cmds.append(('BACKGROUND', (0, i), (-1, i), bg))

        t = Table(data, colWidths=col_w, repeatRows=1)
        t.setStyle(TableStyle(cmds))
        story.append(t)
        story.append(Spacer(1, 0.4*cm))

    doc.build(story)
    buf.seek(0)
    fname = f'palmares_brvm_{datetime.now().strftime("%Y%m%d")}.pdf'
    return StreamingResponse(
        buf,
        media_type='application/pdf',
        headers={'Content-Disposition': f'attachment; filename={fname}'},
    )
